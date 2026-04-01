from __future__ import annotations

"""离线意图选区的数据与模型工具。

负责快照编码、候选区域特征构造、数据集封装、指标计算，
以及基础版高层意图选区网络定义，
供意图数据生成与意图训练脚本复用。
"""

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from intent_region import (
    RegionProposal,
    proposal_anchor_world_angle,
    select_directional_region_index,
)

MAP_CHANNEL_BACKGROUND = 0
MAP_CHANNEL_UNKNOWN = 1
MAP_CHANNEL_FREE = 2
MAP_CHANNEL_OCCUPIED = 3
MAP_CHANNEL_ROBOT = 4
MAP_CHANNEL_COUNT = 5

# 候选区域特征维度定义：
# 0 area_ratio
# 1 anchor_row_norm
# 2 anchor_col_norm
# 3 centroid_row_norm
# 4 centroid_col_norm
# 5 anchor_distance_norm
# 6 boundary_free_ratio
# 7 bbox_height_norm
# 8 bbox_width_norm
# 9 anchor_body_angle
# 10 anchor_world_angle
CANDIDATE_FEATURE_DIM = 11

# 全局样本特征维度定义：
# 0 robot_row_norm
# 1 robot_col_norm
# 2 cos(robot_yaw)
# 3 sin(robot_yaw)
# 4 mapping_completion
SAMPLE_FEATURE_DIM = 5


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """把角度规范到 `[-pi, pi]`。"""
    return np.arctan2(np.sin(angle), np.cos(angle))



def write_jsonl(path: str | Path, rows: Iterable[dict]):
    """把若干条字典记录逐行写成 `jsonl` 文件。"""
    path = Path(path)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> List[dict]:
    """读取 `jsonl` 文件并返回字典列表。"""
    path = Path(path)
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def build_occupancy_tensor(
    built_map: np.ndarray,
    robot_row: int,
    robot_col: int,
    background_value: int,
    unknown_value: int,
    free_value: int,
    occupied_value: int,
) -> np.ndarray:
    """把建图结果编码成多通道占据栅格张量。

    输出采用 one-hot 风格的通道表达：
    - 背景、未知、自由、障碍各占一个通道；
    - 机器人当前位置单独占一个通道；
    - 后续做 batch padding 时，背景通道补 1 会更自然。
    """
    if built_map.ndim != 2:
        raise ValueError(f"Expected a 2D built_map, got shape {built_map.shape}")

    height, width = built_map.shape
    occupancy = np.zeros((MAP_CHANNEL_COUNT, height, width), dtype=np.float32)
    occupancy[MAP_CHANNEL_BACKGROUND] = built_map == background_value
    occupancy[MAP_CHANNEL_UNKNOWN] = built_map == unknown_value
    occupancy[MAP_CHANNEL_FREE] = built_map == free_value
    occupancy[MAP_CHANNEL_OCCUPIED] = built_map == occupied_value
    if 0 <= robot_row < height and 0 <= robot_col < width:
        occupancy[MAP_CHANNEL_ROBOT, robot_row, robot_col] = 1.0
    return occupancy


def build_sample_features(
    map_shape: Sequence[int],
    robot_row: int,
    robot_col: int,
    robot_yaw: float,
    mapping_completion: float,
) -> np.ndarray:
    """构造描述机器人当前状态的全局低维特征。"""
    height = max(int(map_shape[0]), 1)
    width = max(int(map_shape[1]), 1)
    return np.asarray(
        [
            float(robot_row) / float(height),
            float(robot_col) / float(width),
            float(math.cos(robot_yaw)),
            float(math.sin(robot_yaw)),
            float(mapping_completion),
        ],
        dtype=np.float32,
    )


def build_candidate_feature_matrix(
    proposals: Sequence[RegionProposal],
    map_shape: Sequence[int],
    robot_row: int,
    robot_col: int,
    robot_yaw: float,
    num_trackable_cells: int,
) -> np.ndarray:
    """把每个候选未知区域整理成固定长度特征向量。"""
    if not proposals:
        return np.zeros((0, CANDIDATE_FEATURE_DIM), dtype=np.float32)

    height = max(int(map_shape[0]), 1)
    width = max(int(map_shape[1]), 1)
    map_diag = max(float(math.hypot(height, width)), 1.0)
    trackable_denom = max(float(num_trackable_cells), 1.0)
    features = np.zeros((len(proposals), CANDIDATE_FEATURE_DIM), dtype=np.float32)

    for proposal_index, proposal in enumerate(proposals):
        anchor_world_angle = float(
            proposal_anchor_world_angle(
                robot_row=robot_row,
                robot_col=robot_col,
                anchor_row=proposal.anchor_row,
                anchor_col=proposal.anchor_col,
            )
        )
        anchor_body_angle = float(
            wrap_angle(anchor_world_angle - float(robot_yaw))
        )
        bbox_height = proposal.bbox_max_row - proposal.bbox_min_row + 1
        bbox_width = proposal.bbox_max_col - proposal.bbox_min_col + 1
        features[proposal_index] = np.asarray(
            [
                float(proposal.area) / trackable_denom,
                float(proposal.anchor_row) / float(height),
                float(proposal.anchor_col) / float(width),
                float(proposal.centroid_row) / float(height),
                float(proposal.centroid_col) / float(width),
                float(proposal.anchor_distance) / map_diag,
                float(proposal.boundary_free_cells) / max(float(proposal.area), 1.0),
                float(bbox_height) / float(height),
                float(bbox_width) / float(width),
                anchor_body_angle,
                anchor_world_angle,
            ],
            dtype=np.float32,
        )

    return features


def generate_uniform_query_angles(
    count: int,
    rng: np.random.Generator,
) -> List[float]:
    """在 `[-pi, pi)` 内均匀采样若干个查询角。

    这里会先随机一个整体相位，再均匀铺开，
    这样不同 episode / snapshot 之间不会总从同一个方向开始。
    """
    if count <= 0:
        return []
    random_phase = float(rng.uniform(-math.pi, math.pi))
    angle_step = 2.0 * math.pi / float(count)
    return [
        float(wrap_angle(random_phase + angle_step * angle_index))
        for angle_index in range(count)
    ]


def build_pseudo_label_rows(
    snapshot_id: str,
    snapshot_file: str | Path,
    preview_file: str | Path,
    map_name: str,
    proposals: Sequence[RegionProposal],
    map_shape: Sequence[int],
    robot_row: int,
    robot_col: int,
    robot_yaw: float,
    query_angles_per_snapshot: int,
    rng: np.random.Generator,
    min_angle_score: float,
    angle_weight: float,
    distance_weight: float,
    size_weight: float,
) -> List[dict]:
    """把一个快照扩展成多条“查询角 -> 标签候选区域”样本。"""
    rows: List[dict] = []
    query_angles_body = generate_uniform_query_angles(
        count=query_angles_per_snapshot,
        rng=rng,
    )
    for local_sample_index, query_angle_body in enumerate(query_angles_body):
        query_angle_world = float(wrap_angle(float(robot_yaw) + query_angle_body))
        target_candidate_index = select_directional_region_index(
            proposals=proposals,
            map_shape=map_shape,
            robot_row=robot_row,
            robot_col=robot_col,
            target_world_angle=query_angle_world,
            min_angle_score=min_angle_score,
            angle_weight=angle_weight,
            distance_weight=distance_weight,
            size_weight=size_weight,
        )
        is_none = target_candidate_index is None
        rows.append(
            {
                "sample_id": f"{snapshot_id}_q{local_sample_index:03d}",
                "snapshot_id": snapshot_id,
                "snapshot_file": str(snapshot_file),
                "preview_file": str(preview_file),
                "map_name": map_name,
                "query_angle_body": float(query_angle_body),
                "query_angle_world": float(query_angle_world),
                "target_candidate_index": int(target_candidate_index)
                if target_candidate_index is not None
                else -1,
                "is_none": bool(is_none),
                "label_source": "pseudo",
                "num_candidates": int(len(proposals)),
            }
        )
    return rows


def _candidate_color(candidate_index: int) -> tuple[int, int, int]:
    """给候选区域分配稳定且容易区分的可视化颜色。"""
    palette = [
        (255, 166, 0),
        (0, 180, 216),
        (46, 196, 182),
        (231, 111, 81),
        (168, 218, 220),
        (244, 162, 97),
        (87, 117, 144),
        (144, 190, 109),
    ]
    return palette[candidate_index % len(palette)]


def _boundary_mask(mask: np.ndarray) -> np.ndarray:
    """提取二值区域 mask 的 4 邻域边界。

    这里故意不用 `scipy`，这样环境依赖更少，
    在你现有训练环境里也可以直接跑。
    """
    if mask.size == 0:
        return mask
    up = np.zeros_like(mask, dtype=bool)
    down = np.zeros_like(mask, dtype=bool)
    left = np.zeros_like(mask, dtype=bool)
    right = np.zeros_like(mask, dtype=bool)
    up[1:, :] = mask[:-1, :]
    down[:-1, :] = mask[1:, :]
    left[:, 1:] = mask[:, :-1]
    right[:, :-1] = mask[:, 1:]
    interior = mask & up & down & left & right
    return mask & (~interior)


def render_snapshot_preview(
    built_map: np.ndarray,
    proposals: Sequence[RegionProposal],
    robot_row: int,
    robot_col: int,
    background_value: int,
    unknown_value: int,
    free_value: int,
    occupied_value: int,
    title: str | None = None,
) -> np.ndarray:
    """把探索快照渲染成便于人工检查的 RGB 预览图。"""
    rgb = np.zeros((built_map.shape[0], built_map.shape[1], 3), dtype=np.uint8)
    rgb[built_map == background_value] = [0, 0, 0]
    rgb[built_map == unknown_value] = [60, 60, 60]
    rgb[built_map == free_value] = [190, 190, 190]
    rgb[built_map == occupied_value] = [255, 255, 255]

    for proposal_index, proposal in enumerate(proposals):
        color = _candidate_color(proposal_index)
        boundary = _boundary_mask(proposal.as_mask(built_map.shape))
        rgb[boundary] = color

    row_min = max(0, robot_row - 1)
    row_max = min(built_map.shape[0], robot_row + 2)
    col_min = max(0, robot_col - 1)
    col_max = min(built_map.shape[1], robot_col + 2)
    rgb[row_min:row_max, col_min:col_max] = [255, 0, 0]

    image = Image.fromarray(rgb)
    drawer = ImageDraw.Draw(image)
    if title:
        drawer.text((4, 4), title, fill=(255, 255, 0))
    for proposal_index, proposal in enumerate(proposals):
        text_position = (proposal.anchor_col + 1, proposal.anchor_row + 1)
        drawer.text(text_position, str(proposal_index), fill=_candidate_color(proposal_index))
    return np.asarray(image)


class IntentSampleDataset(Dataset):
    """离线意图样本数据集。

    每一行 manifest 都代表一个监督样本，
    但多个样本可能对应同一个快照文件。
    因此这里做了快照缓存，避免训练时反复读取同一份 `npz`。
    """

    def __init__(self, manifest_rows: Sequence[dict]):
        self.rows = list(manifest_rows)
        self._snapshot_cache: Dict[str, dict] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _load_snapshot(self, snapshot_file: str) -> dict:
        cached = self._snapshot_cache.get(snapshot_file)
        if cached is not None:
            return cached
        with np.load(snapshot_file, allow_pickle=False) as data:
            snapshot = {
                key: data[key].copy()
                for key in data.files
            }
        self._snapshot_cache[snapshot_file] = snapshot
        return snapshot

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        snapshot = self._load_snapshot(row["snapshot_file"])
        return {
            "sample_id": row["sample_id"],
            "snapshot_id": row["snapshot_id"],
            "map_name": row["map_name"],
            "occupancy_tensor": snapshot["occupancy_tensor"].astype(np.float32),
            "candidate_masks": snapshot["candidate_masks"].astype(np.float32),
            "candidate_features": snapshot["candidate_features"].astype(np.float32),
            "sample_features": snapshot["sample_features"].astype(np.float32),
            "query_angle_body": np.float32(row["query_angle_body"]),
            "query_angle_world": np.float32(row["query_angle_world"]),
            "target_candidate_index": int(row["target_candidate_index"]),
            "is_none": bool(row["is_none"]),
        }


def collate_intent_batch(batch: Sequence[dict]) -> dict:
    """把变尺寸地图样本拼成一个可训练 batch。"""
    if not batch:
        raise ValueError("Empty batch is not allowed")

    batch_size = len(batch)
    map_channels = int(batch[0]["occupancy_tensor"].shape[0])
    max_height = max(int(item["occupancy_tensor"].shape[1]) for item in batch)
    max_width = max(int(item["occupancy_tensor"].shape[2]) for item in batch)
    max_candidates = max(int(item["candidate_masks"].shape[0]) for item in batch)

    occupancy_tensor = torch.zeros(
        batch_size,
        map_channels,
        max_height,
        max_width,
        dtype=torch.float32,
    )
    occupancy_tensor[:, MAP_CHANNEL_BACKGROUND].fill_(1.0)
    candidate_masks = torch.zeros(
        batch_size,
        max_candidates,
        max_height,
        max_width,
        dtype=torch.float32,
    )
    candidate_features = torch.zeros(
        batch_size,
        max_candidates,
        CANDIDATE_FEATURE_DIM,
        dtype=torch.float32,
    )
    candidate_valid = torch.zeros(batch_size, max_candidates, dtype=torch.bool)
    sample_features = torch.zeros(batch_size, SAMPLE_FEATURE_DIM, dtype=torch.float32)
    query_angle_body = torch.zeros(batch_size, dtype=torch.float32)
    query_angle_world = torch.zeros(batch_size, dtype=torch.float32)
    targets = torch.zeros(batch_size, dtype=torch.long)
    is_none = torch.zeros(batch_size, dtype=torch.bool)
    sample_ids: List[str] = []
    snapshot_ids: List[str] = []
    map_names: List[str] = []

    for batch_index, item in enumerate(batch):
        current_map = torch.from_numpy(item["occupancy_tensor"])
        current_masks = torch.from_numpy(item["candidate_masks"])
        current_features = torch.from_numpy(item["candidate_features"])
        current_sample_features = torch.from_numpy(item["sample_features"])
        _, height, width = current_map.shape
        candidate_count = int(current_masks.shape[0])

        occupancy_tensor[batch_index, :, :height, :width] = current_map
        if candidate_count > 0:
            candidate_masks[batch_index, :candidate_count, :height, :width] = current_masks
            candidate_features[batch_index, :candidate_count] = current_features
            candidate_valid[batch_index, :candidate_count] = True

        sample_features[batch_index] = current_sample_features
        query_angle_body[batch_index] = float(item["query_angle_body"])
        query_angle_world[batch_index] = float(item["query_angle_world"])
        is_none[batch_index] = bool(item["is_none"])
        targets[batch_index] = max_candidates if bool(item["is_none"]) else int(item["target_candidate_index"])
        sample_ids.append(item["sample_id"])
        snapshot_ids.append(item["snapshot_id"])
        map_names.append(item["map_name"])

    return {
        "occupancy_tensor": occupancy_tensor,
        "candidate_masks": candidate_masks,
        "candidate_features": candidate_features,
        "candidate_valid": candidate_valid,
        "sample_features": sample_features,
        "query_angle_body": query_angle_body,
        "query_angle_world": query_angle_world,
        "targets": targets,
        "is_none": is_none,
        "sample_ids": sample_ids,
        "snapshot_ids": snapshot_ids,
        "map_names": map_names,
    }


class IntentRegionSelector(nn.Module):
    """基础版高层意图选区网络。

    它同时看三类信息：
    - 当前全局占据图；
    - 每个候选未知区域的几何特征；
    - 人给出的查询角，也就是“我大概想往哪边探索”。

    最终输出是“每个候选区域的分数 + 一个 none 分数”，
    用来表示当前是否存在合适的意图区域。
    """

    def __init__(self, map_channels: int = MAP_CHANNEL_COUNT, hidden_dim: int = 128):
        super().__init__()
        self.map_encoder = nn.Sequential(
            nn.Conv2d(map_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.context_mlp = nn.Sequential(
            nn.Linear(128 + SAMPLE_FEATURE_DIM + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.candidate_mlp = nn.Sequential(
            nn.Linear(128 + hidden_dim + 9 + 6, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.candidate_head = nn.Linear(hidden_dim, 1)
        self.none_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: dict) -> torch.Tensor:
        occupancy_tensor = batch["occupancy_tensor"]
        candidate_masks = batch["candidate_masks"]
        candidate_features = batch["candidate_features"]
        candidate_valid = batch["candidate_valid"]
        sample_features = batch["sample_features"]
        query_angle_body = batch["query_angle_body"]

        feature_map = self.map_encoder(occupancy_tensor)
        global_feature = self.global_pool(feature_map).flatten(1)
        query_feature = torch.stack(
            [torch.cos(query_angle_body), torch.sin(query_angle_body)],
            dim=-1,
        )
        sample_context = self.context_mlp(
            torch.cat([global_feature, sample_features, query_feature], dim=-1)
        )

        batch_size, candidate_count, _, _ = candidate_masks.shape
        none_score = self.none_head(sample_context).squeeze(-1)
        if candidate_count == 0:
            return none_score.unsqueeze(1)

        feature_height, feature_width = feature_map.shape[-2:]
        resized_masks = F.adaptive_avg_pool2d(
            candidate_masks.reshape(batch_size * candidate_count, 1, *candidate_masks.shape[-2:]),
            output_size=(feature_height, feature_width),
        ).reshape(batch_size, candidate_count, feature_height, feature_width)
        mask_mass = resized_masks.sum(dim=(-1, -2), keepdim=True).clamp_min(1e-6)
        pooled_feature = (
            feature_map.unsqueeze(1) * resized_masks.unsqueeze(2)
        ).sum(dim=(-1, -2)) / mask_mass.squeeze(-1)

        static_feature = candidate_features[..., :9]
        anchor_body_angle = candidate_features[..., 9]
        anchor_world_angle = candidate_features[..., 10]
        angle_delta = torch.atan2(
            torch.sin(anchor_body_angle - query_angle_body.unsqueeze(1)),
            torch.cos(anchor_body_angle - query_angle_body.unsqueeze(1)),
        )
        candidate_angle_feature = torch.stack(
            [
                torch.cos(anchor_body_angle),
                torch.sin(anchor_body_angle),
                torch.cos(anchor_world_angle),
                torch.sin(anchor_world_angle),
                torch.cos(angle_delta),
                torch.sin(angle_delta),
            ],
            dim=-1,
        )

        candidate_input = torch.cat(
            [
                pooled_feature,
                sample_context.unsqueeze(1).expand(-1, candidate_count, -1),
                static_feature,
                candidate_angle_feature,
            ],
            dim=-1,
        )
        candidate_hidden = self.candidate_mlp(candidate_input)
        candidate_score = self.candidate_head(candidate_hidden).squeeze(-1)
        candidate_score = candidate_score.masked_fill(~candidate_valid, -1e9)
        return torch.cat([candidate_score, none_score.unsqueeze(1)], dim=1)


def compute_classification_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict:
    """计算整体精度、none 类精度和正类精度。"""
    predicted = logits.argmax(dim=1)
    none_class_index = logits.shape[1] - 1
    overall_accuracy = float((predicted == targets).float().mean().item())
    none_mask = targets == none_class_index
    positive_mask = ~none_mask

    def _masked_accuracy(mask: torch.Tensor) -> float:
        if not bool(mask.any().item()):
            return float("nan")
        return float((predicted[mask] == targets[mask]).float().mean().item())

    return {
        "accuracy": overall_accuracy,
        "none_accuracy": _masked_accuracy(none_mask),
        "positive_accuracy": _masked_accuracy(positive_mask),
    }


def split_manifest_rows(
    manifest_rows: Sequence[dict],
    val_ratio: float,
    seed: int,
) -> tuple[List[dict], List[dict]]:
    """按快照级别切分训练集与验证集，避免同快照泄漏。"""
    snapshot_to_rows: Dict[str, List[dict]] = {}
    for row in manifest_rows:
        snapshot_to_rows.setdefault(row["snapshot_id"], []).append(row)

    snapshot_ids = sorted(snapshot_to_rows.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(snapshot_ids)
    val_count = int(round(len(snapshot_ids) * float(val_ratio)))
    val_count = min(max(val_count, 1 if len(snapshot_ids) > 1 else 0), len(snapshot_ids))
    val_snapshot_ids = set(snapshot_ids[:val_count])

    train_rows: List[dict] = []
    val_rows: List[dict] = []
    for snapshot_id in snapshot_ids:
        target_list = val_rows if snapshot_id in val_snapshot_ids else train_rows
        target_list.extend(snapshot_to_rows[snapshot_id])
    return train_rows, val_rows
