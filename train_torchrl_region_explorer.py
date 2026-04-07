from __future__ import annotations

"""TorchRL 区域探索共享底座。

这里集中放训练与回放会复用的公共能力：
- 训练配置
- 环境构建
- rollout 与 PPO 更新
- 评估、日志与 checkpoint

这个模块不再直接提供 CLI 训练入口。实际入口由各自脚本负责：
- `train_torchrl_autonomy.py`
- `train_torchrl_intent_finetune.py`
- `train_torchrl_ccrl_*.py`
"""

import copy
import csv
import json
import math
import re
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, kl_divergence
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential
from tensordict.nn.probabilistic import InteractionType
from torchrl.modules import ProbabilisticActor
from torchrl.objectives import ClipPPOLoss, ValueEstimators
try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

from auto_explore_scenario import AutoExplore
from discrete_action_space import (
    ACTION_SPACE_NAME,
    NUM_DISCRETE_ACTIONS,
    adapt_legacy_action_head_parameter,
    batch_action_id_to_vector,
    iter_action_names,
)
from frontier_rescue import FrontierRescueManager
from region_explorer_models import (
    RegionExplorerModel,
    build_region_explorer_model,
)
from vmas.make_env import make_env


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MAP_DIR = PROJECT_ROOT / "CCRLMaps"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "runs"


PathLike = str | Path
MapFilesLike = PathLike | Sequence[PathLike]


class NullProgress:
    """当 `tqdm` 不可用或被禁用时提供一个空进度条实现。"""

    def update(self, n: int = 1):
        return None

    def set_postfix(self, *args, **kwargs):
        return None

    def close(self):
        return None

    def write(self, message: str):
        print(message)


def create_progress(
    total: int | None,
    desc: str,
    initial: int = 0,
    enabled: bool = True,
    unit: str = "update",
    leave: bool = True,
):
    """按需创建一个 `tqdm` 进度条。

    - `total` 为整数时：显示“有总量”的标准进度条；
    - `total` 为 `None` 时：显示“无总量”的持续进度条，只累计 update 数。
    """
    if (total is not None and total <= 0) or not enabled or tqdm is None:
        return NullProgress()
    return tqdm(
        total=total,
        desc=desc,
        initial=initial,
        leave=leave,
        dynamic_ncols=True,
        unit=unit,
    )


def format_duration(seconds: float | None) -> str:
    """把秒数格式化成更适合命令行阅读的时长字符串。"""
    if seconds is None or not math.isfinite(seconds):
        return "待定"
    total_seconds = max(0, int(round(seconds)))
    hours, remain = divmod(total_seconds, 3600)
    minutes, secs = divmod(remain, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def estimate_remaining_map_eta(
    historical_completed_maps: int,
    historical_elapsed_sec: float,
    current_run_mastered_map_seconds: Sequence[float],
    remaining_maps: int,
    fallback_current_map_elapsed_sec: float | None = None,
) -> float | None:
    """估算按地图训练时的剩余时间。

    估算策略尽量简单直观：
    - 优先用“已经学会的地图平均耗时”乘以“剩余地图数”；
    - 如果还没有任何学会的地图，就退化成用“当前地图已耗时”去粗略外推。
    """
    if remaining_maps <= 0:
        return 0.0

    completed_maps = historical_completed_maps + len(current_run_mastered_map_seconds)
    total_elapsed_sec = historical_elapsed_sec + float(sum(current_run_mastered_map_seconds))
    if completed_maps > 0 and total_elapsed_sec > 0:
        average_map_sec = total_elapsed_sec / float(completed_maps)
        return average_map_sec * float(remaining_maps)

    if fallback_current_map_elapsed_sec is not None and fallback_current_map_elapsed_sec > 0:
        return float(fallback_current_map_elapsed_sec) * float(remaining_maps)
    return None


def progress_write(progress, message: str):
    """在启用 `tqdm` 时安全输出日志，避免把进度条打乱。"""
    if tqdm is not None and not isinstance(progress, NullProgress):
        tqdm.write(message)
        return
    print(message)


def normalize_map_files(map_files: MapFilesLike) -> List[str]:
    """把“目录 / 单文件 / 文件列表”统一整理成 png 路径列表。"""
    supported_suffixes = {".png", ".npy"}

    def _collect_from_dir(path: Path) -> List[str]:
        return sorted(
            str(file_path)
            for file_path in path.iterdir()
            if file_path.is_file() and file_path.suffix.lower() in supported_suffixes
        )

    if isinstance(map_files, (str, Path)):
        path = Path(map_files)
        if path.is_dir():
            return _collect_from_dir(path)
        return [str(path)]

    normalized: List[str] = []
    for map_file in map_files:
        path = Path(map_file)
        if path.is_dir():
            normalized.extend(_collect_from_dir(path))
        else:
            normalized.append(str(path))
    return normalized


def select_numbered_map_files(
    map_files: MapFilesLike,
    start_num: int = 1,
    end_num: int = 0,
    map_prefix: str = "",
) -> List[str]:
    """按“前缀 + 数字编号”规则筛选并排序地图文件。

    这个函数主要服务你当前这种更“课程式”的实验组织方式：
    - 训练图名是 `1.png / 2.png / 3.png ...`；
    - 或者是 `img_10000.png / img_10001.png ...`；
    - 需要按照数字编号顺序读取，而不是按字符串字典序读成
      `1, 10, 100, 101, ...`。

    约定：
    - `start_num` 为起始编号，默认从 1 开始；
    - `end_num <= 0` 表示“不设上界”，一直读到最后；
    - `map_prefix` 为空时匹配 `num.png`；
    - `map_prefix='img_'` 时匹配 `img_num.png`。
    """
    normalized = normalize_map_files(map_files)
    if len(normalized) == 0:
        return []

    pattern = re.compile(
        rf"^{re.escape(map_prefix)}(\d+)\.(png|npy)$",
        flags=re.IGNORECASE,
    )
    selected: List[tuple[int, str]] = []
    for map_file in normalized:
        map_path = Path(map_file)
        matched = pattern.match(map_path.name)
        if matched is None:
            continue
        map_number = int(matched.group(1))
        if map_number < int(start_num):
            continue
        if int(end_num) > 0 and map_number > int(end_num):
            continue
        selected.append((map_number, str(map_path)))

    selected.sort(key=lambda item: item[0])
    return [file_path for _, file_path in selected]


def _parse_short_run_token_from_dirname(dirname: str) -> str | None:
    """把 `2026-03-22_20-01-35` 这种目录名转成 `260322_200135`。"""
    matched = re.match(r"^(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})$", dirname)
    if matched is None:
        return None
    year, month, day, hour, minute, second = matched.groups()
    return f"{year[2:]}{month}{day}_{hour}{minute}{second}"


def _checkpoint_update_from_filename(checkpoint_path: Path) -> int:
    """从 `phase_260322_200943_10.pt` 里解析出保存时的 update 序号。"""
    matched = re.search(r"_(\d+)\.pt$", checkpoint_path.name)
    if matched is None:
        return -1
    return int(matched.group(1))


def resolve_resume_checkpoint(
    search_root: Path,
    phase_name: str,
    resume_time: str,
) -> tuple[Path, Path]:
    """根据用户给的时间片段定位续训 checkpoint。

    搜索策略分两步：
    1. 先找“目录名包含该时间片段”或“某个 checkpoint 文件名包含该时间片段”的运行目录；
    2. 在该目录里优先选 `phase_latest.pt`，否则选 update 序号最大的归档 checkpoint。
    """
    if not search_root.exists():
        raise FileNotFoundError(f"Resume search root does not exist: {search_root}")

    candidate_run_dirs: List[Path] = []
    for run_dir in search_root.iterdir():
        if not run_dir.is_dir():
            continue
        if resume_time in run_dir.name:
            candidate_run_dirs.append(run_dir)
            continue
        matched_files = list(run_dir.glob(f"{phase_name}_*{resume_time}*.pt"))
        if not matched_files:
            matched_files = list((run_dir / "model").glob(f"{phase_name}_*{resume_time}*.pt"))
        if matched_files:
            candidate_run_dirs.append(run_dir)

    if len(candidate_run_dirs) == 0:
        raise FileNotFoundError(
            f"No run directory under {search_root} matches resume_time={resume_time}"
        )

    candidate_run_dirs = sorted(set(candidate_run_dirs))
    if len(candidate_run_dirs) > 1:
        run_names = ", ".join(run_dir.name for run_dir in candidate_run_dirs)
        raise RuntimeError(
            f"Found multiple run directories for resume_time={resume_time}: {run_names}"
        )

    run_dir = candidate_run_dirs[0]
    checkpoint_search_dirs = [run_dir / "model", run_dir]

    for checkpoint_dir in checkpoint_search_dirs:
        latest_checkpoint = checkpoint_dir / f"{phase_name}_latest.pt"
        if latest_checkpoint.exists():
            return latest_checkpoint, run_dir

    for checkpoint_dir in checkpoint_search_dirs:
        archived_checkpoints = sorted(
            checkpoint_dir.glob(f"{phase_name}_*.pt"),
            key=_checkpoint_update_from_filename,
        )
        archived_checkpoints = [
            checkpoint_path
            for checkpoint_path in archived_checkpoints
            if checkpoint_path.name not in {f"{phase_name}_best.pt", f"{phase_name}_latest.pt"}
        ]
        if archived_checkpoints:
            return archived_checkpoints[-1], run_dir

    for checkpoint_dir in checkpoint_search_dirs:
        best_checkpoint = checkpoint_dir / f"{phase_name}_best.pt"
        if best_checkpoint.exists():
            return best_checkpoint, run_dir

    raise FileNotFoundError(
        f"No usable checkpoint for phase={phase_name} found in {run_dir}"
    )


def infer_resume_state_from_metrics(
    metrics_csv: Path,
    train_map_files: Sequence[str],
) -> dict | None:
    """当旧 checkpoint 没有足够续训元数据时，尝试从 metrics.csv 推断。"""
    if not metrics_csv.exists():
        return None

    with metrics_csv.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) == 0:
        return None

    last_row = rows[-1]
    map_index = int(last_row.get("map_index", 0))
    map_mastered = int(float(last_row.get("map_mastered", 0))) > 0
    next_map_index = map_index + 1 if map_mastered else map_index
    next_map_index = min(max(next_map_index, 0), len(train_map_files))
    return {
        "frames": int(float(last_row.get("frames", 0))),
        "update_index": int(float(last_row.get("global_update", 0))),
        "best_score": float(last_row.get("checkpoint_score", 0.0)),
        "next_map_index": next_map_index,
        "elapsed_sec": float(last_row.get("elapsed_sec", 0.0)),
    }


@dataclass
class TrainConfig:
    """训练配置。

    这里把环境超参、奖励超参、PPO 超参、训练步数都放到一个 dataclass 里，
    这样：
    - 命令行解析后可以直接保存成 json；
    - 后续 checkpoint / 日志里也更容易追踪实验设置。
    """

    train_maps: str = str(DEFAULT_MAP_DIR)
    output_dir: str = str(DEFAULT_OUTPUT_DIR)
    device: str = "cuda"
    seed: int = 0
    num_envs: int = 8
    eval_num_envs: int = 32
    max_steps: int = 1000
    rollout_length: int = 64
    minibatch_size: int = 512
    ppo_epochs: int = 4
    learning_rate: float = 3e-4
    learning_rate_final: float = 3e-4
    learning_rate_anneal_updates: int = 0
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_clip: float = 0.2
    ppo_clip_final: float = 0.2
    ppo_clip_anneal_updates: int = 0
    entropy_coef: float = 0.001
    entropy_coef_final: float = 0.0002
    entropy_anneal_updates: int = 200
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    eval_interval_frames: int = 100_000
    map_mastery_success_rate: float = 0.90
    map_mastery_consecutive_evals: int = 2
    intent_mastery_goal_90_rate: float = 0.80
    use_wandb: bool = True
    wandb_project: str = "vmas-region-explorer"
    wandb_entity: str = ""
    wandb_run_name: str = ""
    wandb_tags: str = "graduate,vmas,exploration"
    wandb_mode: str = "online"
    use_tensorboard: bool = True
    tensorboard_subdir: str = "tensorboard"
    map_observation_size: int = 32
    local_map_extent_m: float = 4.0
    n_lidar_rays: int = 540
    lidar_range: float = 3.0
    mapping_lidar_range: float = 3.0
    lidar_range_min: float = 0.15
    lidar_scan_time: float = 0.07115714997053146
    substeps: int = 2
    dt: float = 0.05
    linear_speed_max: float = 1.5
    angular_speed_max: float = 2.0
    collision_force: float = 1200.0
    contact_margin: float = 0.01
    obstacle_inflation: float = 0.02
    map_cell_size: float = 0.6
    mapping_grid_scale: int = 10
    use_ccrl_map_format: bool = False
    random_init_pose: bool = True
    terminate_on_collision: bool = True
    mapping_ray_stride: int = 1
    mapping_update_interval: int = 1
    mapping_window_update_interval: int = 2
    exploration_reward_scale: float = 30.0
    goal_progress_reward_scale: float = 30.0
    goal_approach_reward_scale: float = 0.30
    goal_approach_reward_clip: float = 0.03
    goal_completion_threshold: float = 0.99
    goal_done_reward: float = 0.5
    map_completion_threshold: float = 0.99
    map_done_reward: float = 1.0
    no_progress_penalty: float = -0.005
    known_obstacle_clearance_threshold: float = 0.35
    known_obstacle_clearance_penalty_scale: float = 0.005
    known_obstacle_clearance_improvement_reward_scale: float = 0
    known_obstacle_clearance_improvement_clip: float = 0.05
    escape_reward_scale: float = 0.30
    escape_reward_clip: float = 0.05
    escape_reward_trigger_distance: float = 1.0
    unblock_bonus: float = 0.05
    blocked_penalty: float = 0.0
    collision_penalty: float = -0.5
    intervention_penalty: float = 0.0
    goal_timeout_steps: int = 100
    goal_approach_reset_distance: float = 0.10
    goal_min_component_cells: int = 64
    goal_min_angle_score: float = 0.40
    start_num: int = 1
    end_num: int = 0
    map_prefix: str = ""
    checkpoint_every_updates: int = 10
    anchor_init_policy: bool = False
    anchor_kl_coef: float = 0.0
    anchor_kl_coef_final: float = 0.0
    anchor_kl_anneal_updates: int = 0
    max_updates_per_map: int = 0
    map_early_stop_patience_evals: int = 0
    map_early_stop_min_delta: float = 0.0
    disable_tqdm: bool = False
    ccrl_fixed_spawn_row: int = 0
    ccrl_fixed_spawn_col: int = 0
    use_rescue: bool = False
    rescue_window_steps: int = 50
    rescue_completion_gain_threshold: float = 0.002
    rescue_timeout_steps: int = 128
    rescue_replan_interval_steps: int = 10
    rescue_cooldown_steps: int = 12
    rescue_min_component_cells: int = 64
    rescue_distance_weight: float = 0.55
    rescue_boundary_weight: float = 0.30
    rescue_size_weight: float = 0.15
    rescue_bc_weight: float = 1.0
    rescue_bc_weight_final: float = 0.25
    rescue_bc_anneal_updates: int = 2000
    rescue_buffer_capacity: int = 16384


class ActorWrapper(nn.Module):
    """给 TorchRL 包装一个只负责 actor 前向的模块。"""

    def __init__(self, model: RegionExplorerModel):
        super().__init__()
        self.model = model

    def forward(
        self,
        s_map: torch.Tensor,
        s_sensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """同时返回 `logits` 和兼容旧代码的 `action_logits`。

        当前这版 TorchRL 在 `ProbabilisticActor + Categorical` 里要求分布参数键名
        必须是 `logits`，否则会把 `action_logits=...` 原样传给 `Categorical`，
        进而报 `unexpected keyword argument 'action_logits'`。

        但我们现有的可视化、HITL、调试统计都在读 `action_logits`，所以这里直接
        输出两份同值张量：
        - `logits`：给 TorchRL 分布模块使用；
        - `action_logits`：给现有训练/可视化代码继续读取。
        """
        logits = self.model.actor_params(s_map, s_sensor)
        return logits, logits


class CriticWrapper(nn.Module):
    """给 TorchRL 包装一个只负责 critic 前向的模块。"""

    def __init__(self, model: RegionExplorerModel):
        super().__init__()
        self.model = model

    def forward(self, s_map: torch.Tensor, s_sensor: torch.Tensor) -> torch.Tensor:
        return self.model.value(s_map, s_sensor)



def normalize_action_id_tensor(action: torch.Tensor) -> torch.Tensor:
    """把动作张量统一整理成 long 类型的动作编号。"""
    action_tensor = action.to(dtype=torch.long)
    # 只压掉形如 [B, 1] / [T, B, 1] 这种“最后一维是单通道”的情况，
    # 不能把 batch_size=1 的 [1] 误压成标量，否则后续会把二维动作向量
    # 的最后一维错当成 batch 维，导致单环境可视化时出现 shape 混乱。
    if action_tensor.ndim > 1 and action_tensor.shape[-1] == 1:
        action_tensor = action_tensor.squeeze(-1)
    return action_tensor


def action_ids_to_env_actions(
    action_ids: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """把离散动作编号转换成环境执行的二维动作向量。"""
    normalized_ids = normalize_action_id_tensor(action_ids)
    return batch_action_id_to_vector(normalized_ids, dtype=dtype)


def logits_to_action_ids(
    action_logits: torch.Tensor,
    *,
    stochastic: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """根据 logits 采样或贪心选动作，并返回对应 log_prob。"""
    dist = Categorical(logits=action_logits)
    if stochastic:
        action_ids = dist.sample()
    else:
        action_ids = torch.argmax(action_logits, dim=-1)
    action_ids = normalize_action_id_tensor(action_ids)
    log_prob = dist.log_prob(action_ids)
    return action_ids, log_prob


def action_logits_entropy(action_logits: torch.Tensor) -> torch.Tensor:
    """计算离散策略的熵。"""
    return Categorical(logits=action_logits).entropy()


def default_train_config() -> TrainConfig:
    """返回一份共享默认训练配置。"""
    return TrainConfig()


def default_train_config_dict() -> dict:
    """返回共享默认训练配置的字典形式。"""
    return asdict(default_train_config())

def train_config_from_dict(config_data: dict) -> TrainConfig:
    """把任意配置字典安全地恢复成 `TrainConfig`。

    恢复规则：
    - 先用当前代码版本的默认值补齐所有字段；
    - 再用传入字典里同名字段覆盖；
    - 这样老版本 run/config 就算少了新字段，也能继续被加载。
    """
    merged_config = default_train_config_dict()
    train_field_names = {field.name for field in fields(TrainConfig)}
    for key, value in dict(config_data).items():
        if key in train_field_names:
            merged_config[key] = value
    if "mapping_lidar_range" not in config_data:
        merged_config["mapping_lidar_range"] = merged_config["lidar_range"]
    merged_config["map_observation_size"] = 32
    return TrainConfig(**merged_config)


def make_env_kwargs(
    cfg: TrainConfig,
    random_init_pose_override: bool | None = None,
) -> dict:
    """把配置对象里的环境相关超参整理成场景构造参数。"""
    random_init_pose = (
        cfg.random_init_pose
        if random_init_pose_override is None
        else bool(random_init_pose_override)
    )
    return {
        "map_observation_size": cfg.map_observation_size,
        "local_map_extent_m": cfg.local_map_extent_m,
        # 这里把“出生位姿是否随机”做成显式开关：
        # - True：每次 reset 都随机位置和朝向；
        # - False：固定在地图 PNG 里机器人标记点附近的默认出生位姿。
        "random_init_pos": random_init_pose,
        "random_init_rot": random_init_pose,
        "agent_spawn_noise": 0.0,
        "linear_speed_max": cfg.linear_speed_max,
        "angular_speed_max": cfg.angular_speed_max,
        "n_lidar_rays": cfg.n_lidar_rays,
        "lidar_range": cfg.lidar_range,
        "mapping_lidar_range": cfg.mapping_lidar_range,
        "lidar_range_min": cfg.lidar_range_min,
        "lidar_scan_time": cfg.lidar_scan_time,
        "substeps": cfg.substeps,
        "dt": cfg.dt,
        "collision_force": cfg.collision_force,
        "contact_margin": cfg.contact_margin,
        "obstacle_inflation": cfg.obstacle_inflation,
        "mapping_grid_scale": cfg.mapping_grid_scale,
        "mapping_ray_stride": cfg.mapping_ray_stride,
        "mapping_update_interval": cfg.mapping_update_interval,
        "mapping_window_update_interval": cfg.mapping_window_update_interval,
        "exploration_reward_scale": cfg.exploration_reward_scale,
        "goal_progress_reward_scale": cfg.goal_progress_reward_scale,
        "goal_approach_reward_scale": cfg.goal_approach_reward_scale,
        "goal_approach_reward_clip": cfg.goal_approach_reward_clip,
        "goal_completion_threshold": cfg.goal_completion_threshold,
        "goal_done_reward": cfg.goal_done_reward,
        "map_completion_threshold": cfg.map_completion_threshold,
        "map_done_reward": cfg.map_done_reward,
        "no_progress_penalty": cfg.no_progress_penalty,
        "known_obstacle_clearance_threshold": cfg.known_obstacle_clearance_threshold,
        "known_obstacle_clearance_penalty_scale": cfg.known_obstacle_clearance_penalty_scale,
        "known_obstacle_clearance_improvement_reward_scale": cfg.known_obstacle_clearance_improvement_reward_scale,
        "known_obstacle_clearance_improvement_clip": cfg.known_obstacle_clearance_improvement_clip,
        "escape_reward_scale": cfg.escape_reward_scale,
        "escape_reward_clip": cfg.escape_reward_clip,
        "escape_reward_trigger_distance": cfg.escape_reward_trigger_distance,
        "unblock_bonus": cfg.unblock_bonus,
        "blocked_penalty": cfg.blocked_penalty,
        "collision_penalty": cfg.collision_penalty,
        "intervention_penalty": cfg.intervention_penalty,
        "goal_timeout_steps": cfg.goal_timeout_steps,
        "goal_approach_reset_distance": cfg.goal_approach_reset_distance,
        "goal_min_component_cells": cfg.goal_min_component_cells,
        "goal_min_angle_score": cfg.goal_min_angle_score,
        "shared_rew": False,
        "terminate_on_collision": cfg.terminate_on_collision,
        "terminate_on_success": True,
    }


def make_auto_explore_scenario(
    map_file: str | Sequence[str],
    cfg: TrainConfig,
) -> AutoExplore:
    """按统一配置构建地图场景。"""
    return AutoExplore(
        map_file,
        map_cell_size=cfg.map_cell_size,
        use_ccrl_map_format=cfg.use_ccrl_map_format,
        ccrl_fixed_spawn_row=cfg.ccrl_fixed_spawn_row,
        ccrl_fixed_spawn_col=cfg.ccrl_fixed_spawn_col,
    )


def build_modules(cfg: TrainConfig, device: torch.device):
    """构建模型、策略分布、PPO loss 和优化器。

    这里的关键点：
    - actor 输出 9 维离散动作 logits；
    - critic 直接输出 `state_value`；
    - GAE 和 PPO clipping 都交给 TorchRL 的 loss 模块处理。
    """
    model = build_region_explorer_model().to(device)
    actor_network = TensorDictModule(
        ActorWrapper(model),
        in_keys=["s_map", "s_sensor"],
        out_keys=["logits", "action_logits"],
    )
    policy = ProbabilisticActor(
        module=actor_network,
        in_keys=["logits"],
        out_keys=["action"],
        distribution_class=Categorical,
        default_interaction_type=InteractionType.RANDOM,
        return_log_prob=True,
        log_prob_key="log_prob",
    )
    critic = TensorDictModule(
        CriticWrapper(model),
        in_keys=["s_map", "s_sensor"],
        out_keys=["state_value"],
    )
    loss_module = ClipPPOLoss(
        actor=policy,
        critic=critic,
        clip_epsilon=cfg.ppo_clip,
        entropy_coeff=cfg.entropy_coef,
        critic_coeff=cfg.value_coef,
        normalize_advantage=False,
    )
    loss_module.set_keys(
        # 这里要特别注意 TorchRL 的 key 约定：
        # rollout 数据里，reward / done / terminated 实际存放在 `next` 子节点下，
        # 也就是 `td["next", "reward"]` 这种结构。
        #
        # 但是 `GAE.forward()` 内部会自动再去取
        # `tensordict.get(("next", self.tensor_keys.reward))`，
        # 所以这里如果把 key 配成 `("next", "reward")`，TorchRL 会错误地查找
        # `("next", ("next", "reward"))`，最终拿到 None，随后在读取
        # `reward.device` 时直接报错。
        #
        # 因此这里必须只写裸 key：`reward` / `done` / `terminated`。
        reward="reward",
        action="action",
        done="done",
        terminated="terminated",
        advantage="advantage",
        value_target="value_target",
        value="state_value",
        sample_log_prob="log_prob",
    )
    loss_module.make_value_estimator(
        ValueEstimators.GAE,
        gamma=cfg.gamma,
        lmbda=cfg.gae_lambda,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    return model, actor_network, policy, loss_module, optimizer


def compute_linear_schedule_value(
    start: float,
    final: float,
    anneal_updates: int,
    global_update: int,
) -> float:
    """按 PPO 更新次数做线性退火。"""
    if anneal_updates <= 0 or math.isclose(start, final):
        return start
    progress = min(max(global_update - 1, 0) / float(anneal_updates), 1.0)
    return start + (final - start) * progress


def compute_learning_rate(cfg: TrainConfig, global_update: int) -> float:
    return compute_linear_schedule_value(
        start=float(cfg.learning_rate),
        final=float(cfg.learning_rate_final),
        anneal_updates=int(cfg.learning_rate_anneal_updates),
        global_update=global_update,
    )


def compute_ppo_clip(cfg: TrainConfig, global_update: int) -> float:
    return compute_linear_schedule_value(
        start=float(cfg.ppo_clip),
        final=float(cfg.ppo_clip_final),
        anneal_updates=int(cfg.ppo_clip_anneal_updates),
        global_update=global_update,
    )


def compute_entropy_coef(cfg: TrainConfig, global_update: int) -> float:
    """按 PPO 更新次数对熵系数做线性退火。"""
    return compute_linear_schedule_value(
        start=float(cfg.entropy_coef),
        final=float(cfg.entropy_coef_final),
        anneal_updates=int(cfg.entropy_anneal_updates),
        global_update=global_update,
    )


def compute_anchor_kl_coef(cfg: TrainConfig, global_update: int) -> float:
    """按 PPO 更新次数对参考策略 KL 系数做线性退火。"""
    return compute_linear_schedule_value(
        start=float(cfg.anchor_kl_coef),
        final=float(cfg.anchor_kl_coef_final),
        anneal_updates=int(cfg.anchor_kl_anneal_updates),
        global_update=global_update,
    )


def compute_rescue_bc_weight(cfg: TrainConfig, global_update: int) -> float:
    """按更新次数退火 rescue teacher 的 BC 权重。"""
    return compute_linear_schedule_value(
        start=float(cfg.rescue_bc_weight),
        final=float(cfg.rescue_bc_weight_final),
        anneal_updates=int(cfg.rescue_bc_anneal_updates),
        global_update=global_update,
    )


def set_optimizer_learning_rate(
    optimizer: torch.optim.Optimizer,
    learning_rate: float,
):
    """把当前实际学习率写回 optimizer。"""
    for param_group in optimizer.param_groups:
        param_group["lr"] = float(learning_rate)


def set_loss_entropy_coef(loss_module: ClipPPOLoss, entropy_coef: float):
    """兼容 TorchRL 里熵系数可能是 float 或 tensor 两种情况。"""
    current_value = getattr(loss_module, "entropy_coeff", None)
    if isinstance(current_value, torch.Tensor):
        with torch.no_grad():
            current_value.fill_(float(entropy_coef))
    else:
        loss_module.entropy_coeff = float(entropy_coef)


def set_loss_clip_epsilon(loss_module: ClipPPOLoss, clip_epsilon: float):
    """兼容 TorchRL 里 clip_epsilon 是 buffer tensor 的情况。"""
    current_value = getattr(loss_module, "clip_epsilon", None)
    if isinstance(current_value, torch.Tensor):
        with torch.no_grad():
            current_value.fill_(float(clip_epsilon))
    else:
        loss_module.clip_epsilon = float(clip_epsilon)


def make_single_map_env(
    map_file: str,
    cfg: TrainConfig,
    device: str,
    num_envs: int,
    seed: int,
    random_init_pose_override: bool | None = None,
):
    """构建“单张地图 + VMAS 原生并行”的环境。"""
    return make_env(
        scenario=make_auto_explore_scenario(map_file, cfg),
        num_envs=num_envs,
        device=device,
        continuous_actions=True,
        max_steps=cfg.max_steps,
        terminated_truncated=False,
        seed=seed,
        dict_spaces=False,
        **make_env_kwargs(
            cfg,
            random_init_pose_override=random_init_pose_override,
        ),
    )


def make_multi_map_env(
    map_files: Sequence[str],
    cfg: TrainConfig,
    device: str,
    num_envs: int,
    seed: int,
    random_init_pose_override: bool | None = None,
):
    if len(map_files) == 0:
        raise ValueError("make_multi_map_env requires at least one map")
    return make_env(
        scenario=make_auto_explore_scenario(list(map_files), cfg),
        num_envs=num_envs,
        device=device,
        continuous_actions=True,
        max_steps=cfg.max_steps,
        terminated_truncated=False,
        seed=seed,
        dict_spaces=False,
        **make_env_kwargs(
            cfg,
            random_init_pose_override=random_init_pose_override,
        ),
    )


def close_env(env):
    """尽量优雅地关闭 viewer，避免重复建环境时资源泄漏。"""
    viewer = getattr(env, "viewer", None)
    if viewer is not None:
        try:
            viewer.close()
        except Exception:
            pass


def extract_agent_obs(obs) -> Dict[str, torch.Tensor]:
    """从 VMAS 原生返回值里提取单机器人观测。"""
    agent_obs = obs[0]
    return {
        "s_map": agent_obs["s_map"].detach().clone(),
        "s_sensor": agent_obs["s_sensor"].detach().clone(),
    }


def extract_agent_info(info) -> Dict[str, torch.Tensor]:
    """从 VMAS 原生返回值里提取单机器人 info。"""
    agent_info = info[0]
    result: Dict[str, torch.Tensor] = {}
    for key, value in agent_info.items():
        if isinstance(value, torch.Tensor):
            result[key] = value.detach().clone()
        else:
            result[key] = torch.as_tensor(value)
    return result


def read_current_obs(env) -> Dict[str, torch.Tensor]:
    """在不推进物理步的情况下，直接读取当前 batched 观测。"""
    obs = env.get_from_scenario(
        get_observations=True,
        get_rewards=False,
        get_infos=False,
        get_dones=False,
    )[0]
    return extract_agent_obs(obs)


def set_control_context(
    env,
    *,
    policy_action: torch.Tensor,
    executed_action: torch.Tensor,
    intervention_mask: torch.Tensor | None = None,
):
    """把策略动作与实际执行动作写回 scenario。"""
    zero_action = torch.zeros_like(executed_action)
    if intervention_mask is None:
        intervention_mask = torch.zeros(
            executed_action.shape[0],
            device=executed_action.device,
            dtype=torch.bool,
        )
    else:
        intervention_mask = intervention_mask.to(
            device=executed_action.device,
            dtype=torch.bool,
        )
    expert_action = torch.where(
        intervention_mask.unsqueeze(-1),
        executed_action,
        zero_action,
    )
    env.scenario.set_control_context(
        policy_action=policy_action,
        executed_action=executed_action,
        human_action=expert_action,
        intervention_mask=intervention_mask,
    )


def set_policy_control_context(env, action: torch.Tensor):
    """把“策略输出 = 实际执行动作”的上下文写回 scenario。"""
    set_control_context(
        env,
        policy_action=action,
        executed_action=action,
    )


def reset_done_envs(env, done_flags: torch.Tensor) -> Dict[str, torch.Tensor] | None:
    """只重置已经结束的 batch 子环境。"""
    done_indices = torch.nonzero(done_flags, as_tuple=False).flatten().tolist()
    if len(done_indices) == 0:
        return None
    for env_index in done_indices:
        env.reset_at(int(env_index), return_observations=False)
    return read_current_obs(env)


def _invalid_env_mask_from_tensors(*tensors: torch.Tensor) -> torch.Tensor | None:
    """统计哪些并行环境里出现了非有限值（NaN / Inf）。"""
    combined_mask: torch.Tensor | None = None
    for tensor in tensors:
        if tensor is None:
            continue
        finite_mask = torch.isfinite(tensor)
        if finite_mask.ndim == 0:
            continue
        env_mask = ~finite_mask.reshape(finite_mask.shape[0], -1).all(dim=1)
        combined_mask = env_mask if combined_mask is None else (combined_mask | env_mask)
    return combined_mask


def reset_selected_envs(
    env,
    env_mask: torch.Tensor | None,
    reason: str,
) -> Dict[str, torch.Tensor] | None:
    """把出现异常的并行环境单独 reset，并返回最新观测。"""
    if env_mask is None:
        return None
    env_indices = torch.nonzero(env_mask, as_tuple=False).reshape(-1)
    if env_indices.numel() == 0:
        return None
    for env_index in env_indices.tolist():
        env.reset_at(int(env_index), return_observations=False)
    print(
        json.dumps(
            {
                "event": "reset_invalid_envs",
                "reason": reason,
                "env_indices": [int(index) for index in env_indices.tolist()],
            },
            ensure_ascii=False,
        )
    )
    return read_current_obs(env)


def obs_to_tensordict(obs: Dict[str, torch.Tensor], device: torch.device) -> TensorDict:
    """把普通 python 字典观测转换成 TorchRL 习惯的 `TensorDict`。"""
    batch_size = obs["s_map"].shape[0]
    return TensorDict(
        {
            "s_map": obs["s_map"].to(device=device, dtype=torch.float32),
            "s_sensor": obs["s_sensor"].to(device=device, dtype=torch.float32),
        },
        batch_size=[batch_size],
        device=device,
    )


def _snapshot_training_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> tuple[dict, dict]:
    """保存一次 PPO 更新前的模型与优化器状态。"""
    model_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    optimizer_state = copy.deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def _restore_training_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    model_state: dict,
    optimizer_state: dict,
):
    """将模型与优化器恢复到更新前快照。"""
    model.load_state_dict(model_state)
    optimizer.load_state_dict(optimizer_state)


def _module_parameters_all_finite(module: nn.Module) -> bool:
    """检查模块参数是否全部为有限值。"""
    for parameter in module.parameters():
        if not torch.isfinite(parameter).all():
            return False
    return True


def _module_gradients_all_finite(module: nn.Module) -> bool:
    """检查模块梯度是否全部为有限值。"""
    for parameter in module.parameters():
        if parameter.grad is None:
            continue
        if not torch.isfinite(parameter.grad).all():
            return False
    return True


def deterministic_action(
    actor_network: TensorDictSequential,
    obs: Dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """评估时使用确定性动作。

    做法是直接取 actor 的 `loc`，再过一层 `tanh`。
    这样可以避免评估结果被采样噪声干扰。
    """
    td = obs_to_tensordict(obs, device)
    with torch.no_grad():
        td = actor_network(td)
        action_ids, _ = logits_to_action_ids(
            td["action_logits"],
            stochastic=False,
        )
        return action_ids_to_env_actions(action_ids)


def build_rollout_tensordict(
    rollout: Dict[str, List[torch.Tensor]],
    device: torch.device,
) -> TensorDict:
    """把手工收集的 rollout 列表整理成 TorchRL loss 能直接吃的批数据。"""
    time_steps = len(rollout["s_map"])
    batch_size = rollout["s_map"][0].shape[0]
    next_td = TensorDict(
        {
            "s_map": torch.stack(rollout["next_s_map"], dim=0),
            "s_sensor": torch.stack(rollout["next_s_sensor"], dim=0),
            "reward": torch.stack(rollout["reward"], dim=0).unsqueeze(-1),
            "done": torch.stack(rollout["done"], dim=0).unsqueeze(-1),
            "terminated": torch.stack(rollout["done"], dim=0).unsqueeze(-1),
        },
        batch_size=[time_steps, batch_size],
        device=device,
    )
    return TensorDict(
        {
            "s_map": torch.stack(rollout["s_map"], dim=0),
            "s_sensor": torch.stack(rollout["s_sensor"], dim=0),
            "action": torch.stack(rollout["action"], dim=0),
            "log_prob": torch.stack(rollout["log_prob"], dim=0),
            "intervention_mask": torch.stack(rollout["intervention_mask"], dim=0),
            "next": next_td,
        },
        batch_size=[time_steps, batch_size],
        device=device,
    )


def sample_episode_intent_steps(
    max_steps: int,
    rng: np.random.Generator,
) -> List[int]:
    """为一个 episode 生成 synthetic intent 注入时刻。

    规则对应我们确定的课程设定：
    - 0 / 1 / 2 次意图，概率分别是 0.25 / 0.50 / 0.25；
    - 第一次意图出现在一个短暂自主探索阶段之后；
    - 第二次意图若存在，则比第一次晚一段时间。
    """
    intent_count = int(rng.choice([0, 1, 2], p=[0.25, 0.50, 0.25]))
    if intent_count == 0:
        return []

    upper = min(151, max_steps)
    if upper <= 50:
        return []
    first_step = int(rng.integers(50, upper))
    steps = [first_step]
    if intent_count == 2:
        second_step = first_step + int(rng.integers(120, 241))
        if second_step < max_steps:
            steps.append(second_step)
    return steps


def reset_episode_schedules(
    num_envs: int,
    max_steps: int,
    rng: np.random.Generator,
    intent_enabled: bool,
) -> List[dict]:
    """为每个并行环境初始化“本 episode 的意图时间表”。"""
    schedules: List[dict] = []
    for _ in range(num_envs):
        steps = sample_episode_intent_steps(max_steps, rng) if intent_enabled else []
        schedules.append({"steps": steps, "step_index": 0, "episode_step": 0})
    return schedules


def maybe_inject_synthetic_goals(
    env,
    schedules: List[dict],
    rng: np.random.Generator,
    intent_enabled: bool,
):
    """如果当前步恰好命中时间表，就向对应子环境注入 synthetic goal。"""
    if not intent_enabled:
        return
    for env_index, schedule in enumerate(schedules):
        if schedule["step_index"] >= len(schedule["steps"]):
            continue
        if schedule["episode_step"] != schedule["steps"][schedule["step_index"]]:
            continue
        env.scenario.sample_synthetic_goal(env_index, rng)
        schedule["step_index"] += 1


def record_episode_progress(
    schedules: List[dict],
    done_flags: torch.Tensor,
    max_steps: int,
    rng: np.random.Generator,
    intent_enabled: bool,
):
    """维护每个并行环境的 episode 内部时钟。"""
    for env_index, schedule in enumerate(schedules):
        if bool(done_flags[env_index].item()):
            # 某个子环境 episode 结束后，给它重新生成下一局的意图时间表。
            new_steps = sample_episode_intent_steps(max_steps, rng) if intent_enabled else []
            schedule["steps"] = new_steps
            schedule["step_index"] = 0
            schedule["episode_step"] = 0
        else:
            schedule["episode_step"] += 1


def ppo_update(
    batch: TensorDict,
    model: nn.Module,
    loss_module: ClipPPOLoss,
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
    device: torch.device,
    reference_model: nn.Module | None = None,
    anchor_kl_coef: float = 0.0,
    rescue_manager: FrontierRescueManager | None = None,
    global_update: int = 1,
) -> dict:
    """执行一次 PPO 更新。

    流程是：
    1. 先用 TorchRL 的 value estimator 把 advantage / value target 算出来；
    2. 再把 `[T, B, ...]` 的 rollout 展平；
    3. 做多轮 epoch + 随机小批量更新。
    """
    snapshot_model_state, snapshot_optimizer_state = _snapshot_training_state(
        model=model,
        optimizer=optimizer,
    )
    with torch.no_grad():
        loss_module.value_estimator(
            batch,
            params=loss_module.critic_network_params,
            target_params=loss_module.target_critic_network_params,
        )

    flat_batch = batch.reshape(-1)
    raw_total_samples = int(flat_batch.batch_size[0])
    intervention_mask_values = flat_batch.get("intervention_mask", None)
    if intervention_mask_values is not None:
        intervention_mask_values = intervention_mask_values.reshape(-1).to(dtype=torch.bool)
        intervention_samples = int(intervention_mask_values.sum().item())
        valid_indices = torch.nonzero(
            ~intervention_mask_values,
            as_tuple=False,
        ).reshape(-1)
        flat_batch = flat_batch[valid_indices]
    else:
        intervention_samples = 0
    total_samples = int(flat_batch.batch_size[0])
    expected_minibatches = int(
        cfg.ppo_epochs * math.ceil(total_samples / float(max(1, cfg.minibatch_size)))
    ) if total_samples > 0 else 0
    rescue_bc_weight = (
        compute_rescue_bc_weight(cfg, global_update)
        if rescue_manager is not None and len(rescue_manager.buffer) > 0
        else 0.0
    )
    metrics = {
        "loss_objective": [],
        "loss_critic": [],
        "loss_entropy": [],
        "loss_anchor_kl": [],
        "loss_rescue_bc": [],
        "mean_anchor_kl": [],
        "loss_total": [],
        "approx_kl": [],
        "clip_fraction": [],
        "entropy_mean": [],
        "ess": [],
        "ratio_mean": [],
        "ratio_std": [],
        "explained_variance": [],
        "value_clip_fraction": [],
        "value_pred_mean": [],
        "value_target_mean": [],
        "grad_norm": [],
    }
    applied_minibatches = 0

    advantage_values = flat_batch.get("advantage", None)
    value_target_values = flat_batch.get("value_target", None)
    if advantage_values is not None:
        advantage_values = advantage_values.reshape(-1)
    if value_target_values is not None:
        value_target_values = value_target_values.reshape(-1)
    overall_advantage_mean = (
        float(advantage_values.mean().item())
        if advantage_values is not None and advantage_values.numel() > 0
        else 0.0
    )
    overall_advantage_std = (
        float(advantage_values.to(dtype=torch.float32).std(unbiased=False).item())
        if advantage_values is not None and advantage_values.numel() > 0
        else 0.0
    )
    overall_return_mean = (
        float(value_target_values.mean().item())
        if value_target_values is not None and value_target_values.numel() > 0
        else 0.0
    )
    overall_return_std = (
        float(value_target_values.to(dtype=torch.float32).std(unbiased=False).item())
        if value_target_values is not None and value_target_values.numel() > 0
        else 0.0
    )

    def rollback_and_report(reason: str) -> dict:
        """当本次更新出现 NaN / Inf 时，整轮回滚到更新前状态。"""
        _restore_training_state(
            model=model,
            optimizer=optimizer,
            model_state=snapshot_model_state,
            optimizer_state=snapshot_optimizer_state,
        )
        print(
            json.dumps(
                {
                    "event": "skip_non_finite_ppo_update",
                    "reason": reason,
                    "applied_minibatches": applied_minibatches,
                    "total_samples": int(total_samples),
                    "raw_total_samples": int(raw_total_samples),
                    "intervention_samples": int(intervention_samples),
                },
                ensure_ascii=False,
            )
        )
        return {
            "loss_objective": 0.0,
            "loss_critic": 0.0,
            "loss_entropy": 0.0,
            "loss_anchor_kl": 0.0,
            "loss_rescue_bc": 0.0,
            "mean_anchor_kl": 0.0,
            "loss_total": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
            "entropy_mean": 0.0,
            "ess": 0.0,
            "ratio_mean": 0.0,
            "ratio_std": 0.0,
            "explained_variance": 0.0,
            "value_clip_fraction": 0.0,
            "value_pred_mean": 0.0,
            "value_target_mean": 0.0,
            "advantage_mean": 0.0,
            "advantage_std": 0.0,
            "return_mean": 0.0,
            "return_std": 0.0,
            "grad_norm": 0.0,
            "ppo_samples": int(total_samples),
            "raw_total_samples": int(raw_total_samples),
            "intervention_samples": int(intervention_samples),
            "rescue_bc_weight": float(rescue_bc_weight),
            "rescue_buffer_size": int(len(rescue_manager.buffer)) if rescue_manager is not None else 0,
            "update_skipped": 1,
            "applied_minibatches": applied_minibatches,
            "expected_minibatches": expected_minibatches,
        }

    if (
        total_samples <= 0
        and rescue_manager is not None
        and len(rescue_manager.buffer) > 0
        and rescue_bc_weight > 0.0
    ):
        expected_minibatches = int(cfg.ppo_epochs)
        for _ in range(cfg.ppo_epochs):
            bc_batch = rescue_manager.buffer.sample(
                batch_size=max(1, cfg.minibatch_size),
                device=device,
            )
            rescue_logits = model.actor_params(
                bc_batch["s_map"],
                bc_batch["s_sensor"],
            )
            rescue_bc_loss = F.cross_entropy(
                rescue_logits,
                bc_batch["action"],
            )
            if not torch.isfinite(rescue_bc_loss).all():
                return rollback_and_report("non_finite_rescue_bc_only")
            total_loss = float(rescue_bc_weight) * rescue_bc_loss
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            if not _module_gradients_all_finite(model):
                optimizer.zero_grad(set_to_none=True)
                return rollback_and_report("non_finite_gradients_bc_only")
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg.max_grad_norm,
            )
            optimizer.step()
            if not _module_parameters_all_finite(model):
                return rollback_and_report("non_finite_parameters_after_bc_only_step")
            metrics["loss_rescue_bc"].append(float(rescue_bc_loss.item()))
            metrics["loss_total"].append(float(total_loss.item()))
            metrics["grad_norm"].append(float(torch.as_tensor(grad_norm).item()))
            applied_minibatches += 1

    for _ in range(cfg.ppo_epochs):
        # 每个 epoch 都重新打乱样本，避免固定顺序带来偏差。
        if total_samples <= 0:
            break
        permutation = torch.randperm(total_samples, device=device)
        for start_index in range(0, total_samples, cfg.minibatch_size):
            batch_indices = permutation[start_index : start_index + cfg.minibatch_size]
            minibatch = flat_batch[batch_indices]
            loss_vals = loss_module(minibatch)
            total_loss = torch.zeros((), device=device)
            for key in (
                "loss_objective",
                "loss_critic",
                "loss_entropy",
                "loss_anchor_kl",
                "mean_anchor_kl",
            ):
                if key in loss_vals.keys():
                    loss_value = loss_vals[key]
                    if not torch.isfinite(loss_value).all():
                        return rollback_and_report(f"non_finite_{key}")
                    metrics[key].append(float(loss_value.item()))
                    total_loss = total_loss + loss_value
            if "kl_approx" in loss_vals.keys():
                metrics["approx_kl"].append(float(loss_vals["kl_approx"].item()))
            if "clip_fraction" in loss_vals.keys():
                metrics["clip_fraction"].append(float(loss_vals["clip_fraction"].item()))
            if "entropy" in loss_vals.keys():
                metrics["entropy_mean"].append(float(loss_vals["entropy"].item()))
            if "ESS" in loss_vals.keys():
                metrics["ess"].append(float(loss_vals["ESS"].item()))
            if "explained_variance" in loss_vals.keys():
                metrics["explained_variance"].append(
                    float(loss_vals["explained_variance"].item())
                )
            if "value_clip_fraction" in loss_vals.keys():
                metrics["value_clip_fraction"].append(
                    float(loss_vals["value_clip_fraction"].item())
                )
            with torch.no_grad():
                action_ids = normalize_action_id_tensor(minibatch["action"])
                current_logits = model.actor_params(
                    minibatch["s_map"],
                    minibatch["s_sensor"],
                )
                current_dist = Categorical(logits=current_logits)
                current_log_prob = current_dist.log_prob(action_ids)
                old_log_prob = minibatch["log_prob"].reshape_as(current_log_prob)
                ratio = torch.exp(current_log_prob - old_log_prob)
                metrics["ratio_mean"].append(float(ratio.mean().item()))
                metrics["ratio_std"].append(
                    float(ratio.to(dtype=torch.float32).std(unbiased=False).item())
                )
                current_values = model.value(
                    minibatch["s_map"],
                    minibatch["s_sensor"],
                ).reshape(-1)
                metrics["value_pred_mean"].append(float(current_values.mean().item()))
                if "value_target" in minibatch.keys():
                    minibatch_value_target = minibatch["value_target"].reshape(-1)
                    metrics["value_target_mean"].append(
                        float(minibatch_value_target.mean().item())
                    )
            if reference_model is not None and anchor_kl_coef > 0.0:
                current_logits = model.actor_params(
                    minibatch["s_map"],
                    minibatch["s_sensor"],
                )
                with torch.no_grad():
                    reference_logits = reference_model.actor_params(
                        minibatch["s_map"],
                        minibatch["s_sensor"],
                    )
                anchor_kl = kl_divergence(
                    Categorical(logits=reference_logits),
                    Categorical(logits=current_logits),
                ).mean()
                if not torch.isfinite(anchor_kl).all():
                    return rollback_and_report("non_finite_anchor_kl")
                weighted_anchor_kl = anchor_kl * float(anchor_kl_coef)
                if not torch.isfinite(weighted_anchor_kl).all():
                    return rollback_and_report("non_finite_weighted_anchor_kl")
                metrics["mean_anchor_kl"].append(float(anchor_kl.item()))
                metrics["loss_anchor_kl"].append(float(weighted_anchor_kl.item()))
                total_loss = total_loss + weighted_anchor_kl
            if rescue_manager is not None and len(rescue_manager.buffer) > 0 and rescue_bc_weight > 0.0:
                bc_batch = rescue_manager.buffer.sample(
                    batch_size=max(1, cfg.minibatch_size),
                    device=device,
                )
                rescue_logits = model.actor_params(
                    bc_batch["s_map"],
                    bc_batch["s_sensor"],
                )
                rescue_bc_loss = F.cross_entropy(
                    rescue_logits,
                    bc_batch["action"],
                )
                if not torch.isfinite(rescue_bc_loss).all():
                    return rollback_and_report("non_finite_rescue_bc")
                metrics["loss_rescue_bc"].append(float(rescue_bc_loss.item()))
                total_loss = total_loss + float(rescue_bc_weight) * rescue_bc_loss
            if not torch.isfinite(total_loss).all():
                return rollback_and_report("non_finite_total_loss")
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            if not _module_gradients_all_finite(model):
                optimizer.zero_grad(set_to_none=True)
                return rollback_and_report("non_finite_gradients")
            # 标准 PPO 梯度裁剪，防止更新爆炸。
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg.max_grad_norm,
            )
            metrics["grad_norm"].append(float(torch.as_tensor(grad_norm).item()))
            metrics["loss_total"].append(float(total_loss.item()))
            optimizer.step()
            if not _module_parameters_all_finite(model):
                return rollback_and_report("non_finite_parameters_after_step")
            applied_minibatches += 1

    return {
        "loss_objective": float(np.mean(metrics["loss_objective"])) if metrics["loss_objective"] else 0.0,
        "loss_critic": float(np.mean(metrics["loss_critic"])) if metrics["loss_critic"] else 0.0,
        "loss_entropy": float(np.mean(metrics["loss_entropy"])) if metrics["loss_entropy"] else 0.0,
        "loss_anchor_kl": float(np.mean(metrics["loss_anchor_kl"])) if metrics["loss_anchor_kl"] else 0.0,
        "loss_rescue_bc": float(np.mean(metrics["loss_rescue_bc"])) if metrics["loss_rescue_bc"] else 0.0,
        "mean_anchor_kl": float(np.mean(metrics["mean_anchor_kl"])) if metrics["mean_anchor_kl"] else 0.0,
        "loss_total": float(np.mean(metrics["loss_total"])) if metrics["loss_total"] else 0.0,
        "approx_kl": float(np.mean(metrics["approx_kl"])) if metrics["approx_kl"] else 0.0,
        "clip_fraction": float(np.mean(metrics["clip_fraction"])) if metrics["clip_fraction"] else 0.0,
        "entropy_mean": float(np.mean(metrics["entropy_mean"])) if metrics["entropy_mean"] else 0.0,
        "ess": float(np.mean(metrics["ess"])) if metrics["ess"] else 0.0,
        "ratio_mean": float(np.mean(metrics["ratio_mean"])) if metrics["ratio_mean"] else 0.0,
        "ratio_std": float(np.mean(metrics["ratio_std"])) if metrics["ratio_std"] else 0.0,
        "explained_variance": float(np.mean(metrics["explained_variance"])) if metrics["explained_variance"] else 0.0,
        "value_clip_fraction": float(np.mean(metrics["value_clip_fraction"])) if metrics["value_clip_fraction"] else 0.0,
        "value_pred_mean": float(np.mean(metrics["value_pred_mean"])) if metrics["value_pred_mean"] else 0.0,
        "value_target_mean": float(np.mean(metrics["value_target_mean"])) if metrics["value_target_mean"] else 0.0,
        "advantage_mean": overall_advantage_mean,
        "advantage_std": overall_advantage_std,
        "return_mean": overall_return_mean,
        "return_std": overall_return_std,
        "grad_norm": float(np.mean(metrics["grad_norm"])) if metrics["grad_norm"] else 0.0,
        "ppo_samples": int(total_samples),
        "raw_total_samples": int(raw_total_samples),
        "intervention_samples": int(intervention_samples),
        "rescue_bc_weight": float(rescue_bc_weight),
        "rescue_buffer_size": int(len(rescue_manager.buffer)) if rescue_manager is not None else 0,
        "update_skipped": 0,
        "applied_minibatches": applied_minibatches,
        "expected_minibatches": expected_minibatches,
    }


def collect_rollout(
    env,
    current_obs: Dict[str, torch.Tensor],
    policy: ProbabilisticActor,
    cfg: TrainConfig,
    device: torch.device,
    rng: np.random.Generator,
    schedules: List[dict],
    intent_enabled: bool,
    episode_tracker: dict | None = None,
    rescue_manager: FrontierRescueManager | None = None,
) -> tuple[TensorDict, Dict[str, torch.Tensor], dict]:
    """收集一段 rollout。

    这里使用的是 VMAS 原生 batched env，所以每一步的逻辑是：
    1. 先看哪些 batch env 需要注入 synthetic goal；
    2. 用当前策略一次性给所有并行 env 采样动作；
    3. 调 `env.step([action])` 推进一步；
    4. 哪些子环境 done 了，就只 reset 那几个 env；
    5. 把整段 transition 缓存起来，最后统一打包给 PPO。
    """
    rollout: Dict[str, List[torch.Tensor]] = {
        "s_map": [],
        "s_sensor": [],
        "action": [],
        "log_prob": [],
        "intervention_mask": [],
        "reward": [],
        "done": [],
        "next_s_map": [],
        "next_s_sensor": [],
    }
    rollout_rewards: List[float] = []
    rollout_action_linear: List[float] = []
    rollout_action_angular: List[float] = []
    rollout_abs_action_linear: List[float] = []
    rollout_abs_action_angular: List[float] = []
    rollout_policy_entropy: List[float] = []
    rollout_policy_max_prob: List[float] = []
    rollout_action_counts = torch.zeros(
        NUM_DISCRETE_ACTIONS,
        dtype=torch.float64,
    )
    rollout_info_metrics: Dict[str, List[float]] = {
        "mean_reward_global_progress": [],
        "mean_reward_goal_progress": [],
        "mean_reward_goal_approach": [],
        "mean_reward_goal_done": [],
        "mean_reward_map_done": [],
        "mean_reward_idle": [],
        "mean_reward_clearance": [],
        "mean_reward_clearance_penalty": [],
        "mean_reward_clearance_improvement": [],
        "mean_reward_intervention": [],
        "mean_reward_collision": [],
        "mean_mapping_completion": [],
        "mean_nearest_obstacle_distance": [],
        "mean_known_obstacle_distance": [],
        "mean_collision_flag": [],
        "mean_intervention_flag": [],
        "mean_success_flag": [],
    }
    rescue_enabled = bool(cfg.use_rescue and not intent_enabled and rescue_manager is not None)
    rescue_trigger_count = 0
    rescue_override_count = 0
    rescue_frontier_updated_count = 0
    completed_episode_records: List[dict] = []
    per_map_rollout_metrics: Dict[str, Dict[str, List[float]]] = {}
    tracker_map_keys: List[str] | None = None
    tracker_map_indices: Dict[str, np.ndarray] | None = None
    tracker_returns: np.ndarray | None = None
    tracker_lengths: np.ndarray | None = None
    if episode_tracker is not None:
        tracker_map_keys = list(episode_tracker.get("map_keys", []))
        tracker_map_indices = dict(episode_tracker.get("map_indices", {}))
        tracker_returns = episode_tracker.get("returns", None)
        tracker_lengths = episode_tracker.get("lengths", None)
        if tracker_returns is None or tracker_lengths is None:
            raise ValueError("episode_tracker must provide returns and lengths arrays")
        if len(tracker_map_keys) != current_obs["s_map"].shape[0]:
            raise ValueError(
                "episode_tracker map_keys length must match number of parallel envs"
            )
        for map_key in tracker_map_indices.keys():
            per_map_rollout_metrics[map_key] = {
                "reward_step_mean": [],
                "mapping_completion_mean": [],
            }

    for _ in range(cfg.rollout_length):
        maybe_inject_synthetic_goals(env, schedules, rng, intent_enabled)
        invalid_obs_mask = _invalid_env_mask_from_tensors(
            current_obs["s_map"],
            current_obs["s_sensor"],
        )
        reset_obs = reset_selected_envs(
            env=env,
            env_mask=invalid_obs_mask,
            reason="non_finite_obs_before_policy",
        )
        if reset_obs is not None:
            current_obs = reset_obs
            if rescue_enabled:
                rescue_manager.reset_envs(env, invalid_obs_mask)
        td = obs_to_tensordict(current_obs, device)
        with torch.no_grad():
            td = policy(td)
        action_ids = normalize_action_id_tensor(td["action"])
        log_prob = td["log_prob"].reshape(-1)
        action_logits = td["action_logits"]
        action_dist = Categorical(logits=action_logits)
        policy_entropy = action_dist.entropy()
        policy_max_prob = action_dist.probs.max(dim=-1).values
        invalid_policy_mask = _invalid_env_mask_from_tensors(
            action_logits,
            log_prob,
        )
        if invalid_policy_mask is not None and bool(invalid_policy_mask.any().item()):
            reset_obs = reset_selected_envs(
                env=env,
                env_mask=invalid_policy_mask,
                reason="non_finite_policy_output",
            )
            if reset_obs is not None:
                current_obs = reset_obs
                if rescue_enabled:
                    rescue_manager.reset_envs(env, invalid_policy_mask)
                td = obs_to_tensordict(current_obs, device)
                with torch.no_grad():
                    td = policy(td)
                action_ids = normalize_action_id_tensor(td["action"])
                log_prob = td["log_prob"].reshape(-1)
                action_logits = td["action_logits"]
                action_dist = Categorical(logits=action_logits)
                policy_entropy = action_dist.entropy()
                policy_max_prob = action_dist.probs.max(dim=-1).values
        invalid_policy_mask = _invalid_env_mask_from_tensors(
            action_logits,
            log_prob,
        )
        if invalid_policy_mask is not None and bool(invalid_policy_mask.any().item()):
            raise RuntimeError(
                "策略输出出现非有限值（NaN/Inf），即使 reset 异常环境后仍未恢复，说明当前模型已经数值发散。"
            )

        policy_action = action_ids_to_env_actions(
            action_ids,
            dtype=torch.float32,
        )
        if rescue_enabled:
            rescue_decision = rescue_manager.maybe_override_actions(
                env=env,
                current_obs=current_obs,
                policy_action_ids=action_ids,
            )
            executed_action_ids = normalize_action_id_tensor(
                rescue_decision["executed_action_ids"]
            )
            intervention_mask = rescue_decision["intervention_mask"].reshape(-1).to(
                device=device,
                dtype=torch.bool,
            )
            rescue_trigger_count += int(rescue_decision["trigger_count"])
            rescue_override_count += int(intervention_mask.sum().item())
        else:
            executed_action_ids = action_ids
            intervention_mask = torch.zeros_like(action_ids, dtype=torch.bool)
        executed_action = action_ids_to_env_actions(
            executed_action_ids,
            dtype=torch.float32,
        )
        set_control_context(
            env,
            policy_action=policy_action,
            executed_action=executed_action,
            intervention_mask=intervention_mask,
        )
        next_obs_raw, reward_raw, done_raw, _ = env.step([executed_action])
        info = extract_agent_info(env.get_from_scenario(
            get_observations=False,
            get_rewards=False,
            get_infos=True,
            get_dones=False,
        )[0])

        next_obs = extract_agent_obs(next_obs_raw)
        reward = reward_raw[0].detach().clone().to(device=device, dtype=torch.float32)
        done = done_raw.to(device=device, dtype=torch.bool)
        if rescue_enabled:
            rescue_step_result = rescue_manager.after_step(
                env=env,
                info=info,
                done_flags=done,
            )
            rescue_frontier_updated_count += int(
                rescue_step_result["frontier_updated_count"]
            )
        invalid_next_mask = _invalid_env_mask_from_tensors(
            next_obs["s_map"],
            next_obs["s_sensor"],
            reward,
        )
        if invalid_next_mask is not None and bool(invalid_next_mask.any().item()):
            reset_obs = reset_selected_envs(
                env=env,
                env_mask=invalid_next_mask,
                reason="non_finite_obs_after_step",
            )
            if reset_obs is not None:
                next_obs = {
                    "s_map": next_obs["s_map"].clone(),
                    "s_sensor": next_obs["s_sensor"].clone(),
                }
                next_obs["s_map"][invalid_next_mask] = reset_obs["s_map"][invalid_next_mask]
                next_obs["s_sensor"][invalid_next_mask] = reset_obs["s_sensor"][invalid_next_mask]
                if rescue_enabled:
                    rescue_manager.reset_envs(env, invalid_next_mask)
            reward = reward.clone()
            reward[invalid_next_mask] = 0.0
            done = done.clone()
            done[invalid_next_mask] = True

        rollout["s_map"].append(current_obs["s_map"].to(device=device, dtype=torch.float32))
        rollout["s_sensor"].append(current_obs["s_sensor"].to(device=device, dtype=torch.float32))
        rollout["action"].append(action_ids.detach())
        rollout["log_prob"].append(log_prob.detach())
        rollout["intervention_mask"].append(intervention_mask.detach())
        rollout["reward"].append(reward)
        rollout["done"].append(done)
        rollout["next_s_map"].append(next_obs["s_map"].to(device=device, dtype=torch.float32))
        rollout["next_s_sensor"].append(next_obs["s_sensor"].to(device=device, dtype=torch.float32))
        rollout_rewards.append(float(reward.mean().item()))
        rollout_action_linear.append(float(executed_action[:, 0].mean().item()))
        rollout_action_angular.append(float(executed_action[:, 1].mean().item()))
        rollout_abs_action_linear.append(float(executed_action[:, 0].abs().mean().item()))
        rollout_abs_action_angular.append(float(executed_action[:, 1].abs().mean().item()))
        rollout_policy_entropy.append(float(policy_entropy.mean().item()))
        rollout_policy_max_prob.append(float(policy_max_prob.mean().item()))
        rollout_action_counts += torch.bincount(
            executed_action_ids.reshape(-1).to(device="cpu"),
            minlength=NUM_DISCRETE_ACTIONS,
        ).to(dtype=torch.float64)
        info_metric_sources = {
            "mean_reward_global_progress": "reward_global_progress",
            "mean_reward_goal_progress": "reward_goal_progress",
            "mean_reward_goal_approach": "reward_goal_approach",
            "mean_reward_goal_done": "reward_goal_done",
            "mean_reward_map_done": "reward_map_done",
            "mean_reward_idle": "reward_idle",
            "mean_reward_clearance": "reward_clearance",
            "mean_reward_clearance_penalty": "reward_clearance_penalty",
            "mean_reward_clearance_improvement": "reward_clearance_improvement",
            "mean_reward_intervention": "reward_intervention",
            "mean_reward_collision": "reward_collision",
            "mean_mapping_completion": "mapping_completion",
            "mean_nearest_obstacle_distance": "nearest_obstacle_distance",
            "mean_known_obstacle_distance": "known_obstacle_distance",
            "mean_collision_flag": "collision_flag",
            "mean_intervention_flag": "intervention_flag",
            "mean_success_flag": "success_flag",
        }
        for metric_name, info_key in info_metric_sources.items():
            if info_key in info:
                rollout_info_metrics[metric_name].append(
                    float(info[info_key].mean().item())
                )
        if (
            tracker_map_indices is not None
            and tracker_map_keys is not None
            and "mapping_completion" in info
        ):
            reward_np = reward.detach().cpu().numpy().astype(np.float32)
            completion_np = (
                info["mapping_completion"].detach().cpu().numpy().astype(np.float32)
            )
            for map_key, env_indices in tracker_map_indices.items():
                if len(env_indices) == 0:
                    continue
                per_map_rollout_metrics[map_key]["reward_step_mean"].append(
                    float(np.mean(reward_np[env_indices]))
                )
                per_map_rollout_metrics[map_key]["mapping_completion_mean"].append(
                    float(np.mean(completion_np[env_indices]))
                )
        if (
            tracker_returns is not None
            and tracker_lengths is not None
            and tracker_map_keys is not None
            and "mapping_completion" in info
            and "collision_flag" in info
        ):
            reward_np = reward.detach().cpu().numpy().astype(np.float32)
            done_np = done.detach().cpu().numpy().astype(bool)
            completion_np = (
                info["mapping_completion"].detach().cpu().numpy().astype(np.float32)
            )
            collision_np = (
                info["collision_flag"].detach().cpu().numpy().astype(np.float32)
            )
            tracker_returns += reward_np
            tracker_lengths += 1
            done_indices = np.flatnonzero(done_np)
            for env_index in done_indices.tolist():
                final_completion = float(completion_np[env_index])
                collision_flag = float(collision_np[env_index])
                completed_episode_records.append(
                    {
                        "map_key": tracker_map_keys[env_index],
                        "return": float(tracker_returns[env_index]),
                        "length": int(tracker_lengths[env_index]),
                        "success": float(
                            final_completion >= cfg.map_completion_threshold
                            and collision_flag < 0.5
                        ),
                        "collision": collision_flag,
                        "final_completion": final_completion,
                    }
                )
                tracker_returns[env_index] = 0.0
                tracker_lengths[env_index] = 0

        reset_obs = reset_done_envs(env, done)
        if rescue_enabled and reset_obs is not None:
            rescue_manager.reset_envs(env, done)
        current_obs = reset_obs if reset_obs is not None else next_obs
        record_episode_progress(
            schedules=schedules,
            done_flags=done,
            max_steps=cfg.max_steps,
            rng=rng,
            intent_enabled=intent_enabled,
        )

    rollout_metric_row = {
        "mean_rollout_reward": float(np.mean(rollout_rewards)) if rollout_rewards else 0.0,
        "mean_action_linear": float(np.mean(rollout_action_linear)) if rollout_action_linear else 0.0,
        "mean_action_angular": float(np.mean(rollout_action_angular)) if rollout_action_angular else 0.0,
        "mean_abs_action_linear": float(np.mean(rollout_abs_action_linear)) if rollout_abs_action_linear else 0.0,
        "mean_abs_action_angular": float(np.mean(rollout_abs_action_angular)) if rollout_abs_action_angular else 0.0,
        "mean_policy_entropy": float(np.mean(rollout_policy_entropy)) if rollout_policy_entropy else 0.0,
        "mean_policy_max_prob": float(np.mean(rollout_policy_max_prob)) if rollout_policy_max_prob else 0.0,
        "mean_actor_loc_linear": 0.0,
        "mean_actor_loc_angular": 0.0,
        "mean_actor_scale_linear": 0.0,
        "mean_actor_scale_angular": 0.0,
        "rescue_trigger_count": int(rescue_trigger_count),
        "rescue_override_count": int(rescue_override_count),
        "rescue_frontier_updated_count": int(rescue_frontier_updated_count),
        "rescue_active_rate": (
            float(rescue_override_count)
            / float(max(cfg.rollout_length * current_obs["s_map"].shape[0], 1))
        ),
        "rescue_buffer_size": (
            int(len(rescue_manager.buffer))
            if rescue_enabled and rescue_manager is not None
            else 0
        ),
        **{
            f"action_fraction_{action_name}": float(
                rollout_action_counts[action_id].item()
                / max(float(rollout_action_counts.sum().item()), 1.0)
            )
            for action_id, action_name in enumerate(iter_action_names())
        },
        **{
            key: float(np.mean(values)) if values else 0.0
            for key, values in rollout_info_metrics.items()
        },
    }
    if episode_tracker is not None:
        rollout_metric_row["_completed_episodes"] = completed_episode_records
        rollout_metric_row["_per_map_rollout"] = {
            map_key: {
                metric_name: (
                    float(np.mean(metric_values))
                    if len(metric_values) > 0
                    else 0.0
                )
                for metric_name, metric_values in metric_groups.items()
            }
            for map_key, metric_groups in per_map_rollout_metrics.items()
        }

    return (
        build_rollout_tensordict(rollout, device),
        current_obs,
        rollout_metric_row,
    )


def _scalar_from_tensor(tensor: torch.Tensor, env_index: int) -> float:
    """从 batched tensor 里读某个 env 的标量。"""
    return float(tensor[env_index].reshape(-1)[0].item())


def _build_eval_result_from_arrays(
    *,
    episode_returns: np.ndarray,
    episode_lengths: np.ndarray,
    success: np.ndarray,
    final_completion: np.ndarray,
    collisions: np.ndarray,
    steps_to_terminal: np.ndarray,
    goal_requested: np.ndarray,
    goal_completion: np.ndarray,
    goal_done_steps: np.ndarray,
    goal_saturated: np.ndarray,
) -> dict:
    """把一批 eval env 的逐环境统计汇总成统一结果字典。"""
    success_steps = steps_to_terminal[success > 0.5]
    mean_steps_to_success = (
        float(np.nanmean(success_steps)) if success_steps.size > 0 else math.nan
    )

    requested_mask = goal_requested.astype(bool)
    if requested_mask.any():
        requested_completion = goal_completion[requested_mask]
        requested_done_steps = goal_done_steps[requested_mask]
        requested_saturated = goal_saturated[requested_mask]
        goal_90_rate = float(np.mean(requested_completion >= 0.90))
        goal_completion_fraction = float(np.mean(requested_completion))
        goal_saturation_rate = float(np.mean(requested_saturated))
        steps_to_goal_clear = float(np.nanmean(requested_done_steps))
    else:
        goal_90_rate = 0.0
        goal_completion_fraction = 0.0
        goal_saturation_rate = 0.0
        steps_to_goal_clear = math.nan

    return {
        "episodes": int(episode_returns.shape[0]),
        "episode_return_mean": float(np.mean(episode_returns)),
        "episode_return_median": float(np.median(episode_returns)),
        "episode_return_std": float(np.std(episode_returns)),
        "episode_length_mean": float(np.mean(episode_lengths)),
        "episode_length_median": float(np.median(episode_lengths)),
        "episode_length_std": float(np.std(episode_lengths)),
        "success_rate": float(np.mean(success)),
        "final_map_completion": float(np.mean(final_completion)),
        "final_map_completion_median": float(np.median(final_completion)),
        "collision_rate": float(np.mean(collisions > 0.5)),
        "mean_steps_to_success": mean_steps_to_success,
        "goal_completion_fraction": goal_completion_fraction,
        "goal_90_rate": goal_90_rate,
        "goal_saturation_rate": goal_saturation_rate,
        "steps_to_goal_clear": steps_to_goal_clear,
        "_episode_returns": episode_returns.tolist(),
        "_episode_lengths": episode_lengths.astype(np.int32).tolist(),
        "_final_completion_values": final_completion.tolist(),
    }


def evaluate_policy_on_map(
    actor_network: TensorDictSequential,
    cfg: TrainConfig,
    map_file: str,
    device: torch.device,
    with_intent: bool,
    rng: np.random.Generator,
    parent_progress=None,
    eval_desc: str = "",
) -> dict:
    """在单张地图上评估当前策略。"""
    eval_env = make_single_map_env(
        map_file=map_file,
        cfg=cfg,
        device=str(device),
        num_envs=cfg.eval_num_envs,
        seed=cfg.seed,
        random_init_pose_override=False,
    )
    obs = extract_agent_obs(eval_env.reset())
    num_envs = cfg.eval_num_envs

    finished = np.zeros(num_envs, dtype=bool)
    success = np.zeros(num_envs, dtype=np.float32)
    final_completion = np.zeros(num_envs, dtype=np.float32)
    collisions = np.zeros(num_envs, dtype=np.float32)
    steps_to_terminal = np.full(num_envs, np.nan, dtype=np.float32)
    episode_returns = np.zeros(num_envs, dtype=np.float32)
    episode_lengths = np.zeros(num_envs, dtype=np.int32)

    goal_completion = np.zeros(num_envs, dtype=np.float32)
    goal_requested = np.zeros(num_envs, dtype=bool)
    goal_done_steps = np.full(num_envs, np.nan, dtype=np.float32)
    goal_start_step = np.full(num_envs, -1, dtype=np.int32)
    goal_saturated = np.zeros(num_envs, dtype=np.float32)
    intent_step = min(100, max(1, cfg.max_steps // 4))
    eval_title = eval_desc.strip() or (
        f"eval_intent:{Path(map_file).name}"
        if with_intent
        else f"eval_auto:{Path(map_file).name}"
    )
    progress_write(
        parent_progress,
        json.dumps(
            {
                "event": "eval_start",
                "eval_desc": eval_title,
                "map_name": Path(map_file).name,
                "eval_num_envs": int(num_envs),
                "max_steps": int(cfg.max_steps),
                "with_intent": bool(with_intent),
            },
            ensure_ascii=False,
        ),
    )
    eval_start_time = time.time()
    eval_progress = create_progress(
        total=cfg.max_steps,
        desc=eval_title,
        enabled=not cfg.disable_tqdm,
        unit="step",
        leave=False,
    )
    last_finished_count = -1

    try:
        for step_index in range(cfg.max_steps):
            if finished.all():
                break

            if with_intent and step_index == intent_step:
                for env_index in range(num_envs):
                    if finished[env_index]:
                        continue
                    goal_requested[env_index] = bool(
                        eval_env.scenario.sample_synthetic_goal(env_index, rng)
                    )
                    if goal_requested[env_index]:
                        goal_start_step[env_index] = step_index

            action = deterministic_action(actor_network, obs, device)
            if finished.any():
                action[torch.as_tensor(finished, device=device)] = 0.0

            set_policy_control_context(eval_env, action)
            next_obs_raw, reward_raw, done_raw, info_raw = eval_env.step([action])
            obs = extract_agent_obs(next_obs_raw)
            reward = reward_raw[0].detach().cpu().numpy().astype(np.float32)
            done = done_raw.detach().cpu().numpy().astype(bool)
            info = extract_agent_info(info_raw)

            goal_status_code = info["goal_status_code"].detach().cpu().numpy().astype(np.int64)
            goal_current_progress = info["goal_progress"].detach().cpu().numpy().astype(np.float32)
            goal_last_progress = info["goal_last_progress"].detach().cpu().numpy().astype(np.float32)

            for env_index in range(num_envs):
                if finished[env_index]:
                    continue
                episode_returns[env_index] += reward[env_index]
                episode_lengths[env_index] += 1

                if goal_requested[env_index] and np.isnan(goal_done_steps[env_index]):
                    if goal_status_code[env_index] in (
                        AutoExplore.GOAL_STATUS_COMPLETED,
                        AutoExplore.GOAL_STATUS_SATURATED,
                    ):
                        goal_done_steps[env_index] = float(
                            step_index - goal_start_step[env_index] + 1
                        )
                        goal_completion[env_index] = goal_last_progress[env_index]
                        goal_saturated[env_index] = float(
                            goal_status_code[env_index]
                            == AutoExplore.GOAL_STATUS_SATURATED
                        )

                if not done[env_index]:
                    continue

                finished[env_index] = True
                final_completion[env_index] = _scalar_from_tensor(
                    info["mapping_completion"],
                    env_index,
                )
                collisions[env_index] = _scalar_from_tensor(
                    info["collision_flag"],
                    env_index,
                )
                success[env_index] = float(
                    final_completion[env_index] >= cfg.map_completion_threshold
                    and collisions[env_index] < 0.5
                )
                steps_to_terminal[env_index] = float(step_index + 1)

                if goal_requested[env_index] and np.isnan(goal_done_steps[env_index]):
                    goal_done_steps[env_index] = float(
                        step_index - goal_start_step[env_index] + 1
                    )
                    goal_completion[env_index] = (
                        goal_last_progress[env_index]
                        if goal_status_code[env_index] != AutoExplore.GOAL_STATUS_ACTIVE
                        else goal_current_progress[env_index]
                    )
                    goal_saturated[env_index] = float(
                        goal_status_code[env_index] == AutoExplore.GOAL_STATUS_SATURATED
                    )

            eval_progress.update(1)
            finished_count = int(finished.sum())
            if finished_count != last_finished_count or (step_index + 1) % 20 == 0:
                elapsed_sec = time.time() - eval_start_time
                avg_step_sec = elapsed_sec / float(step_index + 1)
                rough_eta_sec = avg_step_sec * float(max(cfg.max_steps - step_index - 1, 0))
                eval_progress.set_postfix(
                    {
                        "已结束环境": f"{finished_count}/{num_envs}",
                        "成功环境": int(np.sum(success > 0.5)),
                        "耗时": format_duration(elapsed_sec),
                        "估计剩余": format_duration(rough_eta_sec),
                    }
                )
                last_finished_count = finished_count

        unfinished = ~finished
        if unfinished.any():
            current_completion = (
                eval_env.scenario.mapping_completion.detach().cpu().numpy().astype(np.float32)
            )
            current_collision = (
                eval_env.scenario.collision_done.detach().cpu().numpy().astype(np.float32)
            )
            current_goal_progress = (
                eval_env.scenario.goal_progress.detach().cpu().numpy().astype(np.float32)
            )
            current_goal_last_progress = (
                eval_env.scenario.goal_last_progress.detach().cpu().numpy().astype(np.float32)
            )
            current_goal_status = (
                eval_env.scenario.goal_status_code.detach().cpu().numpy().astype(np.int64)
            )

            final_completion[unfinished] = current_completion[unfinished]
            collisions[unfinished] = current_collision[unfinished]
            success[unfinished] = (
                (final_completion[unfinished] >= cfg.map_completion_threshold)
                & (collisions[unfinished] < 0.5)
            ).astype(np.float32)

            pending_goal_mask = goal_requested & np.isnan(goal_done_steps)
            goal_completion[pending_goal_mask] = np.where(
                current_goal_status[pending_goal_mask] == AutoExplore.GOAL_STATUS_ACTIVE,
                current_goal_progress[pending_goal_mask],
                current_goal_last_progress[pending_goal_mask],
            )
            goal_saturated[pending_goal_mask] = (
                current_goal_status[pending_goal_mask] == AutoExplore.GOAL_STATUS_SATURATED
            ).astype(np.float32)
    finally:
        eval_progress.close()
        close_env(eval_env)

    result = _build_eval_result_from_arrays(
        episode_returns=episode_returns,
        episode_lengths=episode_lengths,
        success=success,
        final_completion=final_completion,
        collisions=collisions,
        steps_to_terminal=steps_to_terminal,
        goal_requested=goal_requested,
        goal_completion=goal_completion,
        goal_done_steps=goal_done_steps,
        goal_saturated=goal_saturated,
    )
    progress_write(
        parent_progress,
        json.dumps(
            {
                "event": "eval_done",
                "eval_desc": eval_title,
                "map_name": Path(map_file).name,
                "success_rate": result["success_rate"],
                "final_map_completion": result["final_map_completion"],
                "collision_rate": result["collision_rate"],
                "mean_steps_to_success": result["mean_steps_to_success"],
            },
            ensure_ascii=False,
        ),
    )
    return result




def is_map_mastered(
    autonomy_eval: dict,
    intent_eval: dict | None,
    cfg: TrainConfig,
    intent_enabled: bool,
) -> bool:
    """判断当前地图是否已经学会。"""
    autonomy_ok = autonomy_eval["success_rate"] >= cfg.map_mastery_success_rate
    if not intent_enabled:
        return autonomy_ok
    if intent_eval is None:
        return False
    intent_ok = intent_eval["goal_90_rate"] >= cfg.intent_mastery_goal_90_rate
    return autonomy_ok and intent_ok


def checkpoint_score(
    autonomy_eval: dict,
    intent_eval: dict | None,
    intent_enabled: bool,
) -> float:
    """用于 best checkpoint 的排序分数。

    自主探索阶段优先比较成功率；若成功率相同，再比较最终完成度。
    这样可以避免 success_rate 长时间都为 0 时，`best.pt` 被后续更差模型反复覆盖。

    有意图阶段沿用同样思路：优先比较 goal_90_rate，再用 goal_clear_rate 打破平局。
    """
    autonomy_score = (
        100.0 * float(autonomy_eval["success_rate"])
        + float(autonomy_eval["final_map_completion"])
    )
    if not intent_enabled or intent_eval is None:
        return autonomy_score

    intent_score = (
        100.0 * float(intent_eval["goal_90_rate"])
        + float(intent_eval.get("goal_clear_rate", 0.0))
    )
    return 0.5 * autonomy_score + 0.5 * intent_score


class ExperimentLogger:
    """统一管理控制台之外的训练日志后端。

    当前同时支持：
    - `metrics.csv`：脚本原本就有的本地表格日志；
    - TensorBoard：适合看时间曲线；
    - Weights & Biases：适合在线看实验面板。

    注意这里做成“尽量可用”模式：
    - 如果用户打开了某个后端，但当前环境没装对应依赖；
    - 或者初始化失败；
    - 就打印一条提示，然后自动退回只写 csv/控制台，不让训练直接崩掉。
    """

    def __init__(
        self,
        cfg: TrainConfig,
        output_dir: Path,
        extra_config: dict | None = None,
        wandb_run_id: str = "",
        wandb_resume: str = "",
    ):
        self.cfg = cfg
        self.output_dir = output_dir
        self.extra_config = dict(extra_config) if extra_config is not None else None
        self.wandb_run_id = str(wandb_run_id).strip()
        self.wandb_resume = str(wandb_resume).strip()
        self.tensorboard_writer = None
        self.wandb_run = None
        self._init_tensorboard()
        self._init_wandb()

    def _init_tensorboard(self):
        """初始化 TensorBoard writer。"""
        if not self.cfg.use_tensorboard:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
        except Exception as exc:
            print(f"[logger] TensorBoard disabled: {exc}")
            return

        log_dir = self.output_dir / self.cfg.tensorboard_subdir
        log_dir.mkdir(parents=True, exist_ok=True)
        self.tensorboard_writer = SummaryWriter(log_dir=str(log_dir))
        self.tensorboard_writer.add_text(
            "config/json",
            json.dumps(asdict(self.cfg), indent=2, ensure_ascii=False),
            0,
        )
        if self.extra_config is not None:
            self.tensorboard_writer.add_text(
                "config/extra_json",
                json.dumps(self.extra_config, indent=2, ensure_ascii=False),
                0,
            )

    def _init_wandb(self):
        """初始化 wandb run。"""
        if not self.cfg.use_wandb or self.cfg.wandb_mode == "disabled":
            return
        try:
            import wandb
        except Exception as exc:
            print(f"[logger] wandb disabled: {exc}")
            return

        tags = [tag.strip() for tag in self.cfg.wandb_tags.split(",") if tag.strip()]
        run_name = self.cfg.wandb_run_name.strip() or self.output_dir.name
        config_payload = asdict(self.cfg)
        if self.extra_config is not None:
            config_payload.update(self.extra_config)
        try:
            init_kwargs = dict(
                project=self.cfg.wandb_project,
                entity=self.cfg.wandb_entity or None,
                name=run_name,
                dir=str(self.output_dir),
                config=config_payload,
                tags=tags or None,
                mode=self.cfg.wandb_mode,
            )
            if self.wandb_run_id:
                init_kwargs["id"] = self.wandb_run_id
                init_kwargs["resume"] = self.wandb_resume or "allow"
            self.wandb_run = wandb.init(**init_kwargs)
        except Exception as exc:
            print(f"[logger] wandb init failed, continue without wandb: {exc}")
            self.wandb_run = None

    def log_map_start(self, phase_name: str, map_index: int, map_name: str, step: int):
        """记录“开始训练哪张地图”的事件。"""
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.add_text(
                f"{phase_name}/current_map",
                f"{map_index}:{map_name}",
                step,
            )
        if self.wandb_run is not None:
            self.wandb_run.log(
                {
                    "phase": phase_name,
                    "map_index": map_index,
                    "map_name": map_name,
                },
                step=step,
            )

    def log_metrics(self, row: dict, step: int):
        """同时写 TensorBoard 和 wandb。"""
        if self.tensorboard_writer is not None:
            phase_name = str(row.get("phase", "train"))
            for key, value in row.items():
                if isinstance(value, bool):
                    scalar = float(int(value))
                elif isinstance(value, (int, float, np.integer, np.floating)):
                    scalar = float(value)
                else:
                    continue
                if not math.isfinite(scalar):
                    continue
                self.tensorboard_writer.add_scalar(
                    f"{phase_name}/{key}",
                    scalar,
                    step,
                )

        if self.wandb_run is not None:
            payload = dict(row)
            payload["step"] = step
            self.wandb_run.log(payload, step=step)

    def close(self):
        """关闭各日志后端。"""
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.flush()
            self.tensorboard_writer.close()
            self.tensorboard_writer = None
        if self.wandb_run is not None:
            self.wandb_run.finish()
            self.wandb_run = None


def append_csv_row(csv_path: Path, row: dict):
    """把一行训练/评估指标追加写入 csv。"""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row_dict = dict(row)

    if not csv_path.exists():
        with csv_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row_dict.keys()))
            writer.writeheader()
            writer.writerow(row_dict)
        return

    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        existing_fieldnames = list(reader.fieldnames or [])
        existing_rows = list(reader)

    merged_fieldnames = list(existing_fieldnames)
    for key in row_dict.keys():
        if key not in merged_fieldnames:
            merged_fieldnames.append(key)

    if merged_fieldnames != existing_fieldnames:
        with csv_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=merged_fieldnames)
            writer.writeheader()
            for old_row in existing_rows:
                padded_row = {field: old_row.get(field, "") for field in merged_fieldnames}
                writer.writerow(padded_row)
            writer.writerow({field: row_dict.get(field, "") for field in merged_fieldnames})
        return

    with csv_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=existing_fieldnames)
        writer.writerow({field: row_dict.get(field, "") for field in existing_fieldnames})


def save_checkpoint(
    checkpoint_path: Path,
    model: RegionExplorerModel,
    optimizer: torch.optim.Optimizer,
    phase_name: str,
    frames: int,
    update_index: int,
    best_score: float,
    current_map_index: int,
    next_map_index: int,
    current_map_name: str,
    map_update: int,
    map_mastered: bool,
    elapsed_sec: float,
    run_token: str,
):
    """保存 checkpoint。"""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "action_space": ACTION_SPACE_NAME,
            "phase_name": phase_name,
            "frames": frames,
            "update_index": update_index,
            "best_score": best_score,
            "current_map_index": current_map_index,
            "next_map_index": next_map_index,
            "current_map_name": current_map_name,
            "map_update": map_update,
            "map_mastered": bool(map_mastered),
            "elapsed_sec": float(elapsed_sec),
            "run_token": run_token,
        },
        checkpoint_path,
    )


def load_checkpoint(
    checkpoint_path: Path,
    model: RegionExplorerModel,
    optimizer: torch.optim.Optimizer | None = None,
):
    """加载 checkpoint。"""
    state = torch.load(checkpoint_path, map_location="cpu")
    model_state = dict(state["model"])
    actor_weight_key = "actor_head.2.weight"
    actor_bias_key = "actor_head.2.bias"
    current_state = model.state_dict()
    if actor_weight_key in model_state and actor_weight_key in current_state:
        source_weight = model_state[actor_weight_key]
        target_weight = current_state[actor_weight_key]
        if source_weight.shape != target_weight.shape:
            adapted_weight = adapt_legacy_action_head_parameter(source_weight)
            if adapted_weight.shape == target_weight.shape:
                model_state[actor_weight_key] = adapted_weight
                print(
                    json.dumps(
                        {
                            "event": "adapt_legacy_action_head_weight",
                            "checkpoint": str(checkpoint_path),
                            "source_shape": list(source_weight.shape),
                            "target_shape": list(target_weight.shape),
                            "action_space": ACTION_SPACE_NAME,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                raise ValueError(
                    "checkpoint 的 actor 输出头维度与当前动作空间不匹配，且无法自动兼容。"
                    f" checkpoint={checkpoint_path}, checkpoint_actor_shape={tuple(source_weight.shape)},"
                    f" current_actor_shape={tuple(target_weight.shape)}"
                )
    if actor_bias_key in model_state and actor_bias_key in current_state:
        source_bias = model_state[actor_bias_key]
        target_bias = current_state[actor_bias_key]
        if source_bias.shape != target_bias.shape:
            adapted_bias = adapt_legacy_action_head_parameter(source_bias)
            if adapted_bias.shape == target_bias.shape:
                model_state[actor_bias_key] = adapted_bias
                print(
                    json.dumps(
                        {
                            "event": "adapt_legacy_action_head_bias",
                            "checkpoint": str(checkpoint_path),
                            "source_shape": list(source_bias.shape),
                            "target_shape": list(target_bias.shape),
                            "action_space": ACTION_SPACE_NAME,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                raise ValueError(
                    "checkpoint 的 actor 输出头偏置维度与当前动作空间不匹配，且无法自动兼容。"
                    f" checkpoint={checkpoint_path}, checkpoint_actor_bias_shape={tuple(source_bias.shape)},"
                    f" current_actor_bias_shape={tuple(target_bias.shape)}"
                )
    incompatible = model.load_state_dict(model_state, strict=False)
    missing_keys = list(incompatible.missing_keys)
    unexpected_keys = list(incompatible.unexpected_keys)
    if missing_keys or unexpected_keys:
        print(
            json.dumps(
                {
                    "event": "checkpoint_load_warning",
                    "checkpoint": str(checkpoint_path),
                    "missing_keys": missing_keys,
                    "unexpected_keys": unexpected_keys,
                },
                ensure_ascii=False,
            )
        )
    if optimizer is not None and "optimizer" in state:
        try:
            optimizer.load_state_dict(state["optimizer"])
        except Exception as exc:
            print(
                json.dumps(
                    {
                        "event": "optimizer_load_skipped",
                        "checkpoint": str(checkpoint_path),
                        "reason": str(exc),
                    },
                    ensure_ascii=False,
                )
            )
    return state


def load_policy_init_checkpoint(
    checkpoint_path: Path,
    model: RegionExplorerModel,
):
    """仅把 checkpoint 里的 actor/backbone 权重加载到当前模型。

    这个入口专门用于“把一个已有策略当作 PPO 初始化”，而不是继续恢复同一次训练。
    设计原则是：
    - 优先加载 checkpoint 里显式保存的 `actor_backbone_state`；
    - 如果没有这个字段，就退化为从 `model` 里剔除 `critic_head.*` 后再加载；
    - critic 保持当前随机初始化，交给 PPO 自己重新学习。
    """
    state = torch.load(checkpoint_path, map_location="cpu")
    if "actor_backbone_state" in state:
        model_state = dict(state["actor_backbone_state"])
        load_mode = "actor_backbone_state"
    else:
        model_state = {
            key: value
            for key, value in dict(state["model"]).items()
            if not str(key).startswith("critic_head.")
        }
        load_mode = "model_without_critic"

    actor_weight_key = "actor_head.2.weight"
    actor_bias_key = "actor_head.2.bias"
    current_state = model.state_dict()
    if actor_weight_key in model_state and actor_weight_key in current_state:
        source_weight = model_state[actor_weight_key]
        target_weight = current_state[actor_weight_key]
        if source_weight.shape != target_weight.shape:
            adapted_weight = adapt_legacy_action_head_parameter(source_weight)
            if adapted_weight.shape == target_weight.shape:
                model_state[actor_weight_key] = adapted_weight
                print(
                    json.dumps(
                        {
                            "event": "adapt_legacy_policy_init_weight",
                            "checkpoint": str(checkpoint_path),
                            "source_shape": list(source_weight.shape),
                            "target_shape": list(target_weight.shape),
                            "action_space": ACTION_SPACE_NAME,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                raise ValueError(
                    "PPO 热启动时，checkpoint 的 actor 输出头维度与当前动作空间不匹配，且无法自动兼容。"
                    f" checkpoint={checkpoint_path}, checkpoint_actor_shape={tuple(source_weight.shape)},"
                    f" current_actor_shape={tuple(target_weight.shape)}"
                )
    if actor_bias_key in model_state and actor_bias_key in current_state:
        source_bias = model_state[actor_bias_key]
        target_bias = current_state[actor_bias_key]
        if source_bias.shape != target_bias.shape:
            adapted_bias = adapt_legacy_action_head_parameter(source_bias)
            if adapted_bias.shape == target_bias.shape:
                model_state[actor_bias_key] = adapted_bias
                print(
                    json.dumps(
                        {
                            "event": "adapt_legacy_policy_init_bias",
                            "checkpoint": str(checkpoint_path),
                            "source_shape": list(source_bias.shape),
                            "target_shape": list(target_bias.shape),
                            "action_space": ACTION_SPACE_NAME,
                        },
                        ensure_ascii=False,
                    )
                )
            else:
                raise ValueError(
                    "PPO 热启动时，checkpoint 的 actor 输出头偏置维度与当前动作空间不匹配，且无法自动兼容。"
                    f" checkpoint={checkpoint_path}, checkpoint_actor_bias_shape={tuple(source_bias.shape)},"
                    f" current_actor_bias_shape={tuple(target_bias.shape)}"
                )

    incompatible = model.load_state_dict(model_state, strict=False)
    missing_keys = list(incompatible.missing_keys)
    unexpected_keys = list(incompatible.unexpected_keys)
    print(
        json.dumps(
            {
                "event": "policy_init_checkpoint_loaded",
                "checkpoint": str(checkpoint_path),
                "phase_name": str(state.get("phase_name", "")),
                "load_mode": load_mode,
                "missing_keys": missing_keys,
                "unexpected_keys": unexpected_keys,
            },
            ensure_ascii=False,
        )
    )
    return state


def run_phase(
    phase_name: str,
    total_frames: int | None,
    intent_enabled: bool,
    model: nn.Module,
    actor_network: TensorDictSequential,
    policy: ProbabilisticActor,
    loss_module: ClipPPOLoss,
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig,
    output_dir: Path,
    device: torch.device,
    train_map_files: List[str],
    rng: np.random.Generator,
    logger: ExperimentLogger | None = None,
    run_token: str | None = None,
    resume_state: dict | None = None,
    reference_model: nn.Module | None = None,
) -> float:
    """执行一个完整训练阶段。

    这版 phase 的外层循环是“地图循环”，不是“所有地图混在一起采样”。
    也就是说：
    - 先固定当前地图；
    - 用 VMAS 原生 batch 在这张地图上并行训练；
    - 直到评估确认学会，再切下一张地图。

    `total_frames` 的含义：
    - 传入整数：表示整个阶段有总交互步数预算；
    - 传入 `None`：表示不设总预算，直到 `train_map_files` 里的地图全部学会才结束。
    """
    frame_budget_enabled = total_frames is not None
    if frame_budget_enabled and int(total_frames) <= 0:
        return -float("inf")

    frames_per_update = cfg.num_envs * cfg.rollout_length
    eval_every_updates = max(1, math.ceil(cfg.eval_interval_frames / frames_per_update))
    best_score = -float("inf")
    metrics_csv = output_dir / "metrics.csv"
    start_time = time.time()
    frames_done = 0
    global_update = 0
    start_map_index = 0
    elapsed_before_resume = 0.0
    run_token = run_token or time.strftime("%y%m%d_%H%M%S")

    if resume_state is not None:
        best_score = float(resume_state.get("best_score", best_score))
        frames_done = int(resume_state.get("frames", 0))
        global_update = int(resume_state.get("update_index", 0))
        start_map_index = int(resume_state.get("next_map_index", 0))
        elapsed_before_resume = float(resume_state.get("elapsed_sec", 0.0))
        inferred_run_token = str(resume_state.get("run_token", "")).strip()
        if inferred_run_token:
            run_token = inferred_run_token

    if start_map_index >= len(train_map_files):
        return best_score

    total_map_count = len(train_map_files)
    # 下面这组变量专门服务“按地图训练直到全部学会”为止的显示需求：
    # - `completed_maps`：当前已经稳定学会了多少张图；
    # - `historical_*`：续训时，之前那一段训练已经累计出来的历史信息；
    # - `current_run_mastered_map_seconds`：本次进程里新学会的每张图分别花了多久。
    completed_maps = start_map_index
    historical_completed_maps = start_map_index
    historical_elapsed_sec = elapsed_before_resume if start_map_index > 0 else 0.0
    current_run_mastered_map_seconds: List[float] = []
    total_updates = (
        max(1, math.ceil(float(total_frames) / float(frames_per_update)))
        if frame_budget_enabled
        else total_map_count
    )
    progress = create_progress(
        total=total_updates,
        desc=phase_name,
        initial=min(global_update, total_updates) if frame_budget_enabled else completed_maps,
        enabled=not cfg.disable_tqdm,
        unit="update" if frame_budget_enabled else "map",
    )

    try:
        for map_index, map_file in enumerate(train_map_files[start_map_index:], start=start_map_index):
            if frame_budget_enabled and frames_done >= int(total_frames):
                break

            current_map_order = map_index + 1
            map_start_elapsed_sec = elapsed_before_resume + time.time() - start_time
            last_autonomy_eval: Dict[str, float] | None = None
            last_intent_eval: Dict[str, float] | None = None
            last_checkpoint_score: float | None = None

            env = make_single_map_env(
                map_file=map_file,
                cfg=cfg,
                device=str(device),
                num_envs=cfg.num_envs,
                seed=cfg.seed + map_index,
            )
            try:
                if logger is not None:
                    logger.log_map_start(
                        phase_name=phase_name,
                        map_index=map_index,
                        map_name=Path(map_file).name,
                        step=frames_done,
                    )
                current_obs = extract_agent_obs(env.reset())
                schedules = reset_episode_schedules(
                    num_envs=cfg.num_envs,
                    max_steps=cfg.max_steps,
                    rng=rng,
                    intent_enabled=intent_enabled,
                )
                rescue_manager = (
                    FrontierRescueManager(
                        num_envs=cfg.num_envs,
                        window_steps=cfg.rescue_window_steps,
                        completion_gain_threshold=cfg.rescue_completion_gain_threshold,
                        timeout_steps=cfg.rescue_timeout_steps,
                        replan_interval_steps=cfg.rescue_replan_interval_steps,
                        cooldown_steps=cfg.rescue_cooldown_steps,
                        min_component_cells=cfg.rescue_min_component_cells,
                        distance_weight=cfg.rescue_distance_weight,
                        boundary_weight=cfg.rescue_boundary_weight,
                        size_weight=cfg.rescue_size_weight,
                        buffer_capacity=cfg.rescue_buffer_capacity,
                    )
                    if cfg.use_rescue and not intent_enabled
                    else None
                )
                resume_same_map = (
                    resume_state is not None
                    and int(resume_state.get("current_map_index", -1)) == map_index
                    and int(resume_state.get("next_map_index", map_index)) == map_index
                    and not bool(resume_state.get("map_mastered", False))
                )
                map_update = int(resume_state.get("map_update", 0)) if resume_same_map else 0
                mastery_streak = 0
                map_mastered = False
                map_best_eval_score = -float("inf")
                map_best_eval_completion = -float("inf")
                map_best_snapshot = _snapshot_training_state(model, optimizer)
                map_no_improve_eval_count = 0
                map_early_stopped = False
                map_stop_reason = ""

                while True:
                    if frame_budget_enabled and frames_done >= int(total_frames):
                        break

                    global_update += 1
                    map_update += 1
                    current_entropy_coef = compute_entropy_coef(cfg, global_update)
                    current_anchor_kl_coef = compute_anchor_kl_coef(cfg, global_update)
                    set_loss_entropy_coef(loss_module, current_entropy_coef)

                    batch, current_obs, rollout_metrics = collect_rollout(
                        env=env,
                        current_obs=current_obs,
                        policy=policy,
                        cfg=cfg,
                        device=device,
                        rng=rng,
                        schedules=schedules,
                        intent_enabled=intent_enabled,
                        rescue_manager=rescue_manager,
                    )
                    update_metrics = ppo_update(
                        batch=batch,
                        model=model,
                        loss_module=loss_module,
                        optimizer=optimizer,
                        cfg=cfg,
                        device=device,
                        reference_model=reference_model,
                        anchor_kl_coef=current_anchor_kl_coef,
                        rescue_manager=rescue_manager,
                        global_update=global_update,
                    )

                    if frame_budget_enabled:
                        frames_done = min(int(total_frames), frames_done + frames_per_update)
                    else:
                        frames_done += frames_per_update
                    total_elapsed_sec = round(elapsed_before_resume + time.time() - start_time, 3)
                    current_map_elapsed_sec = round(
                        max(0.0, total_elapsed_sec - map_start_elapsed_sec),
                        3,
                    )
                    row = {
                        "phase": phase_name,
                        "map_index": map_index,
                        "map_name": Path(map_file).name,
                        "current_map_order": current_map_order,
                        "selected_map_count": total_map_count,
                        "completed_map_count": completed_maps,
                        "remaining_map_count": total_map_count - completed_maps,
                        "global_update": global_update,
                        "map_update": map_update,
                        "frames": frames_done,
                        "elapsed_sec": total_elapsed_sec,
                        "current_map_elapsed_sec": current_map_elapsed_sec,
                        "mean_rollout_reward": rollout_metrics["mean_rollout_reward"],
                        "mean_action_linear": rollout_metrics["mean_action_linear"],
                        "mean_action_angular": rollout_metrics["mean_action_angular"],
                        "mean_abs_action_linear": rollout_metrics["mean_abs_action_linear"],
                        "mean_abs_action_angular": rollout_metrics["mean_abs_action_angular"],
                        "mean_actor_loc_linear": rollout_metrics["mean_actor_loc_linear"],
                        "mean_actor_loc_angular": rollout_metrics["mean_actor_loc_angular"],
                        "mean_actor_scale_linear": rollout_metrics["mean_actor_scale_linear"],
                        "mean_actor_scale_angular": rollout_metrics["mean_actor_scale_angular"],
                        "current_entropy_coef": current_entropy_coef,
                        "current_anchor_kl_coef": current_anchor_kl_coef,
                        "loss_objective": update_metrics["loss_objective"],
                        "loss_critic": update_metrics["loss_critic"],
                        "loss_entropy": update_metrics["loss_entropy"],
                        "loss_anchor_kl": update_metrics["loss_anchor_kl"],
                        "loss_rescue_bc": update_metrics["loss_rescue_bc"],
                        "mean_anchor_kl": update_metrics["mean_anchor_kl"],
                        "current_rescue_bc_weight": update_metrics["rescue_bc_weight"],
                        "rescue_buffer_size": update_metrics["rescue_buffer_size"],
                        "ppo_samples": update_metrics["ppo_samples"],
                        "intervention_samples": update_metrics["intervention_samples"],
                        "update_skipped": update_metrics["update_skipped"],
                        "applied_minibatches": update_metrics["applied_minibatches"],
                    }
                    for key, value in rollout_metrics.items():
                        if key not in row:
                            row[key] = value

                    should_eval = global_update % eval_every_updates == 0
                    if frame_budget_enabled and frames_done >= int(total_frames):
                        should_eval = True
                    if cfg.max_updates_per_map > 0 and map_update >= cfg.max_updates_per_map:
                        should_eval = True
                    if should_eval:
                        autonomy_eval = evaluate_policy_on_map(
                            actor_network=actor_network,
                            cfg=cfg,
                            map_file=map_file,
                            device=device,
                            with_intent=False,
                            rng=rng,
                            parent_progress=progress,
                            eval_desc=f"{phase_name}_auto_eval:{Path(map_file).name}:u{global_update}",
                        )
                        intent_eval = (
                            evaluate_policy_on_map(
                                actor_network=actor_network,
                                cfg=cfg,
                                map_file=map_file,
                                device=device,
                                with_intent=True,
                                rng=rng,
                                parent_progress=progress,
                                eval_desc=f"{phase_name}_intent_eval:{Path(map_file).name}:u{global_update}",
                            )
                            if intent_enabled
                            else None
                        )
                        last_autonomy_eval = autonomy_eval
                        last_intent_eval = intent_eval

                        map_mastered_now = is_map_mastered(
                            autonomy_eval=autonomy_eval,
                            intent_eval=intent_eval,
                            cfg=cfg,
                            intent_enabled=intent_enabled,
                        )
                        mastery_streak = mastery_streak + 1 if map_mastered_now else 0
                        map_mastered = mastery_streak >= cfg.map_mastery_consecutive_evals

                        row.update(
                            {
                                "autonomy_success_rate": autonomy_eval["success_rate"],
                                "autonomy_final_completion": autonomy_eval["final_map_completion"],
                                "autonomy_collision_rate": autonomy_eval["collision_rate"],
                                "autonomy_mean_steps_to_success": autonomy_eval["mean_steps_to_success"],
                                "map_mastery_streak": mastery_streak,
                                "map_mastered": int(map_mastered),
                            }
                        )
                        if intent_enabled and intent_eval is not None:
                            row.update(
                                {
                                    "intent_goal_completion_fraction": intent_eval["goal_completion_fraction"],
                                    "intent_goal_90_rate": intent_eval["goal_90_rate"],
                                    "intent_goal_saturation_rate": intent_eval["goal_saturation_rate"],
                                    "intent_steps_to_goal_clear": intent_eval["steps_to_goal_clear"],
                                }
                            )

                        score = checkpoint_score(
                            autonomy_eval=autonomy_eval,
                            intent_eval=intent_eval,
                            intent_enabled=intent_enabled,
                        )
                        improved_enough = (
                            not math.isfinite(map_best_eval_score)
                            or score > (map_best_eval_score + float(cfg.map_early_stop_min_delta))
                        )
                        if improved_enough:
                            map_best_eval_score = float(score)
                            map_best_eval_completion = float(autonomy_eval["final_map_completion"])
                            map_best_snapshot = _snapshot_training_state(model, optimizer)
                            map_no_improve_eval_count = 0
                        else:
                            map_no_improve_eval_count += 1
                        last_checkpoint_score = score
                        row["checkpoint_score"] = score
                        stop_due_to_no_improve = (
                            cfg.map_early_stop_patience_evals > 0
                            and map_no_improve_eval_count >= cfg.map_early_stop_patience_evals
                        )
                        stop_due_to_max_updates = (
                            cfg.max_updates_per_map > 0
                            and map_update >= cfg.max_updates_per_map
                        )
                        if (stop_due_to_no_improve or stop_due_to_max_updates) and not map_mastered:
                            map_early_stopped = True
                            map_stop_reason = (
                                "no_improve_evals"
                                if stop_due_to_no_improve
                                else "max_updates_per_map"
                            )
                            _restore_training_state(
                                model=model,
                                optimizer=optimizer,
                                model_state=map_best_snapshot[0],
                                optimizer_state=map_best_snapshot[1],
                            )
                            progress_write(
                                progress,
                                json.dumps(
                                    {
                                        "event": "map_early_stop_restore_best",
                                        "phase": phase_name,
                                        "map_index": map_index,
                                        "map_name": Path(map_file).name,
                                        "reason": map_stop_reason,
                                        "map_update": map_update,
                                        "map_best_eval_score": (
                                            map_best_eval_score
                                            if math.isfinite(map_best_eval_score)
                                            else None
                                        ),
                                        "map_best_eval_completion": (
                                            map_best_eval_completion
                                            if math.isfinite(map_best_eval_completion)
                                            else None
                                        ),
                                        "map_no_improve_eval_count": map_no_improve_eval_count,
                                    },
                                    ensure_ascii=False,
                                ),
                            )
                        if score > best_score:
                            best_score = score
                            save_checkpoint(
                                checkpoint_path=output_dir / "model" / f"{phase_name}_best.pt",
                                model=model,
                                optimizer=optimizer,
                                phase_name=phase_name,
                                frames=frames_done,
                                update_index=global_update,
                                best_score=best_score,
                                current_map_index=map_index,
                                next_map_index=(
                                    map_index + 1 if (map_mastered or map_early_stopped) else map_index
                                ),
                                current_map_name=Path(map_file).name,
                                map_update=map_update,
                                map_mastered=map_mastered,
                                elapsed_sec=row["elapsed_sec"],
                                run_token=run_token,
                            )

                    row["map_best_eval_score"] = (
                        map_best_eval_score if math.isfinite(map_best_eval_score) else float("nan")
                    )
                    row["map_best_eval_completion"] = (
                        map_best_eval_completion
                        if math.isfinite(map_best_eval_completion)
                        else float("nan")
                    )
                    row["map_no_improve_eval_count"] = map_no_improve_eval_count
                    row["map_early_stopped"] = int(map_early_stopped)
                    row["map_stop_reason"] = map_stop_reason

                    save_checkpoint(
                        checkpoint_path=output_dir / "model" / f"{phase_name}_latest.pt",
                        model=model,
                        optimizer=optimizer,
                        phase_name=phase_name,
                        frames=frames_done,
                        update_index=global_update,
                        best_score=best_score,
                        current_map_index=map_index,
                        next_map_index=map_index + 1 if (map_mastered or map_early_stopped) else map_index,
                        current_map_name=Path(map_file).name,
                        map_update=map_update,
                        map_mastered=map_mastered,
                        elapsed_sec=row["elapsed_sec"],
                        run_token=run_token,
                    )
                    if (
                        cfg.checkpoint_every_updates > 0
                        and global_update % cfg.checkpoint_every_updates == 0
                    ):
                        save_time_token = time.strftime("%y%m%d_%H%M%S")
                        save_checkpoint(
                            checkpoint_path=output_dir / "model" / f"{phase_name}_{save_time_token}_{global_update}.pt",
                            model=model,
                            optimizer=optimizer,
                            phase_name=phase_name,
                            frames=frames_done,
                            update_index=global_update,
                            best_score=best_score,
                            current_map_index=map_index,
                            next_map_index=map_index + 1 if (map_mastered or map_early_stopped) else map_index,
                            current_map_name=Path(map_file).name,
                            map_update=map_update,
                            map_mastered=map_mastered,
                            elapsed_sec=row["elapsed_sec"],
                            run_token=run_token,
                        )
                    append_csv_row(metrics_csv, row)
                    progress_write(progress, json.dumps(row, ensure_ascii=False))
                    if logger is not None:
                        logger.log_metrics(row=row, step=frames_done)
                    if frame_budget_enabled:
                        progress.update(1)
                        progress.set_postfix(
                            map=Path(map_file).stem,
                            update=global_update,
                            reward=f"{rollout_metrics['mean_rollout_reward']:.3f}",
                            frames=frames_done,
                        )
                    else:
                        # 不再按固定总步数收尾时，进度条的核心就是：
                        # “已经学会多少张图 + 当前这张图跑了多久 + 还剩多少张图”。
                        rough_eta_sec = estimate_remaining_map_eta(
                            historical_completed_maps=historical_completed_maps,
                            historical_elapsed_sec=historical_elapsed_sec,
                            current_run_mastered_map_seconds=current_run_mastered_map_seconds,
                            remaining_maps=total_map_count - completed_maps,
                            fallback_current_map_elapsed_sec=current_map_elapsed_sec,
                        )
                        postfix = {
                            "已学会": f"{completed_maps}/{total_map_count}",
                            "当前图": f"{current_map_order}/{total_map_count}",
                            "图内更新": map_update,
                            "总步数": frames_done,
                            "本图耗时": format_duration(current_map_elapsed_sec),
                            "估计剩余": format_duration(rough_eta_sec),
                        }
                        if last_autonomy_eval is not None:
                            postfix["成功率"] = f"{last_autonomy_eval['success_rate']:.2f}"
                            postfix["完成度"] = f"{last_autonomy_eval['final_map_completion']:.2f}"
                        else:
                            postfix["奖励"] = f"{rollout_metrics['mean_rollout_reward']:.3f}"
                        progress.set_postfix(postfix)

                    if map_mastered or map_early_stopped:
                        break
            finally:
                close_env(env)

            if map_mastered:
                completed_maps += 1
                map_total_elapsed_sec = max(
                    0.0,
                    (elapsed_before_resume + time.time() - start_time) - map_start_elapsed_sec,
                )
                current_run_mastered_map_seconds.append(map_total_elapsed_sec)
                if not frame_budget_enabled:
                    progress.update(1)
                    remaining_maps = total_map_count - completed_maps
                    rough_eta_sec = estimate_remaining_map_eta(
                        historical_completed_maps=historical_completed_maps,
                        historical_elapsed_sec=historical_elapsed_sec,
                        current_run_mastered_map_seconds=current_run_mastered_map_seconds,
                        remaining_maps=remaining_maps,
                    )
                    progress.set_postfix(
                        已学会=f"{completed_maps}/{total_map_count}",
                        当前图=f"{current_map_order}/{total_map_count}",
                        本图更新=map_update,
                        本图耗时=format_duration(map_total_elapsed_sec),
                        估计剩余=format_duration(rough_eta_sec),
                    )

                map_summary = {
                    "event": "map_mastered",
                    "phase": phase_name,
                    "map_index": map_index,
                    "map_name": Path(map_file).name,
                    "current_map_order": current_map_order,
                    "completed_map_count": completed_maps,
                    "selected_map_count": total_map_count,
                    "map_updates_used": map_update,
                    "map_elapsed_sec": round(map_total_elapsed_sec, 3),
                    "rough_remaining_eta_sec": (
                        round(
                            estimate_remaining_map_eta(
                                historical_completed_maps=historical_completed_maps,
                                historical_elapsed_sec=historical_elapsed_sec,
                                current_run_mastered_map_seconds=current_run_mastered_map_seconds,
                                remaining_maps=total_map_count - completed_maps,
                            ),
                            3,
                        )
                        if estimate_remaining_map_eta(
                            historical_completed_maps=historical_completed_maps,
                            historical_elapsed_sec=historical_elapsed_sec,
                            current_run_mastered_map_seconds=current_run_mastered_map_seconds,
                            remaining_maps=total_map_count - completed_maps,
                        )
                        is not None
                        else None
                    ),
                }
                if last_autonomy_eval is not None:
                    map_summary.update(
                        {
                            "autonomy_success_rate": last_autonomy_eval["success_rate"],
                            "autonomy_final_completion": last_autonomy_eval["final_map_completion"],
                            "autonomy_collision_rate": last_autonomy_eval["collision_rate"],
                            "autonomy_mean_steps_to_success": last_autonomy_eval["mean_steps_to_success"],
                        }
                    )
                if intent_enabled and last_intent_eval is not None:
                    map_summary.update(
                        {
                            "intent_goal_completion_fraction": last_intent_eval["goal_completion_fraction"],
                            "intent_goal_90_rate": last_intent_eval["goal_90_rate"],
                            "intent_goal_saturation_rate": last_intent_eval["goal_saturation_rate"],
                            "intent_steps_to_goal_clear": last_intent_eval["steps_to_goal_clear"],
                        }
                    )
                if last_checkpoint_score is not None:
                    map_summary["checkpoint_score"] = last_checkpoint_score
                progress_write(progress, json.dumps(map_summary, ensure_ascii=False))

            if frame_budget_enabled and not map_mastered:
                # 当前地图还没学会，但本 phase 的预算已经用完了，就直接结束整个阶段。
                break
    finally:
        progress.close()

    return best_score

