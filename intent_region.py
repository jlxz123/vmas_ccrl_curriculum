from __future__ import annotations

"""区域意图几何工具。

本文件只依赖 numpy，负责未知区域提取、候选区域打分、
synthetic goal 生成以及目标区域距离代理计算，
尽量把几何逻辑与 VMAS 场景逻辑解耦。
"""

import math
from collections import deque
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


@dataclass(frozen=True)
class RegionCandidate:
    """一个候选目标区域。

    这里保存的不只是区域本身，还把“为什么选中它”的几个中间分数一起存下来。
    这样后面如果你想调试“为什么这次选到了左上角那块，而不是另一块”，
    就可以直接看 `angle_score / distance_score / size_score / total_score`。
    """

    # 这个候选区域里所有栅格的行索引。
    rows: np.ndarray
    # 这个候选区域里所有栅格的列索引。
    cols: np.ndarray
    # 连通域面积，也就是这个区域包含多少个未知栅格。
    area: int
    # 该区域中离机器人最近的那个栅格，用它作为“区域锚点”。
    anchor_row: int
    anchor_col: int
    # 方向一致性分数，越接近 1 表示越符合手势方向。
    angle_score: float
    # 距离分数，越近越高。
    distance_score: float
    # 面积分数，越大越高。
    size_score: float
    # 综合分数，用于最终排序。
    total_score: float
    # 这个候选在“原始候选列表”里的局部索引。
    # 对在线环境来说，这个字段不是必须的；
    # 但对离线意图数据集很有用，因为训练标签需要知道
    # “当前快照里到底选中了第几个候选区域”。
    proposal_index: int = -1

    def as_mask(self, shape: Sequence[int]) -> np.ndarray:
        """把候选区域重新还原成一个布尔 mask。"""
        mask = np.zeros(shape, dtype=bool)
        mask[self.rows, self.cols] = True
        return mask


@dataclass(frozen=True)
class RegionProposal:
    """角度无关的候选区域描述。

    `RegionCandidate` 是“给定一个方向以后打完分的候选”；
    `RegionProposal` 则是“还没给方向前，这张图里客观存在的候选区域”。

    离线意图数据集需要先把所有候选区域固定下来，
    然后再对很多不同角度去问：“这个角度下应该选哪一片？”
    所以这里把候选区域的静态几何信息单独抽出来。
    """

    rows: np.ndarray
    cols: np.ndarray
    area: int
    anchor_row: int
    anchor_col: int
    anchor_distance: float
    centroid_row: float
    centroid_col: float
    boundary_free_cells: int
    bbox_min_row: int
    bbox_min_col: int
    bbox_max_row: int
    bbox_max_col: int

    def as_mask(self, shape: Sequence[int]) -> np.ndarray:
        """把候选区域还原成 2D 布尔 mask。"""
        mask = np.zeros(shape, dtype=bool)
        mask[self.rows, self.cols] = True
        return mask


def _wrap_angle(angle: float) -> float:
    """把角度规约到 [-pi, pi]，避免角度差在边界处跳变。"""
    return math.atan2(math.sin(angle), math.cos(angle))


def _component_anchor(
    rows: np.ndarray,
    cols: np.ndarray,
    robot_row: int,
    robot_col: int,
) -> tuple[int, int, float]:
    """从一个连通域里找“距离机器人最近的那个格子”。

    这个格子不是区域质心，而是区域锚点。
    这样做的原因是：当一大片区域很长很弯时，质心可能并不代表“机器人最容易靠近的入口”。
    用最近格子更符合“人指向哪个方向的一片区域，机器人先找最近入口靠过去”的直觉。
    """
    row_delta = rows.astype(np.float32) - float(robot_row)
    col_delta = cols.astype(np.float32) - float(robot_col)
    squared_distance = row_delta * row_delta + col_delta * col_delta
    min_index = int(np.argmin(squared_distance))
    return (
        int(rows[min_index]),
        int(cols[min_index]),
        float(math.sqrt(float(squared_distance[min_index]))),
    )


def proposal_anchor_world_angle(
    robot_row: int,
    robot_col: int,
    anchor_row: int,
    anchor_col: int,
) -> float:
    """根据候选锚点计算它相对地图坐标系的全局方向角。"""
    dx = float(anchor_col - robot_col)
    dy = float(robot_row - anchor_row)
    return math.atan2(dy, dx)


def extract_connected_components(mask: np.ndarray) -> List[tuple[np.ndarray, np.ndarray]]:
    """对 2D 布尔 mask 做 4 连通域分解。

    输入通常是“当前还未知的栅格区域”。
    输出中的每个 `(rows, cols)` 就对应一整片未知区域。

    这里明确用 4 连通，而不是 8 连通：
    - 4 连通更符合占据栅格地图里“上下左右实际相接”的拓扑；
    - 斜对角只接触一个角时，不应太激进地当成同一大片区域。
    """
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask.shape}")

    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components: List[tuple[np.ndarray, np.ndarray]] = []

    for row in range(height):
        for col in range(width):
            if not mask[row, col] or visited[row, col]:
                continue

            queue = deque([(row, col)])
            visited[row, col] = True
            rows: List[int] = []
            cols: List[int] = []

            while queue:
                # BFS 扩张整片连通域。
                current_row, current_col = queue.popleft()
                rows.append(current_row)
                cols.append(current_col)

                if current_row > 0 and mask[current_row - 1, current_col] and not visited[current_row - 1, current_col]:
                    visited[current_row - 1, current_col] = True
                    queue.append((current_row - 1, current_col))
                if current_row + 1 < height and mask[current_row + 1, current_col] and not visited[current_row + 1, current_col]:
                    visited[current_row + 1, current_col] = True
                    queue.append((current_row + 1, current_col))
                if current_col > 0 and mask[current_row, current_col - 1] and not visited[current_row, current_col - 1]:
                    visited[current_row, current_col - 1] = True
                    queue.append((current_row, current_col - 1))
                if current_col + 1 < width and mask[current_row, current_col + 1] and not visited[current_row, current_col + 1]:
                    visited[current_row, current_col + 1] = True
                    queue.append((current_row, current_col + 1))

            components.append(
                (
                    np.asarray(rows, dtype=np.int32),
                    np.asarray(cols, dtype=np.int32),
                )
            )

    return components


def build_region_proposals(
    unknown_mask: np.ndarray,
    robot_row: int,
    robot_col: int,
    min_component_cells: int = 64,
    built_map: np.ndarray | None = None,
    built_free_value: int | None = None,
) -> List[RegionProposal]:
    """提取角度无关的未知候选区域。

    这里做的事情只有两步：
    1. 在 `unknown_mask` 上做连通域分解；
    2. 为每片连通域计算静态几何属性。

    返回的顺序是稳定且可复现的：
    先按“离机器人近”排，再按“面积大”排，最后用锚点坐标打破并列。
    这样离线数据集里的局部 candidate id 在同一张快照内是稳定的。
    """
    if (built_map is None) != (built_free_value is None):
        raise ValueError(
            "`built_map` 和 `built_free_value` 要么同时提供，要么都不提供。"
        )

    proposals: List[RegionProposal] = []
    for rows, cols in extract_connected_components(unknown_mask):
        if int(rows.size) < int(min_component_cells):
            continue

        anchor_row, anchor_col, anchor_distance = _component_anchor(
            rows=rows,
            cols=cols,
            robot_row=robot_row,
            robot_col=robot_col,
        )
        boundary_free_cells = 0
        if built_map is not None and built_free_value is not None:
            component_mask = np.zeros_like(unknown_mask, dtype=bool)
            component_mask[rows, cols] = True
            boundary_free_cells = int(
                np.count_nonzero(
                    adjacent_free_boundary_mask(
                        remaining_unknown_mask=component_mask,
                        built_map=built_map,
                        built_free_value=int(built_free_value),
                    )
                )
            )

        proposals.append(
            RegionProposal(
                rows=rows,
                cols=cols,
                area=int(rows.size),
                anchor_row=anchor_row,
                anchor_col=anchor_col,
                anchor_distance=float(anchor_distance),
                centroid_row=float(rows.mean()),
                centroid_col=float(cols.mean()),
                boundary_free_cells=boundary_free_cells,
                bbox_min_row=int(rows.min()),
                bbox_min_col=int(cols.min()),
                bbox_max_row=int(rows.max()),
                bbox_max_col=int(cols.max()),
            )
        )

    proposals.sort(
        key=lambda proposal: (
            round(proposal.anchor_distance, 6),
            -proposal.area,
            proposal.anchor_row,
            proposal.anchor_col,
        )
    )
    return proposals


def score_region_proposals(
    proposals: Sequence[RegionProposal],
    map_shape: Sequence[int],
    robot_row: int,
    robot_col: int,
    target_world_angle: float,
    angle_weight: float = 0.60,
    distance_weight: float = 0.25,
    size_weight: float = 0.15,
) -> List[RegionCandidate]:
    """给一组静态候选区域按指定方向打分。"""
    if not proposals:
        return []

    max_area = max(int(proposal.area) for proposal in proposals)
    map_diag = max(math.hypot(float(map_shape[0]), float(map_shape[1])), 1.0)
    candidates: List[RegionCandidate] = []

    for proposal_index, proposal in enumerate(proposals):
        anchor_angle = proposal_anchor_world_angle(
            robot_row=robot_row,
            robot_col=robot_col,
            anchor_row=proposal.anchor_row,
            anchor_col=proposal.anchor_col,
        )
        angle_score = max(
            0.0,
            math.cos(_wrap_angle(anchor_angle - float(target_world_angle))),
        )
        distance_score = 1.0 - min(float(proposal.anchor_distance) / map_diag, 1.0)
        size_score = math.sqrt(float(proposal.area) / float(max_area))
        total_score = (
            angle_weight * angle_score
            + distance_weight * distance_score
            + size_weight * size_score
        )
        candidates.append(
            RegionCandidate(
                rows=proposal.rows,
                cols=proposal.cols,
                area=int(proposal.area),
                anchor_row=proposal.anchor_row,
                anchor_col=proposal.anchor_col,
                angle_score=float(angle_score),
                distance_score=float(distance_score),
                size_score=float(size_score),
                total_score=float(total_score),
                proposal_index=proposal_index,
            )
        )

    candidates.sort(key=lambda candidate: candidate.total_score, reverse=True)
    return candidates


def build_region_candidates(
    unknown_mask: np.ndarray,
    robot_row: int,
    robot_col: int,
    target_world_angle: float,
    min_component_cells: int = 64,
    angle_weight: float = 0.60,
    distance_weight: float = 0.25,
    size_weight: float = 0.15,
) -> List[RegionCandidate]:
    """把所有候选未知连通域打分并排序。

    打分公式和我们前面讨论的一样：
    `total = 0.60 * angle + 0.25 * distance + 0.15 * size`

    其中：
    - `angle` 关心这片区域是不是大体位于手势指向方向；
    - `distance` 避免系统老去选特别远的大区域；
    - `size` 避免系统只盯着一点点碎片未知块。
    """
    proposals = build_region_proposals(
        unknown_mask=unknown_mask,
        robot_row=robot_row,
        robot_col=robot_col,
        min_component_cells=min_component_cells,
    )
    return score_region_proposals(
        proposals=proposals,
        map_shape=unknown_mask.shape,
        robot_row=robot_row,
        robot_col=robot_col,
        target_world_angle=target_world_angle,
        angle_weight=angle_weight,
        distance_weight=distance_weight,
        size_weight=size_weight,
    )


def select_directional_region(
    unknown_mask: np.ndarray,
    robot_row: int,
    robot_col: int,
    target_world_angle: float,
    min_component_cells: int = 64,
    min_angle_score: float = 0.40,
    angle_weight: float = 0.60,
    distance_weight: float = 0.25,
    size_weight: float = 0.15,
) -> RegionCandidate | None:
    """按方向选择一个目标区域。

    返回值是“得分最高且方向分数足够高”的那一片未知区域；
    如果没有候选，或者最佳候选方向明显不对，就返回 `None`，
    由上层决定忽略这次手势。
    """
    candidates = build_region_candidates(
        unknown_mask=unknown_mask,
        robot_row=robot_row,
        robot_col=robot_col,
        target_world_angle=target_world_angle,
        min_component_cells=min_component_cells,
        angle_weight=angle_weight,
        distance_weight=distance_weight,
        size_weight=size_weight,
    )
    if not candidates:
        return None

    best = candidates[0]
    if best.angle_score < float(min_angle_score):
        return None
    return best


def select_directional_region_index(
    proposals: Sequence[RegionProposal],
    map_shape: Sequence[int],
    robot_row: int,
    robot_col: int,
    target_world_angle: float,
    min_angle_score: float = 0.40,
    angle_weight: float = 0.60,
    distance_weight: float = 0.25,
    size_weight: float = 0.15,
) -> int | None:
    """在一组固定候选里返回“当前角度应该选中的局部候选索引”。

    这个接口主要服务离线数据集：
    - 候选区域列表先固定；
    - 再对很多个不同角度反复查询；
    - 每次得到一个局部 candidate id 或 `None`。
    """
    candidates = score_region_proposals(
        proposals=proposals,
        map_shape=map_shape,
        robot_row=robot_row,
        robot_col=robot_col,
        target_world_angle=target_world_angle,
        angle_weight=angle_weight,
        distance_weight=distance_weight,
        size_weight=size_weight,
    )
    if not candidates:
        return None

    best = candidates[0]
    if best.angle_score < float(min_angle_score):
        return None
    return int(best.proposal_index)


def adjacent_free_boundary_mask(
    remaining_unknown_mask: np.ndarray,
    built_map: np.ndarray,
    built_free_value: int,
) -> np.ndarray:
    """求“剩余目标未知区域”的已知自由边界。

    这个边界是 reward 里 approach shaping 的关键：
    我们不要求机器人一定已经钻进目标区域，
    只要它越来越接近“能够继续把这片区域探清的入口边界”，
    就应该得到一点点靠近奖励。
    """
    if remaining_unknown_mask.ndim != 2:
        raise ValueError(
            f"Expected a 2D mask, got shape {remaining_unknown_mask.shape}"
        )

    # `adjacent` 表示：某个格子是否与剩余目标未知栅格四邻接。
    adjacent = np.zeros_like(remaining_unknown_mask, dtype=bool)
    adjacent[1:, :] |= remaining_unknown_mask[:-1, :]
    adjacent[:-1, :] |= remaining_unknown_mask[1:, :]
    adjacent[:, 1:] |= remaining_unknown_mask[:, :-1]
    adjacent[:, :-1] |= remaining_unknown_mask[:, 1:]
    return adjacent & (built_map == built_free_value)


def choose_synthetic_goal_component(
    unknown_mask: np.ndarray,
    robot_row: int,
    robot_col: int,
    rng: np.random.Generator,
    min_component_cells: int = 64,
    distance_weight: float = 0.70,
    size_weight: float = 0.30,
) -> np.ndarray | None:
    """为 Phase B 训练随机采样一个 synthetic goal。

    这里不再用手势角度，而是按“近一些 + 稍大一些”的偏好采样。
    这样做的目的不是模拟真实人类，而是给训练提供更稳定的区域目标分布，
    让策略先学会“拿到一个区域目标后该怎么去探清它”。
    """
    components = [
        (rows, cols)
        for rows, cols in extract_connected_components(unknown_mask)
        if int(rows.size) >= int(min_component_cells)
    ]
    if not components:
        return None

    max_area = max(int(rows.size) for rows, _ in components)
    map_diag = max(math.hypot(unknown_mask.shape[0], unknown_mask.shape[1]), 1.0)
    scores: List[float] = []

    for rows, cols in components:
        # synthetic goal 的采样偏好更保守：
        # 近区域权重大一些，避免训练早期经常抽到非常远的目标导致学习不稳定。
        _, _, anchor_distance = _component_anchor(
            rows=rows,
            cols=cols,
            robot_row=robot_row,
            robot_col=robot_col,
        )
        distance_score = 1.0 - min(anchor_distance / map_diag, 1.0)
        size_score = math.sqrt(float(rows.size) / float(max_area))
        scores.append(
            max(
                1e-6,
                distance_weight * distance_score + size_weight * size_score,
            )
        )

    # 按分数归一化后做随机采样，而不是永远取 argmax。
    # 这样 Phase B 的目标分布会更丰富，不至于陷入一种固定模式。
    probabilities = np.asarray(scores, dtype=np.float64)
    probabilities /= probabilities.sum()
    selected_index = int(rng.choice(len(components), p=probabilities))
    rows, cols = components[selected_index]
    selected_mask = np.zeros_like(unknown_mask, dtype=bool)
    selected_mask[rows, cols] = True
    return selected_mask


def min_distance_to_cells(
    position_xy: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    map_cell_size: float,
    world_size_x: float,
    world_size_y: float,
) -> float:
    """计算机器人到一组栅格中心点的最小欧氏距离（单位：米）。"""
    if rows.size == 0:
        return math.inf

    # 先把栅格坐标换回 VMAS 世界坐标，再算真实距离。
    x_centers = (cols.astype(np.float32) + 0.5) * float(map_cell_size) - float(world_size_x) / 2.0
    y_centers = float(world_size_y) / 2.0 - (rows.astype(np.float32) + 0.5) * float(map_cell_size)
    dx = x_centers - float(position_xy[0])
    dy = y_centers - float(position_xy[1])
    return float(np.sqrt(dx * dx + dy * dy).min(initial=np.inf))

