from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass
from typing import Deque

import numpy as np
import torch

from discrete_action_space import DISCRETE_ACTION_NAMES
from intent_region import adjacent_free_boundary_mask, build_region_proposals


_FORWARD_ACTION_ID = DISCRETE_ACTION_NAMES.index("forward")
_TURN_LEFT_ACTION_ID = DISCRETE_ACTION_NAMES.index("turn_left")
_TURN_RIGHT_ACTION_ID = DISCRETE_ACTION_NAMES.index("turn_right")
_FORWARD_LEFT_ACTION_ID = DISCRETE_ACTION_NAMES.index("forward_left")
_FORWARD_RIGHT_ACTION_ID = DISCRETE_ACTION_NAMES.index("forward_right")


@dataclass
class RescuePlan:
    path_cells: list[tuple[int, int]]
    goal_row: int
    goal_col: int
    anchor_row: int
    anchor_col: int
    target_rows: np.ndarray
    target_cols: np.ndarray
    score: float
    travel_cost: float
    goal_clearance_steps: int
    min_path_clearance_steps: int


@dataclass
class AStarPathResult:
    path_cells: list[tuple[int, int]]
    travel_cost: float
    goal_clearance_steps: int
    min_path_clearance_steps: int


@dataclass
class RescueEnvState:
    completion_history: Deque[float]
    cooldown_steps_remaining: int = 0
    active_steps: int = 0
    steps_since_replan: int = 0
    path_cursor: int = 0
    last_completion_gain: float = 0.0
    plan: RescuePlan | None = None


class RescueReplayBuffer:
    """保存 teacher 接管时的状态-动作样本，供 actor 做辅助 BC。"""

    def __init__(self, capacity: int):
        self.capacity = max(1, int(capacity))
        self._s_map: Deque[torch.Tensor] = deque(maxlen=self.capacity)
        self._s_sensor: Deque[torch.Tensor] = deque(maxlen=self.capacity)
        self._action: Deque[torch.Tensor] = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self._action)

    def add(
        self,
        s_map: torch.Tensor,
        s_sensor: torch.Tensor,
        action_ids: torch.Tensor,
    ):
        if action_ids.numel() == 0:
            return
        map_cpu = s_map.detach().to(device="cpu", dtype=torch.float32)
        sensor_cpu = s_sensor.detach().to(device="cpu", dtype=torch.float32)
        action_cpu = action_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        count = int(action_cpu.shape[0])
        for sample_index in range(count):
            self._s_map.append(map_cpu[sample_index].clone())
            self._s_sensor.append(sensor_cpu[sample_index].clone())
            self._action.append(action_cpu[sample_index].clone())

    def sample(
        self,
        batch_size: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        if len(self) == 0:
            raise ValueError("RescueReplayBuffer is empty")
        sample_count = min(int(batch_size), len(self))
        indices = np.random.choice(len(self), size=sample_count, replace=False)
        s_map = torch.stack([self._s_map[int(index)] for index in indices], dim=0)
        s_sensor = torch.stack([self._s_sensor[int(index)] for index in indices], dim=0)
        action = torch.stack([self._action[int(index)] for index in indices], dim=0)
        return {
            "s_map": s_map.to(device=device, dtype=torch.float32),
            "s_sensor": s_sensor.to(device=device, dtype=torch.float32),
            "action": action.to(device=device, dtype=torch.long),
        }


def _wrap_angle(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def _manhattan_distance(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(int(a[0]) - int(b[0])) + abs(int(a[1]) - int(b[1]))


def _multi_source_grid_distance(seed_mask: np.ndarray) -> np.ndarray:
    height, width = seed_mask.shape
    max_distance = height + width + 1
    distance = np.full((height, width), fill_value=max_distance, dtype=np.int32)
    queue: deque[tuple[int, int]] = deque()

    seed_rows, seed_cols = np.nonzero(seed_mask)
    for row, col in zip(seed_rows.tolist(), seed_cols.tolist()):
        distance[row, col] = 0
        queue.append((int(row), int(col)))

    while queue:
        row, col = queue.popleft()
        next_distance = int(distance[row, col]) + 1
        for next_row, next_col in (
            (row - 1, col),
            (row + 1, col),
            (row, col - 1),
            (row, col + 1),
        ):
            if not (0 <= next_row < height and 0 <= next_col < width):
                continue
            if next_distance >= int(distance[next_row, next_col]):
                continue
            distance[next_row, next_col] = next_distance
            queue.append((next_row, next_col))

    return distance


def _build_wall_avoidance_costmap(
    *,
    scenario,
    env_index: int,
    free_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """构建一个简化版 costmap。

    思路不是把贴墙路径直接禁掉，而是：
    - 距离已知障碍越近，走这格的代价越大；
    - 仍然允许通过窄门/窄道，但只有在确实必要时才会贴着墙走。
    """
    built_map = scenario.built_map[env_index]
    obstacle_mask = (
        (built_map == scenario.built_occupied_value)
        | (built_map == scenario.built_background_value)
    )
    if not bool(np.any(obstacle_mask)):
        max_distance = free_mask.shape[0] + free_mask.shape[1] + 1
        return (
            np.zeros(free_mask.shape, dtype=np.float32),
            np.full(free_mask.shape, fill_value=max_distance, dtype=np.int32),
        )

    clearance_steps = _multi_source_grid_distance(obstacle_mask)
    mapping_cell_size = max(float(getattr(scenario, "mapping_cell_size", 1.0)), 1e-6)
    preferred_clearance_m = max(
        float(getattr(scenario, "known_obstacle_clearance_threshold", 0.35)) + 0.12,
        float(getattr(scenario, "obstacle_inflation", 0.0)) + 0.12,
        0.45,
    )
    preferred_clearance_steps = max(
        2,
        int(math.ceil(preferred_clearance_m / mapping_cell_size)),
    )

    effective_clearance = np.clip(
        clearance_steps.astype(np.float32) - 1.0,
        a_min=0.0,
        a_max=float(preferred_clearance_steps),
    )
    penalty_ratio = 1.0 - (
        effective_clearance / float(max(preferred_clearance_steps, 1))
    )
    penalty_map = 6.0 * (penalty_ratio ** 2)
    penalty_map = penalty_map.astype(np.float32, copy=False)
    penalty_map[~free_mask] = np.inf
    return penalty_map, clearance_steps


def _astar_path(
    free_mask: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    *,
    step_penalty_map: np.ndarray | None = None,
    clearance_steps: np.ndarray | None = None,
) -> AStarPathResult | None:
    if step_penalty_map is None:
        step_penalty_map = np.zeros(free_mask.shape, dtype=np.float32)
    if clearance_steps is None:
        clearance_steps = np.zeros(free_mask.shape, dtype=np.int32)
    if start == goal:
        return AStarPathResult(
            path_cells=[start],
            travel_cost=0.0,
            goal_clearance_steps=int(clearance_steps[goal[0], goal[1]]),
            min_path_clearance_steps=int(clearance_steps[start[0], start[1]]),
        )
    if not free_mask[goal[0], goal[1]]:
        return None

    height, width = free_mask.shape
    open_heap: list[tuple[float, float, tuple[int, int]]] = []
    heapq.heappush(open_heap, (float(_manhattan_distance(start, goal)), 0.0, start))
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    closed: set[tuple[int, int]] = set()

    while open_heap:
        _, current_g, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return AStarPathResult(
                path_cells=path,
                travel_cost=float(current_g),
                goal_clearance_steps=int(clearance_steps[goal[0], goal[1]]),
                min_path_clearance_steps=int(
                    min(int(clearance_steps[row, col]) for row, col in path)
                ),
            )

        closed.add(current)
        row, col = current
        for next_row, next_col in (
            (row - 1, col),
            (row + 1, col),
            (row, col - 1),
            (row, col + 1),
        ):
            if not (0 <= next_row < height and 0 <= next_col < width):
                continue
            if not free_mask[next_row, next_col]:
                continue

            neighbor = (next_row, next_col)
            movement_cost = 1.0 + float(step_penalty_map[next_row, next_col])
            tentative_g = float(current_g) + movement_cost
            if tentative_g >= g_score.get(neighbor, float("inf")):
                continue
            g_score[neighbor] = tentative_g
            came_from[neighbor] = current
            heuristic = float(_manhattan_distance(neighbor, goal))
            heapq.heappush(
                open_heap,
                (tentative_g + heuristic, tentative_g, neighbor),
            )
    return None


def _pick_best_frontier_plan(
    *,
    scenario,
    env_index: int,
    robot_row: int,
    robot_col: int,
    min_component_cells: int,
    distance_weight: float,
    boundary_weight: float,
    size_weight: float,
) -> RescuePlan | None:
    built_map = scenario.built_map[env_index]
    unknown_mask = built_map == scenario.built_unknown_value
    if not bool(np.any(unknown_mask)):
        return None

    proposals = build_region_proposals(
        unknown_mask=unknown_mask,
        robot_row=robot_row,
        robot_col=robot_col,
        min_component_cells=min_component_cells,
        built_map=built_map,
        built_free_value=scenario.built_free_value,
    )
    if not proposals:
        return None

    free_mask = built_map == scenario.built_free_value
    if 0 <= robot_row < free_mask.shape[0] and 0 <= robot_col < free_mask.shape[1]:
        free_mask = free_mask.copy()
        free_mask[robot_row, robot_col] = True
    step_penalty_map, clearance_steps = _build_wall_avoidance_costmap(
        scenario=scenario,
        env_index=env_index,
        free_mask=free_mask,
    )

    best_plan: RescuePlan | None = None
    best_priority: tuple[float, int, int, int, float, float] | None = None

    for proposal in proposals:
        proposal_mask = proposal.as_mask(built_map.shape)
        boundary_mask = adjacent_free_boundary_mask(
            proposal_mask,
            built_map,
            scenario.built_free_value,
        )
        boundary_cells = np.argwhere(boundary_mask)
        if boundary_cells.shape[0] == 0:
            continue

        selected_goal = _select_best_boundary_path(
            boundary_cells=boundary_cells,
            free_mask=free_mask,
            robot_row=robot_row,
            robot_col=robot_col,
            step_penalty_map=step_penalty_map,
            clearance_steps=clearance_steps,
        )
        if selected_goal is None:
            continue
        goal_row, goal_col, selected_result = selected_goal

        path_distance = max(len(selected_result.path_cells) - 1, 0)
        total_score = (
            -float(distance_weight) * float(selected_result.travel_cost)
            + float(boundary_weight) * float(proposal.boundary_free_cells)
            + float(size_weight) * float(proposal.area)
        )
        candidate_priority = (
            float(selected_result.travel_cost),
            -int(selected_result.goal_clearance_steps),
            -int(selected_result.min_path_clearance_steps),
            -float(proposal.boundary_free_cells),
            -float(proposal.area),
            float(path_distance),
        )
        if best_priority is not None and candidate_priority >= best_priority:
            continue

        best_priority = candidate_priority
        best_plan = RescuePlan(
            path_cells=selected_result.path_cells,
            goal_row=goal_row,
            goal_col=goal_col,
            anchor_row=int(proposal.anchor_row),
            anchor_col=int(proposal.anchor_col),
            target_rows=proposal.rows.copy(),
            target_cols=proposal.cols.copy(),
            score=float(total_score),
            travel_cost=float(selected_result.travel_cost),
            goal_clearance_steps=int(selected_result.goal_clearance_steps),
            min_path_clearance_steps=int(selected_result.min_path_clearance_steps),
        )

    return best_plan


def _select_best_boundary_path(
    *,
    boundary_cells: np.ndarray,
    free_mask: np.ndarray,
    robot_row: int,
    robot_col: int,
    step_penalty_map: np.ndarray,
    clearance_steps: np.ndarray,
) -> tuple[int, int, AStarPathResult] | None:
    if boundary_cells.shape[0] == 0:
        return None

    squared_distance = (
        (boundary_cells[:, 0].astype(np.float32) - float(robot_row)) ** 2
        + (boundary_cells[:, 1].astype(np.float32) - float(robot_col)) ** 2
    )
    boundary_clearance = clearance_steps[
        boundary_cells[:, 0],
        boundary_cells[:, 1],
    ]
    search_order = np.lexsort(
        (
            -boundary_clearance.astype(np.int32),
            squared_distance.astype(np.float32),
        )
    )
    selected_result: AStarPathResult | None = None
    goal_row = -1
    goal_col = -1
    best_boundary_priority: tuple[float, int, int, int] | None = None
    max_goal_trials = min(24, int(boundary_cells.shape[0]))
    for local_index in search_order[:max_goal_trials]:
        candidate_row = int(boundary_cells[int(local_index), 0])
        candidate_col = int(boundary_cells[int(local_index), 1])
        candidate_result = _astar_path(
            free_mask,
            start=(robot_row, robot_col),
            goal=(candidate_row, candidate_col),
            step_penalty_map=step_penalty_map,
            clearance_steps=clearance_steps,
        )
        if candidate_result is None:
            continue
        boundary_priority = (
            float(candidate_result.travel_cost),
            len(candidate_result.path_cells),
            -int(candidate_result.goal_clearance_steps),
            -int(candidate_result.min_path_clearance_steps),
        )
        if best_boundary_priority is not None and boundary_priority >= best_boundary_priority:
            continue
        best_boundary_priority = boundary_priority
        selected_result = candidate_result
        goal_row = candidate_row
        goal_col = candidate_col

    if selected_result is None:
        return None
    return goal_row, goal_col, selected_result


class FrontierRescueManager:
    """训练期 frontier rescue teacher。

    逻辑很简单：
    - 最近一段时间探索率几乎不涨，就认为进入了低效状态；
    - 在当前已知 free 栅格上用“带避墙 costmap 的 A*”规划到更合适的 frontier；
    - 接管期间把 expert 样本写进 BC buffer；
    - 一旦目标 frontier 对应 unknown 区域被更新，就结束接管。
    """

    def __init__(
        self,
        *,
        num_envs: int,
        enabled_env_mask: np.ndarray | list[bool] | tuple[bool, ...] | None = None,
        window_steps: int,
        completion_gain_threshold: float,
        timeout_steps: int,
        cooldown_steps: int,
        min_component_cells: int,
        distance_weight: float,
        boundary_weight: float,
        size_weight: float,
        buffer_capacity: int,
        path_lookahead_cells: int = 6,
        replan_interval_steps: int = 5,
    ):
        history_length = max(2, int(window_steps) + 1)
        self.num_envs = int(num_envs)
        if enabled_env_mask is None:
            self.enabled_env_mask = np.ones(self.num_envs, dtype=bool)
        else:
            self.enabled_env_mask = np.asarray(enabled_env_mask, dtype=bool).reshape(-1)
            if self.enabled_env_mask.shape[0] != self.num_envs:
                raise ValueError(
                    f"enabled_env_mask length mismatch: expected {self.num_envs}, got {self.enabled_env_mask.shape[0]}"
                )
        self.window_steps = int(window_steps)
        self.completion_gain_threshold = float(completion_gain_threshold)
        self.timeout_steps = int(timeout_steps)
        self.cooldown_steps = int(cooldown_steps)
        self.min_component_cells = int(min_component_cells)
        self.distance_weight = float(distance_weight)
        self.boundary_weight = float(boundary_weight)
        self.size_weight = float(size_weight)
        self.path_lookahead_cells = max(1, int(path_lookahead_cells))
        self.replan_interval_steps = max(1, int(replan_interval_steps))
        self.states = [
            RescueEnvState(completion_history=deque(maxlen=history_length))
            for _ in range(self.num_envs)
        ]
        self.buffer = RescueReplayBuffer(buffer_capacity)
        self._initialized = False

    def _reset_state(
        self,
        env_index: int,
        completion: float,
        *,
        clear_cooldown: bool,
    ):
        state = self.states[env_index]
        state.plan = None
        state.path_cursor = 0
        state.active_steps = 0
        state.steps_since_replan = 0
        state.last_completion_gain = 0.0
        if clear_cooldown:
            state.cooldown_steps_remaining = 0
        state.completion_history.clear()
        state.completion_history.append(float(completion))

    def _deactivate_plan(
        self,
        env_index: int,
        completion: float,
        *,
        with_cooldown: bool,
    ):
        state = self.states[env_index]
        state.plan = None
        state.path_cursor = 0
        state.active_steps = 0
        state.steps_since_replan = 0
        state.last_completion_gain = 0.0
        if with_cooldown:
            state.cooldown_steps_remaining = max(0, int(self.cooldown_steps))
        state.completion_history.clear()
        state.completion_history.append(float(completion))

    def ensure_initialized(self, env):
        if self._initialized:
            return
        completion = (
            env.scenario.mapping_completion.detach().cpu().numpy().astype(np.float32)
        )
        for env_index in range(self.num_envs):
            self._reset_state(
                env_index,
                float(completion[env_index]),
                clear_cooldown=True,
            )
        self._initialized = True

    def reset_envs(
        self,
        env,
        env_mask: torch.Tensor | None,
    ):
        if env_mask is None:
            return
        env_mask_cpu = env_mask.detach().to(device="cpu", dtype=torch.bool).numpy()
        if not bool(env_mask_cpu.any()):
            return
        completion = (
            env.scenario.mapping_completion.detach().cpu().numpy().astype(np.float32)
        )
        for env_index in np.flatnonzero(env_mask_cpu).tolist():
            self._reset_state(
                int(env_index),
                float(completion[int(env_index)]),
                clear_cooldown=True,
            )

    def _should_trigger(self, env_index: int) -> bool:
        if not bool(self.enabled_env_mask[env_index]):
            return False
        state = self.states[env_index]
        if state.plan is not None:
            return False
        if len(state.completion_history) < state.completion_history.maxlen:
            return False
        completion_gain = (
            float(state.completion_history[-1]) - float(state.completion_history[0])
        )
        state.last_completion_gain = completion_gain
        return completion_gain < self.completion_gain_threshold

    def _remaining_target_unknown_cells(
        self,
        scenario,
        env_index: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        state = self.states[env_index]
        if state.plan is None:
            return (
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.int32),
            )
        current_values = scenario.built_map[
            env_index,
            state.plan.target_rows,
            state.plan.target_cols,
        ]
        remaining_mask = current_values == scenario.built_unknown_value
        return (
            state.plan.target_rows[remaining_mask],
            state.plan.target_cols[remaining_mask],
        )

    def _target_region_exhausted(self, scenario, env_index: int) -> bool:
        remaining_rows, _ = self._remaining_target_unknown_cells(scenario, env_index)
        return int(remaining_rows.shape[0]) == 0

    def _build_plan(self, env, env_index: int) -> RescuePlan | None:
        scenario = env.scenario
        agent = scenario.world.agents[0]
        robot_row, robot_col = scenario._world_to_built_grid(
            agent.state.pos[env_index]
        )
        return _pick_best_frontier_plan(
            scenario=scenario,
            env_index=env_index,
            robot_row=robot_row,
            robot_col=robot_col,
            min_component_cells=self.min_component_cells,
            distance_weight=self.distance_weight,
            boundary_weight=self.boundary_weight,
            size_weight=self.size_weight,
        )

    def _rebuild_plan_to_current_target(
        self,
        env,
        env_index: int,
    ) -> RescuePlan | None:
        state = self.states[env_index]
        if state.plan is None:
            return None

        scenario = env.scenario
        remaining_rows, remaining_cols = self._remaining_target_unknown_cells(
            scenario,
            env_index,
        )
        if remaining_rows.shape[0] == 0:
            return None

        agent = scenario.world.agents[0]
        robot_row, robot_col = scenario._world_to_built_grid(
            agent.state.pos[env_index]
        )
        built_map = scenario.built_map[env_index]
        target_mask = np.zeros(built_map.shape, dtype=bool)
        target_mask[remaining_rows, remaining_cols] = True
        boundary_mask = adjacent_free_boundary_mask(
            target_mask,
            built_map,
            scenario.built_free_value,
        )
        boundary_cells = np.argwhere(boundary_mask)
        if boundary_cells.shape[0] == 0:
            return None

        free_mask = built_map == scenario.built_free_value
        if 0 <= robot_row < free_mask.shape[0] and 0 <= robot_col < free_mask.shape[1]:
            free_mask = free_mask.copy()
            free_mask[robot_row, robot_col] = True
        step_penalty_map, clearance_steps = _build_wall_avoidance_costmap(
            scenario=scenario,
            env_index=env_index,
            free_mask=free_mask,
        )
        selected_goal = _select_best_boundary_path(
            boundary_cells=boundary_cells,
            free_mask=free_mask,
            robot_row=robot_row,
            robot_col=robot_col,
            step_penalty_map=step_penalty_map,
            clearance_steps=clearance_steps,
        )
        if selected_goal is None:
            return None
        goal_row, goal_col, selected_result = selected_goal

        anchor_index = int(
            np.argmin(
                (remaining_rows.astype(np.float32) - float(goal_row)) ** 2
                + (remaining_cols.astype(np.float32) - float(goal_col)) ** 2
            )
        )
        return RescuePlan(
            path_cells=selected_result.path_cells,
            goal_row=int(goal_row),
            goal_col=int(goal_col),
            anchor_row=int(remaining_rows[anchor_index]),
            anchor_col=int(remaining_cols[anchor_index]),
            target_rows=state.plan.target_rows.copy(),
            target_cols=state.plan.target_cols.copy(),
            score=float(state.plan.score),
            travel_cost=float(selected_result.travel_cost),
            goal_clearance_steps=int(selected_result.goal_clearance_steps),
            min_path_clearance_steps=int(selected_result.min_path_clearance_steps),
        )

    def _path_needs_replan(
        self,
        scenario,
        env_index: int,
    ) -> bool:
        state = self.states[env_index]
        if state.plan is None:
            return False
        if state.steps_since_replan >= self.replan_interval_steps:
            return True
        if len(state.plan.path_cells) == 0:
            return True
        if state.path_cursor >= len(state.plan.path_cells):
            return True

        built_map = scenario.built_map[env_index]
        if built_map[state.plan.goal_row, state.plan.goal_col] != scenario.built_free_value:
            return True

        scan_until = min(
            len(state.plan.path_cells),
            max(state.path_cursor + 1, state.path_cursor + self.path_lookahead_cells + 1),
        )
        for row, col in state.plan.path_cells[state.path_cursor:scan_until]:
            if built_map[row, col] != scenario.built_free_value:
                return True
        return False

    def _select_target_cell(
        self,
        scenario,
        env_index: int,
    ) -> tuple[int, int] | None:
        state = self.states[env_index]
        if state.plan is None:
            return None

        agent = scenario.world.agents[0]
        current_row, current_col = scenario._world_to_built_grid(
            agent.state.pos[env_index]
        )
        path = state.plan.path_cells
        if len(path) == 0:
            return None

        start_index = min(int(state.path_cursor), len(path) - 1)
        nearest_index = min(
            range(start_index, len(path)),
            key=lambda idx: _manhattan_distance(
                (current_row, current_col),
                path[idx],
            ),
        )
        state.path_cursor = int(nearest_index)

        lookahead_index = min(
            state.path_cursor + self.path_lookahead_cells,
            len(path) - 1,
        )
        target_row, target_col = path[lookahead_index]
        return int(target_row), int(target_col)

    def _teacher_action_id(self, env, env_index: int) -> int | None:
        scenario = env.scenario
        agent = scenario.world.agents[0]
        target_cell = self._select_target_cell(scenario, env_index)
        if target_cell is None:
            return None

        position = agent.state.pos[env_index].detach().cpu().numpy().reshape(-1)
        rotation = float(agent.state.rot[env_index].detach().cpu().reshape(-1)[0].item())
        target_world = scenario._built_grid_center_to_world(
            float(target_cell[0]),
            float(target_cell[1]),
        )
        delta_x = float(target_world[0] - position[0])
        delta_y = float(target_world[1] - position[1])
        desired_angle = math.atan2(delta_y, delta_x)
        angle_error = _wrap_angle(desired_angle - rotation)

        if abs(angle_error) > 0.85:
            return _TURN_LEFT_ACTION_ID if angle_error > 0.0 else _TURN_RIGHT_ACTION_ID
        if abs(angle_error) > 0.30:
            return _FORWARD_LEFT_ACTION_ID if angle_error > 0.0 else _FORWARD_RIGHT_ACTION_ID
        return _FORWARD_ACTION_ID

    def maybe_override_actions(
        self,
        *,
        env,
        current_obs: dict[str, torch.Tensor],
        policy_action_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor | int]:
        self.ensure_initialized(env)
        scenario = env.scenario
        executed_action_ids = policy_action_ids.detach().clone()
        intervention_mask = torch.zeros_like(
            policy_action_ids,
            dtype=torch.bool,
        )
        trigger_count = 0

        for env_index in range(self.num_envs):
            if not bool(self.enabled_env_mask[env_index]):
                continue
            state = self.states[env_index]
            current_completion = float(scenario.mapping_completion[env_index].item())

            if state.plan is not None and self._target_region_exhausted(scenario, env_index):
                self._deactivate_plan(
                    env_index,
                    current_completion,
                    with_cooldown=True,
                )
                continue

            if state.plan is None:
                if state.cooldown_steps_remaining > 0:
                    state.cooldown_steps_remaining -= 1
                    continue
                if not self._should_trigger(env_index):
                    continue
                plan = self._build_plan(env, env_index)
                if plan is None:
                    state.cooldown_steps_remaining = max(1, self.cooldown_steps // 2)
                    continue
                state.plan = plan
                state.path_cursor = 0
                state.active_steps = 0
                state.steps_since_replan = 0
                trigger_count += 1

            if state.active_steps >= self.timeout_steps:
                self._deactivate_plan(
                    env_index,
                    current_completion,
                    with_cooldown=True,
                )
                continue

            if self._path_needs_replan(scenario, env_index):
                replanned = self._rebuild_plan_to_current_target(env, env_index)
                if replanned is None:
                    self._deactivate_plan(
                        env_index,
                        current_completion,
                        with_cooldown=True,
                    )
                    continue
                state.plan = replanned
                state.path_cursor = 0
                state.steps_since_replan = 0

            teacher_action_id = self._teacher_action_id(env, env_index)
            if teacher_action_id is None:
                self._deactivate_plan(
                    env_index,
                    current_completion,
                    with_cooldown=True,
                )
                continue

            executed_action_ids[env_index] = int(teacher_action_id)
            intervention_mask[env_index] = True
            state.active_steps += 1
            state.steps_since_replan += 1

        if bool(intervention_mask.any().item()):
            self.buffer.add(
                current_obs["s_map"][intervention_mask],
                current_obs["s_sensor"][intervention_mask],
                executed_action_ids[intervention_mask],
            )

        return {
            "executed_action_ids": executed_action_ids,
            "intervention_mask": intervention_mask,
            "trigger_count": int(trigger_count),
            "buffer_size": int(len(self.buffer)),
        }

    def after_step(
        self,
        *,
        env,
        info: dict[str, torch.Tensor],
        done_flags: torch.Tensor,
    ) -> dict[str, int]:
        self.ensure_initialized(env)
        scenario = env.scenario
        completion_tensor = info.get("mapping_completion", None)
        if completion_tensor is None:
            completion_values = (
                scenario.mapping_completion.detach().cpu().numpy().astype(np.float32)
            )
        else:
            completion_values = (
                completion_tensor.detach().cpu().reshape(-1).numpy().astype(np.float32)
            )

        done_values = done_flags.detach().to(device="cpu", dtype=torch.bool).numpy()
        frontier_updated_count = 0

        for env_index in range(self.num_envs):
            if not bool(self.enabled_env_mask[env_index]):
                continue
            current_completion = float(completion_values[env_index])
            self.states[env_index].completion_history.append(current_completion)
            if self.states[env_index].plan is None:
                continue
            if self._target_region_exhausted(scenario, env_index):
                self._deactivate_plan(
                    env_index,
                    current_completion,
                    with_cooldown=True,
                )
                frontier_updated_count += 1
                continue
            if bool(done_values[env_index]):
                self._deactivate_plan(
                    env_index,
                    current_completion,
                    with_cooldown=False,
                )

        return {
            "frontier_updated_count": int(frontier_updated_count),
            "buffer_size": int(len(self.buffer)),
        }
