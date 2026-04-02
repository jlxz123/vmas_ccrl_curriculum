from __future__ import annotations

import math
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np
import torch
from skimage.morphology import dilation, disk, erosion
from torch import Tensor

from ccrl_map_utils import DEFAULT_MANIFEST_PATH, resolve_map_metadata
from intent_region import (
    adjacent_free_boundary_mask,
    choose_synthetic_goal_component,
    min_distance_to_cells,
    select_directional_region,
)
from vmas.simulator.core import Agent, Box, World
from vmas.simulator.dynamics.diff_drive import DiffDrive
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.utils import (
    ANGULAR_FRICTION,
    DRAG,
    LINEAR_FRICTION,
    Color,
    ScenarioUtils,
)


@dataclass(frozen=True)
class LoadedMapTemplate:
    path: str
    name: str
    coarse_map: np.ndarray
    robot_location: np.ndarray


class AutoExplore(BaseScenario):
    GOAL_STATUS_NONE = 0
    GOAL_STATUS_ACTIVE = 1
    GOAL_STATUS_COMPLETED = 2
    GOAL_STATUS_SATURATED = 3
    GOAL_STATUS_REPLACED = 4
    GOAL_STATUS_INVALID = 5
    GOAL_STATUS_MANUAL = 6

    def __init__(
        self,
        map_file_dir: str | Path | Sequence[str | Path],
        map_cell_size: float = 0.025,
        use_ccrl_map_format: bool = True,
        robot_marker_value: int = 208,
        walkable_threshold: int = 150,
        wall_dilation_radius: int = 1,
        ccrl_fixed_spawn_row: int = 0,
        ccrl_fixed_spawn_col: int = 0,
        map_manifest_path: str | Path | None = None,
    ):
        super().__init__()
        del robot_marker_value
        del walkable_threshold
        del wall_dilation_radius

        if isinstance(map_file_dir, (str, Path)):
            requested_files = [map_file_dir]
        else:
            requested_files = list(map_file_dir)
        if not requested_files:
            raise ValueError("AutoExplore requires at least one CCRL map")

        self.map_files = [str(Path(item).resolve()) for item in requested_files]
        self.map_cell_size = float(map_cell_size)
        self.use_ccrl_map_format = bool(use_ccrl_map_format)
        self.ccrl_fixed_spawn_row = int(ccrl_fixed_spawn_row)
        self.ccrl_fixed_spawn_col = int(ccrl_fixed_spawn_col)
        self.map_manifest_path = str(
            Path(map_manifest_path or DEFAULT_MANIFEST_PATH).resolve()
        )

        self.map_background_value = 0
        self.map_walkable_value = 1
        self.map_wall_value = 2

        self.built_background_value = 0
        self.built_unknown_value = 1
        self.built_free_value = 2
        self.built_occupied_value = 3

        self._template_cache: Dict[str, LoadedMapTemplate] = {}
        for map_file in self.map_files:
            self._template_cache[map_file] = self._load_ccrl_map_template(map_file)

        self.scan_distance_steps = None
        self.scan_distance_m = None
        self.scan_step_indices = None
        self.scan_angle_offsets = None
        self.mapping_angle_offsets = None
        self.max_scan_cells = None
        self._extra_render_cache: Dict[int, List] = {}

    @staticmethod
    def _load_ccrl_map_array(location: str | Path) -> np.ndarray:
        raw_map = np.asarray(np.load(location))
        if raw_map.ndim != 2:
            raise ValueError(f"Expected 2D CCRL map, got shape {raw_map.shape}")

        walkable_mask = raw_map == 0
        wall_mask = raw_map == 255
        if not np.any(walkable_mask):
            raise ValueError(f"Map has no walkable cells: {location}")

        coarse_map = np.zeros(raw_map.shape, dtype=np.int8)
        coarse_map[walkable_mask] = 1
        coarse_map[wall_mask] = 2
        return coarse_map

    def _resolve_spawn_cell(
        self,
        location: str,
        walkable_mask: np.ndarray,
    ) -> np.ndarray:
        row_1based = int(self.ccrl_fixed_spawn_row)
        col_1based = int(self.ccrl_fixed_spawn_col)
        if (row_1based > 0) != (col_1based > 0):
            raise ValueError("Fixed spawn row/col must either both be set or both be zero")

        if row_1based <= 0 and col_1based <= 0:
            metadata = resolve_map_metadata(
                location,
                manifest_path=self.map_manifest_path,
            )
            row_1based = metadata.fixed_spawn_row
            col_1based = metadata.fixed_spawn_col

        if row_1based <= 0 or col_1based <= 0:
            return self._find_default_spawn_cell(walkable_mask)

        row = row_1based - 1
        col = col_1based - 1
        if not (0 <= row < walkable_mask.shape[0] and 0 <= col < walkable_mask.shape[1]):
            raise ValueError(
                f"Spawn cell {(row_1based, col_1based)} out of bounds for {Path(location).name}"
            )
        if not bool(walkable_mask[row, col]):
            raise ValueError(
                f"Spawn cell {(row_1based, col_1based)} is not walkable for {Path(location).name}"
            )
        return np.array([row, col], dtype=np.int32)

    @staticmethod
    def _find_default_spawn_cell(walkable_mask: np.ndarray) -> np.ndarray:
        walkable_cells = np.argwhere(walkable_mask)
        if len(walkable_cells) == 0:
            raise ValueError("No walkable cells available for fallback spawn")
        center = np.array(
            [
                (walkable_mask.shape[0] - 1) / 2.0,
                (walkable_mask.shape[1] - 1) / 2.0,
            ],
            dtype=np.float32,
        )
        squared_distances = np.sum(
            (walkable_cells.astype(np.float32) - center) ** 2,
            axis=1,
        )
        return walkable_cells[int(np.argmin(squared_distances))]

    def _load_ccrl_map_template(self, location: str) -> LoadedMapTemplate:
        coarse_map = self._load_ccrl_map_array(location)
        walkable_mask = coarse_map == self.map_walkable_value
        spawn_row_col = self._resolve_spawn_cell(location, walkable_mask)
        robot_location = np.array(
            [int(spawn_row_col[1]), int(spawn_row_col[0])],
            dtype=np.int32,
        )
        return LoadedMapTemplate(
            path=str(Path(location).resolve()),
            name=Path(location).name,
            coarse_map=coarse_map,
            robot_location=robot_location,
        )

    @staticmethod
    def _upsample_discrete_map(discrete_map: np.ndarray, scale: int) -> np.ndarray:
        if int(scale) <= 1:
            return np.asarray(discrete_map, dtype=np.int8).copy()
        return np.repeat(
            np.repeat(np.asarray(discrete_map, dtype=np.int8), int(scale), axis=0),
            int(scale),
            axis=1,
        )

    @staticmethod
    def _compute_completion_target_masks(
        discrete_map: np.ndarray,
        walkable_value: int = 1,
        wall_value: int = 2,
    ) -> Tuple[np.ndarray, np.ndarray]:
        walkable_mask = discrete_map == walkable_value
        wall_mask = discrete_map == wall_value
        if not np.any(walkable_mask):
            empty_mask = np.zeros_like(discrete_map, dtype=bool)
            return empty_mask, empty_mask

        four_neighbor = np.array(
            [
                [False, True, False],
                [True, True, True],
                [False, True, False],
            ],
            dtype=bool,
        )
        adjacent_to_walkable = dilation(walkable_mask, footprint=four_neighbor)
        trackable_wall_mask = wall_mask & adjacent_to_walkable
        trackable_mask = walkable_mask | trackable_wall_mask
        return trackable_mask, trackable_wall_mask

    @staticmethod
    def _compress_wall_mask(
        wall_mask: np.ndarray,
    ) -> List[Tuple[int, int, int, int]]:
        rectangles: List[Tuple[int, int, int, int]] = []
        active_runs: Dict[Tuple[int, int], Tuple[int, int]] = {}

        for row in range(wall_mask.shape[0]):
            row_runs: List[Tuple[int, int]] = []
            col = 0
            while col < wall_mask.shape[1]:
                if wall_mask[row, col]:
                    col_start = col
                    while col < wall_mask.shape[1] and wall_mask[row, col]:
                        col += 1
                    row_runs.append((col_start, col - 1))
                else:
                    col += 1

            new_active_runs: Dict[Tuple[int, int], Tuple[int, int]] = {}
            for col_start, col_end in row_runs:
                key = (col_start, col_end)
                if key in active_runs:
                    row_start, _ = active_runs.pop(key)
                    new_active_runs[key] = (row_start, row)
                else:
                    new_active_runs[key] = (row, row)

            for (col_start, col_end), (row_start, row_end) in active_runs.items():
                rectangles.append((row_start, row_end, col_start, col_end))
            active_runs = new_active_runs

        for (col_start, col_end), (row_start, row_end) in active_runs.items():
            rectangles.append((row_start, row_end, col_start, col_end))
        return rectangles

    @staticmethod
    def _sorted_walkable_cells(
        coarse_map: np.ndarray,
        robot_location: np.ndarray,
    ) -> np.ndarray:
        walkable_row_col = np.argwhere(coarse_map == 1)
        if len(walkable_row_col) == 0:
            return walkable_row_col
        robot_row_col = np.array([robot_location[1], robot_location[0]], dtype=np.int32)
        distances = np.sum((walkable_row_col - robot_row_col) ** 2, axis=1)
        return walkable_row_col[np.argsort(distances)]

    def _default_viewer_size(self) -> Tuple[int, int]:
        max_width = 1600
        max_height = 900
        aspect = self.map_width / max(self.map_height, 1)
        if aspect >= max_width / max_height:
            width = max_width
            height = max(400, int(round(width / aspect)))
        else:
            height = max_height
            width = max(400, int(round(height * aspect)))
        return width, height

    def _assign_templates_to_batch(self, batch_dim: int):
        ordered_templates = [self._template_cache[map_file] for map_file in self.map_files]
        self.env_templates = [
            ordered_templates[env_index % len(ordered_templates)]
            for env_index in range(batch_dim)
        ]
        self.env_map_names = [template.name for template in self.env_templates]
        self.env_map_paths = [template.path for template in self.env_templates]

    def _build_runtime_maps(self, batch_dim: int):
        self.map_height = max(template.coarse_map.shape[0] for template in self.env_templates)
        self.map_width = max(template.coarse_map.shape[1] for template in self.env_templates)
        self.world_size_x = self.map_width * self.map_cell_size
        self.world_size_y = self.map_height * self.map_cell_size

        self.global_map = np.zeros((batch_dim, self.map_height, self.map_width), dtype=np.int8)
        self.map_row_offsets = np.zeros(batch_dim, dtype=np.int32)
        self.map_col_offsets = np.zeros(batch_dim, dtype=np.int32)
        self.fixed_spawn_cells = np.zeros((batch_dim, 2), dtype=np.int32)
        self.walkable_cells_per_env: List[np.ndarray] = []
        self.wall_rectangles_per_env: List[List[Tuple[int, int, int, int]]] = []

        self.built_map_height = self.map_height * self.mapping_grid_scale
        self.built_map_width = self.map_width * self.mapping_grid_scale
        self.mapping_global_map = np.zeros(
            (batch_dim, self.built_map_height, self.built_map_width),
            dtype=np.int8,
        )
        self.mapping_row_offsets = np.zeros(batch_dim, dtype=np.int32)
        self.mapping_col_offsets = np.zeros(batch_dim, dtype=np.int32)
        self.trackable_mask = np.zeros(
            (batch_dim, self.built_map_height, self.built_map_width),
            dtype=bool,
        )
        self.trackable_wall_mask = np.zeros_like(self.trackable_mask)

        self.num_walkable_cells_np = np.zeros(batch_dim, dtype=np.float32)
        self.num_wall_cells_np = np.zeros(batch_dim, dtype=np.float32)
        self.num_trackable_wall_cells_np = np.zeros(batch_dim, dtype=np.float32)
        self.num_trackable_cells_np = np.zeros(batch_dim, dtype=np.float32)
        self.num_obstacles_np = np.zeros(batch_dim, dtype=np.float32)

        for env_index, template in enumerate(self.env_templates):
            raw_height, raw_width = template.coarse_map.shape
            row_offset = (self.map_height - raw_height) // 2
            col_offset = (self.map_width - raw_width) // 2
            self.map_row_offsets[env_index] = row_offset
            self.map_col_offsets[env_index] = col_offset
            self.global_map[
                env_index,
                row_offset : row_offset + raw_height,
                col_offset : col_offset + raw_width,
            ] = template.coarse_map

            fixed_row = int(template.robot_location[1]) + row_offset
            fixed_col = int(template.robot_location[0]) + col_offset
            self.fixed_spawn_cells[env_index] = np.array([fixed_row, fixed_col], dtype=np.int32)

            walkable_cells = self._sorted_walkable_cells(
                self.global_map[env_index],
                np.array([fixed_col, fixed_row], dtype=np.int32),
            )
            self.walkable_cells_per_env.append(walkable_cells)
            wall_rectangles = self._compress_wall_mask(
                self.global_map[env_index] == self.map_wall_value
            )
            self.wall_rectangles_per_env.append(wall_rectangles)
            self.num_obstacles_np[env_index] = float(len(wall_rectangles))

            mapping_row_offset = row_offset * self.mapping_grid_scale
            mapping_col_offset = col_offset * self.mapping_grid_scale
            self.mapping_row_offsets[env_index] = mapping_row_offset
            self.mapping_col_offsets[env_index] = mapping_col_offset
            upsampled = self._upsample_discrete_map(
                template.coarse_map,
                self.mapping_grid_scale,
            )
            mapping_height, mapping_width = upsampled.shape
            self.mapping_global_map[
                env_index,
                mapping_row_offset : mapping_row_offset + mapping_height,
                mapping_col_offset : mapping_col_offset + mapping_width,
            ] = upsampled

            trackable_mask, trackable_wall_mask = self._compute_completion_target_masks(
                self.mapping_global_map[env_index],
                walkable_value=self.map_walkable_value,
                wall_value=self.map_wall_value,
            )
            self.trackable_mask[env_index] = trackable_mask
            self.trackable_wall_mask[env_index] = trackable_wall_mask

            self.num_walkable_cells_np[env_index] = float(
                np.count_nonzero(self.mapping_global_map[env_index] == self.map_walkable_value)
            )
            self.num_wall_cells_np[env_index] = float(
                np.count_nonzero(self.mapping_global_map[env_index] == self.map_wall_value)
            )
            self.num_trackable_wall_cells_np[env_index] = float(
                np.count_nonzero(trackable_wall_mask)
            )
            self.num_trackable_cells_np[env_index] = float(np.count_nonzero(trackable_mask))

        self.built_map_template = np.zeros(
            (batch_dim, self.built_map_height, self.built_map_width),
            dtype=np.int8,
        )
        self.built_map_template[self.trackable_mask] = self.built_unknown_value

    def _grid_center_to_world(self, row: float, col: float) -> np.ndarray:
        x = (col + 0.5) * self.map_cell_size - self.world_size_x / 2
        y = self.world_size_y / 2 - (row + 0.5) * self.map_cell_size
        return np.array([x, y], dtype=np.float32)

    def _built_grid_center_to_world(self, row: float, col: float) -> np.ndarray:
        x = (col + 0.5) * self.mapping_cell_size - self.world_size_x / 2
        y = self.world_size_y / 2 - (row + 0.5) * self.mapping_cell_size
        return np.array([x, y], dtype=np.float32)

    def _world_to_grid(self, position: Union[Tensor, np.ndarray]) -> Tuple[int, int]:
        if isinstance(position, Tensor):
            x = float(position[0].item())
            y = float(position[1].item())
        else:
            x = float(position[0])
            y = float(position[1])
        col = int(math.floor((x + self.world_size_x / 2) / self.map_cell_size))
        row = int(math.floor((self.world_size_y / 2 - y) / self.map_cell_size))
        return row, col

    def _world_to_built_grid(self, position: Union[Tensor, np.ndarray]) -> Tuple[int, int]:
        if isinstance(position, Tensor):
            x = float(position[0].item())
            y = float(position[1].item())
        else:
            x = float(position[0])
            y = float(position[1])
        col = int(math.floor((x + self.world_size_x / 2) / self.mapping_cell_size))
        row = int(math.floor((self.world_size_y / 2 - y) / self.mapping_cell_size))
        return row, col

    def _cell_in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.map_height and 0 <= col < self.map_width

    def _built_cell_in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.built_map_height and 0 <= col < self.built_map_width

    @staticmethod
    def _bresenham_line(
        row0: int,
        col0: int,
        row1: int,
        col1: int,
    ) -> List[Tuple[int, int]]:
        cells: List[Tuple[int, int]] = []
        d_row = abs(row1 - row0)
        d_col = abs(col1 - col0)
        step_row = 1 if row0 < row1 else -1
        step_col = 1 if col0 < col1 else -1
        err = d_col - d_row

        while True:
            cells.append((row0, col0))
            if row0 == row1 and col0 == col1:
                break
            err2 = 2 * err
            if err2 > -d_row:
                err -= d_row
                col0 += step_col
            if err2 < d_col:
                err += d_col
                row0 += step_row
        return cells

    def _segment_crosses_blocked_cells(
        self,
        env_index: int,
        start_row: int,
        start_col: int,
        end_row: int,
        end_col: int,
    ) -> bool:
        traversed_cells = self._bresenham_line(start_row, start_col, end_row, end_col)
        for row, col in traversed_cells:
            if not self._cell_in_bounds(row, col):
                return True
            if self.global_map[env_index, row, col] != self.map_walkable_value:
                return True
        return False

    @staticmethod
    def _segment_crosses_binary_mask(
        blocked_mask: np.ndarray,
        start_row: int,
        start_col: int,
        end_row: int,
        end_col: int,
    ) -> bool:
        cells = AutoExplore._bresenham_line(start_row, start_col, end_row, end_col)
        height, width = blocked_mask.shape
        for row, col in cells:
            if not (0 <= row < height and 0 <= col < width):
                return True
            if bool(blocked_mask[row, col]):
                return True
        return False

    def _build_collision_footprint_local_points(self) -> np.ndarray:
        half_length = 0.5 * float(self.agent_length)
        half_width = 0.5 * float(self.agent_width)
        sample_step = max(min(self.mapping_cell_size * 0.5, 0.05), 1e-3)

        x_samples = np.arange(-half_length, half_length + 0.5 * sample_step, sample_step)
        y_samples = np.arange(-half_width, half_width + 0.5 * sample_step, sample_step)
        if x_samples.size == 0 or not np.isclose(x_samples[0], -half_length):
            x_samples = np.insert(x_samples, 0, -half_length)
        if not np.isclose(x_samples[-1], half_length):
            x_samples = np.append(x_samples, half_length)
        if y_samples.size == 0 or not np.isclose(y_samples[0], -half_width):
            y_samples = np.insert(y_samples, 0, -half_width)
        if not np.isclose(y_samples[-1], half_width):
            y_samples = np.append(y_samples, half_width)

        local_points = np.stack(
            np.meshgrid(x_samples, y_samples, indexing="xy"),
            axis=-1,
        ).reshape(-1, 2)
        return np.asarray(local_points, dtype=np.float32)

    def _transform_collision_footprint_points(
        self,
        position_xy: Union[Tensor, np.ndarray],
        rotation_rad: Union[Tensor, float],
    ) -> np.ndarray:
        if isinstance(position_xy, Tensor):
            position_xy = position_xy.detach().cpu().numpy()
        position_xy = np.asarray(position_xy, dtype=np.float32)

        if isinstance(rotation_rad, Tensor):
            rotation_rad = float(rotation_rad.detach().cpu().reshape(-1)[0].item())
        else:
            rotation_rad = float(rotation_rad)

        cos_theta = math.cos(rotation_rad)
        sin_theta = math.sin(rotation_rad)
        rotation_matrix = np.asarray(
            [
                [cos_theta, -sin_theta],
                [sin_theta, cos_theta],
            ],
            dtype=np.float32,
        )
        return self.collision_footprint_local_points @ rotation_matrix.T + position_xy[None, :]

    def _compute_spawnable_cells_for_env(self, env_index: int) -> np.ndarray:
        walkable_mask = self.global_map[env_index] == self.map_walkable_value
        if not np.any(walkable_mask):
            raise ValueError(f"No walkable cells in env {env_index}")
        walkable_cells = np.argwhere(walkable_mask)

        robot_half_diagonal = 0.5 * math.sqrt(
            self.agent_length**2 + self.agent_width**2
        )
        clearance_radius_m = robot_half_diagonal + self.obstacle_inflation
        clearance_radius_cells = int(
            math.ceil(clearance_radius_m / max(self.map_cell_size, 1e-6))
        )
        safe_mask = (
            erosion(walkable_mask, footprint=disk(clearance_radius_cells))
            if clearance_radius_cells > 0
            else walkable_mask.copy()
        )
        safe_cells = np.argwhere(safe_mask)
        if len(safe_cells) == 0:
            # 固定出生点只要求“可行走”，不要求一定通过保守的安全腐蚀筛选。
            # 这里的 safe_cells 主要服务于：
            # 1. 随机出生；
            # 2. 多 agent 时为除主机器人外补充出生位。
            # 如果整张图在当前膨胀半径下没有 safe cell，就退回 walkable cell，
            # 避免固定出生地图在可视化或训练启动阶段直接报错。
            return walkable_cells
        return safe_cells

    def _build_deterministic_spawn_positions_for_env(self, env_index: int) -> np.ndarray:
        safe_cells = self.spawnable_cells_per_env[env_index]
        fixed_row, fixed_col = self.fixed_spawn_cells[env_index]
        positions = [self._grid_center_to_world(fixed_row, fixed_col)]
        if self.n_agents == 1:
            return np.asarray(positions, dtype=np.float32)

        remaining_cells = [
            (int(row), int(col))
            for row, col in safe_cells
            if int(row) != fixed_row or int(col) != fixed_col
        ]
        if len(remaining_cells) < self.n_agents - 1:
            raise ValueError(
                f"Not enough safe spawn cells for {self.n_agents} agents on {self.env_map_names[env_index]}"
            )
        for row, col in remaining_cells[: self.n_agents - 1]:
            positions.append(self._grid_center_to_world(row, col))
        return np.asarray(positions, dtype=np.float32)

    def _sample_spawn_positions_for_env(self, env_index: int) -> torch.Tensor:
        if not self.random_init_pos:
            return self.fixed_spawn_positions[env_index].clone()

        spawn_pool = self.spawnable_cells_per_env[env_index]
        if len(spawn_pool) < self.n_agents:
            raise ValueError(
                f"Not enough safe spawn cells for {self.n_agents} agents on {self.env_map_names[env_index]}"
            )
        sampled_indices = (
            torch.randperm(len(spawn_pool), device=self.world.device)[: self.n_agents]
            .detach()
            .cpu()
            .numpy()
        )
        sampled_cells = spawn_pool[sampled_indices]
        sampled_positions = np.asarray(
            [
                self._grid_center_to_world(int(row), int(col))
                for row, col in sampled_cells
            ],
            dtype=np.float32,
        )
        return torch.tensor(
            sampled_positions,
            device=self.world.device,
            dtype=torch.float32,
        )

    def _sample_spawn_rotations_for_env(self) -> torch.Tensor:
        if not self.random_init_rot:
            return torch.full(
                (self.n_agents, 1),
                fill_value=self.agent_spawn_rot,
                device=self.world.device,
                dtype=torch.float32,
            )
        return torch.empty(
            (self.n_agents, 1),
            device=self.world.device,
            dtype=torch.float32,
        ).uniform_(-math.pi, math.pi)

    def _init_scan_backend(self):
        self.max_scan_cells = max(
            1,
            int(math.ceil(self.lidar_range / max(self.mapping_cell_size, 1e-6))),
        )
        self.scan_distance_steps = np.arange(
            1,
            self.max_scan_cells + 1,
            dtype=np.float32,
        )
        self.scan_distance_m = self.scan_distance_steps * self.mapping_cell_size
        self.scan_step_indices = np.arange(self.max_scan_cells, dtype=np.int32)
        self.scan_angle_offsets = np.linspace(
            self.lidar_angle_start,
            self.lidar_angle_end,
            self.n_lidar_rays,
            dtype=np.float32,
        )
        self.mapping_angle_offsets = self.scan_angle_offsets[:: self.mapping_ray_stride]

    def _compute_agent_visibility_cache(self, agent: Agent):
        positions = agent.state.pos.detach().cpu().numpy()
        rotations = agent.state.rot.detach().cpu().numpy().reshape(-1)
        n_scan_rays = len(self.mapping_angle_offsets)
        ray_indices = np.arange(n_scan_rays, dtype=np.int32)

        cached_free_cells = []
        cached_wall_cells = []
        cached_hit_distances = []

        for env_index in range(self.world.batch_dim):
            origin_row, origin_col = self._world_to_built_grid(positions[env_index])
            absolute_angles = self.mapping_angle_offsets + rotations[env_index]

            row_offsets = np.rint(
                -np.sin(absolute_angles)[:, None] * self.scan_distance_steps[None, :]
            ).astype(np.int32)
            col_offsets = np.rint(
                np.cos(absolute_angles)[:, None] * self.scan_distance_steps[None, :]
            ).astype(np.int32)

            rows = origin_row + row_offsets
            cols = origin_col + col_offsets
            in_bounds = (
                (rows >= 0)
                & (rows < self.built_map_height)
                & (cols >= 0)
                & (cols < self.built_map_width)
            )

            map_values = np.full(
                rows.shape,
                fill_value=self.map_background_value,
                dtype=np.int8,
            )
            if np.any(in_bounds):
                current_map = self.mapping_global_map[env_index]
                map_values[in_bounds] = current_map[rows[in_bounds], cols[in_bounds]]

            stop_mask = (~in_bounds) | (map_values != self.map_walkable_value)
            has_stop = stop_mask.any(axis=1)
            first_stop_indices = np.where(
                has_stop,
                stop_mask.argmax(axis=1),
                self.max_scan_cells,
            )

            free_mask = (
                (self.scan_step_indices[None, :] < first_stop_indices[:, None])
                & in_bounds
                & (map_values == self.map_walkable_value)
                & (self.scan_distance_m[None, :] <= self.mapping_lidar_range + 1e-6)
            )
            free_rows = rows[free_mask]
            free_cols = cols[free_mask]

            clipped_stop_indices = np.minimum(first_stop_indices, self.max_scan_cells - 1)
            wall_hit_mask = (
                has_stop
                & (first_stop_indices < self.max_scan_cells)
                & in_bounds[ray_indices, clipped_stop_indices]
                & (self.scan_distance_m[clipped_stop_indices] <= self.mapping_lidar_range + 1e-6)
                & (map_values[ray_indices, clipped_stop_indices] == self.map_wall_value)
            )
            wall_rows = rows[ray_indices[wall_hit_mask], clipped_stop_indices[wall_hit_mask]]
            wall_cols = cols[ray_indices[wall_hit_mask], clipped_stop_indices[wall_hit_mask]]

            hit_distances = np.full(
                n_scan_rays,
                fill_value=self.lidar_range,
                dtype=np.float32,
            )
            if np.any(has_stop):
                stop_distances = (
                    self.scan_distance_steps[clipped_stop_indices[has_stop]]
                    * self.mapping_cell_size
                )
                hit_distances[has_stop] = np.clip(
                    stop_distances,
                    self.lidar_range_min,
                    self.lidar_range,
                )

            cached_free_cells.append((free_rows, free_cols))
            cached_wall_cells.append((wall_rows, wall_cols))
            cached_hit_distances.append(hit_distances)

        agent.cached_free_cells = cached_free_cells
        agent.cached_wall_cells = cached_wall_cells
        agent.cached_hit_distances = cached_hit_distances

    def _refresh_lidar_cache(self, force: bool = False) -> bool:
        should_update = force or self.last_lidar_update_step < 0
        if not should_update:
            should_update = self.lidar_time_accumulator + 1e-9 >= self.lidar_scan_time
        if not should_update:
            return False

        if not force:
            while self.lidar_time_accumulator + 1e-9 >= self.lidar_scan_time:
                self.lidar_time_accumulator -= self.lidar_scan_time

        for agent in self.world.agents:
            self._compute_agent_visibility_cache(agent)
        self.last_lidar_update_step = self.sim_step_counter
        return True

    def _mark_free_cell(self, env_index: int, row: int, col: int):
        if not self._built_cell_in_bounds(row, col):
            return
        if not self.trackable_mask[env_index, row, col]:
            return
        self.built_map[env_index, row, col] = self.built_free_value

    def _known_obstacle_distance_default(self) -> float:
        return float(max(self.lidar_range, self.known_obstacle_clearance_threshold))

    def _refresh_known_obstacle_cache(self, env_index: int | None = None):
        env_indices = range(self.world.batch_dim) if env_index is None else [env_index]
        for current_env in env_indices:
            occupied_mask = self.built_map[current_env] == self.built_occupied_value
            if not np.any(occupied_mask):
                self.known_obstacle_rows_per_env[current_env] = np.zeros((0,), dtype=np.int32)
                self.known_obstacle_cols_per_env[current_env] = np.zeros((0,), dtype=np.int32)
                continue

            boundary_mask = adjacent_free_boundary_mask(
                occupied_mask,
                self.built_map[current_env],
                self.built_free_value,
            )
            rows, cols = (
                np.nonzero(boundary_mask)
                if np.any(boundary_mask)
                else np.nonzero(occupied_mask)
            )
            self.known_obstacle_rows_per_env[current_env] = np.asarray(rows, dtype=np.int32)
            self.known_obstacle_cols_per_env[current_env] = np.asarray(cols, dtype=np.int32)

    def _refresh_mapping_statistics(self, env_index: int | None = None):
        env_indices = range(self.world.batch_dim) if env_index is None else [env_index]
        for current_env in env_indices:
            known_mask = (
                (self.built_map[current_env] == self.built_free_value)
                | (self.built_map[current_env] == self.built_occupied_value)
            )
            mapped_cells = float(
                np.count_nonzero(self.trackable_mask[current_env] & known_mask)
            )
            self.num_mapped_cells[current_env] = mapped_cells
            total_trackable = max(float(self.num_trackable_cells_np[current_env]), 1.0)
            self.mapping_completion[current_env] = mapped_cells / total_trackable

    def _update_mapping(self, env_index: int | None = None):
        if any(
            getattr(agent, "cached_free_cells", None) is None
            for agent in self.world.agents
        ):
            self._refresh_lidar_cache(force=True)

        env_indices = range(self.world.batch_dim) if env_index is None else [env_index]
        for agent in self.world.agents:
            for current_env in env_indices:
                origin_row, origin_col = self._world_to_built_grid(agent.state.pos[current_env])
                self._mark_free_cell(current_env, origin_row, origin_col)

                free_rows, free_cols = agent.cached_free_cells[current_env]
                if free_rows.size > 0:
                    self.built_map[current_env, free_rows, free_cols] = self.built_free_value

                wall_rows, wall_cols = agent.cached_wall_cells[current_env]
                if wall_rows.size > 0:
                    self.built_map[current_env, wall_rows, wall_cols] = self.built_occupied_value

        self._refresh_mapping_statistics(env_index)
        self._refresh_known_obstacle_cache(env_index)
        self.last_mapping_update_step = self.sim_step_counter

    def _set_agents_state_for_env(
        self,
        env_index: int,
        agent_positions: Tensor,
        agent_rotations: Tensor,
    ):
        target_positions = torch.as_tensor(
            agent_positions,
            device=self.world.device,
            dtype=torch.float32,
        )
        target_rotations = torch.as_tensor(
            agent_rotations,
            device=self.world.device,
            dtype=torch.float32,
        )
        if target_positions.ndim == 1:
            target_positions = target_positions.unsqueeze(0)
        if target_rotations.ndim == 0:
            target_rotations = target_rotations.reshape(1, 1)
        elif target_rotations.ndim == 1:
            target_rotations = target_rotations.unsqueeze(-1)

        for agent_index, current_agent in enumerate(self.world.agents):
            current_agent.set_pos(target_positions[agent_index], batch_index=env_index)
            current_agent.set_rot(target_rotations[agent_index], batch_index=env_index)
            current_agent.set_vel(
                torch.zeros(2, device=self.world.device),
                batch_index=env_index,
            )
            current_agent.set_ang_vel(
                torch.zeros(1, device=self.world.device),
                batch_index=env_index,
            )

    def _reset_agents(self, env_index: int | None = None):
        env_indices = range(self.world.batch_dim) if env_index is None else [env_index]
        for current_env in env_indices:
            sampled_positions = self._sample_spawn_positions_for_env(current_env)
            sampled_rotations = self._sample_spawn_rotations_for_env()
            self._set_agents_state_for_env(
                env_index=current_env,
                agent_positions=sampled_positions,
                agent_rotations=sampled_rotations,
            )

    def _reset_mapping_state(self, env_index: int | None = None):
        if env_index is None:
            self.built_map = self.built_map_template.copy()
            self.num_mapped_cells.zero_()
            self.mapping_completion.zero_()
            self.prev_mapping_completion.zero_()
            self.prev_known_obstacle_distance.fill_(float(self._known_obstacle_distance_default()))
            self.current_known_obstacle_distance.fill_(float(self._known_obstacle_distance_default()))
            self._refresh_known_obstacle_cache(env_index=None)
            return
        self.built_map[env_index] = self.built_map_template[env_index].copy()
        self.num_mapped_cells[env_index] = 0.0
        self.mapping_completion[env_index] = 0.0
        self.prev_mapping_completion[env_index] = 0.0
        self.prev_known_obstacle_distance[env_index] = float(self._known_obstacle_distance_default())
        self.current_known_obstacle_distance[env_index] = float(self._known_obstacle_distance_default())
        self._refresh_known_obstacle_cache(env_index=env_index)

    def _clear_goal_cache(self, env_index: int | None = None, reason: str | None = None):
        env_indices = range(self.world.batch_dim) if env_index is None else [env_index]
        status_code = {
            None: self.GOAL_STATUS_NONE,
            "completed": self.GOAL_STATUS_COMPLETED,
            "saturated": self.GOAL_STATUS_SATURATED,
            "replaced": self.GOAL_STATUS_REPLACED,
            "manual": self.GOAL_STATUS_MANUAL,
        }.get(reason, self.GOAL_STATUS_INVALID)
        for current_env in env_indices:
            if reason is None:
                self.goal_last_progress[current_env] = 0.0
            else:
                self.goal_last_progress[current_env] = self.goal_progress[current_env]
            self.goal_region_mask[current_env] = False
            self.goal_active[current_env] = False
            self.goal_initial_cell_count[current_env] = 0.0
            self.goal_prev_known_cells[current_env] = 0.0
            self.goal_known_cell_count[current_env] = 0.0
            self.goal_progress[current_env] = 0.0
            self.goal_timeout_counter[current_env] = 0
            self.goal_approach_accum[current_env] = 0.0
            self.goal_prev_distance_proxy[current_env] = 0.0
            self.goal_distance_proxy[current_env] = 0.0
            self.goal_status_code[current_env] = status_code

    def _goal_status_name(self, env_index: int) -> str:
        code = int(self.goal_status_code[env_index].item())
        mapping = {
            self.GOAL_STATUS_NONE: "none",
            self.GOAL_STATUS_ACTIVE: "active",
            self.GOAL_STATUS_COMPLETED: "completed",
            self.GOAL_STATUS_SATURATED: "saturated",
            self.GOAL_STATUS_REPLACED: "replaced",
            self.GOAL_STATUS_INVALID: "invalid",
            self.GOAL_STATUS_MANUAL: "manual",
        }
        return mapping.get(code, "unknown")

    def _compute_goal_known_cells(self, env_index: int) -> int:
        if not bool(self.goal_active[env_index].item()):
            return 0
        known_mask = (
            (self.built_map[env_index] == self.built_free_value)
            | (self.built_map[env_index] == self.built_occupied_value)
        )
        return int(np.count_nonzero(self.goal_region_mask[env_index] & known_mask))

    def _remaining_goal_unknown_mask(self, env_index: int) -> np.ndarray:
        if not bool(self.goal_active[env_index].item()):
            return np.zeros((self.built_map_height, self.built_map_width), dtype=bool)
        return self.goal_region_mask[env_index] & (
            self.built_map[env_index] == self.built_unknown_value
        )

    def _goal_distance_proxy_for_env(self, env_index: int) -> float:
        if not bool(self.goal_active[env_index].item()):
            return 0.0
        remaining_unknown = self._remaining_goal_unknown_mask(env_index)
        if not remaining_unknown.any():
            return 0.0

        boundary_mask = adjacent_free_boundary_mask(
            remaining_unknown,
            self.built_map[env_index],
            self.built_free_value,
        )
        rows, cols = (
            np.nonzero(boundary_mask)
            if boundary_mask.any()
            else np.nonzero(remaining_unknown)
        )
        if len(rows) == 0:
            return 0.0

        position_xy = (
            self.world.agents[0].state.pos[env_index]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        return float(
            min_distance_to_cells(
                position_xy=position_xy,
                rows=np.asarray(rows, dtype=np.int32),
                cols=np.asarray(cols, dtype=np.int32),
                map_cell_size=self.mapping_cell_size,
                world_size_x=self.world_size_x,
                world_size_y=self.world_size_y,
            )
        )

    def _nearest_obstacle_distance_for_env(self, agent: Agent, env_index: int) -> float:
        cached_hit_distances = getattr(agent, "cached_hit_distances", None)
        if cached_hit_distances is None or env_index >= len(cached_hit_distances):
            return float(self.lidar_range)
        hit_distances = np.asarray(cached_hit_distances[env_index], dtype=np.float32)
        if hit_distances.size == 0:
            return float(self.lidar_range)
        return float(np.clip(hit_distances.min(), self.lidar_range_min, self.lidar_range))

    def _known_obstacle_distance_for_env(self, env_index: int) -> float:
        rows = self.known_obstacle_rows_per_env[env_index]
        cols = self.known_obstacle_cols_per_env[env_index]
        if rows.size == 0 or cols.size == 0:
            return float(self._known_obstacle_distance_default())

        position_xy = (
            self.world.agents[0].state.pos[env_index]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        return float(
            min_distance_to_cells(
                position_xy=position_xy,
                rows=rows,
                cols=cols,
                map_cell_size=self.mapping_cell_size,
                world_size_x=self.world_size_x,
                world_size_y=self.world_size_y,
            )
        )

    def _set_goal_mask_for_env(self, env_index: int, goal_mask: np.ndarray) -> bool:
        candidate_mask = np.asarray(goal_mask, dtype=bool)
        if candidate_mask.shape != (self.built_map_height, self.built_map_width):
            raise ValueError(
                "goal_mask shape mismatch: expected "
                f"{(self.built_map_height, self.built_map_width)}, got {candidate_mask.shape}"
            )
        candidate_mask &= self.built_map[env_index] == self.built_unknown_value
        if not candidate_mask.any():
            return False
        if bool(self.goal_active[env_index].item()):
            self._clear_goal_cache(env_index=env_index, reason="replaced")

        self.goal_region_mask[env_index] = candidate_mask
        self.goal_active[env_index] = True
        self.goal_initial_cell_count[env_index] = float(candidate_mask.sum())
        self.goal_prev_known_cells[env_index] = 0.0
        self.goal_known_cell_count[env_index] = 0.0
        self.goal_progress[env_index] = 0.0
        self.goal_last_progress[env_index] = 0.0
        self.goal_timeout_counter[env_index] = 0
        self.goal_approach_accum[env_index] = 0.0
        initial_distance = self._goal_distance_proxy_for_env(env_index)
        self.goal_prev_distance_proxy[env_index] = initial_distance
        self.goal_distance_proxy[env_index] = initial_distance
        self.goal_status_code[env_index] = self.GOAL_STATUS_ACTIVE
        return True

    def set_goal_region(
        self,
        goal_mask: Union[np.ndarray, Tensor, Sequence[Sequence[bool]]],
        env_index: int | None = None,
    ) -> bool:
        if isinstance(goal_mask, Tensor):
            goal_mask = goal_mask.detach().cpu().numpy()
        goal_mask = np.asarray(goal_mask, dtype=bool)

        if env_index is not None:
            if goal_mask.ndim == 3:
                if goal_mask.shape[0] != 1:
                    raise ValueError(f"Expected single goal mask, got shape {goal_mask.shape}")
                goal_mask = goal_mask[0]
            return self._set_goal_mask_for_env(env_index=env_index, goal_mask=goal_mask)

        if goal_mask.ndim == 2:
            if self.world.batch_dim != 1:
                raise ValueError("Broadcasting a single goal mask requires batch_dim == 1")
            return self._set_goal_mask_for_env(env_index=0, goal_mask=goal_mask)

        if goal_mask.ndim != 3 or goal_mask.shape[0] != self.world.batch_dim:
            raise ValueError(
                "goal_mask batch shape mismatch: expected "
                f"({self.world.batch_dim}, {self.built_map_height}, {self.built_map_width}), got {goal_mask.shape}"
            )
        success = True
        for current_env in range(self.world.batch_dim):
            success = self._set_goal_mask_for_env(
                env_index=current_env,
                goal_mask=goal_mask[current_env],
            ) and success
        return success

    def clear_goal(self, env_index: int | None = None, reason: str = "manual"):
        self._clear_goal_cache(env_index=env_index, reason=reason)

    def mapping_progress_str(self, env_index: int = 0) -> str:
        step_count = int(self.sim_step_counter)
        completion = float(self.mapping_completion[env_index].item()) * 100.0
        mapped = int(self.num_mapped_cells[env_index].item())
        total_trackable = int(self.num_trackable_cells_np[env_index])
        intervention = "是" if bool(self.current_intervention[env_index].item()) else "否"
        goal_active = bool(self.goal_active[env_index].item())
        goal_progress = float(self.goal_progress[env_index].item()) * 100.0
        goal_status = self._goal_status_name(env_index)
        return (
            f"步数: {step_count} | "
            f"建图完成度: {completion:.1f}% "
            f"({mapped}/{total_trackable}) | "
            f"目标区域: {'开启' if goal_active else '关闭'} "
            f"{goal_progress:.1f}% ({goal_status}) | "
            f"人工接管: {intervention} | "
            f"雷达射线: {self.n_lidar_rays} | "
            f"量程(物理/建图): {self.lidar_range:.1f}/{self.mapping_lidar_range:.1f}m | "
            f"建图网格: {self.built_map_height}x{self.built_map_width} "
            f"(scale={self.mapping_grid_scale}, cell={self.mapping_cell_size:.4f}m)"
        )

    def apply_direction_intent(
        self,
        angle_body_frame: Union[float, Sequence[float], Tensor, np.ndarray],
        env_index: int | None = None,
    ) -> bool:
        if isinstance(angle_body_frame, Tensor):
            angle_values = angle_body_frame.detach().cpu().numpy().reshape(-1)
        else:
            angle_values = np.asarray(angle_body_frame, dtype=np.float32).reshape(-1)

        if env_index is not None:
            if angle_values.size != 1:
                raise ValueError(f"Expected one intent angle, got shape {tuple(angle_values.shape)}")
            angle_values = angle_values.reshape(1)
            target_env_indices = [env_index]
        else:
            if angle_values.size == 1:
                angle_values = np.repeat(angle_values, self.world.batch_dim)
            if angle_values.size != self.world.batch_dim:
                raise ValueError(
                    f"Expected {self.world.batch_dim} intent angles, got {angle_values.size}"
                )
            target_env_indices = list(range(self.world.batch_dim))

        success = True
        for local_index, current_env in enumerate(target_env_indices):
            agent = self.world.agents[0]
            robot_row, robot_col = self._world_to_built_grid(agent.state.pos[current_env])
            target_world_angle = float(agent.state.rot[current_env].item()) + float(
                angle_values[local_index]
            )
            candidate = select_directional_region(
                unknown_mask=(self.built_map[current_env] == self.built_unknown_value),
                robot_row=robot_row,
                robot_col=robot_col,
                target_world_angle=target_world_angle,
                min_component_cells=self.goal_min_component_cells,
                min_angle_score=self.goal_min_angle_score,
                angle_weight=self.goal_angle_weight,
                distance_weight=self.goal_distance_weight,
                size_weight=self.goal_size_weight,
            )
            if candidate is None:
                success = False
                if not bool(self.goal_active[current_env].item()):
                    self.goal_status_code[current_env] = self.GOAL_STATUS_INVALID
                continue
            goal_mask = np.zeros((self.built_map_height, self.built_map_width), dtype=bool)
            goal_mask[candidate.rows, candidate.cols] = True
            success = self._set_goal_mask_for_env(
                env_index=current_env,
                goal_mask=goal_mask,
            ) and success
        return success

    def sample_synthetic_goal(self, env_index: int, rng: np.random.Generator) -> bool:
        robot_row, robot_col = self._world_to_built_grid(
            self.world.agents[0].state.pos[env_index]
        )
        goal_mask = choose_synthetic_goal_component(
            unknown_mask=(self.built_map[env_index] == self.built_unknown_value),
            robot_row=robot_row,
            robot_col=robot_col,
            rng=rng,
            min_component_cells=self.goal_min_component_cells,
        )
        if goal_mask is None:
            return False
        return self._set_goal_mask_for_env(env_index=env_index, goal_mask=goal_mask)

    def _encode_built_map_values(self, map_tensor: np.ndarray) -> np.ndarray:
        encoded = np.zeros_like(map_tensor, dtype=np.float32)
        encoded[map_tensor == self.built_unknown_value] = 1.0 / 3.0
        encoded[map_tensor == self.built_free_value] = 2.0 / 3.0
        encoded[map_tensor == self.built_occupied_value] = 1.0
        return encoded

    def _downsample_discrete_patch(self, patch: np.ndarray, output_size: int) -> np.ndarray:
        if patch.shape == (output_size, output_size):
            return patch.copy()
        row_edges = np.linspace(0, patch.shape[0], output_size + 1, dtype=np.int32)
        col_edges = np.linspace(0, patch.shape[1], output_size + 1, dtype=np.int32)
        downsampled = np.zeros((output_size, output_size), dtype=patch.dtype)
        for row_index in range(output_size):
            row_start = row_edges[row_index]
            row_end = max(row_edges[row_index + 1], row_start + 1)
            for col_index in range(output_size):
                col_start = col_edges[col_index]
                col_end = max(col_edges[col_index + 1], col_start + 1)
                block = patch[row_start:row_end, col_start:col_end]
                if block.size > 0:
                    downsampled[row_index, col_index] = int(block.max())
        return downsampled

    def _extract_local_built_map_patch(
        self,
        agent: Agent,
        env_index: int,
        output_size: int | None = None,
    ) -> np.ndarray:
        half_span = self.local_map_span_cells // 2
        local_patch = np.full(
            (self.local_map_span_cells, self.local_map_span_cells),
            fill_value=self.built_background_value,
            dtype=np.int8,
        )
        center_row, center_col = self._world_to_built_grid(agent.state.pos[env_index])

        row_start = center_row - half_span
        row_end = row_start + self.local_map_span_cells
        col_start = center_col - half_span
        col_end = col_start + self.local_map_span_cells

        src_row_start = max(row_start, 0)
        src_row_end = min(row_end, self.built_map_height)
        src_col_start = max(col_start, 0)
        src_col_end = min(col_end, self.built_map_width)

        dst_row_start = src_row_start - row_start
        dst_row_end = dst_row_start + (src_row_end - src_row_start)
        dst_col_start = src_col_start - col_start
        dst_col_end = dst_col_start + (src_col_end - src_col_start)

        if src_row_end > src_row_start and src_col_end > src_col_start:
            local_patch[
                dst_row_start:dst_row_end,
                dst_col_start:dst_col_end,
            ] = self.built_map[
                env_index,
                src_row_start:src_row_end,
                src_col_start:src_col_end,
            ]

        if output_size is None:
            return local_patch
        return self._downsample_discrete_patch(local_patch, output_size)

    def _build_global_exploration_channel(self, agent: Agent) -> Tensor:
        explored = (
            (self.built_map == self.built_free_value)
            | (self.built_map == self.built_occupied_value)
        ).astype(np.float32)
        row_indices = np.clip(
            np.floor(
                np.arange(self.map_observation_size)
                * self.built_map_height
                / self.map_observation_size
            ).astype(np.int32),
            0,
            self.built_map_height - 1,
        )
        col_indices = np.clip(
            np.floor(
                np.arange(self.map_observation_size)
                * self.built_map_width
                / self.map_observation_size
            ).astype(np.int32),
            0,
            self.built_map_width - 1,
        )
        global_channel = explored[:, row_indices][:, :, col_indices]
        for env_index in range(self.world.batch_dim):
            row, col = self._world_to_built_grid(agent.state.pos[env_index])
            if not self._built_cell_in_bounds(row, col):
                continue
            row_scaled = int(
                np.clip(
                    row * self.map_observation_size / max(self.built_map_height, 1),
                    0,
                    self.map_observation_size - 1,
                )
            )
            col_scaled = int(
                np.clip(
                    col * self.map_observation_size / max(self.built_map_width, 1),
                    0,
                    self.map_observation_size - 1,
                )
            )
            global_channel[env_index, row_scaled, col_scaled] = 0.5
        return torch.as_tensor(
            global_channel,
            device=self.world.device,
            dtype=torch.float32,
        )

    def _build_global_goal_region_channel(self) -> Tensor:
        goal_channel = np.zeros(
            (self.world.batch_dim, self.map_observation_size, self.map_observation_size),
            dtype=np.float32,
        )
        for env_index in range(self.world.batch_dim):
            if bool(self.goal_active[env_index].item()):
                goal_channel[env_index] = self._downsample_discrete_patch(
                    self.goal_region_mask[env_index].astype(np.int8),
                    self.map_observation_size,
                ).astype(np.float32)
        return torch.as_tensor(goal_channel, device=self.world.device, dtype=torch.float32)

    def _build_local_map_channel(self, agent: Agent) -> Tensor:
        local_patches = np.full(
            (self.world.batch_dim, self.map_observation_size, self.map_observation_size),
            fill_value=self.built_background_value,
            dtype=np.int8,
        )
        for env_index in range(self.world.batch_dim):
            local_patches[env_index] = self._extract_local_built_map_patch(
                agent=agent,
                env_index=env_index,
                output_size=self.map_observation_size,
            )
        return torch.as_tensor(
            self._encode_built_map_values(local_patches),
            device=self.world.device,
            dtype=torch.float32,
        )

    def _build_local_goal_region_channel(self, agent: Agent) -> Tensor:
        local_goal = np.zeros(
            (self.world.batch_dim, self.map_observation_size, self.map_observation_size),
            dtype=np.float32,
        )
        half_span = self.local_map_span_cells // 2
        for env_index in range(self.world.batch_dim):
            if not bool(self.goal_active[env_index].item()):
                continue
            raw_local_goal = np.zeros(
                (self.local_map_span_cells, self.local_map_span_cells),
                dtype=np.int8,
            )
            center_row, center_col = self._world_to_built_grid(agent.state.pos[env_index])
            row_start = center_row - half_span
            row_end = row_start + self.local_map_span_cells
            col_start = center_col - half_span
            col_end = col_start + self.local_map_span_cells

            src_row_start = max(row_start, 0)
            src_row_end = min(row_end, self.built_map_height)
            src_col_start = max(col_start, 0)
            src_col_end = min(col_end, self.built_map_width)

            dst_row_start = src_row_start - row_start
            dst_row_end = dst_row_start + (src_row_end - src_row_start)
            dst_col_start = src_col_start - col_start
            dst_col_end = dst_col_start + (src_col_end - src_col_start)

            if src_row_end > src_row_start and src_col_end > src_col_start:
                raw_local_goal[
                    dst_row_start:dst_row_end,
                    dst_col_start:dst_col_end,
                ] = self.goal_region_mask[
                    env_index,
                    src_row_start:src_row_end,
                    src_col_start:src_col_end,
                ].astype(np.int8)
                local_goal[env_index] = self._downsample_discrete_patch(
                    raw_local_goal,
                    self.map_observation_size,
                ).astype(np.float32)
        return torch.as_tensor(local_goal, device=self.world.device, dtype=torch.float32)

    def _build_sensor_vector(self, agent: Agent) -> Tensor:
        return torch.cat(
            [
                torch.cos(agent.state.rot),
                torch.sin(agent.state.rot),
                agent.state.vel,
                agent.state.ang_vel,
                self.goal_active.float().unsqueeze(-1),
                self.goal_progress.unsqueeze(-1),
            ],
            dim=-1,
        )

    def _coerce_action_tensor(self, action: Tensor | None) -> Tensor:
        if action is None:
            return torch.zeros_like(self.current_policy_action)
        if not isinstance(action, Tensor):
            action = torch.tensor(action, dtype=torch.float32, device=self.world.device)
        action = action.to(device=self.world.device, dtype=torch.float32)
        if action.ndim == 1:
            action = action.unsqueeze(0)
        if action.shape[0] == 1 and self.world.batch_dim > 1:
            action = action.repeat(self.world.batch_dim, 1)
        if action.shape != self.current_policy_action.shape:
            raise ValueError(
                f"Expected action shape {tuple(self.current_policy_action.shape)}, got {tuple(action.shape)}"
            )
        return action

    def _coerce_mask_tensor(self, mask: Tensor | None) -> Tensor:
        if mask is None:
            return torch.zeros(self.world.batch_dim, device=self.world.device, dtype=torch.bool)
        if not isinstance(mask, Tensor):
            mask = torch.tensor(mask, dtype=torch.bool, device=self.world.device)
        mask = mask.to(device=self.world.device, dtype=torch.bool).view(-1)
        if mask.numel() == 1 and self.world.batch_dim > 1:
            mask = mask.repeat(self.world.batch_dim)
        if mask.shape[0] != self.world.batch_dim:
            raise ValueError(
                f"Expected mask shape ({self.world.batch_dim},), got {tuple(mask.shape)}"
            )
        return mask

    def _init_control_context(self, batch_dim: int, action_dim: int, device: torch.device):
        self.current_policy_action = torch.zeros(
            (batch_dim, action_dim),
            device=device,
            dtype=torch.float32,
        )
        self.current_human_action = torch.zeros_like(self.current_policy_action)
        self.current_executed_action = torch.zeros_like(self.current_policy_action)
        self.current_intervention = torch.zeros(batch_dim, device=device, dtype=torch.bool)

    def set_control_context(
        self,
        policy_action: Tensor | None,
        executed_action: Tensor | None,
        human_action: Tensor | None = None,
        intervention_mask: Tensor | None = None,
    ):
        self.current_policy_action.copy_(self._coerce_action_tensor(policy_action))
        self.current_executed_action.copy_(self._coerce_action_tensor(executed_action))
        self.current_human_action.copy_(self._coerce_action_tensor(human_action))
        self.current_intervention.copy_(self._coerce_mask_tensor(intervention_mask))

    def clear_control_context(self, env_index: int | None = None):
        if env_index is None:
            self.current_policy_action.zero_()
            self.current_human_action.zero_()
            self.current_executed_action.zero_()
            self.current_intervention.zero_()
            return
        self.current_policy_action[env_index] = 0.0
        self.current_human_action[env_index] = 0.0
        self.current_executed_action[env_index] = 0.0
        self.current_intervention[env_index] = False

    def _place_fixed_obstacles(self, env_index: int | None = None):
        del env_index
        return None

    def _detect_grid_collision(self, agent: Agent, env_index: int) -> bool:
        if agent.prev_pos is None or agent.prev_rot is None:
            return False
        collision_mask = self.collision_wall_mask[env_index]
        previous_points = self._transform_collision_footprint_points(
            agent.prev_pos[env_index],
            agent.prev_rot[env_index],
        )
        current_points = self._transform_collision_footprint_points(
            agent.state.pos[env_index],
            agent.state.rot[env_index],
        )
        for previous_point, current_point in zip(previous_points, current_points):
            previous_row, previous_col = self._world_to_built_grid(previous_point)
            current_row, current_col = self._world_to_built_grid(current_point)
            if self._segment_crosses_binary_mask(
                collision_mask,
                start_row=previous_row,
                start_col=previous_col,
                end_row=current_row,
                end_col=current_col,
            ):
                return True
        return False

    def make_world(self, batch_dim: int, device: torch.device, **kwargs):
        self.n_agents = int(kwargs.pop("n_agents", 1))
        self.map_observation_size = int(kwargs.pop("map_observation_size", 32))
        self.local_map_extent_m = float(kwargs.pop("local_map_extent_m", 4.0))
        self.mapping_grid_scale = max(1, int(kwargs.pop("mapping_grid_scale", 2)))
        self.mapping_cell_size = self.map_cell_size / float(self.mapping_grid_scale)
        self._assign_templates_to_batch(batch_dim)
        self._build_runtime_maps(batch_dim)

        self.viewer_size = kwargs.pop("viewer_size", self._default_viewer_size())
        self.viewer_zoom = kwargs.pop(
            "viewer_zoom",
            max(self.world_size_x, self.world_size_y) * 0.15,
        )
        self.plot_grid = kwargs.pop("plot_grid", False)
        self.visualize_semidims = kwargs.pop("visualize_semidims", False)

        self.local_map_span_cells = max(
            self.map_observation_size,
            int(math.ceil(self.local_map_extent_m / max(self.mapping_cell_size, 1e-6))),
        )
        if self.local_map_span_cells % 2 == 0:
            self.local_map_span_cells += 1

        self.agent_spawn_rot = float(kwargs.pop("agent_spawn_rot", 0.0))
        self.agent_spawn_noise = float(kwargs.pop("agent_spawn_noise", 0.0))
        self.random_init_pos = bool(kwargs.pop("random_init_pos", False))
        self.random_init_rot = bool(kwargs.pop("random_init_rot", self.random_init_pos))
        self.agent_length = float(kwargs.pop("agent_length", 0.302))
        self.agent_width = float(kwargs.pop("agent_width", 0.260))
        self.linear_speed_max = float(kwargs.pop("linear_speed_max", 2.0))
        self.angular_speed_max = float(kwargs.pop("angular_speed_max", 2.0))
        self.action_normalized_range = [1.0, 1.0]

        self.lidar_range = float(kwargs.pop("lidar_range", 3.0))
        self.mapping_lidar_range = float(kwargs.pop("mapping_lidar_range", 3.0))
        self.lidar_range_min = float(kwargs.pop("lidar_range_min", 0.15))
        self.n_lidar_rays = int(kwargs.pop("n_lidar_rays", 540))
        self.lidar_angle_start = float(kwargs.pop("lidar_angle_start", -math.pi / 2))
        self.lidar_angle_end = float(kwargs.pop("lidar_angle_end", math.pi / 2))
        self.lidar_scan_time = float(kwargs.pop("lidar_scan_time", 0.07115714997053146))
        self.lidar_render = bool(kwargs.pop("lidar_render", False))
        self.mapping_lidar_range = float(
            np.clip(self.mapping_lidar_range, self.lidar_range_min, self.lidar_range)
        )

        self.mapping_ray_stride = max(1, int(kwargs.pop("mapping_ray_stride", 1)))
        self.mapping_update_interval = max(1, int(kwargs.pop("mapping_update_interval", 1)))
        self.mapping_window_update_interval = max(
            1,
            int(kwargs.pop("mapping_window_update_interval", 10)),
        )

        self.shared_rew = bool(kwargs.pop("shared_rew", False))
        self.exploration_reward_scale = float(kwargs.pop("exploration_reward_scale", 30.0))
        self.goal_progress_reward_scale = float(kwargs.pop("goal_progress_reward_scale", 30.0))
        self.goal_approach_reward_scale = float(kwargs.pop("goal_approach_reward_scale", 0.30))
        self.goal_approach_reward_clip = float(kwargs.pop("goal_approach_reward_clip", 0.03))
        self.no_progress_penalty = float(kwargs.pop("no_progress_penalty", -0.005))
        self.progress_epsilon = float(kwargs.pop("progress_epsilon", 1e-6))
        self.goal_completion_threshold = float(kwargs.pop("goal_completion_threshold", 0.95))
        self.map_completion_threshold = float(
            kwargs.pop("map_completion_threshold", kwargs.pop("success_completion_threshold", 0.95))
        )
        self.goal_done_reward = float(kwargs.pop("goal_done_reward", 0.5))
        self.map_done_reward = float(
            kwargs.pop("map_done_reward", kwargs.pop("success_reward", 1.0))
        )
        self.known_obstacle_clearance_threshold = float(
            kwargs.pop("known_obstacle_clearance_threshold", 0.35)
        )
        self.known_obstacle_clearance_penalty_scale = float(
            kwargs.pop("known_obstacle_clearance_penalty_scale", 0.005)
        )
        self.known_obstacle_clearance_improvement_reward_scale = float(
            kwargs.pop("known_obstacle_clearance_improvement_reward_scale", 0.001)
        )
        self.known_obstacle_clearance_improvement_clip = float(
            kwargs.pop("known_obstacle_clearance_improvement_clip", 0.05)
        )
        kwargs.pop("escape_reward_scale", None)
        kwargs.pop("escape_reward_clip", None)
        kwargs.pop("escape_reward_trigger_distance", None)
        kwargs.pop("unblock_bonus", None)
        kwargs.pop("blocked_penalty", None)
        self.intervention_penalty = float(kwargs.pop("intervention_penalty", 0.0))
        self.collision_penalty = float(
            kwargs.pop("collision_penalty", kwargs.pop("agent_collision_penalty", -0.5))
        )
        self.min_collision_distance = float(kwargs.pop("min_collision_distance", 0.005))
        self.resolve_tunneling = False
        self.goal_timeout_steps = max(1, int(kwargs.pop("goal_timeout_steps", 100)))
        self.goal_approach_reset_distance = float(kwargs.pop("goal_approach_reset_distance", 0.10))
        self.goal_min_component_cells = max(1, int(kwargs.pop("goal_min_component_cells", 64)))
        self.goal_min_angle_score = float(kwargs.pop("goal_min_angle_score", 0.40))
        self.goal_angle_weight = float(kwargs.pop("goal_angle_weight", 0.60))
        self.goal_distance_weight = float(kwargs.pop("goal_distance_weight", 0.25))
        self.goal_size_weight = float(kwargs.pop("goal_size_weight", 0.15))
        self.terminate_on_collision = bool(kwargs.pop("terminate_on_collision", True))
        self.terminate_on_success = bool(kwargs.pop("terminate_on_success", True))

        self.obstacle_inflation = float(kwargs.pop("obstacle_inflation", self.map_cell_size))
        self.collision_wall_mask = self.mapping_global_map == self.map_wall_value
        self.collision_footprint_local_points = self._build_collision_footprint_local_points()
        self.substeps = max(1, int(kwargs.pop("substeps", 2)))
        self.dt = float(kwargs.pop("dt", 0.05))
        self.collision_force = float(kwargs.pop("collision_force", 1200.0))
        self.contact_margin = float(
            kwargs.pop("contact_margin", max(1e-2, 0.5 * self.map_cell_size))
        )
        self.world_margin = float(kwargs.pop("world_margin", max(self.agent_length, self.agent_width)))

        ScenarioUtils.check_kwargs_consumed(kwargs)
        self._init_scan_backend()

        self.spawnable_cells_per_env = [
            self._compute_spawnable_cells_for_env(env_index)
            for env_index in range(batch_dim)
        ]

        world = World(
            batch_dim=batch_dim,
            device=device,
            substeps=self.substeps,
            collision_force=self.collision_force,
            dt=self.dt,
            gravity=(0.0, 0.0),
            drag=DRAG,
            linear_friction=LINEAR_FRICTION,
            angular_friction=ANGULAR_FRICTION,
            contact_margin=self.contact_margin,
            x_semidim=self.world_size_x / 2 + self.world_margin,
            y_semidim=self.world_size_y / 2 + self.world_margin,
        )

        for index in range(self.n_agents):
            agent = Agent(
                name="JetAuto" if self.n_agents == 1 else f"JetAuto_{index}",
                collide=True,
                color=Color.GREEN,
                render_action=True,
                sensors=[],
                shape=Box(length=self.agent_length, width=self.agent_width),
                u_range=self.action_normalized_range,
                u_multiplier=[self.linear_speed_max, self.angular_speed_max],
                dynamics=DiffDrive(world),
            )
            agent.agent_collision_rew = torch.zeros(batch_dim, device=device)
            agent.total_rew = torch.zeros(batch_dim, device=device)
            agent.blocked_penalty_rew = torch.zeros(batch_dim, device=device)
            agent.collision_penalty_rew = torch.zeros(batch_dim, device=device)
            agent.collision_mask = torch.zeros(batch_dim, device=device, dtype=torch.bool)
            agent.blocked_step_mask = torch.zeros(batch_dim, device=device, dtype=torch.bool)
            agent.grid_collision_mask = torch.zeros(batch_dim, device=device, dtype=torch.bool)
            agent.prev_pos = None
            agent.prev_rot = None
            agent.cached_free_cells = None
            agent.cached_wall_cells = None
            agent.cached_hit_distances = None
            world.add_agent(agent)

        self.obstacles = []
        self.n_obstacles = int(np.max(self.num_obstacles_np)) if len(self.num_obstacles_np) > 0 else 0

        fixed_spawn_positions_np = np.zeros((batch_dim, self.n_agents, 2), dtype=np.float32)
        for env_index in range(batch_dim):
            fixed_spawn_positions_np[env_index] = self._build_deterministic_spawn_positions_for_env(env_index)
        self.fixed_spawn_positions = torch.tensor(
            fixed_spawn_positions_np,
            device=device,
            dtype=torch.float32,
        )

        self.built_map = self.built_map_template.copy()
        self.num_mapped_cells = torch.zeros(batch_dim, device=device, dtype=torch.float32)
        self.mapping_completion = torch.zeros(batch_dim, device=device, dtype=torch.float32)
        self.prev_mapping_completion = torch.zeros(batch_dim, device=device, dtype=torch.float32)
        self.goal_region_mask = np.zeros(
            (batch_dim, self.built_map_height, self.built_map_width),
            dtype=bool,
        )
        self.goal_active = torch.zeros(batch_dim, device=device, dtype=torch.bool)
        self.goal_initial_cell_count = torch.zeros(batch_dim, device=device, dtype=torch.float32)
        self.goal_prev_known_cells = torch.zeros(batch_dim, device=device, dtype=torch.float32)
        self.goal_known_cell_count = torch.zeros(batch_dim, device=device, dtype=torch.float32)
        self.goal_progress = torch.zeros(batch_dim, device=device, dtype=torch.float32)
        self.goal_last_progress = torch.zeros(batch_dim, device=device, dtype=torch.float32)
        self.goal_timeout_counter = torch.zeros(batch_dim, device=device, dtype=torch.long)
        self.goal_approach_accum = torch.zeros(batch_dim, device=device, dtype=torch.float32)
        self.goal_prev_distance_proxy = torch.zeros(batch_dim, device=device, dtype=torch.float32)
        self.goal_distance_proxy = torch.zeros(batch_dim, device=device, dtype=torch.float32)
        self.goal_status_code = torch.zeros(batch_dim, device=device, dtype=torch.int64)

        self.shared_global_reward = torch.zeros(batch_dim, device=device)
        self.shared_reward = torch.zeros(batch_dim, device=device)
        self.last_global_progress_reward = torch.zeros(batch_dim, device=device)
        self.last_goal_progress_reward = torch.zeros(batch_dim, device=device)
        self.last_goal_approach_reward = torch.zeros(batch_dim, device=device)
        self.last_goal_done_bonus = torch.zeros(batch_dim, device=device)
        self.last_map_done_bonus = torch.zeros(batch_dim, device=device)
        self.last_idle_penalty = torch.zeros(batch_dim, device=device)
        self.last_clearance_penalty = torch.zeros(batch_dim, device=device)
        self.last_clearance_improvement_reward = torch.zeros(batch_dim, device=device)
        self.last_clearance_reward = torch.zeros(batch_dim, device=device)
        self.last_escape_reward = torch.zeros(batch_dim, device=device)
        self.last_unblock_bonus = torch.zeros(batch_dim, device=device)
        self.last_intervention_penalty = torch.zeros(batch_dim, device=device)
        self.prev_nearest_obstacle_distance = torch.full(
            (batch_dim,),
            fill_value=float(self.lidar_range),
            device=device,
            dtype=torch.float32,
        )
        self.prev_known_obstacle_distance = torch.full(
            (batch_dim,),
            fill_value=float(max(self.lidar_range, self.known_obstacle_clearance_threshold)),
            device=device,
            dtype=torch.float32,
        )
        self.current_known_obstacle_distance = torch.full(
            (batch_dim,),
            fill_value=float(max(self.lidar_range, self.known_obstacle_clearance_threshold)),
            device=device,
            dtype=torch.float32,
        )
        self.known_obstacle_rows_per_env = [
            np.zeros((0,), dtype=np.int32) for _ in range(batch_dim)
        ]
        self.known_obstacle_cols_per_env = [
            np.zeros((0,), dtype=np.int32) for _ in range(batch_dim)
        ]
        self.collision_done = torch.zeros(batch_dim, device=device, dtype=torch.bool)
        self.success_reached = torch.zeros(batch_dim, device=device, dtype=torch.bool)

        self.control_action_size = int(world.agents[0].action_size)
        self._init_control_context(batch_dim, self.control_action_size, device)
        self._extra_render_cache.clear()

        self.sim_step_counter = 0
        self.last_lidar_update_step = -1
        self.last_mapping_update_step = -1
        self.lidar_time_accumulator = 0.0
        return world

    def _wall_rectangle_geom(
        self,
        row_start: int,
        row_end: int,
        col_start: int,
        col_end: int,
    ):
        from vmas.simulator import rendering

        rect_height = float(row_end - row_start + 1) * self.map_cell_size
        rect_width = float(col_end - col_start + 1) * self.map_cell_size
        center_row = 0.5 * float(row_start + row_end)
        center_col = 0.5 * float(col_start + col_end)
        center_x, center_y = self._grid_center_to_world(center_row, center_col)

        geom = Box(length=rect_width, width=rect_height).get_geometry()
        xform = rendering.Transform()
        geom.add_attr(xform)
        xform.set_translation(float(center_x), float(center_y))
        geom.set_color(0.18, 0.18, 0.18)
        return geom

    def extra_render(self, env_index: int = 0):
        if env_index in self._extra_render_cache:
            return self._extra_render_cache[env_index]

        geoms = []
        for row_start, row_end, col_start, col_end in self.wall_rectangles_per_env[env_index]:
            geoms.append(
                self._wall_rectangle_geom(
                    row_start=row_start,
                    row_end=row_end,
                    col_start=col_start,
                    col_end=col_end,
                )
            )
        self._extra_render_cache[env_index] = geoms
        return geoms

    def reset_world_at(self, env_index: int = None):
        self._place_fixed_obstacles(env_index)
        self._reset_agents(env_index)
        self._reset_mapping_state(env_index)
        self._clear_goal_cache(env_index=env_index)
        self.clear_control_context(env_index)

        if env_index is None:
            self.collision_done.zero_()
            self.success_reached.zero_()
            self.shared_global_reward.zero_()
            self.shared_reward.zero_()
            self.last_global_progress_reward.zero_()
            self.last_goal_progress_reward.zero_()
            self.last_goal_approach_reward.zero_()
            self.last_goal_done_bonus.zero_()
            self.last_map_done_bonus.zero_()
            self.last_idle_penalty.zero_()
            self.last_clearance_penalty.zero_()
            self.last_clearance_improvement_reward.zero_()
            self.last_clearance_reward.zero_()
            self.last_escape_reward.zero_()
            self.last_unblock_bonus.zero_()
            self.last_intervention_penalty.zero_()
            self.prev_nearest_obstacle_distance.fill_(float(self.lidar_range))
            self.prev_known_obstacle_distance.fill_(float(self._known_obstacle_distance_default()))
            self.current_known_obstacle_distance.fill_(float(self._known_obstacle_distance_default()))
            self.sim_step_counter = 0
            self.last_lidar_update_step = -1
            self.last_mapping_update_step = -1
            self.lidar_time_accumulator = 0.0
        else:
            self.collision_done[env_index] = False
            self.success_reached[env_index] = False
            self.shared_global_reward[env_index] = 0.0
            self.shared_reward[env_index] = 0.0
            self.last_global_progress_reward[env_index] = 0.0
            self.last_goal_progress_reward[env_index] = 0.0
            self.last_goal_approach_reward[env_index] = 0.0
            self.last_goal_done_bonus[env_index] = 0.0
            self.last_map_done_bonus[env_index] = 0.0
            self.last_idle_penalty[env_index] = 0.0
            self.last_clearance_penalty[env_index] = 0.0
            self.last_clearance_improvement_reward[env_index] = 0.0
            self.last_clearance_reward[env_index] = 0.0
            self.last_escape_reward[env_index] = 0.0
            self.last_unblock_bonus[env_index] = 0.0
            self.last_intervention_penalty[env_index] = 0.0
            self.prev_nearest_obstacle_distance[env_index] = float(self.lidar_range)
            self.prev_known_obstacle_distance[env_index] = float(self._known_obstacle_distance_default())
            self.current_known_obstacle_distance[env_index] = float(self._known_obstacle_distance_default())

        for agent in self.world.agents:
            if env_index is None:
                agent.blocked_step_mask.zero_()
                agent.collision_mask.zero_()
                agent.grid_collision_mask.zero_()
                agent.blocked_penalty_rew.zero_()
                agent.collision_penalty_rew.zero_()
                agent.agent_collision_rew.zero_()
                agent.total_rew.zero_()
            else:
                agent.blocked_step_mask[env_index] = False
                agent.collision_mask[env_index] = False
                agent.grid_collision_mask[env_index] = False
                agent.blocked_penalty_rew[env_index] = 0.0
                agent.collision_penalty_rew[env_index] = 0.0
                agent.agent_collision_rew[env_index] = 0.0
                agent.total_rew[env_index] = 0.0
            agent.prev_pos = agent.state.pos.clone()
            agent.prev_rot = agent.state.rot.clone()
            agent.cached_free_cells = None
            agent.cached_wall_cells = None
            agent.cached_hit_distances = None

        self._refresh_lidar_cache(force=True)
        self._update_mapping(env_index)

        if env_index is None:
            self.prev_mapping_completion.copy_(self.mapping_completion)
            primary_agent = self.world.agents[0]
            for current_env in range(self.world.batch_dim):
                self.prev_nearest_obstacle_distance[current_env] = self._nearest_obstacle_distance_for_env(
                    primary_agent,
                    current_env,
                )
                known_distance = self._known_obstacle_distance_for_env(current_env)
                self.prev_known_obstacle_distance[current_env] = known_distance
                self.current_known_obstacle_distance[current_env] = known_distance
        else:
            self.prev_mapping_completion[env_index] = self.mapping_completion[env_index]
            primary_agent = self.world.agents[0]
            self.prev_nearest_obstacle_distance[env_index] = self._nearest_obstacle_distance_for_env(
                primary_agent,
                env_index,
            )
            known_distance = self._known_obstacle_distance_for_env(env_index)
            self.prev_known_obstacle_distance[env_index] = known_distance
            self.current_known_obstacle_distance[env_index] = known_distance

    def pre_step(self):
        for agent in self.world.agents:
            agent.blocked_step_mask.zero_()
            agent.grid_collision_mask.zero_()
            agent.prev_pos = agent.state.pos.clone()
            agent.prev_rot = agent.state.rot.clone()

    def post_step(self):
        for agent in self.world.agents:
            for env_index in range(self.world.batch_dim):
                agent.grid_collision_mask[env_index] = self._detect_grid_collision(agent, env_index)

        self.sim_step_counter += 1
        self.lidar_time_accumulator += self.dt
        lidar_updated = self._refresh_lidar_cache(force=False)
        if lidar_updated and self.sim_step_counter % self.mapping_update_interval == 0:
            self._update_mapping()

    def reward(self, agent: Agent):
        is_first_agent = agent == self.world.agents[0]
        if is_first_agent:
            delta_completion = torch.clamp(
                self.mapping_completion - self.prev_mapping_completion,
                min=0.0,
            )
            self.last_global_progress_reward.copy_(delta_completion * self.exploration_reward_scale)
            no_progress_mask = delta_completion <= self.progress_epsilon
            self.last_idle_penalty.copy_(no_progress_mask.float() * self.no_progress_penalty)
            self.last_clearance_penalty.zero_()
            self.last_clearance_improvement_reward.zero_()
            self.last_clearance_reward.zero_()

            self.last_goal_progress_reward.zero_()
            self.last_goal_approach_reward.zero_()
            self.last_goal_done_bonus.zero_()
            self.last_map_done_bonus.zero_()
            self.last_escape_reward.zero_()
            self.last_unblock_bonus.zero_()

            for env_index in range(self.world.batch_dim):
                if not bool(self.goal_active[env_index].item()):
                    self.goal_known_cell_count[env_index] = 0.0
                    self.goal_progress[env_index] = 0.0
                    self.goal_distance_proxy[env_index] = 0.0
                    self.goal_prev_distance_proxy[env_index] = 0.0
                    self.goal_timeout_counter[env_index] = 0
                    self.goal_approach_accum[env_index] = 0.0
                    continue

                initial_cells = max(float(self.goal_initial_cell_count[env_index].item()), 1.0)
                current_known_cells = float(self._compute_goal_known_cells(env_index))
                prev_known_cells = float(self.goal_prev_known_cells[env_index].item())
                new_known_cells = max(0.0, current_known_cells - prev_known_cells)

                self.goal_known_cell_count[env_index] = current_known_cells
                self.goal_progress[env_index] = current_known_cells / initial_cells
                self.last_goal_progress_reward[env_index] = (
                    self.goal_progress_reward_scale * (new_known_cells / initial_cells)
                )

                previous_distance = float(self.goal_prev_distance_proxy[env_index].item())
                current_distance = self._goal_distance_proxy_for_env(env_index)
                approach_delta = max(0.0, previous_distance - current_distance)
                self.last_goal_approach_reward[env_index] = min(
                    self.goal_approach_reward_scale * approach_delta,
                    self.goal_approach_reward_clip,
                )
                if approach_delta > 0.0:
                    self.goal_approach_accum[env_index] += approach_delta

                has_progress_evidence = (
                    new_known_cells > 0.0
                    or float(self.goal_approach_accum[env_index].item()) >= self.goal_approach_reset_distance
                )
                if has_progress_evidence:
                    self.goal_timeout_counter[env_index] = 0
                    self.goal_approach_accum[env_index] = 0.0
                else:
                    self.goal_timeout_counter[env_index] += 1

                self.goal_prev_known_cells[env_index] = current_known_cells
                self.goal_prev_distance_proxy[env_index] = current_distance
                self.goal_distance_proxy[env_index] = current_distance

                if float(self.goal_progress[env_index].item()) >= self.goal_completion_threshold:
                    self.last_goal_done_bonus[env_index] = self.goal_done_reward
                    self._clear_goal_cache(env_index=env_index, reason="completed")
                    continue
                if int(self.goal_timeout_counter[env_index].item()) >= self.goal_timeout_steps:
                    self._clear_goal_cache(env_index=env_index, reason="saturated")

            newly_success = (~self.success_reached) & (
                self.mapping_completion >= self.map_completion_threshold
            )
            self.last_map_done_bonus.copy_(newly_success.float() * self.map_done_reward)
            self.success_reached |= self.mapping_completion >= self.map_completion_threshold
            self.last_intervention_penalty.copy_(
                self.current_intervention.float() * self.intervention_penalty
            )

            primary_agent = self.world.agents[0]
            for env_index in range(self.world.batch_dim):
                self.prev_nearest_obstacle_distance[env_index] = self._nearest_obstacle_distance_for_env(
                    primary_agent,
                    env_index,
                )
                self.current_known_obstacle_distance[env_index] = self._known_obstacle_distance_for_env(
                    env_index
                )

            if self.known_obstacle_clearance_threshold > 0.0:
                clearance_gap = torch.clamp(
                    (
                        self.known_obstacle_clearance_threshold
                        - self.current_known_obstacle_distance
                    )
                    / max(self.known_obstacle_clearance_threshold, 1e-6),
                    min=0.0,
                    max=1.0,
                )
                self.last_clearance_penalty.copy_(
                    -self.known_obstacle_clearance_penalty_scale * (clearance_gap ** 2)
                )

                unsafe_prev_mask = (
                    self.prev_known_obstacle_distance
                    < self.known_obstacle_clearance_threshold
                )
                improvement = torch.clamp(
                    self.current_known_obstacle_distance - self.prev_known_obstacle_distance,
                    min=0.0,
                    max=self.known_obstacle_clearance_improvement_clip,
                )
                self.last_clearance_improvement_reward.copy_(
                    unsafe_prev_mask.float()
                    * self.known_obstacle_clearance_improvement_reward_scale
                    * improvement
                )
                self.last_clearance_reward.copy_(
                    self.last_clearance_penalty + self.last_clearance_improvement_reward
                )

            self.shared_global_reward.copy_(
                self.last_global_progress_reward
                + self.last_goal_progress_reward
                + self.last_goal_approach_reward
                + self.last_goal_done_bonus
                + self.last_map_done_bonus
                + self.last_idle_penalty
                + self.last_clearance_reward
                + self.last_intervention_penalty
            )

            self.collision_done.zero_()
            self.shared_reward.copy_(self.shared_global_reward)

            for current_agent in self.world.agents:
                current_agent.collision_mask.copy_(current_agent.grid_collision_mask)

            for i, agent_a in enumerate(self.world.agents):
                for j, agent_b in enumerate(self.world.agents):
                    if j <= i or not self.world.collides(agent_a, agent_b):
                        continue
                    distance = self.world.get_distance(agent_a, agent_b)
                    hit = distance <= self.min_collision_distance
                    agent_a.collision_mask |= hit
                    agent_b.collision_mask |= hit

            for current_agent in self.world.agents:
                current_agent.blocked_step_mask.zero_()
                current_agent.blocked_penalty_rew.zero_()
                current_agent.collision_penalty_rew.copy_(
                    current_agent.collision_mask.float() * self.collision_penalty
                )
                current_agent.agent_collision_rew.copy_(current_agent.collision_penalty_rew)
                current_agent.total_rew.copy_(
                    self.shared_global_reward + current_agent.agent_collision_rew
                )
                self.shared_reward += current_agent.agent_collision_rew
                if self.terminate_on_collision:
                    self.collision_done |= current_agent.collision_mask

            self.prev_mapping_completion.copy_(self.mapping_completion)
            self.prev_known_obstacle_distance.copy_(self.current_known_obstacle_distance)

        return self.shared_reward if self.shared_rew else agent.total_rew

    def observation(self, agent: Agent):
        return {
            "s_map": torch.stack(
                [
                    self._build_global_exploration_channel(agent),
                    self._build_local_map_channel(agent),
                    self._build_global_goal_region_channel(),
                    self._build_local_goal_region_channel(agent),
                ],
                dim=1,
            ),
            "s_sensor": self._build_sensor_vector(agent),
        }

    def done(self):
        done = self.collision_done.clone()
        if self.terminate_on_success:
            done |= self.success_reached
        return done

    def info(self, agent: Agent):
        batch_dim = self.world.batch_dim
        device = self.world.device
        reward = self.shared_reward if self.shared_rew else agent.total_rew
        return {
            "reward_total": reward.unsqueeze(-1),
            "reward_global_progress": self.last_global_progress_reward.unsqueeze(-1),
            "reward_goal_progress": self.last_goal_progress_reward.unsqueeze(-1),
            "reward_goal_approach": self.last_goal_approach_reward.unsqueeze(-1),
            "reward_goal_done": self.last_goal_done_bonus.unsqueeze(-1),
            "reward_map_done": self.last_map_done_bonus.unsqueeze(-1),
            "reward_idle": self.last_idle_penalty.unsqueeze(-1),
            "reward_clearance": self.last_clearance_reward.unsqueeze(-1),
            "reward_clearance_penalty": self.last_clearance_penalty.unsqueeze(-1),
            "reward_clearance_improvement": self.last_clearance_improvement_reward.unsqueeze(-1),
            "reward_intervention": self.last_intervention_penalty.unsqueeze(-1),
            "reward_collision": agent.collision_penalty_rew.unsqueeze(-1),
            "reward_collision_total": agent.agent_collision_rew.unsqueeze(-1),
            "mapping_completion": self.mapping_completion.unsqueeze(-1),
            "nearest_obstacle_distance": self.prev_nearest_obstacle_distance.unsqueeze(-1),
            "known_obstacle_distance": self.current_known_obstacle_distance.unsqueeze(-1),
            "num_mapped_cells": self.num_mapped_cells.unsqueeze(-1),
            "goal_active": self.goal_active.float().unsqueeze(-1),
            "goal_progress": self.goal_progress.unsqueeze(-1),
            "goal_last_progress": self.goal_last_progress.unsqueeze(-1),
            "goal_initial_cells": self.goal_initial_cell_count.unsqueeze(-1),
            "goal_known_cells": self.goal_known_cell_count.unsqueeze(-1),
            "goal_timeout_steps": self.goal_timeout_counter.float().unsqueeze(-1),
            "goal_distance_proxy": self.goal_distance_proxy.unsqueeze(-1),
            "goal_status_code": self.goal_status_code.float().unsqueeze(-1),
            "num_trackable_cells": torch.as_tensor(
                self.num_trackable_cells_np.reshape(batch_dim, 1),
                device=device,
                dtype=torch.float32,
            ),
            "num_walkable_cells": torch.as_tensor(
                self.num_walkable_cells_np.reshape(batch_dim, 1),
                device=device,
                dtype=torch.float32,
            ),
            "num_wall_cells": torch.as_tensor(
                self.num_wall_cells_np.reshape(batch_dim, 1),
                device=device,
                dtype=torch.float32,
            ),
            "num_trackable_wall_cells": torch.as_tensor(
                self.num_trackable_wall_cells_np.reshape(batch_dim, 1),
                device=device,
                dtype=torch.float32,
            ),
            "num_obstacles": torch.as_tensor(
                self.num_obstacles_np.reshape(batch_dim, 1),
                device=device,
                dtype=torch.float32,
            ),
            "collision_flag": agent.collision_mask.float().unsqueeze(-1),
            "success_flag": self.success_reached.float().unsqueeze(-1),
            "intervention_flag": self.current_intervention.float().unsqueeze(-1),
            "policy_action": self.current_policy_action,
            "human_action": self.current_human_action,
            "executed_action": self.current_executed_action,
            "lidar_rays": torch.full((batch_dim, 1), self.n_lidar_rays, device=device, dtype=torch.float32),
            "lidar_scan_time": torch.full((batch_dim, 1), self.lidar_scan_time, device=device, dtype=torch.float32),
            "lidar_range_min": torch.full((batch_dim, 1), self.lidar_range_min, device=device, dtype=torch.float32),
            "lidar_range_max": torch.full((batch_dim, 1), self.lidar_range, device=device, dtype=torch.float32),
            "mapping_lidar_range_max": torch.full((batch_dim, 1), self.mapping_lidar_range, device=device, dtype=torch.float32),
        }

    def reset_env_to_agent_state(
        self,
        env_index: int,
        agent_positions: Tensor,
        agent_rotations: Tensor,
    ):
        self._place_fixed_obstacles(env_index)
        self._set_agents_state_for_env(
            env_index=env_index,
            agent_positions=agent_positions,
            agent_rotations=agent_rotations,
        )
        self._reset_mapping_state(env_index)
        self._clear_goal_cache(env_index=env_index)
        self.clear_control_context(env_index)

        self.collision_done[env_index] = False
        self.success_reached[env_index] = False
        self.shared_global_reward[env_index] = 0.0
        self.shared_reward[env_index] = 0.0
        self.last_global_progress_reward[env_index] = 0.0
        self.last_goal_progress_reward[env_index] = 0.0
        self.last_goal_approach_reward[env_index] = 0.0
        self.last_goal_done_bonus[env_index] = 0.0
        self.last_map_done_bonus[env_index] = 0.0
        self.last_idle_penalty[env_index] = 0.0
        self.last_escape_reward[env_index] = 0.0
        self.last_unblock_bonus[env_index] = 0.0
        self.last_intervention_penalty[env_index] = 0.0
        self.prev_nearest_obstacle_distance[env_index] = float(self.lidar_range)

        if self.world.batch_dim == 1:
            self.sim_step_counter = 0
            self.last_lidar_update_step = -1
            self.last_mapping_update_step = -1
            self.lidar_time_accumulator = 0.0

        for agent in self.world.agents:
            agent.blocked_step_mask[env_index] = False
            agent.collision_mask[env_index] = False
            agent.blocked_penalty_rew[env_index] = 0.0
            agent.collision_penalty_rew[env_index] = 0.0
            agent.agent_collision_rew[env_index] = 0.0
            agent.total_rew[env_index] = 0.0
            agent.prev_pos = agent.state.pos.clone()
            agent.prev_rot = agent.state.rot.clone()
            agent.cached_free_cells = None
            agent.cached_wall_cells = None
            agent.cached_hit_distances = None

        self._refresh_lidar_cache(force=True)
        self._update_mapping(env_index)
        self.prev_mapping_completion[env_index] = self.mapping_completion[env_index]
        primary_agent = self.world.agents[0]
        self.prev_nearest_obstacle_distance[env_index] = self._nearest_obstacle_distance_for_env(
            primary_agent,
            env_index,
        )


class RealtimeMappingWindow:
    """实时显示 built_map、目标区域和机器人位置。"""

    def __init__(self, scenario: AutoExplore, env_index: int = 0):
        import matplotlib.pyplot as plt

        self.plt = plt
        self.scenario = scenario
        self.env_index = env_index
        self.closed = False
        self._close_event_cid = None

        self.plt.ion()
        self.figure, self.axis = self.plt.subplots(
            num="AutoExplore 实时建图",
            clear=True,
        )
        self._close_event_cid = self.figure.canvas.mpl_connect(
            "close_event",
            self._on_close,
        )
        self.axis.set_xlabel("栅格列索引")
        self.axis.set_ylabel("栅格行索引")
        self.image_artist = self.axis.imshow(
            self._compose_rgb_image(),
            origin="upper",
            interpolation="nearest",
        )
        self.title_artist = self.axis.set_title(
            self.scenario.mapping_progress_str(self.env_index)
        )
        self.figure.tight_layout()
        self.plt.show(block=False)
        self.figure.canvas.draw()
        self.figure.canvas.flush_events()

    def _on_close(self, _event):
        self.closed = True

    def _is_alive(self) -> bool:
        if self.closed:
            return False
        if getattr(self, "figure", None) is None:
            return False
        figure_number = getattr(self.figure, "number", None)
        if figure_number is None:
            return False
        return bool(self.plt.fignum_exists(figure_number))

    def _compose_rgb_image(self) -> np.ndarray:
        built_map = self.scenario.built_map[self.env_index]
        rgb = np.zeros((built_map.shape[0], built_map.shape[1], 3), dtype=np.uint8)
        rgb[built_map == self.scenario.built_background_value] = [0, 0, 0]
        rgb[built_map == self.scenario.built_unknown_value] = [60, 60, 60]
        rgb[built_map == self.scenario.built_free_value] = [190, 190, 190]
        rgb[built_map == self.scenario.built_occupied_value] = [255, 255, 255]

        goal_mask = self.scenario.goal_region_mask[self.env_index]
        if goal_mask.any():
            goal_unknown = goal_mask & (built_map == self.scenario.built_unknown_value)
            goal_free = goal_mask & (built_map == self.scenario.built_free_value)
            goal_occupied = goal_mask & (built_map == self.scenario.built_occupied_value)
            rgb[goal_unknown] = [40, 120, 220]
            rgb[goal_free] = [120, 210, 255]
            rgb[goal_occupied] = [0, 170, 255]

        for agent in self.scenario.world.agents:
            row, col = self.scenario._world_to_built_grid(agent.state.pos[self.env_index])
            if not self.scenario._built_cell_in_bounds(row, col):
                continue
            rgb[row:row + 1, col:col + 1] = [255, 0, 0]
        return rgb

    def refresh(self):
        if not self._is_alive():
            return
        self.image_artist.set_data(self._compose_rgb_image())
        self.title_artist.set_text(self.scenario.mapping_progress_str(self.env_index))
        self.figure.canvas.draw()
        self.figure.canvas.flush_events()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self._close_event_cid is not None:
                self.figure.canvas.mpl_disconnect(self._close_event_cid)
        except Exception:
            pass
        try:
            self.plt.close(self.figure)
        except Exception:
            pass


class KeyboardInterventionController:
    """把键盘状态转换成动作、重置和方向意图请求。"""

    def __init__(self):
        self.linear_positive = False
        self.linear_negative = False
        self.angular_positive = False
        self.angular_negative = False
        self.allow_reverse = False
        self.request_reset = False
        self.request_clear_goal = False
        self.pending_intent_angle = None
        self.linear_scale = 1.0
        self.angular_scale = 1.0

    def attach(self, window):
        window.on_key_press = self._key_press
        window.on_key_release = self._key_release

    def set_action_scales(self, linear_scale: float, angular_scale: float):
        self.linear_scale = float(linear_scale)
        self.angular_scale = float(angular_scale)

    def reset(self):
        self.linear_positive = False
        self.linear_negative = False
        self.angular_positive = False
        self.angular_negative = False
        self.request_reset = False
        self.request_clear_goal = False
        self.pending_intent_angle = None

    def is_intervening(self) -> bool:
        return any(
            [
                self.linear_positive,
                self.linear_negative,
                self.angular_positive,
                self.angular_negative,
            ]
        )

    def consume_reset_request(self) -> bool:
        should_reset = self.request_reset
        self.request_reset = False
        return should_reset

    def consume_clear_goal_request(self) -> bool:
        should_clear = self.request_clear_goal
        self.request_clear_goal = False
        return should_clear

    def consume_intent_request(self) -> float | None:
        requested_angle = self.pending_intent_angle
        self.pending_intent_angle = None
        return requested_angle

    def action_vector(self, action_size: int = 2) -> List[float]:
        action = [0.0] * action_size
        if action_size >= 1:
            linear_negative = float(self.linear_negative) if self.allow_reverse else 0.0
            action[0] = (
                float(self.linear_positive) - linear_negative
            ) * self.linear_scale
        if action_size >= 2:
            action[1] = (
                float(self.angular_positive) - float(self.angular_negative)
            ) * self.angular_scale
        return action

    def action_tensor(
        self,
        device: torch.device,
        action_size: int = 2,
    ) -> Tensor:
        return torch.tensor(
            [self.action_vector(action_size)],
            device=device,
            dtype=torch.float32,
        )

    def _key_press(self, key_code, modifiers):
        del modifiers
        from pyglet.window import key

        if key_code == key.UP:
            self.linear_positive = True
        elif key_code == key.DOWN:
            self.linear_negative = True
        elif key_code == key.LEFT:
            self.angular_positive = True
        elif key_code == key.RIGHT:
            self.angular_negative = True
        elif key_code == key.I:
            self.pending_intent_angle = 0.0
        elif key_code == key.K:
            self.pending_intent_angle = math.pi
        elif key_code == key.J:
            self.pending_intent_angle = math.pi / 2
        elif key_code == key.L:
            self.pending_intent_angle = -math.pi / 2
        elif key_code == key.C:
            self.request_clear_goal = True
        elif key_code == key.R:
            self.request_reset = True

    def _key_release(self, key_code, modifiers):
        del modifiers
        from pyglet.window import key

        if key_code == key.UP:
            self.linear_positive = False
        elif key_code == key.DOWN:
            self.linear_negative = False
        elif key_code == key.LEFT:
            self.angular_positive = False
        elif key_code == key.RIGHT:
            self.angular_negative = False


N_TEXT_LINES_INTERACTIVE = 7


def _pump_window_events(window):
    if window is None:
        return
    try:
        window.switch_to()
        window.dispatch_events()
    except Exception:
        pass


def build_arg_parser() -> ArgumentParser:
    parser = ArgumentParser(description="Minimal CCRL AutoExplore scenario smoke parser")
    parser.add_argument("--map_file", type=str, required=True)
    parser.add_argument("--map_cell_size", type=float, default=1.0)
    parser.add_argument("--ccrl_fixed_spawn_row", type=int, default=0)
    parser.add_argument("--ccrl_fixed_spawn_col", type=int, default=0)
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    scenario = AutoExplore(
        map_file_dir=args.map_file,
        map_cell_size=args.map_cell_size,
        ccrl_fixed_spawn_row=args.ccrl_fixed_spawn_row,
        ccrl_fixed_spawn_col=args.ccrl_fixed_spawn_col,
    )
    print(
        {
            "map_files": scenario.map_files,
            "manifest": scenario.map_manifest_path,
        }
    )
