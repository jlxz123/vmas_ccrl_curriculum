from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections import deque
from pathlib import Path
from typing import Deque

import numpy as np
import torch

import train_torchrl_region_explorer as base
from discrete_action_space import ACTION_SPACE_NAME
from discrete_action_space import iter_action_names


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MAP_DIR = PROJECT_ROOT / "CCRLMaps"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs_ccrl_stage"
EPISODE_HISTORY_WINDOW = 100
STAGE_EVAL_METRIC_KIND = "latest_map_completion"


def _map_sort_key(path: Path):
    numbers = tuple(int(item) for item in re.findall(r"\d+", path.stem))
    if numbers:
        return (0, *numbers, path.stem.lower())
    return (1, path.stem.lower())


def _resolve_stage_map_files(
    map_items: list[str],
    map_dir: str | Path,
) -> list[str]:
    if not map_items:
        raise ValueError("At least one map must be provided")

    resolved: list[str] = []
    seen: set[str] = set()
    root = Path(map_dir).resolve()

    def add_candidate(candidate: Path):
        if candidate.is_dir():
            for map_path in sorted(candidate.glob("*.npy"), key=_map_sort_key):
                add_candidate(map_path)
            return
        if not candidate.exists():
            raise FileNotFoundError(f"Map file does not exist: {candidate}")
        if candidate.suffix.lower() != ".npy":
            raise ValueError(f"Stage maps must be .npy files: {candidate}")
        normalized = str(candidate.resolve())
        if normalized in seen:
            return
        seen.add(normalized)
        resolved.append(normalized)

    for item in map_items:
        direct_path = Path(item)
        candidate = direct_path if direct_path.exists() else (root / item)
        add_candidate(candidate.resolve())

    if not resolved:
        raise ValueError("Resolved stage map list is empty")
    return resolved


def _assign_map_keys(map_files: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for map_file in map_files:
        if map_file in result:
            continue
        map_index = len(result) + 1
        result[map_file] = f"map_{map_index:02d}_{Path(map_file).stem}"
    return result


def _build_stage_map_env_counts(
    map_files: list[str],
    newest_map_num_envs: int,
    env_count_decay: float,
    min_num_envs_per_map: int,
) -> dict[str, int]:
    if newest_map_num_envs <= 0:
        raise ValueError("--num_envs_per_map/--newest_map_num_envs must be positive")
    if env_count_decay < 1.0:
        raise ValueError("--env_count_decay must be >= 1.0")
    if min_num_envs_per_map <= 0:
        raise ValueError("--min_num_envs_per_map must be positive")

    env_counts: dict[str, int] = {}
    newest_env_count = int(newest_map_num_envs)
    for reverse_offset, map_file in enumerate(reversed(map_files)):
        scaled_count = int(round(newest_env_count / (float(env_count_decay) ** reverse_offset)))
        env_counts[map_file] = max(int(min_num_envs_per_map), scaled_count)
    return {
        map_file: int(env_counts[map_file])
        for map_file in map_files
    }


def _parse_bool_text(value: str) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "t", "yes", "y"}:
        return True
    if normalized in {"0", "false", "f", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean flag: {value}")


def _resolve_rescue_map_flags(
    *,
    train_map_files: list[str],
    use_rescue: bool,
    raw_flags: list[str] | None,
) -> dict[str, bool]:
    if not use_rescue:
        return {map_file: False for map_file in train_map_files}

    if raw_flags is None or len(raw_flags) == 0:
        return {map_file: True for map_file in train_map_files}

    if len(raw_flags) != len(train_map_files):
        raise ValueError(
            "--rescue_map_flags length must match --train_maps length: "
            f"got {len(raw_flags)} flags for {len(train_map_files)} maps"
        )

    parsed_flags = [_parse_bool_text(flag) for flag in raw_flags]
    return {
        map_file: bool(parsed_flags[index])
        for index, map_file in enumerate(train_map_files)
    }


def _make_episode_history() -> dict[str, Deque[float]]:
    return {
        "return": deque(maxlen=EPISODE_HISTORY_WINDOW),
        "length": deque(maxlen=EPISODE_HISTORY_WINDOW),
        "success": deque(maxlen=EPISODE_HISTORY_WINDOW),
        "collision": deque(maxlen=EPISODE_HISTORY_WINDOW),
        "final_completion": deque(maxlen=EPISODE_HISTORY_WINDOW),
    }


def _restore_episode_history(payload: dict | None) -> dict[str, Deque[float]]:
    history = _make_episode_history()
    if payload is None:
        return history
    for key, values in payload.items():
        if key not in history:
            continue
        for value in values:
            history[key].append(float(value))
    return history


def _serialize_episode_history(history: dict[str, Deque[float]]) -> dict[str, list[float]]:
    return {key: list(values) for key, values in history.items()}


def _episode_history_summary(history: dict[str, Deque[float]]) -> dict[str, float]:
    count = len(history["return"])
    if count == 0:
        return {}

    returns = np.asarray(history["return"], dtype=np.float32)
    lengths = np.asarray(history["length"], dtype=np.float32)
    success = np.asarray(history["success"], dtype=np.float32)
    collision = np.asarray(history["collision"], dtype=np.float32)
    final_completion = np.asarray(history["final_completion"], dtype=np.float32)
    return {
        "episode_return_mean": float(np.mean(returns)),
        "episode_return_median": float(np.median(returns)),
        "episode_return_std": float(np.std(returns)),
        "episode_length_mean": float(np.mean(lengths)),
        "episode_length_median": float(np.median(lengths)),
        "episode_length_std": float(np.std(lengths)),
        "episode_success_rate": float(np.mean(success)),
        "episode_collision_rate": float(np.mean(collision > 0.5)),
        "episode_final_completion_mean": float(np.mean(final_completion)),
    }


def _base_cfg_from_args(args: argparse.Namespace, *, num_envs: int) -> base.TrainConfig:
    return base.train_config_from_dict(
        {
            "device": args.device,
            "seed": args.seed,
            "num_envs": int(num_envs),
            "eval_num_envs": args.eval_num_envs,
            "max_steps": args.max_steps,
            "rollout_length": args.rollout_length,
            "minibatch_size": args.minibatch_size,
            "ppo_epochs": args.ppo_epochs,
            "learning_rate": args.learning_rate,
            "learning_rate_final": args.learning_rate_final,
            "learning_rate_anneal_updates": args.learning_rate_anneal_updates,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "ppo_clip": args.ppo_clip,
            "ppo_clip_final": args.ppo_clip_final,
            "ppo_clip_anneal_updates": args.ppo_clip_anneal_updates,
            "entropy_coef": args.entropy_coef,
            "entropy_coef_final": args.entropy_coef_final,
            "entropy_anneal_updates": args.entropy_anneal_updates,
            "value_coef": args.value_coef,
            "max_grad_norm": args.max_grad_norm,
            "use_wandb": args.use_wandb,
            "wandb_project": args.wandb_project,
            "wandb_entity": args.wandb_entity,
            "wandb_run_name": args.stage_name,
            "wandb_tags": args.wandb_tags,
            "wandb_mode": args.wandb_mode,
            "use_tensorboard": args.use_tensorboard,
            "tensorboard_subdir": args.tensorboard_subdir,
            "disable_tqdm": args.disable_tqdm,
            "map_observation_size": 32,
            "local_map_extent_m": args.local_map_extent_m,
            "n_lidar_rays": args.n_lidar_rays,
            "lidar_range": args.lidar_range,
            "mapping_lidar_range": args.mapping_lidar_range,
            "lidar_range_min": args.lidar_range_min,
            "lidar_scan_time": args.lidar_scan_time,
            "substeps": args.substeps,
            "dt": args.dt,
            "linear_speed_max": args.linear_speed_max,
            "angular_speed_max": args.angular_speed_max,
            "collision_force": args.collision_force,
            "contact_margin": args.contact_margin,
            "obstacle_inflation": args.obstacle_inflation,
            "map_cell_size": args.map_cell_size,
            "mapping_grid_scale": args.mapping_grid_scale,
            "use_ccrl_map_format": True,
            "random_init_pose": args.random_init_pose,
            "terminate_on_collision": args.terminate_on_collision,
            "mapping_ray_stride": args.mapping_ray_stride,
            "mapping_update_interval": args.mapping_update_interval,
            "mapping_window_update_interval": args.mapping_window_update_interval,
            "exploration_reward_scale": args.exploration_reward_scale,
            "map_completion_threshold": args.map_completion_threshold,
            "map_done_reward": args.map_done_reward,
            "no_progress_penalty": args.no_progress_penalty,
            "known_obstacle_clearance_threshold": args.known_obstacle_clearance_threshold,
            "known_obstacle_clearance_penalty_scale": args.known_obstacle_clearance_penalty_scale,
            "known_obstacle_clearance_improvement_reward_scale": args.known_obstacle_clearance_improvement_reward_scale,
            "known_obstacle_clearance_improvement_clip": args.known_obstacle_clearance_improvement_clip,
            "collision_penalty": args.collision_penalty,
            "use_rescue": args.use_rescue,
            "rescue_window_steps": args.rescue_window_steps,
            "rescue_completion_gain_threshold": args.rescue_completion_gain_threshold,
            "rescue_timeout_steps": args.rescue_timeout_steps,
            "rescue_replan_interval_steps": args.rescue_replan_interval_steps,
            "rescue_cooldown_steps": args.rescue_cooldown_steps,
            "rescue_min_component_cells": args.rescue_min_component_cells,
            "rescue_distance_weight": args.rescue_distance_weight,
            "rescue_boundary_weight": args.rescue_boundary_weight,
            "rescue_size_weight": args.rescue_size_weight,
            "rescue_bc_weight": args.rescue_bc_weight,
            "rescue_bc_weight_final": args.rescue_bc_weight_final,
            "rescue_bc_anneal_updates": args.rescue_bc_anneal_updates,
            "rescue_buffer_capacity": args.rescue_buffer_capacity,
        }
    )


def build_stage_parser() -> argparse.ArgumentParser:
    defaults = base.default_train_config()
    parser = argparse.ArgumentParser(
        description="Manual staged CCRL multi-map training with one mixed-map batched VMAS env.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--stage_name", type=str, required=True)
    parser.add_argument("--stage_index", type=int, default=1)
    parser.add_argument("--train_maps", type=str, nargs="+", required=True)
    parser.add_argument("--eval_maps", type=str, nargs="*", default=None)
    parser.add_argument("--map_dir", type=str, default=str(DEFAULT_MAP_DIR.resolve()))
    parser.add_argument("--output_root", type=str, default=str(DEFAULT_OUTPUT_ROOT.resolve()))
    parser.add_argument("--device", type=str, default=defaults.device)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--num_envs_per_map",
        "--newest_map_num_envs",
        dest="num_envs_per_map",
        type=int,
        default=64,
        help=(
            "Parallel env count for the newest / hardest map in --train_maps. "
            "Earlier maps decay from this value according to --env_count_decay."
        ),
    )
    parser.add_argument(
        "--env_count_decay",
        type=float,
        default=2.0,
        help=(
            "Decay factor applied when moving from the newest map backward "
            "through earlier stage maps."
        ),
    )
    parser.add_argument(
        "--min_num_envs_per_map",
        type=int,
        default=1,
        help="Minimum parallel env count kept for any earlier map in the stage.",
    )
    parser.add_argument("--eval_num_envs", type=int, default=defaults.eval_num_envs)
    parser.add_argument("--max_steps", type=int, default=defaults.max_steps)
    parser.add_argument("--rollout_length", type=int, default=defaults.rollout_length)
    parser.add_argument("--minibatch_size", type=int, default=defaults.minibatch_size)
    parser.add_argument("--ppo_epochs", type=int, default=defaults.ppo_epochs)
    parser.add_argument("--learning_rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--learning_rate_final", type=float, default=defaults.learning_rate_final)
    parser.add_argument("--learning_rate_anneal_updates", type=int, default=defaults.learning_rate_anneal_updates)
    parser.add_argument("--gamma", type=float, default=defaults.gamma)
    parser.add_argument("--gae_lambda", type=float, default=defaults.gae_lambda)
    parser.add_argument("--ppo_clip", type=float, default=defaults.ppo_clip)
    parser.add_argument("--ppo_clip_final", type=float, default=defaults.ppo_clip_final)
    parser.add_argument("--ppo_clip_anneal_updates", type=int, default=defaults.ppo_clip_anneal_updates)
    parser.add_argument("--entropy_coef", type=float, default=defaults.entropy_coef)
    parser.add_argument("--entropy_coef_final", type=float, default=defaults.entropy_coef_final)
    parser.add_argument("--entropy_anneal_updates", type=int, default=defaults.entropy_anneal_updates)
    parser.add_argument("--value_coef", type=float, default=defaults.value_coef)
    parser.add_argument("--max_grad_norm", type=float, default=defaults.max_grad_norm)
    parser.add_argument("--eval_interval_updates", type=int, default=10)
    parser.add_argument("--stage_eval_window", type=int, default=3)
    parser.add_argument("--stage_completion_threshold", type=float, default=0.95)
    parser.add_argument("--max_total_updates", type=int, default=0)
    parser.add_argument("--checkpoint_every_updates", type=int, default=25)
    parser.add_argument("--resume_checkpoint", type=str, default="")
    parser.add_argument("--init_checkpoint", type=str, default="")
    parser.add_argument("--use_wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb_project", type=str, default="vmas-ccrl")
    parser.add_argument("--wandb_entity", type=str, default="")
    parser.add_argument("--wandb_tags", type=str, default="graduate,vmas,ccrl,stage")
    parser.add_argument("--wandb_mode", type=str, default="offline")
    parser.add_argument("--use_tensorboard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tensorboard_subdir", type=str, default="tensorboard")
    parser.add_argument("--disable_tqdm", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--local_map_extent_m", type=float, default=defaults.local_map_extent_m)
    parser.add_argument("--n_lidar_rays", type=int, default=defaults.n_lidar_rays)
    parser.add_argument("--lidar_range", type=float, default=defaults.lidar_range)
    parser.add_argument("--mapping_lidar_range", type=float, default=defaults.mapping_lidar_range)
    parser.add_argument("--lidar_range_min", type=float, default=defaults.lidar_range_min)
    parser.add_argument("--lidar_scan_time", type=float, default=defaults.lidar_scan_time)
    parser.add_argument("--substeps", type=int, default=defaults.substeps)
    parser.add_argument("--dt", type=float, default=defaults.dt)
    parser.add_argument("--linear_speed_max", type=float, default=defaults.linear_speed_max)
    parser.add_argument("--angular_speed_max", type=float, default=defaults.angular_speed_max)
    parser.add_argument("--collision_force", type=float, default=defaults.collision_force)
    parser.add_argument("--contact_margin", type=float, default=defaults.contact_margin)
    parser.add_argument("--obstacle_inflation", type=float, default=defaults.obstacle_inflation)
    parser.add_argument("--map_cell_size", type=float, default=defaults.map_cell_size)
    parser.add_argument("--mapping_grid_scale", type=int, default=defaults.mapping_grid_scale)
    parser.add_argument("--random_init_pose", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--terminate_on_collision", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mapping_ray_stride", type=int, default=defaults.mapping_ray_stride)
    parser.add_argument("--mapping_update_interval", type=int, default=defaults.mapping_update_interval)
    parser.add_argument("--mapping_window_update_interval", type=int, default=defaults.mapping_window_update_interval)
    parser.add_argument("--exploration_reward_scale", type=float, default=defaults.exploration_reward_scale)
    parser.add_argument("--map_completion_threshold", type=float, default=defaults.map_completion_threshold)
    parser.add_argument("--map_done_reward", type=float, default=defaults.map_done_reward)
    parser.add_argument("--no_progress_penalty", type=float, default=defaults.no_progress_penalty)
    parser.add_argument(
        "--known_obstacle_clearance_threshold",
        type=float,
        default=defaults.known_obstacle_clearance_threshold,
    )
    parser.add_argument(
        "--known_obstacle_clearance_penalty_scale",
        type=float,
        default=defaults.known_obstacle_clearance_penalty_scale,
    )
    parser.add_argument(
        "--known_obstacle_clearance_improvement_reward_scale",
        type=float,
        default=defaults.known_obstacle_clearance_improvement_reward_scale,
    )
    parser.add_argument(
        "--known_obstacle_clearance_improvement_clip",
        type=float,
        default=defaults.known_obstacle_clearance_improvement_clip,
    )
    parser.add_argument("--collision_penalty", type=float, default=defaults.collision_penalty)
    parser.add_argument(
        "--use_rescue",
        action=argparse.BooleanOptionalAction,
        default=defaults.use_rescue,
    )
    parser.add_argument(
        "--rescue_map_flags",
        type=str,
        nargs="*",
        default=None,
        help=(
            "Per-train-map rescue enable flags, aligned with --train_maps order. "
            "Example: --rescue_map_flags False True True"
        ),
    )
    parser.add_argument("--rescue_window_steps", type=int, default=defaults.rescue_window_steps)
    parser.add_argument(
        "--rescue_completion_gain_threshold",
        type=float,
        default=defaults.rescue_completion_gain_threshold,
    )
    parser.add_argument("--rescue_timeout_steps", type=int, default=defaults.rescue_timeout_steps)
    parser.add_argument(
        "--rescue_replan_interval_steps",
        type=int,
        default=defaults.rescue_replan_interval_steps,
    )
    parser.add_argument("--rescue_cooldown_steps", type=int, default=defaults.rescue_cooldown_steps)
    parser.add_argument(
        "--rescue_min_component_cells",
        type=int,
        default=defaults.rescue_min_component_cells,
    )
    parser.add_argument(
        "--rescue_distance_weight",
        type=float,
        default=defaults.rescue_distance_weight,
    )
    parser.add_argument(
        "--rescue_boundary_weight",
        type=float,
        default=defaults.rescue_boundary_weight,
    )
    parser.add_argument(
        "--rescue_size_weight",
        type=float,
        default=defaults.rescue_size_weight,
    )
    parser.add_argument("--rescue_bc_weight", type=float, default=defaults.rescue_bc_weight)
    parser.add_argument(
        "--rescue_bc_weight_final",
        type=float,
        default=defaults.rescue_bc_weight_final,
    )
    parser.add_argument(
        "--rescue_bc_anneal_updates",
        type=int,
        default=defaults.rescue_bc_anneal_updates,
    )
    parser.add_argument(
        "--rescue_buffer_capacity",
        type=int,
        default=defaults.rescue_buffer_capacity,
    )
    return parser


def parse_stage_args() -> argparse.Namespace:
    return build_stage_parser().parse_args()


class StageLogger:
    def __init__(self, run_dir: Path, args: argparse.Namespace, config_payload: dict):
        self.run_dir = run_dir
        self.args = args
        self.metrics_csv = self.run_dir / "metrics.csv"
        self.tensorboard_writer = None
        self.wandb_run = None

        if args.use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                tensorboard_dir = self.run_dir / args.tensorboard_subdir
                tensorboard_dir.mkdir(parents=True, exist_ok=True)
                self.tensorboard_writer = SummaryWriter(log_dir=str(tensorboard_dir))
            except Exception:
                self.tensorboard_writer = None

        if args.use_wandb and args.wandb_mode != "disabled":
            try:
                import wandb

                tags = [tag.strip() for tag in args.wandb_tags.split(",") if tag.strip()]
                self.wandb_run = wandb.init(
                    project=args.wandb_project,
                    entity=args.wandb_entity or None,
                    name=self.run_dir.name,
                    dir=str(self.run_dir),
                    config=config_payload,
                    mode=args.wandb_mode,
                    tags=tags or None,
                )
            except Exception:
                self.wandb_run = None

    def log(self, row: dict, step: int):
        base.append_csv_row(self.metrics_csv, row)
        if self.tensorboard_writer is not None:
            for key, value in row.items():
                if isinstance(value, bool):
                    value = float(int(value))
                if isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(float(value)):
                    self.tensorboard_writer.add_scalar(key, float(value), step)
        if self.wandb_run is not None:
            payload = dict(row)
            payload["step"] = step
            self.wandb_run.log(payload, step=step)

    def update_summary(self, payload: dict):
        if self.wandb_run is None:
            return
        for key, value in payload.items():
            self.wandb_run.summary[key] = value

    def close(self):
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.flush()
            self.tensorboard_writer.close()
        if self.wandb_run is not None:
            self.wandb_run.finish()


class StageTrainer:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        if args.eval_interval_updates <= 0:
            raise ValueError("--eval_interval_updates must be positive")

        self.device = torch.device(args.device)
        self.rng = np.random.default_rng(args.seed)
        self.global_update = 0
        self.frames = 0
        self.best_score = -float("inf")
        self.best_update = 0
        self.stop_reason = ""
        self.elapsed_before_resume = 0.0
        self.last_eval_update = 0
        self.run_start_time: float | None = None

        self.train_map_files = _resolve_stage_map_files(args.train_maps, args.map_dir)
        eval_map_args = args.eval_maps if args.eval_maps else list(args.train_maps)
        self.eval_map_files = _resolve_stage_map_files(list(eval_map_args), args.map_dir)
        self.map_key_lookup = _assign_map_keys(self.train_map_files + self.eval_map_files)
        self.map_file_by_key = {
            map_key: map_file
            for map_file, map_key in self.map_key_lookup.items()
        }
        self.train_map_keys = [self.map_key_lookup[map_file] for map_file in self.train_map_files]
        self.eval_map_keys = [self.map_key_lookup[map_file] for map_file in self.eval_map_files]
        self.latest_stage_map_file = self.train_map_files[-1]
        if self.latest_stage_map_file not in self.eval_map_files:
            raise ValueError("--eval_maps must include the newest stage train map")
        self.latest_stage_map_key = self.map_key_lookup[self.latest_stage_map_file]
        self.train_map_rescue_enabled_by_file = _resolve_rescue_map_flags(
            train_map_files=self.train_map_files,
            use_rescue=bool(self.args.use_rescue),
            raw_flags=self.args.rescue_map_flags,
        )
        self.train_map_env_counts_by_file = _build_stage_map_env_counts(
            map_files=self.train_map_files,
            newest_map_num_envs=int(self.args.num_envs_per_map),
            env_count_decay=float(self.args.env_count_decay),
            min_num_envs_per_map=int(self.args.min_num_envs_per_map),
        )
        self.train_map_env_count_items = [
            {
                "map_file": map_file,
                "map_key": self.map_key_lookup[map_file],
                "train_env_count": int(self.train_map_env_counts_by_file[map_file]),
                "rescue_enabled": bool(self.train_map_rescue_enabled_by_file[map_file]),
            }
            for map_file in self.train_map_files
        ]

        self.train_env_map_files = [
            map_file
            for map_file in self.train_map_files
            for _ in range(int(self.train_map_env_counts_by_file[map_file]))
        ]
        self.train_env_map_keys = [
            self.map_key_lookup[map_file]
            for map_file in self.train_map_files
            for _ in range(int(self.train_map_env_counts_by_file[map_file]))
        ]
        self.train_env_rescue_flags = np.asarray(
            [
                bool(self.train_map_rescue_enabled_by_file[map_file])
                for map_file in self.train_map_files
                for _ in range(int(self.train_map_env_counts_by_file[map_file]))
            ],
            dtype=bool,
        )
        self.total_train_env_count = len(self.train_env_map_files)
        self.per_map_train_env_count = {
            self.map_key_lookup[map_file]: int(self.train_map_env_counts_by_file[map_file])
            for map_file in self.train_map_files
        }
        self.per_map_env_indices = {
            map_key: np.flatnonzero(
                np.asarray(self.train_env_map_keys, dtype=object) == map_key
            )
            for map_key in self.train_map_keys
        }

        self.cfg = _base_cfg_from_args(args, num_envs=self.total_train_env_count)
        self.model, self.actor_network, self.policy, self.loss_module, self.optimizer = base.build_modules(
            self.cfg,
            self.device,
        )

        self.run_dir = self._prepare_run_dir()
        self.model_dir = self.run_dir / "model"
        self.model_dir.mkdir(parents=True, exist_ok=True)

        config_payload = dict(vars(args))
        config_payload["resolved_train_maps"] = self.train_map_files
        config_payload["resolved_eval_maps"] = self.eval_map_files
        config_payload["map_keys"] = self.map_key_lookup
        config_payload["latest_stage_map_file"] = self.latest_stage_map_file
        config_payload["latest_stage_map_key"] = self.latest_stage_map_key
        config_payload["stage_eval_metric_kind"] = STAGE_EVAL_METRIC_KIND
        config_payload["resolved_train_map_env_counts"] = self.train_map_env_count_items
        config_payload["resolved_train_map_rescue_flags"] = {
            map_file: bool(flag)
            for map_file, flag in self.train_map_rescue_enabled_by_file.items()
        }
        config_payload["total_train_env_count"] = int(self.total_train_env_count)
        self.logger = StageLogger(self.run_dir, args, config_payload)

        self.stage_eval_history: Deque[float] = deque(
            maxlen=max(1, int(args.stage_eval_window))
        )
        self.global_episode_history = _make_episode_history()
        self.global_episode_total = 0
        self.per_map_episode_histories = {
            map_key: _make_episode_history() for map_key in self.train_map_keys
        }
        self.per_map_episode_totals = {map_key: 0 for map_key in self.train_map_keys}
        self.per_map_best_eval = {
            map_key: {"completion": 0.0, "success_rate": 0.0}
            for map_key in self.train_map_keys
        }

        self.train_env = None
        self.current_obs = None
        self.schedules = None
        self.episode_tracker = None
        self.rescue_manager = None

        self._restore_or_initialize()
        self._rebuild_train_env()
        (self.run_dir / "config.json").write_text(
            json.dumps(config_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (self.run_dir / "selected_maps.json").write_text(
            json.dumps(
                {
                    "train_maps": self.train_map_files,
                    "eval_maps": self.eval_map_files,
                    "map_keys": self.map_key_lookup,
                    "train_map_env_counts": self.train_map_env_counts_by_file,
                    "train_map_items": self.train_map_env_count_items,
                    "train_map_rescue_flags": self.train_map_rescue_enabled_by_file,
                    "total_train_env_count": int(self.total_train_env_count),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def _prepare_run_dir(self) -> Path:
        resume_checkpoint = str(self.args.resume_checkpoint).strip()
        if resume_checkpoint:
            resume_path = Path(resume_checkpoint).resolve()
            return resume_path.parent.parent if resume_path.parent.name == "model" else resume_path.parent

        stage_token = re.sub(r"[^0-9A-Za-z._-]+", "_", self.args.stage_name).strip("._-")
        if not stage_token:
            stage_token = "stage"
        run_dir = Path(self.args.output_root).resolve() / f"{stage_token}__{time.strftime('%Y-%m-%d_%H-%M-%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _restore_or_initialize(self):
        resume_checkpoint = str(self.args.resume_checkpoint).strip()
        init_checkpoint = str(self.args.init_checkpoint).strip()
        if resume_checkpoint:
            state = base.load_checkpoint(Path(resume_checkpoint).resolve(), self.model, self.optimizer)
            saved_train_maps = [str(Path(item).resolve()) for item in state.get("train_maps", [])]
            saved_eval_maps = [str(Path(item).resolve()) for item in state.get("eval_maps", [])]
            if saved_train_maps and saved_train_maps != self.train_map_files:
                raise ValueError("resume checkpoint train_maps do not match current --train_maps")
            if saved_eval_maps and saved_eval_maps != self.eval_map_files:
                raise ValueError("resume checkpoint eval_maps do not match current --eval_maps")
            saved_train_map_env_counts = {
                str(Path(map_file).resolve()): int(env_count)
                for map_file, env_count in state.get("train_map_env_counts", {}).items()
            }
            if (
                saved_train_map_env_counts
                and saved_train_map_env_counts != self.train_map_env_counts_by_file
            ):
                raise ValueError(
                    "resume checkpoint train_map_env_counts do not match current "
                    "--num_envs_per_map/--env_count_decay/--min_num_envs_per_map"
                )

            self.global_update = int(state.get("global_update", 0))
            self.frames = int(state.get("frames", 0))
            self.stop_reason = str(state.get("stop_reason", ""))
            self.elapsed_before_resume = float(state.get("elapsed_sec", 0.0))
            self.last_eval_update = int(state.get("last_eval_update", 0))
            saved_metric_kind = str(state.get("stage_eval_metric_kind", ""))

            if saved_metric_kind == STAGE_EVAL_METRIC_KIND:
                self.best_score = float(state.get("best_score", -float("inf")))
                self.best_update = int(state.get("best_update", 0))
            else:
                self.best_score = -float("inf")
                self.best_update = 0

            self.stage_eval_history.clear()
            if saved_metric_kind == STAGE_EVAL_METRIC_KIND:
                for value in state.get("stage_eval_history", []):
                    self.stage_eval_history.append(float(value))

            self.global_episode_history = _restore_episode_history(
                state.get("global_episode_history", None)
            )
            self.global_episode_total = int(state.get("global_episode_total", 0))

            saved_histories = state.get("per_map_episode_histories", {})
            for map_key in self.train_map_keys:
                self.per_map_episode_histories[map_key] = _restore_episode_history(
                    saved_histories.get(map_key, None)
                )

            saved_totals = state.get("per_map_episode_totals", {})
            for map_key in self.train_map_keys:
                self.per_map_episode_totals[map_key] = int(saved_totals.get(map_key, 0))

            saved_best_eval = state.get("per_map_best_eval", {})
            for map_key in self.train_map_keys:
                current_payload = saved_best_eval.get(map_key, {})
                self.per_map_best_eval[map_key] = {
                    "completion": float(current_payload.get("completion", 0.0)),
                    "success_rate": float(current_payload.get("success_rate", 0.0)),
                }
        elif init_checkpoint:
            base.load_policy_init_checkpoint(Path(init_checkpoint).resolve(), self.model)

    def _rebuild_train_env(self):
        if self.train_env is not None:
            base.close_env(self.train_env)
            self.train_env = None

        self.train_env = base.make_multi_map_env(
            map_files=self.train_env_map_files,
            cfg=self.cfg,
            device=str(self.device),
            num_envs=self.total_train_env_count,
            seed=self.args.seed + self.global_update,
        )
        self.current_obs = base.extract_agent_obs(self.train_env.reset())
        self.schedules = base.reset_episode_schedules(
            num_envs=self.total_train_env_count,
            max_steps=self.args.max_steps,
            rng=self.rng,
            intent_enabled=False,
        )
        self.episode_tracker = {
            "map_keys": list(self.train_env_map_keys),
            "map_indices": self.per_map_env_indices,
            "returns": np.zeros(self.total_train_env_count, dtype=np.float32),
            "lengths": np.zeros(self.total_train_env_count, dtype=np.int32),
        }
        self.rescue_manager = (
            base.FrontierRescueManager(
                num_envs=self.total_train_env_count,
                enabled_env_mask=self.train_env_rescue_flags,
                window_steps=self.cfg.rescue_window_steps,
                completion_gain_threshold=self.cfg.rescue_completion_gain_threshold,
                timeout_steps=self.cfg.rescue_timeout_steps,
                replan_interval_steps=self.cfg.rescue_replan_interval_steps,
                cooldown_steps=self.cfg.rescue_cooldown_steps,
                min_component_cells=self.cfg.rescue_min_component_cells,
                distance_weight=self.cfg.rescue_distance_weight,
                boundary_weight=self.cfg.rescue_boundary_weight,
                size_weight=self.cfg.rescue_size_weight,
                buffer_capacity=self.cfg.rescue_buffer_capacity,
            )
            if self.cfg.use_rescue
            else None
        )

    def _current_elapsed_sec(self) -> float:
        if self.run_start_time is None:
            return float(self.elapsed_before_resume)
        return float(self.elapsed_before_resume + (time.time() - self.run_start_time))

    def _current_window_completion_mean(self) -> float:
        if len(self.stage_eval_history) == 0:
            return 0.0
        return float(np.mean(list(self.stage_eval_history)))

    def _stage_mastered(self) -> bool:
        if len(self.stage_eval_history) < max(1, self.args.stage_eval_window):
            return False
        return self._current_window_completion_mean() >= float(self.args.stage_completion_threshold)

    def _current_hparams(self) -> dict[str, float]:
        return {
            "learning_rate": base.compute_learning_rate(self.cfg, self.global_update),
            "entropy_coef": base.compute_entropy_coef(self.cfg, self.global_update),
            "ppo_clip": base.compute_ppo_clip(self.cfg, self.global_update),
            "rescue_bc_weight": (
                base.compute_rescue_bc_weight(self.cfg, self.global_update)
                if self.cfg.use_rescue
                else 0.0
            ),
            "value_coef": float(self.cfg.value_coef),
            "max_grad_norm": float(self.cfg.max_grad_norm),
            "effective_batch_size": float(self.total_train_env_count * self.args.rollout_length),
        }

    def _apply_current_hparams(self) -> dict[str, float]:
        hparams = self._current_hparams()
        base.set_optimizer_learning_rate(self.optimizer, hparams["learning_rate"])
        base.set_loss_entropy_coef(self.loss_module, hparams["entropy_coef"])
        base.set_loss_clip_epsilon(self.loss_module, hparams["ppo_clip"])
        return hparams

    def _append_completed_episodes(self, records: list[dict]):
        if not records:
            return
        for record in records:
            self.global_episode_history["return"].append(float(record["return"]))
            self.global_episode_history["length"].append(float(record["length"]))
            self.global_episode_history["success"].append(float(record["success"]))
            self.global_episode_history["collision"].append(float(record["collision"]))
            self.global_episode_history["final_completion"].append(
                float(record["final_completion"])
            )
            self.global_episode_total += 1

            map_key = str(record["map_key"])
            if map_key not in self.per_map_episode_histories:
                continue
            history = self.per_map_episode_histories[map_key]
            history["return"].append(float(record["return"]))
            history["length"].append(float(record["length"]))
            history["success"].append(float(record["success"]))
            history["collision"].append(float(record["collision"]))
            history["final_completion"].append(float(record["final_completion"]))
            self.per_map_episode_totals[map_key] += 1

    def _base_row(
        self,
        hparams: dict[str, float],
        *,
        collect_sec: float,
        update_sec: float,
        eval_sec: float,
        record_type: str,
        stop_reason: str | None = None,
    ) -> dict:
        elapsed_sec = self._current_elapsed_sec()
        fps = self.frames / max(elapsed_sec, 1e-6)
        current_stop_reason = stop_reason if stop_reason is not None else self.stop_reason
        row = {
            "record/type": record_type,
            "time/frames": int(self.frames),
            "time/global_update": int(self.global_update),
            "time/elapsed_sec": float(elapsed_sec),
            "time/fps": float(fps),
            "time/collect_sec": float(collect_sec),
            "time/update_sec": float(update_sec),
            "time/eval_sec": float(eval_sec),
            "stage/name": self.args.stage_name,
            "stage/index": int(self.args.stage_index),
            "stage/selected_map_count": int(len(self.train_map_files)),
            "stage/total_train_env_count": int(self.total_train_env_count),
            "stage/latest_map_key": self.latest_stage_map_key,
            "stage/latest_map_name": Path(self.latest_stage_map_file).name,
            "stage/eval_window": int(self.args.stage_eval_window),
            "stage/completion_threshold": float(self.args.stage_completion_threshold),
            "stage/window_completion_mean": float(self._current_window_completion_mean()),
            "stage/latest_map_window_completion_mean": float(self._current_window_completion_mean()),
            "stage/mastered": bool(self._stage_mastered()),
            "stage/best_completion_mean": float(self.best_score if math.isfinite(self.best_score) else 0.0),
            "stage/best_latest_map_completion": float(self.best_score if math.isfinite(self.best_score) else 0.0),
            "stage/best_update": int(self.best_update),
            "stage/stop_reason": current_stop_reason if current_stop_reason else "running",
            "hparam/learning_rate": float(hparams["learning_rate"]),
            "hparam/entropy_coef": float(hparams["entropy_coef"]),
            "hparam/ppo_clip": float(hparams["ppo_clip"]),
            "hparam/rescue_bc_weight": float(hparams["rescue_bc_weight"]),
            "hparam/value_coef": float(hparams["value_coef"]),
            "hparam/max_grad_norm": float(hparams["max_grad_norm"]),
            "hparam/effective_batch_size": float(hparams["effective_batch_size"]),
            "hparam/base_learning_rate": float(self.args.learning_rate),
            "hparam/final_learning_rate": float(self.args.learning_rate_final),
            "hparam/learning_rate_anneal_updates": int(self.args.learning_rate_anneal_updates),
            "hparam/base_entropy_coef": float(self.args.entropy_coef),
            "hparam/final_entropy_coef": float(self.args.entropy_coef_final),
            "hparam/entropy_anneal_updates": int(self.args.entropy_anneal_updates),
            "hparam/base_ppo_clip": float(self.args.ppo_clip),
            "hparam/final_ppo_clip": float(self.args.ppo_clip_final),
            "hparam/ppo_clip_anneal_updates": int(self.args.ppo_clip_anneal_updates),
            "hparam/base_rescue_bc_weight": float(self.args.rescue_bc_weight),
            "hparam/final_rescue_bc_weight": float(self.args.rescue_bc_weight_final),
            "hparam/rescue_bc_anneal_updates": int(self.args.rescue_bc_anneal_updates),
            "hparam/anchor_kl_coef": 0.0,
            "hparam/final_anchor_kl_coef": 0.0,
            "hparam/anchor_kl_anneal_updates": 0,
            "hparam/gamma": float(self.args.gamma),
            "hparam/gae_lambda": float(self.args.gae_lambda),
            "hparam/rollout_length": int(self.args.rollout_length),
            "hparam/minibatch_size": int(self.args.minibatch_size),
            "hparam/ppo_epochs": int(self.args.ppo_epochs),
            "hparam/num_envs_per_map": int(self.args.num_envs_per_map),
            "hparam/newest_map_num_envs": int(self.args.num_envs_per_map),
            "hparam/env_count_decay": float(self.args.env_count_decay),
            "hparam/min_num_envs_per_map": int(self.args.min_num_envs_per_map),
            "hparam/known_obstacle_clearance_threshold": float(
                self.args.known_obstacle_clearance_threshold
            ),
            "hparam/known_obstacle_clearance_penalty_scale": float(
                self.args.known_obstacle_clearance_penalty_scale
            ),
            "hparam/known_obstacle_clearance_improvement_reward_scale": float(
                self.args.known_obstacle_clearance_improvement_reward_scale
            ),
            "hparam/known_obstacle_clearance_improvement_clip": float(
                self.args.known_obstacle_clearance_improvement_clip
            ),
            "hparam/eval_num_envs": int(self.args.eval_num_envs),
            "hparam/max_steps": int(self.args.max_steps),
            "hparam/use_rescue": bool(self.args.use_rescue),
            "hparam/rescue_window_steps": int(self.args.rescue_window_steps),
            "hparam/rescue_replan_interval_steps": int(self.args.rescue_replan_interval_steps),
            "hparam/rescue_enabled_map_count": int(
                sum(int(flag) for flag in self.train_map_rescue_enabled_by_file.values())
            ),
        }
        for map_key in self.train_map_keys:
            row[f"stage/per_map/{map_key}/train_env_count"] = int(
                self.per_map_train_env_count.get(map_key, 0)
            )
            row[f"stage/per_map/{map_key}/included_in_stage"] = 1.0
            map_file = self.map_file_by_key[map_key]
            row[f"stage/per_map/{map_key}/rescue_enabled"] = float(
                self.train_map_rescue_enabled_by_file.get(map_file, False)
            )
            row[f"stage/per_map/{map_key}/best_eval_completion"] = float(
                self.per_map_best_eval[map_key]["completion"]
            )
            row[f"stage/per_map/{map_key}/best_eval_success_rate"] = float(
                self.per_map_best_eval[map_key]["success_rate"]
            )
        return row

    def _inject_rollout_episode_metrics(self, row: dict, completed_records: list[dict], per_map_rollout: dict):
        row["rollout/episodes_completed_in_update"] = int(len(completed_records))
        row["rollout/episodes_completed_total"] = int(self.global_episode_total)
        global_summary = _episode_history_summary(self.global_episode_history)
        for metric_name, value in global_summary.items():
            row[f"rollout/{metric_name}"] = value

        per_map_completed_counts = {map_key: 0 for map_key in self.train_map_keys}
        for record in completed_records:
            map_key = str(record["map_key"])
            if map_key in per_map_completed_counts:
                per_map_completed_counts[map_key] += 1

        for map_key in self.train_map_keys:
            row[f"rollout/per_map/{map_key}/env_count"] = int(
                self.per_map_train_env_count.get(map_key, 0)
            )
            row[f"rollout/per_map/{map_key}/episodes_completed_in_update"] = int(
                per_map_completed_counts.get(map_key, 0)
            )
            row[f"rollout/per_map/{map_key}/episodes_completed_total"] = int(
                self.per_map_episode_totals.get(map_key, 0)
            )
            rollout_payload = per_map_rollout.get(map_key, {})
            if "reward_step_mean" in rollout_payload:
                row[f"rollout/per_map/{map_key}/reward_step_mean"] = float(
                    rollout_payload["reward_step_mean"]
                )
            if "mapping_completion_mean" in rollout_payload:
                row[f"rollout/per_map/{map_key}/mapping_completion_mean"] = float(
                    rollout_payload["mapping_completion_mean"]
                )
            summary = _episode_history_summary(self.per_map_episode_histories[map_key])
            for metric_name, value in summary.items():
                row[f"rollout/per_map/{map_key}/{metric_name}"] = value

    def _save_checkpoint(self, name: str):
        checkpoint_path = self.model_dir / name
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "action_space": ACTION_SPACE_NAME,
                "stage_name": self.args.stage_name,
                "stage_index": int(self.args.stage_index),
                "train_maps": self.train_map_files,
                "eval_maps": self.eval_map_files,
                "train_map_env_counts": self.train_map_env_counts_by_file,
                "map_keys": self.map_key_lookup,
                "global_update": int(self.global_update),
                "frames": int(self.frames),
                "best_score": float(self.best_score),
                "best_update": int(self.best_update),
                "elapsed_sec": float(self._current_elapsed_sec()),
                "last_eval_update": int(self.last_eval_update),
                "stop_reason": self.stop_reason,
                "stage_eval_metric_kind": STAGE_EVAL_METRIC_KIND,
                "stage_eval_history": list(self.stage_eval_history),
                "global_episode_history": _serialize_episode_history(
                    self.global_episode_history
                ),
                "global_episode_total": int(self.global_episode_total),
                "per_map_episode_histories": {
                    map_key: _serialize_episode_history(history)
                    for map_key, history in self.per_map_episode_histories.items()
                },
                "per_map_episode_totals": dict(self.per_map_episode_totals),
                "per_map_best_eval": dict(self.per_map_best_eval),
                "config": vars(self.args),
            },
            checkpoint_path,
        )
        return checkpoint_path

    def _evaluate(self, hparams: dict[str, float]) -> bool:
        eval_start = time.time()
        eval_results: dict[str, dict] = {}
        all_episode_returns: list[float] = []
        all_episode_lengths: list[float] = []
        all_final_completion: list[float] = []

        for map_file in self.eval_map_files:
            map_key = self.map_key_lookup[map_file]
            result = base.evaluate_policy_on_map(
                actor_network=self.actor_network,
                cfg=self.cfg,
                map_file=map_file,
                device=self.device,
                with_intent=False,
                rng=self.rng,
                eval_desc=f"{self.args.stage_name}:{Path(map_file).name}:u{self.global_update}",
            )
            eval_results[map_key] = result
            all_episode_returns.extend(result.get("_episode_returns", []))
            all_episode_lengths.extend(result.get("_episode_lengths", []))
            all_final_completion.extend(result.get("_final_completion_values", []))
            if map_key in self.per_map_best_eval:
                self.per_map_best_eval[map_key]["completion"] = max(
                    float(self.per_map_best_eval[map_key]["completion"]),
                    float(result["final_map_completion"]),
                )
                self.per_map_best_eval[map_key]["success_rate"] = max(
                    float(self.per_map_best_eval[map_key]["success_rate"]),
                    float(result["success_rate"]),
                )

        completion_values = np.asarray(all_final_completion, dtype=np.float32)
        return_values = np.asarray(all_episode_returns, dtype=np.float32)
        length_values = np.asarray(all_episode_lengths, dtype=np.float32)
        steps_to_success_values = np.asarray(
            [result["mean_steps_to_success"] for result in eval_results.values()],
            dtype=np.float32,
        )
        finite_steps_to_success = steps_to_success_values[
            np.isfinite(steps_to_success_values)
        ]

        mean_completion = float(np.mean(completion_values)) if completion_values.size > 0 else 0.0
        latest_map_completion = float(
            eval_results[self.latest_stage_map_key]["final_map_completion"]
        )
        self.stage_eval_history.append(latest_map_completion)
        self.last_eval_update = int(self.global_update)
        stage_mastered = self._stage_mastered()
        is_new_best = latest_map_completion >= self.best_score
        if is_new_best:
            self.best_score = latest_map_completion
            self.best_update = int(self.global_update)

        row_stop_reason = self.stop_reason
        if stage_mastered and not row_stop_reason:
            row_stop_reason = "window_completion_reached"

        eval_sec = time.time() - eval_start
        row = self._base_row(
            hparams,
            collect_sec=0.0,
            update_sec=0.0,
            eval_sec=eval_sec,
            record_type="eval",
            stop_reason=row_stop_reason,
        )
        row.update(
            {
                "eval/episodes": int(return_values.size),
                "eval/episode_return_mean": float(np.mean(return_values)) if return_values.size > 0 else 0.0,
                "eval/episode_return_median": float(np.median(return_values)) if return_values.size > 0 else 0.0,
                "eval/episode_return_std": float(np.std(return_values)) if return_values.size > 0 else 0.0,
                "eval/episode_length_mean": float(np.mean(length_values)) if length_values.size > 0 else 0.0,
                "eval/episode_length_median": float(np.median(length_values)) if length_values.size > 0 else 0.0,
                "eval/episode_length_std": float(np.std(length_values)) if length_values.size > 0 else 0.0,
                "eval/success_rate": float(
                    np.mean([result["success_rate"] for result in eval_results.values()])
                ) if eval_results else 0.0,
                "eval/final_completion_mean": mean_completion,
                "eval/final_completion_median": float(np.median(completion_values)) if completion_values.size > 0 else 0.0,
                "eval/latest_map_completion": latest_map_completion,
                "eval/collision_rate": float(
                    np.mean([result["collision_rate"] for result in eval_results.values()])
                ) if eval_results else 0.0,
                "eval/mean_steps_to_success": float(np.mean(finite_steps_to_success))
                if finite_steps_to_success.size > 0
                else math.nan,
                "stage/new_best": bool(is_new_best),
            }
        )
        for map_file in self.eval_map_files:
            map_key = self.map_key_lookup[map_file]
            result = eval_results[map_key]
            row[f"eval/per_map/{map_key}/episodes"] = int(result["episodes"])
            row[f"eval/per_map/{map_key}/episode_return_mean"] = float(result["episode_return_mean"])
            row[f"eval/per_map/{map_key}/episode_length_mean"] = float(result["episode_length_mean"])
            row[f"eval/per_map/{map_key}/success_rate"] = float(result["success_rate"])
            row[f"eval/per_map/{map_key}/final_completion_mean"] = float(result["final_map_completion"])
            row[f"eval/per_map/{map_key}/collision_rate"] = float(result["collision_rate"])
            row[f"eval/per_map/{map_key}/mean_steps_to_success"] = float(result["mean_steps_to_success"])

        self.logger.log(row, step=self.frames)
        if is_new_best:
            self._save_checkpoint("stage_best.pt")
        self._save_checkpoint("stage_latest.pt")

        return stage_mastered

    def _log_stage_end(self, hparams: dict[str, float]):
        row = self._base_row(
            hparams,
            collect_sec=0.0,
            update_sec=0.0,
            eval_sec=0.0,
            record_type="stage_end",
        )
        row.update(
            {
                "stage/final_update": int(self.global_update),
                "stage/final_frames": int(self.frames),
                "stage/final_elapsed_sec": float(self._current_elapsed_sec()),
            }
        )
        self.logger.log(row, step=self.frames)

    def _save_summary(self):
        summary = {
            "stage_name": self.args.stage_name,
            "stage_index": int(self.args.stage_index),
            "train_maps": self.train_map_files,
            "eval_maps": self.eval_map_files,
            "latest_stage_map_file": self.latest_stage_map_file,
            "latest_stage_map_key": self.latest_stage_map_key,
            "run_dir": str(self.run_dir),
            "best_checkpoint_path": str((self.model_dir / "stage_best.pt").resolve()),
            "best_eval_completion_mean": float(self.best_score if math.isfinite(self.best_score) else 0.0),
            "best_latest_map_completion": float(self.best_score if math.isfinite(self.best_score) else 0.0),
            "best_update": int(self.best_update),
            "stop_reason": self.stop_reason,
            "stopped_at_update": int(self.global_update),
            "elapsed_sec": float(self._current_elapsed_sec()),
        }
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self.logger.update_summary(summary)

    def run(self):
        torch.manual_seed(self.args.seed)
        np.random.seed(self.args.seed)
        self.run_start_time = time.time()
        current_hparams = self._apply_current_hparams()
        progress = base.create_progress(
            total=self.args.max_total_updates if self.args.max_total_updates > 0 else None,
            desc=self.args.stage_name,
            initial=self.global_update,
            enabled=not self.args.disable_tqdm,
            unit="update",
        )
        try:
            while True:
                if self.args.max_total_updates > 0 and self.global_update >= self.args.max_total_updates:
                    self.stop_reason = "max_total_updates"
                    break

                self.global_update += 1
                current_hparams = self._apply_current_hparams()

                collect_start = time.time()
                batch, self.current_obs, rollout_metrics = base.collect_rollout(
                    env=self.train_env,
                    current_obs=self.current_obs,
                    policy=self.policy,
                    cfg=self.cfg,
                    device=self.device,
                    rng=self.rng,
                    schedules=self.schedules,
                    intent_enabled=False,
                    episode_tracker=self.episode_tracker,
                    rescue_manager=self.rescue_manager,
                )
                collect_sec = time.time() - collect_start

                completed_records = list(rollout_metrics.pop("_completed_episodes", []))
                per_map_rollout = dict(rollout_metrics.pop("_per_map_rollout", {}))
                self._append_completed_episodes(completed_records)

                update_start = time.time()
                update_metrics = base.ppo_update(
                    batch=batch,
                    model=self.model,
                    loss_module=self.loss_module,
                    optimizer=self.optimizer,
                    cfg=self.cfg,
                    device=self.device,
                    rescue_manager=self.rescue_manager,
                    global_update=self.global_update,
                )
                update_sec = time.time() - update_start

                self.frames += int(self.total_train_env_count * self.args.rollout_length)

                row = self._base_row(
                    current_hparams,
                    collect_sec=collect_sec,
                    update_sec=update_sec,
                    eval_sec=0.0,
                    record_type="train",
                )
                action_fraction_metrics = {
                    f"rollout/action/{action_name}_frac": float(
                        rollout_metrics.get(f"action_fraction_{action_name}", 0.0)
                    )
                    for action_name in iter_action_names()
                }
                row.update(
                    {
                        "rollout/reward_step_mean": float(rollout_metrics.get("mean_rollout_reward", 0.0)),
                        "rollout/reward/global_progress_mean": float(rollout_metrics.get("mean_reward_global_progress", 0.0)),
                        "rollout/reward/map_done_mean": float(rollout_metrics.get("mean_reward_map_done", 0.0)),
                        "rollout/reward/idle_mean": float(rollout_metrics.get("mean_reward_idle", 0.0)),
                        "rollout/reward/clearance_mean": float(rollout_metrics.get("mean_reward_clearance", 0.0)),
                        "rollout/reward/clearance_penalty_mean": float(rollout_metrics.get("mean_reward_clearance_penalty", 0.0)),
                        "rollout/reward/clearance_improvement_mean": float(rollout_metrics.get("mean_reward_clearance_improvement", 0.0)),
                        "rollout/reward/intervention_mean": float(rollout_metrics.get("mean_reward_intervention", 0.0)),
                        "rollout/reward/collision_mean": float(rollout_metrics.get("mean_reward_collision", 0.0)),
                        "rollout/mapping_completion_mean": float(rollout_metrics.get("mean_mapping_completion", 0.0)),
                        "rollout/nearest_obstacle_distance_mean": float(rollout_metrics.get("mean_nearest_obstacle_distance", 0.0)),
                        "rollout/known_obstacle_distance_mean": float(rollout_metrics.get("mean_known_obstacle_distance", 0.0)),
                        "rollout/collision_flag_rate": float(rollout_metrics.get("mean_collision_flag", 0.0)),
                        "rollout/intervention_flag_rate": float(rollout_metrics.get("mean_intervention_flag", 0.0)),
                        "rollout/rescue/trigger_count": int(rollout_metrics.get("rescue_trigger_count", 0)),
                        "rollout/rescue/override_count": int(rollout_metrics.get("rescue_override_count", 0)),
                        "rollout/rescue/frontier_updated_count": int(rollout_metrics.get("rescue_frontier_updated_count", 0)),
                        "rollout/rescue/active_rate": float(rollout_metrics.get("rescue_active_rate", 0.0)),
                        "rollout/rescue/buffer_size": int(rollout_metrics.get("rescue_buffer_size", 0)),
                        "rollout/policy/entropy_mean": float(rollout_metrics.get("mean_policy_entropy", 0.0)),
                        "rollout/policy/max_prob_mean": float(rollout_metrics.get("mean_policy_max_prob", 0.0)),
                        "rollout/action/linear_mean": float(rollout_metrics.get("mean_action_linear", 0.0)),
                        "rollout/action/angular_mean": float(rollout_metrics.get("mean_action_angular", 0.0)),
                        "rollout/action/abs_linear_mean": float(rollout_metrics.get("mean_abs_action_linear", 0.0)),
                        "rollout/action/abs_angular_mean": float(rollout_metrics.get("mean_abs_action_angular", 0.0)),
                        "train/loss/policy": float(update_metrics.get("loss_objective", 0.0)),
                        "train/loss/value": float(update_metrics.get("loss_critic", 0.0)),
                        "train/loss/entropy": float(update_metrics.get("loss_entropy", 0.0)),
                        "train/loss/bc": float(update_metrics.get("loss_rescue_bc", 0.0)),
                        "train/loss/total": float(update_metrics.get("loss_total", 0.0)),
                        "train/loss/anchor_kl": 0.0,
                        "train/policy/approx_kl": float(update_metrics.get("approx_kl", 0.0)),
                        "train/policy/anchor_kl_mean": 0.0,
                        "train/policy/clip_fraction": float(update_metrics.get("clip_fraction", 0.0)),
                        "train/policy/entropy_mean": float(update_metrics.get("entropy_mean", 0.0)),
                        "train/policy/ess": float(update_metrics.get("ess", 0.0)),
                        "train/policy/ratio_mean": float(update_metrics.get("ratio_mean", 0.0)),
                        "train/policy/ratio_std": float(update_metrics.get("ratio_std", 0.0)),
                        "train/value/explained_variance": float(update_metrics.get("explained_variance", 0.0)),
                        "train/value/value_clip_fraction": float(update_metrics.get("value_clip_fraction", 0.0)),
                        "train/value/pred_mean": float(update_metrics.get("value_pred_mean", 0.0)),
                        "train/value/target_mean": float(update_metrics.get("value_target_mean", 0.0)),
                        "train/advantage/mean": float(update_metrics.get("advantage_mean", 0.0)),
                        "train/advantage/std": float(update_metrics.get("advantage_std", 0.0)),
                        "train/return/mean": float(update_metrics.get("return_mean", 0.0)),
                        "train/return/std": float(update_metrics.get("return_std", 0.0)),
                        "train/grad/global_norm": float(update_metrics.get("grad_norm", 0.0)),
                        "train/rescue/bc_weight": float(update_metrics.get("rescue_bc_weight", 0.0)),
                        "train/rescue/buffer_size": int(update_metrics.get("rescue_buffer_size", 0)),
                        "train/update/ppo_samples": int(update_metrics.get("ppo_samples", 0)),
                        "train/update/intervention_samples": int(update_metrics.get("intervention_samples", 0)),
                        "train/update/applied_minibatches": int(update_metrics.get("applied_minibatches", 0)),
                        "train/update/expected_minibatches": int(update_metrics.get("expected_minibatches", 0)),
                        "train/update/skipped": bool(int(update_metrics.get("update_skipped", 0))),
                        **action_fraction_metrics,
                    }
                )
                self._inject_rollout_episode_metrics(row, completed_records, per_map_rollout)
                self.logger.log(row, step=self.frames)

                if self.args.checkpoint_every_updates > 0 and self.global_update % self.args.checkpoint_every_updates == 0:
                    self._save_checkpoint(f"stage_u{self.global_update}.pt")

                if self.global_update % self.args.eval_interval_updates == 0:
                    if self._evaluate(current_hparams):
                        self.stop_reason = "window_completion_reached"
                        break

                progress.update(1)

            if self.last_eval_update != self.global_update:
                self._evaluate(current_hparams)
            self._log_stage_end(current_hparams)
        finally:
            progress.close()
            if self.train_env is not None:
                base.close_env(self.train_env)
                self.train_env = None
            self.rescue_manager = None
            self._save_summary()
            self.logger.close()


def run_stage_training(args: argparse.Namespace):
    trainer = StageTrainer(args)
    trainer.run()
