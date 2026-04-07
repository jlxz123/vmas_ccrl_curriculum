from __future__ import annotations

"""策略可视化回放脚本。

加载训练好的 checkpoint，在 AutoExplore 环境中回放策略表现，
并显示动作、奖励、建图完成度等调试信息。
"""

import argparse
import csv
import json
import math
import time
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from discrete_action_space import action_id_to_name
import train_torchrl_region_explorer as base
from auto_explore_scenario import (
    AutoExplore,
    N_TEXT_LINES_INTERACTIVE,
    RealtimeMappingWindow,
    _pump_window_events,
)
from vmas.make_env import make_env
from vmas.simulator.environment.gym import GymWrapper
from vmas.simulator.utils import save_video


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RUN_ROOT = SCRIPT_DIR / "runs_autonomy"
DEFAULT_PHASE_NAME = "auto_explore"
RESCUE_DEBUG_TEXT_LINES = N_TEXT_LINES_INTERACTIVE + 2


def _split_dataset_dir_argument(dataset_dir_arg: str) -> list[str]:
    """把 BC 配置里的多个数据集目录拆开。"""
    raw_value = str(dataset_dir_arg).replace("\r", "\n")
    parts: list[str] = []
    for line in raw_value.split("\n"):
        for fragment in line.split(";"):
            cleaned = fragment.strip()
            if cleaned:
                parts.append(cleaned)
    return parts


def _resolve_bc_dataset_dirs_from_config(
    run_dir: Path,
    config_data: dict,
) -> list[Path]:
    """从 BC 运行配置里解析出关联的数据集目录。"""
    dataset_dir_arg = str(config_data.get("dataset_dir", "")).strip()
    if dataset_dir_arg == "":
        return []

    resolved_dirs: list[Path] = []
    seen: set[str] = set()
    for raw_dir in _split_dataset_dir_argument(dataset_dir_arg):
        resolved = _resolve_user_path(raw_dir, base_dir=run_dir)
        if resolved is None:
            continue
        resolved_key = str(resolved.resolve())
        if resolved_key in seen or not resolved.exists():
            continue
        seen.add(resolved_key)
        resolved_dirs.append(resolved.resolve())
    return resolved_dirs


def _merge_dataset_env_configs(dataset_dirs: list[Path]) -> tuple[dict, dict]:
    """从一个或多个 BC 数据集目录里恢复环境配置。

    这些目录下的 `config.json` 是人工采集阶段保存的 `TrainConfig`，
    我们主要从里面取环境超参数。
    如果多个数据集之间有少量差异，这里优先做“尽量可用”的合并：
    - 大多数字段：取第一份；
    - `max_steps`：取最大值，避免回放过早截断；
    - 同时把存在冲突的字段记录下来，打印给用户。
    """
    train_field_names = {field.name for field in fields(base.TrainConfig)}
    merged: dict = {}
    conflicts: dict = {}

    loaded_configs: list[dict] = []
    for dataset_dir in dataset_dirs:
        config_path = dataset_dir / "config.json"
        if not config_path.exists():
            continue
        config_data = json.loads(config_path.read_text(encoding="utf-8"))
        loaded_configs.append(config_data)

    if not loaded_configs:
        return merged, conflicts

    for field_name in train_field_names:
        values = [
            config_data[field_name]
            for config_data in loaded_configs
            if field_name in config_data
        ]
        if not values:
            continue

        first_value = values[0]
        same = all(value == first_value for value in values[1:])
        if same:
            merged[field_name] = first_value
            continue

        conflicts[field_name] = values
        if field_name == "max_steps":
            merged[field_name] = int(max(int(value) for value in values))
        else:
            merged[field_name] = first_value

    return merged, conflicts


def _build_train_config_from_bc_run(run_dir: Path, config_data: dict) -> base.TrainConfig:
    """把 BC 运行目录的配置转成可回放用的 `TrainConfig`。"""
    merged_config = base.default_train_config_dict()
    dataset_dirs = _resolve_bc_dataset_dirs_from_config(run_dir=run_dir, config_data=config_data)
    dataset_env_config, conflicts = _merge_dataset_env_configs(dataset_dirs)
    merged_config.update(dataset_env_config)

    train_field_names = {field.name for field in fields(base.TrainConfig)}
    for key, value in config_data.items():
        if key in train_field_names:
            merged_config[key] = value

    # 当前项目只保留 32x32 控制模型，回放时统一强制使用 32x32 输入。
    merged_config["map_observation_size"] = 32

    merged_config["output_dir"] = str(run_dir)

    if conflicts:
        print(
            json.dumps(
                {
                    "event": "bc_dataset_env_config_conflict",
                    "resolved_by": "first_value_except_max_steps",
                    "conflicts": conflicts,
                },
                ensure_ascii=False,
            )
        )

    return base.train_config_from_dict(merged_config)


def _resolve_user_path(path_str: str | None, base_dir: Path | None = None) -> Path | None:
    """把用户输入路径解析成绝对路径。

    路径解析顺序：
    1. 先按用户原样解释；
    2. 如果是相对路径，再尝试相对脚本目录；
    3. 如果给了 `base_dir`，也会再尝试相对 `base_dir`。
    """
    if path_str is None or str(path_str).strip() == "":
        return None

    raw_path = Path(path_str)
    candidates = [raw_path]
    if not raw_path.is_absolute():
        candidates.append(SCRIPT_DIR / raw_path)
        if base_dir is not None:
            candidates.append(base_dir / raw_path)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[-1].resolve()


def _load_config_from_run_dir(run_dir: Path) -> base.TrainConfig:
    """从运行目录读取配置，并恢复成可回放的 `TrainConfig`。

    兼容两种来源：
    1. PPO / TorchRL 训练目录：`config.json` 本身就是 `TrainConfig`；
    2. BC 训练目录：`config.json` 是 `BCTrainConfig`，需要额外到数据集目录里
       读取采集阶段的环境配置，再拼成可回放的 `TrainConfig`。
    """
    config_path = run_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"运行目录里找不到配置文件：{config_path}")

    config_data = json.loads(config_path.read_text(encoding="utf-8"))
    train_field_names = {field.name for field in fields(base.TrainConfig)}

    # BC 训练目录的 config 里会出现 `dataset_dir` 这类 `TrainConfig` 不认识的字段。
    if "dataset_dir" in config_data:
        return _build_train_config_from_bc_run(run_dir=run_dir, config_data=config_data)

    filtered_config = {
        key: value
        for key, value in config_data.items()
        if key in train_field_names
    }
    filtered_config["output_dir"] = str(run_dir)
    return base.train_config_from_dict(filtered_config)


def _load_raw_config_json(run_dir: Path) -> dict[str, Any]:
    """直接读取运行目录里的原始 config.json。"""
    config_path = run_dir / "config.json"
    if not config_path.exists():
        return {}
    return json.loads(config_path.read_text(encoding="utf-8"))


def _parse_optional_bool(value: Any) -> bool:
    """兼容命令行 / JSON 里可能出现的字符串布尔值。"""
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y", "on"}:
            return True
        if lowered in {"false", "0", "no", "n", "off", ""}:
            return False
    return bool(value)


def _resolve_playback_rescue_enabled(
    *,
    run_dir: Path | None,
    map_file: Path,
    cfg: base.TrainConfig,
    override: bool | None,
) -> bool:
    """决定回放时是否启用训练期同款 rescue。"""
    if override is not None:
        return bool(override)
    if run_dir is None:
        return bool(cfg.use_rescue)

    config_data = _load_raw_config_json(run_dir)
    map_name = map_file.name.lower()

    resolved_flag_map = config_data.get("resolved_train_map_rescue_flags", {})
    if isinstance(resolved_flag_map, dict):
        for raw_path, raw_flag in resolved_flag_map.items():
            if Path(str(raw_path)).name.lower() == map_name:
                return _parse_optional_bool(raw_flag)

    resolved_train_maps = config_data.get("resolved_train_maps", [])
    rescue_map_flags = config_data.get("rescue_map_flags", [])
    if isinstance(resolved_train_maps, list) and isinstance(rescue_map_flags, list):
        for raw_path, raw_flag in zip(resolved_train_maps, rescue_map_flags):
            if Path(str(raw_path)).name.lower() == map_name:
                return _parse_optional_bool(raw_flag)

    return _parse_optional_bool(config_data.get("use_rescue", cfg.use_rescue))


def _find_run_dir_with_config(start_path: Path) -> Path | None:
    """从某个路径开始向上回溯，找到真正的“运行目录”。

    现在你把模型统一放到了 `日期目录/model/` 下面，
    所以 checkpoint 的父目录不一定就是运行目录。
    这个函数会一路向上找，直到找到包含 `config.json` 的那一层。
    """
    current = start_path if start_path.is_dir() else start_path.parent
    while True:
        if (current / "config.json").exists():
            return current
        if current.parent == current:
            break
        current = current.parent
    return None


def _build_checkpoint_candidates(
    run_dir: Path,
    phase_name: str,
    checkpoint_name: str,
) -> list[Path]:
    """生成一组可能的 checkpoint 路径。

    兼容两种目录结构：
    - 旧结构：`日期目录/auto_explore_best.pt`
    - 新结构：`日期目录/model/auto_explore_best.pt`
    """
    model_dir = run_dir / "model"
    candidates: list[Path] = []

    if checkpoint_name == "latest":
        candidates.extend(
            [
                run_dir / f"{phase_name}_latest.pt",
                model_dir / f"{phase_name}_latest.pt",
            ]
        )
    elif checkpoint_name == "best":
        candidates.extend(
            [
                run_dir / f"{phase_name}_best.pt",
                model_dir / f"{phase_name}_best.pt",
            ]
        )
    else:
        candidates.extend(
            [
                run_dir / checkpoint_name,
                model_dir / checkpoint_name,
            ]
        )
    return candidates


def _resolve_checkpoint_in_run_dir(
    run_dir: Path,
    phase_name: str,
    checkpoint_name: str,
) -> Path:
    """在运行目录内解析 checkpoint，兼容根目录和 `model/` 子目录。"""
    candidates = _build_checkpoint_candidates(
        run_dir=run_dir,
        phase_name=phase_name,
        checkpoint_name=checkpoint_name,
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(
        "运行目录里找不到 checkpoint。已尝试这些位置："
        + "；".join(str(candidate) for candidate in candidates)
    )


def _resolve_resume_checkpoint_with_model_dir(
    search_root: Path,
    phase_name: str,
    resume_time: str,
) -> tuple[Path, Path]:
    """按时间片段搜索 checkpoint，兼容新的 `model/` 子目录结构。"""
    if not search_root.exists():
        raise FileNotFoundError(f"Resume 搜索根目录不存在：{search_root}")

    candidate_run_dirs: list[Path] = []
    for run_dir in search_root.iterdir():
        if not run_dir.is_dir():
            continue
        model_dir = run_dir / "model"
        run_matches = resume_time in run_dir.name
        checkpoint_matches = bool(list(run_dir.glob(f"{phase_name}_*{resume_time}*.pt")))
        model_checkpoint_matches = bool(
            list(model_dir.glob(f"{phase_name}_*{resume_time}*.pt"))
        )
        if run_matches or checkpoint_matches or model_checkpoint_matches:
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
    latest_candidates = [
        run_dir / f"{phase_name}_latest.pt",
        run_dir / "model" / f"{phase_name}_latest.pt",
    ]
    for candidate in latest_candidates:
        if candidate.exists():
            return candidate.resolve(), run_dir.resolve()

    archive_candidates = list(run_dir.glob(f"{phase_name}_*.pt"))
    archive_candidates.extend(list((run_dir / "model").glob(f"{phase_name}_*.pt")))
    archive_candidates = [
        path
        for path in archive_candidates
        if path.name not in {f"{phase_name}_best.pt", f"{phase_name}_latest.pt"}
    ]
    if archive_candidates:
        archive_candidates.sort(key=base._checkpoint_update_from_filename)
        return archive_candidates[-1].resolve(), run_dir.resolve()

    best_candidates = [
        run_dir / f"{phase_name}_best.pt",
        run_dir / "model" / f"{phase_name}_best.pt",
    ]
    for candidate in best_candidates:
        if candidate.exists():
            return candidate.resolve(), run_dir.resolve()

    raise FileNotFoundError(
        f"No usable checkpoint for phase={phase_name} found in {run_dir}"
    )


def _resolve_checkpoint_and_run_dir(args) -> tuple[Path, Path | None]:
    """根据命令行参数确定要看的 checkpoint 和所属运行目录。"""
    if args.checkpoint_path:
        checkpoint_path = _resolve_user_path(args.checkpoint_path)
        if checkpoint_path is None or not checkpoint_path.exists():
            raise FileNotFoundError(f"找不到 checkpoint：{args.checkpoint_path}")
        run_dir = _find_run_dir_with_config(checkpoint_path)
        if run_dir is None:
            return checkpoint_path.resolve(), None
        return checkpoint_path.resolve(), run_dir.resolve()

    if args.run_dir:
        run_dir = _resolve_user_path(args.run_dir)
        if run_dir is None or not run_dir.exists():
            raise FileNotFoundError(f"找不到运行目录：{args.run_dir}")
        true_run_dir = _find_run_dir_with_config(run_dir)
        if true_run_dir is None:
            raise FileNotFoundError(
                f"无法从给定目录向上找到带 config.json 的运行目录：{run_dir}"
            )
        checkpoint_path = _resolve_checkpoint_in_run_dir(
            run_dir=true_run_dir,
            phase_name=args.phase_name,
            checkpoint_name=args.checkpoint_name.strip(),
        )
        return checkpoint_path, true_run_dir.resolve()

    if args.resume_time:
        checkpoint_path, run_dir = _resolve_resume_checkpoint_with_model_dir(
            search_root=_resolve_user_path(args.run_root) or DEFAULT_RUN_ROOT,
            phase_name=args.phase_name,
            resume_time=args.resume_time.strip(),
        )
        return checkpoint_path, run_dir

    raise ValueError("请至少提供 `--checkpoint_path`、`--run_dir` 或 `--resume_time` 其中之一。")


def _build_standalone_config(
    args,
    checkpoint_path: Path,
) -> base.TrainConfig:
    """当没有运行目录 / config 时，用默认值加命令行参数构建一份回放配置。"""
    config_data = base.default_train_config_dict()
    config_data["output_dir"] = str(checkpoint_path.parent)
    if args.map_file and str(args.map_file).strip():
        resolved_map = _resolve_user_path(args.map_file, base_dir=SCRIPT_DIR)
        if resolved_map is not None:
            config_data["train_maps"] = str(resolved_map)
            if (
                args.use_ccrl_map_format is None
                and resolved_map.suffix.lower() == ".npy"
            ):
                config_data["use_ccrl_map_format"] = True
    return base.train_config_from_dict(config_data)


def _apply_cli_overrides_to_cfg(
    cfg: base.TrainConfig,
    args,
    *,
    standalone_mode: bool,
    map_file: Path | None = None,
):
    """统一把命令行覆盖项应用到回放配置上。"""
    if args.device.strip():
        cfg.device = args.device.strip()
    if args.seed >= 0:
        cfg.seed = int(args.seed)
    if args.play_max_steps > 0:
        cfg.max_steps = int(args.play_max_steps)
    if args.lidar_range >= 0.0:
        cfg.lidar_range = float(args.lidar_range)
    if args.mapping_lidar_range >= 0.0:
        cfg.mapping_lidar_range = float(args.mapping_lidar_range)
    if args.lidar_range_min >= 0.0:
        cfg.lidar_range_min = float(args.lidar_range_min)
    if args.map_cell_size > 0.0:
        cfg.map_cell_size = float(args.map_cell_size)
    if args.mapping_grid_scale > 0:
        cfg.mapping_grid_scale = int(args.mapping_grid_scale)
    if args.local_map_extent_m > 0.0:
        cfg.local_map_extent_m = float(args.local_map_extent_m)
    if args.n_lidar_rays > 0:
        cfg.n_lidar_rays = int(args.n_lidar_rays)
    if args.linear_speed_max > 0.0:
        cfg.linear_speed_max = float(args.linear_speed_max)
    if args.angular_speed_max > 0.0:
        cfg.angular_speed_max = float(args.angular_speed_max)
    if args.ccrl_fixed_spawn_row > 0:
        cfg.ccrl_fixed_spawn_row = int(args.ccrl_fixed_spawn_row)
    if args.ccrl_fixed_spawn_col > 0:
        cfg.ccrl_fixed_spawn_col = int(args.ccrl_fixed_spawn_col)
    if args.random_init_pose is not None:
        cfg.random_init_pose = bool(args.random_init_pose)
    if args.terminate_on_collision is not None:
        cfg.terminate_on_collision = bool(args.terminate_on_collision)
    if args.rescue_replan_interval_steps > 0:
        cfg.rescue_replan_interval_steps = int(args.rescue_replan_interval_steps)
    if args.use_ccrl_map_format is not None:
        cfg.use_ccrl_map_format = bool(args.use_ccrl_map_format)
    elif standalone_mode and map_file is not None and map_file.suffix.lower() == ".npy":
        cfg.use_ccrl_map_format = True


def _resolve_map_file(
    args,
    cfg: base.TrainConfig,
    checkpoint_state: Dict[str, Any],
) -> Path:
    """确定这次回放要看的地图。"""
    if args.map_file:
        map_file = _resolve_user_path(args.map_file, base_dir=SCRIPT_DIR)
        if map_file is None or not map_file.exists():
            raise FileNotFoundError(f"找不到地图文件：{args.map_file}")
        return map_file

    if args.map_num > 0:
        selected = base.select_numbered_map_files(
            map_files=_resolve_user_path(cfg.train_maps, base_dir=SCRIPT_DIR) or cfg.train_maps,
            start_num=args.map_num,
            end_num=args.map_num,
            map_prefix=cfg.map_prefix,
        )
        if len(selected) == 0:
            raise FileNotFoundError(
                f"在训练地图目录里找不到编号为 {args.map_num} 的地图。"
            )
        return Path(selected[0]).resolve()

    current_map_name = str(checkpoint_state.get("current_map_name", "")).strip()
    train_maps_path = _resolve_user_path(cfg.train_maps, base_dir=SCRIPT_DIR)
    if current_map_name and train_maps_path is not None and train_maps_path.exists():
        candidate = train_maps_path / current_map_name
        if candidate.exists():
            return candidate.resolve()

    selected = base.select_numbered_map_files(
        map_files=train_maps_path or cfg.train_maps,
        start_num=cfg.start_num,
        end_num=cfg.end_num,
        map_prefix=cfg.map_prefix,
    )
    if len(selected) == 0:
        selected = base.normalize_map_files(train_maps_path or cfg.train_maps)
    if len(selected) == 0:
        raise FileNotFoundError(f"训练地图目录下没有可用地图：{cfg.train_maps}")

    map_index = int(checkpoint_state.get("current_map_index", 0))
    map_index = min(max(map_index, 0), len(selected) - 1)
    return Path(selected[map_index]).resolve()


def _scalar(value: Any) -> float:
    """把 tensor / numpy / python 标量统一转成 float。"""
    if isinstance(value, torch.Tensor):
        return float(value.reshape(-1)[0].item())
    if isinstance(value, np.ndarray):
        return float(value.reshape(-1)[0])
    return float(value)


def _safe_float_list(values, expected_dim: int = 2) -> list[float]:
    """把动作或网络输出统一整理成固定长度的浮点列表。"""
    if isinstance(values, torch.Tensor):
        array = values.detach().cpu().numpy().reshape(-1)
    else:
        array = np.asarray(values, dtype=np.float32).reshape(-1)
    result = [float(item) for item in array.tolist()]
    if len(result) < expected_dim:
        result.extend([0.0] * (expected_dim - len(result)))
    return result[:expected_dim]


def _agent_state_snapshot(agent, env_index: int = 0) -> dict[str, float]:
    """读取机器人当前姿态与速度，便于逐步分析。"""
    position = agent.state.pos[env_index]
    rotation = agent.state.rot[env_index]
    velocity = agent.state.vel[env_index]
    angular_velocity = agent.state.ang_vel[env_index]
    return {
        "robot_x": float(position[0].item()),
        "robot_y": float(position[1].item()),
        "robot_theta": float(rotation.reshape(-1)[0].item()),
        "robot_vx": float(velocity[0].item()),
        "robot_vy": float(velocity[1].item()),
        "robot_omega": float(angular_velocity.reshape(-1)[0].item()),
    }


def _obs_from_gym_obs(obs) -> Dict[str, torch.Tensor]:
    """从 `GymWrapper` 返回的观测里提取单机器人观测。

    注意这里和训练阶段有一个关键差别：
    - 训练阶段用的是 VMAS 原生 batched 环境，观测天然带 batch 维；
    - 当前回放脚本为了方便渲染，使用的是 `GymWrapper(num_envs=1)`；
    - 这时单机器人的 `s_map` 形状是 `(C, H, W)`，`s_sensor` 形状是 `(D,)`，
      没有最前面的 batch 维。

    而我们后面的策略前向复用了训练脚手架里的 `obs_to_tensordict()`，
    它要求输入形状必须是：
    - `s_map`: `(B, C, H, W)`
    - `s_sensor`: `(B, D)`

    所以这里需要手动补一个 batch 维，把单环境观测整理成 `B=1` 的形式。
    """
    agent_obs = obs[0]
    s_map = agent_obs["s_map"].detach().clone()
    s_sensor = agent_obs["s_sensor"].detach().clone()
    if s_map.ndim == 3:
        s_map = s_map.unsqueeze(0)
    if s_sensor.ndim == 1:
        s_sensor = s_sensor.unsqueeze(0)
    return {
        "s_map": s_map,
        "s_sensor": s_sensor,
    }


def _compute_policy_action(
    actor_network,
    obs: Dict[str, torch.Tensor],
    device: torch.device,
    stochastic_action: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算策略动作，并返回离散动作编号与 logits，便于调试。

    - `stochastic_action=False`：直接取 logits 最大的动作；
    - `stochastic_action=True`：按离散动作概率分布随机采样。
    """
    td = base.obs_to_tensordict(obs, device)
    with torch.no_grad():
        td = actor_network(td)
        action_logits = td["action_logits"].detach().clone()
        action_ids, _ = base.logits_to_action_ids(
            action_logits,
            stochastic=bool(stochastic_action),
        )
        action = base.action_ids_to_env_actions(action_ids)
    return action, action_ids, action_logits


def _create_playback_env(
    map_file: Path,
    cfg: base.TrainConfig,
    device: str,
    seed: int,
) -> GymWrapper:
    """构建单环境可视化回放环境。"""
    return make_env(
        scenario=base.make_auto_explore_scenario(str(map_file), cfg),
        num_envs=1,
        device=device,
        continuous_actions=True,
        wrapper="gym",
        seed=seed,
        max_steps=cfg.max_steps,
        wrapper_kwargs={"return_numpy": False},
        **base.make_env_kwargs(cfg),
    )


def _create_playback_rescue_manager(
    cfg: base.TrainConfig,
    *,
    enabled: bool,
):
    """为单环境回放构建训练期同款 rescue manager。"""
    if not enabled:
        return None
    return base.FrontierRescueManager(
        num_envs=1,
        enabled_env_mask=np.asarray([True], dtype=bool),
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


def _build_default_step_csv_path(
    checkpoint_path: Path,
    map_file: Path,
    stochastic_action: bool,
) -> Path:
    """生成默认的逐步调试 CSV 路径，并尽量避免覆盖旧文件。

    默认文件名会包含：
    - checkpoint 名；
    - 地图名；
    - 动作模式（deterministic / stochastic）。

    如果同名文件已经存在，则继续追加当前时间戳，避免把之前结果覆盖掉。
    """
    action_mode = "stochastic" if stochastic_action else "deterministic"
    base_path = (
        checkpoint_path.parent
        / f"{checkpoint_path.stem}_{map_file.stem}_{action_mode}_playback_steps.csv"
    )
    if not base_path.exists():
        return base_path

    time_token = time.strftime("%Y%m%d_%H%M%S")
    return (
        checkpoint_path.parent
        / f"{checkpoint_path.stem}_{map_file.stem}_{action_mode}_playback_steps_{time_token}.csv"
    )


class PolicyPlaybackEnv:
    """把训练好的策略接到环境上，像交互脚本一样本地可视化运行。"""

    def __init__(
        self,
        env: GymWrapper,
        actor_network,
        device: torch.device,
        cfg: base.TrainConfig,
        checkpoint_path: Path,
        map_file: Path,
        episodes: int,
        render_interval: int,
        display_info: bool,
        show_mapping_window: bool,
        save_render: bool,
        render_name: str,
        pause_after_done_sec: float,
        save_step_csv: bool,
        step_csv_path: Path | None,
        stochastic_action: bool,
        rescue_manager=None,
    ):
        self.env = env
        self.actor_network = actor_network
        self.device = device
        self.cfg = cfg
        self.checkpoint_path = checkpoint_path
        self.map_file = map_file
        self.episodes = max(1, int(episodes))
        self.render_interval = max(1, int(render_interval))
        self.display_info = bool(display_info)
        self.show_mapping_window = bool(show_mapping_window)
        self.save_render = bool(save_render)
        self.render_name = render_name
        self.pause_after_done_sec = max(0.0, float(pause_after_done_sec))
        self.save_step_csv = bool(save_step_csv)
        self.step_csv_path = step_csv_path
        self.step_csv_file = None
        self.step_csv_writer = None
        self.stochastic_action = bool(stochastic_action)
        self.rescue_manager = rescue_manager
        self.episode_rescue_trigger_count = 0
        self.episode_rescue_override_count = 0
        self.episode_rescue_frontier_updated_count = 0

        self.current_agent_index = 0
        self.n_agents = self.env.unwrapped.n_agents
        self.agents = self.env.unwrapped.agents
        self.mapping_window_update_interval = max(
            1,
            int(
                getattr(
                    self.env.unwrapped.scenario,
                    "mapping_window_update_interval",
                    1,
                )
            ),
        )
        self.frame_list = []
        self.text_lines: list = []
        self.font_size = 15

        # 先渲染一次，确保 viewer 和窗口已创建，这和原手动交互脚本保持一致。
        self.env.render()
        self.text_idx = len(self.env.unwrapped.text_lines)
        self._init_text()
        self._install_rescue_render_hook()

        self.mapping_window = (
            RealtimeMappingWindow(self.env.unwrapped.scenario)
            if self.show_mapping_window
            else None
        )
        if self.mapping_window is not None:
            self.mapping_window.refresh()

        if self.save_step_csv:
            if self.step_csv_path is None:
                raise ValueError("启用了逐步 CSV 记录，但没有提供 `step_csv_path`。")
            self.step_csv_path.parent.mkdir(parents=True, exist_ok=True)
            self.step_csv_file = self.step_csv_path.open(
                "w",
                encoding="utf-8",
                newline="",
            )

    def run(self):
        """连续播放若干个 episode。"""
        for episode_index in range(self.episodes):
            self._run_one_episode(episode_index=episode_index)

    def close(self):
        """关闭 CSV 文件等外部资源。"""
        if self.step_csv_file is not None:
            self.step_csv_file.close()
            self.step_csv_file = None
            self.step_csv_writer = None

    def _run_one_episode(self, episode_index: int):
        """播放一个 episode。"""
        obs = self.env.reset()
        self.env.unwrapped.scenario.clear_control_context()
        self.env.unwrapped.scenario.clear_goal(env_index=0)
        if self.rescue_manager is not None:
            self.rescue_manager.reset_envs(
                self.env.unwrapped,
                torch.ones(1, device=self.device, dtype=torch.bool),
            )
        self.episode_rescue_trigger_count = 0
        self.episode_rescue_override_count = 0
        self.episode_rescue_frontier_updated_count = 0
        if self.mapping_window is not None:
            self.mapping_window.refresh()

        total_reward = 0.0
        step_index = 0
        while True:
            _pump_window_events(self.env.unwrapped.viewer.window)
            current_obs = _obs_from_gym_obs(obs)
            policy_action_tensor, policy_action_id_tensor, action_logits_tensor = _compute_policy_action(
                actor_network=self.actor_network,
                obs=current_obs,
                device=self.device,
                stochastic_action=self.stochastic_action,
            )

            zero_action = torch.zeros_like(policy_action_tensor)
            executed_action_tensor = policy_action_tensor
            executed_action_id_tensor = policy_action_id_tensor
            intervention_mask = torch.zeros(
                policy_action_tensor.shape[0],
                device=self.device,
                dtype=torch.bool,
            )
            rescue_triggered_step = 0
            rescue_frontier_updated_step = 0
            if self.rescue_manager is not None:
                rescue_decision = self.rescue_manager.maybe_override_actions(
                    env=self.env.unwrapped,
                    current_obs=current_obs,
                    policy_action_ids=policy_action_id_tensor,
                )
                executed_action_id_tensor = base.normalize_action_id_tensor(
                    rescue_decision["executed_action_ids"]
                )
                intervention_mask = rescue_decision["intervention_mask"].reshape(-1).to(
                    device=self.device,
                    dtype=torch.bool,
                )
                executed_action_tensor = base.action_ids_to_env_actions(
                    executed_action_id_tensor,
                    dtype=torch.float32,
                )
                rescue_triggered_step = int(rescue_decision["trigger_count"])
                self.episode_rescue_trigger_count += rescue_triggered_step
                self.episode_rescue_override_count += int(intervention_mask.sum().item())
            self.env.unwrapped.scenario.set_control_context(
                policy_action=policy_action_tensor,
                executed_action=executed_action_tensor,
                human_action=zero_action,
                intervention_mask=intervention_mask,
            )

            selected_action = executed_action_tensor[0].detach().cpu().numpy().tolist()
            selected_action_id = int(executed_action_id_tensor[0].item())
            policy_action_id = int(policy_action_id_tensor[0].item())
            obs, rew, done, _ = self.env.step([selected_action])

            current_info = base.extract_agent_info(
                self.env.unwrapped.get_from_scenario(
                    get_observations=False,
                    get_rewards=False,
                    get_infos=True,
                    get_dones=False,
                )[0]
            )
            if self.rescue_manager is not None:
                rescue_step_result = self.rescue_manager.after_step(
                    env=self.env.unwrapped,
                    info=current_info,
                    done_flags=torch.as_tensor(
                        [bool(done)],
                        device=self.device,
                        dtype=torch.bool,
                    ),
                )
                rescue_frontier_updated_step = int(
                    rescue_step_result["frontier_updated_count"]
                )
                self.episode_rescue_frontier_updated_count += rescue_frontier_updated_step
            current_agent = self.agents[self.current_agent_index]
            current_reward = float(rew[self.current_agent_index])
            total_reward += current_reward
            done_flag = bool(done)
            rescue_snapshot = self._rescue_debug_snapshot()

            if self.save_step_csv:
                self._write_step_csv(
                    episode_index=episode_index,
                    step_index=step_index,
                    current_agent=current_agent,
                    selected_action=selected_action,
                    selected_action_id=selected_action_id,
                    policy_action_id=policy_action_id,
                    action_logits_tensor=action_logits_tensor,
                    current_reward=current_reward,
                    total_reward=total_reward,
                    current_info=current_info,
                    done_flag=done_flag,
                    rescue_snapshot=rescue_snapshot,
                    rescue_triggered_step=rescue_triggered_step,
                    rescue_frontier_updated_step=rescue_frontier_updated_step,
                )

            if self.display_info:
                self._update_overlay(
                    episode_index=episode_index,
                    step_index=step_index,
                    selected_action=selected_action,
                    selected_action_id=selected_action_id,
                    policy_action_id=policy_action_id,
                    action_logits_tensor=action_logits_tensor,
                    current_reward=current_reward,
                    total_reward=total_reward,
                    current_info=current_info,
                    rescue_snapshot=rescue_snapshot,
                )

            should_render = (step_index % self.render_interval == 0) or done_flag
            if should_render:
                frame = self.env.render(
                    mode="rgb_array" if self.save_render else "human",
                    visualize_when_rgb=True,
                )
                if self.save_render:
                    self.frame_list.append(frame)

            if (
                self.mapping_window is not None
                and self.env.unwrapped.scenario.sim_step_counter
                % self.mapping_window_update_interval
                == 0
            ):
                self.mapping_window.refresh()

            if done_flag:
                self._print_episode_summary(
                    episode_index=episode_index,
                    step_index=step_index,
                    total_reward=total_reward,
                    current_info=current_info,
                    rescue_snapshot=rescue_snapshot,
                )
                if self.save_render and len(self.frame_list) > 0:
                    save_video(
                        f"{self.render_name}_ep{episode_index + 1}",
                        self.frame_list,
                        fps=1 / self.env.unwrapped.world.dt,
                    )
                    self.frame_list = []
                if self.pause_after_done_sec > 0:
                    time.sleep(self.pause_after_done_sec)
                break

            step_index += 1

    def _write_step_csv(
        self,
        episode_index: int,
        step_index: int,
        current_agent,
        selected_action: list[float],
        selected_action_id: int,
        policy_action_id: int,
        action_logits_tensor: torch.Tensor,
        current_reward: float,
        total_reward: float,
        current_info: Dict[str, Any],
        done_flag: bool,
        rescue_snapshot: Dict[str, Any],
        rescue_triggered_step: int,
        rescue_frontier_updated_step: int,
    ):
        """把当前 step 的关键调试信息写入 CSV。"""
        if self.step_csv_file is None:
            return

        action_norm = _safe_float_list(selected_action, expected_dim=2)
        logits_list = _safe_float_list(
            action_logits_tensor[0],
            expected_dim=int(action_logits_tensor.shape[-1]),
        )
        probs = torch.softmax(action_logits_tensor[0].detach(), dim=-1)
        prob_list = _safe_float_list(probs, expected_dim=int(probs.shape[-1]))
        agent_state = _agent_state_snapshot(current_agent, env_index=0)

        row = {
            "checkpoint_name": self.checkpoint_path.name,
            "map_name": self.map_file.name,
            "action_mode": "stochastic" if self.stochastic_action else "deterministic",
            "episode_index": episode_index + 1,
            "step_index": step_index + 1,
            "sim_step_counter": int(self.env.unwrapped.scenario.sim_step_counter),
            "done_flag": int(bool(done_flag)),
            "action_id": int(selected_action_id),
            "action_name": action_id_to_name(int(selected_action_id)),
            "policy_action_id": int(policy_action_id),
            "policy_action_name": action_id_to_name(int(policy_action_id)),
            "executed_action_id": int(selected_action_id),
            "executed_action_name": action_id_to_name(int(selected_action_id)),
            "action_norm_linear": action_norm[0],
            "action_norm_angular": action_norm[1],
            "action_real_linear": action_norm[0] * float(self.cfg.linear_speed_max),
            "action_real_angular": action_norm[1] * float(self.cfg.angular_speed_max),
            "policy_entropy": float(base.action_logits_entropy(action_logits_tensor[0]).item()),
            "policy_max_prob": float(probs.max().item()),
            "reward_current": float(current_reward),
            "reward_cumulative": float(total_reward),
            "mapping_completion": _scalar(current_info["mapping_completion"]),
            "num_mapped_cells": _scalar(current_info["num_mapped_cells"]),
            "goal_active": _scalar(current_info["goal_active"]),
            "goal_progress": _scalar(current_info["goal_progress"]),
            "goal_last_progress": _scalar(current_info["goal_last_progress"]),
            "goal_initial_cells": _scalar(current_info["goal_initial_cells"]),
            "goal_known_cells": _scalar(current_info["goal_known_cells"]),
            "goal_timeout_steps": _scalar(current_info["goal_timeout_steps"]),
            "goal_distance_proxy": _scalar(current_info["goal_distance_proxy"]),
            "goal_status_code": _scalar(current_info["goal_status_code"]),
            "collision_flag": _scalar(current_info["collision_flag"]),
            "success_flag": _scalar(current_info["success_flag"]),
            "reward_total_info": _scalar(current_info["reward_total"]),
            "reward_global_progress": _scalar(current_info["reward_global_progress"]),
            "reward_goal_progress": _scalar(current_info["reward_goal_progress"]),
            "reward_goal_approach": _scalar(current_info["reward_goal_approach"]),
            "reward_goal_done": _scalar(current_info["reward_goal_done"]),
            "reward_map_done": _scalar(current_info["reward_map_done"]),
            "reward_idle": _scalar(current_info["reward_idle"]),
            "reward_intervention": _scalar(current_info["reward_intervention"]),
            "reward_collision": _scalar(current_info["reward_collision"]),
            "reward_collision_total": _scalar(current_info["reward_collision_total"]),
            "intervention_flag": _scalar(current_info["intervention_flag"]),
            "rescue_enabled": int(rescue_snapshot["enabled"]),
            "rescue_active": int(rescue_snapshot["active"]),
            "rescue_triggered_step": int(rescue_triggered_step),
            "rescue_frontier_updated_step": int(rescue_frontier_updated_step),
            "rescue_episode_trigger_count": int(self.episode_rescue_trigger_count),
            "rescue_episode_override_count": int(self.episode_rescue_override_count),
            "rescue_episode_frontier_updated_count": int(self.episode_rescue_frontier_updated_count),
            "rescue_cooldown_steps": int(rescue_snapshot["cooldown_steps"]),
            "rescue_active_steps": int(rescue_snapshot["active_steps"]),
            "rescue_last_completion_gain": float(rescue_snapshot["last_completion_gain"]),
            "rescue_goal_row": int(rescue_snapshot["goal_row"]),
            "rescue_goal_col": int(rescue_snapshot["goal_col"]),
            "rescue_target_row": int(rescue_snapshot["target_row"]),
            "rescue_target_col": int(rescue_snapshot["target_col"]),
            "rescue_goal_world_x": float(rescue_snapshot["goal_world_x"]),
            "rescue_goal_world_y": float(rescue_snapshot["goal_world_y"]),
            "rescue_target_world_x": float(rescue_snapshot["target_world_x"]),
            "rescue_target_world_y": float(rescue_snapshot["target_world_y"]),
            "rescue_target_heading_rad": float(rescue_snapshot["target_heading_rad"]),
            "rescue_target_heading_deg": float(rescue_snapshot["target_heading_deg"]),
            "rescue_target_relative_heading_deg": float(rescue_snapshot["target_relative_heading_deg"]),
            "rescue_target_distance_m": float(rescue_snapshot["target_distance_m"]),
            "rescue_path_remaining": int(rescue_snapshot["path_remaining"]),
        }
        for action_index, value in enumerate(logits_list):
            row[f"logit_{action_index}"] = value
        for action_index, value in enumerate(prob_list):
            row[f"prob_{action_index}"] = value
        row.update(agent_state)

        if self.step_csv_writer is None:
            self.step_csv_writer = csv.DictWriter(
                self.step_csv_file,
                fieldnames=list(row.keys()),
            )
            self.step_csv_writer.writeheader()

        self.step_csv_writer.writerow(row)
        self.step_csv_file.flush()

    def _update_overlay(
        self,
        episode_index: int,
        step_index: int,
        selected_action: list[float],
        selected_action_id: int,
        policy_action_id: int,
        action_logits_tensor: torch.Tensor,
        current_reward: float,
        total_reward: float,
        current_info: Dict[str, Any],
        rescue_snapshot: Dict[str, Any],
    ):
        """更新主渲染窗口左侧的调试文字。"""
        probs = torch.softmax(action_logits_tensor[0].detach(), dim=-1)
        prob_list = np.round(probs.cpu().numpy(), 3).tolist()
        linear_cmd = selected_action[0] * float(self.cfg.linear_speed_max)
        angular_cmd = selected_action[1] * float(self.cfg.angular_speed_max)

        self._write_values(
            0,
            f"模型: {self.checkpoint_path.name} | 地图: {self.map_file.name} | 模式: {'随机采样' if self.stochastic_action else '确定性'} | rescue: {'开' if rescue_snapshot['enabled'] else '关'}",
        )
        self._write_values(
            1,
            f"Episode: {episode_index + 1}/{self.episodes} | Step: {step_index + 1}/{self.cfg.max_steps} | 完成度: {_scalar(current_info['mapping_completion']):.3f}",
        )
        self._write_values(
            2,
            f"策略动作: {policy_action_id}({action_id_to_name(policy_action_id)}) -> 执行: {selected_action_id}({action_id_to_name(selected_action_id)}) | 实际速度: [{linear_cmd:.3f}, {angular_cmd:.3f}]",
        )
        self._write_values(
            3,
            f"熵: {float(base.action_logits_entropy(action_logits_tensor[0]).item()):.3f} | 最大概率: {float(probs.max().item()):.3f} | prob: {prob_list}",
        )
        self._write_values(
            4,
            f"奖励: {current_reward:.3f} | 累计奖励: {total_reward:.3f} | global: {_scalar(current_info['reward_global_progress']):.3f}",
        )
        self._write_values(
            5,
            f"goal_active: {_scalar(current_info['goal_active']):.0f} | goal_progress: {_scalar(current_info['goal_progress']):.3f} | goal_distance: {_scalar(current_info['goal_distance_proxy']):.3f}",
        )
        self._write_values(
            6,
            f"collision: {_scalar(current_info['collision_flag']):.0f} | success: {_scalar(current_info['success_flag']):.0f} | intervention: {_scalar(current_info['intervention_flag']):.0f} | rescue_active: {int(rescue_snapshot['active'])} | gain50: {float(rescue_snapshot['last_completion_gain']):.4f} | remain: {int(rescue_snapshot['path_remaining'])}",
        )
        self._write_values(
            7,
            f"rescue_goal_grid: ({int(rescue_snapshot['goal_row'])}, {int(rescue_snapshot['goal_col'])}) | rescue_target_grid: ({int(rescue_snapshot['target_row'])}, {int(rescue_snapshot['target_col'])})",
        )
        self._write_values(
            8,
            f"target_world: ({float(rescue_snapshot['target_world_x']):.2f}, {float(rescue_snapshot['target_world_y']):.2f}) | dist: {float(rescue_snapshot['target_distance_m']):.2f} m | heading: {float(rescue_snapshot['target_heading_deg']):.1f}° | rel: {float(rescue_snapshot['target_relative_heading_deg']):.1f}°",
        )

    def _print_episode_summary(
        self,
        episode_index: int,
        step_index: int,
        total_reward: float,
        current_info: Dict[str, Any],
        rescue_snapshot: Dict[str, Any],
    ):
        """episode 结束后，把摘要打印到控制台，便于你回看。"""
        summary = {
            "event": "playback_episode_done",
            "checkpoint": self.checkpoint_path.name,
            "map_name": self.map_file.name,
            "episode_index": episode_index + 1,
            "steps": step_index + 1,
            "total_reward": round(total_reward, 4),
            "mapping_completion": round(_scalar(current_info["mapping_completion"]), 4),
            "collision_flag": int(round(_scalar(current_info["collision_flag"]))),
            "success_flag": int(round(_scalar(current_info["success_flag"]))),
            "reward_global_progress": round(
                _scalar(current_info["reward_global_progress"]),
                4,
            ),
            "reward_idle": round(_scalar(current_info["reward_idle"]), 4),
            "reward_collision": round(_scalar(current_info["reward_collision"]), 4),
            "intervention_flag": int(round(_scalar(current_info["intervention_flag"]))),
            "rescue_enabled": int(rescue_snapshot["enabled"]),
            "rescue_episode_trigger_count": int(self.episode_rescue_trigger_count),
            "rescue_episode_override_count": int(self.episode_rescue_override_count),
            "rescue_episode_frontier_updated_count": int(self.episode_rescue_frontier_updated_count),
        }
        print(json.dumps(summary, ensure_ascii=False))

    def _peek_rescue_target_cell(self, env_index: int = 0) -> tuple[int, int, int] | None:
        if self.rescue_manager is None:
            return None
        state = self.rescue_manager.states[env_index]
        plan = state.plan
        if plan is None or len(plan.path_cells) == 0:
            return None

        scenario = self.env.unwrapped.scenario
        agent = scenario.world.agents[0]
        current_row, current_col = scenario._world_to_built_grid(
            agent.state.pos[env_index]
        )
        start_index = min(int(state.path_cursor), len(plan.path_cells) - 1)
        nearest_index = min(
            range(start_index, len(plan.path_cells)),
            key=lambda idx: abs(int(current_row) - int(plan.path_cells[idx][0]))
            + abs(int(current_col) - int(plan.path_cells[idx][1])),
        )
        lookahead_index = min(
            nearest_index + int(self.rescue_manager.path_lookahead_cells),
            len(plan.path_cells) - 1,
        )
        target_row, target_col = plan.path_cells[lookahead_index]
        return int(target_row), int(target_col), int(nearest_index)

    def _rescue_debug_snapshot(self) -> Dict[str, Any]:
        """读取当前单环境 rescue 状态。"""
        if self.rescue_manager is None:
            return {
                "enabled": False,
                "active": False,
                "cooldown_steps": 0,
                "active_steps": 0,
                "last_completion_gain": 0.0,
                "goal_row": -1,
                "goal_col": -1,
                "target_row": -1,
                "target_col": -1,
                "goal_world_x": 0.0,
                "goal_world_y": 0.0,
                "target_world_x": 0.0,
                "target_world_y": 0.0,
                "target_heading_rad": 0.0,
                "target_heading_deg": 0.0,
                "target_relative_heading_deg": 0.0,
                "target_distance_m": 0.0,
                "path_remaining": 0,
            }

        scenario = self.env.unwrapped.scenario
        agent = scenario.world.agents[0]
        robot_pos = (
            agent.state.pos[0].detach().cpu().numpy().astype(np.float32).reshape(-1)
        )
        robot_rot = float(agent.state.rot[0].detach().cpu().reshape(-1)[0].item())
        state = self.rescue_manager.states[0]
        plan = state.plan
        path_remaining = 0
        goal_row = -1
        goal_col = -1
        target_row = -1
        target_col = -1
        goal_world_x = 0.0
        goal_world_y = 0.0
        target_world_x = 0.0
        target_world_y = 0.0
        target_heading_rad = 0.0
        target_heading_deg = 0.0
        target_relative_heading_deg = 0.0
        target_distance_m = 0.0
        if plan is not None:
            peek = self._peek_rescue_target_cell(env_index=0)
            nearest_index = int(state.path_cursor)
            if peek is not None:
                target_row, target_col, nearest_index = peek
                target_world = scenario._built_grid_center_to_world(
                    float(target_row),
                    float(target_col),
                )
                target_world_x = float(target_world[0])
                target_world_y = float(target_world[1])
                delta_x = float(target_world_x - float(robot_pos[0]))
                delta_y = float(target_world_y - float(robot_pos[1]))
                target_distance_m = float(math.hypot(delta_x, delta_y))
                target_heading_rad = float(math.atan2(delta_y, delta_x))
                target_heading_deg = float(math.degrees(target_heading_rad))
                target_relative_heading_deg = float(
                    math.degrees(
                        math.atan2(
                            math.sin(target_heading_rad - robot_rot),
                            math.cos(target_heading_rad - robot_rot),
                        )
                    )
                )
            path_remaining = max(0, len(plan.path_cells) - 1 - int(nearest_index))
            goal_row = int(plan.goal_row)
            goal_col = int(plan.goal_col)
            goal_world = scenario._built_grid_center_to_world(
                float(goal_row),
                float(goal_col),
            )
            goal_world_x = float(goal_world[0])
            goal_world_y = float(goal_world[1])
        return {
            "enabled": True,
            "active": bool(plan is not None),
            "cooldown_steps": int(state.cooldown_steps_remaining),
            "active_steps": int(state.active_steps),
            "last_completion_gain": float(state.last_completion_gain),
            "goal_row": goal_row,
            "goal_col": goal_col,
            "target_row": target_row,
            "target_col": target_col,
            "goal_world_x": goal_world_x,
            "goal_world_y": goal_world_y,
            "target_world_x": target_world_x,
            "target_world_y": target_world_y,
            "target_heading_rad": target_heading_rad,
            "target_heading_deg": target_heading_deg,
            "target_relative_heading_deg": target_relative_heading_deg,
            "target_distance_m": target_distance_m,
            "path_remaining": int(path_remaining),
        }

    def _init_text(self):
        """在主窗口里创建 7 行调试文字。"""
        from vmas.simulator import rendering

        for i in range(RESCUE_DEBUG_TEXT_LINES):
            text_line = rendering.TextLine(
                y=(self.text_idx + i) * 40,
                font_size=self.font_size,
            )
            self.env.unwrapped.viewer.add_geom(text_line)
            self.text_lines.append(text_line)

    def _write_values(self, index: int, message: str):
        """更新指定行文字。"""
        self.text_lines[index].set_text(message)

    def _install_rescue_render_hook(self):
        scenario = self.env.unwrapped.scenario
        original_extra_render = scenario.extra_render

        def _wrapped_extra_render(env_index: int = 0):
            geoms = list(original_extra_render(env_index))
            geoms.extend(self._build_rescue_overlay_geoms(env_index))
            return geoms

        scenario.extra_render = _wrapped_extra_render

    def _build_rescue_overlay_geoms(self, env_index: int = 0) -> list:
        if self.rescue_manager is None:
            return []

        snapshot = self._rescue_debug_snapshot()
        if not bool(snapshot["active"]):
            return []

        from vmas.simulator import rendering

        geoms: list = []
        map_cell_size = float(max(getattr(self.cfg, "map_cell_size", 0.1), 0.05))

        goal_row = int(snapshot["goal_row"])
        goal_col = int(snapshot["goal_col"])
        if goal_row >= 0 and goal_col >= 0:
            goal_marker = rendering.make_circle(
                radius=max(0.05, 0.22 * map_cell_size),
                filled=False,
            )
            goal_xform = rendering.Transform()
            goal_xform.set_translation(
                float(snapshot["goal_world_x"]),
                float(snapshot["goal_world_y"]),
            )
            goal_marker.add_attr(goal_xform)
            goal_marker.set_color(1.0, 0.85, 0.1)
            geoms.append(goal_marker)

        target_row = int(snapshot["target_row"])
        target_col = int(snapshot["target_col"])
        if target_row < 0 or target_col < 0:
            return geoms

        scenario = self.env.unwrapped.scenario
        robot_pos = (
            scenario.world.agents[0].state.pos[env_index]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
            .reshape(-1)
        )
        target_x = float(snapshot["target_world_x"])
        target_y = float(snapshot["target_world_y"])

        target_marker = rendering.make_circle(
            radius=max(0.04, 0.16 * map_cell_size),
            filled=True,
        )
        target_xform = rendering.Transform()
        target_xform.set_translation(target_x, target_y)
        target_marker.add_attr(target_xform)
        target_marker.set_color(0.1, 1.0, 1.0)
        geoms.append(target_marker)

        guide_line = rendering.Line(
            (float(robot_pos[0]), float(robot_pos[1])),
            (target_x, target_y),
            width=2,
        )
        guide_line.set_color(0.1, 1.0, 1.0)
        geoms.append(guide_line)

        heading = float(snapshot["target_heading_rad"])
        arrow_len = max(0.08, 0.35 * map_cell_size)
        wing_len = max(0.05, 0.18 * map_cell_size)
        back_x = target_x - arrow_len * math.cos(heading)
        back_y = target_y - arrow_len * math.sin(heading)
        left_x = back_x + wing_len * math.cos(heading + math.pi / 2.0)
        left_y = back_y + wing_len * math.sin(heading + math.pi / 2.0)
        right_x = back_x + wing_len * math.cos(heading - math.pi / 2.0)
        right_y = back_y + wing_len * math.sin(heading - math.pi / 2.0)

        left_wing = rendering.Line((target_x, target_y), (left_x, left_y), width=2)
        left_wing.set_color(0.1, 1.0, 1.0)
        geoms.append(left_wing)
        right_wing = rendering.Line((target_x, target_y), (right_x, right_y), width=2)
        right_wing.set_color(0.1, 1.0, 1.0)
        geoms.append(right_wing)
        return geoms


def parse_args():
    """命令行参数。"""
    parser = argparse.ArgumentParser(
        description="策略回放与调试脚本。加载 checkpoint，在环境中可视化自主探索表现。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=r"trained_models\stage_2_best.pt",
        help="待可视化的 checkpoint 完整路径。给了这个参数时，优先直接使用它；如果上层没有运行目录/config，也会退回到“默认配置 + 当前命令行参数”的独立模式。",
    )
    parser.add_argument(
        "--run_dir",
        type=str,
        default="",
        help="运行目录路径。若不给 `checkpoint_path`，可以传这个目录并配合 `checkpoint_name` 选择 `latest/best`。",
    )
    parser.add_argument(
        "--checkpoint_name",
        type=str,
        default="best",
        help="当使用 `--run_dir` 时，要加载的文件名。可写 `latest`、`best` 或具体文件名。",
    )
    parser.add_argument(
        "--resume_time",
        type=str,
        default="",
        help="也可以像续训一样传时间片段，例如 `260322_230839`，脚本会自动到运行目录里找对应 checkpoint。",
    )
    parser.add_argument(
        "--run_root",
        type=str,
        default=str(DEFAULT_RUN_ROOT),
        help="当使用 `--resume_time` 搜索时，运行记录根目录在哪里。",
    )
    parser.add_argument(
        "--phase_name",
        type=str,
        default=DEFAULT_PHASE_NAME,
        help="checkpoint 前缀名。无意图阶段默认就是 `auto_explore`。",
    )
    parser.add_argument(
        "--map_file",
        type=str,
        default=r"CCRLMaps\train_map_l2.npy",
        help="可选：强行指定一张地图来回放。不给时会优先用 checkpoint 对应的当前地图。",
    )
    parser.add_argument(
        "--map_num",
        type=int,
        default=0,
        help="可选：按编号指定地图，例如传 1 就是 `1.png`。只有在不传 `map_file` 时才使用。",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="可选：覆盖配置里的运行设备。例如 `cpu` 或 `cuda`。留空表示沿用训练配置。",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="可选：覆盖可视化运行的随机种子。留 -1 表示沿用训练配置。",
    )
    parser.add_argument(
        "--play_max_steps",
        type=int,
        default=1500,
        help="可选：覆盖回放 episode 最大步数。<=0 表示沿用训练配置里的 `max_steps`。",
    )
    parser.add_argument(
        "--lidar_range",
        type=float,
        default=3.0,
        help="可选：覆盖物理雷达最大量程，单位米。<0 表示沿用训练配置。",
    )
    parser.add_argument(
        "--mapping_lidar_range",
        type=float,
        default=3.0,
        help="可选：覆盖建图/完成度/策略输入使用的有效量程，单位米。<0 表示沿用训练配置。",
    )
    parser.add_argument(
        "--lidar_range_min",
        type=float,
        default=-1.0,
        help="可选：覆盖雷达最小有效量程，单位米。<0 表示沿用训练配置。",
    )
    parser.add_argument(
        "--map_cell_size",
        type=float,
        default=-1.0,
        help="可选：覆盖地图每个栅格边长对应的真实米数。传入大于 0 的值时生效，切换到 CCRL 地图时通常需要一起设置。",
    )
    parser.add_argument(
        "--mapping_grid_scale",
        type=int,
        default=0,
        help="可选：覆盖建图分辨率放大倍数。<=0 表示沿用 checkpoint 配置。",
    )
    parser.add_argument(
        "--local_map_extent_m",
        type=float,
        default=-1.0,
        help="可选：覆盖局部地图物理范围（米）。独立模式下如果模型训练时改过这个值，可以在这里手动对齐。",
    )
    parser.add_argument(
        "--n_lidar_rays",
        type=int,
        default=0,
        help="可选：覆盖激光射线数量。独立模式下如果模型训练时改过这个值，可以在这里手动对齐。",
    )
    parser.add_argument(
        "--linear_speed_max",
        type=float,
        default=-1.0,
        help="可选：覆盖最大线速度。",
    )
    parser.add_argument(
        "--angular_speed_max",
        type=float,
        default=-1.0,
        help="可选：覆盖最大角速度。",
    )
    parser.add_argument(
        "--ccrl_fixed_spawn_row",
        type=int,
        default=0,
        help="可选：覆盖 CCRL 地图固定出生点行号（1-based）。<=0 表示不用。",
    )
    parser.add_argument(
        "--ccrl_fixed_spawn_col",
        type=int,
        default=0,
        help="可选：覆盖 CCRL 地图固定出生点列号（1-based）。<=0 表示不用。",
    )
    parser.add_argument(
        "--use_ccrl_map_format",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="可选：是否强制按 CCRL 的地图编码读取地图。传入 `--use_ccrl_map_format` 时强制开启，传入 `--no-use_ccrl_map_format` 时强制关闭；不传则沿用训练配置，并对 `.npy` 文件自动识别。",
    )
    parser.add_argument(
        "--random_init_pose",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="可选：覆盖是否随机初始位姿。独立模式下常用。",
    )
    parser.add_argument(
        "--terminate_on_collision",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="可选：覆盖是否碰撞即终止。独立模式下常用。",
    )
    parser.add_argument(
        "--rescue_replan_interval_steps",
        type=int,
        default=10,
        help="覆盖回放时 rescue 锁定同一 frontier 目标后的重规划步数；0 表示沿用 checkpoint/config。",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="连续可视化多少个 episode。",
    )
    parser.add_argument(
        "--render_interval",
        type=int,
        default=2,
        help="每隔多少个仿真步刷新一次主渲染窗口。越大越流畅，但画面刷新率越低。",
    )
    parser.add_argument(
        "--display_info",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否在主窗口左侧显示调试文字。",
    )
    parser.add_argument(
        "--show_mapping_window",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否额外打开一个实时建图窗口。",
    )
    parser.add_argument(
        "--save_render",
        action="store_true",
        help="是否把回放视频保存下来。",
    )
    parser.add_argument(
        "--stochastic_action",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="是否使用随机采样动作回放。默认关闭时直接取 logits 最大的动作；打开后可观察策略的随机探索倾向。",
    )
    parser.add_argument(
        "--simulate_training_rescue",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否在回放里启用训练期同款 frontier rescue。默认按运行配置和当前地图自动判断。",
    )
    parser.add_argument(
        "--save_step_csv",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="是否把每一步的动作、奖励、完成度、碰撞、位置姿态等详细信息保存成 CSV。",
    )
    parser.add_argument(
        "--step_csv_path",
        type=str,
        default="",
        help="逐步调试 CSV 的输出路径。留空时，会自动按 checkpoint 名、地图名、动作模式生成文件名，并尽量避免覆盖旧文件。",
    )
    parser.add_argument(
        "--render_name",
        type=str,
        default="policy_playback",
        help="保存回放视频时使用的名字前缀。",
    )
    parser.add_argument(
        "--pause_after_done_sec",
        type=float,
        default=1.0,
        help="每个 episode 结束后，停留多少秒再退出/进入下一个 episode。",
    )
    return parser.parse_args()


def main():
    """脚本入口。"""
    args = parse_args()
    checkpoint_path, run_dir = _resolve_checkpoint_and_run_dir(args)
    standalone_mode = run_dir is None
    cfg = (
        _load_config_from_run_dir(run_dir)
        if run_dir is not None
        else _build_standalone_config(args, checkpoint_path)
    )
    initial_map_file = _resolve_map_file(args, cfg, checkpoint_state={})
    _apply_cli_overrides_to_cfg(
        cfg,
        args,
        standalone_mode=standalone_mode,
        map_file=initial_map_file,
    )

    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model, actor_network, policy, loss_module, optimizer = base.build_modules(cfg, device)
    checkpoint_state = base.load_checkpoint(
        checkpoint_path=checkpoint_path,
        model=model,
        optimizer=None,
    )
    model.eval()
    actor_network.eval()
    map_file = _resolve_map_file(args, cfg, checkpoint_state)
    _apply_cli_overrides_to_cfg(
        cfg,
        args,
        standalone_mode=standalone_mode,
        map_file=map_file,
    )
    playback_rescue_enabled = _resolve_playback_rescue_enabled(
        run_dir=run_dir,
        map_file=map_file,
        cfg=cfg,
        override=args.simulate_training_rescue,
    )
    rescue_manager = _create_playback_rescue_manager(
        cfg,
        enabled=playback_rescue_enabled,
    )

    env = _create_playback_env(
        map_file=map_file,
        cfg=cfg,
        device=cfg.device,
        seed=cfg.seed,
    )
    step_csv_path = None
    if args.save_step_csv:
        if args.step_csv_path.strip():
            resolved_step_csv_path = _resolve_user_path(
                args.step_csv_path,
                base_dir=run_dir,
            )
            if resolved_step_csv_path is None:
                raise FileNotFoundError(f"无法解析 CSV 输出路径：{args.step_csv_path}")
            step_csv_path = resolved_step_csv_path
        else:
            step_csv_path = _build_default_step_csv_path(
                checkpoint_path=checkpoint_path,
                map_file=map_file,
                stochastic_action=bool(args.stochastic_action),
            )

    player = None
    try:
        print(
            json.dumps(
                {
                    "event": "playback_start",
                    "checkpoint": str(checkpoint_path),
                    "run_dir": str(run_dir) if run_dir is not None else "",
                    "standalone_mode": bool(standalone_mode),
                    "map_file": str(map_file),
                    "device": cfg.device,
                    "max_steps": cfg.max_steps,
                    "episodes": int(args.episodes),
                    "seed": int(cfg.seed),
                    "stochastic_action": bool(args.stochastic_action),
                    "simulate_training_rescue": bool(playback_rescue_enabled),
                    "save_step_csv": bool(args.save_step_csv),
                    "step_csv_path": str(step_csv_path) if step_csv_path is not None else "",
                },
                ensure_ascii=False,
            )
        )
        player = PolicyPlaybackEnv(
            env=env,
            actor_network=actor_network,
            device=device,
            cfg=cfg,
            checkpoint_path=checkpoint_path,
            map_file=map_file,
            episodes=args.episodes,
            render_interval=args.render_interval,
            display_info=args.display_info,
            show_mapping_window=args.show_mapping_window,
            save_render=args.save_render,
            render_name=args.render_name,
            pause_after_done_sec=args.pause_after_done_sec,
            save_step_csv=args.save_step_csv,
            step_csv_path=step_csv_path,
            stochastic_action=args.stochastic_action,
            rescue_manager=rescue_manager,
        )
        player.run()
    finally:
        if player is not None:
            player.close()
        base.close_env(getattr(env, "unwrapped", env))


if __name__ == "__main__":
    main()


"""
python .\visualize_auto_explore_checkpoint.py ^
    --run_dir runs_ccrl_stage\s3_map1_map2_map3__2026-04-05_01-06-18 ^
    --checkpoint_name best ^
    --map_file .\CCRLMaps\train_map_l3.npy ^
    --device cuda ^
    --episodes 1 ^
    --render_interval 1 ^
    --stochastic_action ^
    --no-simulate_training_rescue ^
    --no-save_step_csv
"""
