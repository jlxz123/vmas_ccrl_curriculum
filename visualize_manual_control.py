from __future__ import annotations

"""手动控制可视化脚本。

直接在当前 CCRL 地图上打开一个交互环境，用键盘控制机器人探索。
支持：
- 方向键控制差速动作；
- `R` 手动重置当前 episode；
- `I/J/K/L` 发送相对方向意图；
- `C` 清除当前目标区域；
- 独立实时建图窗口；
- 主窗口左上角调试信息覆盖层。
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

import train_torchrl_region_explorer as base
from auto_explore_scenario import (
    KeyboardInterventionController,
    N_TEXT_LINES_INTERACTIVE,
    RealtimeMappingWindow,
    _pump_window_events,
)
from ccrl_map_utils import discover_ccrl_maps, resolve_map_metadata, resolve_split_map_files
from vmas.make_env import make_env
from vmas.simulator.environment.gym import GymWrapper


SCRIPT_DIR = Path(__file__).resolve().parent


def _scalar(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return 0.0
        return float(value.detach().reshape(-1)[0].item())
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return 0.0
        return float(value.reshape(-1)[0])
    if isinstance(value, (list, tuple)):
        return _scalar(value[0]) if len(value) > 0 else 0.0
    return float(value)


def _obs_from_gym_obs(obs) -> Dict[str, torch.Tensor]:
    agent_obs = obs[0]
    s_map = agent_obs["s_map"]
    s_sensor = agent_obs["s_sensor"]
    if s_map.ndim == 3:
        s_map = s_map.unsqueeze(0)
    if s_sensor.ndim == 1:
        s_sensor = s_sensor.unsqueeze(0)
    return {
        "s_map": s_map.detach().clone(),
        "s_sensor": s_sensor.detach().clone(),
    }


def _resolve_map_file(args: argparse.Namespace) -> Path:
    if str(args.map_file).strip():
        map_path = Path(args.map_file)
        if not map_path.is_absolute():
            map_path = (SCRIPT_DIR / map_path).resolve()
        if not map_path.exists():
            raise FileNotFoundError(f"地图文件不存在: {map_path}")
        return map_path.resolve()

    if args.map_split == "all":
        map_files = [str(path.resolve()) for path in discover_ccrl_maps(args.map_dir)]
    else:
        map_files = resolve_split_map_files(split=args.map_split, map_dir=args.map_dir)
    if not map_files:
        raise FileNotFoundError(
            f"没有找到地图: map_dir={args.map_dir}, map_split={args.map_split}"
        )

    map_index = int(args.map_index)
    if map_index < 1 or map_index > len(map_files):
        raise ValueError(
            f"map_index 超出范围: {map_index}, 可选范围为 1..{len(map_files)}"
        )
    return Path(map_files[map_index - 1]).resolve()


def _build_cfg(args: argparse.Namespace) -> base.TrainConfig:
    defaults = base.default_train_config_dict()
    defaults.update(
        {
            "device": args.device,
            "seed": args.seed,
            "num_envs": 1,
            "eval_num_envs": 1,
            "max_steps": args.max_steps,
            "map_observation_size": args.map_observation_size,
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
            "random_init_pose": args.random_init_pose,
            "terminate_on_collision": args.terminate_on_collision,
            "mapping_ray_stride": args.mapping_ray_stride,
            "mapping_update_interval": args.mapping_update_interval,
            "mapping_window_update_interval": args.mapping_window_update_interval,
            "exploration_reward_scale": args.exploration_reward_scale,
            "goal_progress_reward_scale": args.goal_progress_reward_scale,
            "goal_approach_reward_scale": args.goal_approach_reward_scale,
            "goal_approach_reward_clip": args.goal_approach_reward_clip,
            "goal_completion_threshold": args.goal_completion_threshold,
            "goal_done_reward": args.goal_done_reward,
            "map_completion_threshold": args.map_completion_threshold,
            "map_done_reward": args.map_done_reward,
            "no_progress_penalty": args.no_progress_penalty,
            "collision_penalty": args.collision_penalty,
            "goal_timeout_steps": args.goal_timeout_steps,
            "goal_approach_reset_distance": args.goal_approach_reset_distance,
            "goal_min_component_cells": args.goal_min_component_cells,
            "goal_min_angle_score": args.goal_min_angle_score,
            "use_ccrl_map_format": True,
            "disable_tqdm": True,
        }
    )
    return base.train_config_from_dict(defaults)


def _create_env(
    map_file: Path,
    cfg: base.TrainConfig,
    device: str,
    seed: int,
    viewer_zoom: float,
    viewer_size: tuple[int, int] | None,
) -> GymWrapper:
    env_kwargs = dict(base.make_env_kwargs(cfg))
    if viewer_zoom > 0:
        env_kwargs["viewer_zoom"] = float(viewer_zoom)
    if viewer_size is not None:
        env_kwargs["viewer_size"] = viewer_size
    return make_env(
        scenario=base.make_auto_explore_scenario(str(map_file), cfg),
        num_envs=1,
        device=device,
        continuous_actions=True,
        wrapper="gym",
        seed=seed,
        max_steps=cfg.max_steps,
        wrapper_kwargs={"return_numpy": False},
        **env_kwargs,
    )


class ManualControlEnv:
    def __init__(
        self,
        env: GymWrapper,
        cfg: base.TrainConfig,
        map_file: Path,
        episodes: int,
        render_interval: int,
        display_info: bool,
        show_mapping_window: bool,
        allow_reverse: bool,
    ):
        self.env = env
        self.cfg = cfg
        self.map_file = map_file
        self.device = torch.device(cfg.device)
        self.episodes = int(episodes)
        self.render_interval = max(1, int(render_interval))
        self.display_info = bool(display_info)
        self.show_mapping_window = bool(show_mapping_window)
        self.completed_episodes = 0

        self.current_agent_index = 0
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

        self.keyboard = KeyboardInterventionController()
        self.keyboard.allow_reverse = bool(allow_reverse)
        self.text_lines: list = []
        self.font_size = 15

        self.env.render()
        self.text_idx = len(self.env.unwrapped.text_lines)
        if self.display_info:
            self._init_text()
        self.keyboard.attach(self.env.unwrapped.viewer.window)

        self.mapping_window = (
            RealtimeMappingWindow(self.env.unwrapped.scenario)
            if self.show_mapping_window
            else None
        )
        if self.mapping_window is not None:
            self.mapping_window.refresh()

    def close(self):
        if self.mapping_window is not None:
            try:
                self.mapping_window.close()
            except Exception:
                pass
            self.mapping_window = None

    def _init_text(self):
        from vmas.simulator import rendering

        for index in range(N_TEXT_LINES_INTERACTIVE):
            text_line = rendering.TextLine(
                y=(self.text_idx + index) * 40,
                font_size=self.font_size,
            )
            self.env.unwrapped.viewer.add_geom(text_line)
            self.text_lines.append(text_line)

    def _write_values(self, index: int, message: str):
        if not self.display_info:
            return
        self.text_lines[index].set_text(message)

    def _reset_episode(self, reason: str) -> Dict[str, torch.Tensor]:
        obs = _obs_from_gym_obs(self.env.reset())
        self.env.unwrapped.scenario.clear_control_context()
        self.env.unwrapped.scenario.clear_goal(env_index=0)
        self.keyboard.reset()
        if self.mapping_window is not None:
            self.mapping_window.refresh()
        print(
            json.dumps(
                {
                    "event": "manual_episode_reset",
                    "reason": reason,
                    "map_name": self.map_file.name,
                    "completed_episodes": self.completed_episodes,
                },
                ensure_ascii=False,
            )
        )
        return obs

    def _current_action(self) -> torch.Tensor:
        current_agent = self.agents[self.current_agent_index]
        action_size = current_agent.action_size
        current_ranges = current_agent.action.u_range_tensor
        linear_scale = float(current_ranges[0].item()) if action_size >= 1 else 0.0
        angular_scale = float(current_ranges[1].item()) if action_size >= 2 else 0.0
        self.keyboard.set_action_scales(linear_scale, angular_scale)
        return self.keyboard.action_tensor(
            device=self.device,
            action_size=action_size,
        )

    def _apply_goal_shortcuts(self):
        scenario = self.env.unwrapped.scenario
        if self.keyboard.consume_clear_goal_request():
            scenario.clear_goal(env_index=0)
            print(
                json.dumps(
                    {
                        "event": "manual_goal_cleared",
                        "map_name": self.map_file.name,
                    },
                    ensure_ascii=False,
                )
            )

        requested_angle = self.keyboard.consume_intent_request()
        if requested_angle is None:
            return

        success = bool(scenario.apply_direction_intent(requested_angle, env_index=0))
        print(
            json.dumps(
                {
                    "event": "manual_goal_requested",
                    "map_name": self.map_file.name,
                    "angle_body_frame_rad": round(float(requested_angle), 4),
                    "success": success,
                },
                ensure_ascii=False,
            )
        )

    def _update_overlay(
        self,
        step_index: int,
        action: torch.Tensor,
        current_reward: float,
        total_reward: float,
        current_info: Dict[str, Any],
        current_obs: Dict[str, torch.Tensor],
    ):
        if not self.display_info:
            return

        linear_cmd = float(action[0, 0].item()) if action.shape[1] >= 1 else 0.0
        angular_cmd = float(action[0, 1].item()) if action.shape[1] >= 2 else 0.0
        goal_active = bool(round(_scalar(current_info["goal_active"])))

        if self.episodes > 0:
            episode_desc = f"{self.completed_episodes + 1}/{self.episodes}"
        else:
            episode_desc = f"{self.completed_episodes + 1}/∞"

        self._write_values(
            0,
            f"地图: {self.map_file.name} | Episode: {episode_desc} | Step: {step_index + 1}/{self.cfg.max_steps}",
        )
        self._write_values(
            1,
            "控制: ↑前进  ↓倒车  ←左转  →右转 | R 重置 | I/J/K/L 方向意图 | C 清除目标",
        )
        self._write_values(
            2,
            f"执行动作: {np.round(action[0].detach().cpu().numpy(), 3).tolist()} | 线/角指令: [{linear_cmd:.3f}, {angular_cmd:.3f}]",
        )
        self._write_values(
            3,
            f"奖励: {current_reward:.3f} | 累计奖励: {total_reward:.3f} | 完成度: {_scalar(current_info['mapping_completion']):.3f}",
        )
        self._write_values(
            4,
            f"目标: {'开启' if goal_active else '关闭'} | 目标进度: {_scalar(current_info['goal_progress']):.3f} | 状态码: {_scalar(current_info['goal_status_code']):.0f}",
        )
        self._write_values(
            5,
            f"碰撞: {_scalar(current_info['collision_flag']):.0f} | 成功: {_scalar(current_info['success_flag']):.0f} | 人工接管: {_scalar(current_info['intervention_flag']):.0f}",
        )
        self._write_values(
            6,
            f"s_map: {tuple(current_obs['s_map'][0].shape)} | s_sensor: {tuple(current_obs['s_sensor'][0].shape)} | {self.env.unwrapped.scenario.mapping_progress_str(0)}",
        )

    def _print_episode_summary(
        self,
        reason: str,
        step_index: int,
        total_reward: float,
        current_info: Dict[str, Any],
    ):
        print(
            json.dumps(
                {
                    "event": "manual_episode_end",
                    "reason": reason,
                    "map_name": self.map_file.name,
                    "completed_episodes": self.completed_episodes,
                    "steps": step_index + 1,
                    "total_reward": round(total_reward, 4),
                    "mapping_completion": round(_scalar(current_info["mapping_completion"]), 4),
                    "collision_flag": int(round(_scalar(current_info["collision_flag"]))),
                    "success_flag": int(round(_scalar(current_info["success_flag"]))),
                    "goal_active": int(round(_scalar(current_info["goal_active"]))),
                    "goal_progress": round(_scalar(current_info["goal_progress"]), 4),
                },
                ensure_ascii=False,
            )
        )

    def run(self):
        obs = self._reset_episode(reason="start")
        total_reward = 0.0
        step_index = 0

        while True:
            _pump_window_events(self.env.unwrapped.viewer.window)

            if self.keyboard.consume_reset_request():
                current_info = self.env.unwrapped.scenario.info(self.agents[self.current_agent_index])
                self._print_episode_summary(
                    reason="manual_reset",
                    step_index=step_index,
                    total_reward=total_reward,
                    current_info=current_info,
                )
                obs = self._reset_episode(reason="manual_reset")
                total_reward = 0.0
                step_index = 0
                continue

            self._apply_goal_shortcuts()

            action = self._current_action()
            intervention_mask = torch.tensor(
                [self.keyboard.is_intervening()],
                device=self.device,
                dtype=torch.bool,
            )
            zero_action = torch.zeros_like(action)
            self.env.unwrapped.scenario.set_control_context(
                policy_action=zero_action,
                executed_action=action,
                human_action=action,
                intervention_mask=intervention_mask,
            )

            next_obs_raw, rew, done, info = self.env.step(
                [action[0].detach().cpu().tolist()]
            )
            next_obs = _obs_from_gym_obs(next_obs_raw)
            current_agent_name = self.agents[self.current_agent_index].name
            current_info = info[current_agent_name]
            current_reward = float(rew[self.current_agent_index])
            total_reward += current_reward
            done_flag = bool(_scalar(done))

            self._update_overlay(
                step_index=step_index,
                action=action,
                current_reward=current_reward,
                total_reward=total_reward,
                current_info=current_info,
                current_obs=obs,
            )

            if (step_index % self.render_interval == 0) or done_flag:
                self.env.render(mode="human")

            if (
                self.mapping_window is not None
                and self.env.unwrapped.scenario.sim_step_counter
                % self.mapping_window_update_interval
                == 0
            ):
                self.mapping_window.refresh()

            if done_flag:
                self.completed_episodes += 1
                self._print_episode_summary(
                    reason="env_done",
                    step_index=step_index,
                    total_reward=total_reward,
                    current_info=current_info,
                )
                if self.episodes > 0 and self.completed_episodes >= self.episodes:
                    break
                obs = self._reset_episode(reason="env_done")
                total_reward = 0.0
                step_index = 0
                continue

            obs = next_obs
            step_index += 1


def parse_args() -> argparse.Namespace:
    defaults = base.default_train_config()
    parser = argparse.ArgumentParser(
        description="手动控制 CCRL 地图探索环境，可视化建图、奖励和目标区域状态。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--map_file", type=str, default="", help="直接指定一张地图文件。")
    parser.add_argument(
        "--map_dir",
        type=str,
        default=str((SCRIPT_DIR / "CCRLMaps").resolve()),
        help="地图目录；在不传 `map_file` 时用于按 split 选择。",
    )
    parser.add_argument(
        "--map_split",
        type=str,
        default="train",
        choices=("train", "test", "all"),
        help="当不传 `map_file` 时，从哪个 split 里选地图。",
    )
    parser.add_argument(
        "--map_index",
        type=int,
        default=1,
        help="当不传 `map_file` 时，选择过滤后列表中的第几张图，从 1 开始计数。",
    )
    parser.add_argument("--device", type=str, default=defaults.device)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--viewer_zoom",
        type=float,
        default=-1.0,
        help="主窗口相机范围。值越小越放大，值越大越缩小；<=0 表示沿用场景默认值。",
    )
    parser.add_argument(
        "--viewer_width",
        type=int,
        default=0,
        help="主窗口宽度像素；<=0 表示沿用场景默认值。",
    )
    parser.add_argument(
        "--viewer_height",
        type=int,
        default=0,
        help="主窗口高度像素；<=0 表示沿用场景默认值。",
    )
    parser.add_argument("--episodes", type=int, default=0, help="自动运行多少个完成 episode；0 表示无限循环。")
    parser.add_argument("--render_interval", type=int, default=1, help="每隔多少步强制重绘主窗口一次。")
    parser.add_argument("--display_info", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--show_mapping_window", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow_reverse", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--max_steps", type=int, default=defaults.max_steps)
    parser.add_argument("--map_observation_size", type=int, default=32)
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
    parser.add_argument(
        "--mapping_window_update_interval",
        type=int,
        default=defaults.mapping_window_update_interval,
    )
    parser.add_argument("--exploration_reward_scale", type=float, default=defaults.exploration_reward_scale)
    parser.add_argument("--goal_progress_reward_scale", type=float, default=defaults.goal_progress_reward_scale)
    parser.add_argument("--goal_approach_reward_scale", type=float, default=defaults.goal_approach_reward_scale)
    parser.add_argument("--goal_approach_reward_clip", type=float, default=defaults.goal_approach_reward_clip)
    parser.add_argument("--goal_completion_threshold", type=float, default=defaults.goal_completion_threshold)
    parser.add_argument("--goal_done_reward", type=float, default=defaults.goal_done_reward)
    parser.add_argument("--map_completion_threshold", type=float, default=defaults.map_completion_threshold)
    parser.add_argument("--map_done_reward", type=float, default=defaults.map_done_reward)
    parser.add_argument("--no_progress_penalty", type=float, default=defaults.no_progress_penalty)
    parser.add_argument("--collision_penalty", type=float, default=defaults.collision_penalty)
    parser.add_argument("--goal_timeout_steps", type=int, default=defaults.goal_timeout_steps)
    parser.add_argument("--goal_approach_reset_distance", type=float, default=defaults.goal_approach_reset_distance)
    parser.add_argument("--goal_min_component_cells", type=int, default=defaults.goal_min_component_cells)
    parser.add_argument("--goal_min_angle_score", type=float, default=defaults.goal_min_angle_score)
    return parser.parse_args()


def main():
    args = parse_args()
    map_file = _resolve_map_file(args)
    cfg = _build_cfg(args)
    metadata = resolve_map_metadata(map_file)
    viewer_size = None
    if int(args.viewer_width) > 0 and int(args.viewer_height) > 0:
        viewer_size = (int(args.viewer_width), int(args.viewer_height))

    print(
        json.dumps(
            {
                "event": "manual_control_start",
                "map_name": map_file.name,
                "map_path": str(map_file),
                "split": metadata.split,
                "fixed_spawn": [
                    metadata.fixed_spawn_row,
                    metadata.fixed_spawn_col,
                ],
                "random_init_pose": bool(cfg.random_init_pose),
                "device": cfg.device,
                "viewer_zoom": None if args.viewer_zoom <= 0 else float(args.viewer_zoom),
                "viewer_size": viewer_size,
            },
            ensure_ascii=False,
        )
    )

    env = _create_env(
        map_file=map_file,
        cfg=cfg,
        device=cfg.device,
        seed=cfg.seed,
        viewer_zoom=args.viewer_zoom,
        viewer_size=viewer_size,
    )
    runner = ManualControlEnv(
        env=env,
        cfg=cfg,
        map_file=map_file,
        episodes=args.episodes,
        render_interval=args.render_interval,
        display_info=args.display_info,
        show_mapping_window=args.show_mapping_window,
        allow_reverse=args.allow_reverse,
    )
    try:
        runner.run()
    except KeyboardInterrupt:
        print(json.dumps({"event": "manual_control_interrupted"}, ensure_ascii=False))
    finally:
        runner.close()
        base.close_env(env.unwrapped)


if __name__ == "__main__":
    main()

"""
python visualize_manual_control.py --map_file CCRLMaps/train_map_l1.npy --device cuda
"""
