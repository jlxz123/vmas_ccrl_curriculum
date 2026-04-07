from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import train_torchrl_region_explorer as base
from ccrl_map_utils import resolve_split_map_files


PHASE_NAME = "auto_explore"
SCRIPT_DIR = Path(__file__).resolve().parent


def _defaults() -> base.TrainConfig:
    return base.default_train_config()


def build_parser() -> argparse.ArgumentParser:
    defaults = _defaults()
    parser = argparse.ArgumentParser(
        description="Stage-1 autonomy training on local CCRL maps.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--map_dir", type=str, default=str((SCRIPT_DIR / "CCRLMaps").resolve()))
    parser.add_argument("--map_split", type=str, default="train", choices=("train", "test", "all"))
    parser.add_argument("--output_dir", type=str, default=str((SCRIPT_DIR / "runs_autonomy").resolve()))
    parser.add_argument("--resume_checkpoint", type=str, default="")
    parser.add_argument("--init_checkpoint", type=str, default="")
    parser.add_argument("--device", type=str, default=defaults.device)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--num_envs", type=int, default=defaults.num_envs)
    parser.add_argument("--eval_num_envs", type=int, default=defaults.eval_num_envs)
    parser.add_argument("--max_steps", type=int, default=defaults.max_steps)
    parser.add_argument("--rollout_length", type=int, default=defaults.rollout_length)
    parser.add_argument("--eval_interval_frames", type=int, default=defaults.eval_interval_frames)
    parser.add_argument("--checkpoint_every_updates", type=int, default=defaults.checkpoint_every_updates)
    parser.add_argument("--minibatch_size", type=int, default=defaults.minibatch_size)
    parser.add_argument("--ppo_epochs", type=int, default=defaults.ppo_epochs)
    parser.add_argument("--learning_rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--gamma", type=float, default=defaults.gamma)
    parser.add_argument("--gae_lambda", type=float, default=defaults.gae_lambda)
    parser.add_argument("--ppo_clip", type=float, default=defaults.ppo_clip)
    parser.add_argument("--entropy_coef", type=float, default=defaults.entropy_coef)
    parser.add_argument("--entropy_coef_final", type=float, default=defaults.entropy_coef_final)
    parser.add_argument("--entropy_anneal_updates", type=int, default=defaults.entropy_anneal_updates)
    parser.add_argument("--value_coef", type=float, default=defaults.value_coef)
    parser.add_argument("--max_grad_norm", type=float, default=defaults.max_grad_norm)
    parser.add_argument("--use_wandb", action=argparse.BooleanOptionalAction, default=defaults.use_wandb)
    parser.add_argument("--wandb_project", type=str, default=defaults.wandb_project)
    parser.add_argument("--wandb_entity", type=str, default=defaults.wandb_entity)
    parser.add_argument("--wandb_mode", type=str, default=defaults.wandb_mode)
    parser.add_argument("--use_tensorboard", action=argparse.BooleanOptionalAction, default=defaults.use_tensorboard)
    parser.add_argument("--disable_tqdm", action=argparse.BooleanOptionalAction, default=defaults.disable_tqdm)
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


def resolve_train_maps(args: argparse.Namespace) -> list[str]:
    map_split = args.map_split
    if map_split == "all":
        return sorted(str(path.resolve()) for path in Path(args.map_dir).glob("*.npy"))
    return resolve_split_map_files(split=map_split, map_dir=args.map_dir)


def build_config(args: argparse.Namespace) -> base.TrainConfig:
    return base.train_config_from_dict(
        {
            "train_maps": str(Path(args.map_dir).resolve()),
            "output_dir": str(Path(args.output_dir).resolve()),
            "device": args.device,
            "seed": args.seed,
            "num_envs": args.num_envs,
            "eval_num_envs": args.eval_num_envs,
            "max_steps": args.max_steps,
            "rollout_length": args.rollout_length,
            "eval_interval_frames": args.eval_interval_frames,
            "checkpoint_every_updates": args.checkpoint_every_updates,
            "minibatch_size": args.minibatch_size,
            "ppo_epochs": args.ppo_epochs,
            "learning_rate": args.learning_rate,
            "gamma": args.gamma,
            "gae_lambda": args.gae_lambda,
            "ppo_clip": args.ppo_clip,
            "entropy_coef": args.entropy_coef,
            "entropy_coef_final": args.entropy_coef_final,
            "entropy_anneal_updates": args.entropy_anneal_updates,
            "value_coef": args.value_coef,
            "max_grad_norm": args.max_grad_norm,
            "use_wandb": args.use_wandb,
            "wandb_project": args.wandb_project,
            "wandb_entity": args.wandb_entity,
            "wandb_mode": args.wandb_mode,
            "use_tensorboard": args.use_tensorboard,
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


def main():
    args = build_parser().parse_args()
    cfg = build_config(args)
    train_map_files = resolve_train_maps(args)
    output_dir = Path(cfg.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device(cfg.device)

    model, actor_network, policy, loss_module, optimizer = base.build_modules(cfg, device)
    resume_state = None
    if str(args.resume_checkpoint).strip():
        resume_state = dict(
            base.load_checkpoint(
                checkpoint_path=Path(args.resume_checkpoint).resolve(),
                model=model,
                optimizer=optimizer,
            )
        )
    elif str(args.init_checkpoint).strip():
        base.load_policy_init_checkpoint(Path(args.init_checkpoint).resolve(), model)

    logger = base.ExperimentLogger(cfg, output_dir)
    try:
        best_score = base.run_phase(
            phase_name=PHASE_NAME,
            total_frames=None,
            intent_enabled=False,
            model=model,
            actor_network=actor_network,
            policy=policy,
            loss_module=loss_module,
            optimizer=optimizer,
            cfg=cfg,
            output_dir=output_dir,
            device=device,
            train_map_files=train_map_files,
            rng=rng,
            logger=logger,
            run_token=time.strftime("%y%m%d_%H%M%S"),
            resume_state=resume_state,
        )
        summary = {
            "phase": PHASE_NAME,
            "best_score": float(best_score),
            "output_dir": str(output_dir),
            "selected_map_count": len(train_map_files),
            "checkpoint_best": str(output_dir / "model" / f"{PHASE_NAME}_best.pt"),
            "checkpoint_latest": str(output_dir / "model" / f"{PHASE_NAME}_latest.pt"),
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False))
    finally:
        logger.close()


if __name__ == "__main__":
    main()
