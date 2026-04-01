from __future__ import annotations

"""离线意图数据生成脚本。

基于已训练的无意图自主策略采样探索快照，
自动提取候选区域并生成意图选区数据集。
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import train_torchrl_region_explorer as base
from intent_region import build_region_proposals
from intent_selector_utils import (
    build_candidate_feature_matrix,
    build_occupancy_tensor,
    build_pseudo_label_rows,
    build_sample_features,
    render_snapshot_preview,
    write_jsonl,
)

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None


def parse_args() -> argparse.Namespace:
    """解析数据集生成脚本参数。"""
    parser = argparse.ArgumentParser(
        description="离线意图数据生成脚本。基于已训练的自主探索策略采样快照，并生成意图选区数据集。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="已经训练好的 autonomy 模型 checkpoint 路径，例如 `auto_explore_best.pt`。")
    parser.add_argument(
        "--config_json",
        type=str,
        default="",
        help="可选。若不填，默认读取 checkpoint 同目录下的 `config.json`，用于恢复训练时的环境参数。",
    )
    parser.add_argument(
        "--train_maps",
        type=str,
        default="",
        help="可选覆盖用于生成数据的地图目录或单张地图。不填则沿用 checkpoint 对应配置里的训练地图。",
    )
    parser.add_argument(
        "--start_num",
        type=int,
        default=None,
        help="可选覆盖地图编号起点；不填则沿用 config 或默认值。",
    )
    parser.add_argument(
        "--end_num",
        type=int,
        default=None,
        help="可选覆盖地图编号终点；<=0 表示一直读到最后。",
    )
    parser.add_argument(
        "--map_prefix",
        type=str,
        default=None,
        help="可选覆盖地图名前缀；空串对应 `num.png`，如 `img_` 对应 `img_num.png`。",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "intent_datasets"),
        help="数据集输出根目录。每次运行都会创建新的时间戳子目录。",
    )
    parser.add_argument("--device", type=str, default="", help="可选覆盖运行设备。不填则沿用 checkpoint 配置里的设备。")
    parser.add_argument("--num_envs", type=int, default=0, help="可选覆盖并行环境数量。不填或 <=0 时沿用 checkpoint 配置。")
    parser.add_argument("--max_steps", type=int, default=0, help="可选覆盖单个 episode 的最大步数。不填或 <=0 时沿用 checkpoint 配置。")
    parser.add_argument("--seed", type=int, default=0, help="随机种子。用于快照阈值采样和伪标签角采样。")
    parser.add_argument("--snapshots_per_map", type=int, default=64, help="每张地图最多保存多少个快照。")
    parser.add_argument("--snapshots_per_episode", type=int, default=3, help="单个 episode 最多截取多少次快照。")
    parser.add_argument("--snapshot_min_completion", type=float, default=0.15, help="快照完成率下界。完成率低于它时，不会开始截取快照。")
    parser.add_argument("--snapshot_max_completion", type=float, default=0.85, help="快照完成率上界。一般只在这个完成率之前采样快照。")
    parser.add_argument("--query_angles_per_snapshot", type=int, default=24, help="每张快照扩展出多少个查询角样本。值越大，最终样本数越多。")
    parser.add_argument("--max_total_steps_per_map", type=int, default=50000, help="为单张地图生成数据时允许跑的最大总步数，防止卡在难图上过久。")
    parser.add_argument("--goal_min_component_cells", type=int, default=0, help="可选覆盖最小候选未知连通块大小。>0 时会覆盖 checkpoint 配置中的同名参数。")
    parser.add_argument(
        "--disable_tqdm",
        action="store_true",
        help="禁用命令行进度条。",
    )
    return parser.parse_args()


def load_base_config(args: argparse.Namespace) -> base.TrainConfig:
    """从 autonomy checkpoint 配套的配置文件恢复环境参数。"""
    checkpoint_path = Path(args.checkpoint)
    config_path = (
        Path(args.config_json)
        if args.config_json
        else checkpoint_path.parent / "config.json"
    )
    if not config_path.exists():
        raise FileNotFoundError(f"Could not find config json: {config_path}")

    config_data = json.loads(config_path.read_text(encoding="utf-8"))
    cfg = base.train_config_from_dict(config_data)
    if args.train_maps:
        cfg.train_maps = args.train_maps
    if args.device:
        cfg.device = args.device
    if args.num_envs > 0:
        cfg.num_envs = args.num_envs
    if args.max_steps > 0:
        cfg.max_steps = args.max_steps
    if args.goal_min_component_cells > 0:
        cfg.goal_min_component_cells = args.goal_min_component_cells
    if args.start_num is not None:
        cfg.start_num = args.start_num
    if args.end_num is not None:
        cfg.end_num = args.end_num
    if args.map_prefix is not None:
        cfg.map_prefix = args.map_prefix
    cfg.disable_tqdm = args.disable_tqdm
    return cfg


def sample_snapshot_targets(
    snapshot_count: int,
    min_completion: float,
    max_completion: float,
    rng: np.random.Generator,
) -> list[float]:
    """为单个 episode 采样若干个快照完成率阈值。"""
    if snapshot_count <= 0:
        return []
    lower = max(0.0, min(float(min_completion), 0.999))
    upper = max(lower, min(float(max_completion), 0.999))
    if math.isclose(lower, upper):
        return [lower for _ in range(snapshot_count)]
    targets = rng.uniform(lower, upper, size=snapshot_count)
    targets.sort()
    return [float(target) for target in targets]


def capture_snapshot(
    env,
    env_index: int,
    map_name: str,
    episode_id: int,
    global_step: int,
    snapshot_index: int,
    output_dir: Path,
    rng: np.random.Generator,
    query_angles_per_snapshot: int,
) -> tuple[dict, list[dict]]:
    """抓取单个并行环境当前时刻的离线快照。"""
    scenario = env.scenario
    built_map = np.array(scenario.built_map[env_index], copy=True)
    agent = scenario.world.agents[0]
    robot_pos = (
        agent.state.pos[env_index]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    robot_yaw = float(agent.state.rot[env_index].item())
    robot_row, robot_col = scenario._world_to_grid(agent.state.pos[env_index])
    mapping_completion = float(scenario.mapping_completion[env_index].item())

    proposals = build_region_proposals(
        unknown_mask=(built_map == scenario.built_unknown_value),
        robot_row=robot_row,
        robot_col=robot_col,
        min_component_cells=scenario.goal_min_component_cells,
        built_map=built_map,
        built_free_value=scenario.built_free_value,
    )
    occupancy_tensor = build_occupancy_tensor(
        built_map=built_map,
        robot_row=robot_row,
        robot_col=robot_col,
        background_value=scenario.built_background_value,
        unknown_value=scenario.built_unknown_value,
        free_value=scenario.built_free_value,
        occupied_value=scenario.built_occupied_value,
    )
    sample_features = build_sample_features(
        map_shape=built_map.shape,
        robot_row=robot_row,
        robot_col=robot_col,
        robot_yaw=robot_yaw,
        mapping_completion=mapping_completion,
    )
    candidate_feature_matrix = build_candidate_feature_matrix(
        proposals=proposals,
        map_shape=built_map.shape,
        robot_row=robot_row,
        robot_col=robot_col,
        robot_yaw=robot_yaw,
        num_trackable_cells=scenario.num_trackable_cells,
    )
    candidate_masks = np.zeros(
        (len(proposals), built_map.shape[0], built_map.shape[1]),
        dtype=np.uint8,
    )
    for proposal_index, proposal in enumerate(proposals):
        candidate_masks[proposal_index, proposal.rows, proposal.cols] = 1

    snapshot_id = (
        f"{Path(map_name).stem}_ep{episode_id:05d}"
        f"_step{global_step:06d}_snap{snapshot_index:06d}"
    )
    snapshot_dir = output_dir / "snapshots"
    preview_dir = output_dir / "previews"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    snapshot_file = snapshot_dir / f"{snapshot_id}.npz"
    preview_file = preview_dir / f"{snapshot_id}.png"

    np.savez_compressed(
        snapshot_file,
        built_map=built_map.astype(np.int16),
        occupancy_tensor=occupancy_tensor.astype(np.float32),
        candidate_masks=candidate_masks.astype(np.uint8),
        candidate_features=candidate_feature_matrix.astype(np.float32),
        sample_features=sample_features.astype(np.float32),
    )

    preview = render_snapshot_preview(
        built_map=built_map,
        proposals=proposals,
        robot_row=robot_row,
        robot_col=robot_col,
        background_value=scenario.built_background_value,
        unknown_value=scenario.built_unknown_value,
        free_value=scenario.built_free_value,
        occupied_value=scenario.built_occupied_value,
        title=f"{Path(map_name).name} | comp={mapping_completion:.3f}",
    )
    Image.fromarray(preview).save(preview_file)

    snapshot_row = {
        "snapshot_id": snapshot_id,
        "snapshot_file": str(snapshot_file),
        "preview_file": str(preview_file),
        "map_name": Path(map_name).name,
        "episode_id": int(episode_id),
        "global_step": int(global_step),
        "mapping_completion": float(mapping_completion),
        "robot_row": int(robot_row),
        "robot_col": int(robot_col),
        "robot_pos_world": [float(robot_pos[0]), float(robot_pos[1])],
        "robot_yaw_world": float(robot_yaw),
        "num_candidates": int(len(proposals)),
    }
    sample_rows = build_pseudo_label_rows(
        snapshot_id=snapshot_id,
        snapshot_file=snapshot_file,
        preview_file=preview_file,
        map_name=Path(map_name).name,
        proposals=proposals,
        map_shape=built_map.shape,
        robot_row=robot_row,
        robot_col=robot_col,
        robot_yaw=robot_yaw,
        query_angles_per_snapshot=query_angles_per_snapshot,
        rng=rng,
        min_angle_score=float(scenario.goal_min_angle_score),
        angle_weight=float(scenario.goal_angle_weight),
        distance_weight=float(scenario.goal_distance_weight),
        size_weight=float(scenario.goal_size_weight),
    )
    return snapshot_row, sample_rows


def resolve_train_maps(cfg: base.TrainConfig) -> list[str]:
    """按编号范围解析用于生成数据的地图列表。"""
    train_map_files = base.select_numbered_map_files(
        map_files=cfg.train_maps,
        start_num=cfg.start_num,
        end_num=cfg.end_num,
        map_prefix=cfg.map_prefix,
    )
    if not train_map_files:
        train_map_files = base.normalize_map_files(cfg.train_maps)
    if not train_map_files:
        raise ValueError(f"No maps found under {cfg.train_maps}")
    return train_map_files


def main():
    """离线意图数据集生成入口。"""
    args = parse_args()
    cfg = load_base_config(args)

    checkpoint_path = Path(args.checkpoint)
    base_output_dir = Path(args.output_dir)
    run_timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = base_output_dir / run_timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    config_payload = {
        "checkpoint": str(checkpoint_path),
        "resolved_config": cfg.__dict__,
        "generator_args": vars(args),
    }
    (output_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(cfg.device)
    train_map_files = resolve_train_maps(cfg)

    model, actor_network, _, _, _ = base.build_modules(cfg, device)
    base.load_checkpoint(checkpoint_path, model=model, optimizer=None)
    model.eval()

    snapshot_manifest_rows: list[dict] = []
    sample_manifest_rows: list[dict] = []
    dataset_summary = {
        "output_dir": str(output_dir),
        "maps": [],
        "total_snapshots": 0,
        "total_samples": 0,
    }

    total_snapshot_budget = max(1, len(train_map_files) * args.snapshots_per_map)
    progress = None
    if tqdm is not None and not args.disable_tqdm:
        progress = tqdm(
            total=total_snapshot_budget,
            desc="intent_dataset",
            leave=True,
            dynamic_ncols=True,
        )

    snapshot_global_index = 0
    try:
        for map_index, map_file in enumerate(train_map_files):
            env = base.make_single_map_env(
                map_file=map_file,
                cfg=cfg,
                device=str(device),
                num_envs=cfg.num_envs,
                seed=cfg.seed + map_index,
            )
            current_obs = base.extract_agent_obs(env.reset())
            episode_ids = list(range(cfg.num_envs))
            next_episode_id = cfg.num_envs
            target_lists = [
                sample_snapshot_targets(
                    snapshot_count=args.snapshots_per_episode,
                    min_completion=args.snapshot_min_completion,
                    max_completion=args.snapshot_max_completion,
                    rng=rng,
                )
                for _ in range(cfg.num_envs)
            ]
            target_indices = [0 for _ in range(cfg.num_envs)]
            map_steps = 0
            map_saved_snapshots = 0

            try:
                while (
                    map_saved_snapshots < args.snapshots_per_map
                    and map_steps < args.max_total_steps_per_map
                ):
                    action = base.deterministic_action(actor_network, current_obs, device)
                    base.set_policy_control_context(env, action)
                    next_obs_raw, _, done_raw, _ = env.step([action])
                    current_obs = base.extract_agent_obs(next_obs_raw)
                    map_steps += 1
                    completion_tensor = env.scenario.mapping_completion.detach().cpu()

                    for env_index in range(cfg.num_envs):
                        while (
                            map_saved_snapshots < args.snapshots_per_map
                            and target_indices[env_index] < len(target_lists[env_index])
                            and float(completion_tensor[env_index].item())
                            >= float(target_lists[env_index][target_indices[env_index]])
                        ):
                            snapshot_row, sample_rows = capture_snapshot(
                                env=env,
                                env_index=env_index,
                                map_name=map_file,
                                episode_id=episode_ids[env_index],
                                global_step=map_steps,
                                snapshot_index=snapshot_global_index,
                                output_dir=output_dir,
                                rng=rng,
                                query_angles_per_snapshot=args.query_angles_per_snapshot,
                            )
                            snapshot_manifest_rows.append(snapshot_row)
                            sample_manifest_rows.extend(sample_rows)
                            map_saved_snapshots += 1
                            snapshot_global_index += 1
                            target_indices[env_index] += 1

                            progress_row = {
                                "event": "snapshot_saved",
                                "map_name": Path(map_file).name,
                                "map_index": map_index,
                                "map_saved_snapshots": map_saved_snapshots,
                                "total_saved_snapshots": len(snapshot_manifest_rows),
                                "total_saved_samples": len(sample_manifest_rows),
                                "mapping_completion": snapshot_row["mapping_completion"],
                                "num_candidates": snapshot_row["num_candidates"],
                            }
                            print(json.dumps(progress_row, ensure_ascii=False))
                            if progress is not None:
                                progress.update(1)
                                progress.set_postfix(
                                    map=Path(map_file).stem,
                                    comp=f"{snapshot_row['mapping_completion']:.3f}",
                                    cand=snapshot_row["num_candidates"],
                                )

                    done_flags = done_raw.detach().to(dtype=torch.bool)
                    reset_obs = base.reset_done_envs(env, done_flags)
                    if reset_obs is not None:
                        current_obs = reset_obs
                    for env_index in range(cfg.num_envs):
                        if bool(done_flags[env_index].item()):
                            episode_ids[env_index] = next_episode_id
                            next_episode_id += 1
                            target_lists[env_index] = sample_snapshot_targets(
                                snapshot_count=args.snapshots_per_episode,
                                min_completion=args.snapshot_min_completion,
                                max_completion=args.snapshot_max_completion,
                                rng=rng,
                            )
                            target_indices[env_index] = 0
            finally:
                base.close_env(env)

            dataset_summary["maps"].append(
                {
                    "map_name": Path(map_file).name,
                    "saved_snapshots": int(map_saved_snapshots),
                    "max_total_steps_reached": bool(
                        map_steps >= args.max_total_steps_per_map
                    ),
                    "steps_used": int(map_steps),
                }
            )
    finally:
        if progress is not None:
            progress.close()

    dataset_summary["total_snapshots"] = int(len(snapshot_manifest_rows))
    dataset_summary["total_samples"] = int(len(sample_manifest_rows))
    write_jsonl(output_dir / "snapshot_manifest.jsonl", snapshot_manifest_rows)
    write_jsonl(output_dir / "manifest.jsonl", sample_manifest_rows)
    (output_dir / "summary.json").write_text(
        json.dumps(dataset_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(dataset_summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

# 运行示例（基于已经训练好的 autonomy 模型生成意图数据）
# python .\generate_intent_dataset.py --checkpoint ".\runs_autonomy\2026-03-22_21-13-50\auto_explore_best.pt" --output_dir ".\intent_datasets" --device cuda --snapshots_per_map 64 --snapshots_per_episode 3 --query_angles_per_snapshot 24
#
# 说明
# 这个脚本是“离线数据生成”，不是训练脚本，因此当前没有 resume 概念。
# 如果中途停止，通常重新指定同一个 autonomy checkpoint 再生成一份新数据即可。
