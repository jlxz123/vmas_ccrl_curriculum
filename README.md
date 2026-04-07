# VMAS CCRL 分阶段训练项目

这个项目是一个独立、可直接运行的 VMAS 探索训练工程，目标是围绕 `CCRLMaps/` 里的 `.npy` 地图完成底层控制训练、手动 staged 课程训练、checkpoint 可视化和人工键盘控制可视化。

当前项目约束如下：

- 只使用当前文件夹内的内容，不依赖外部旧工程。
- 地图格式使用 `CCRLMaps/` 下的 CCRL `.npy` 地图。
- 控制模型固定为单一的 `32x32 + ResBlock` 网络。
- 离散动作空间固定为 5 个动作：`forward`、`turn_left`、`turn_right`、`forward_left`、`forward_right`。
- 自主探索阶段已经去掉无效的 block 类奖励，其他训练与奖励逻辑不做额外改动。
- 多地图并行训练使用单个 mixed-map batched VMAS 环境，不再对不同地图做 Python `for` 循环 rollout。
- 当前仓库只覆盖底层控制；意图相关训练入口保留，但不作为当前主流程。

## 目录说明

```text
.
|-- CCRLMaps/                          # CCRL 地图文件
|-- auto_explore_scenario.py           # VMAS 场景定义
|-- ccrl_map_utils.py                  # 地图 split / manifest 工具
|-- discrete_action_space.py           # 离散动作空间定义
|-- intent_region.py                   # 意图区域相关工具
|-- intent_selector_utils.py           # 意图选择工具
|-- map_manifest.json                  # 地图 split 元数据
|-- region_explorer_models.py          # 固定 32x32 控制模型
|-- train_torchrl_region_explorer.py   # 共享训练底座
|-- train_torchrl_autonomy.py          # 单地图/传统自主探索入口
|-- train_torchrl_intent_finetune.py   # 意图微调入口
|-- train_torchrl_ccrl_base.py         # 手动 staged 多地图训练底座
|-- train_torchrl_ccrl_ccppo.py        # 推荐入口：手动 staged CCRL 训练
|-- train_torchrl_ccrl_cppo.py         # 同一 staged 引擎的别名入口
|-- train_torchrl_ccrl_ppo.py          # 同一 staged 引擎的别名入口
|-- visualize_auto_explore_checkpoint.py
`-- visualize_manual_control.py        # 键盘手动控制可视化
```

## 环境安装

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 当前推荐训练流程

当前推荐的是手动 staged 训练，不再使用自动解锁地图的 curriculum 流程。

一个 stage 的基本规则如下：

1. 你手动指定本阶段要训练的地图列表 `--train_maps`。
2. `--train_maps` 里最后一张图视为当前阶段最新 / 最难地图，它使用 `--num_envs_per_map` 个并行环境。
3. 更早的地图按 `--env_count_decay` 逐级衰减并行数，并且不会低于 `--min_num_envs_per_map`。
4. 所有选中的地图会一起组成一个 mixed-map batched VMAS 环境。
5. 每次先 rollout `rollout_length` 步，再做一次 PPO 更新，这记为 `1` 个 update。
6. 每隔 `eval_interval_updates` 次 update 做一次评估。
7. 如果最近 `stage_eval_window` 次评估里，最新地图的完成率均值达到 `stage_completion_threshold`，本 stage 自动结束。

补充说明：

- `--random_init_pose` 现在只影响训练环境。
- 所有 `eval` 都固定初始位置与初始朝向，不再随 `--random_init_pose` 改变。
- 当 `eval_maps` 包含多张图时，评估会按地图逐张执行；每张图内部仍使用 `eval_num_envs` 个并行环境。
- `--eval_maps` 必须包含当前 stage 最新加入的那张训练图，因为 stage 切换只看这张图是否过线。
8. 每个 stage 都会生成独立的输出目录，因此每个 stage 在 W&B 中也是独立 run。

默认参数下，如果你把最新地图并行数设为 `64`，那么不同阶段的训练并行分配会自动变成：

- 二阶段：`map1=32, map2=64`
- 三阶段：`map1=16, map2=32, map3=64`
- 四阶段：`map1=8, map2=16, map3=32, map4=64`
- 五阶段：`map1=4, map2=8, map3=16, map4=32, map5=64`

## 推荐命令

### 第一阶段：只训第 1 张图

```powershell
python .\train_torchrl_ccrl_ccppo.py `
  --stage_name s1_map1 `
  --stage_index 1 `
  --train_maps .\CCRLMaps\train_map_l1.npy `
  --eval_maps .\CCRLMaps\train_map_l1.npy `
  --device cuda `
  --num_envs_per_map 64 `
  --env_count_decay 2.0 `
  --min_num_envs_per_map 1 `
  --eval_num_envs 32 `
  --max_steps 1500 `
  --rollout_length 128 `
  --eval_interval_updates 10 `
  --stage_eval_window 5 `
  --stage_completion_threshold 0.80 `
  --wandb_mode online `
  --no-use_tensorboard `
  --no-random_init_pose
```

### 第二阶段：加载第一阶段 best，训练前两张图

```powershell
python .\train_torchrl_ccrl_ccppo.py `
  --stage_name s2_map1_map2 `
  --stage_index 2 `
  --train_maps .\CCRLMaps\train_map_l1.npy .\CCRLMaps\train_map_l2.npy `
  --eval_maps .\CCRLMaps\train_map_l1.npy .\CCRLMaps\train_map_l2.npy `
  --init_checkpoint .\runs_ccrl_stage\<s1时间戳>\model\stage_best.pt `
  --device cuda `
  --num_envs_per_map 64 `
  --env_count_decay 2.0 `
  --min_num_envs_per_map 1 `
  --eval_num_envs 32 `
  --max_steps 1500 `
  --rollout_length 128 `
  --eval_interval_updates 10 `
  --stage_eval_window 5 `
  --stage_completion_threshold 0.80 `
  --wandb_mode online `
  --no-use_tensorboard `
  --no-random_init_pose
```

### 同一阶段断点续训

```powershell
python .\train_torchrl_ccrl_ccppo.py `
  --stage_name s2_map1_map2 `
  --stage_index 2 `
  --train_maps .\CCRLMaps\train_map_l1.npy .\CCRLMaps\train_map_l2.npy `
  --eval_maps .\CCRLMaps\train_map_l1.npy .\CCRLMaps\train_map_l2.npy `
  --resume_checkpoint .\runs_ccrl_stage\<s2时间戳>\model\stage_latest.pt `
  --device cuda `
  --num_envs_per_map 64 `
  --env_count_decay 2.0 `
  --min_num_envs_per_map 1 `
  --eval_num_envs 32 `
  --max_steps 1500 `
  --rollout_length 128 `
  --eval_interval_updates 10 `
  --stage_eval_window 5 `
  --stage_completion_threshold 0.80 `
  --wandb_mode online `
  --no-use_tensorboard `
  --no-random_init_pose
```

## 输出目录

每个 stage 的输出都保存在：

```text
runs_ccrl_stage/<stage_name>__<timestamp>/
```

其中会包含：

- `config.json`
- `selected_maps.json`
- `metrics.csv`
- `summary.json`
- `model/stage_latest.pt`
- `model/stage_best.pt`
- `model/stage_u*.pt`
- `tensorboard/`（如果启用）

## 最终日志版本

`metrics.csv`、TensorBoard、W&B 使用同一套字段。当前最终版会包含三种记录：

- `record/type=train`
- `record/type=eval`
- `record/type=stage_end`

### 时间与阶段字段

- `time/frames`
- `time/global_update`
- `time/elapsed_sec`
- `time/fps`
- `time/collect_sec`
- `time/update_sec`
- `time/eval_sec`
- `stage/name`
- `stage/index`
- `stage/selected_map_count`
- `stage/total_train_env_count`
- `stage/eval_window`
- `stage/completion_threshold`
- `stage/window_completion_mean`
- `stage/latest_map_window_completion_mean`
- `stage/latest_map_key`
- `stage/latest_map_name`
- `stage/mastered`
- `stage/best_completion_mean`
- `stage/best_latest_map_completion`
- `stage/best_update`
- `stage/stop_reason`
- `stage/final_update`
- `stage/final_frames`
- `stage/final_elapsed_sec`

### 训练 rollout 指标

- `rollout/reward_step_mean`
- `rollout/reward/global_progress_mean`
- `rollout/reward/map_done_mean`
- `rollout/reward/idle_mean`
- `rollout/reward/clearance_mean`
- `rollout/reward/clearance_penalty_mean`
- `rollout/reward/clearance_improvement_mean`
- `rollout/reward/collision_mean`
- `rollout/mapping_completion_mean`
- `rollout/nearest_obstacle_distance_mean`
- `rollout/known_obstacle_distance_mean`
- `rollout/collision_flag_rate`
- `rollout/policy/entropy_mean`
- `rollout/policy/max_prob_mean`
- `rollout/action/linear_mean`
- `rollout/action/angular_mean`
- `rollout/action/abs_linear_mean`
- `rollout/action/abs_angular_mean`
- `rollout/action/forward_frac`
- `rollout/action/turn_left_frac`
- `rollout/action/turn_right_frac`
- `rollout/action/forward_left_frac`
- `rollout/action/forward_right_frac`

### 训练 episode 统计

- `rollout/episodes_completed_in_update`
- `rollout/episodes_completed_total`
- `rollout/episode_return_mean`
- `rollout/episode_return_median`
- `rollout/episode_return_std`
- `rollout/episode_length_mean`
- `rollout/episode_length_median`
- `rollout/episode_length_std`
- `rollout/episode_success_rate`
- `rollout/episode_collision_rate`
- `rollout/episode_final_completion_mean`

### PPO 更新指标

- `train/loss/policy`
- `train/loss/value`
- `train/loss/entropy`
- `train/loss/total`
- `train/loss/anchor_kl`
- `train/policy/approx_kl`
- `train/policy/anchor_kl_mean`
- `train/policy/clip_fraction`
- `train/policy/entropy_mean`
- `train/policy/ess`
- `train/policy/ratio_mean`
- `train/policy/ratio_std`
- `train/value/explained_variance`
- `train/value/value_clip_fraction`
- `train/value/pred_mean`
- `train/value/target_mean`
- `train/advantage/mean`
- `train/advantage/std`
- `train/return/mean`
- `train/return/std`
- `train/grad/global_norm`
- `train/update/applied_minibatches`
- `train/update/expected_minibatches`
- `train/update/skipped`

### 评估指标

- `eval/episodes`
- `eval/episode_return_mean`
- `eval/episode_return_median`
- `eval/episode_return_std`
- `eval/episode_length_mean`
- `eval/episode_length_median`
- `eval/episode_length_std`
- `eval/success_rate`
- `eval/final_completion_mean`
- `eval/final_completion_median`
- `eval/latest_map_completion`
- `eval/collision_rate`
- `eval/mean_steps_to_success`
- `stage/new_best`

### 每张地图的分项指标

训练和评估都会记录每张地图的分项字段，例如：

- `stage/per_map/<map_key>/train_env_count`
- `stage/per_map/<map_key>/best_eval_completion`
- `rollout/per_map/<map_key>/reward_step_mean`
- `rollout/per_map/<map_key>/mapping_completion_mean`
- `rollout/per_map/<map_key>/episode_return_mean`
- `rollout/per_map/<map_key>/episode_success_rate`
- `eval/per_map/<map_key>/episode_return_mean`
- `eval/per_map/<map_key>/episode_length_mean`
- `eval/per_map/<map_key>/success_rate`
- `eval/per_map/<map_key>/final_completion_mean`
- `eval/per_map/<map_key>/collision_rate`

### 超参数字段

除了动态训练指标，日志中还会持续写入当前和目标超参数，方便你在 W&B 里直接看调度过程：

- `hparam/learning_rate`
- `hparam/base_learning_rate`
- `hparam/final_learning_rate`
- `hparam/learning_rate_anneal_updates`
- `hparam/entropy_coef`
- `hparam/base_entropy_coef`
- `hparam/final_entropy_coef`
- `hparam/entropy_anneal_updates`
- `hparam/ppo_clip`
- `hparam/base_ppo_clip`
- `hparam/final_ppo_clip`
- `hparam/ppo_clip_anneal_updates`
- `hparam/anchor_kl_coef`
- `hparam/final_anchor_kl_coef`
- `hparam/anchor_kl_anneal_updates`
- `hparam/value_coef`
- `hparam/max_grad_norm`
- `hparam/effective_batch_size`
- `hparam/gamma`
- `hparam/gae_lambda`
- `hparam/rollout_length`
- `hparam/minibatch_size`
- `hparam/ppo_epochs`
- `hparam/num_envs_per_map`
- `hparam/newest_map_num_envs`
- `hparam/env_count_decay`
- `hparam/min_num_envs_per_map`
- `hparam/known_obstacle_clearance_threshold`
- `hparam/known_obstacle_clearance_penalty_scale`
- `hparam/known_obstacle_clearance_improvement_reward_scale`
- `hparam/known_obstacle_clearance_improvement_clip`
- `hparam/eval_num_envs`
- `hparam/max_steps`

## 训练时重点看什么

如果策略在往好的方向学，通常会看到下面这些现象：

- `eval/final_completion_mean` 整体上升，阶段内不会长期卡在很低值。
- `eval/success_rate` 跟着上升，而不是 completion 上去但 success 长期为 0。
- `rollout/episode_return_mean` 和 `eval/episode_return_mean` 不要求完全同步，但中长期趋势应一起变好。
- `train/policy/entropy_mean` 缓慢下降，而不是很早塌到接近 0。
- `train/policy/approx_kl` 不能长期接近 0，也不能经常突然飙很大。
- `train/policy/clip_fraction` 长期为 0 说明更新太弱，长期过高说明更新太激进。
- `train/value/explained_variance` 应逐渐变好；如果长期很差，critic 往往没学稳。
- `rollout/known_obstacle_distance_mean` 不需要无上限升高，但不应长期贴近很小的危险距离。
- `rollout/reward/clearance_mean` 如果长期明显为负，通常说明策略仍然经常贴墙。
- `rollout/collision_flag_rate` 和 `eval/collision_rate` 应逐步下降。
- `rollout/action/*_frac` 不能长期单动作塌缩，否则通常是在学坏策略。

## 手动控制可视化

```powershell
python .\visualize_manual_control.py `
  --map_file .\CCRLMaps\train_map_l1.npy `
  --device cuda
```

常用参数：

- `--viewer_zoom`：放大或缩小场景视野。
- `--viewer_width` 和 `--viewer_height`：调整窗口大小。
- `--show_mapping_window`：显示局部建图窗口。
- `--random_init_pose`：随机初始位姿。

## checkpoint 可视化

```powershell
python .\visualize_auto_explore_checkpoint.py `
  --run_dir .\runs_ccrl_stage\<timestamp> `
  --checkpoint_name best `
  --map_file .\CCRLMaps\train_map_l1.npy `
  --device cuda
```

## 说明

- `train_torchrl_ccrl_ccppo.py` 是当前推荐入口。
- `train_torchrl_ccrl_cppo.py` 和 `train_torchrl_ccrl_ppo.py` 目前共用同一套 staged 引擎，主要用于保留命名一致性；当前项目建议统一使用 `train_torchrl_ccrl_ccppo.py`。
- 如果你只关心自主探索单图训练，可以继续使用 `train_torchrl_autonomy.py`。
- 如果后面要接入意图相关训练，再基于当前底层控制模型继续扩展，不建议再回到旧工程流程。
- 训练阶段是否随机出生由 `--random_init_pose` 控制；评估阶段始终固定初始位姿。
- 多地图 stage 评估默认按地图逐张执行；例如 `stage3 + eval_num_envs=32` 时，会依次跑 3 次评估，每次都是单张图上的 `32` 个并行环境。
