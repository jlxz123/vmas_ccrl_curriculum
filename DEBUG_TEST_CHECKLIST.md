# 训练稳定性调试测试清单

## 目的

用最小可控方案定位训练不稳定的来源，重点检查三件事：

1. 状态空间是否有表征错误或死特征。
2. 当前动作空间是否与全向车运动学不匹配。
3. 奖励是否过于复杂，导致优化目标不稳定。

## 记录规则

- 每完成一项测试，就直接在该项下面补充 `测试结果`。
- 结果记录至少包含：
  - 实验日期
  - 运行命令
  - 关键配置
  - 关键现象
  - 初步结论
- 如果某项失败，不删除记录，直接补充下一轮修正测试。

## 固定调试基线

除非某个测试项明确要求改动，否则默认使用以下基线：

- 单地图
- 单 stage
- 固定出生点
- 关闭随机初始化
- 关闭 mixed-map curriculum
- 关闭 goal / intent 注入
- 先不改 PPO 算法
- 优先看单 seed 是否能稳定上升，再看多 seed

## 预检查：调试模式 Smoke Test

### 目标

确认新增的本地调试开关可以正常工作：

- 关闭 eval
- 关闭 W&B / TensorBoard
- 本地打印关键训练指标
- 保留本地 `metrics.csv` 和 `stage_latest.pt`

### 测试结果

- 实验日期：2026-04-02
- 运行命令：

```bash
/home/CNS2026163084/miniconda3/envs/lxy/bin/python train_torchrl_ccrl_ccppo.py \
  --stage_name smoke_debug \
  --stage_index 1 \
  --train_maps CCRLMaps/train_map_l1.npy \
  --device cpu \
  --num_envs_per_map 2 \
  --eval_num_envs 2 \
  --max_steps 20 \
  --rollout_length 4 \
  --minibatch_size 8 \
  --ppo_epochs 1 \
  --max_total_updates 2 \
  --checkpoint_every_updates 1 \
  --debug_fast \
  --console_log_interval_updates 1 \
  --output_root /tmp/vmas_ccrl_debug_runs \
  --wandb_mode disabled \
  --no-use_tensorboard \
  --no-random_init_pose
```

- 关键配置：
  - 单地图
  - CPU
  - 2 个并行环境
  - 2 个 update
  - `debug_fast` 开启
- 关键现象：
  - 训练成功运行结束
  - 终端按 update 打印了本地 JSON 指标
  - 没有触发 eval
  - 输出目录中保留了 `metrics.csv`、`stage_latest.pt`、`stage_u1.pt`、`stage_u2.pt`
  - `summary.json` 正常生成
- 初步结论：
  - 新增的调试开关工作正常，可以作为后续快速本地实验入口
- 环境备注：
  - 使用了现有 conda 环境 `lxy`
  - 为补齐当前仓库依赖，在该环境中安装了 `scikit-image`、`tensordict`、`torchrl`、`vmas`
  - 安装过程中 `imageio` 升级到 `2.37.3`，与该环境中已有的 `internnav` 包声明版本不一致；当前仓库测试不受影响，但后续若复用该环境跑 `InternNav`，需要单独注意

### 补充测试结果：矢量化后 smoke 复检

- 实验日期：2026-04-02
- 运行命令：

```bash
/home/CNS2026163084/miniconda3/envs/vmas_ccrl_debug/bin/python train_torchrl_ccrl_ccppo.py \
  --stage_name smoke_after_vec \
  --stage_index 1 \
  --train_maps CCRLMaps/train_map_l1.npy \
  --device cuda \
  --num_envs_per_map 8 \
  --eval_num_envs 2 \
  --max_steps 32 \
  --rollout_length 16 \
  --minibatch_size 64 \
  --ppo_epochs 1 \
  --max_total_updates 1 \
  --checkpoint_every_updates 0 \
  --debug_fast \
  --console_log_interval_updates 1 \
  --output_root /tmp/vmas_ccrl_smoke_after_vec \
  --minimal_reward \
  --action_mode continuous_vx_vy \
  --n_lidar_rays 36 \
  --lidar_angle_start_deg -180 \
  --lidar_angle_end_deg 180
```

- 关键配置：
  - CUDA
  - 8 个并行环境
  - 连续 `vx, vy`
  - 36 线 360 度雷达
  - `minimal_reward`
- 关键结果：
  - 训练正常结束
  - `elapsed_sec = 0.1769`
  - `fps = 723.61`
  - `reward_step_mean = 0.1411`
  - `mapping_completion_mean = 0.0968`
  - `collision_flag_rate = 0.0`
- 初步结论：
  - 当前工作树在“连续全向动作 + 36 线雷达 + 最小奖励”配置下可以正常起训
  - 这轮改动没有引入新的启动级错误

---

## 测试 1：状态空间静态审计

### 目标

确认当前输入的语义和实现一致，没有明显错误表征。

### 要检查的点

- `s_map` 的 shape、数值范围、非零分布是否符合预期。
- `s_sensor` 的 7 维含义是否正确。
- goal 相关通道在主线训练里是否长期为零或接近常量。
- reset 后和 step 后的观测是否连续、稳定、无异常跳变。

### 验收标准

- 能明确写出每一维/每一通道的含义。
- 能确认哪些特征当前主线根本没在用。
- 没有 NaN / Inf / 明显错位编码。

### 测试结果

- 实验日期：2026-04-02
- 检查方式：
  - 单地图 `CCRLMaps/train_map_l1.npy`
  - 单环境
  - 固定出生点
  - CPU
  - reset 后读取一次观测，再用固定动作 `forward=[1, 0]` 连续推进 5 步
- 关键结果：
  - `s_map.shape = (1, 4, 32, 32)`
  - `s_sensor.shape = (1, 7)`
  - `s_map` 和 `s_sensor` 全部为有限值，没有出现 NaN / Inf
  - reset 时 `s_sensor = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]`
  - 前 5 步内 `s_sensor` 的前 5 维随运动正常变化，后 2 维 `goal_active / goal_progress` 始终为 0
  - `s_map` 各通道取值如下：
    - 通道 0：`{0.0, 0.5, 1.0}`
    - 通道 1：`{0.0, 1/3, 2/3, 1.0}`
    - 通道 2：`{0.0}`
    - 通道 3：`{0.0}`
  - 前 5 步内：
    - 通道 0 和通道 1 会随探索推进缓慢变化
    - 通道 2 和通道 3 始终全 0
- 初步结论：
  - 当前状态编码本身没有发现明显实现错误，数值范围和离散编码与代码设计一致
  - 主线 staged 训练里，goal 相关的 2 个图通道和 `s_sensor` 里的 2 个 goal 量属于死特征
  - 因此当前对策略真正有用的状态，基本可以视为：
    - 全局探索图
    - 局部占据图
    - 机器人本体状态 `cos/sin(theta), vx, vy, omega`

---

## 测试 2：最小基线训练可过拟合性

### 目标

验证当前训练管线在最简单设置下能否稳定学习。

### 配置

- 单地图
- 固定出生点
- 当前动作空间不改
- 当前状态空间不改
- 奖励先只保留：
  - 进展奖励 `delta mapping_completion`
  - 碰撞惩罚 `collision penalty`

### 验收标准

- reward 和 completion 不应长时间先升后大幅回落。
- 至少在单地图上可以稳定提升到明显高于随机策略。

### 测试结果

- 实验日期：2026-04-02
- 使用环境：
  - 新建 conda 环境 `vmas_ccrl_debug`
  - 路径：`/home/CNS2026163084/miniconda3/envs/vmas_ccrl_debug`
- 运行命令：

```bash
/home/CNS2026163084/miniconda3/envs/vmas_ccrl_debug/bin/python train_torchrl_ccrl_ccppo.py \
  --stage_name test2_min_reward \
  --stage_index 1 \
  --train_maps CCRLMaps/train_map_l1.npy \
  --device cpu \
  --num_envs_per_map 4 \
  --eval_num_envs 2 \
  --max_steps 100 \
  --rollout_length 16 \
  --minibatch_size 64 \
  --ppo_epochs 2 \
  --max_total_updates 30 \
  --checkpoint_every_updates 0 \
  --debug_fast \
  --console_log_interval_updates 5 \
  --output_root /tmp/vmas_ccrl_debug_runs_t2 \
  --map_done_reward 0.0 \
  --no_progress_penalty 0.0 \
  --collision_penalty -0.5 \
  --no-random_init_pose
```

- 关键配置：
  - 单地图 `train_map_l1.npy`
  - 固定出生点
  - 关闭 eval / W&B / TensorBoard
  - 奖励仅保留：
    - 进展奖励 `delta mapping_completion`
    - 碰撞惩罚 `collision_penalty`
  - 去掉：
    - `map_done_reward`
    - `idle penalty`
- 关键结果：
  - 共运行 30 个 update，训练稳定完成，没有数值异常
  - `rollout/mapping_completion_mean`：
    - 首次：`0.1260`
    - 最后：`0.1729`
    - 最大：`0.1729`
    - 平均：`0.1572`
  - `rollout/reward_step_mean`：
    - 首次：`0.0202`
    - 最后：`0.0000`
  - `rollout/collision_flag_rate`：
    - 首次：`0.0`
    - 最后：`0.0`
  - `rollout/episodes_completed_total`（最后）：`16`
  - `rollout/episode_return_mean`（最后）：`1.5607`
  - `rollout/episode_length_mean`（最后）：`100.0`
  - 最后一个 update 的动作分布：
    - `forward_frac = 0.0`
    - `turn_left_frac = 1.0`
    - `turn_right_frac = 0.0`
    - `forward_left_frac = 0.0`
    - `forward_right_frac = 0.0`
- 关键现象：
  - completion 在早期有小幅提升，但很快卡在约 `0.173`
  - reward 后期接近 0，说明策略几乎不再获得新的探索进展
  - 没有碰撞，但也没有继续扩张探索
  - 策略末期塌缩成“始终左转”
- 初步结论：
  - 最简奖励下，训练过程本身是稳定的，但当前动作空间/动力学设定很可能让策略落入低水平局部最优
  - 没有出现你担心的那种“先明显上升再明显崩掉”的数值不稳定；更像是“学到一个无效但稳定的坏策略”
  - 下一步优先级应转到动作空间，而不是先继续折腾奖励

### 修正测试：离散动作 + 随机 rollout 采样

- 实验日期：2026-04-02
- 运行命令：

```bash
/home/CNS2026163084/miniconda3/envs/vmas_ccrl_debug/bin/python train_torchrl_ccrl_ccppo.py \
  --stage_name test2_discrete_stochastic \
  --stage_index 1 \
  --train_maps CCRLMaps/train_map_l1.npy \
  --device cpu \
  --num_envs_per_map 4 \
  --eval_num_envs 2 \
  --max_steps 100 \
  --rollout_length 16 \
  --minibatch_size 64 \
  --ppo_epochs 2 \
  --max_total_updates 30 \
  --checkpoint_every_updates 0 \
  --debug_fast \
  --console_log_interval_updates 5 \
  --output_root /tmp/vmas_ccrl_debug_runs_t2b \
  --map_done_reward 0.0 \
  --no_progress_penalty 0.0 \
  --collision_penalty -0.5 \
  --no-random_init_pose \
  --stochastic_rollout_actions
```

- 关键结果：
  - `rollout/mapping_completion_mean`：
    - 首次：`0.1308`
    - 最后：`0.1717`
    - 最大：`0.1812`
    - 平均：`0.1645`
  - `rollout/reward_step_mean`：
    - 首次：`0.0341`
    - 最后：`0.0265`
  - `rollout/collision_flag_rate`（最后）：`0.0`
  - `rollout/episodes_completed_total`（最后）：`22`
  - `rollout/episode_return_mean`（最后）：`2.0125`
  - `rollout/episode_length_mean`（最后）：`79.14`
  - 最后一个 update 的动作分布：
    - `forward_frac = 0.2031`
    - `turn_left_frac = 0.1563`
    - `turn_right_frac = 0.2656`
    - `forward_left_frac = 0.2031`
    - `forward_right_frac = 0.1719`
- 关键现象：
  - 打开随机 rollout 后，离散动作不再塌成“始终左转”
  - 动作分布保持多样化，completion 最高到 `0.1812`
  - 这一结果同时好于：
    - 原始离散确定性 rollout 基线（最高 `0.1729`）
    - 连续 `vx/vy` + 随机 rollout（最高 `0.1465`）
- 初步结论：
  - rollout 默认确定性动作确实是一个真实问题，修正后离散基线显著变强
  - 在当前观测和传感结构不变的前提下，连续 `vx/vy` 目前仍然不如离散动作

### 修正测试：官方 collector 默认路径（离散动作）

- 实验日期：2026-04-02
- 运行命令：

```bash
/home/CNS2026163084/miniconda3/envs/vmas_ccrl_debug/bin/python train_torchrl_ccrl_ccppo.py \
  --stage_name test6_collector_default_discrete \
  --stage_index 1 \
  --train_maps CCRLMaps/train_map_l1.npy \
  --device cpu \
  --num_envs_per_map 4 \
  --eval_num_envs 2 \
  --max_steps 100 \
  --rollout_length 16 \
  --minibatch_size 64 \
  --ppo_epochs 2 \
  --max_total_updates 30 \
  --checkpoint_every_updates 0 \
  --debug_fast \
  --console_log_interval_updates 5 \
  --output_root /tmp/vmas_ccrl_debug_runs_t6 \
  --map_done_reward 0.0 \
  --no_progress_penalty 0.0 \
  --collision_penalty -0.5 \
  --no-random_init_pose
```

- 关键结果：
  - `rollout_backend = collector`
  - `stochastic_rollout_actions = True`（默认）
  - `rollout/mapping_completion_mean`：
    - 首次：`0.1308`
    - 最后：`0.1631`
    - 最大：`0.1812`
    - 平均：`0.1631`
  - `rollout/reward_step_mean`：
    - 首次：`0.0341`
    - 最后：`0.0199`
  - `rollout/collision_flag_rate`（最后）：`0.0156`
  - `rollout/episodes_completed_total`（最后）：`24`
  - `rollout/episode_return_mean`（最后）：`1.9031`
  - `rollout/episode_length_mean`（最后）：`77.38`
  - 最后一个 update 的动作分布：
    - `forward_frac = 0.1719`
    - `turn_left_frac = 0.1875`
    - `turn_right_frac = 0.2656`
    - `forward_left_frac = 0.2031`
    - `forward_right_frac = 0.1719`
- 关键现象：
  - 官方 collector 路径可以直接跑通，不需要再手写 rollout 才能训练
  - 训练过程稳定，没有再出现“训练期动作默认确定性”的问题
  - 结果和“手写 rollout + 随机采样”非常接近：
    - 峰值相同，都是 `0.1812`
    - 最终值略低于手写随机版（`0.1631` vs `0.1717`）
- 初步结论：
  - 这说明当前阶段里，官方 collector 是可用的，且不会带来明显性能劣化
  - 先前更大的问题仍然是“训练 rollout 默认走成确定性动作”，而不是“必须手写 rollout”

### 补充 Smoke Test：`manual` backend 开关仍可用

- 实验日期：2026-04-02
- 运行命令：

```bash
/home/CNS2026163084/miniconda3/envs/vmas_ccrl_debug/bin/python train_torchrl_ccrl_ccppo.py \
  --stage_name smoke_manual_backend \
  --stage_index 1 \
  --train_maps CCRLMaps/train_map_l1.npy \
  --device cpu \
  --num_envs_per_map 2 \
  --eval_num_envs 1 \
  --max_steps 40 \
  --rollout_length 8 \
  --minibatch_size 16 \
  --ppo_epochs 1 \
  --max_total_updates 1 \
  --checkpoint_every_updates 0 \
  --debug_fast \
  --console_log_interval_updates 1 \
  --output_root /tmp/vmas_ccrl_debug_runs_manual_smoke \
  --map_done_reward 0.0 \
  --no_progress_penalty 0.0 \
  --collision_penalty -0.5 \
  --no-random_init_pose \
  --rollout_backend manual
```

- 关键结果：
  - 1 个 update 正常完成
  - `rollout/mapping_completion_mean = 0.1250`
  - `rollout/reward_step_mean = 0.0308`
- 初步结论：
  - 手写 rollout 逻辑已经被保留下来，切换开关可正常工作
  - 后续如果要继续对比 collector / manual，两条路径都可以直接复用

### 修正测试：连续 `vx/vy` + 360° 观测 + 最简奖励

- 实验日期：2026-04-02
- 代码改动：
  - 新增激光扫描角度超参数 `--lidar_angle_start_deg / --lidar_angle_end_deg`
  - `AutoExplore` 在整圈 `360°` 时改成 `np.linspace(..., endpoint=False)`，避免 `-180°` 和 `180°` 重复同一根射线
  - 新增 `--minimal_reward` 开关：
    - 保留 `global exploration progress reward`
    - 保留 `collision penalty`
    - 置零 `goal progress / goal approach / goal done / map done / idle / intervention`
- 运行命令：

```bash
/home/CNS2026163084/miniconda3/envs/vmas_ccrl_debug/bin/python train_torchrl_ccrl_ccppo.py \
  --stage_name test7_omni_vxvy_360_minimal \
  --stage_index 1 \
  --train_maps CCRLMaps/train_map_l1.npy \
  --device cpu \
  --num_envs_per_map 4 \
  --eval_num_envs 2 \
  --max_steps 100 \
  --rollout_length 16 \
  --minibatch_size 64 \
  --ppo_epochs 2 \
  --max_total_updates 30 \
  --checkpoint_every_updates 0 \
  --debug_fast \
  --console_log_interval_updates 5 \
  --output_root /tmp/vmas_ccrl_debug_runs_t7 \
  --no-random_init_pose \
  --action_mode continuous_vx_vy \
  --n_lidar_rays 360 \
  --lidar_angle_start_deg -180 \
  --lidar_angle_end_deg 180 \
  --minimal_reward
```

- 关键结果：
  - `action_mode = continuous_vx_vy`
  - `n_lidar_rays = 360`
  - `lidar_angle_start_deg = -180`
  - `lidar_angle_end_deg = 180`
  - `minimal_reward = True`
  - `rollout/mapping_completion_mean`：
    - 首次：`0.1738`
    - 最后：`0.1827`
    - 最大：`0.1894`
    - 平均：`0.1798`
  - `rollout/reward_step_mean`：
    - 首次：`0.0103`
    - 最后：`0.0049`
  - `rollout/collision_flag_rate`（最后）：`0.0`
  - `rollout/episodes_completed_total`（最后）：`16`
  - `rollout/episode_return_mean`（最后）：`0.3591`
  - `rollout/episode_length_mean`（最后）：`99.0`
  - 连续动作幅度（最后）：
    - `abs_vx_mean = 0.5368`
    - `abs_vy_mean = 0.5008`
- 关键现象：
  - 相比之前的连续 `vx/vy` + 随机 rollout 基线（最高 `0.1465`），这组提升明显
  - 说明连续动作本身不是完全不可学；此前更大的问题在于：
    - 观测视野只有前向 `180°`
    - 奖励/训练设置不够简化
  - 这组训练没有再塌缩成“几乎不动”的小漂移
- 初步结论：
  - `continuous vx/vy + 360° + minimal reward` 是一个更合理的连续动作调试基线
  - 但还不能单独说明“连续动作已经优于离散动作”，还需要在同样观测/奖励下做离散对照

### 对照测试：离散动作 + 360° 观测 + 最简奖励

- 实验日期：2026-04-02
- 运行命令：

```bash
/home/CNS2026163084/miniconda3/envs/vmas_ccrl_debug/bin/python train_torchrl_ccrl_ccppo.py \
  --stage_name test7b_discrete_360_minimal \
  --stage_index 1 \
  --train_maps CCRLMaps/train_map_l1.npy \
  --device cpu \
  --num_envs_per_map 4 \
  --eval_num_envs 2 \
  --max_steps 100 \
  --rollout_length 16 \
  --minibatch_size 64 \
  --ppo_epochs 2 \
  --max_total_updates 30 \
  --checkpoint_every_updates 0 \
  --debug_fast \
  --console_log_interval_updates 5 \
  --output_root /tmp/vmas_ccrl_debug_runs_t7b \
  --no-random_init_pose \
  --action_mode discrete_diff_drive \
  --n_lidar_rays 360 \
  --lidar_angle_start_deg -180 \
  --lidar_angle_end_deg 180 \
  --minimal_reward
```

- 关键结果：
  - `rollout/mapping_completion_mean`：
    - 首次：`0.1798`
    - 最后：`0.2252`
    - 最大：`0.2302`
    - 平均：`0.2113`
  - `rollout/reward_step_mean`：
    - 首次：`0.0332`
    - 最后：`0.0196`
  - `rollout/collision_flag_rate`（最后）：`0.0156`
  - `rollout/episodes_completed_total`（最后）：`23`
  - `rollout/episode_return_mean`（最后）：`1.8231`
  - `rollout/episode_length_mean`（最后）：`77.70`
  - 最后一个 update 的动作分布：
    - `forward_frac = 0.2188`
    - `turn_left_frac = 0.1563`
    - `turn_right_frac = 0.2031`
    - `forward_left_frac = 0.2188`
    - `forward_right_frac = 0.2031`
- 关键现象：
  - 在相同 `360° + minimal reward` 条件下，离散动作仍然明显强于连续 `vx/vy`
  - 对比连续动作：
    - 连续最高 `0.1894`
    - 离散最高 `0.2302`
  - 因此这次提升并不能归因于“改成全向连续动作”；更大概率是：
    - 360° 观测明显有帮助
    - 奖励简化明显有帮助
- 初步结论：
  - 当前代码和 PPO 设置下，**连续 `vx/vy` 还不是最佳动作空间**
  - 现阶段最强的组合是：
    - 离散动作
    - 360° 观测
    - 最简奖励
  - 如果后续还要继续推进连续动作，优先级更像是：
    - 调连续动作分布参数化 / scale
    - 再看是否需要进一步改动力学或归一化

---

## 测试 3：状态空间裁剪

### 目标

验证当前状态里是否存在无用甚至有害的特征。

### 计划

对比以下两组：

- A: 当前完整状态
- B: 仅保留
  - 全局探索通道
  - 局部占据图通道
  - 机器人本体状态 `cos/sin(theta), vx, vy, omega`

### 验收标准

- 如果 B 比 A 更稳定，说明当前额外状态存在冗余或干扰。
- 如果 B 明显更差，再回头检查被删除部分是否提供了必要信息。

### 测试结果

- Pending

---

## 测试 4：当前动作空间合理性验证

### 目标

确认当前 5 离散动作是否足以支持任务，且不会因为运动学不匹配导致学习困难。

### 要检查的点

- 当前动作是否本质上是差速式控制而不是全向控制。
- 机器人是否存在“明明应该能平移侧向，但策略做不到”的情况。
- 当前动作空间是否导致大量无效绕行、抖动或局部卡死。

### 验收标准

- 能回答“当前动作空间是否足以支撑简单任务”。
- 能判断是否必须切换到全向车动作定义。

### 测试结果

- Pending

---

## 测试 5：全向车动作空间设计评审

### 目标

在不立即改代码的前提下，先确定后续应该采用的最简全向动作设计。

### 候选方案

- 方案 A：离散动作，二维平移方向 + 可选旋转
- 方案 B：连续动作 `[vx, vy, omega]`
- 方案 C：离散化的 `[vx, vy, omega]` 模板集合

### 评审标准

- 是否符合全向底盘物理含义
- 是否便于 PPO 学习
- 是否便于和当前代码对接

### 当前倾向

- 待讨论，初步倾向连续动作 `[vx, vy, omega]`

### 测试结果

- 实验日期：2026-04-02
- 运行命令：

```bash
/home/CNS2026163084/miniconda3/envs/vmas_ccrl_debug/bin/python train_torchrl_ccrl_ccppo.py \
  --stage_name test3_continuous_vxvy \
  --stage_index 1 \
  --train_maps CCRLMaps/train_map_l1.npy \
  --device cpu \
  --num_envs_per_map 4 \
  --eval_num_envs 2 \
  --max_steps 100 \
  --rollout_length 16 \
  --minibatch_size 64 \
  --ppo_epochs 2 \
  --max_total_updates 30 \
  --checkpoint_every_updates 0 \
  --debug_fast \
  --console_log_interval_updates 5 \
  --output_root /tmp/vmas_ccrl_debug_runs_t3 \
  --map_done_reward 0.0 \
  --no_progress_penalty 0.0 \
  --collision_penalty -0.5 \
  --no-random_init_pose \
  --action_mode continuous_vx_vy
```

- 关键配置：
  - 单地图 `train_map_l1.npy`
  - 固定出生点
  - 关闭 eval / W&B / TensorBoard
  - 奖励仅保留：
    - 进展奖励 `delta mapping_completion`
    - 碰撞惩罚 `collision_penalty`
  - 动作空间改为连续 `vx, vy`
- 关键结果：
  - 连续 `vx/vy` 动作链路本地 smoke test 正常，通过了 `policy -> env.step`
  - 共运行 30 个 update，训练稳定完成，没有数值异常
  - `rollout/mapping_completion_mean`：
    - 首次：`0.1210`
    - 最后：`0.1241`
    - 最大：`0.1243`
    - 平均：`0.1232`
  - `rollout/reward_step_mean`：
    - 首次：`0.000276`
    - 最后：`0.0`
  - `rollout/collision_flag_rate`（最后）：`0.0`
  - `rollout/episodes_completed_total`（最后）：`16`
  - `rollout/episode_return_mean`（最后）：`0.0762`
  - `rollout/episode_length_mean`（最后）：`100.0`
  - 最后一个 update 的动作统计：
    - `vx_mean = -0.0084`
    - `vy_mean = 0.0247`
    - `abs_vx_mean = 0.0084`
    - `abs_vy_mean = 0.0247`
    - `scale_vx_mean = 0.9750`
    - `scale_vy_mean = 0.9751`
- 关键现象：
  - 训练过程稳定，但几乎没有学到有效探索
  - completion 只比初始值略微上升，很快停在约 `0.124`
  - 策略后期塌成非常小的单一平移偏置，不是大范围全向探索
  - 该结果明显弱于测试 2 的离散基线（离散基线最高约 `0.173`）
- 初步结论：
  - “只把动作改成连续 `vx, vy`”在当前代码结构下不够，问题不只是离散化本身
  - 当前更像是：
    - 动作改了，但观测/传感逻辑仍强依赖朝向
    - 去掉 `omega` 后，现有前向激光雷达与固定朝向设定限制了可探索性
  - 下一步若继续保留全向控制，更合理的最简方向应优先二选一：
    - 方案 A：改为连续 `[vx, vy, omega]`
    - 方案 B：继续只用 `[vx, vy]`，但把感知改成不依赖朝向的 360° 观测

### 补充发现：当前 PPO rollout 默认是确定性动作

- 实验日期：2026-04-02
- 检查方式：
  - 单环境
  - 连续 `vx/vy` 策略
  - 同一观测上连续调用 3 次策略
- 关键结果：
  - 3 次得到的 `action` 与 `actor_loc` 完全相同
  - 没有发生随机采样
- 初步结论：
  - 当前 rollout 默认在走确定性动作，而不是标准 PPO 常见的随机采样动作
  - 这会直接影响探索，属于需要单独控制的重要实现细节

### 修正测试：连续 `vx/vy` + 随机 rollout 采样

- 实验日期：2026-04-02
- 运行命令：

```bash
/home/CNS2026163084/miniconda3/envs/vmas_ccrl_debug/bin/python train_torchrl_ccrl_ccppo.py \
  --stage_name test3_continuous_vxvy_stochastic \
  --stage_index 1 \
  --train_maps CCRLMaps/train_map_l1.npy \
  --device cpu \
  --num_envs_per_map 4 \
  --eval_num_envs 2 \
  --max_steps 100 \
  --rollout_length 16 \
  --minibatch_size 64 \
  --ppo_epochs 2 \
  --max_total_updates 30 \
  --checkpoint_every_updates 0 \
  --debug_fast \
  --console_log_interval_updates 5 \
  --output_root /tmp/vmas_ccrl_debug_runs_t3b \
  --map_done_reward 0.0 \
  --no_progress_penalty 0.0 \
  --collision_penalty -0.5 \
  --no-random_init_pose \
  --action_mode continuous_vx_vy \
  --stochastic_rollout_actions
```

- 关键结果：
  - `rollout/mapping_completion_mean`：
    - 首次：`0.1289`
    - 最后：`0.1391`
    - 最大：`0.1465`
    - 平均：`0.1373`
  - `rollout/reward_step_mean`：
    - 首次：`0.0242`
    - 最后：`-0.00257`
  - `rollout/collision_flag_rate`（最后）：`0.0156`
  - `rollout/episodes_completed_total`（最后）：`17`
  - `rollout/episode_return_mean`（最后）：`0.6245`
  - `rollout/episode_length_mean`（最后）：`96.88`
  - 最后一个 update 的动作统计：
    - `vx_mean = -0.0390`
    - `vy_mean = -0.0700`
    - `abs_vx_mean = 0.5306`
    - `abs_vy_mean = 0.5027`
    - `loc_vx_mean = -0.1362`
    - `loc_vy_mean = 0.0057`
- 关键现象：
  - 打开随机 rollout 后，连续动作的探索幅度明显变大，不再是接近 0 的小漂移
  - completion 相比“确定性 rollout 的连续 `vx/vy`”明显提升
  - 但最高 completion 仍只有约 `0.1465`，还是低于测试 2 的离散基线 `0.173`
- 初步结论：
  - “rollout 默认不采样”确实是一个真实问题，修正后结果立刻改善
  - 但即便修正探索，当前连续 `vx/vy` 方案仍未超过离散基线
  - 因此目前更稳妥的判断是：
    - 训练困难里确实有“探索实现”问题
    - 同时也仍然存在“只控 `vx/vy` 与现有观测结构不完全匹配”的问题

---

## 测试 6：奖励函数最简化验证

### 目标

确认复杂奖励是否是训练不稳定的主要来源。

### 对比方案

- A: 最简奖励
  - 进展奖励
  - 碰撞惩罚
- B: 最简奖励 + 成功终止奖励
- C: 原始奖励

### 验收标准

- 如果 A 最稳定，说明奖励复杂度过高。
- 如果 A 学不会、B 学会，则说明终点奖励仍有必要。
- 如果 C 最差，说明当前奖励设计存在明显干扰项。

### 测试结果

- Pending

---

## 测试 7：最终最小稳定方案定稿

### 目标

在前面测试基础上，确定后续正式修改的最小方案。

### 输出内容

- 最终保留哪些状态
- 最终采用什么动作空间
- 最终采用什么奖励
- 哪些旧机制先下线

### 测试结果

- Pending

### 补充测试：大并行训练验证（连续 `vx/vy` + 36 线雷达 + 最简奖励）

- 实验日期：2026-04-02
- 运行命令：

```bash
/home/CNS2026163084/miniconda3/envs/vmas_ccrl_debug/bin/python train_torchrl_ccrl_ccppo.py \
  --stage_name test9b_omni_vxvy_36_minimal_big_u2 \
  --stage_index 1 \
  --train_maps CCRLMaps/train_map_l1.npy \
  --device cuda \
  --num_envs_per_map 256 \
  --eval_num_envs 2 \
  --max_steps 1000 \
  --rollout_length 1000 \
  --minibatch_size 16384 \
  --ppo_epochs 4 \
  --max_total_updates 2 \
  --checkpoint_every_updates 0 \
  --debug_fast \
  --console_log_interval_updates 1 \
  --output_root /tmp/vmas_ccrl_debug_runs_t9b \
  --no-random_init_pose \
  --action_mode continuous_vx_vy \
  --n_lidar_rays 36 \
  --lidar_angle_start_deg -180 \
  --lidar_angle_end_deg 180 \
  --minimal_reward \
  --rollout_backend collector
```

- 关键配置：
  - 单地图 `train_map_l1.npy`
  - `256` 个并行环境
  - 每个 episode 最大 `1000` 步
  - 每次 rollout 收集 `256 * 1000 = 256000` 帧
  - 每个 rollout 做 `4` 轮 PPO epoch
  - 连续动作 `vx, vy`
  - `36` 线 `360°` 激光
  - 最简奖励：只保留进展奖励和碰撞惩罚
  - 关闭 eval / W&B / TensorBoard
- 关键结果：
  - 训练成功完成 `2` 个 update，没有再出现 collector 整批上 GPU 的 OOM
  - 总训练时长：`1483.05s`，约 `24分43秒`
  - 第 1 个 update：
    - `frames = 256000`
    - `elapsed_sec = 717.75`
    - `rollout/reward_step_mean = 0.00980`
    - `rollout/mapping_completion_mean = 0.18659`
    - `rollout/episode_return_mean = 4.79046`
    - `rollout/episode_length_mean = 787.78`
    - `rollout/episode_success_rate = 0.0`
    - `rollout/episode_collision_rate = 0.47`
  - 第 2 个 update：
    - `frames = 512000`
    - `elapsed_sec = 1483.05`
    - `rollout/reward_step_mean = 0.01151`
    - `rollout/mapping_completion_mean = 0.20290`
    - `rollout/episode_return_mean = 5.28512`
    - `rollout/episode_length_mean = 466.36`
    - `rollout/episode_success_rate = 0.0`
    - `rollout/episode_collision_rate = 0.96`
  - 两个 update 合计完成 episode 数：`911`
- 关键现象：
  - reward、mapping completion、episode return 都有小幅上升
  - success rate 在两个 update 上都保持 `0`
  - episode collision rate 明显上升，从 `0.47` 升到 `0.96`
  - episode length 明显下降，说明 agent 更快结束 episode，但并不是以成功方式结束
- 初步结论：
  - `连续 vx/vy + 36线 + 最简奖励` 在大 batch 下可以稳定训练，但当前学到的主要不是“成功完成任务”
  - 更像是策略在加快碰撞 / 失败终止，同时拿到了一些局部进展奖励
  - 如果后续继续沿这条线改，优先级应放在：
    - 约束或重塑碰撞相关行为
    - 检查连续动作尺度是否过大
    - 重新平衡 progress reward 与 collision penalty

### 补充修正：环境运行期全量矢量化

- 实验日期：2026-04-02
- 修正内容：
  - 将运行期 `built_map / goal_region_mask / lidar cache / local patch` 全部改为 torch tensor
  - 移除 rollout 期间大部分 `cpu().numpy()` 和 `for env_index in range(batch_dim)` 热路径
  - 激光可见域缓存改为 batch ray marching
  - 建图更新改为 batch mask scatter
  - `s_map` 四个通道改为 batch patch / pooling
  - 网格碰撞检测改为 batch 线段采样
  - 保持当前奖励语义不变：dense progress reward + collision penalty
- 大配置测速命令：

```bash
/home/CNS2026163084/miniconda3/envs/vmas_ccrl_debug/bin/python train_torchrl_ccrl_ccppo.py \
  --stage_name bench_vec_256x1000_u1 \
  --stage_index 1 \
  --train_maps CCRLMaps/train_map_l1.npy \
  --device cuda \
  --num_envs_per_map 256 \
  --eval_num_envs 2 \
  --max_steps 1000 \
  --rollout_length 1000 \
  --minibatch_size 16384 \
  --ppo_epochs 4 \
  --max_total_updates 1 \
  --checkpoint_every_updates 0 \
  --debug_fast \
  --console_log_interval_updates 1 \
  --output_root /tmp/vmas_ccrl_vec_bench \
  --no-random_init_pose \
  --action_mode continuous_vx_vy \
  --n_lidar_rays 36 \
  --lidar_angle_start_deg -180 \
  --lidar_angle_end_deg 180 \
  --minimal_reward \
  --rollout_backend collector
```

- 速度对比：
  - 旧版本第 1 个 update：
    - `collect_sec = 685.73`
    - `update_sec = 32.02`
    - `elapsed_sec = 717.75`
    - `fps = 356.67`
  - 新版本第 1 个 update：
    - `collect_sec = 15.15`
    - `update_sec = 32.89`
    - `elapsed_sec = 48.04`
    - `fps = 5328.74`
  - 提升幅度：
    - 总耗时约提升 `14.94x`
    - rollout 收集约提升 `45.25x`
- 复测训练命令：

```bash
/home/CNS2026163084/miniconda3/envs/vmas_ccrl_debug/bin/python train_torchrl_ccrl_ccppo.py \
  --stage_name test10_vec_omni_vxvy_36_minimal_u2 \
  --stage_index 1 \
  --train_maps CCRLMaps/train_map_l1.npy \
  --device cuda \
  --num_envs_per_map 256 \
  --eval_num_envs 2 \
  --max_steps 1000 \
  --rollout_length 1000 \
  --minibatch_size 16384 \
  --ppo_epochs 4 \
  --max_total_updates 2 \
  --checkpoint_every_updates 0 \
  --debug_fast \
  --console_log_interval_updates 1 \
  --output_root /tmp/vmas_ccrl_vec_runs_t10 \
  --no-random_init_pose \
  --action_mode continuous_vx_vy \
  --n_lidar_rays 36 \
  --lidar_angle_start_deg -180 \
  --lidar_angle_end_deg 180 \
  --minimal_reward \
  --rollout_backend collector
```

- 复测结果：
  - 总时长：`95.22s`
  - 第 1 个 update：
    - `collect_sec = 15.18`
    - `update_sec = 32.55`
    - `mapping_completion_mean = 0.18662`
    - `episode_return_mean = 4.79505`
    - `episode_success_rate = 0.0`
    - `episode_collision_rate = 0.47`
  - 第 2 个 update：
    - `collect_sec = 13.87`
    - `update_sec = 33.62`
    - `mapping_completion_mean = 0.22529`
    - `episode_return_mean = 7.46588`
    - `episode_success_rate = 0.0`
    - `episode_collision_rate = 0.22`
- 初步结论：
  - 训练速度问题的主因确实是作者自定义 scenario 的非矢量化实现，不是 PPO 本身
  - 在运行期改为 torch batch 后，大并行训练恢复到了符合 VMAS 预期的速度量级
  - 奖励和成功率问题仍然独立存在，需要继续单独调
