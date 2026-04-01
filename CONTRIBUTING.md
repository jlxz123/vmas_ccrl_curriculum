# 贡献说明

这个仓库当前的目标非常明确：围绕 `CCRLMaps/` 中的 `.npy` 地图维护一个干净、可复现、可直接运行的 VMAS 探索训练项目。

提交修改时请遵守下面这些约束。

## 基本原则

- 不要把外部旧工程代码直接搬回来。
- 不要在当前文件夹之外引入新的工程依赖。
- 不要重新引入多套控制网络结构；当前只保留固定的 `32x32` 控制模型。
- 不要把不同地图的并行训练退回成 Python `for` 循环 rollout。
- 不要随意改动已经确认保留的奖励项和训练语义。

## 代码修改要求

- 优先保证训练入口、场景逻辑、日志字段和可视化脚本之间的一致性。
- 新增参数时，要同步更新 CLI、`README.md` 和输出配置。
- 删除旧参数或旧流程时，要同步清理文档中的旧命令。
- 输出目录结构、checkpoint 命名和 `metrics.csv` 字段应保持稳定，避免影响续训和分析脚本。

## 提交前自检

至少执行下面这些检查：

```powershell
python -m compileall .
python .\train_torchrl_ccrl_ccppo.py --help
python .\visualize_manual_control.py --help
```

如果修改了训练主流程，建议再补一个最小 smoke test，确认：

- 能正常创建环境。
- 能正常 rollout 和 update。
- 能正常生成 `metrics.csv`、`summary.json` 和 `stage_latest.pt`。

## 文档要求

- 项目对外文档统一使用中文。
- README 中只保留当前有效的推荐流程，不继续维护旧 curriculum 的命令示例。
- 如果日志字段发生变化，必须同步更新 README 中的“最终日志版本”部分。
