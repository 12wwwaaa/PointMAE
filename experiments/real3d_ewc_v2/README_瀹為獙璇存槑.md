# C3D-AD EWC v2 实验说明

服务器目录：`/data/lxw/C3DAD/experiments/real3d_ewc_v2`。独立 driver/helper 位于仓库 tools/，不覆盖 v1 或原始 baseline。

## 做什么
按类别增量进行四步训练，每步 3 类、12 个正常训练点云；测试累计覆盖已见类别。500 epoch 是每个阶段训练轮数，不是持续学习步数。最终需要“训练阶段 × 原始任务类别组”的表现矩阵及遗忘量。

先运行 v2 控制组（EWC lambda=0），再运行 EWC 组（lambda=1000），只使用 GPU 0。两组固定 seed42、相同类别顺序、模型、优化器、数据和评估频率；开启确定性算法以核验中断恢复。两个实验各四阶段，不能把控制组与 EWC 组称为两个持续学习步骤。

## 为什么改
- 在当前任务结束时估计参数重要性，下一任务不重新读取旧任务完整训练数据。
- checkpoint 保存 task、epoch、phase、模型、优化器、scheduler、全部 RNG、KAA buffers、EWC anchor/importance；每10 epoch与评估后保存，阶段 best/last 分开。
- 修复初始为 None 的 KAA buffer 加载；严格检查未知键、配置和核心源码。
- 手动添加 EWC 梯度后再执行原有裁剪和优化器，避免 DDP 反复标记错误；含 data grad=None 的受约束参数。
- 原子保存、文件锁和存在检查点时拒绝无 resume 覆盖，避免重复启动及误覆盖。

## 指标口径
主报每阶段固定500 epoch的累计物体 AUROC，保留各类物体 AUROC、点级AUROC（旧日志名 pixel-AUROC）和诊断用 cls-ACC。AD 流程不训练独立分类头，不能把其低准确率当作已训练分类器的结论。

每个阶段保存完整类别指标，汇总四乘四下三角矩阵。对旧任务 j 报告：最终遗忘量=max(先前各阶段R[t,j])-R[最终,j]；BWT=R[最终,j]-R[j,j]，对旧任务平均。测试集上选出的 best 只另作诊断，不与固定末轮混用，也不用于反复调 lambda。

## 实验的证据边界
这是“相同 v2 流程关闭/开启 EWC”的对照，尚不能称为论文完全复现。仓库 RPP 返回的最终MSE被detach/no_grad，不产生约束梯度；两组均保留该既有行为。后续阶段ConstrainedSGD(lr=1)、教师插值等行为也保留。KAA缓冲恢复修复及确定性设置与历史运行存在差异，必须明确列出。

参数重要性是batch_size=1下逐样本重建损失梯度平方均值；不宣称精确的概率似然Fisher。单个seed和类别顺序不能支撑统计显著性结论。

## 文件和运行
- `run_pair_v2.sh`：验证准入条件后，在GPU0顺序运行控制与EWC；失败停止，不自动反复重试。
- `formal-pair-gpu0.log`：总进度。
- `formal-control-gpu0.log` / `formal-ewc-gpu0.log`：两组各自训练日志。
- `protocol_v2.json` / `environment_v2.txt` / `frozen_sources_v2/`：划分、数据JSON哈希、代码、预训练权重及环境记录。
- 各组checkpoint目录中的 `metrics.jsonl`：全部类别和阶段评估指标；`continual_summary.json`：最后/最佳口径分列和遗忘矩阵。
- `verification-recovery.log`：完整模型断点重放；`smoke-task3-4.log`：短程跨阶段检查。Smoke只验证流程，不报告AUROC。

断开本地SSH不会停止nohup启动的训练。训练中的恢复以最近已完成epoch检查点为起点，检查点之间尚未保存的epoch需要重跑。
