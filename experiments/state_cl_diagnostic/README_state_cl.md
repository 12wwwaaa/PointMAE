# 状态转移感知持续学习：服务器部署说明

部署日期：2026-11-17。执行机器：`lxw@192.168.219.251`（swiftlab）。

本轮最后核验状态：7个分支均完成100步，已开始original分支完整累计六类评估，其他分支按队列继续。尚无完整AUROC对比，不能据此宣布性能提升。原训练/模型/数据/评估源码的SHA256与预检时一致。

## 当前部署

- 新增独立工具：`tools/state_cl_utils.py`、`tools/train_val_state_cl.py`、`tools/test_state_cl.py`、`tools/summarize_state_cl.py`。
- 启动脚本：`experiments/state_cl_diagnostic/run_state_cl.sh`。
- 实验目录：`/data/lxw/C3DAD/experiments/state_cl_diagnostic/run_20261117_b`。
- 总启动日志：`/data/lxw/C3DAD/experiments/state_cl_diagnostic/launcher_20261117_b.log`。
- 使用实际空闲的物理GPU4，环境`/data/lxw/ENTER/envs/CL3AD`。部署时GPU0–3均有其他计算进程。
- 父检查点：`experiments/real3d_ewc_v2/checkpoints_ewc_v2_3_3_3_3/task_1_last.pth.tar`。
- 未覆盖v1/v2、原始`uniad.py`或旧结果。

第一轮`run_20261117_a`被预算检查主动停止：完整教师输出加完整特征超过64MiB。失败日志保留。当前b版本保留完整8192-token输入、坐标，以及固定64位置的教师输出/各层响应。

## 已验证

CPU KAA层级检查：原/新前向值、状态、当前写入梯度一致；只读与虚拟写入不永久修改状态；二次求解的一阶残差约3.33e-16。

真实点云重建网络检查：原/新输出和Wq/Wk梯度最大差异为0；只读前向保持状态与RNG；恢复相同模型/RNG快照后下一优化步精确重放。此检查不等于已在每个分支做完真实进程中断恢复测试。

三种重要性估计均检查：模型参数、S与RNG在估计前后不发生持久变化。

| 估计 | 覆盖参数张量数 | Wk张量数 |
|---|---:|---:|
| 固定状态读取 | 64 | 0 |
| 同云虚拟写入 | 130 | 24 |
| 不同云写入后读取 | 130 | 24 |

这证明静态输出与写入—读取条件过程的梯度依赖不同，不代表新估计已改善真实检测性能。

旧正常memory：3条完整特征记录，共38,043,648字节；采样响应目标2,654,208字节；合计40,697,856字节，约38.8MiB，低于64MiB预算。不包含EWC锚点/重要性、当前任务特征缓存、临时教师与模型；这些额外开销不能声称免费。

## 实验边界

这是Task1末轮检查点分支出来的100步Task2机制诊断。采用固定Task1末轮教师、缓存的冻结主干特征，并在所有组省略原RPP无梯度项的额外计算，因此不是旧v2轨迹的精确继续，也不是完整500轮或四阶段主结果。

各分支相同初始化、RNG、当前输入顺序、旧正常memory及历史读取次数。保留原teacher参数/状态插值，分别记录插值和KAA写入造成的S漂移。freeze_s覆盖两种持久状态写入；write_only在teacher插值后恢复参数，仅作诊断。统一不使用测试指标逐步调参。

分支：original、ewc、freeze_s、write_only、small_beta、response、write_ewc。response是静态EWC配合历史响应状态约束；write_ewc使用不同正常云配对的写入感知重要性。lambda采用预先指定的1000用于首轮诊断，不宣称不同估计具有相同有效正则强度；后续必须增加强度匹配与Wk均匀L2对照。

每组100步完成后，顺序调用原完整评估器测试Task1和Task2累计6类，包括原点级插值、平滑和物体分数聚合。所有新checkpoint/指标存独立目录。第三个“历史异常分数间隔”模块尚未加入，待机制结果支持后实施。

## 查看进度

总进度：

```bash
tail -f ~/C3DAD/experiments/state_cl_diagnostic/launcher_20261117_b.log
```

各分支步数及已有指标：

```bash
/data/lxw/ENTER/envs/CL3AD/bin/python ~/C3DAD/tools/summarize_state_cl.py ~/C3DAD/experiments/state_cl_diagnostic/run_20261117_b
```

训练日志示例：

```bash
tail -f ~/C3DAD/experiments/state_cl_diagnostic/run_20261117_b/train-write_ewc.log
```

评估日志示例：

```bash
tail -f ~/C3DAD/experiments/state_cl_diagnostic/run_20261117_b/eval-original.log
```

文件未出现表示队列尚未到该阶段。退出tail用Ctrl+C，不会停止后台实验。

部分依赖会预先配置logging，使原评估器的INFO进度没有出现在日志。汇总工具的`evaluated_files`列直接统计已写出的测试样本结果，适用于这种情况；出现`complete`表示该分支metrics.json已生成。结果合并期间文件可能已清除而指标尚未写完，不能仅凭文件数短暂消失判定失败。

## 产物与恢复

每分支：`train.jsonl`、每10步原子更新的`latest.pth.tar`、最终`last.pth.tar`、正常输出漂移`diagnostic.json`，以及评估完成后的`metrics.json`。全局`importance_summary.json`记录逐参数重要性统计，`verification.json`记录真实模型检查，`protocol.json`记录预算与实验口径。

训练driver在相同源码、父检查点、准备数据和超参下可从本分支latest恢复；已经有last时拒绝覆盖。shell队列遇错停止，不无限重试；当前shell是首次完整执行入口，不是自动恢复整个prepare/verify/评估流程的通用调度器。若中途失败，先检查具体日志，再显式恢复对应阶段；不能直接重跑整个脚本覆盖已有准备数据。

长时间评估是已启动的服务器后台任务，SSH断开后继续。当前落地内容不包含永久自动监控、自动调参或完整多数据集训练。
