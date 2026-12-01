# 四阶段基线已启动

运行目录：`/data/lxw/C3DAD/experiments/real3d_geometry_cl/runs/sequential_seed42_v1`

启动时 PID：3529702。物理 GPU：0，按用户明确要求选择。GPU 0 当时已有约 1595 MiB 占用，现有进程未作修改。首次观察到正式训练完成 Task 1 的 7 个 epoch，global_step=84。

方法为新架构的顺序训练基线，尚未加入 EWC、回放或候选创新模块。冻结的标准注意力 PointMAE 加无持久状态的潜变量掩码重建器，从新重建器初始化开始。

固定 seed=42；四阶段新增类别数为 [3,3,3,3]；每阶段12份正常训练点云；每阶段500个 epoch，即6000次更新，总24000次更新。AdamW，lr=1e-4，weight_decay=1e-4，clip_max_norm=0.1；优化器状态跨阶段延续。

训练时仅缓存当前阶段的冻结特征，缓存使用骨干代码、预训练权重和输入点云哈希校验；训练当前阶段时不调用旧类别的缓存。这不是回放。测试点云未用于训练，阶段末固定权重接受累计评估，不按测试集选最佳 epoch。

每10个 epoch 原子保存权重、优化器、任务位置与随机数状态。中断后需重新运行启动脚本，--resume auto 从最近检查点继续；nohup 保证断开 SSH 后进程继续，脚本没有实现进程崩溃后的自动重启。锁用于阻止同一目录的重复训练。

## 启动前通过的验证

`preflight.json` 对应 protocol_id：
`a60e0a4e605d950a3d228884de48d41875b83e7dd35849fb85aff8703c37a6f4`。

- 元数据的新增类别互斥、累计测试集包含关系、正常训练标签、训练/测试文件名不重叠及数据文件存在性检查。
- 真实当前阶段训练特征上，从检查点恢复后下一整轮的损失、模型参数、优化器、任务位置和 CPU/CUDA/Python/NumPy RNG 与连续执行完全一致。
- 人工小样本的原始点映射、平均池化、AUROC方向及恒定分数处理。
- 两阶段累计评估入口、旧/新类别分组及CSV输出，评估缓存恢复无需再次前向。
- 骨干在训练中没有更新。

正式训练新初始化，不使用预检优化出的重建器权重。预检没有使用真实测试集指标。

## SSH 查看

```bash
tail -n 20 -f ~/C3DAD/experiments/real3d_geometry_cl/runs/sequential_seed42_v1/train.log
```

Ctrl+C 退出查看日志，不会停止后台训练。

```bash
pgrep -afu lxw '[p]ython.*train_val_geometry_cl.py'
nvidia-smi
```

恢复：

```bash
bash ~/C3DAD/experiments/real3d_geometry_cl/run_sequential.sh
```

## 输出

- `latest.pth.tar`：最近一次可恢复检查点。
- `task_N_last.pth.tar`：第N阶段训练结束权重。
- `metrics_task_N.json`：第N阶段结束的分类别、按原任务分组、旧/新类别及累计平均 AUROC。
- `stage_summary.csv`：阶段×已学任务的检测/定位指标，可用于分析抗遗忘。
- `complete.json`：四阶段全部完成后生成。

评估使用最近分组中心的分数映射回原始点，再做kernel=511的零填充平均池化；对象分数取平滑后最大值；每类别对象/点AUROC，然后等权类别平均。不计算分类头准确率。源代码和输入权重/训练点云/元数据的哈希记录在protocol.json中。

后续用相同新架构、预处理和训练预算建立 EWC/回放对照。新旧架构结果不可单凭差值归因持续学习算法，因为骨干特征层、注意力、CLS token 和配准均发生变化。
