# PointMAE for Continual 3D Anomaly Detection

本仓库记录基于 Point-MAE 的三维点云持续异常检测研究。实验在 Real3D-AD 上按 **3 + 3 + 3 + 3** 类逐阶段学习，评估每个阶段对新类的适应以及对旧类的保持。

## 实验进度

| 方法 | Task 1 | Task 2 | Task 3 | Task 4 |
| --- | ---: | ---: | ---: | ---: |
| C3D-AD 论文表 1 | 80.50 | 65.80 | 66.60 | 66.40 |
| 本地 C3D-AD 对照 | 79.81 | 65.85 | 70.36 | 68.27 |
| 本地 C3D-AD + EWC v2 | 78.88 | 66.49 | 70.98 | 68.49 |
| 冻结 Point-MAE + 掩码重建 | 71.16 | 66.70 | 63.13 | 65.49 |

表中为每阶段全部已见类别的对象 AUROC 宏平均（%）。本地结果使用单随机种子和各阶段末轮检查点。两套实现的模板配准与模型结构存在差异。

## 目录

- [models/](models/) 和 [tools/](tools/) 保存模型、训练入口、评估脚本及诊断工具。
- [experiments/](experiments/) 保存 EWC、状态更新诊断和 Point-MAE 实验的配置与运行记录。
- [data/Real3D/1/](data/Real3D/1/) 保存实验使用的类别划分和样本清单。
- [docs/](docs/) 记录实验协议、点级指标、消融与下一轮配准对照。
- [results/](results/) 保存顺序重建的阶段 × 任务指标 CSV，数值以 0 到 1 的比例记录。

## 交接与复现

先按交接指南安装环境、恢复数据和权重，再选择对应的实验入口。当前仓库是进行中的研究快照。 [交接指南](docs/handoff.md)

## 相关工作

- [Point-MAE](https://github.com/Pang-Yatian/Point-MAE)
- [C3D-AD](https://github.com/hzzzzzhappy/C3DAD)
- [Real3D-AD](https://arxiv.org/abs/2309.13226)
