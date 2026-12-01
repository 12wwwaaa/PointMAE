# Real3D-AD 实验交接

代码基于 C3DAD 提交 `6a4fde5f7fbefc313619fbf2179a2390220dd874`，包含服务器上的顺序重建、EWC v1/v2 和状态更新诊断。上游安装说明和 MIT 许可证随仓库保留。 [上游说明](C3DAD-upstream.md)

## 安装和数据

使用 Linux、NVIDIA GPU 和 Python 3.8。历史实验环境使用 PyTorch 1.13.0+cu117，依赖安装包含 PointNet2 和 KNN CUDA 扩展。 [环境记录](../experiments/real3d_ewc_v2/environment_v2.txt)

Real3D-AD 数据由 Real3D-AD 作者发布，采用 CC BY 4.0。原始 PCD 压缩包按字节分卷。训练数据的 `real3D_down` 是从原始点云下采样得到的派生数据。将两个目录放在同一父目录。 [数据来源](https://github.com/M-3LAB/Real3D-AD) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

下载包和配套 SHA-256 清单按文件列在 GitHub Releases。 [交接附件](https://github.com/12wwwaaa/PointMAE/releases)

在分卷和 `SHA256SUMS` 的下载目录运行：

```bash
sha256sum -c SHA256SUMS
cat Real3D-AD-PCD.zip.part-* > Real3D-AD-PCD.zip
unzip Real3D-AD-PCD.zip
tar -xzf real3D_down.tar.gz
```

也可从原作者获取原始数据，并用仓库根目录的下采样脚本重建训练数据。

```bash
python downsample_pcd.py --radl3d_path /path/to/datasets/Real3D-AD-PCD
```

把官方 `modelnet_8k.pth` 放到仓库根目录下的 `pretrain_ckp/`。历史权重的 SHA-256 为 `e8158ff52954566535af15003f88e005b5d842c751e015f063f5746602ce7f4e`。 [预训练权重](https://github.com/Pang-Yatian/Point-MAE/releases/download/main/modelnet_8k.pth)

## 实验入口

| 实验 | 代码 | 配置及输出 |
| --- | --- | --- |
| 标准 Point-MAE + 掩码重建 | [train_val_geometry_cl.py](../tools/train_val_geometry_cl.py) | [real3d_geometry_cl](../experiments/real3d_geometry_cl/) |
| EWC v1 | [train_val_ewc.py](../tools/train_val_ewc.py) | [real3d_ewc](../experiments/real3d_ewc/) |
| EWC v2 和零惩罚对照 | [train_val_ewc_v2.py](../tools/train_val_ewc_v2.py) | [real3d_ewc_v2](../experiments/real3d_ewc_v2/) |
| 状态更新七分支诊断 | [train_val_state_cl.py](../tools/train_val_state_cl.py) | [state_cl_diagnostic](../experiments/state_cl_diagnostic/) |

历史配置保留原运行的机器路径。迁移时将数据根目录和启动脚本里的 Python 路径改为当前机器的实际位置。重跑顺序实验时请复制 `config.sequential.v2.yaml`，把 `dataset.data_dir` 改为绝对路径，并给 `output_dir` 和 `cache_dir` 指定新目录。从仓库根目录运行：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
  python tools/train_val_geometry_cl.py \
  --config experiments/real3d_geometry_cl/config.local.yaml --resume none
```

Release 的归档从仓库根目录解包，内部保留原相对路径。恢复检查点时应核对原运行的配置、权重和数据指纹。变更路径或代码后，训练脚本的恢复校验可能要求新建运行目录。

| 归档 | 内容 |
| --- | --- |
| `geometry-checkpoints.tar.gz` | 四阶段顺序重建 v2 及伪缺陷对照权重 |
| `geometry-earlier-checkpoints.tar.gz` | 顺序重建 v1 和浅层特征对照权重 |
| `ewc-v1.tar.gz.part-*` | EWC v1 权重 |
| `ewc-v2.tar.gz.part-*`、`c3dad-control.tar.gz.part-*` | EWC v2 和零惩罚对照的正式实验权重 |
| `state-diagnostic.tar.gz.part-*` | 状态更新诊断各分支权重 |
| `c3dad-original-checkpoints.tar.gz` | 本地第一轮 C3D-AD 基线权重 |
| `recovery-artifacts.tar.gz.part-*` | 恢复测试、代码快照和复现日志 |
| `evaluation-cache.tar.gz.part-*` | 历史评估热图与训练特征缓存 |

下载同一归档的全部分卷，按文件名顺序拼接。以下以 EWC v2 为例，其他分卷使用同样的方式。

```bash
cat ewc-v2.tar.gz.part-* | tar -xz -C /path/to/PointMAE
```

## 当前状态

四阶段对照和小试数据见实验记录。下一项未完成验证是固定 C3D-AD 的权重与任务划分，对真实类别选模板、自动选模板和无配准做 Task 1 对照。 [实验记录](experiment-progress.md)
