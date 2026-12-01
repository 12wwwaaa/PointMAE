# C3D-AD 持续学习调研与候选研究方向

调研日期：2026-11-06。本文是第一轮定向调研和实现核查，不是穷尽性系统综述。以下将已读证据、数学推导、待验证假设分开；尚未启动新训练，也未修改服务器训练代码。

## 1. 当前最重要的结论

1. 不应把“源码里没有显式 log”直接判定为“不是负对数似然”。FeatureMSELoss 在固定方差高斯观测假设下与负对数似然等价到一个固定系数和常数。
2. 本地第二版配置 batch_size=1，重要性估计函数还强制检查这一条件，因此跨点云样本的 batch 梯度抵消不适用于该版本。一个点云内部大量 token 的梯度仍会在整云损失中聚合；是否改成逐 token 统计取决于选定的统计观测单位。
3. 经验 Fisher 与模型 Fisher 必须区分。对真实目标的负对数似然梯度求外积，是机器学习中常说的经验 Fisher；对模型输出分布求期望才是模型 Fisher。前者不是后者的一般无偏估计。
4. 源码揭示了更贴近本模型的研究问题：KAA 的历史矩阵 S 是 buffer，通过前向更新并 detach；它不属于 named_parameters()，因此参数 EWC 不直接约束 S 的更新。参数保护与记忆状态保护存在覆盖范围差异。
5. “保护 S 能改善遗忘”目前只是可检验假设。必须先区分参数漂移、状态漂移和二者交互，再决定是否做新模块。
6. Prompt、正交 LoRA、子空间保护、回放、路由均有大量先行工作。把它们简单加到 C3D-AD，不能自动构成新颖性。

## 2. 已核查的代码事实及证据边界

本次读取了本地保存的第二版 helper、driver、配置、实验说明，以及服务器代码快照；在线读取了指定提交中的 criterion_helper.py。服务器当前文件是否与快照完全一致，未在本轮重新联网核验。

### 2.1 重建损失

指定提交 6a4fde5f7fbefc313619fbf2179a2390220dd874 的 utils/criterion_helper.py：

```python
class FeatureMSELoss(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.criterion_mse = nn.MSELoss()
        self.weight = weight

    def forward(self, input):
        return self.criterion_mse(input['feature_rec'], input['feature_align'])
```

来源：https://github.com/hzzzzzhappy/C3DAD/blob/6a4fde5f7fbefc313619fbf2179a2390220dd874/utils/criterion_helper.py

本地 v2 配置只把 FeatureMSELoss 放在 AD criterion 中，weight=1.0；分类训练关闭，backbone 冻结，batch_size=1。

### 2.2 第二版重要性估计

文件：output/C3DAD_audit/v2/ewc_utils_v2.py。

- 明确要求 loader.batch_size=1。
- 选择 optimizer 中 requires_grad=True 的模型参数。
- raw.eval() 后用旧任务当前可访问的数据逐点云估计。
- loss 为 criterion 加权和；torch.autograd.grad 后逐元素平方，跨点云平均。
- 保存累计重要性、锚点、任务数、gamma；标签明确写为 per_sample_reconstruction_gradient_squared。
- 用 eval 模式估计；训练中的 jitter/dropout 等随机机制与 eval 是否一致，需要在概率建模中明示。本轮没有验证所有随机掩码在 eval 中的行为。

因此，不应再把“batch 内多个点云梯度抵消”列为 v2 已经发生的问题；那是 batch_size>1 时才需额外处理的问题。

### 2.3 KAA 状态

文件：output/C3DAD_audit/server_snapshot/models/reconstructions/uniad.py，约 650–720 行。

```python
self.register_buffer('S', None, persistent=True)
...
if self.training:
    ...
    S_new = self.S - voldk + vnewk
    ...
    self.S = S_new.detach()
```

含义：

- S 会进入 state_dict，但不会进入 named_parameters 或优化器参数组。
- EWC helper 的参数筛选不会包含 S。
- 训练前向可改变 S，即使暂时不做 optimizer.step()。
- S 的更新依赖当前输入，以及由 Wq/Wk 等参数产生的表示，因此参数与状态仍有交互。不能声称它们完全独立。
- eval 模式在 S 已初始化时读取它；若 S 为 None，源码存在初始化分支，所以诊断前要检查状态是否已初始化。

源码证据支持“EWC 未直接保护 S”，不直接支持“S 漂移一定造成当前性能下降”。

## 3. 如何回应“为什么不先用对数似然，再算标准经验 Fisher”

### 3.1 先明确概率模型，不是对 MSE 再取 log

令 u 为重建网络的条件输入，y 为冻结特征提取器给出的重建目标，mu_theta(u) 为重建均值。选择固定方差高斯观测模型：

\[
p_\theta(y\mid u)=\mathcal N(y;\mu_\theta(u),\sigma^2I).
\]

每个点云的 D 维特征负对数似然为：

\[
\ell_n=\frac{\|y_n-\mu_\theta(u_n)\|^2}{2\sigma^2}
+\frac D2\log(2\pi\sigma^2).
\]

而 nn.MSELoss() 的单点云默认 mean 为：

\[
L_{MSE,n}=\frac1D\|y_n-\mu_\theta(u_n)\|^2.
\]

所以固定 D、固定 sigma 时：

\[
\ell_n=\frac D{2\sigma^2}L_{MSE,n}+C.
\]

记 c=D/(2 sigma²)，则 g_NLL=c g_MSE，F_EF,NLL=c² I_MSE。固定系数在合适的 lambda 重标定下可吸收；但按层归一化、裁剪重要性、改变 D/方差等会破坏简单的全局等价关系。不能在改变估计尺度后继续默认 lambda=1000 仍有相同约束强度。

因此，正确做法是明确观测假设、单位及 reduction；不是使用 torch.log(MSE)。高维连续特征也不必为此强行做 softmax。

这是一个条件观测建模假设，不代表整套 C3D-AD 已经变成了点云输入分布的严格归一化生成模型。

### 3.2 标准的逐样本经验 Fisher

按机器学习文献常用术语：

\[
\hat F^{EF}_{ii}=\frac1N\sum_{n=1}^N
\left(\partial_{\theta_i}\log p_\theta(y_n\mid u_n)\right)^2.
\]

也可以直接对负对数似然求梯度，因为负号平方后消失。

实施要点：固定一份任务结束参数和已初始化 KAA 状态；逐点云计算 NLL 梯度、平方、平均；不包含 EWC 自身惩罚；不裁剪估计用梯度；不执行 optimizer.step；估计期间不更新 KAA 记忆；明确 dropout、mask、jitter 的处理；使用正常训练数据，不用测试异常标注。

当前 v2 在 batch_size=1 下，与这种固定方差高斯经验 Fisher 可建立系数对应。之前的解释欠缺的是这套概率假设和尺度说明，并非一定缺一个 log 算子。

### 3.3 模型 Fisher 与经验 Fisher 的区别

模型 Fisher：

\[
F_{ii}=\frac1N\sum_n\mathbb E_{\tilde y\sim p_\theta(\cdot\mid u_n)}
\left(\partial_{\theta_i}\log p_\theta(\tilde y\mid u_n)\right)^2.
\]

Gaussian Monte Carlo 估计可取：

\[
\tilde y=\operatorname{stopgrad}(\mu_\theta(u))+\sigma\epsilon,
\quad\epsilon\sim\mathcal N(0,I).
\]

将采样目标视为常量后对 NLL 求梯度，平方并对输入和采样平均。不要让目标通过重参数化路径参与梯度，否则算的不是这里的 score。

固定方差高斯的模型 Fisher 有：

\[
F=\sigma^{-2}\mathbb E_u[J_\mu(u)^\top J_\mu(u)].
\]

经验 Fisher 含实际残差的权重；模型 Fisher 表示输出对参数的敏感度。在单个拟合得几乎无残差的样本处，经验梯度平方可以接近零，模型 Fisher 仍可能非零。因此不能宣称经验 Fisher 必然等于模型 Fisher 或 Hessian。

参考：[2] 明确讨论此区别，但其论文聚焦自然梯度优化。本文用它澄清定义，不据此宣称 EWC 正则化必然无效。

### 3.4 可直接对学长说的话

> 这个问题应该从明确似然开始。我们目前使用特征 MSE；在固定方差高斯假设下，MSE 已经与负对数似然成比例，不需要再对损失取 log。第二版 batch_size=1，因此每次是一个点云样本的梯度平方。前面的实现没有把概率假设和尺度系数说明清楚，这部分需要补齐。如果采用真实特征目标，就是对角经验 Fisher；若进一步对模型生成的高斯目标求期望，才是模型 Fisher 的 Monte Carlo 估计。我们计划将两种估计作为对照，而不是只换名字。

## 4. 持续学习方法调研

下表中“可借鉴”是本项目迁移建议，不是原论文已经验证三维场景的结论。

| 方法 | 核心机制 | 对 C3D-AD 的借鉴 | 迁移限制 |
|---|---|---|---|
| EWC [1] | 重要性加权参数锚定 | 完善 Gaussian EF/模型 Fisher 对照 | 对角近似、参数与 buffer 覆盖差异 |
| SI [3] | 用训练轨迹累计参数贡献 | 不必只在任务边界计算重要性 | 优化器、裁剪和 KAA 手工更新需分别处理 |
| MAS [4] | 用输出对参数的敏感度估计重要性，可用无标签数据 | 重建输出敏感度比依赖重建残差更贴近某些保护目标 | 输出尺度、无关通道和不良旧输出也可能被保护 |
| LwF [5] | 在新数据上匹配旧模型输出 | 用旧重建器作教师，保持功能输出 | 新类别输入不一定覆盖旧类别支持域 |
| DER/DER++ [6] | 有限回放结合历史输出一致性 | 转为正常特征 token 与旧重建输出回放 | 这是迁移变体，不应直接称为原始分类 DER；必须统一 memory budget |
| GPM [7] | 保存历史激活子空间并投影更新 | 建立几何 token 子空间对照 | 子空间存储、容量耗尽和新任务可塑性 |
| L2P、DualPrompt、CODA-Prompt [8–10] | 冻结预训练主干，学习可选择或可组合 prompts | 将增量适应集中到少量参数 | 分类实验结论不能直接移植到点云异常定位 |
| UCAD [11] | key–prompt–knowledge memory；结构对比学习；任务未知推理 | 直接参考正常知识分离、局部结构和路由 | 原方法利用二维 SAM masks，需设计三维结构对应 |
| ReplayCAD [12] | 语义与空间引导的扩散生成回放 | 说明局部细节保持对异常分割的重要性 | 点云生成回放成本、生成质量和几何细节需另证 |
| One-for-More [13] | 持续扩散重建；梯度投影与迭代 SVD | 可参考低存储子空间更新 | 主体是二维扩散，并非可直接复制到当前 decoder |
| GCR [14] | 冻结共享空间中的几何一致路由，再进行专家内部异常评分 | 区分路由错误与专家内部遗忘 | 当前若没有多专家路由，不应先假定该瓶颈存在 |
| Orthogonal LoRA Banks [15] | 冻结历史正常性 LoRA；正交约束与新颖性驱动扩容 | 给参数隔离路线提供近邻工作 | 已覆盖“正交 LoRA+动态扩容”；简单复用难称新意 |
| DINOSaur/边缘 CAD benchmark [16] | 冻结特征、空间 coreset、近邻评分，并比较工业部署协议 | 提醒必须对比简单回放/冻结特征强基线 | 二维设定和其作者报告的零遗忘结论不能直接用于 C3D-AD |

近年的工作以原始 arXiv 页面/正文为依据；没有核实发表 venue 的，不把预印本表述为已录用顶会论文。不同论文的数据集、类别可见性、任务 ID 和内存预算不同，不把其 AUROC 与当前 Real3D-AD 直接横向排名。

建议阅读顺序：EWC 与 Fisher 定义 → MAS/SI → UCAD → GPM/One-for-More → ReplayCAD → GCR 与正交 LoRA 近邻工作。

## 5. 候选方向一：参数与 KAA 记忆状态联合保护

### 问题与动机

网络行为取决于 theta 和 S。当前 EWC 仅保护 theta，但 S 在训练前向直接更新。即使 theta 很稳定，S 的变化也可能改变旧任务输出。这是源码支持的机制假设。

### 先诊断，后设计

从同一份 Task 1 checkpoint 分支，在进入 Task 2 后比较：

1. 原更新；
2. 仅 EWC；
3. 固定 S、照常更新 theta；
4. 正常更新 S、冻结 theta 的诊断分支；
5. EWC 配合 S 保护。

第 4 组是为分离状态影响的诊断，不是直接公平性能基线。第 3 组也可能显著损害新类别适应，需同时报告新旧任务表现。

记录每层 S 的相对变化、theta 位移、旧任务重建输出变化、旧/新任务 O-AUROC。相关性不能单独证明因果，要结合冻结和恢复状态的干预。

### 若状态漂移证据成立，再尝试的方法

利用有限旧正常 key/query 统计，约束新状态对旧正常模式的响应，而不是简单限制所有 S 元素：

\[
L_S=\|\Phi_{old}(S_{new}-S_{old})^\top\|_F^2.
\]

这里的形式是设计草案，实际维度按源码对齐。S 不是优化器参数，不能仅把该式加进 loss 就假定它会受到梯度约束；需要在手工 S 更新中加入投影或约束求解，或者重新设计可微状态更新。

对比简单冻结、固定 beta、小步长 EMA、原 KAA alpha/beta、GPM 风格投影。否则“自适应更新”可能仅仅等价于减小原有 beta。

存储旧子空间/原型属于记忆开销，必须计入预算。不宜在本阶段同时堆叠 prompt、回放和新的 Fisher，避免归因混乱。

潜在论文主张应围绕“参数保护未覆盖的显式记忆状态”及三维正常结构保持；新颖性仍需继续检索相关 recurrent/state-space/fast-weight continual learning 文献，不能宣布已经成立。

## 6. 候选方向二：三维结构相关的输出敏感度保护

### 问题与动机

重建误差已很小时，残差驱动的经验梯度平方可能较小，但旧正常输出对参数仍然敏感。异常定位又依赖局部结构，不只是全局平均重建。

### 可实施起点

先用固定方差 Gaussian 模型 Fisher/MAS 作基线，再研究在正常几何区域上分配不同的保护权重。权重可来自正常训练数据的曲率、法向变化、密度或覆盖率，不读取测试异常掩码。曲率大不等于异常概率高，需防止噪声、采样密度和边界效应主导权重。

对输出向量 mu 的 Jacobian J，可借助随机投影估计对角敏感度：

\[
I=\mathbb E_{u,\epsilon}
\left[\nabla_\theta(\epsilon^\top W(u)^{1/2}\mu_\theta(u))\right]^{\odot2},
\quad\epsilon\sim\mathcal N(0,I).
\]

当 W 固定、正定并定义观测精度时，它可对应带结构权重的 Gaussian 模型 Fisher；若 W 只是启发式分数，就应称输出敏感度重要性。计算梯度时明确是否 detach W；参数相关协方差的完整 Fisher 另有附加项。

这不是凭空新方法：与 MAS、Jacobian 正则化、Gaussian Fisher、功能保持均有联系。可研究价值在于正常几何结构、局部覆盖、噪声鲁棒性和计算预算的具体设计，并以消融说明为什么三维特有信息有用。

最低对照：无保护、原 MSE 梯度平方、显式 Gaussian EF、Gaussian 模型 Fisher、MAS、均匀权重、随机权重、几何权重。先验证标准对照，不把“改成正确 Fisher”本身包装成创新。

## 7. 候选方向三：固定预算的正常局部特征回放

冻结特征主干使存储正常局部特征有一定可行性。相比保存高分辨率点云，可在固定字节预算内保存少量 feature tokens、所需中心坐标/邻域关系及旧重建响应。

选择目标同时考虑正常几何覆盖、稀有局部结构和任务均衡，避免只保留类别均值。当前每类只有少量正常点云，特征预算也可能很大；不预设压缩回放一定更好。

必须检查 decoder 的输入需求：仅存一个均值向量，通常无法直接执行需要位置编码和局部 token 上下文的完整重建训练。需要相容的 token 子集设计或独立的局部约束分支。

最低对照：同字节预算的随机样本回放、随机 token 回放、k-center/farthest sampling、纯原型蒸馏与几何覆盖方法。另设无记忆设置，不能把有回放方法与无回放方法的差值全部归因于算法。

原 C3D-AD 正文允许当前训练数据和 memory bank，但不允许重新访问全部旧数据；还需结合最终实验协议明确预算。回放若采用新协议，应单列报告。

## 8. 为什么暂不推荐“直接加 Adapter/LoRA”作主线

L2P、DualPrompt、CODA-Prompt、UCAD 已研究 prompt 和正常知识分离；2026 年 Orthogonal LoRA Banks 已涉及历史冻结、正交子空间和新颖性扩容；GCR 已研究类别未知路由。

因此“冻 backbone + 新增 adapter + 正交约束 + gate”这个组合描述不足以证明新颖性。若选择该路线，需要明确三维特有问题、定位保持、无 task-ID 路由、固定总参数预算，并与最近邻方法区分。

仅冻结每个专家参数也不保证整个系统零遗忘：路由、共享状态、归一化和总预算变化仍可能影响结果。

## 9. 建议的实际推进顺序

### 阶段 A：整理现有证据

- 先读取已有 control 与 EWC 的 metrics.jsonl/continual_summary.json，不先重跑数天实验。本地已有 control_continual_summary.json，说明控制组并非从未运行。
- 确认固定末轮与 best 不混用，构建阶段×原始任务组下三角矩阵。
- 如果同 seed、同初始状态、同流程而 Task 1 无 EWC 惩罚，两个分支原则上应一致；若不一致，先检查源代码、恢复状态、随机过程及结果口径。
- 检查 KAA buffer 是否在评测和重要性估计期间保持不变，并核对所有后续可更新参数被重要性覆盖。

### 阶段 B：修正 Fisher 定义与低成本诊断

- 明确 Gaussian 观测模型、D、sigma、sum/mean reduction、每点云观测单位。
- 先离线从同一 Task 1 checkpoint 估计 MSE proxy、Gaussian EF、模型 Fisher/MAS，对比分布、层间比例与排序，不立即全部启动四阶段训练。
- 在短程 Task 2 中做 theta/S 分离诊断，同时报告新旧任务。
- NLL 与 MSE 只差固定系数时，利用解析关系核验尺度；没必要把数值等价的变体当成两项独立创新。

### 阶段 C：选择单一机制开展完整实验

- 状态漂移确实重要：优先 KAA 状态保护。
- residual-based 重要性退化且影响遗忘：优先功能敏感度/几何保护。
- 极少正常样本导致旧局部覆盖缺失：优先固定预算的特征回放。

固定类别顺序、源代码、初始权重、训练预算、模型选择、内存预算和测试 task-ID 条件。采用多个种子，报告每阶段已见类宏平均 O-AUROC、旧/新任务分项、点级 AUROC、遗忘量、BWT、计算和存储开销。超参不依赖反复查看测试集选取。

## 10. 文献与阅读范围

下列链接为本次实际访问的原始论文页面。EWC/SI/MAS/LwF/DER/GPM/Prompt 系列主要核对摘要与方法定位；[2][11][12][14][15] 及 C3D-AD 对相关正文段落作了定向阅读，未声称逐页精读所有论文。

1. Kirkpatrick et al., Overcoming catastrophic forgetting in neural networks. https://arxiv.org/abs/1612.00796
2. Kunstner et al., Limitations of the Empirical Fisher Approximation for Natural Gradient Descent. https://arxiv.org/abs/1905.12558
3. Zenke et al., Continual Learning Through Synaptic Intelligence. https://arxiv.org/abs/1703.04200
4. Aljundi et al., Memory Aware Synapses: Learning what (not) to forget. https://arxiv.org/abs/1711.09601
5. Li and Hoiem, Learning without Forgetting. https://arxiv.org/abs/1606.09282
6. Buzzega et al., Dark Experience for General Continual Learning: a Strong, Simple Baseline. https://arxiv.org/abs/2004.07211
7. Saha et al., Gradient Projection Memory for Continual Learning. https://arxiv.org/abs/2103.09762
8. Wang et al., Learning to Prompt for Continual Learning. https://arxiv.org/abs/2112.08654
9. Wang et al., DualPrompt: Complementary Prompting for Rehearsal-free Continual Learning. https://arxiv.org/abs/2204.04799
10. Smith et al., CODA-Prompt: COntinual Decomposed Attention-based Prompting for Rehearsal-Free Continual Learning. https://arxiv.org/abs/2211.13218
11. Unsupervised Continual Anomaly Detection with Contrastively-learned Prompt. https://arxiv.org/abs/2401.01010
12. ReplayCAD: Generative Diffusion Replay for Continual Anomaly Detection. https://arxiv.org/abs/2505.06603
13. One-for-More: Continual Diffusion Model for Anomaly Detection. https://arxiv.org/abs/2502.19848
14. GCR: Geometry-Consistent Routing for Task-Agnostic Continual Anomaly Detection. https://arxiv.org/abs/2601.01856
15. Normality-Preserving Continual Industrial Anomaly Detection via Orthogonal LoRA Banks. https://arxiv.org/abs/2606.02042
16. Rethinking Continual Anomaly Detection on the Edge: Benchmarking Under Realistic Industrial Conditions. https://arxiv.org/abs/2605.24251
17. Unveiling the Anomalies in an Ever-Changing World: A Benchmark for Pixel-Level Anomaly Detection in Continual Learning. https://arxiv.org/abs/2403.15463
18. C3D-AD: Toward Continual 3D Anomaly Detection via Kernel Attention with Learnable Advisor. https://arxiv.org/abs/2508.01311

文献的性能数字若无相同数据集和协议不作横向换算。候选方向尚无新训练结果，不作“已经有效”或“已确认创新”的结论。
