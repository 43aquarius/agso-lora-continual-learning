# Phase 2.3.7 Task 5：系统性文献检索与创新性重新审查（`RELATED_WORK_AND_NOVELTY_REVIEW.md`）

> **审查原则**：所有引用均核对正式会议/期刊出版物或 arXiv 原文，明确区分已发表研究、预印本与本项目新方案，不在缺乏证据时宣称“首次提出”。

---

## 1. 核心相关文献核验与详细对比表

| 方法（类别与出处） | 历史状态 | 冲突定义 | 投影对象 | 参数空间 | 不变性 | 主要局限 |
|---|---|---|---|---|---|---|
| **PCGrad**（已发表：[NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf), [arXiv:2001.06782](https://arxiv.org/html/2001.06782v4)） | 多任务同步梯度 $g_j$ | $\langle g_i, g_j \rangle < 0$（钝角） | 梯度 $g_i$ | 全模型参数空间 | 欧氏空间旋转不变 | 面向多任务联合训练，持续学习需回放数据算 $g_j$ |
| **GEM**（已发表：[NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/file/f87522788a2be2d171666752f97ddebb-Paper.pdf)） | 情景回放缓冲区 $\mathcal{M}_k$ | $\langle g, g_k \rangle \ge 0,\; \forall k < t$（二次规划 QP） | 当前梯度 $g$ | 全模型参数空间 | 欧氏空间不变 | 需存历史样本 + 求解 QP 开销大 |
| **A-GEM**（已发表：[ICLR 2019](https://openreview.net/forum?id=Hkf2_sC5FX), [arXiv:1812.00420](https://arxiv.org/abs/1812.00420), DOI:`10.48550/arXiv.1812.00420`） | 情景回放平均梯度 $g_{\text{ref}}$ | $\langle g, g_{\text{ref}} \rangle < 0$ | 当前梯度 $g$ | 全模型参数空间 | 欧氏空间不变 | 仍需数据回放；平均参考梯度易相互抵消 |
| **OGD**（已发表：[AISTATS 2020](https://proceedings.mlr.press/v108/farajtabar20a/farajtabar20a.pdf), [arXiv:1910.07104](https://arxiv.org/abs/1910.07104), DOI:`10.48550/arXiv.1910.07104`） | 历史模型预测梯度正交基 $S$ | 无符号严格正交 | 当前梯度 $g$ | 全模型参数空间 | 子空间基旋转不变 | 存储随样本/任务增长；严格正交抑制正迁移 |
| **GPM**（已发表：[ICLR 2021 Oral](https://openreview.net/pdf?id=3AOj0RCNC2), [arXiv:2103.09762](https://arxiv.org/abs/2103.09762), DOI:`10.48550/arXiv.2103.09762`） | 激活 SVD 核心子空间基 $M$ | 无符号严格正交 $g - g M M^\top$ | 层权重梯度 | 全网络层权重 | 子空间基旋转不变 | 严格正交阻断正向迁移；需前向采样激活 |
| **O-LoRA**（已发表：EMNLP 2023 Findings, [arXiv:2310.14152](https://arxiv.org/abs/2310.14152), DOI:`10.48550/arXiv.2310.14152`） | 冻结的旧 LoRA 分支 $A_{<t}$ | 二次正交损失 $\|A_t^\top A_{<t}\|_F^2$ | 损失函数惩罚 | 多分支 LoRA-$A$ | 子空间正交不变 | 需为每个任务新增 LoRA 分支；单共享适配器下产生惩罚漂移 |
| **InfLoRA**（已发表：[CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Liang_InfLoRA_Interference-Free_Low-Rank_Adaptation_for_Continual_Learning_CVPR_2024_paper.pdf)） | DualGPM 激活子空间 $M_t$ | 初始化 $B_t$ 严格正交于旧空间 | LoRA 降维矩阵初始化 | 多分支 LoRA | 子空间不变 | 严格无干扰限制正向迁移；按任务扩展分支 |
| **PEGP**（预印本：[arXiv:2405.13383](https://arxiv.org/abs/2405.13383), 2024） | 旧任务激活/特征 SVD 基 | 统一 PEFT 梯度正交投影 | LoRA/Adapter/Prompt 梯度 | PEFT 统一空间 | 子空间不变 | 无符号严格正交投影，不区分正/负迁移方向 |
| **I-GEM**（已发表：ICDM 2025 REU, [arXiv:2601.02500](https://arxiv.org/abs/2601.02500), DOI:`10.48550/arXiv.2601.02500`） | LoRA 子空间历史回放梯度 | 对偶 QP（GEM 约束 $\langle g, g_k \rangle \ge 0$） | LoRA 适配器梯度 | LoRA 参数空间 | 欧氏参数坐标相关 | **仍需历史数据回放**计算旧任务梯度；未处理 $GL(r)$ 协变 |
| **SLICE**（预印本：[arXiv:2605.12752](https://arxiv.org/abs/2605.12752), May 2026） | 当前任务 + 回放缓冲区梯度 | 梯度手术投影 + 截断 SVD 初始化 | LoRA 初始化权重 | 有效权重梯度空间 | SVD 初始化空间 | 仅作用于初始化阶段，且依赖历史数据回放 |
| **Janus-LoRA**（预印本：[arXiv:2605.28495](https://arxiv.org/html/2605.28495v1), May 2026） | 正交基 $V$ + 特征分离 | 参数正交投影 + 特征空间分离 | 有效权重梯度 $\nabla_W \mathcal{L}$ | LoRA 有效权重 | 子空间不变 | 偏重无符号正交 + 额外特征分离损失 |
| **SOAR**（预印本：[arXiv:2610.16664](https://arxiv.org/html/2610.16664), Oct 2026） | Stiefel 流形 $A$ + Procrustes 对齐 $B$ | 解决 LoRA 不可辨识性（$GL(r)$ 模糊） | 参数流形与对齐合并 | 单/多任务 LoRA | 显式处理 $GL(r)$ 不可辨识 | 需流形优化与 Procrustes 对齐，非梯度冲突投影 |
| **本项目 Candidate F / G（当前方案）** | 无数据回放；历史净位移 $\Delta A_s$（+ G 的 FP64 子空间 $P$） | 有向钝角冲突 $\kappa < 0$ | 单共享 LoRA-$A$ 梯度 | 单共享 LoRA（`F_eff_W_metric` 为有效权重度量） | 逐行版非 $O(r)$ 不变；**`F_eff_W_metric` 精确 $GL(r)$ 协变** | 真实 LLM 持续学习效果**尚未实验验证** |

---

## 2. 九项创新性核心问题逐一回答

1. **Candidate E 是否只是 PCGrad 在 LoRA-$A$ 上的应用？**
   - **是。** Candidate E 本质上就是无回放缓存历史梯度版的逐行 PCGrad（或单向量 A-GEM），新颖性极低，且历史梯度存在过时问题，不建议作为主方法。
2. **Candidate F 与 GEM / A-GEM 的历史参考约束是否存在实质区别？**
   - **有两点实际区别，但核心数学机制高度相关**：GEM/A-GEM/I-GEM 均依赖**情景数据回放**在当前参数点重算旧任务梯度；Candidate F 是**完全无数据回放（data-free）**的，用历史净参数位移 $\Delta A_s$ 作为代理方向。但从优化几何看，F4 仍是 PCGrad/GEM 风格的钝角半空间投影。
3. **使用历史净参数位移（Task Vector / $\Delta \theta$）而非历史梯度是否已有近似方法？**
   - **有高度相关文献领域**：Task Arithmetic / Task Vector 合并与 LoRA 参数合并（如 TIES-Merging、DARE、SOAR）已广泛使用 $\Delta \theta$ 或 $\Delta W$；但在**无回放单共享 LoRA 在线训练阶段**用 $GL(r)$-协变有效权重度量投影（`F_eff_W_metric`）拦截与历史净更新冲突的梯度，尚未检索到完全重合的已发表方法（需注意 `SLICE` 用梯度手术做初始化、`I-GEM` 用回放做 LoRA 内对偶 QP）。
4. **Candidate G 与 GPM / PEGP / O-LoRA 的差异是什么？**
   - GPM、PEGP、InfLoRA、O-LoRA 均为**无符号严格正交**（同等压制正迁移与负冲突）；Candidate G 尝试在无符号子空间 $P$ 内叠加**有向锚点** $r_\parallel = \Delta A P$，仅拦截反向冲突并保留同向正迁移。
5. **G 的“有向锚点 + 无向子空间”是否已被其他研究覆盖？**
   - 目前核验的 12 篇文献中，尚未发现完全相同的“无回放 FP64 权重子空间 $P$ + 投影净更新有向锚点 $r P$”组合；但逐行版 G 存在 $O(r)/GL(r)$ 缺陷（Task 1），**只有升级为有效权重度量版 `G_eff_W_metric` / `F_eff_W_metric` 才具备严格理论自洽性**。
6. **F / G 是否有新的理论性质？**
   - 逐行版 F/G **没有**足够强的新理论性质（因破坏 LoRA $GL(r)$ 不变性）；而 Phase 2.3.7 推导出的 **`F_eff_W_metric`（及 `G_eff_W_metric`）具备精确的 $GL(r)$ 协变性与 $O(r^2 d)$ 免物化计算性质**（无需构造 $d_{\text{out}} \times d_{\text{in}}$ 矩阵即可在有效权重 $\Delta W = BA$ 空间完成冲突检测与自然梯度投影），这是真正有发表价值的理论卖点！
7. **是否存在已发表的非常接近的方法？**
   - 最接近的两篇均为 2026 年最新工作：**I-GEM**（`arXiv:2601.02500`，在 LoRA 子空间内做 GEM 投影，但需数据回放且未解决 $GL(r)$ 协变）与 **SOAR**（`arXiv:2610.16664`，关注 LoRA $GL(r)$ 不可辨识性，但采用 Stiefel 流形 + Procrustes 权重合并而非在线梯度冲突投影）。
8. **如果存在接近方法，还能提出什么真正的新贡献？**
   - 清晰差异化定位：**Data-Free（零回放）、Single-Adapter（单共享 LoRA，零分支增长）、$GL(r)$-Reparameterization-Covariant（有效权重度量 $M = B^\top B$）的在线有向冲突投影**，并在实验中直接与无投影基线、无符号正交（`strict`/C2）对比。
9. **如果真实 LLM 上无显著收益，应如何重新定位？**
   - 若未来 M1–M5 最小证伪实验表明 `F/G` 并不优于 `b_anchor_only`，则应果断将研究重心重新定位为**实证诊断论文**（系统揭示单共享 LoRA 持续学习中“高维余弦集中 + SVD 符号不良定 + LoRA $GL(r)$ 非不变性 + 输出因子 $B$ 锚定主导效应”的机理分析）。
