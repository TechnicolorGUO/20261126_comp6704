# COMP6704 离线偏好优化实验简报

在 UltraFeedback 的 1,621 对测试回答上，**按每 token 平均对数概率评分，SimPO 的排序准确率最高，达到 69.69%，比 SFT 高 14.66 个百分点**。在同一训练预算下，IPO 的增幅为 4.05 个百分点，DPO 为 1.03 个百分点。

用 LoRA 微调 Qwen2.5-0.5B-Instruct，训练集有 2,048 对回答，验证集有 256 对。35 次选参运行完成后锁定超参数，9 个配置各用 3 个种子训练 256 步，27 次正式训练全部完成。测试时按每个回答的平均 token 对数概率排序，模型给数据集中的首选回答更高分就计 1 分，平局计半分。

## 训练目标对比

| 训练目标 | 测试排序准确率（%） | 相对 SFT（百分点） |
|---|---:|---:|
| 冻结的原始模型 | 54.60 | −0.43 |
| SFT | 55.03 ± 0.40 | 0.00 |
| DPO | 56.06 ± 0.40 | +1.03 |
| Hinge | 56.01 ± 0.53 | +0.99 |
| IPO | 59.08 ± 0.51 | +4.05 |
| **SimPO** | **69.69 ± 0.16** | **+14.66** |

表中训练统一使用 AdamW。± 表示三个种子间的样本标准差，原始模型评测一次。[完整结果表](reports/results/main.csv) · [各训练目标的梯度与分差](reports/results/figure1_objectives.png)

SimPO 直接优化首选与落选回答的平均 token 对数概率之差。验证集上，两类回答的分数相对原始模型分别下降了 1.891 和 2.219 nats/token。落选回答降得更多，平均分差因此扩大。[排序与回答得分曲线](reports/results/figure2_ranking.png) · [曲线数据](reports/results/curves.csv)

固定三个训练种子，按测试提示配对重采样后，DPO 相对 SFT 的准确率差值的 95% 区间为 −0.56 至 +2.65 个百分点。区间跨过零，DPO 的优势仍有不确定性。[四组配对比较](reports/results/paired.csv)

用同样的 2,000 次提示级配对重采样做事后分析，SimPO 相对 SFT 的增幅为 **14.66 个百分点**，95% 区间为 **+11.97 至 +17.52**。在首选与落选回答长度接近的 414 对上（长度比 0.8–1.25），SimPO 和 SFT 的准确率分别为 **68.20% 和 50.00%**。首选回答较短和较长的两组也分别提高了 8.38 和 17.20 个百分点。[分组准确率与配对区间](reports/results/simpo_robustness.csv)

在同一批测试对上改用参考校正序列总分后，DPO 为 **64.86%**，SimPO 为 **51.78%**。在长度相近的 414 对上按原始序列总分排序，SimPO 为 **62.96%**，SFT 为 **49.36%**，配对差 **+13.61 个百分点**（95% 区间 **[+8.05, +19.32]**）。[三种共同评分与区间](reports/results/scoring_rule_comparison.csv)

## DPO 优化器对比

五种优化器的平均准确率从 Adagrad 的 55.62% 到 Momentum SGD 的 56.30%，相差 0.68 个百分点。Nesterov 减普通动量 SGD 的差为 −0.02 个百分点。三个种子中分别有 5、5、11 对的终点判定不同。Adam 和 RMSprop 都在首次探针评估时达到阈值（≤64 步）。[SGD 终点判定](reports/results/sgd_endpoint_agreement.csv) · [探针记录](reports/results/convergence.csv)

Adagrad 的种子间波动最大，标准差为 2.29 个百分点。[优化器曲线](reports/results/figure3_optimizers.png)

## 精度与效率复核

用 DPO 和动量 SGD 做一次更新，将训练提示按两条分支中的最大序列长度分成三等份，每组抽 3 批、每批 16 个不同提示。比较相同初值下两次 8 对微批累积与一次 16 对整批的 LoRA 更新向量，BF16 相对 L2 差的中位数在短、中、长组分别为 **1.16%、0.34%、0.59%**。九批中 BF16 最大为 4.77%，FP32 最大为 0.0099%。早先 12.38% 的结果来自特意选取的最短 16 个提示。[作业 1445 的逐批结果](reports/results/accumulation_by_length.csv)

四张 RTX 3090 分别运行独立训练。九项测速在同一张卡上逐项完成，期间同机另有作业。每次更新耗时约 0.69 秒（SFT）或 1.27 秒（偏好训练）。[运行记录](reports/results/audit.json) · [复现命令](README.md#reproduction-on-compsome)

<!-- exclusive-timing:start -->
整机独占复测作业 1446 在运行前取消。正文采用作业 1444 的同卡测量。
<!-- exclusive-timing:end -->
