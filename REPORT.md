# COMP6704 离线偏好优化实验简报

在 UltraFeedback 的 1,621 对测试回答上，**SimPO 的排序准确率最高，达到 69.69%，比 SFT 高 14.66 个百分点**。在同一训练预算下，IPO 的增幅为 4.05 个百分点，DPO 为 1.03 个百分点。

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

## DPO 优化器对比

五种优化器的平均准确率从 Adagrad 的 55.62% 到 Momentum SGD 的 56.30%，相差 0.68 个百分点。Nesterov 与普通动量 SGD 仅差 0.02 个百分点。Adagrad 的种子间波动最大，标准差为 2.29 个百分点。[优化器曲线](reports/results/figure3_optimizers.png)

四张 RTX 3090 分别运行独立训练。九项测速在同一张卡上逐项完成，期间同机另有作业。每次更新耗时约 0.69 秒（SFT）或 1.27 秒（偏好训练）。[运行记录](reports/results/audit.json) · [复现命令](README.md#reproduction-on-compsome)
