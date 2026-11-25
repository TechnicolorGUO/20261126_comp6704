from statistics import mean

from .storage import atomic, read


def report(exp, root, main, pairs, curves, conv, audit):
    locked=read(exp.art/"selection/locked.json")
    smoke=read(exp.art/"smoke/passed.json")
    budget=read(exp.art/"benchmarks/budget.json")
    filtering=read(exp.data/"filtering.json")
    selected=[r for r in main if r["config_id"]!="Base"]
    best=max(selected,key=lambda r:r["accuracy_pct_mean"])
    lines=[
        "# COMP6704 离线偏好优化实验结果",
        "",
        f"在 {audit['test_pairs']:,} 个共同测试提示上，{best['config_id']} 的三种子平均排序准确率最高，为 "
        f"{best['accuracy_pct_mean']:.2f}%（样本标准差 {best['accuracy_pct_sd']:.2f} 个百分点）。"
        f"冻结 Base 的准确率为 {main[0]['accuracy_pct_mean']:.2f}%。准确率以每个回答的平均 token 对数概率排序，平局计半分。",
        "",
        "## 共同终点",
        "",
        "| 配置 | 测试准确率，% | 相对 SFT，百分点 | 学习率 | 独占秒/更新 | 峰值显存，GiB |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in main:
        avg=f"{row['accuracy_pct_mean']:.2f}"
        if row.get("accuracy_pct_sd") is not None:
            avg+=f" ± {row['accuracy_pct_sd']:.2f}"
        lr=f"{row['selected_lr']:.6g}" if row.get("selected_lr") is not None else "—"
        seconds=f"{row['seconds_per_update']:.3f}" if row.get("seconds_per_update") is not None else "—"
        peak=f"{row['benchmark_peak_GiB']:.2f}" if row.get("benchmark_peak_GiB") is not None else "—"
        delta=f"{row['vs_sft_pp']:+.2f}" if row["vs_sft_pp"] is not None else "—"
        lines.append(f"| {row['config_id']} | {avg} | {delta} | {lr} | {seconds} | {peak} |")
    lines.extend(["","## 配对差异","","| 前者减后者 | 平均差，百分点 | 按提示 bootstrap 的 95% 区间 |",
                  "|---|---:|---:|"])
    for row in pairs:
        lines.append(f"| {row['first']} − {row['second']} | {row['mean_pp']:+.2f} | "
                     f"[{row['low95_pp']:+.2f}, {row['high95_pp']:+.2f}] |")
    lines.extend(["","每个 bootstrap 样本对两个方法和三个种子共用同一组提示索引。区间表示固定这三个种子时，测试提示抽样带来的波动。",
                  "","## 训练与效率",""])
    for cid in ("DPO-A","DPO-S","DPO-N","DPO-AG","DPO-R"):
        rows=[r for r in conv if r["config_id"]==cid]
        if rows:
            values="、".join(f"{r['seed']} 种子 {r['first_observed_step']} 步" if r["first_observed_step"] is not None else
                            f"{r['seed']} 种子未达" for r in rows)
            lines.append(f"- {cid} 的训练探针 DPO loss 首次降至初始值 90% 的观测结果为 {values}。")
    ipo=locked["ipo"]
    if ipo["p90"] is not None:
        lines.extend(["",f"IPO 在 β=1、选定学习率的第 64 步，验证集归一化参考间隔 P90 为 {ipo['p90']:.4f} nats/token。"
                      f"最终锁定 β={locked['methods']['IPO-A']['beta']:g}。"])
    for cid,field,label in (("Hinge-A","inactive_fraction","达到零梯度区的比例"),
                            ("IPO-A","above_target_fraction","超过目标间隔的比例")):
        vals=[r[field] for r in curves if r["config_id"]==cid and r["step"]==audit["steps"] and r["split"]=="validation"]
        if vals:
            lines.append(f"在共同终点，{cid} 验证对中{label}为 {100*mean(vals):.2f}%（三种子均值）。")
    candidates=read(exp.art/"selection/candidates.json")
    first={}
    for cid in ("DPO-A","DPO-R","DPO-AG"):
        grid=sorted((r for r in candidates[cid] if r["kind"]=="grid" and r["valid"]),key=lambda r:r["lr"])
        if len(grid)==3 and grid[1].get("early"):
            first[cid]=grid[1]["early"][0]
    if len(first)==3:
        adam,rms,ada=[first[c] for c in ("DPO-A","DPO-R","DPO-AG")]
        lines.extend(["","在种子 11 的中档学习率短跑中，按首步裁剪后绝对梯度大于 0.00001 的坐标计算，"
                      f"参数绝对位移除以实际学习率的中位数为 AdamW {adam['first_step_median_abs_delta_over_lr']:.4f}、"
                      f"RMSprop {rms['first_step_median_abs_delta_over_lr']:.4f}、"
                      f"Adagrad {ada['first_step_median_abs_delta_over_lr']:.4f}。"
                      f"AdamW 与 RMSprop 的实际首步学习率同为 {adam['lr']:.6g}，全体 LoRA 参数 L2 位移分别为 "
                      f"{adam['update_norm']:.6f} 和 {rms['update_norm']:.6f}。[前八步实测](early_steps.csv)"])
    lines.extend(["","![目标导数与实测间隔](figure1_objectives.png)","","![排序与回答得分](figure2_ranking.png)",
                  "","![DPO 优化器](figure3_optimizers.png)","","## 数据和复现","",
                  f"数据划分种子为 6704。训练来源的 {filtering['train_prefs']['official']:,} 对中有 "
                  f"{filtering['train_prefs']['eligible']:,} 对符合过滤条件，从中固定抽取 2,048 对训练和 256 对验证。"
                  f"官方测试集的 {filtering['test_prefs']['official']:,} 对中有 {audit['test_pairs']:,} 对符合条件。",
                  "",
                  f"正式训练完成 {audit['formal_completed']}/{audit['formal_expected']} 项，种子为 "
                  f"{', '.join(map(str,audit['seeds']))}，共同终点为 {audit['steps']} 步，每步 16 个提示。"
                  f"计算精度为 {audit['precision'].upper()}，每微批 {audit['micro']} 对。"
                  f"选参运行 {audit['sweep_attempts']} 项，其中 {audit['failed_candidates']} 项出现数值失败。",
                  "",
                  f"Slurm 测速作业为 {budget['job']}，九个配置在主机物理卡 {budget['gpu']['physical']} 上逐一运行。"
                  "测速时项目只使用这张卡，服务器上另有作业。正式作业使用四张卡并行，实测汇总另见效率表。",
                  "",
                  f"初始 DPO 实测为 {smoke['initial_dpo']:.6f}。按缓存分批重算的最大每 token 误差为 "
                  f"{smoke['cached_same_shape_error']:.3g}，改变实测批形状后的最大每 token 误差为 "
                  f"{smoke['mixed_shape_max_avg_error']:.4f}。两步恢复测试中，LoRA 参数与验证预测的最大绝对差分别为 "
                  f"{smoke['resume_weight_error']:.3g} 和 {smoke['resume_prediction_error']:.3g}。"
                  f"真实 BF16 样本的整批与累积更新相对 L2 差为 {100*smoke['accumulation_relative_update_error']:.2f}%。",
                  "",
                  f"训练代码提交为 {', '.join(audit['training_commits'])}。在项目根目录运行 "
                  "`.venv/bin/python -m prefopt summarize --artifacts artifacts` 可从现有输出重建表图。",
                  "",
                  "[逐种子结果](per_seed.csv) · [成对统计](paired.csv) · [长度诊断](lengths.csv) · "
                  "[效率与资源](efficiency.csv) · [SGD 同卡对照](sgd_pairs.csv) · [完整运行清单](runs.csv)"])
    control = exp.art/"smoke/accumulation.json"
    if control.exists():
        data=read(control)
        micro=str(data["deployed_micro"])
        compare=data["against_full_batch"]
        lines.extend(["",f"额外用同一初值和 16 个真实提示核对了正式使用的 {micro} 对微批。"
                      f"相对 16 对整批的更新 L2 差在 FP32 控制下为 {compare['fp32'][micro]['relative_l2']:.3g}，"
                      f"在实际 {audit['precision'].upper()} 精度下为 {compare[audit['precision']][micro]['relative_l2']:.3g}。"])
    with atomic(root/"report.md") as tmp:
        tmp.write_text("\n".join(lines)+"\n")
