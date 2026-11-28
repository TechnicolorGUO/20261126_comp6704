"""Publishable tables and Markdown for one completed exclusive benchmark."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def update_report(run, repo):
    dest = repo / "reports/results"
    marker = json.loads((run / "completed.json").read_bytes())
    job = marker["gpu"]["job"]
    audit = json.loads((dest / "audit.json").read_bytes())
    if marker["manifest"] != audit["manifest_sha256"] or job != run.name:
        raise ValueError("Timing run does not match the experiment")
    names = ("exclusive_timings.csv", "exclusive_convergence.csv")
    for name in names:
        if hashlib.sha256((run / name).read_bytes()).hexdigest() != marker["sha256"][name]:
            raise ValueError(f"Checksum mismatch: {name}")
    timings = read_rows(run / names[0])
    convergence = read_rows(run / names[1])
    main = read_rows(dest / "main.csv")
    by_method = {row["config_id"]: row for row in timings}
    expected = {row["config_id"] for row in main} - {"Base"}
    if len(timings) != len(expected) or set(by_method) != expected or set(marker["configs"]) != expected:
        raise ValueError("Missing or duplicate benchmark configurations")
    for cid, row in by_method.items():
        raw = json.loads((run / f"{cid}.json").read_bytes())
        if raw["gpu"]["uuid"] != marker["gpu"]["uuid"] or raw["gpu"]["job"] != job:
            raise ValueError(f"GPU or job mismatch for {cid}")
        for state in (raw["start"], raw["end"], marker["start"], marker["end"]):
            if (state["jobs"] != [job] or state["oversubscribe"] not in ("NO", "EXCLUSIVE") or
                    state["allocated"]["gres/gpu"] != state["configured"]["gres/gpu"]):
                raise ValueError(f"Shared-node snapshot for {cid}")
        steps = raw["raw"]
        count = 50 if cid == "DPO-A" else 26
        if [r["step"] for r in steps] != list(range(1, count + 1)):
            raise ValueError(f"Incomplete measurements for {cid}")
        window = steps[10:26]
        elapsed = sum(r["seconds"] for r in window)
        measured = {"seconds_per_update": elapsed / 16,
                    "answer_tokens_per_second": sum(r["answer_tokens"] for r in window) / elapsed,
                    "peak_GiB": max(r["peak_bytes"] for r in window) / 2**30}
        if any(not math.isclose(float(row[k]), v, rel_tol=1e-10) for k, v in measured.items()):
            raise ValueError(f"Timing table disagrees with raw steps for {cid}")
    dpo = {method for method in expected if method.startswith("DPO-")}
    if ({(r["config_id"], int(r["seed"])) for r in convergence}
            != {(method, seed) for method in dpo for seed in audit["seeds"]}
            or len(convergence) != len(dpo) * len(audit["seeds"])):
        raise ValueError("Unexpected DPO convergence rows")
    threshold_times = []
    for row in convergence:
        if row["first_observed_step"]:
            seconds = int(row["first_observed_step"]) * float(by_method[row["config_id"]]["seconds_per_update"])
            if not math.isclose(seconds, float(row["estimated_exclusive_seconds"]), rel_tol=1e-10):
                raise ValueError("Incorrect time to the observed training-loss threshold")
            threshold_times.append(seconds)
    report_path = repo / "REPORT.md"
    report = None
    if report_path.is_file():
        sft = by_method["SFT"]
        other_times = [float(r["seconds_per_update"]) for r in timings if r["config_id"] != "SFT"]
        other_rates = [float(r["answer_tokens_per_second"]) for r in timings if r["config_id"] != "SFT"]
        text = (f"Slurm 作业 `{job}` 独占整机，在与原测速相同的 RTX 3090 上依次重测了全部 {len(timings)} 个配置。"
                f"每次更新耗时 {float(sft['seconds_per_update']):.3f} 秒（SFT）或 "
                f"{min(other_times):.3f}–{max(other_times):.3f} 秒（偏好训练）。"
                f"有效回答吞吐分别为 {float(sft['answer_tokens_per_second']):,.0f} 和 "
                f"{min(other_rates):,.0f}–{max(other_rates):,.0f} tokens/s。")
        if threshold_times:
            text += (f"在达到训练探针 DPO loss 下降 10% 的 {len(threshold_times)} 次运行中，"
                     f"首次观测到达标的估算训练时间为 {min(threshold_times):.1f}–{max(threshold_times):.1f} 秒。")
        text += ("[独占测速与原计时](reports/results/exclusive_timings.csv) · "
                 "[逐种子达标时间](reports/results/exclusive_convergence.csv) · "
                 "[独占记录](reports/results/exclusive_run.json)")
        start, end = "<!-- exclusive-timing:start -->", "<!-- exclusive-timing:end -->"
        report = report_path.read_text()
        block = f"{start}\n{text}\n{end}"
        if report.count(start) == report.count(end) == 1:
            before, rest = report.split(start)
            _, after = rest.split(end)
            report = before + block + after
        elif start not in report and end not in report:
            report = report.rstrip() + "\n\n## 整机独占测速\n\n" + block + "\n"
        else:
            raise ValueError("Ambiguous report markers")
    for row in main:
        cid = row["config_id"]
        row["timing_job"] = job if cid in by_method else ""
        if cid in by_method:
            timing = by_method[cid]
            row.update(seconds_per_update=timing["seconds_per_update"], benchmark_peak_GiB=timing["peak_GiB"],
                       benchmark_answer_tokens_s=timing["answer_tokens_per_second"])
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=main[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(main)
    for name in names:
        (dest / name).write_text((run / name).read_text())
    (dest / "exclusive_run.json").write_bytes((run / "completed.json").read_bytes())
    (dest / "main.csv").write_text(table.getvalue())
    if report is not None:
        report_path.write_text(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()
    update_report(args.run, args.repo)
