"""Follow-up measurements on the frozen COMP6704 experiment."""

import csv
import os
import subprocess
from datetime import datetime, timezone

import numpy as np

from .benchmark import release, timed
from .data import Corpus
from .hardware import gpu_info
from .queue import devices, locked
from .reference import References
from .storage import digest, git_version, read, sha, write_json
from .summarize import credits, csv_table, ordered_predictions, paired_table
from .train import configuration


def simpo_robustness(exp):
    """Bootstrap the paired SimPO/SFT difference within each test-length stratum."""
    ids = read(exp.data / "ids.json")["test"]
    seeds = exp.spec["formal_seeds"]
    rules = exp.spec["training"]
    outcomes = {}
    lengths = None
    with (exp.art / "results/per_seed.csv").open() as stream:
        for row in csv.DictReader(stream):
            method = row["config_id"]
            if method not in ("SFT", "SimPO-A"):
                continue
            seed, step = int(row["seed"]), int(row["step"])
            path = exp.art / row["predictions"]
            if sha(path) != read(exp.art / row["run"] / "test.json")["sha256"]:
                raise ValueError(f"Endpoint prediction checksum differs: {path}")
            c, r, lc, lr, _, _ = ordered_predictions(path, ids, method, seed, step, "test")
            if lengths is None:
                lengths = np.array([lc, lr])
            elif not np.array_equal(lengths, [lc, lr]):
                raise ValueError("Endpoint response lengths differ across models")
            outcomes[method, seed] = credits(c/lc-r/lr, rules["tie"])
    if set(outcomes) != {(m, s) for m in ("SimPO-A", "SFT") for s in seeds}:
        raise ValueError("Missing formal endpoint for SimPO/SFT comparison")
    ratio = lengths[0] / lengths[1]
    groups = {"all": np.ones(len(ids), dtype=bool), "below_0.8": ratio < 0.8,
              "0.8_to_1.25": (ratio >= 0.8) & (ratio <= 1.25), "above_1.25": ratio > 1.25}
    rows = []
    for label, mask in groups.items():
        group = {key: values[mask] for key, values in outcomes.items()}
        result, = paired_table(group, seeds, rules["bootstrap_samples"], rules["bootstrap_seed"],
                               comparisons=(("SimPO-A", "SFT"),))
        accuracies = {m: 100 * np.mean([group[m,s].mean() for s in seeds]) for m in ("SFT","SimPO-A")}
        rows.append({"length_ratio": label, "sft_accuracy_pct": accuracies["SFT"],
                     "simpo_accuracy_pct": accuracies["SimPO-A"], **result})
    csv_table(exp.art / "supplement/simpo_robustness.csv", rows)


def exclusive_snapshot():
    job = os.environ["SLURM_JOB_ID"]
    node = os.environ["SLURM_JOB_NODELIST"]
    listing = subprocess.check_output(["squeue", "-h", "-t", "R,CG,CF,S", "-o", "%i|%N"], text=True)
    active = []
    for entry in listing.splitlines():
        other_job, nodes = entry.strip().split("|")
        hosts = subprocess.check_output(["scontrol", "show", "hostnames", nodes], text=True).split()
        if node in hosts:
            active.append(other_job)
    node_info = subprocess.check_output(["scontrol", "show", "node", "-o", node], text=True)
    fields = dict(field.split("=", 1) for field in node_info.split() if "=" in field)
    configured = dict(item.split("=", 1) for item in fields["CfgTRES"].split(","))
    allocated = dict(item.split("=", 1) for item in fields["AllocTRES"].split(","))
    info = subprocess.check_output(["scontrol", "show", "job", "-o", job], text=True)
    job_fields = dict(field.split("=", 1) for field in info.split() if "=" in field)
    sharing = job_fields.get("OverSubscribe")
    assigned = os.environ["SLURM_JOB_GPUS"].split(",")
    if (active != [job] or sharing not in ("NO", "EXCLUSIVE") or
            int(configured["gres/gpu"]) != len(set(assigned)) or
            allocated.get("gres/gpu") != configured["gres/gpu"]):
        raise RuntimeError(f"Whole-node allocation required: jobs={active}, allocation={allocated}")
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid",
                                    "--format=csv,noheader,nounits"], text=True)
    for line in apps.splitlines():
        if line and line.split(",", 1)[0].strip() != str(os.getpid()):
            raise RuntimeError(f"Another compute process is active on {node}")
    return {"utc": datetime.now(timezone.utc).isoformat(), "node": node, "jobs": active, "oversubscribe": sharing,
            "configured": configured, "allocated": allocated, "job_gpus": assigned}


def exclusive_benchmark(exp):
    """Repeat the saved nine timings on their original card and training batches."""
    first_snapshot = exclusive_snapshot()
    original = exp.art / "benchmarks"
    runtime = read(original / "runtime.json")
    original_gpu = runtime["gpu"]
    os.environ["CUDA_VISIBLE_DEVICES"] = devices(str(original_gpu["physical"]))[0]
    gpu = gpu_info()
    if gpu["uuid"] != original_gpu["uuid"]:
        raise ValueError("Physical GPU differs from the original benchmark")
    selections = locked(exp)
    corpus = Corpus(exp)
    refs = References(exp, corpus, runtime["precision"])
    out = exp.art / "supplement/exclusive" / gpu["job"]
    order = corpus.orders[str(exp.spec["tuning_seed"])]
    n = exp.spec["training"]["effective_batch"]
    rows = []
    for cid, method in exp.spec["methods"].items():
        prior = read(original / original_gpu["uuid"] / (cid + ".json"))
        steps = 50 if cid == "DPO-A" else 26
        grid_lr = exp.spec["optimizers"][method["optimizer"]]["grid"][1]
        cfg = configuration(exp, cid, exp.spec["tuning_seed"], "benchmark", grid_lr,
                            method["beta"], steps, selections["micro"], selections["precision"])
        batches = [order[i:i+n] for i in range(0, steps*n, n)]
        if cfg != prior["config"] or batches != prior["order"]:
            raise ValueError(f"Original config or benchmark batches differ for {cid}")
        path = out / (cid + ".json")
        key = digest([prior["key"], gpu["job"], "exclusive-node-v1"])
        if path.exists() and read(path)["key"] == key:
            record = read(path)
        else:
            start = exclusive_snapshot()
            raw = timed(exp, corpus, refs, cfg, batches, 10)
            end = exclusive_snapshot()
            record = {"key": key, "gpu": gpu, "config": cfg, "order": batches, "raw": raw,
                      "start": start, "end": end, "git": git_version()}
            write_json(path, record)
            release()
        raw = record["raw"]
        if len(raw) != steps or any((r["step"], r["answer_tokens"], r["padded_positions"])
                                   != (p["step"], p["answer_tokens"], p["padded_positions"])
                                   for r, p in zip(raw, prior["raw"])):
            raise ValueError(f"Measured workload differs for {cid}")
        window = raw[10:26]
        elapsed = sum(r["seconds"] for r in window)
        row = {"config_id": cid, "seconds_per_update": elapsed / len(window),
               "answer_tokens_per_second": sum(r["answer_tokens"] for r in window) / elapsed,
               "padded_positions": sum(r["padded_positions"] for r in window),
               "peak_GiB": max(r["peak_bytes"] for r in window) / 2**30,
               "shared_seconds_per_update": prior["seconds_per_update"],
               "steps_11_50_seconds_per_update": np.mean([r["seconds"] for r in raw[10:50]]) if cid == "DPO-A" else None,
               "gpu_uuid": gpu["uuid"], "job": gpu["job"]}
        rows.append(row)
        print(cid, "exclusive seconds/update", row["seconds_per_update"], flush=True)
    csv_table(out / "exclusive_timings.csv", rows)
    seconds = {r["config_id"]: r["seconds_per_update"] for r in rows}
    with (exp.art / "results/convergence.csv").open() as stream:
        convergence = list(csv.DictReader(stream))
    for row in convergence:
        k = row["first_observed_step"]
        row["shared_estimated_seconds"] = row.pop("estimated_exclusive_seconds")
        row["estimated_exclusive_seconds"] = int(k) * seconds[row["config_id"]] if k else None
    csv_table(out / "exclusive_convergence.csv", convergence)
    write_json(out / "completed.json", {"git": git_version(), "gpu": gpu, "manifest": corpus.manifest["hash"],
               "configs": [r["config_id"] for r in rows], "start": first_snapshot, "end": exclusive_snapshot(),
               "sha256": {p.name: sha(p) for p in sorted(out.glob("*.csv"))}})
