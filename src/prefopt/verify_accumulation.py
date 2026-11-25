"""Measure the full-versus-microbatch parameter displacement at both arithmetic precisions."""

import gc
import random

import numpy as np
import torch

from .data import Corpus, pair_length
from .hardware import gpu_info
from .reference import References
from .storage import digest, git_version, read, write_json
from .train import Engine, configuration


def compare_updates(exp, corpus, refs, cfg, ids, sizes):
    """Compare actual one-step LoRA displacements from identical initialization."""
    previous = torch.get_float32_matmul_precision()
    results = {}
    try:
        for precision in ("fp32", cfg["precision"]):
            deltas = {}
            initial = None
            for size in sizes:
                engine = Engine(exp,corpus,refs,{**cfg,"micro":size})
                if precision == "fp32":
                    # Start from the identical pinned Qwen weights and disable TF32 for the arithmetic control.
                    engine.model.float()
                    torch.set_float32_matmul_precision("highest")
                before = torch.cat([p.detach().cpu().flatten() for p in engine.params.values()])
                if initial is None:
                    initial = before
                elif not torch.equal(initial,before):
                    raise ValueError("The adapter initializations do not match")
                engine.update(ids,1)
                after = torch.cat([p.detach().cpu().flatten() for p in engine.params.values()])
                deltas[size] = after-before
                del engine
                gc.collect()
                torch.cuda.empty_cache()
            full = deltas[cfg["effective_batch"]]
            if not torch.isfinite(full).all() or full.norm() == 0:
                raise ValueError("Invalid full-batch update")
            comparisons = {}
            for size in sizes:
                difference = deltas[size]-full
                comparisons[str(size)] = {"relative_l2":(difference.norm()/full.norm()).item(),
                                          "max_absolute":difference.abs().max().item(),
                                          "update_norm":deltas[size].norm().item()}
            results[precision] = comparisons
    finally:
        torch.set_float32_matmul_precision(previous)
    return results


def verify_accumulation(exp):
    runtime = read(exp.art/"benchmarks/runtime.json")
    corpus = Corpus(exp)
    ids = sorted(corpus.ids["train"], key=lambda pid: pair_length(corpus.rows[pid]))[:16]
    refs = References(exp, corpus, runtime["precision"])
    cfg = configuration(exp,"DPO-S",exp.spec["tuning_seed"],"smoke",0.01,0.1,1,16,runtime["precision"])
    key = digest([cfg["key"],runtime["micro"],ids,"fp32-and-deployment-precision-v1"])
    dest = exp.art/"smoke/accumulation.json"
    if dest.exists() and read(dest)["key"] == key:
        return
    results = compare_updates(exp, corpus, refs, cfg, ids, sorted({4, runtime["micro"], 16}, reverse=True))
    write_json(dest,{"key":key,"config":cfg,"ids":ids,"deployed_micro":runtime["micro"],
                     "gpu":gpu_info(),"against_full_batch":results,"fp32_relative_tolerance":0.002,
                     "fp32_passed":all(r["relative_l2"] <= 0.002 for r in results["fp32"].values())})
    print("Real-data accumulation control",results,flush=True)


def verify_by_length(exp):
    from .summarize import csv_table

    runtime = read(exp.art / "benchmarks/runtime.json")
    corpus = Corpus(exp)
    precision = runtime["precision"]
    micro = runtime["micro"]
    refs = References(exp, corpus, precision)
    batch = exp.spec["training"]["effective_batch"]
    cfg = configuration(exp, "DPO-S", exp.spec["tuning_seed"], "smoke", 0.01, 0.1, 1, batch, precision)
    gpu = gpu_info()
    out = exp.art / "supplement" / "precision" / gpu["job"]
    rng = random.Random(exp.spec["dataset"]["seed"])
    ordered = sorted(corpus.ids["train"], key=lambda pid: (pair_length(corpus.rows[pid]), pid))
    groups = np.array_split(ordered, 3)
    rows = []
    for label, pool in zip(("short", "medium", "long"), groups):
        sample = rng.sample(pool.tolist(), 3 * batch)
        for i in range(3):
            ids = sample[i*batch:(i+1)*batch]
            dest = out / f"{label}-{i+1}.json"
            key = digest([cfg["key"], micro, ids, gpu["uuid"], "length-stratified-v1"])
            if dest.exists() and read(dest)["key"] == key:
                record = read(dest)
            else:
                results = compare_updates(exp, corpus, refs, cfg, ids, (batch, micro))
                record = {"key": key, "ids": ids, "config": cfg, "micro": micro, "gpu": gpu,
                          "git": git_version(), "against_full_batch": results}
                write_json(dest, record)
            lengths = [pair_length(corpus.rows[pid]) for pid in ids]
            results = record["against_full_batch"]
            row = {"stratum": label, "batch": i+1, "prompts": batch, "min_tokens": min(lengths),
                   "max_tokens": max(lengths), "median_tokens": float(np.median(lengths)),
                   "ids_sha256": digest(ids), "micro": micro, "job": gpu["job"]}
            for dtype in ("fp32", precision):
                comparison = results[dtype][str(micro)]
                row[f"{dtype}_relative_l2_pct"] = 100 * comparison["relative_l2"]
                row[f"{dtype}_max_abs"] = comparison["max_absolute"]
            rows.append(row)
            print(label, i+1, "relative L2 (%)", row["fp32_relative_l2_pct"],
                  row[f"{precision}_relative_l2_pct"], flush=True)
    csv_table(out / "accumulation_by_length.csv", rows)
