import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .data import pair_length
from .objectives import credit, objective
from .scoring import collate, scores
from .storage import atomic


def write_table(path, rows):
    with atomic(path) as tmp:
        pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")


def read_table(path):
    return pq.ParquetFile(path).read().to_pylist()


@torch.inference_mode()
def score_pairs(model, corpus, ids, micro):
    training = model.training
    model.eval()
    ordered = sorted(ids, key=lambda key: pair_length(corpus.rows[key]))
    values = {}
    try:
        for i in range(0, len(ordered), micro):
            part = ordered[i:i+micro]
            batch = collate(corpus.batch(part), corpus.pad, "cuda")
            sums, sizes = scores(model, batch)
            vals = sums.cpu().tolist()
            lengths = sizes.cpu().tolist()
            for k, pid in enumerate(part):
                n = k + len(part)
                values[pid] = {"prompt_id": pid, "chosen": vals[k], "rejected": vals[n],
                               "lc": lengths[k], "lr": lengths[n]}
    finally:
        model.train(training)
    return [values[pid] for pid in ids]


def diagnostics(rows, method, beta, gamma, tie):
    c, r, lc, lr, rc, rr = [torch.tensor([x[k] for x in rows], dtype=torch.float32)
                            for k in ("chosen", "rejected", "lc", "lr", "ref_c", "ref_r")]
    if not all(t.isfinite().all() for t in (c, r, rc, rr)):
        raise FloatingPointError("non-finite prediction")
    d = c/lc-r/lr
    result = {"pairs": len(rows), "accuracy": credit(d, tie).mean().item(),
              "chosen_mean": (c/lc).mean().item(), "rejected_mean": (r/lr).mean().item(),
              "chosen_ref_change": ((c-rc)/lc).mean().item(), "rejected_ref_change": ((r-rr)/lr).mean().item(),
              "total_score_accuracy": credit(c-r,tie).mean().item(),
              "delta_mean": d.mean().item()}
    if method != "base":
        loss, h, dh = objective(method, c, r, lc, lr, rc, rr, beta, gamma)
        result["loss"] = loss.mean().item()
        if h is not None:
            result["margin_quantiles"] = np.percentile(h.numpy(), [25,50,75,90]).tolist()
            result["implicit_accuracy"] = credit(h,tie).mean().item()
            result["mean_abs_derivative"] = dh.abs().mean().item()
            if method == "hinge":
                result["inactive_fraction"] = (beta*h >= 1).float().mean().item()
            if method == "ipo":
                result["above_target_fraction"] = (h > 1/(2*beta)).float().mean().item()
    return result


def evaluate(exp, model, corpus, refs, config, step, split, run, baseline=False):
    start = time.monotonic()
    ids = corpus.ids[split]
    raw = [refs.data[pid] for pid in ids] if baseline else score_pairs(model, corpus, ids, config["eval_micro"])
    tags = {key: config[key] for key in ("config_id", "seed", "phase")}
    rows = []
    for row in raw:
        ref = refs.data[row["prompt_id"]]
        if (row["lc"], row["lr"]) != (ref["lc"], ref["lr"]):
            raise ValueError("Reference length mismatch")
        rows.append({**tags, "step": step, "split": split, **row, "ref_c": ref["chosen"], "ref_r": ref["rejected"]})
    metrics = diagnostics(rows, config["method"], config["beta"], config.get("gamma", 0.0), exp.spec["training"]["tie"])
    elapsed = time.monotonic()-start
    writing = time.monotonic()
    write_table(run / "predictions" / f"{split}-{step:04d}.parquet", rows)
    return {**metrics, "seconds": elapsed, "write_seconds": time.monotonic()-writing}
