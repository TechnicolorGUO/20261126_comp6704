import time
from pathlib import Path

import numpy as np
import torch

from .data import Corpus
from .evaluate import read_table, score_pairs, write_table
from .hardware import gpu_info
from .scoring import load_model
from .storage import digest, read, sha, write_json


def cache_paths(exp, split):
    root = exp.art / "reference"
    return root / (split + ".parquet"), root / (split + ".json")


def cache_key(corpus, split, precision):
    return digest([corpus.manifest["hash"], corpus.manifest["metadata"], split, corpus.ids[split], precision,
                   sha(Path(__file__).with_name("scoring.py"))])


def check_rows(corpus, ids, rows):
    by_id = {r["prompt_id"]: r for r in rows}
    if len(by_id) != len(rows) or set(by_id) != set(ids):
        raise ValueError("Reference ID coverage differs from manifest")
    for pid in ids:
        src, ref = corpus.rows[pid], by_id[pid]
        if (len(src["chosen"]), len(src["rejected"])) != (ref["lc"], ref["lr"]):
            raise ValueError(f"Reference lengths differ for {pid}")
        if not np.isfinite([ref["chosen"], ref["rejected"]]).all():
            raise FloatingPointError(f"Invalid reference scores for {pid}")
    return by_id


def reference(exp, splits=("train", "validation"), precision=None):
    if "test" in splits and not (exp.art/"selection/locked.json").exists():
        raise RuntimeError("Final test scoring requires a locked selection")
    precision = precision or ("bf16" if torch.cuda.is_bf16_supported() else "fp16")
    corpus = Corpus(exp, include_test="test" in splits)
    net = None
    for split in splits:
        path, meta_path = cache_paths(exp, split)
        key = cache_key(corpus, split, precision)
        if meta_path.exists() and path.exists():
            meta = read(meta_path)
            if meta["key"] == key and sha(path) == meta["sha256"]:
                check_rows(corpus, corpus.ids[split], read_table(path))
                continue
        if net is None:
            net = load_model(exp, 11, False, precision)
        torch.cuda.synchronize()
        start = time.monotonic()
        rows = score_pairs(net, corpus, corpus.ids[split], exp.spec["training"]["eval_micro"])
        torch.cuda.synchronize()
        elapsed = time.monotonic()-start
        check_rows(corpus, corpus.ids[split], rows)
        write_start = time.monotonic()
        write_table(path, rows)
        write_json(meta_path, {"key": key, "sha256": sha(path), "manifest": corpus.manifest["hash"],
                               "rules": corpus.manifest["metadata"], "split": split, "pairs": len(rows),
                               "precision": precision, "seconds": elapsed, "write_seconds": time.monotonic()-write_start,
                               "gpu": gpu_info()})
        print("Reference", split, len(rows), "seconds", round(elapsed,1), flush=True)


class References:
    def __init__(self, exp, corpus, precision, splits=("train", "validation")):
        self.data = {}
        for split in splits:
            path, meta_path = cache_paths(exp, split)
            meta = read(meta_path)
            if meta["key"] != cache_key(corpus, split, precision) or sha(path) != meta["sha256"]:
                raise ValueError("Stale reference cache: " + split)
            self.data.update(check_rows(corpus, corpus.ids[split], read_table(path)))

    def tensors(self, ids, device):
        return tuple(torch.tensor([self.data[pid][key] for pid in ids], dtype=torch.float32, device=device)
                     for key in ("chosen", "rejected"))
