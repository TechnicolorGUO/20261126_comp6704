import math
import random
import time
import unicodedata
from array import array
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from .storage import digest, lines, read, sha, write_json, write_lines


MASK_RULE = "Qwen chat template with assistant generation prefix, byte-pair encode prefix and answer separately; right padding; score final answer tokens and exactly one trailing im_end; causal shift one"


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def raw_path(exp, split):
    return exp.raw / f"{split}-00000-of-00001.parquet"


def validate_pair(row):
    chosen, rejected = row["chosen"], row["rejected"]
    if not row["prompt_id"] or not row["prompt"] or not normalize(row["prompt"]):
        return "missing_prompt"
    if not chosen or not rejected or len(chosen) < 2 or chosen[:-1] != rejected[:-1]:
        return "prompt_mismatch"
    if any(branch[-1]["role"] != "assistant" for branch in (chosen, rejected)):
        return "last_role"
    answers = [branch[-1]["content"] for branch in (chosen, rejected)]
    if not all(isinstance(text, str) and text.strip() for text in answers):
        return "empty_answer"
    if answers[0].strip() == answers[1].strip():
        return "identical_answer"
    scores = [row["score_chosen"], row["score_rejected"]]
    if not all(isinstance(score, (int, float)) and math.isfinite(score) for score in scores):
        return "missing_score"
    if scores[0] <= scores[1]:
        return "nonpositive_score_gap"
    return None


def tokenize_pairs(tokenizer, rows):
    prefixes = [tokenizer.apply_chat_template(row["chosen"][:-1], tokenize=False, add_generation_prompt=True) for row in rows]
    texts = prefixes + [row[branch][-1]["content"] for branch in ("chosen", "rejected") for row in rows]
    tokens = tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
    n = len(rows)
    for i, row in enumerate(rows):
        item = {"prompt_id": row["prompt_id"], "prefix": array("I", tokens[i])}
        for j, branch in enumerate(("chosen", "rejected"), 1):
            answer = tokens[i + j*n]
            while answer and answer[-1] == tokenizer.eos_token_id:
                answer.pop()
            item[branch] = array("I", [*answer, tokenizer.eos_token_id])
        yield item


def pair_length(row):
    return len(row["prefix"]) + max(len(row["chosen"]), len(row["rejected"]))


def distribution(values):
    if not values:
        return {}
    keys = ["min", "p25", "median", "p75", "p90", "max"]
    return dict(zip(keys, np.percentile(values, [0, 25, 50, 75, 90, 100]).tolist()))


def lengths(rows):
    return {
        "max_branch": distribution([pair_length(row) for row in rows]),
        **{name: distribution([len(row[name]) for row in rows]) for name in ("prefix", "chosen", "rejected")},
    }


def filtered(path, tokenizer, limit, excluded):
    cols = ["prompt", "prompt_id", "chosen", "rejected", "score_chosen", "score_rejected"]
    seen_ids, seen_text = set(), set()
    excluded_ids, excluded_text = excluded
    reasons = Counter()
    accepted = []
    total = 0
    file = pq.ParquetFile(path)
    for batch in file.iter_batches(batch_size=128, columns=cols, use_threads=False):
        inputs = []
        normalized = []
        for row in batch.to_pylist():
            total += 1
            reason = validate_pair(row)
            text = normalize(row["prompt"] or "")
            if not reason and (row["prompt_id"] in excluded_ids or text in excluded_text):
                reason = "overlaps_official_test"
            if reason:
                reasons[reason] += 1
            else:
                inputs.append(row)
                normalized.append(text)
        if not inputs:
            continue
        for row, text in zip(tokenize_pairs(tokenizer, inputs), normalized):
            pid = row["prompt_id"]
            if pair_length(row) > limit:
                reasons["over_length"] += 1
            elif min(len(row["chosen"]), len(row["rejected"])) <= 1:
                reasons["empty_tokenized_answer"] += 1
            elif row["chosen"] == row["rejected"]:
                reasons["identical_tokens"] += 1
            elif pid in seen_ids or text in seen_text:
                reasons["duplicate"] += 1
            else:
                accepted.append(row)
                seen_ids.add(pid)
                seen_text.add(text)
    assert total == len(accepted) + sum(reasons.values())
    return accepted, {"official": total, "eligible": len(accepted), "eligible_rate": len(accepted)/total,
                      "excluded": dict(reasons), "eligible_lengths": lengths(accepted)}


def epoch_order(records, ids, rng, effective=16):
    shuffled = list(ids)
    rng.shuffle(shuffled)
    batches = []
    for start in range(0, len(shuffled), 8*effective):
        bucket = sorted(shuffled[start:start + 8*effective], key=lambda key: pair_length(records[key]))
        batches.extend(bucket[j:j+effective] for j in range(0, len(bucket), effective))
    rng.shuffle(batches)
    return [pid for batch in batches for pid in batch]


def build_orders(train, spec):
    index = {row["prompt_id"]: row for row in train}
    seeds, tune = spec["formal_seeds"], spec["tuning_seed"]
    source = list(index)
    subset = random.Random(tune).sample(source, spec["dataset"]["tuning"])
    orders = {str(tune): epoch_order(index, subset, random.Random(tune))}
    for seed in seeds:
        rng = random.Random(seed)
        orders[str(seed)] = epoch_order(index, source, rng) + epoch_order(index, source, rng)
    return orders


def prepare(exp, limit=None):
    started = time.monotonic()
    dspec = exp.spec["dataset"]
    limit = limit or dspec["max_length"]
    tokenizer = AutoTokenizer.from_pretrained(exp.model, local_files_only=True)
    meta = {"dataset_revision": dspec["revision"], "model_revision": exp.spec["model"]["revision"],
            "tokenizer_revision": exp.spec["model"]["revision"], "template_sha256": digest(tokenizer.chat_template),
            "mask": MASK_RULE, "eos": tokenizer.eos_token_id, "pad": tokenizer.pad_token_id,
            "max_length": limit, "selection": dspec, "seeds": [exp.spec["tuning_seed"], *exp.spec["formal_seeds"]]}
    target = exp.data / "manifest.json"
    if target.exists():
        old = read(target)
        if old["metadata"] == meta and all(sha(exp.data / name) == h for name, h in old["files"].items()):
            return old
    for split, expected in dspec["raw_sha256"].items():
        if sha(raw_path(exp, split)) != expected:
            raise ValueError(f"Raw data checksum mismatch: {split}")
    if sha(exp.model / "model.safetensors") != exp.spec["model"]["weights_sha256"]:
        raise ValueError("Model checksum mismatch")
    test_path = raw_path(exp, "test_prefs")
    raw_test = pq.read_table(test_path, columns=["prompt", "prompt_id"]).to_pylist()
    exclusions = ({r["prompt_id"] for r in raw_test}, {normalize(r["prompt"] or "") for r in raw_test})
    test, test_stats = filtered(test_path, tokenizer, limit, (set(), set()))
    valid, train_stats = filtered(raw_path(exp, "train_prefs"), tokenizer, limit, exclusions)
    rng = random.Random(dspec["seed"])
    sample = rng.sample(valid, dspec["train"] + dspec["validation"])
    train, validation = sample[:dspec["train"]], sample[dspec["train"]:]
    splits = {"train": train, "validation": validation, "test": test}
    ids = {name: [r["prompt_id"] for r in rows] for name, rows in splits.items()}
    ids["probe"] = rng.sample(ids["train"], dspec["probe"])
    orders = build_orders(train, exp.spec)
    ids["tuning"] = orders[str(exp.spec["tuning_seed"])]
    files = {}
    for name, rows in splits.items():
        path = exp.data / (name + ".jsonl")
        write_lines(path, ({"prompt_id": r["prompt_id"], **{k: list(r[k]) for k in ("prefix", "chosen", "rejected")}} for r in rows))
        files[path.name] = sha(path)
    for name, obj in (("ids.json", ids), ("orders.json", orders)):
        write_json(exp.data / name, obj)
        files[name] = sha(exp.data / name)
    stats = {"train_prefs": train_stats, "test_prefs": test_stats,
             "selected": {key: {"pairs": len(rows), "lengths": lengths(rows)} for key, rows in splits.items()}}
    write_json(exp.data / "filtering.json", stats)
    files["filtering.json"] = sha(exp.data / "filtering.json")
    manifest = {"metadata": meta, "files": files, "hash": digest([meta, files]),
                "counts": {k: len(v) for k,v in ids.items()}, "seconds": time.monotonic()-started}
    write_json(target, manifest)
    print("Prepared", manifest["counts"], "seconds", round(manifest["seconds"],1), flush=True)
    return manifest


class Corpus:
    def __init__(self, exp, include_test=False):
        self.manifest = exp.manifest()
        self.ids = read(exp.data / "ids.json")
        self.orders = read(exp.data / "orders.json")
        self.rows = {}
        splits = ("train", "validation", "test") if include_test else ("train", "validation")
        for split in splits:
            for r in lines(exp.data / f"{split}.jsonl"):
                self.rows[r["prompt_id"]] = r
        self.pad = self.manifest["metadata"]["pad"]

    def batch(self, ids):
        return [self.rows[pid] for pid in ids]
