"""Export aligned endpoint scores from the completed experiment, without response text."""

import argparse
import csv
from pathlib import Path

import numpy as np

from prefopt.storage import Experiment, read, sha
from prefopt.summarize import ordered_predictions


def export(exp, output):
    prompt_ids = read(exp.data / "ids.json")["test"]
    seeds = exp.spec["formal_seeds"]
    methods = list(exp.spec["methods"])
    rules = exp.spec["training"]
    with (exp.art / "results/per_seed.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    indexed = {(r["config_id"], r["seed"]): r for r in rows}
    expected = {("Base", "single")} | {(m, str(s)) for m in methods for s in seeds}
    if len(rows) != len(expected) or set(indexed) != expected:
        raise ValueError("Missing or duplicate endpoints")
    base_run = exp.art / indexed["Base", "single"]["run"]
    relative = "predictions/test-0000.parquet"
    if sha(base_run / relative) != read(base_run / "done.json")["checksums"][relative]:
        raise ValueError("Base checksum differs")
    base = ordered_predictions(base_run / relative, prompt_ids, "Base", "single", 0, "test")
    if not np.array_equal(base[:2], base[4:]):
        raise ValueError("Base and frozen reference differ")
    scores = []
    for method in methods:
        by_seed = []
        for seed in seeds:
            row = indexed[method, str(seed)]
            path = exp.art / row["predictions"]
            if sha(path) != read(exp.art / row["run"] / "test.json")["sha256"]:
                raise ValueError(f"Prediction checksum differs: {path}")
            raw = ordered_predictions(path, prompt_ids, method, seed, int(row["step"]), "test")
            if not np.array_equal(raw[2:], base[2:]):
                raise ValueError(f"Reference or lengths differ: {path}")
            by_seed.append(raw[:2])
        scores.append(by_seed)
    np.savez_compressed(output, scores=np.array(scores), base=base[:2], lengths=base[2:4],
                        methods=methods, seeds=seeds, prompt_ids=prompt_ids, tie=rules["tie"],
                        bootstrap_samples=rules["bootstrap_samples"], bootstrap_seed=rules["bootstrap_seed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(Experiment.load(artifacts=args.artifacts), args.output)
