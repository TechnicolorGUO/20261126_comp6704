"""Rebuild and check the v0 report tables and figures on a CPU from the included scores."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prefopt.figures import figures
from prefopt.statistics import credits, main_table, paired_table


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def figure_rows(path):
    def typed(value):
        if value == "":
            return None
        if value in ("True", "False"):
            return value == "True"
        try:
            return float(value)
        except ValueError:
            return value
    return [{k: typed(v) for k, v in row.items()} for row in csv_rows(path)]


def write_checked(path, rows, reference):
    """Compare every reconstructed cell with the published table before writing."""
    expected = csv_rows(reference)
    fields = list(expected[0])
    if len(rows) != len(expected) or set().union(*(r.keys() for r in rows)) != set(fields):
        raise ValueError(f"Table shape differs: {reference}")
    for i, (actual, old) in enumerate(zip(rows, expected)):
        for field, recorded in old.items():
            value = actual.get(field)
            if value is None:
                valid = recorded == ""
            elif isinstance(value, (int, float, np.number)):
                valid = math.isclose(float(value), float(recorded), rel_tol=0, abs_tol=1e-9)
            else:
                valid = str(value) == recorded
            if not valid:
                raise ValueError(f"{reference.name} row {i+1}, {field}: {value} differs from {recorded}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def score_rules(pair, base, lengths, tie):
    chosen, rejected = pair
    return {
        "mean_token_logprob": credits(chosen / lengths[0] - rejected / lengths[1], tie),
        "sequence_sum_logprob": credits(chosen - rejected, tie),
        "reference_adjusted_sequence_sum": credits((chosen - base[0]) - (rejected - base[1]), tie),
    }


def comparisons(all_scores, base_scores, ratio, seeds, samples, rng_seed):
    rows = []
    masks = {"all": np.ones(len(ratio), dtype=bool), "0.8_to_1.25": (ratio >= .8) & (ratio <= 1.25)}
    for group, mask in masks.items():
        n = int(mask.sum())
        draws = np.random.default_rng(rng_seed).integers(n, size=(samples, n), dtype=np.int32)
        for rule in base_scores:
            subset = {key: scores[rule][mask] for key, scores in all_scores.items()}
            scores = {m: np.array([subset[m, s] for s in seeds]) for m in ("SFT", "DPO-A", "SimPO-A")}
            simpo = (100 * scores["SimPO-A"]).mean(axis=0)
            lo, hi = np.percentile(simpo[draws].mean(axis=1), [2.5, 97.5])
            row = dict(length_ratio=group, score_rule=rule, n_prompts=n, n_formal_seeds=len(seeds),
                       base_accuracy_pct=100*base_scores[rule][mask].mean(),
                       sft_accuracy_pct=100*scores["SFT"].mean(), dpo_a_accuracy_pct=100*scores["DPO-A"].mean(),
                       simpo_a_accuracy_pct=simpo.mean(), simpo_a_accuracy_low95_pct=lo, simpo_a_accuracy_high95_pct=hi)
            for method, label in (("SFT", "simpo_a_minus_sft"), ("DPO-A", "simpo_a_minus_dpo_a")):
                delta = (100*(scores["SimPO-A"]-scores[method])).mean(axis=0)
                lo, hi = np.percentile(delta[draws].mean(axis=1), [2.5, 97.5])
                row.update({label+"_pp": delta.mean(), label+"_low95_pp": lo, label+"_high95_pp": hi})
            rows.append({**row, "bootstrap_samples": samples, "bootstrap_seed": rng_seed})
    return rows


def agreement(outcomes, seeds, curves, locked):
    probe = {(r["config_id"], int(r["seed"]), int(r["step"])): r["loss"] for r in curves if r["split"] == "probe"}
    rows = []
    step = locked["steps"]
    for s in seeds:
        momentum, nesterov = outcomes["DPO-S", s], outcomes["DPO-N", s]
        n = len(momentum)
        agree = int(np.count_nonzero(momentum == nesterov))
        rows.append(dict(seed=s, learning_rate=locked["methods"]["DPO-S"]["lr"], step=step,
                         score_rule="mean_token_logprob", n_prompts=n, n_agree=agree, n_differ=n-agree,
                         agreement_pct=100*agree/n, nesterov_minus_momentum_pp=100*(nesterov-momentum).mean(),
                         initial_probe_dpo_loss=probe["DPO-S", s, 0], momentum_endpoint_probe_dpo_loss=probe["DPO-S", s, step],
                         nesterov_endpoint_probe_dpo_loss=probe["DPO-N", s, step]))
    return rows


def reproduce(output):
    output.mkdir(parents=True, exist_ok=True)
    inputs = ROOT / "reports/inputs"
    results = ROOT / "reports/results"
    if output.resolve() == results.resolve():
        raise ValueError("Use a separate directory for rebuilt outputs")
    spec = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text())
    locked = json.loads((inputs / "locked.json").read_text())
    timings = json.loads((inputs / "timings.json").read_text())
    with np.load(inputs / "test_scores.npz", allow_pickle=False) as data:
        base, lengths = data["base"], data["lengths"]
        seeds = data["seeds"].tolist()
        ids = data["prompt_ids"].tolist()
        methods = data["methods"].tolist()
        if (len(ids) != len(set(ids)) or methods != list(spec["methods"]) or seeds != spec["formal_seeds"]
                or data["scores"].shape != (len(methods), len(seeds), 2, len(ids))):
            raise ValueError("Endpoint scores and configured experiment disagree")
        tie = float(data["tie"])
        samples, rng_seed = int(data["bootstrap_samples"]), int(data["bootstrap_seed"])
        base_scores = score_rules(base, base, lengths, tie)
        all_scores = {}
        for method, runs in zip(methods, data["scores"]):
            for seed, pair in zip(seeds, runs):
                all_scores[method, seed] = score_rules(pair, base, lengths, tie)
    curves = figure_rows(results / "curves.csv")
    candidates = figure_rows(results / "selection.csv")
    primary = {k: v["mean_token_logprob"] for k, v in all_scores.items()}
    tables = {
        "main.csv": main_table(base_scores["mean_token_logprob"], primary, seeds, locked, timings, spec["methods"]),
        "paired.csv": paired_table(primary, seeds, samples, rng_seed),
        "scoring_rule_comparison.csv": comparisons(all_scores, base_scores, lengths[0]/lengths[1], seeds, samples, rng_seed),
        "sgd_endpoint_agreement.csv": agreement(primary, seeds, curves, locked),
    }
    for name, rows in tables.items():
        write_checked(output / name, rows, results / name)
    figures(output, curves, candidates, locked)
    print(f"Verified four tables and rebuilt three figures (PDF and PNG) under {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/report-v0")
    reproduce(parser.parse_args().output)
