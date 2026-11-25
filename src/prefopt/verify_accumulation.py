"""Measure the full-versus-microbatch parameter displacement at both arithmetic precisions."""

import gc

import torch

from .data import Corpus, pair_length
from .hardware import gpu_info
from .reference import References
from .storage import digest, read, write_json
from .train import Engine, configuration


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
    previous = torch.get_float32_matmul_precision()
    results = {}
    sizes = sorted({4, runtime["micro"], 16}, reverse=True)
    try:
        for precision in ("fp32", runtime["precision"]):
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
            full = deltas[16]
            comparisons = {}
            for size in sizes:
                difference = deltas[size]-full
                comparisons[str(size)] = {"relative_l2":(difference.norm()/full.norm()).item(),
                                          "max_absolute":difference.abs().max().item(),
                                          "update_norm":deltas[size].norm().item()}
            results[precision] = comparisons
    finally:
        torch.set_float32_matmul_precision(previous)
    write_json(dest,{"key":key,"config":cfg,"ids":ids,"deployed_micro":runtime["micro"],
                     "gpu":gpu_info(),"against_full_batch":results,"fp32_relative_tolerance":0.002,
                     "fp32_passed":all(r["relative_l2"] <= 0.002 for r in results["fp32"].values())})
    print("Real-data accumulation control",results,flush=True)
