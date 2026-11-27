import gc
import os
import subprocess
import time
from datetime import datetime, timedelta

import torch

from .data import Corpus, pair_length, prepare
from .reference import References, reference
from .hardware import gpu_info
from .smoke import smoke
from .storage import digest, read, write_json
from .train import Engine, configuration, engine_signature


def snapshot():
    commands = {"queue":["squeue","-h","-p","gpu","-o","%i|%T|%q|%b"],
                "devices":["nvidia-smi","--query-gpu=index,uuid,utilization.gpu,memory.used","--format=csv,noheader,nounits"]}
    return {k:subprocess.run(cmd,capture_output=True,text=True,timeout=20).stdout.strip().splitlines()
            for k,cmd in commands.items()}


def release():
    gc.collect()
    torch.cuda.empty_cache()


def timed(exp, corpus, refs, cfg, batches, warm_count):
    engine = Engine(exp,corpus,refs,cfg)
    raw = []
    for i, block in enumerate(batches,1):
        torch.cuda.synchronize()
        if i == warm_count+1:
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        stats = engine.update(block,i)
        torch.cuda.synchronize()
        raw.append({**stats, "step":i,"seconds":time.monotonic()-start, "peak_bytes":torch.cuda.max_memory_allocated()})
    return raw


def calibrate(exp, corpus, refs, precision, gpu):
    mid = exp.spec["optimizers"]["adamw"]["grid"][1]
    order = corpus.orders[str(exp.spec["tuning_seed"])]
    by_length = sorted(corpus.ids["train"], key=lambda key:pair_length(corpus.rows[key]))
    batches = [order[:16],by_length[-16:],by_length[:16],by_length[len(by_length)//2:len(by_length)//2+16],order[128:144]]
    measurements = []
    sizes = [*exp.spec["training"]["micro_candidates"],2,1]
    for micro in sizes:
        if micro < 4 and any("seconds" in row for row in measurements):
            break
        cfg = configuration(exp,"DPO-A",11,"benchmark",mid,0.1,len(batches),micro,precision)
        try:
            raw = timed(exp,corpus,refs,cfg,batches,1)
            measurements.append({"micro":micro,"seconds":sum(r["seconds"] for r in raw[1:])/4,
                                 "accumulation":16//micro,"raw":raw})
        except torch.cuda.OutOfMemoryError as exc:
            measurements.append({"micro":micro,"oom":str(exc)})
        release()
    path = exp.art/"benchmarks"/f"micro-{corpus.manifest['metadata']['max_length']}.json"
    write_json(path,{"gpu":gpu,"measurements":measurements,"batch_ids":batches})
    valid = [r for r in measurements if "seconds" in r]
    return min(valid,key=lambda row:row["seconds"])["micro"] if valid else None


def benchmark(exp):
    directory = exp.art/"benchmarks"
    end_file = directory/"budget.json"
    corpus = Corpus(exp)
    gpu = gpu_info()
    precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    engine = engine_signature()
    fixed_steps = exp.spec["training"].get("fixed_steps")
    if fixed_steps is not None and fixed_steps not in (exp.spec["training"]["full_steps"], exp.spec["training"]["short_steps"]):
        raise ValueError("fixed_steps must be one of the two configured budgets")
    if end_file.exists():
        prev = read(end_file)
        if prev["manifest"] == corpus.manifest["hash"] and prev["engine"] == engine:
            if fixed_steps is not None and prev["steps"] != fixed_steps:
                raise ValueError("Saved budget differs from fixed_steps. Use a fresh artifact directory.")
            return
    gating = read(exp.art/"smoke/passed.json")
    refs = References(exp,corpus,precision)
    micro = calibrate(exp,corpus,refs,precision,gpu)
    if not micro:
        fallback = exp.spec["dataset"]["fallback_length"]
        if corpus.manifest["metadata"]["max_length"] <= fallback:
            raise RuntimeError("Even one pair exceeds available memory at fallback sequence length")
        prepare(exp,fallback)
        reference(exp)
        smoke(exp)
        return benchmark(exp)
    runtime = {"micro":micro,"accumulation":16//micro,"precision":precision,
               "max_length":corpus.manifest["metadata"]["max_length"],"manifest":corpus.manifest["hash"],"gpu":gpu}
    write_json(directory/"runtime.json",runtime)
    order = corpus.orders[str(exp.spec["tuning_seed"])]
    source = [order[i:i+16] for i in range(0,len(order),16)]
    measured = {}
    hardware = directory/gpu["uuid"]
    for cid, method in exp.spec["methods"].items():
        steps = 50 if cid == "DPO-A" else 26
        mid = exp.spec["optimizers"][method["optimizer"]]["grid"][1]
        cfg = configuration(exp,cid,11,"benchmark",mid,method["beta"],steps,micro,precision)
        path = hardware/(cid+".json")
        key = digest([cfg["key"],gpu["uuid"],source[:steps]])
        if path.exists() and read(path)["key"] == key:
            measured[cid] = read(path)
            continue
        start = snapshot()
        raw = timed(exp,corpus,refs,cfg,source[:steps],10)
        window = raw[10:26]
        elapsed = sum(r["seconds"] for r in window)
        record = {"key":key,"config":cfg,"gpu":gpu,"raw":raw,"order":source[:steps],"start":start,"end":snapshot(),
                  "seconds_per_update":elapsed/16, "tokens_per_second":sum(r["answer_tokens"] for r in window)/elapsed,
                  "padded_positions":sum(r["padded_positions"] for r in window),"peak_bytes":max(r["peak_bytes"] for r in window)}
        write_json(path,record)
        measured[cid]=record
        print("Benchmark",cid,"s/update",round(elapsed/16,3),"peak GiB",round(record["peak_bytes"]/2**30,2),flush=True)
        release()
    tc = {k:r["seconds_per_update"] for k,r in measured.items()}
    dpo40 = sum(r["seconds"] for r in measured["DPO-A"]["raw"][10:50])/40
    scale = dpo40/tc["DPO-A"]
    validation = gating["validation_seconds"]
    test_count = len(corpus.ids["test"])
    vwrite = gating["validation_write_seconds"]
    smoke_run = next(p.parent for p in (exp.art/"runs/smoke/DPO-A/11").glob("*/config.json")
                     if read(p)["effective"]["engine_sha256"] == engine and read(p)["effective"]["variant"] == "uninterrupted")
    cpwrite = read(smoke_run/"done.json")["totals"]["write_seconds"]
    test_seconds = (validation + vwrite)*test_count/len(corpus.ids["validation"])
    deadline = datetime.fromisoformat(exp.spec["training"]["deadline"])
    now = datetime.now(deadline.tzinfo)
    estimates = {}
    for steps in (exp.spec["training"]["full_steps"],exp.spec["training"]["short_steps"]):
        screen = 3*64*sum(tc.values())*scale
        extra = 64*(sum(tc.values())+tc["IPO-A"])*scale
        formal = len(exp.spec["formal_seeds"])*steps*sum(tc.values())*scale
        eval_writes = (37 + 27*(steps//64))*(2*(validation+vwrite) + cpwrite)
        seconds = (screen+extra+formal+eval_writes+27*test_seconds)/4 + test_seconds
        estimates[str(steps)] = {"seconds_four_gpu":seconds,"projected_finish":(now+timedelta(seconds=seconds)).isoformat(),
                                 "sweep_gpu_seconds":screen,"boundary_and_ipo_gpu_seconds":extra,
                                 "formal_training_gpu_seconds":formal,"validation_writes_gpu_seconds":eval_writes}
    full,short = exp.spec["training"]["full_steps"],exp.spec["training"]["short_steps"]
    selected = full if now+timedelta(seconds=estimates[str(full)]["seconds_four_gpu"]) <= deadline else short
    if fixed_steps is not None:
        selected = fixed_steps
    write_json(directory/"timings.json", {k:{key:r[key] for key in ("seconds_per_update","tokens_per_second","peak_bytes","padded_positions","gpu")} for k,r in measured.items()})
    write_json(end_file,{"steps":selected,"estimates":estimates,"computed_at":now.isoformat(),"deadline":deadline.isoformat(),
                         "dpo_seconds_updates_11_50":dpo40,"seconds_per_validation":validation,"estimated_test_seconds":test_seconds,
                         "test_pairs_for_time_estimate":test_count,"gpu":gpu,"job":os.getenv("SLURM_JOB_ID"),
                         "engine":engine,"manifest":corpus.manifest["hash"]})
    print("Selected common formal budget", selected, "steps",flush=True)
