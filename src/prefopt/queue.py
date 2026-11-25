import fcntl
import os
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from .data import Corpus
from .evaluate import evaluate
from .reference import References, cache_paths, reference
from .hardware import gpu_info
from .storage import canonical, digest, git_version, read, sha, write_json, write_lines
from .train import Engine, checkpoint_path, complete, configuration, engine_signature, run_dir


def devices(requested):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    if not os.getenv("SLURM_JOB_ID") or not all(visible):
        raise RuntimeError("GPU worker dispatch requires CUDA_VISIBLE_DEVICES from Slurm")
    supplied = requested.split(",") if requested else visible
    global_ids = os.getenv("SLURM_JOB_GPUS","").split(",")
    if requested and len(global_ids)==len(visible) and set(supplied).issubset(global_ids):
        supplied = [visible[global_ids.index(i)] for i in supplied]
    if len(set(supplied)) != len(supplied) or not set(supplied).issubset(visible):
        raise ValueError(f"Requested GPU list {supplied} outside Slurm allocation {visible}")
    return supplied


def dispatch(exp, groups, requested=None):
    if not groups:
        return
    slots = devices(requested)
    work = queue.Queue()
    for group in groups:
        work.put(group)
    log = exp.art/"queue"/f"dispatch-{os.environ['SLURM_JOB_ID']}-{time.time_ns()}.jsonl"
    log.parent.mkdir(parents=True,exist_ok=True)
    mutex = threading.Lock()
    stop = threading.Event()

    def worker(slot):
        while not stop.is_set():
            try:
                group = work.get_nowait()
            except queue.Empty:
                return
            try:
                for task in group:
                    cfg = task["config"]
                    with mutex, log.open("a") as out:
                        out.write(canonical({"time":time.time(),"gpu":slot,"action":task["action"],"phase":cfg["phase"],
                                             "id":cfg["config_id"],"seed":cfg["seed"],"lr":cfg["lr"],"key":cfg["key"]})+"\n")
                    env = {**os.environ,"CUDA_VISIBLE_DEVICES":slot,"PREFOPT_PARALLEL_SLOTS":str(len(slots))}
                    subprocess.run([sys.executable,"-m","prefopt","worker","--config",str(exp.config),
                                    "--artifacts",str(exp.art),"--task",canonical(task)],env=env,check=True)
            except BaseException:
                stop.set()
                raise
            finally:
                work.task_done()

    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        futures = [pool.submit(worker,slot) for slot in slots]
        for future in futures:
            future.result()


def locked(exp, path=None):
    obj = read(Path(path) if path else exp.art/"selection/locked.json")
    if obj["manifest"] != exp.manifest()["hash"] or obj["engine"] != engine_signature():
        raise ValueError("The locked grid belongs to different data or training code")
    return obj


def formal_configs(exp, selection):
    return [configuration(exp,cid,seed,"formal",hp["lr"],hp["beta"],selection["steps"],selection["micro"],selection["precision"])
            for seed in exp.spec["formal_seeds"] for cid,hp in selection["methods"].items()]


def formal(exp, gpus=None, method=None, optimizer=None, seed=None, lock=None):
    selection = locked(exp,lock)
    configs = formal_configs(exp,selection)
    write_json(exp.art/"runs/formal_manifest.json", {"lock":digest(selection),"pending":selection["pending"],
               "runs":[{"config_id":c["config_id"],"seed":c["seed"],"key":c["key"],
                        "path":str(run_dir(exp,c).relative_to(exp.art))} for c in configs]})
    picked = [c for c in configs if (method is None or c["method"] == method) and
              (optimizer is None or c["optimizer"] == optimizer) and (seed is None or c["seed"] == seed)]
    if not picked:
        raise ValueError("No formal task matches the requested configuration")
    dispatch(exp,[[{"action":"fit","config":c}] for c in picked if not complete(run_dir(exp,c),c)],gpus)


def test_one(exp,cfg):
    run = run_dir(exp,cfg)
    if not complete(run,cfg):
        raise ValueError(f"Formal training incomplete: {run}")
    step = cfg["steps"]
    path = run/"predictions"/f"test-{step:04d}.parquet"
    marker = run/"test.json"
    with (run/".test.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        test_key = digest([cfg["key"],read(checkpoint_path(run,step).with_suffix(".json"))["sha256"],
                           read(cache_paths(exp,"test")[1])["key"]])
        if marker.exists() and path.exists():
            meta = read(marker)
            if meta["key"] == test_key and meta["sha256"] == sha(path):
                return
        corpus = Corpus(exp,True)
        refs = References(exp,corpus,cfg["precision"],("test",))
        engine = Engine(exp,corpus,refs,cfg)
        state = torch.load(checkpoint_path(run,step),map_location="cpu",weights_only=False)
        if state["key"] != cfg["key"] or state["step"] != step:
            raise ValueError("Final evaluation checkpoint mismatch")
        engine.load_weights(state["lora"])
        metrics = evaluate(exp,engine.model,corpus,refs,cfg,step,"test",run)
        write_json(marker,{"key":test_key,"sha256":sha(path),"metrics":metrics,"gpu":gpu_info()})
        print("Final test",cfg["config_id"],cfg["seed"],metrics["accuracy"],flush=True)


def base_once(exp, selection):
    corpus = Corpus(exp,True)
    refs = References(exp,corpus,selection["precision"],("validation","test"))
    key = digest([selection["manifest"],read(cache_paths(exp,"test")[1])["key"],selection["precision"]])
    run = exp.art/"runs/base/Base/single"/key[:12]
    cfg = {"config_id":"Base","seed":"single","phase":"base","method":"base","beta":0.0,
           "eval_micro":exp.spec["training"]["eval_micro"],"manifest":selection["manifest"],"key":key}
    marker = run/"done.json"
    if marker.exists() and all(sha(run/k)==v for k,v in read(marker)["checksums"].items()):
        return run
    write_json(run/"config.json",{"effective":cfg,"git":git_version()})
    metrics = {s:evaluate(exp,None,corpus,refs,cfg,0,s,run,True) for s in ("validation","test")}
    write_lines(run/"metrics.jsonl",[{"step":0,"eval":metrics}])
    names = ["metrics.jsonl","predictions/validation-0000.parquet","predictions/test-0000.parquet"]
    write_json(marker,{"key":key,"step":0,"status":"complete","checksums":{name:sha(run/name) for name in names}})
    return run


def final_evaluation(exp,gpus=None,lock=None):
    selection = locked(exp,lock)
    reference(exp,("test",),selection["precision"])
    base = base_once(exp,selection)
    write_json(exp.art/"runs/base_manifest.json",{"path":str(base.relative_to(exp.art))})
    torch.cuda.empty_cache()
    dispatch(exp,[[{"action":"test","config":c}] for c in formal_configs(exp,selection)],gpus)
