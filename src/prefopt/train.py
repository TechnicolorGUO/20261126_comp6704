import fcntl
import math
import os
import platform
import random
import signal
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .data import Corpus
from .evaluate import evaluate
from .objectives import objective
from .optim import learning_rate, optimizer_for
from .reference import References
from .hardware import gpu_info
from .scoring import collate, load_model, scores
from .storage import atomic, canonical, digest, git_version, lines, read, sha, write_json, write_lines


def engine_signature():
    root = Path(__file__).parent
    names = ("data", "evaluate", "objectives", "optim", "reference", "scoring", "storage", "train")
    return digest({name: sha(root / (name + ".py")) for name in names})


def configuration(exp, cid, seed, phase, lr, beta, steps, micro, precision, variant=""):
    method = exp.spec["methods"][cid]
    opt = method["optimizer"]
    settings = exp.spec["training"]
    cfg = {**method, "config_id": cid, "seed": seed, "phase": phase, "lr": float(lr), "beta": beta,
           "steps": steps, "micro": micro, "precision": precision, "variant": variant,
           "effective_batch": settings["effective_batch"], "clip": settings["gradient_clip"], "warmup": settings["warmup"],
           "eval_micro": settings["eval_micro"], "log_interval": settings["log_interval"], "eval_interval": settings["eval_interval"],
           "optimizer_args": {k:v for k,v in exp.spec["optimizers"][opt].items() if k != "grid"},
           "weight_decay": 0, "lora": exp.spec["model"]["lora"], "manifest": exp.manifest()["hash"],
           "reference_key": read(exp.art/"reference/train.json")["key"],
           "engine_sha256": engine_signature()}
    cfg["key"] = digest(cfg)
    return cfg


def run_dir(exp, cfg):
    tag = f"lr{cfg['lr']:.6g}_b{cfg['beta']:.6g}_{cfg['key'][:12]}"
    return exp.art / "runs" / cfg["phase"] / cfg["config_id"] / str(cfg["seed"]) / tag


def append_event(run, event):
    with (run / "events.jsonl").open("a") as f:
        f.write(canonical({"unix": time.time(), "job": os.getenv("SLURM_JOB_ID"), **event})+"\n")


def checkpoint_path(run, step):
    return run / "checkpoints" / f"step-{step:04d}.pt"


def complete(run, cfg):
    done = run / "done.json"
    if not done.is_file():
        return False
    record = read(done)
    if record.get("key") != cfg["key"] or record.get("step") != cfg["steps"]:
        return False
    if read(run/"config.json")["effective"] != cfg:
        return False
    return all((run/name).is_file() and sha(run/name) == checksum for name, checksum in record["checksums"].items())


class Engine:
    def __init__(self, exp, corpus, refs, cfg):
        self.cfg, self.corpus, self.refs = cfg, corpus, refs
        torch.set_float32_matmul_precision("high")
        self.model = load_model(exp, cfg["seed"], True, cfg["precision"])
        self.params = {n:p for n,p in self.model.named_parameters() if p.requires_grad}
        if not self.params or any("lora_" not in n for n in self.params):
            raise ValueError("Unexpected trainable parameters")
        self.optimizer = optimizer_for(exp.spec, cfg["optimizer"], self.params.values(), cfg["lr"])
        self.scaler = torch.amp.GradScaler("cuda", enabled=cfg["precision"] == "fp16")

    def update(self, ids, step, trace=False):
        cfg = self.cfg
        if len(ids) != cfg["effective_batch"]:
            raise ValueError("Incomplete effective batch")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        actual_lr = learning_rate(self.optimizer, cfg["lr"], step, cfg["warmup"])
        old = [p.detach().clone() for p in self.params.values()] if trace else []
        totals = torch.zeros((), device="cuda", dtype=torch.float32)
        prompt_tokens = answer_tokens = positions = 0
        chosen_only = cfg["method"] == "sft"
        for i in range(0, len(ids), cfg["micro"]):
            keys = ids[i:i+cfg["micro"]]
            batch = collate(self.corpus.batch(keys), self.corpus.pad, "cuda", chosen_only)
            sums, sizes = scores(self.model, batch)
            n = len(keys)
            rc, rr = (None, None) if cfg["method"] in ("sft","simpo") else self.refs.tensors(keys, "cuda")
            losses, _, _ = objective(cfg["method"], sums[:n], sums[n:], sizes[:n], sizes[n:],
                                     rc, rr, cfg["beta"], cfg.get("gamma",0.0))
            loss = losses.sum()/len(ids)
            self.scaler.scale(loss).backward()
            totals += loss.detach()
            prompt_tokens += batch.prompt_tokens
            answer_tokens += batch.answer_tokens
            positions += batch.ids.numel()
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.params.values(), cfg["clip"])
        if not torch.isfinite(norm).item() or not torch.isfinite(totals).item():
            raise FloatingPointError(f"nonfinite gradient or loss at step {step}")
        self.scaler.step(self.optimizer)
        self.scaler.update()
        out = {"loss": totals.item(), "lr": actual_lr, "grad_norm_before_clip": norm.item(), "prompts": len(ids),
               "prompt_tokens": prompt_tokens, "answer_tokens": answer_tokens, "padded_positions": positions}
        if trace:
            deltas = torch.cat([(p.detach()-orig).flatten() for p,orig in zip(self.params.values(),old)])
            out["update_norm"] = deltas.norm().item()
            if step == 1:
                grads = torch.cat([p.grad.detach().flatten() for p in self.params.values()])
                mask = grads.abs() > 1e-5
                out["first_step_coordinates"] = int(mask.sum().item())
                if out["first_step_coordinates"]:
                    out["first_step_median_abs_delta_over_lr"] = (deltas[mask].abs()/actual_lr).median().item()
        return out

    def save(self, run, step, totals):
        path = checkpoint_path(run, step)
        payload = {"key": self.cfg["key"], "step": step, "cursor": step*self.cfg["effective_batch"],
                   "lora": {k:v.detach().cpu() for k,v in self.params.items()},
                   "optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(),
                   "schedule": {"step": step, "lr": self.optimizer.param_groups[0]["lr"], "warmup":self.cfg["warmup"]},
                   "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                   "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(), "totals": totals.copy()}
        with atomic(path) as temp:
            torch.save(payload, temp)
        write_json(path.with_suffix(".json"), {"key": self.cfg["key"], "step": step, "sha256": sha(path)})

    def restore(self, run):
        for marker in sorted((run/"checkpoints").glob("step-*.json"), reverse=True):
            meta = read(marker)
            path = marker.with_suffix(".pt")
            if meta["key"] != self.cfg["key"] or not path.exists() or sha(path) != meta["sha256"]:
                continue
            state = torch.load(path, map_location="cpu", weights_only=False)
            if state["key"] != self.cfg["key"] or state["cursor"] != state["step"]*self.cfg["effective_batch"]:
                raise ValueError("Checkpoint batch cursor or configuration differs")
            self.load_weights(state["lora"])
            self.optimizer.load_state_dict(state["optimizer"])
            self.scaler.load_state_dict(state["scaler"])
            if self.optimizer.param_groups[0]["lr"] != state["schedule"]["lr"] or state["schedule"]["step"] != state["step"]:
                raise ValueError("Warmup state mismatch")
            random.setstate(state["python_rng"])
            np.random.set_state(state["numpy_rng"])
            torch.set_rng_state(state["cpu_rng"])
            torch.cuda.set_rng_state(state["cuda_rng"])
            return state["step"], state["totals"]
        return 0, {"train_seconds": 0.0,"eval_seconds": 0.0,"write_seconds": 0.0,
                   "prompts": 0,"prompt_tokens": 0,"answer_tokens": 0,"padded_positions": 0}

    @torch.no_grad()
    def load_weights(self, state):
        if set(state) != set(self.params):
            raise ValueError("Checkpoint adapter parameter names differ")
        for name, param in self.params.items():
            param.copy_(state[name])


def fit(exp, cfg, stop_after=None):
    run = run_dir(exp, cfg)
    run.mkdir(parents=True, exist_ok=True)
    with (run/".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if complete(run, cfg):
            return run
        corpus = Corpus(exp)
        refs = References(exp, corpus, cfg["precision"])
        engine = Engine(exp, corpus, refs, cfg)
        gpu = gpu_info()
        if not (run/"config.json").exists():
            write_json(run/"config.json", {"effective": cfg, "git": git_version(), "gpu": gpu,
                       "python": platform.python_version(), "cuda": torch.version.cuda,
                       "packages": {k:version(k) for k in ("torch","transformers","peft","numpy","pyarrow")},
                       "trainable_parameters": sum(p.numel() for p in engine.params.values())})
        cursor, totals = engine.restore(run)
        metric_path = run/"metrics.jsonl"
        metrics = [x for x in lines(metric_path) if x["step"] <= cursor] if metric_path.exists() and cursor else []
        append_event(run, {"event":"resume" if cursor else "start", "step":cursor,"gpu":gpu,
                           "allocation":os.getenv("SLURM_JOB_GPUS"),"parallel_slots":os.getenv("PREFOPT_PARALLEL_SLOTS","1")})
        if not cursor:
            metrics.append({"step":0, "eval": {s:evaluate(exp,None,corpus,refs,cfg,0,s,run,True) for s in ("probe","validation")}})
        write_lines(metric_path, metrics)
        order = corpus.orders[str(cfg["seed"])]
        pending = []
        def interrupt(signum, frame):
            pending.append(signal.Signals(signum).name)
        old_handlers = {s:signal.signal(s, interrupt) for s in (signal.SIGTERM,signal.SIGUSR1)}
        torch.cuda.reset_peak_memory_stats()
        try:
            for step in range(cursor+1, cfg["steps"]+1):
                start = time.monotonic()
                begin = (step-1)*cfg["effective_batch"]
                trace = cfg["phase"] in ("sweep","smoke") and step <= 8
                stats = engine.update(order[begin:begin+cfg["effective_batch"]], step, trace)
                torch.cuda.synchronize()
                totals["train_seconds"] += time.monotonic()-start
                for k in ("prompts","prompt_tokens","answer_tokens","padded_positions"):
                    totals[k] += stats[k]
                row = {"step":step, "train":stats}
                at_eval = step%cfg["eval_interval"] == 0 or step == cfg["steps"]
                if at_eval:
                    row["eval"] = {s:evaluate(exp,engine.model,corpus,refs,cfg,step,s,run) for s in ("probe","validation")}
                    for item in row["eval"].values():
                        totals["eval_seconds"] += item["seconds"]
                        totals["write_seconds"] += item["write_seconds"]
                if trace or at_eval or step%cfg["log_interval"] == 0 or pending or step == stop_after:
                    metrics.append(row)
                    write_lines(metric_path, metrics)
                if at_eval or pending or step == stop_after:
                    start = time.monotonic()
                    engine.save(run,step,totals)
                    totals["write_seconds"] += time.monotonic()-start
                if (pending or step == stop_after) and step < cfg["steps"]:
                    append_event(run, {"event":"interrupted", "step":step, "reason":pending or ["recovery_test"]})
                    if pending:
                        raise InterruptedError(pending[0])
                    return run
        except FloatingPointError as exc:
            write_json(run/"failed.json", {"key":cfg["key"],"step":step,"reason":str(exc),"gpu":gpu})
            append_event(run, {"event":"nonfinite","step":step,"reason":str(exc)})
            raise
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
        check = checkpoint_path(run,cfg["steps"])
        files = [metric_path, check, check.with_suffix(".json"), *sorted((run/"predictions").glob("*.parquet"))]
        # Final-test predictions are added separately after all hyperparameters are locked.
        checksums = {str(p.relative_to(run)):sha(p) for p in files if not p.name.startswith("test-")}
        write_json(run/"done.json", {"key":cfg["key"],"step":cfg["steps"],"status":"complete","gpu":gpu,
                   "totals":totals,"peak_bytes":torch.cuda.max_memory_allocated(),"checksums":checksums})
        append_event(run, {"event":"complete","step":cfg["steps"]})
        print(cfg["phase"], cfg["config_id"], cfg["seed"], cfg["lr"], "completed", cfg["steps"], flush=True)
        return run


def execute_worker(exp, task):
    if task["action"] == "test":
        from .queue import test_one
        test_one(exp,task["config"])
    else:
        try:
            fit(exp, task["config"])
        except FloatingPointError:
            if task["config"]["phase"] != "sweep":
                raise
