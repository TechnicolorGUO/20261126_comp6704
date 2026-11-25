import argparse
import json
import os

from .storage import Experiment


def main():
    p = argparse.ArgumentParser(description="Offline preference optimization experiment")
    p.add_argument("stage", choices=("prepare","reference","smoke","benchmark","sweep","train","evaluate","summarize","worker",
                                     "accumulation-by-length","benchmark-exclusive","simpo-robustness"))
    p.add_argument("--config", default="configs/experiment.yaml")
    p.add_argument("--artifacts")
    p.add_argument("--gpus", help="Comma-separated GPU identifiers visible in the current Slurm allocation")
    p.add_argument("--method")
    p.add_argument("--optimizer")
    p.add_argument("--seed", type=int)
    p.add_argument("--lock")
    p.add_argument("--task", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.gpus and args.stage in ("reference","smoke","benchmark"):
        from .queue import devices
        os.environ["CUDA_VISIBLE_DEVICES"] = devices(args.gpus)[0]
    exp = Experiment.load(args.config, args.artifacts)
    if args.stage == "prepare":
        from .data import prepare
        runtime = exp.art / "benchmarks/runtime.json"
        from .storage import read
        prepare(exp, read(runtime)["max_length"] if runtime.exists() else None)
    elif args.stage == "reference":
        from .reference import reference
        reference(exp)
    elif args.stage == "smoke":
        from .smoke import smoke
        smoke(exp)
    elif args.stage == "benchmark":
        from .benchmark import benchmark
        benchmark(exp)
    elif args.stage == "sweep":
        from .sweep import sweep
        sweep(exp, args.gpus)
    elif args.stage == "train":
        from .queue import formal
        formal(exp, args.gpus, args.method, args.optimizer, args.seed, args.lock)
    elif args.stage == "evaluate":
        from .queue import final_evaluation
        from .verify_accumulation import verify_accumulation
        verify_accumulation(exp)
        final_evaluation(exp, args.gpus, args.lock)
    elif args.stage == "summarize":
        from .summarize import summarize
        summarize(exp)
    elif args.stage == "accumulation-by-length":
        from .verify_accumulation import verify_by_length
        verify_by_length(exp)
    elif args.stage == "benchmark-exclusive":
        from .supplement import exclusive_benchmark
        exclusive_benchmark(exp)
    elif args.stage == "simpo-robustness":
        from .supplement import simpo_robustness
        simpo_robustness(exp)
    elif args.stage == "worker":
        from .train import execute_worker
        execute_worker(exp, json.loads(args.task))


if __name__ == "__main__":
    main()
