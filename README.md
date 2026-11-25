# COMP6704 offline preference optimization

This experiment compares SFT, DPO, IPO, normalized hinge and SimPO on Qwen2.5-0.5B-Instruct, then compares five optimizers on DPO. Each formal run uses one RTX 3090. Four independent workers share one Slurm allocation. The fixed decisions live in `configs/experiment.yaml`.

[中文实验简报 · Results and figures](REPORT.md)

## Reproduction on compsome

The environment uses Python 3.10.12, PyTorch 2.7.1+cu118, Transformers 4.57.6 and PEFT 0.18.1. Dependencies and the editable package are pinned by `uv.lock`. The model revision is `7ae557604adf67be50417f59c2c2f167def9a775`. UltraFeedback revision `3949bf5f8c17c394422ccfab0c31ea9c20bdeb85` supplies the two raw preference Parquet files. The YAML contains their SHA-256 digests and the local model and data paths. Set `PREFOPT_MODEL`, `PREFOPT_RAW` or `PREFOPT_ARTIFACTS` to override locations.

```bash
uv sync --locked --extra test
.venv/bin/python -m pytest -q
mkdir -p /data/beichen/slurm-logs
sbatch --parsable job.sh
```

`job.sh` uses the preemptible QoS and four GPUs. In an existing four-GPU Slurm allocation, run `bash run_all.sh` to use every allocated device. Pass `--gpus` followed by a comma-separated list of allocated physical GPU indices to choose devices. Benchmarking uses one GPU serially, followed by four concurrent workers for screening and formal training. Timings record the node's simultaneous allocations and the GPU UUID and PCI location. Each job and run records its own resource use.

Each stage can also be called as `.venv/bin/python -m prefopt STAGE` from this directory. The pipeline runs `prepare`, `reference`, `smoke`, `benchmark`, `sweep`, `train`, `evaluate` and `summarize`. The CPU-only preparation verifies the raw files and model weights, excludes cross-split overlaps, and stores tokenized records, split IDs, fixed orders, rejection counts and length distributions under `artifacts/data`. The repository's `artifacts` link points to the local data volume. Reference scores include only the final assistant response and one end marker. The frozen head computes full-vocabulary log probabilities only at scored positions and accumulates the sequence sums in FP32.

## Rerunning an individual configuration

Use an allocated GPU and any of seeds 19, 42 or 67. The following loop shows every valid method/optimizer pair for seed 19.

```bash
for pair in 'sft adamw' 'dpo adamw' 'ipo adamw' 'hinge adamw' 'simpo adamw' \
            'dpo sgd' 'dpo nesterov' 'dpo adagrad' 'dpo rmsprop'; do
    read -r method optimizer <<< "$pair"
    .venv/bin/python -m prefopt train --method "$method" --optimizer "$optimizer" \
        --seed 19 --lock artifacts/selection/locked.json
done
```

The run directory records the effective settings, software and Git version, step-level metrics, predictions, and checksummed checkpoints containing every adapter, optimizer state, scheduler position, batch cursor, scaler, and random-generator state. Resubmitting the same job skips verified completions and resumes incomplete runs from the newest intact checkpoint. The baseline validation and test predictions reuse the frozen reference evaluated at the same weights. Held-out test scoring starts after hyperparameters are locked.

## Rebuilding outputs

```bash
.venv/bin/python -m prefopt summarize --artifacts artifacts
```

The summary reads saved predictions, checks the test prompt IDs, and rebuilds the report, CSV tables and three figures (PNG and PDF) in `artifacts/results`. Start with `results/report.md` inside that directory tree. Benchmark measurements are under `artifacts/benchmarks`, the selection record is under `artifacts/selection`, and predictions and checkpoints are under `artifacts/runs`. Each result can be traced to a configuration, seed, checkpoint and prediction file. In a fresh checkout, create the convenience link with `ln -s /data/beichen/20261126_comp6704/artifacts artifacts`, or pass the absolute artifacts path to the CLI.

## Recorded four-GPU run

Slurm job `1444` used physical RTX 3090 cards 1–4 on compsome. PCI addresses and UUIDs identify devices across cgroups. Formal training used Git revision `c463a17b038efd4ea51bc02e6975e0f7a8c17563`. The common settings were BF16, a 1,024-token limit, two microbatches of eight prompts per update, and 256 optimizer updates. LoRA updated 1,081,344 parameters. The training, validation and final-test splits contain 2,048, 256 and 1,621 preference pairs respectively. The split and token manifest has SHA-256 `e6ad9dc4c47e1848233e956bcd18a379adbe829c40b1b63b11ee8413af834402`.

The GPU smoke record in `artifacts/smoke/passed.json` includes cache parity, padding and exact checkpoint-recovery measurements. The evaluation stage also measures parameter displacement for full and accumulated batches on the same 16 real examples under FP32 and deployment precision. That comparison is stored in `artifacts/smoke/accumulation.json`.

All 35 screening runs and 27 formal runs completed. The per-seed table in `artifacts/results/per_seed.csv` locates the final prediction files and checkpoints on the data volume. [Endpoint results](reports/results/main.csv) · [Paired comparisons](reports/results/paired.csv) · [Run record](reports/results/audit.json)

## Reproducing the follow-up measurements

The SimPO comparison uses the saved endpoint predictions. The precision check samples nine disjoint batches from three training length strata with seed 6704. The exclusive benchmark replays the original configurations, GPU UUID and batch order, with ten warm-up steps and steps 11–26 for each timing. DPO-A also records steps 11–50. The GPU commands below are for the eight-3090 node on compsome.

```bash
.venv/bin/python -m prefopt simpo-robustness
sbatch --qos=normal --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=00:30:00 job.sh accumulation-by-length
sbatch --qos=preemptible --nodes=1 --exclusive --gres=gpu:8 --cpus-per-task=8 --mem=64G --time=00:25:00 job.sh benchmark-exclusive
```

Raw follow-up measurements are in `artifacts/supplement`. GPU outputs are grouped by Slurm job ID. Each exclusive timing checks the Slurm allocation and GPU compute processes before and after measurement. [Supplementary results](REPORT.md#精度与效率复核)

After the exclusive run completes, `python3 scripts/render_exclusive_report.py artifacts/supplement/exclusive/JOB_ID` verifies the raw step windows, updates the timing columns of the published endpoint table, and adds throughput and time-to-threshold results to the report.
