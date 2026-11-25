import csv
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .evaluate import read_table
from .figures import figures
from .report import report
from .storage import atomic, lines, read, sha, write_json
from .train import checkpoint_path, complete


PAIRS = (("DPO-A","SFT"),("Hinge-A","DPO-A"),("DPO-S","DPO-A"),("DPO-N","DPO-S"))


def csv_table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with atomic(path) as temp, temp.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def ordered_predictions(path, ids, cid, seed, step, split):
    rows = read_table(path)
    by_id = {r["prompt_id"]: r for r in rows}
    if len(rows) != len(by_id) or set(by_id) != set(ids):
        raise ValueError(f"Duplicate or missing prompt IDs: {path}")
    for row in rows:
        if (row["config_id"],str(row["seed"]),row["step"],row["split"]) != (cid,str(seed),step,split):
            raise ValueError(f"Prediction metadata mismatch: {path}")
    numbers = np.array([[by_id[pid][k] for k in ("chosen","rejected","lc","lr","ref_c","ref_r")] for pid in ids],dtype=np.float32).T
    if not np.isfinite(numbers).all() or (numbers[2:4] <= 0).any():
        raise ValueError(f"Invalid scores or lengths: {path}")
    return numbers


def credits(diff, tie):
    return (diff > tie).astype(np.float64) + 0.5*(np.abs(diff)<=tie)


def native_margin(method, a):
    c,r,lc,lr,rc,rr=a
    if method=="simpo":
        return c/lc-r/lr
    if method=="ipo":
        return (c-rc)/lc-(r-rr)/lr
    if method in ("dpo","hinge"):
        return (c-rc)-(r-rr)
    return None


def derivative(method,h,beta,gamma):
    if method=="hinge":
        return np.where(beta*h<1,-beta,0)
    if method=="ipo":
        return 2*(h-1/(2*beta))
    exponent = beta*h-(gamma if method=="simpo" else 0)
    return -beta/(1+np.exp(np.clip(exponent,-80,80)))


def test_metrics(cfg, a, tie):
    c,r,lc,lr,_,_=a
    correct=credits(c/lc-r/lr,tie)
    seq=credits(c-r,tie)
    h=native_margin(cfg["method"],a)
    imp=credits(h,tie) if h is not None else None
    tags={"config_id":cfg["config_id"],"seed":cfg["seed"]}
    ratio=lc/lr
    groups=[("all",np.ones(len(ratio),dtype=bool)),("below_0.8",ratio<0.8),
            ("0.8_to_1.25",(ratio>=0.8)&(ratio<=1.25)),("above_1.25",ratio>1.25)]
    rows=[]
    for name,mask in groups:
        n=int(mask.sum())
        rows.append({**tags,"length_ratio":name,"pairs":n,"accuracy":correct[mask].mean() if n else None,
                     "sequence_sum_accuracy":seq[mask].mean() if n else None,
                     "implicit_accuracy":imp[mask].mean() if n and imp is not None else None})
    return correct,rows


def paired_table(outcomes,seeds,samples,rng_seed,comparisons=PAIRS):
    n=len(next(iter(outcomes.values())))
    draws=np.random.default_rng(rng_seed).integers(0,n,size=(samples,n),dtype=np.int32)
    result=[]
    for a,b in comparisons:
        if any((cid,s) not in outcomes for cid in (a,b) for s in seeds):
            continue
        differences=np.array([100*(outcomes[a,s]-outcomes[b,s]) for s in seeds])
        by_prompt=differences.mean(axis=0)
        lower,upper=np.percentile(by_prompt[draws].mean(axis=1),[2.5,97.5])
        result.append({"first":a,"second":b,**{f"seed_{s}_pp":x.mean() for s,x in zip(seeds,differences)},
                       "mean_pp":by_prompt.mean(),"low95_pp":lower,"high95_pp":upper,
                       "n_prompts":n,"bootstrap_samples":samples,"bootstrap_seed":rng_seed})
    return result


def selection_tables(exp,root):
    data=read(exp.art/"selection/candidates.json")
    choices=read(exp.art/"selection/locked.json")["methods"]
    candidates=[]
    early=[]
    for cid,items in data.items():
        for r in items:
            candidates.append({k:v for k,v in r.items() if k not in ("early","gpu")} |
                              {"physical_gpu":r["gpu"]["physical"],"gpu_uuid":r["gpu"]["uuid"],
                               "selected":r["path"]==choices.get(cid,{}).get("source")})
            for m in r.get("early",[]):
                early.append({"config_id":cid,"grid_lr":r["lr"],"beta":r["beta"],"kind":r["kind"],"path":r["path"],**m})
    pairs=[]
    for s in data["DPO-S"]:
        if s["kind"] not in ("grid","paired-grid"):
            continue
        n=next(r for r in data["DPO-N"] if r["kind"] in ("grid","paired-grid") and r["lr"]==s["lr"])
        if s["gpu"]["uuid"]!=n["gpu"]["uuid"]:
            raise ValueError("The shared-learning-rate SGD pair used different GPUs")
        paired=s["valid"] and n["valid"]
        pairs.append({"lr":s["lr"],"physical_gpu":s["gpu"]["physical"],"gpu_uuid":s["gpu"]["uuid"],
                      "sgd_valid":s["valid"],"nesterov_valid":n["valid"],
                      "sgd_accuracy":s.get("accuracy"),"nesterov_accuracy":n.get("accuracy"),
                      "nesterov_minus_sgd_pp":100*(n["accuracy"]-s["accuracy"]) if paired else None,
                      "nesterov_minus_sgd_validation_dpo_loss":n["loss"]-s["loss"] if paired else None})
    csv_table(root/"selection.csv",candidates)
    csv_table(root/"early_steps.csv",early)
    csv_table(root/"sgd_pairs.csv",pairs)
    return candidates


def summarize(exp):
    root=exp.art/"results"
    root.mkdir(parents=True,exist_ok=True)
    selection=read(exp.art/"selection/locked.json")
    inventory=read(exp.art/"runs/formal_manifest.json")["runs"]
    timings=read(exp.art/"benchmarks/timings.json")
    budget=read(exp.art/"benchmarks/budget.json")
    manifest=exp.manifest()
    ids=read(exp.data/"ids.json")
    seeds=exp.spec["formal_seeds"]
    rules=exp.spec["training"]
    if len(ids["test"])!=read(exp.data/"filtering.json")["test_prefs"]["eligible"]:
        raise ValueError("Final test count differs from filtering record")
    for a,b in (("train","test"),("train","validation"),("validation","test")):
        if set(ids[a]) & set(ids[b]):
            raise ValueError("Data split prompt IDs overlap")
    if not set(ids["probe"]).issubset(ids["train"]) or not set(ids["tuning"]).issubset(ids["train"]):
        raise ValueError("Training subsets exceed the training split")
    tasks={(r["config_id"],r["seed"]) for r in inventory}
    if tasks!={(cid,s) for cid in selection["methods"] for s in seeds} or len(tasks)!=len(inventory):
        raise ValueError("Formal manifest is incomplete or contains duplicate tasks")
    base=exp.art/read(exp.art/"runs/base_manifest.json")["path"]
    base_cfg=read(base/"config.json")["effective"]
    bd=read(base/"done.json")
    if any(sha(base/k)!=v for k,v in bd["checksums"].items()):
        raise ValueError("Corrupt Base predictions")
    base_scores=ordered_predictions(base/"predictions/test-0000.parquet",ids["test"],"Base","single",0,"test")
    base_accuracy,length_rows=test_metrics(base_cfg,base_scores,rules["tie"])
    outcomes={}
    per_seed=[{"config_id":"Base","seed":"single","accuracy_pct":100*base_accuracy.mean(),"test_pairs":len(base_accuracy),
               "run":str(base.relative_to(exp.art))}]
    curves,efficiency,convergence,run_list=[],[],[],[]
    candidates=selection_tables(exp,root)
    run_list.append({"phase":"base","config_id":"Base","seed":"single","path":str(base.relative_to(exp.art))})
    for c in candidates:
        run_list.append({"phase":"sweep","config_id":c["config_id"],"seed":exp.spec["tuning_seed"],"lr":c["lr"],
                         "beta":c["beta"],"kind":c["kind"],"valid":c["valid"],"path":c["path"]})
    for cid,record in timings.items():
        run_list.append({"phase":"benchmark","config_id":cid,"seed":exp.spec["tuning_seed"],
                         "path":f"benchmarks/{record['gpu']['uuid']}/{cid}.json"})
    diag_schema=pa.schema([("config_id",pa.string()),("seed",pa.int64()),("step",pa.int64()),("split",pa.string()),
                           ("prompt_id",pa.string()),("margin",pa.float32()),("abs_dloss_dh",pa.float32()),
                           ("delta_mean_logprob",pa.float32()),("chosen_change",pa.float32()),("rejected_change",pa.float32())])
    with atomic(root/"pair_diagnostics.parquet") as tmp, pq.ParquetWriter(tmp,diag_schema,compression="zstd") as writer:
        for item in inventory:
            run=exp.art/item["path"]
            info=read(run/"config.json")
            cfg=info["effective"]
            cid,seed,step=cfg["config_id"],cfg["seed"],cfg["steps"]
            if cfg["key"]!=item["key"] or step!=selection["steps"] or not complete(run,cfg):
                raise ValueError(f"Incomplete or inconsistent formal run: {run}")
            done=read(run/"done.json")
            tp=run/"predictions"/f"test-{step:04d}.parquet"
            if read(run/"test.json")["sha256"]!=sha(tp):
                raise ValueError("Corrupt final test predictions")
            a=ordered_predictions(tp,ids["test"],cid,seed,step,"test")
            if not np.array_equal(a[2:],base_scores[2:]):
                raise ValueError("Test lengths or frozen scores differ between policies")
            correct,groups=test_metrics(cfg,a,rules["tie"])
            outcomes[cid,seed]=correct
            length_rows.extend(groups)
            per_seed.append({"config_id":cid,"seed":seed,"accuracy_pct":100*correct.mean(),"test_pairs":len(correct),
                             "run":item["path"],"checkpoint":str(checkpoint_path(run,step).relative_to(exp.art)),
                             "predictions":str(tp.relative_to(exp.art)),"step":step})
            run_list.append({"phase":"formal","config_id":cid,"seed":seed,"lr":cfg["lr"],"beta":cfg["beta"],
                             "path":item["path"],"git":info["git"],"job":done["gpu"]["job"]})
            history=lines(run/"metrics.jsonl")
            evals=[r for r in history if "eval" in r]
            if [r["step"] for r in evals] != list(range(0,step+1,cfg["eval_interval"])):
                raise ValueError("Evaluation steps are incomplete")
            for entry in evals:
                t=entry["step"]
                for split,metrics in entry["eval"].items():
                    vals=ordered_predictions(run/"predictions"/f"{split}-{t:04d}.parquet",ids[split],cid,seed,t,split)
                    c,r,lc,lr,rc,rr=vals
                    acc=credits(c/lc-r/lr,rules["tie"]).mean()
                    if abs(acc-metrics["accuracy"])>1e-6:
                        raise ValueError("Recomputed ranking differs from logged accuracy")
                    h=native_margin(cfg["method"],vals)
                    q=metrics.get("margin_quantiles",[None]*4)
                    curve={k:v for k,v in metrics.items() if k!="margin_quantiles"}
                    curves.append({"config_id":cid,"seed":seed,"step":t,"split":split,**curve,
                                   **dict(zip(("h_p25","h_median","h_p75","h_p90"),q))})
                    if h is not None:
                        n=len(h)
                        table=pa.Table.from_arrays([pa.array([cid]*n),pa.array([seed]*n),pa.array([t]*n),pa.array([split]*n),
                              pa.array(ids[split]),pa.array(h),pa.array(abs(derivative(cfg["method"],h,cfg["beta"],cfg.get("gamma",0))).astype(np.float32)),
                              pa.array(c/lc-r/lr),pa.array((c-rc)/lc),pa.array((r-rr)/lr)],schema=diag_schema)
                        writer.write_table(table)
            if cfg["method"]=="dpo":
                threshold=0.9*evals[0]["eval"]["probe"]["loss"]
                first=next((r["step"] for r in evals if r["eval"]["probe"]["loss"]<=threshold),None)
                convergence.append({"config_id":cid,"seed":seed,"probe_threshold":threshold,"first_observed_step":first,
                                  "status":"reached" if first is not None else "未达",
                                  "estimated_exclusive_seconds":first*timings[cid]["seconds_per_update"] if first is not None else None})
            ck=torch.load(checkpoint_path(run,step),map_location="cpu",weights_only=False)
            p=info["trainable_parameters"]
            state_n=sum(v.numel() for state in ck["optimizer"]["state"].values() for v in state.values() if torch.is_tensor(v) and v.ndim>0)
            del ck
            if state_n!=p*(2 if cfg["optimizer"]=="adamw" else 1):
                raise ValueError("Unexpected persistent optimizer state size")
            efficiency.append({"config_id":cid,"seed":seed,"gpu":done["gpu"]["physical"],"gpu_uuid":done["gpu"]["uuid"],
                               "job":done["gpu"]["job"],"trainable_parameters":p,"optimizer_state_scalars":state_n,
                               "peak_GiB":done["peak_bytes"]/2**30,**done["totals"],
                               "test_seconds":read(run/"test.json")["metrics"]["seconds"],"git":info["git"]})
    sft=np.mean([100*outcomes["SFT",s].mean() for s in seeds]) if "SFT" in selection["methods"] else None
    main=[{"config_id":"Base","optimizer":"","n_seeds":1,"test_pairs":len(base_accuracy),"accuracy_pct_mean":100*base_accuracy.mean(),
           "accuracy_pct_sd":None,"vs_sft_pp":100*base_accuracy.mean()-sft if sft is not None else None}]
    for cid,hp in selection["methods"].items():
        values=np.array([100*outcomes[cid,s].mean() for s in seeds])
        delta=[100*(outcomes[cid,s]-outcomes["SFT",s]).mean() for s in seeds] if sft is not None else []
        opt=exp.spec["methods"][cid]["optimizer"]
        main.append({"config_id":cid,"optimizer":"Adam (PyTorch AdamW, wd=0)" if opt=="adamw" else opt,
                     "n_seeds":len(seeds),"test_pairs":len(ids["test"]),"accuracy_pct_mean":values.mean(),
                     "accuracy_pct_sd":values.std(ddof=1),"vs_sft_pp":np.mean(delta) if delta else None,
                     "vs_sft_sd_pp":np.std(delta,ddof=1) if delta else None,"steps":selection["steps"],
                     "selected_lr":hp["lr"],"beta":hp["beta"],"gamma":hp["gamma"],"seconds_per_update":timings[cid]["seconds_per_update"],
                     "benchmark_peak_GiB":timings[cid]["peak_bytes"]/2**30,"benchmark_answer_tokens_s":timings[cid]["tokens_per_second"]})
    pairs=paired_table(outcomes,seeds,rules["bootstrap_samples"],rules["bootstrap_seed"])
    for name,rows in (("main",main),("paired",pairs),("per_seed",per_seed),("lengths",length_rows),("curves",curves),
                      ("convergence",convergence),("efficiency",efficiency),("runs",run_list)):
        csv_table(root/(name+".csv"),rows)
    cache=[]
    for split in ("train","validation","test"):
        x=read(exp.art/"reference"/(split+".json"))
        cache.append({k:x[k] for k in ("split","pairs","precision","seconds","write_seconds","sha256")} |
                     {"gpu":x["gpu"]["physical"],"job":x["gpu"]["job"]})
    csv_table(root/"reference_times.csv",cache)
    figures(root,curves,candidates,selection)
    audit={"formal_completed":len(outcomes),"formal_expected":len(exp.spec["methods"])*len(seeds),"pending":selection["pending"],
           "base_evaluations":{"validation":1,"test":1},"test_pairs":len(ids["test"]),"ids_match":True,
           "manifest_sha256":manifest["hash"],"engine":selection["engine"],"seeds":seeds,
           "sweep_attempts":len(candidates),"failed_candidates":sum(not c["valid"] for c in candidates),
           "steps":selection["steps"],"micro":selection["micro"],"precision":selection["precision"],
           "benchmark_job":budget["job"],"training_jobs":sorted({r["job"] for r in efficiency}),
           "training_commits":sorted({r["git"] for r in efficiency})}
    write_json(root/"audit.json",audit)
    report(exp,root,main,pairs,curves,convergence,audit)
    print("Summary complete",audit,flush=True)
