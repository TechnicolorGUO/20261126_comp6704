"""Prompt-level ranking and paired bootstrap shared by training and CPU report replay."""

import numpy as np


PAIRS = (("DPO-A","SFT"),("Hinge-A","DPO-A"),("DPO-S","DPO-A"),("DPO-N","DPO-S"))


def credits(diff, tie):
    return (diff > tie).astype(np.float64) + 0.5*(np.abs(diff)<=tie)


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


def main_table(base_accuracy, outcomes, seeds, selection, timings, methods):
    """Build the endpoint accuracy and measured-cost table from per-prompt credits."""
    sft=np.mean([100*outcomes["SFT",s].mean() for s in seeds]) if "SFT" in selection["methods"] else None
    main=[{"config_id":"Base","optimizer":"","n_seeds":1,"test_pairs":len(base_accuracy),"accuracy_pct_mean":100*base_accuracy.mean(),
           "accuracy_pct_sd":None,"vs_sft_pp":100*base_accuracy.mean()-sft if sft is not None else None}]
    for cid,hp in selection["methods"].items():
        values=np.array([100*outcomes[cid,s].mean() for s in seeds])
        delta=[100*(outcomes[cid,s]-outcomes["SFT",s]).mean() for s in seeds] if sft is not None else []
        opt=methods[cid]["optimizer"]
        main.append({"config_id":cid,"optimizer":"Adam (PyTorch AdamW, wd=0)" if opt=="adamw" else opt,
                     "n_seeds":len(seeds),"test_pairs":len(base_accuracy),"accuracy_pct_mean":values.mean(),
                     "accuracy_pct_sd":values.std(ddof=1),"vs_sft_pp":np.mean(delta) if delta else None,
                     "vs_sft_sd_pp":np.std(delta,ddof=1) if delta else None,"steps":selection["steps"],
                     "selected_lr":hp["lr"],"beta":hp["beta"],"gamma":hp["gamma"],"seconds_per_update":timings[cid]["seconds_per_update"],
                     "benchmark_peak_GiB":timings[cid]["peak_bytes"]/2**30,"benchmark_answer_tokens_s":timings[cid]["tokens_per_second"]})
    return main
