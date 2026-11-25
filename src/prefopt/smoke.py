import gc
import math

import torch
import torch.nn.functional as F

from .data import Corpus, pair_length
from .evaluate import read_table, score_pairs
from .reference import References
from .hardware import gpu_info
from .scoring import FrozenHeadLogprob, collate, scores
from .storage import lines, read, write_json
from .train import Engine, checkpoint_path, complete, configuration, engine_signature, fit, run_dir


def smoke(exp):
    corpus = Corpus(exp)
    precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    key = [corpus.manifest["hash"],engine_signature(),precision]
    dest = exp.art/"smoke/passed.json"
    if dest.exists() and read(dest)["key"] == key:
        return
    refs = References(exp,corpus,precision)
    cfg = configuration(exp,"DPO-S",11,"smoke",0.01,0.1,2,4,precision,"check")
    engine = Engine(exp,corpus,refs,cfg)
    ordered = sorted(corpus.ids["train"], key=lambda pid: pair_length(corpus.rows[pid]))
    ids = ordered[::len(ordered)//8][:8]
    sample = corpus.rows[ids[2]]
    eos = corpus.manifest["metadata"]["eos"]
    for side in ("chosen","rejected"):
        assert sample[side][-1] == eos and sample[side][-2] != eos
    engine.model.eval()
    with torch.no_grad():
        first = collate([sample],corpus.pad,"cuda")
        value, lens = scores(engine.model,first)
        raw = engine.model(input_ids=first.ids, use_cache=False).logits
        logp = F.log_softmax(raw[:,:-1].float(),dim=-1).gather(-1,first.ids[:,1:,None]).squeeze(-1)
        expected = torch.stack([logp[i,len(sample["prefix"])-1:len(sample["prefix"])-1+n].sum() for i,n in enumerate(lens.tolist())])
        native_error = ((expected-value).abs()/lens).max().item()
        padded, _ = scores(engine.model,collate([sample],corpus.pad,"cuda",extra_pad=19))
        padding_error = ((padded-value).abs()/lens).max().item()
        assert native_error < 0.01 and padding_error < 0.01, (native_error,padding_error)
    online = score_pairs(engine.model,corpus,ids,4)
    margin = []
    errors = []
    for r in online:
        cached = refs.data[r["prompt_id"]]
        dc, dr = r["chosen"]-cached["chosen"], r["rejected"]-cached["rejected"]
        errors.extend([abs(dc)/r["lc"],abs(dr)/r["lr"]])
        margin.append(dc-dr)
    dpo0 = F.softplus(-0.1*torch.tensor(margin)).mean().item()
    micro = exp.spec["training"]["eval_micro"]
    same_shape_errors = []
    for pid in ids:
        offset = ordered.index(pid)//micro*micro
        group = ordered[offset:offset+micro]
        for row in score_pairs(engine.model,corpus,group,micro):
            ref = refs.data[row["prompt_id"]]
            same_shape_errors.extend([abs(row["chosen"]-ref["chosen"])/row["lc"],
                                      abs(row["rejected"]-ref["rejected"])/row["lr"]])
    # Reproduce each cached batch exactly, then test the DPO objective on mixed-length training batches.
    assert max(same_shape_errors) < 1e-5 and abs(dpo0-math.log(2)) < 0.04, (same_shape_errors,dpo0)
    # Independent dense-autograd check of both signs and normalization of the tiled frozen head.
    h = torch.randn(9,32,device="cuda",requires_grad=True)
    w = torch.randn(113,32,device="cuda")
    target = torch.arange(9,device="cuda")
    lp = FrozenHeadLogprob.apply(h,w,target)
    dense = -F.cross_entropy(F.linear(h,w),target,reduction="none")
    g1, = torch.autograd.grad(lp.sum(),h)
    g2, = torch.autograd.grad(dense.sum(),h)
    torch.testing.assert_close(lp,dense)
    torch.testing.assert_close(g1,g2,rtol=0.003,atol=0.003)
    small_ids = ordered[:16]
    initial = {n:p.detach().cpu().clone() for n,p in engine.params.items()}
    engine.update(small_ids,1,True)
    accumulated = {n:p.detach().cpu()-initial[n] for n,p in engine.params.items()}
    del engine, raw
    gc.collect()
    torch.cuda.empty_cache()
    full = Engine(exp,corpus,refs,{**cfg,"micro":16})
    full.update(small_ids,1)
    full_delta = torch.cat([(p.detach().cpu()-initial[n]).flatten() for n,p in full.params.items()])
    accum_delta = torch.cat([t.flatten() for t in accumulated.values()])
    relative = ((full_delta-accum_delta).norm()/accum_delta.norm()).item()
    assert accum_delta.norm() > 0 and relative < 0.15, relative
    del full
    gc.collect()
    torch.cuda.empty_cache()
    a = configuration(exp,"DPO-A",11,"smoke",0.00005,0.1,2,4,precision,"uninterrupted")
    b = configuration(exp,"DPO-A",11,"smoke",0.00005,0.1,2,4,precision,"resumed")
    direct = fit(exp,a)
    recovered = run_dir(exp,b)
    if not complete(recovered,b):
        fit(exp,b,stop_after=1)
        fit(exp,b)
    x,y = [torch.load(checkpoint_path(p,2),map_location="cpu",weights_only=False) for p in (direct,recovered)]
    assert x["cursor"] == y["cursor"] == 32
    max_error = max((x["lora"][n]-y["lora"][n]).abs().max().item() for n in x["lora"])
    assert max_error < 1e-6, max_error
    for path in (direct,recovered):
        records = lines(path/"metrics.jsonl")
        assert [r["step"] for r in records] == [0,1,2]
        assert records[1]["train"]["update_norm"] > 0 and records[-1]["eval"]["validation"]["pairs"] == 256
    dp,rp = [read_table(p/"predictions/validation-0002.parquet") for p in (direct,recovered)]
    assert [r["prompt_id"] for r in dp] == [r["prompt_id"] for r in rp]
    pred_error = max(abs(a[k]-b[k]) for a,b in zip(dp,rp) for k in ("chosen","rejected"))
    assert pred_error < 0.01, pred_error
    metrics = lines(direct/"metrics.jsonl")[-1]
    write_json(dest, {"key":key, "gpu":gpu_info(),"precision":precision,"native_max_avg_error":native_error,
               "padding_max_avg_error":padding_error,"cached_same_shape_error":max(same_shape_errors),
               "mixed_shape_max_avg_error":max(errors),"initial_dpo":dpo0,
               "accumulation_relative_update_error":relative,"resume_weight_error":max_error,
               "resume_prediction_error":pred_error,"validation_pairs":len(dp),
               "validation_seconds":metrics["eval"]["validation"]["seconds"],
               "validation_write_seconds":metrics["eval"]["validation"]["write_seconds"]})
    print("Smoke passed",read(dest),flush=True)
