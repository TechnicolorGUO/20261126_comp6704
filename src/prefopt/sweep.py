from .queue import dispatch
from .storage import lines, read, write_json
from .train import complete, configuration, engine_signature, run_dir


def best(results):
    valid = [r for r in results if r["valid"]]
    return min(valid,key=lambda r:(-r["accuracy"],r["lr"])) if valid else None


def extension(grid, results):
    chosen = best(results)
    if not chosen or chosen["lr"] not in (grid[0],grid[-1]):
        return None
    neighbor = grid[1] if chosen["lr"] == grid[0] else grid[-2]
    other = next((r for r in results if r["lr"] == neighbor and r["valid"]),None)
    return chosen["lr"]**2/neighbor if other and chosen["accuracy"] > other["accuracy"] else None


def collect(exp,cfg,stage):
    run = run_dir(exp,cfg)
    out = {"config_id":cfg["config_id"],"lr":cfg["lr"],"beta":cfg["beta"],"kind":stage,
           "key":cfg["key"],"path":str(run.relative_to(exp.art))}
    if complete(run,cfg):
        rows = lines(run/"metrics.jsonl")
        evals = rows[-1]["eval"]["validation"]
        if evals["pairs"] != exp.spec["dataset"]["validation"]:
            raise ValueError("Invalid validation coverage")
        return {**out,"valid":True,"accuracy":evals["accuracy"],"loss":evals["loss"],
                "margin_p90":evals.get("margin_quantiles",[None]*4)[3],"gpu":read(run/"done.json")["gpu"],
                "early":[{"step":r["step"],**r["train"]} for r in rows if 1 <= r["step"] <= 8]}
    failure = read(run/"failed.json")
    return {**out,"valid":False,"reason":failure["reason"],"gpu":failure["gpu"]}


def sweep(exp,gpus=None):
    root = exp.art/"selection"
    runtime = read(exp.art/"benchmarks/runtime.json")
    budget = read(exp.art/"benchmarks/budget.json")
    gate = read(exp.art/"smoke/passed.json")
    if gate["key"][:2] != [runtime["manifest"],engine_signature()] or gate["validation_pairs"] != 256:
        raise ValueError("Smoke and current experiment do not match")
    methods = exp.spec["methods"]
    def config(cid,lr,beta=None,variant=""):
        return configuration(exp,cid,exp.spec["tuning_seed"],"sweep",lr,methods[cid]["beta"] if beta is None else beta,
                             exp.spec["training"]["sweep_steps"],runtime["micro"],runtime["precision"],variant)
    grids = {cid:exp.spec["optimizers"][m["optimizer"]]["grid"] for cid,m in methods.items()}
    seeds = {cid:[config(cid,lr) for lr in grid] for cid,grid in grids.items()}
    groups = [[cfg] for cid,items in seeds.items() if cid not in ("DPO-S","DPO-N") for cfg in items]
    groups = [list(pair) for pair in zip(seeds["DPO-S"],seeds["DPO-N"])] + groups
    def run_groups(items):
        needed = [[{"action":"fit","config":c} for c in group if not complete(run_dir(exp,c),c)
                   and not (run_dir(exp,c)/"failed.json").exists()] for group in items]
        dispatch(exp,[group for group in needed if group],gpus)
    run_groups(groups)
    results = {cid:[collect(exp,c,"grid") for c in items] for cid,items in seeds.items()}
    # After a preemption, re-pair any split SGD/Nesterov observation on a single device.
    for i,(sgd,nest) in enumerate(zip(results["DPO-S"],results["DPO-N"])):
        if sgd["gpu"]["uuid"] != nest["gpu"]["uuid"]:
            pair = [config(cid,sgd["lr"],variant="paired-retry") for cid in ("DPO-S","DPO-N")]
            run_groups([pair])
            for cfg in pair:
                results[cfg["config_id"]][i] = collect(exp,cfg,"paired-grid")
    extras = [config(cid,lr) for cid,grid in grids.items() if (lr:=extension(grid,results[cid])) is not None]
    run_groups([[c] for c in extras])
    for cfg in extras:
        results[cfg["config_id"]].append(collect(exp,cfg,"boundary"))
    ipo = best(results["IPO-A"])
    diag = {"p90":ipo["margin_p90"] if ipo else None,"threshold":0.5,"reason":"no valid IPO candidate"}
    if ipo:
        diag["reason"] = "P90 reached 0.5 nats/token"
        if ipo["margin_p90"] < 0.5:
            extra = config("IPO-A",ipo["lr"],beta=2.0)
            run_groups([[extra]])
            rival = collect(exp,extra,"ipo-beta")
            results["IPO-A"].append(rival)
            if rival["valid"] and rival["accuracy"] > ipo["accuracy"]:
                ipo = rival
                diag["reason"] = "beta 2 strictly improved validation ranking"
            else:
                diag["reason"] = "beta 2 did not strictly improve validation ranking"
    choices = {}
    for cid, votes in results.items():
        win = ipo if cid=="IPO-A" else best(votes)
        if win:
            choices[cid] = {"lr":win["lr"],"beta":win["beta"],"gamma":methods[cid].get("gamma",0),
                            "validation_accuracy":win["accuracy"],"source":win["path"]}
    write_json(root/"candidates.json",results)
    write_json(root/"ipo.json",diag)
    write_json(root/"locked.json",{**runtime,"steps":budget["steps"],"engine":engine_signature(),
               "dataset_revision":exp.spec["dataset"]["revision"],"model_revision":exp.spec["model"]["revision"],
               "methods":choices,"pending":[cid for cid in methods if cid not in choices],"ipo":diag,
               "tie_epsilon":exp.spec["training"]["tie"]})
    print("Locked", len(choices), "configurations",flush=True)
