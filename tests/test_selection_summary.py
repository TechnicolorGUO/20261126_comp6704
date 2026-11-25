import numpy as np
import pytest

from prefopt.queue import devices
from prefopt.supplement import exclusive_snapshot
from prefopt.summarize import paired_table
from prefopt.sweep import best, extension


def test_selection_boundary_and_tie():
    grid=[0.001,0.01,0.1]
    rows=[{"valid":True,"accuracy":v,"lr":lr} for lr,v in zip(grid,[0.6,0.5,0.4])]
    assert extension(grid,rows)==0.0001 or np.isclose(extension(grid,rows),0.0001)
    rows[1]["accuracy"]=0.6
    assert best(rows)["lr"]==0.001 and extension(grid,rows) is None
    rows[0]["valid"]=False
    assert best(rows)["lr"]==0.01


def test_bootstrap_keeps_seed_and_prompt_pairs():
    seeds=[19,42,67]
    outcomes={}
    for seed in seeds:
        outcomes["DPO-A",seed]=np.array([1.,1.,0.,0.])
        outcomes["SFT",seed]=np.array([0.,0.,1.,1.])
    rows=paired_table(outcomes,seeds,2000,6704)
    assert rows[0]["mean_pp"]==0
    assert rows[0]["low95_pp"]<0<rows[0]["high95_pp"]
    assert rows==paired_table(outcomes,seeds,2000,6704)


def test_physical_gpu_list_is_mapped_into_slurm(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","0,1,2,3")
    monkeypatch.setenv("SLURM_JOB_GPUS","1,2,3,4")
    monkeypatch.setenv("SLURM_JOB_ID","99")
    assert devices(None)==["0","1","2","3"]
    assert devices("2,4")==["1","3"]


@pytest.mark.parametrize(("jobs","sharing","foreign_pid","exclusive"),
                         [(["82"], "NO", "", True), (["81","82"], "NO", "", False),
                          (["82"], "OK", "", False), (["82"], "NO", "999999, GPU-test", False)])
def test_exclusive_timing_requires_the_whole_node(monkeypatch, jobs, sharing, foreign_pid, exclusive):
    monkeypatch.setenv("SLURM_JOB_ID","82")
    monkeypatch.setenv("SLURM_JOB_NODELIST","localhost")
    monkeypatch.setenv("SLURM_JOB_GPUS","0,1,2,3,4,5,6,7")

    def slurm(args, text):
        if args[0]=="squeue":
            return "\n".join(f"{job}|localhost" for job in jobs)
        if args[:3]==["scontrol","show","hostnames"]:
            return "localhost"
        if args[:3]==["scontrol","show","node"]:
            return "CfgTRES=cpu=128,gres/gpu=8 AllocTRES=cpu=8,gres/gpu=8"
        if args[:3]==["scontrol","show","job"]:
            return f"OverSubscribe={sharing}"
        assert args[0]=="nvidia-smi"
        return foreign_pid

    monkeypatch.setattr("prefopt.supplement.subprocess.check_output", slurm)
    if exclusive:
        assert exclusive_snapshot()["jobs"]==["82"]
    else:
        with pytest.raises(RuntimeError):
            exclusive_snapshot()
