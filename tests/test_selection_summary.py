import numpy as np

from prefopt.queue import devices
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
