import os
import re
import subprocess

import torch


def gpu_info():
    props = torch.cuda.get_device_properties(0)
    uuid = str(props.uuid).removeprefix("GPU-").lower()
    devices = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,pci.bus_id",
                                       "--format=csv,noheader,nounits"],text=True)
    # The login snapshot uses server indices; NVML inside a Slurm cgroup renumbers devices.
    snapshot = subprocess.run(["nvidia-smi-user","--source","snapshot","-L"],capture_output=True,text=True)
    global_index = {gpu.lower():int(i) for i,gpu in re.findall(r"GPU (\d+):.*?\(UUID: (GPU-[\w-]+)\)",snapshot.stdout)}
    for line in devices.splitlines():
        index,gpu,pci = [field.strip() for field in line.split(",")]
        if gpu.removeprefix("GPU-").lower() == uuid:
            allocated = os.environ.get("SLURM_JOB_GPUS","").split(",")
            physical = global_index.get(gpu.lower())
            if physical is None:
                physical = int(allocated[int(index)]) if len(allocated)>int(index) and allocated[int(index)].isdigit() else pci
            return {"name":props.name,"physical":physical,"allocation_index":int(index),"uuid":gpu,"pci":pci,
                    "job":os.getenv("SLURM_JOB_ID"),"job_gpus":os.getenv("SLURM_JOB_GPUS"),"visible":os.getenv("CUDA_VISIBLE_DEVICES")}
    raise RuntimeError("The current device UUID is missing from the Slurm GPU inventory")
