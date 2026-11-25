import os
import random
import re
import subprocess
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

class FrozenHeadLogprob(torch.autograd.Function):
    """Normalize over the entire vocabulary, recomputing bounded blocks of frozen-head logits in backward."""

    @staticmethod
    def forward(ctx, hidden, weight, targets):
        selected = torch.empty(len(hidden), device=hidden.device, dtype=torch.float32)
        for start in range(0, len(hidden), 512):
            part = slice(start, start + 512)
            logits = F.linear(hidden[part], weight)
            lp = F.log_softmax(logits, dim=1, dtype=torch.float32)
            selected[part] = lp.gather(1, targets[part, None]).squeeze(1)
        ctx.save_for_backward(hidden, weight, targets)
        return selected

    @staticmethod
    def backward(ctx, grad):
        hidden, weight, targets = ctx.saved_tensors
        dh = torch.empty_like(hidden)
        for start in range(0, len(hidden), 512):
            part = slice(start, start + 512)
            logits = F.linear(hidden[part], weight)
            probabilities = F.softmax(logits, dim=1, dtype=torch.float32).neg_()
            index = targets[part, None]
            probabilities.scatter_add_(1, index, torch.ones_like(index, dtype=torch.float32))
            probabilities.mul_(grad[part, None])
            dh[part] = probabilities.to(weight.dtype) @ weight
        return dh, None, None


@dataclass
class Batch:
    ids: torch.Tensor
    positions: torch.Tensor
    lengths: torch.Tensor
    prompt_tokens: int
    answer_tokens: int


def collate(rows, pad, device, chosen_only=False, extra_pad=0):
    branches = ("chosen",) if chosen_only else ("chosen", "rejected")
    sequences, spans, lengths = [], [], []
    prompt_tokens = 0
    for branch in branches:
        for row in rows:
            prefix, answer = row["prefix"], row[branch]
            sequences.append([*prefix, *answer])
            spans.append((len(prefix)-1, len(prefix)+len(answer)-1))
            lengths.append(len(answer))
            prompt_tokens += len(prefix)
    width = max(map(len, sequences)) + extra_pad
    ids = np.full((len(sequences), width), pad, dtype=np.int64)
    positions = []
    for i, (seq, (start, end)) in enumerate(zip(sequences, spans)):
        ids[i,:len(seq)] = seq
        positions.extend(range(i*(width-1) + start, i*(width-1) + end))
    return Batch(torch.as_tensor(ids, device=device), torch.tensor(positions, device=device),
                 torch.tensor(lengths, device=device), prompt_tokens, sum(lengths))


def token_logprobs(hidden, weight, targets):
    if hidden.is_cuda and not weight.requires_grad:
        return FrozenHeadLogprob.apply(hidden, weight, targets)
    return -F.cross_entropy(F.linear(hidden, weight).float(), targets, reduction="none")


def scores(model, batch):
    ids = batch.ids
    # Every valid position precedes all right padding, so a causal mask alone is sufficient.
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    states = hidden[:, :-1].reshape(-1, hidden.shape[-1]).index_select(0, batch.positions)
    targets = ids[:, 1:].reshape(-1).index_select(0, batch.positions)
    token = token_logprobs(states, model.lm_head.weight, targets)
    grid = token.new_zeros(ids.shape[0] * (ids.shape[1]-1)).index_copy(0, batch.positions, token)
    return grid.view(len(ids), -1).sum(1, dtype=torch.float32), batch.lengths


def seed_all(seed):
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(exp, seed, adapter, precision="bf16"):
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise RuntimeError("GPU execution requires a Slurm GPU allocation")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unsupported on allocated GPU")
    seed_all(seed)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    net = AutoModelForCausalLM.from_pretrained(exp.model, dtype=dtype, local_files_only=True, attn_implementation="sdpa")
    net.config.use_cache = False
    net.requires_grad_(False)
    if adapter:
        wrapper = get_peft_model(net, LoraConfig(task_type="CAUSAL_LM", **exp.spec["model"]["lora"]))
        net = wrapper.get_base_model()
        net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    net.to("cuda")
    net.train(adapter)
    return net


def gpu_info():
    props = torch.cuda.get_device_properties(0)
    uuid = str(props.uuid)
    inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id",
                                         "--format=csv,noheader,nounits"], text=True)
    for line in inventory.splitlines():
        idx, gpu_uuid, pci = [s.strip() for s in line.split(",")]
        if gpu_uuid.removeprefix("GPU-").lower() == uuid.removeprefix("GPU-").lower():
            # NVML indices inside Slurm can be renumbered. Resolve the server's index by PCI address.
            monitor = subprocess.run(["nvidia-smi-user"],capture_output=True,text=True,check=True).stdout
            by_bus = {bus.lower():int(i) for i,bus in re.findall(
                r"\|\s*(\d+)\s+NVIDIA[^|\n]+\|\s*([0-9a-fA-F]{8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.\d)",monitor)}
            return {"name": props.name, "physical": by_bus.get(pci.lower(),pci), "allocation_index":int(idx),
                    "uuid": gpu_uuid, "pci": pci,
                    "job": os.getenv("SLURM_JOB_ID"), "visible": os.getenv("CUDA_VISIBLE_DEVICES")}
    raise RuntimeError(f"GPU UUID {uuid} missing from Slurm job's GPU inventory")
