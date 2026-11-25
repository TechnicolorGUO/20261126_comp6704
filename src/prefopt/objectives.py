import torch
import torch.nn.functional as F


def objective(method, chosen, rejected, lc, lr, ref_c, ref_r, beta, gamma=0.0):
    c = chosen.float()
    if method == "sft":
        return -c/lc, None, None
    r = rejected.float()
    if method == "simpo":
        h = c/lc - r/lr
        return F.softplus(gamma-beta*h), h, -beta*torch.sigmoid(gamma-beta*h)
    rc, rr = c-ref_c.float(), r-ref_r.float()
    if method == "ipo":
        h = rc/lc - rr/lr
        dist = h - 1/(2*beta)
        return dist.square(), h, 2*dist
    h = rc-rr
    if method == "dpo":
        return F.softplus(-beta*h), h, -beta*torch.sigmoid(-beta*h)
    if method == "hinge":
        return F.relu(1-beta*h), h, torch.where(beta*h < 1, -beta, 0.0)
    raise ValueError(method)


def credit(diff, tie=1e-6):
    return (diff > tie).float() + 0.5*(diff.abs() <= tie).float()
