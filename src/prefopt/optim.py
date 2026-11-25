import torch


def optimizer_for(spec, name, params, lr):
    opts = {k:v for k,v in spec["optimizers"][name].items() if k != "grid"}
    constructors = {"adamw": torch.optim.AdamW, "sgd": torch.optim.SGD, "nesterov": torch.optim.SGD,
                    "adagrad": torch.optim.Adagrad, "rmsprop": torch.optim.RMSprop}
    return constructors[name](params, lr=lr, weight_decay=0, **opts)


def learning_rate(optimizer, lr, step, warmup=8):
    actual = lr*min(step/warmup, 1.0)
    for group in optimizer.param_groups:
        group["lr"] = actual
    return actual
