import torch

def ewc_penalty(model, state):
    if state is None:
        return torch.zeros((), device=next(model.parameters()).device)
    value = torch.zeros((), device=next(model.parameters()).device)
    for name, param in model.module.named_parameters():
        if name in state["fisher"]:
            value = value + (
                state["fisher"][name]
                * (param - state["anchor"][name]).pow(2)
            ).sum()
    return value

def consolidate_ewc(model, train_loader, criterion, optimizer, previous):
    param_ids = {
        id(param)
        for group in optimizer.param_groups
        for param in group["params"]
    }
    named_params = {
        name: param
        for name, param in model.module.named_parameters()
        if id(param) in param_ids and param.requires_grad
    }
    fisher = {
        name: torch.zeros_like(param)
        for name, param in named_params.items()
    }
    was_training = model.training
    model.eval()
    batches = 0

    for inputs in train_loader:
        model.zero_grad()
        outputs = model(inputs)
        loss = sum(
            item.weight * item(outputs)
            for item in criterion.values()
        )
        loss.backward()
        for name, param in named_params.items():
            if param.grad is not None:
                fisher[name].add_(param.grad.detach().pow(2))
        batches += 1

    model.zero_grad()
    model.train(was_training)

    if batches == 0:
        raise RuntimeError("empty training loader")

    for value in fisher.values():
        value.div_(batches)

    if previous is not None:
        for name, value in fisher.items():
            if name in previous["fisher"]:
                value.add_(previous["fisher"][name])

    anchor = {
        name: param.detach().clone()
        for name, param in named_params.items()
    }
    return {"fisher": fisher, "anchor": anchor}
