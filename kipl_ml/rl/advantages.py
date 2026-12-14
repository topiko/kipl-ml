import torch


def get_returns(
    rewards: torch.Tensor,
    seq_lens: torch.Tensor,
    gamma: float,
    bootstrap: torch.Tensor | None = None,
) -> torch.Tensor:
    B, T = rewards.shape

    # (B, T)
    mask = torch.arange(T, device=rewards.device)[None, :] < seq_lens[:, None]
    mask_f = mask.to(rewards.dtype)

    if bootstrap is None:
        bootstrap = torch.zeros(B, device=rewards.device, dtype=rewards.dtype)
    else:
        bootstrap = bootstrap.to(device=rewards.device, dtype=rewards.dtype)

    G = torch.zeros_like(rewards)
    R = bootstrap.clone()
    for t in reversed(range(T)):
        R = torch.where(mask[:, t], rewards[:, t] + gamma * R, bootstrap)
        G[:, t] = R * mask_f[:, t]  # cut off at end

    return G


def get_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    seq_lens: torch.Tensor,
    lambda_: float,
    gamma: float,
    bootstrap: torch.Tensor | None = None,
) -> torch.Tensor:
    """GAE on ragged segments; bootstrap is V(h_H), after the final transition.

    None means zero endpoint continuation. The caller selects zero for task
    terminals and an endpoint value for genuine collection truncations.
    Padding resets the residual recurrence, but retains the endpoint value
    until each row's own last valid step is reached.
    """
    B, T = rewards.shape
    device = rewards.device
    dtype = rewards.dtype
    if values.shape != rewards.shape or seq_lens.shape != (B,):
        raise ValueError("Expected rewards/values (B, T) and seq_lens (B,)")
    seq_lens = seq_lens.to(device=device)
    if bool(((seq_lens < 0) | (seq_lens > T)).any()):
        raise ValueError("Sequence lengths must lie in [0, T]")
    values = values.to(device=device, dtype=dtype)
    if bootstrap is None:
        bootstrap = torch.zeros(B, device=device, dtype=dtype)
    elif bootstrap.shape != (B,):
        raise ValueError("bootstrap must have shape (B,)")
    else:
        bootstrap = bootstrap.to(device=device, dtype=dtype)
    mask = torch.arange(T, device=device)[None, :] < seq_lens[:, None]

    gae = torch.zeros_like(rewards)
    running = torch.zeros(B, device=device, dtype=dtype)
    next_value = bootstrap
    for t in reversed(range(T)):
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        # V(h_H) enters the final TD error; A_H is zero, not a bootstrap value.
        running = torch.where(mask[:, t], delta + gamma * lambda_ * running, 0.)
        gae[:, t] = running
        next_value = torch.where(mask[:, t], values[:, t], bootstrap)

    return gae
