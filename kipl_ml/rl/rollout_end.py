"""Post-transition observations at finite rollout boundaries."""

import torch

from kipl_ml.trace.enums import Feats

_TERMINAL_REASONS = ("all_normal_processed", "exhausted")


class RolloutEnd:
    """Optional collector enabling hard cutoffs and normal-packet termination.

    Each feature row is the input to the *next* policy decision. No action is
    selected or executed at a cutoff. Simulator iteration exhaustion is an error.
    """

    def __init__(self, batch_size: int, device: torch.device):
        self.terminated = torch.zeros(batch_size, dtype=torch.bool, device=device)
        self.truncated = torch.zeros_like(self.terminated)
        self.values = torch.zeros(batch_size, device=device)
        self.times = torch.zeros(batch_size, device=device, dtype=torch.float64)
        self.features: dict[Feats, torch.Tensor] = {}
        self.reasons: list[str | None] = [None] * batch_size

    @staticmethod
    def should_record(
        index: int, native_reason: str | None, cutoff: str | None,
    ) -> bool:
        """Check the boundary before materializing its observation tensors."""
        if native_reason == "max_sim_steps":
            raise RuntimeError(
                f"simulator iteration budget exhausted for instance {index}"
            )
        if native_reason == "max_trace_length":
            raise RuntimeError("bootstrap requires a complete observation window")
        return native_reason in _TERMINAL_REASONS or cutoff is not None

    def record(
        self, index: int, features: dict[Feats, torch.Tensor],
        native_reason: str | None, cutoff: str | None, time_step_s: float,
    ) -> bool:
        if not self.should_record(index, native_reason, cutoff):
            return False
        terminal = native_reason in _TERMINAL_REASONS
        self.terminated[index] = terminal
        self.truncated[index] = not terminal
        self.reasons[index] = native_reason if terminal else cutoff
        for key, value in features.items():
            value = value.detach().to(self.values.device).reshape(1)
            if key not in self.features:
                self.features[key] = torch.zeros(
                    (len(self.reasons), 1), device=value.device, dtype=value.dtype,
                )
            self.features[key][index] = value
        self.times[index] = (
            self.features[Feats.TIME_BINS][index, 0].double()
            + self.features[Feats.Dt_BINS][index, 0].double()
        ) * time_step_s
        return True

    def attach(self, fd: dict[Feats, torch.Tensor]) -> None:
        if any(reason is None for reason in self.reasons):
            raise RuntimeError("missing rollout endpoint")
        fd[Feats.TERMINATED] = self.terminated
        fd[Feats.TRUNCATED] = self.truncated
        fd[Feats.BOOTSTRAP_VALUE] = self.values.detach()

    def critic_inputs(
        self, fd: dict[Feats, torch.Tensor],
    ) -> dict[Feats, torch.Tensor]:
        """Append endpoint at each truncated row's own length, before padding."""
        lengths = fd[Feats.SEQ_LENS]
        rows = self.truncated.nonzero().flatten()
        if rows.numel() == 0:
            return fd
        critic_lengths = lengths + self.truncated.long()
        # A shorter truncated row can use existing batch padding. An unused
        # trailing column breaks chunked critics at a detach-period boundary.
        width = int(critic_lengths.max())
        result = {}
        for key, endpoint in self.features.items():
            value = fd[key]
            extra = value.new_zeros((value.shape[0], 1))
            extended = torch.cat((value, extra), dim=1)[:, :width]
            extended[rows, lengths[rows]] = endpoint[rows, 0].to(value.dtype)
            result[key] = extended
        result[Feats.SEQ_LENS] = critic_lengths
        return result
