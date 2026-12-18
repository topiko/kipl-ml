from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.distributions import Categorical

from kipl_ml.defences.models._time import (
    get_time_step_s_attr,
    resolve_time_step_s,
    set_time_step_s_attr,
)
from kipl_ml.defences.models.brick_transformer import BrickTransformer
from kipl_ml.rl.enums import Actions, ActSelector, EntropyKeys, StepAction, StepActions
from kipl_ml.trace.enums import Feats

DEFAULT_BRICK_FEATURES = (Feats.TIME_BINS, Feats.Dt_BINS)
SUPPORTED_BRICK_FEATURES = {
    Feats.TIME_BINS,
    Feats.Dt_BINS,
    Feats.UP_COUNT,
    Feats.DOWN_COUNT,
    Feats.UP_DECOY_COUNT,
    Feats.DOWN_DECOY_COUNT,
    Feats.SILENCE_FLAG,
    Feats.BW_BUDGET, Feats.CUM_NORMAL_COUNT, Feats.CUM_DECOY_COUNT,
    Feats.BW_UTILIZATION,
}


def _validate_features(features: Sequence[Feats]) -> tuple[Feats, ...]:
    features = tuple(features)
    unsupported = set(features) - SUPPORTED_BRICK_FEATURES
    if unsupported:
        names = sorted(map(str, unsupported))
        raise ValueError(f"unsupported brick features: {names}")
    return features


def _zero_output_mlp(
    inputs: int, width: int, outputs: int, activation: nn.Module,
) -> nn.Sequential:
    output = nn.Linear(width, outputs)
    nn.init.zeros_(output.weight)
    nn.init.zeros_(output.bias)
    return nn.Sequential(nn.Linear(inputs, width), activation, output)


def _resolve_n_time_steps(
    n_time_steps: int | None,
    time_steps: int | None,
) -> int:
    if n_time_steps is None:
        if time_steps is None:
            raise TypeError("n_time_steps is required")
        return int(time_steps)
    if time_steps is not None and int(n_time_steps) != int(time_steps):
        raise ValueError("time_steps and n_time_steps must match")
    return int(n_time_steps)


def _validate_init(
    n_time_steps: int,
    n_client_bricks: int | None,
    n_server_bricks: int | None,
    prob_eps: float,
    feature_hidden_size: int,
) -> tuple[int, int]:
    if n_time_steps <= 0:
        raise ValueError("n_time_steps must be > 0")
    if n_client_bricks is None:
        raise TypeError("n_client_bricks is required")
    if n_client_bricks <= 0:
        raise ValueError("n_client_bricks must be > 0")
    n_server_bricks = n_client_bricks if n_server_bricks is None else n_server_bricks
    if n_server_bricks <= 0:
        raise ValueError("n_server_bricks must be > 0")
    if not 0.0 <= prob_eps <= 1.0:
        raise ValueError("prob_eps must be in [0, 1]")
    if feature_hidden_size <= 0:
        raise ValueError("feature_hidden_size must be > 0")
    return int(n_client_bricks), int(n_server_bricks)


class BrickSelectionAgent(nn.Module):
    """Hybrid, CHybrid, stationary-table, GRU, or transformer brick controller.

    Hybrid adds a brick-conditioned MLP to time-indexed transition tables.
    CHybrid removes the current brick from the MLP, leaving the table as the
    only source of current-brick-dependent actor logits.
    Table uses only the current brick. RNN uses scaled observations and each
    side's brick in separate GRUs; its (B, 2, H) state belongs to the rollout.
    Optional side-specific MLPs add allowance/utilization biases to GRU logits.
    Transformer keeps a bounded (B, T, input_width) history of scaled tokens.
    """

    def __init__(
        self,
        time_step_s: float | None = None,
        n_time_steps: int | None = None,
        n_client_bricks: int | None = None,
        n_server_bricks: int | None = None,
        features: Sequence[Feats] = DEFAULT_BRICK_FEATURES,
        feature_hidden_size: int = 64,
        learn_values: bool = True,
        prob_eps: float = 0.0,
        stay_bias: float = 0.0,
        train_env: dict[str, object] | None = None,
        *,
        controller: str = "hybrid",
        bw_mlp_hidden_size: int = 0,
        transformer_nhead: int = 2,
        transformer_nlayer: int = 2,
        transformer_max_tokens: int = 32,
        transformer_qk_norm: bool = True,
        detach_before_value_head: bool = False,
        time_step: float | None = None,
        time_steps: int | None = None,
    ) -> None:
        super().__init__()
        if controller not in {"hybrid", "chybrid", "table", "rnn", "transformer"}:
            raise ValueError(f"unknown brick controller: {controller!r}")
        self.controller = controller
        time_step_s = resolve_time_step_s(time_step_s, time_step)
        n_time_steps = _resolve_n_time_steps(n_time_steps, time_steps)
        n_client_bricks, n_server_bricks = _validate_init(
            n_time_steps,
            n_client_bricks,
            n_server_bricks,
            prob_eps,
            feature_hidden_size,
        )

        self.time_step_s = time_step_s
        self.n_time_steps = n_time_steps if controller in {"hybrid", "chybrid"} else 1
        self.n_client_bricks = n_client_bricks
        self.n_server_bricks = n_server_bricks
        self.features = _validate_features(features) if controller != "table" else ()
        self.feature_hidden_size = int(feature_hidden_size)
        self.learn_values = bool(learn_values)
        self.detach_before_value_head = bool(detach_before_value_head)
        self.prob_eps = float(prob_eps)
        self.train_env = {} if train_env is None else dict(train_env)

        if bw_mlp_hidden_size and controller != "rnn":
            raise ValueError("The bandwidth MLP requires the rnn controller")
        if self.is_recurrent:
            self._init_history_controller(
                stay_bias, transformer_nhead, transformer_nlayer,
                transformer_max_tokens, transformer_qk_norm,
            )
            if bw_mlp_hidden_size:
                self._init_bw_mlps(bw_mlp_hidden_size)
            return

        client_logits = torch.zeros(
            self.n_time_steps, self.n_client_bricks, self.n_client_bricks
        )
        server_logits = torch.zeros(
            self.n_time_steps, self.n_server_bricks, self.n_server_bricks
        )
        if stay_bias != 0.0:
            client_diag = torch.arange(self.n_client_bricks)
            server_diag = torch.arange(self.n_server_bricks)
            client_logits[:, client_diag, client_diag] = float(stay_bias)
            server_logits[:, server_diag, server_diag] = float(stay_bias)

        self.client_transition_logits = nn.Parameter(client_logits)
        self.server_transition_logits = nn.Parameter(server_logits)
        value_table = torch.zeros(
            self.n_time_steps, self.n_client_bricks, self.n_server_bricks
        )
        if self.learn_values:
            self.value_table = nn.Parameter(value_table)
        else:
            self.register_buffer("value_table", value_table)
        self.feature_encoder: nn.Sequential | None = None
        self.client_feature_head: nn.Sequential | None = None
        self.server_feature_head: nn.Sequential | None = None
        self.value_feature_head: nn.Sequential | None = None
        if self.features:
            self.feature_encoder = nn.Sequential(
                nn.Linear(len(self.features), self.feature_hidden_size),
                nn.Tanh(),
            )
            client_head_width = self.feature_hidden_size
            server_head_width = self.feature_hidden_size
            if controller != "chybrid":
                client_head_width += self.n_client_bricks
                server_head_width += self.n_server_bricks
            self.client_feature_head = self._feature_head(
                client_head_width, self.n_client_bricks,
            )
            self.server_feature_head = self._feature_head(
                server_head_width, self.n_server_bricks,
            )
            if self.learn_values:
                self.value_feature_head = self._feature_head(
                    self.feature_hidden_size
                    + self.n_client_bricks
                    + self.n_server_bricks,
                    1,
                )

    def _init_history_controller(
        self, stay_bias: float, nhead: int, nlayer: int, max_tokens: int,
        qk_norm: bool,
    ) -> None:
        width = self.feature_hidden_size
        if self.controller == "transformer":
            self.transformer = BrickTransformer(
                len(self.features), self.n_client_bricks, self.n_server_bricks,
                width, nhead, nlayer, max_tokens, qk_norm=qk_norm,
            )
        else:
            self.client_rnn = nn.GRUCell(
                len(self.features) + self.n_client_bricks, width,
            )
            self.server_rnn = nn.GRUCell(
                len(self.features) + self.n_server_bricks, width,
            )
        # Shared history heads; retain the original names for GRU checkpoints.
        self.client_rnn_head = nn.Linear(width, self.n_client_bricks)
        self.server_rnn_head = nn.Linear(width, self.n_server_bricks)
        self.rnn_value_head = nn.Linear(2 * width, 1) if self.learn_values else None
        self.stay_bias = float(stay_bias)

    def _feature_head(self, input_size: int, output_size: int) -> nn.Sequential:
        return _zero_output_mlp(
            input_size, self.feature_hidden_size, output_size, nn.Tanh(),
        )

    def _init_bw_mlps(self, width: int) -> None:
        if type(width) is not int or width < 1:
            raise ValueError("bw_mlp_hidden_size must be a nonnegative integer")
        inputs = (Feats.BW_BUDGET, Feats.BW_UTILIZATION)
        if not set(inputs).issubset(self.features):
            raise ValueError("The bandwidth MLP requires bw_budget and bw_utilization")
        self.bw_indices = tuple(self.features.index(f) for f in inputs)
        # Keep the downstream critic initialization and sampling RNG unchanged.
        with torch.random.fork_rng(devices=[]):
            self.client_bw_mlp = _zero_output_mlp(
                2, width, self.n_client_bricks, nn.SiLU(),
            )
            self.server_bw_mlp = _zero_output_mlp(
                2, width, self.n_server_bricks, nn.SiLU(),
            )

    @property
    def time_step_s(self) -> float:
        return get_time_step_s_attr(self)

    @time_step_s.setter
    def time_step_s(self, value: float) -> None:
        set_time_step_s_attr(self, value)

    @property
    def n_time_steps(self) -> int:
        value = self.__dict__.get("_n_time_steps")
        if value is None:
            value = self.__dict__["time_steps"]
        return int(value)

    @n_time_steps.setter
    def n_time_steps(self, value: int) -> None:
        value = int(value)
        self.__dict__["_n_time_steps"] = value
        self.__dict__["time_steps"] = value

    def client_transition_probs(self) -> torch.Tensor:
        if self.is_recurrent:
            raise ValueError("recurrent controllers have no transition table")
        return self._transition_probs(
            self.client_transition_logits, self.n_client_bricks
        )

    def server_transition_probs(self) -> torch.Tensor:
        if self.is_recurrent:
            raise ValueError("recurrent controllers have no transition table")
        return self._transition_probs(
            self.server_transition_logits, self.n_server_bricks
        )

    def transition_probs(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.client_transition_probs(), self.server_transition_probs()

    def _transition_probs(self, logits: torch.Tensor, n_bricks: int) -> torch.Tensor:
        probs = torch.softmax(logits, dim=-1)
        if self.prob_eps == 0.0:
            return probs
        return (1.0 - self.prob_eps) * probs + self.prob_eps / n_bricks

    @property
    def is_recurrent(self) -> bool:
        """Whether step calls carry trace-local history (GRU or transformer)."""
        # Pickled controllers from before controller selection are hybrid.
        return getattr(self, "controller", "hybrid") in {"rnn", "transformer"}

    def act_step(
        self,
        x: dict[Feats, torch.Tensor],
        current_client_bricks: torch.Tensor,
        current_server_bricks: torch.Tensor,
        sample: bool = True,
        state: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        StepActions,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        torch.Tensor | None,
    ]:
        time_bins = self._action_time_bins(x)
        current_client = self._current_bricks(
            current_client_bricks,
            time_bins.device,
            self.n_client_bricks,
            "current_client_bricks",
        )
        current_server = self._current_bricks(
            current_server_bricks,
            time_bins.device,
            self.n_server_bricks,
            "current_server_bricks",
        )
        if current_client.shape[0] != time_bins.shape[0]:
            raise ValueError("current_client_bricks length must match batch size")
        if current_server.shape[0] != time_bins.shape[0]:
            raise ValueError("current_server_bricks length must match batch size")

        if self.is_recurrent:
            client_logits, server_logits, values, state = self._recurrent_outputs(
                x, time_bins, current_client, current_server, state,
            )
        else:
            client_logits, server_logits, values = self._tabular_outputs(
                x, time_bins, current_client, current_server,
            )
        return self._action_outputs(
            time_bins, client_logits, server_logits, values, state, sample,
        )

    def _tabular_outputs(
        self, x: dict[Feats, torch.Tensor], time_bins: torch.Tensor,
        current_client: torch.Tensor, current_server: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        time_idx = time_bins.squeeze(1).long().clamp(0, self.n_time_steps - 1)
        client_logits = self.client_transition_logits[time_idx, current_client]
        server_logits = self.server_transition_logits[time_idx, current_server]
        values = self.value_table[time_idx, current_client, current_server].unsqueeze(1)
        if self.feature_encoder is not None:
            if (
                self.client_feature_head is None
                or self.server_feature_head is None
            ):
                raise RuntimeError("feature heads are not initialized")
            features = self.feature_encoder(self._feature_vector(x, time_bins))
            client_state = nn.functional.one_hot(
                current_client, num_classes=self.n_client_bricks
            ).to(features.dtype)
            server_state = nn.functional.one_hot(
                current_server, num_classes=self.n_server_bricks
            ).to(features.dtype)
            if getattr(self, "controller", "hybrid") == "chybrid":
                client_input = server_input = features
            else:
                client_input = torch.cat((features, client_state), dim=1)
                server_input = torch.cat((features, server_state), dim=1)
            client_logits = client_logits + self.client_feature_head(client_input)
            server_logits = server_logits + self.server_feature_head(server_input)
            if self.value_feature_head is not None:
                # Isolate value regression from the shared policy feature encoder.
                # Older serialized models retain their original gradient behavior.
                value_features = (
                    features.detach()
                    if getattr(self, "detach_before_value_head", False) else features
                )
                values = values + self.value_feature_head(
                    torch.cat((value_features, client_state, server_state), dim=1)
                )
        return client_logits, server_logits, values

    def _recurrent_outputs(
        self, x: dict[Feats, torch.Tensor], time_bins: torch.Tensor,
        current_client: torch.Tensor, current_server: torch.Tensor,
        state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self._feature_vector(x, time_bins)
        client_brick = nn.functional.one_hot(
            current_client, self.n_client_bricks,
        ).to(features.dtype)
        server_brick = nn.functional.one_hot(
            current_server, self.n_server_bricks,
        ).to(features.dtype)
        if self.controller == "transformer":
            client_h, server_h, state = self.transformer(
                features, client_brick, server_brick, state,
            )
        else:
            client_h = self.client_rnn(
                torch.cat((features, client_brick), dim=1),
                None if state is None else state[:, 0],
            )
            server_h = self.server_rnn(
                torch.cat((features, server_brick), dim=1),
                None if state is None else state[:, 1],
            )
            state = torch.stack((client_h, server_h), dim=1)
        value_input = torch.cat((client_h, server_h), dim=1)
        if self.detach_before_value_head:
            value_input = value_input.detach()
        values = (
            self.rnn_value_head(value_input) if self.rnn_value_head is not None
            else features.new_zeros((features.shape[0], 1))
        )
        client_logits = self.client_rnn_head(client_h) + self.stay_bias * client_brick
        server_logits = self.server_rnn_head(server_h) + self.stay_bias * server_brick
        if indices := getattr(self, "bw_indices", ()):
            # Reuse the GRUs' log1p features in a fixed order, including at t=0.
            bw = torch.stack([features[:, i] for i in indices], dim=1)
            client_logits = client_logits + self.client_bw_mlp(bw)
            server_logits = server_logits + self.server_bw_mlp(bw)
        return client_logits, server_logits, values, state

    def _action_outputs(
        self, time_bins: torch.Tensor, client_logits: torch.Tensor,
        server_logits: torch.Tensor, values: torch.Tensor,
        state: torch.Tensor | None, sample: bool,
    ) -> tuple[
        torch.Tensor, StepActions, torch.Tensor, torch.Tensor, torch.Tensor,
        dict[str, torch.Tensor], torch.Tensor | None,
    ]:
        client_probs = self._transition_probs(client_logits, self.n_client_bricks)
        server_probs = self._transition_probs(server_logits, self.n_server_bricks)
        client_selected, client_log_ps = self._select(
            client_probs, sample
        )
        server_selected, server_log_ps = self._select(
            server_probs, sample
        )

        # Transfer whole columns once; per-trace .item() calls each synchronize
        # CUDA. Only the simulator's discrete actions leave the autograd graph.
        actions = [
            StepAction(
                int(time_bin),
                {
                    Actions.CLIENT_BRICK_SELECT: ActSelector(client),
                    Actions.SERVER_BRICK_SELECT: ActSelector(server),
                },
            )
            for time_bin, client, server in zip(
                time_bins[:, 0].tolist(), client_selected.tolist(),
                server_selected.tolist(), strict=True,
            )
        ]
        # Regularize the learned distributions, before uniform exploration.
        # Sampling and policy-gradient log probabilities still use the mixture.
        client_entropy = Categorical(logits=client_logits).entropy().unsqueeze(1)
        server_entropy = Categorical(logits=server_logits).entropy().unsqueeze(1)
        entropy = client_entropy + server_entropy
        entropies = {
            EntropyKeys.SELECTION_ENTROPY: entropy,
            EntropyKeys.COND_ENTROPY: torch.zeros_like(entropy),
            EntropyKeys.CLIENT_ENTROPY: client_entropy,
            EntropyKeys.SERVER_ENTROPY: server_entropy,
        }
        sel_probs = torch.cat([client_probs, server_probs], dim=-1).unsqueeze(1)
        return (
            time_bins,
            actions,
            client_log_ps + server_log_ps,
            sel_probs,
            values,
            entropies,
            state,
        )

    def _select(
        self, probs: torch.Tensor, sample: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dist = Categorical(probs=probs)
        if sample:
            selected = dist.sample()
            log_ps = dist.log_prob(selected).unsqueeze(1)
        else:
            selected = probs.argmax(dim=-1)
            log_ps = torch.log(
                probs.gather(-1, selected.unsqueeze(1)).clamp(min=1e-12)
            )
        return selected, log_ps

    def _action_time_bins(self, x: dict[Feats, torch.Tensor]) -> torch.Tensor:
        required = tuple(
            dict.fromkeys((Feats.TIME_BINS, Feats.Dt_BINS, *self.features))
        )
        for feature in required:
            value = x[feature]
            if value.ndim != 2 or value.shape[1] != 1:
                raise ValueError(
                    "BrickSelectionAgent.act_step expects each feature to be (B,1)"
                )
        return x[Feats.TIME_BINS] + x[Feats.Dt_BINS]

    def _feature_vector(
        self,
        x: dict[Feats, torch.Tensor],
        time_bins: torch.Tensor,
    ) -> torch.Tensor:
        values = []
        for feature in self.features:
            value = x[feature].to(torch.float32)
            if feature == Feats.TIME_BINS:
                time_s = time_bins.to(torch.float32) * self.time_step_s
                value = time_s / (time_s + 10.0)
            elif feature == Feats.Dt_BINS:
                value = torch.log1p(value * self.time_step_s)
            elif feature != Feats.SILENCE_FLAG:
                value = torch.log1p(value)
            values.append(value)
        return (torch.cat(values, dim=1) if values
                else time_bins.new_empty((time_bins.shape[0], 0), dtype=torch.float32))

    def _current_bricks(
        self,
        current_bricks: torch.Tensor,
        device: torch.device,
        n_bricks: int,
        name: str,
    ) -> torch.Tensor:
        if current_bricks.ndim != 1:
            raise ValueError(f"{name} must be a 1D tensor")
        current = current_bricks.to(device=device, dtype=torch.long)
        if ((current < 0) | (current >= n_bricks)).any():
            raise ValueError(f"{name} entries must be valid brick indices")
        return current
