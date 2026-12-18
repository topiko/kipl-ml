"""Normal-packet delivery milestones for individual traces and padded batches."""

from collections.abc import Mapping
from typing import NamedTuple

import torch

from kipl_ml.trace.enums import Feats
from kipl_ml.trace.params import DOWNLOAD, UPLOAD


class NormalDelivery(NamedTuple):
    times: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor


def normal_delivery(trace: Mapping[Feats, torch.Tensor]) -> NormalDelivery:
    dirs = trace[Feats.DIRS]
    if Feats.DECOY in trace:
        dirs = dirs.masked_fill(trace[Feats.DECOY].bool(), 0)
    up, down = dirs == UPLOAD, dirs == DOWNLOAD
    times = trace[Feats.TIMES].masked_fill(~(up | down), torch.inf)
    return NormalDelivery(times.sort(-1).values, up.sum(-1), down.sum(-1))


def delay_to_percentile(
    base: NormalDelivery, defended: NormalDelivery, percentile: int = 95,
) -> torch.Tensor:
    """Fractional time increase to ceil(p*N/100) normals; NaN if undefined."""
    if not 1 <= percentile <= 100:
        raise ValueError("percentile must be in [1, 100]")
    count = base.up + base.down
    width = min(base.times.shape[-1], defended.times.shape[-1])
    if not width:
        return base.times.new_full(count.shape, torch.nan)
    index = ((percentile * count - 1) // 100).clamp(0, width - 1).unsqueeze(-1)
    raw = base.times.gather(-1, index).squeeze(-1)
    sent = defended.times.gather(-1, index).squeeze(-1)
    complete = (base.up == defended.up) & (base.down == defended.down)
    valid = complete & (count > 0) & (raw > 0) & raw.isfinite() & sent.isfinite()
    return torch.where(valid, sent / raw - 1, torch.nan)
