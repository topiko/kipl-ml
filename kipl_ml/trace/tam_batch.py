"""Shared binning for batches of fixed-grid TAM discriminator features."""

import torch
from torch.nn.utils.rnn import pad_sequence

from kipl_ml.trace.enums import Feats
from kipl_ml.trace.features import (
    _TAM,
    TAM_BINS,
    TAM_DOWN,
    TAM_DOWN_DECOY,
    TAM_TIMES,
    TAM_UP,
    TAM_UP_DECOY,
    Compose,
    PadOrCutTrace,
)
from kipl_ml.trace.params import DOWNLOAD, UPLOAD
from kipl_ml.trace.tam_stats import TAM_TIME_STD, _population_std_by_bin
from kipl_ml.trace.transforms import _TR
from kipl_ml.utils.time import _time_to_bin_idx

_SUPPORTED = {
    TAM_UP, TAM_DOWN, TAM_UP_DECOY, TAM_DOWN_DECOY, TAM_TIMES, TAM_BINS,
    TAM_TIME_STD,
}


def _unpack(transform: _TR) -> tuple[_TAM, PadOrCutTrace | None] | None:
    prepare = None
    if type(transform) is Compose:
        if len(transform.transforms) != 2:
            return None
        prepare, transform = transform.transforms
        if type(prepare) is not PadOrCutTrace or prepare.n_packets is not None:
            return None
    if type(transform) not in _SUPPORTED:
        return None
    assert isinstance(transform, _TAM)
    if transform.prune_empty or len(transform.bins) <= 1:
        return None
    if transform.TIMES and prepare is not None:
        return None
    return transform, prepare


def _plan(transforms: list[_TR]) -> tuple[list[_TAM], PadOrCutTrace | None] | None:
    """Recognize only standard, unpruned TAM transforms on one shared grid."""
    tams: list[_TAM] = []
    preparers: list[PadOrCutTrace | None] = []
    for candidate in transforms:
        unpacked = _unpack(candidate)
        if unpacked is None:
            return None
        transform, prepare = unpacked
        if tams and (
            transform.window_width_s != tams[0].window_width_s
            or not torch.equal(transform.bins, tams[0].bins)
        ):
            return None
        tams.append(transform)
        # Unpruned grid coordinates do not depend on packet selection.
        if not transform.TIMES:
            preparers.append(prepare)
    if not tams:
        return None
    clamps = [p.time_clamp if p is not None else None for p in preparers]
    if clamps and any(clamp != clamps[0] for clamp in clamps):
        return None
    return tams, next((p for p in preparers if p is not None), None)


def _prepare_batch(
    trace: dict[Feats, torch.Tensor], prepare: PadOrCutTrace | None,
) -> dict[Feats, torch.Tensor]:
    if prepare is None or prepare.time_clamp is None:
        return trace
    # Keep the existing clamp semantics and errors, once per trace rather than
    # once per feature. Packet padding is masked out before shared binning.
    traces = [
        prepare({key: value[i] for key, value in trace.items()})
        for i in range(trace[Feats.TIMES].shape[0])
    ]
    return {
        key: pad_sequence(
            [row[key] for row in traces], batch_first=True,
            padding_value=-1 if key == Feats.TIMES else 0,
        )
        for key in (Feats.TIMES, Feats.DIRS, Feats.DECOY) if key in trace
    }


def transform_tam_batch(
    transforms: list[_TR], trace: dict[Feats, torch.Tensor],
) -> dict[Feats, torch.Tensor] | None:
    """Return None for configurations requiring the general transform path."""
    plan = _plan(transforms)
    if plan is None:
        return None
    times = trace.get(Feats.TIMES)
    dirs = trace.get(Feats.DIRS)
    if (
        times is None or dirs is None or times.ndim != 2
        or times.shape != dirs.shape or times.shape[0] == 0
    ):
        return None
    tams, prepare = plan
    trace = _prepare_batch(trace, prepare)
    times, dirs = trace[Feats.TIMES], trace[Feats.DIRS]
    batch_size = times.shape[0]
    grid = tams[0]
    n_bins = len(grid.bins) - 1
    valid = (times >= 0) & (times <= float(grid.bins[-1]))
    packet_bins = _time_to_bin_idx(times, grid.window_width_s).clamp(0, n_bins - 1)
    # Offsets let the existing stable variance kernel handle all traces at once.
    packet_bins = packet_bins + (
        torch.arange(batch_size, device=times.device)[:, None] * n_bins
    )
    results: dict[Feats, torch.Tensor] = {}
    requested = {t.name for t in tams}
    for direction, count_key, std_key in (
        (UPLOAD, Feats.TAM_UP_COUNTS, Feats.TAM_UP_TIME_STD),
        (DOWNLOAD, Feats.TAM_DOWN_COUNTS, Feats.TAM_DOWN_TIME_STD),
    ):
        mask = valid & (dirs == direction)
        bins = packet_bins[mask]
        if std_key in requested and times.shape[1]:
            # Match the per-trace reference subtraction, including unsorted
            # input when no time clamp is requested.
            origins = times.double().gather(1, mask.long().argmax(1, keepdim=True))
            values = (times.double() - origins)[mask]
            counts, std = _population_std_by_bin(values, bins, batch_size * n_bins)
            results[std_key] = (std / grid.window_width_s).float().view(
                batch_size, n_bins,
            )
        else:
            counts = torch.bincount(bins, minlength=batch_size * n_bins)
            results[std_key] = times.new_zeros(
                (batch_size, n_bins), dtype=torch.float32,
            )
        results[count_key] = counts.float().view(batch_size, n_bins)
    for tam in tams:
        if tam.DECOY:
            tam._warn_padding()
            direction = UPLOAD if tam.DIR == "upload" else DOWNLOAD
            decoys = trace.get(Feats.DECOY, torch.zeros_like(dirs))
            bins = packet_bins[valid & (dirs == direction) & (decoys == 1)]
            results[tam.name] = torch.bincount(
                bins, minlength=batch_size * n_bins,
            ).float().view(batch_size, n_bins)
        elif tam.TIMES:
            coordinates = tam.bin_idx if type(tam) is TAM_BINS else tam.bins
            results[tam.name] = coordinates[:-1].to(times.device).repeat(batch_size, 1)
    return {tam.name: results[tam.name] for tam in tams}
