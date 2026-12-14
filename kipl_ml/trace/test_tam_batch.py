"""Compare shared batch binning against the independent single-trace transforms."""

import unittest

import torch

from kipl_ml.trace.enums import Feats
from kipl_ml.trace.features import FeatureTrs, get_feature_tr
from kipl_ml.trace.tam_batch import transform_tam_batch

FEATURES = (
    Feats.TAM_UP_COUNTS, Feats.TAM_DOWN_COUNTS,
    Feats.TAM_UP_TIME_STD, Feats.TAM_DOWN_TIME_STD,
    Feats.TAM_UP_DECOY, Feats.TAM_DOWN_DECOY,
    Feats.TAM_TIMES, Feats.TAM_BINS,
)


def transforms(clamp=None, **kwargs):
    return [
        get_feature_tr(
            name, None, clamp,
            tam_kwargs={"max_load_time_s": 2., "window_width_s": .1, **kwargs},
        )
        for name in FEATURES
    ]


class TestTamBatch(unittest.TestCase):
    def assert_reference(self, trace, clamp=None, **kwargs):
        trs = transforms(clamp, **kwargs)
        actual = transform_tam_batch(trs, trace)
        self.assertIsNotNone(actual)
        assert actual is not None
        features = FeatureTrs(feature_trs=trs)
        expected = [
            features({k: v[i] for k, v in trace.items()})
            for i in range(trace[Feats.TIMES].shape[0])
        ]
        for key in actual:
            reference = torch.stack([row[key] for row in expected])
            with self.subTest(feature=key):
                torch.testing.assert_close(actual[key], reference, rtol=0, atol=0)
        torch.testing.assert_close(features.transform_batch(trace), actual)

    def test_padding_directions_decoys_boundaries_and_small_spreads(self):
        devices = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
        for device in devices:
            for dtype in (torch.float32, torch.float64):
                with self.subTest(device=device, dtype=dtype):
                    trace = {
                        Feats.TIMES: torch.tensor([
                            [-.1, 0, .1, .0999996, .2, .9, 2., 2.1, 2.101, -1.],
                            [0, .5, .500001, .6, .6, 1., 1.1, -1., -1., -1.],
                            [-1.] * 10,
                        ], device=device, dtype=dtype),
                        Feats.DIRS: torch.tensor([
                            [1, -1, 1, 1, 0, -1, 1, -1, 1, 0],
                            [1, -1, -1, 1, 1, 2, -1, 0, 0, 0],
                            [0] * 10,
                        ], device=device),
                        Feats.DECOY: torch.tensor([
                            [0, 1, 1, 0, 1, 0, 1, 0, 0, 0],
                            [1, 1, 0, 1, 0, 0, 0, 0, 0, 0],
                            [0] * 10,
                        ], device=device),
                    }
                    self.assert_reference(trace)
                    del trace[Feats.DECOY]
                    self.assert_reference(trace)

    def test_clamped_random_ragged_batches_match_for_absolute_and_relative_time(self):
        generator = torch.Generator().manual_seed(7)
        times = torch.rand(7, 91, generator=generator, dtype=torch.float64).sort(1)[0]
        times = times * 2 + 1
        dirs = torch.randint(0, 2, times.shape, generator=generator) * 2 - 1
        decoy = torch.randint(0, 2, times.shape, generator=generator).bool()
        for row, length in enumerate((91, 87, 60, 33, 72, 81, 50)):
            times[row, length:] = -1
            dirs[row, length:] = 0
        trace = {Feats.TIMES: times, Feats.DIRS: dirs, Feats.DECOY: decoy}
        for clamp in (None, (1., 2., False), (1., 2., True), (None, 2., True)):
            with self.subTest(clamp=clamp):
                self.assert_reference(trace, clamp)

    def test_empty_packet_axis_and_empty_clamp_errors(self):
        trace = {Feats.TIMES: torch.empty(2, 0), Feats.DIRS: torch.empty(2, 0)}
        self.assert_reference(trace)
        with self.assertRaisesRegex(ValueError, "trace is empty"):
            FeatureTrs(feature_trs=transforms((0., 2., True))).transform_batch(trace)
        trace = {Feats.TIMES: torch.tensor([[3.]]), Feats.DIRS: torch.ones(1, 1)}
        with self.assertRaisesRegex(ValueError, "resulted in empty trace"):
            FeatureTrs(feature_trs=transforms((0., 2., True))).transform_batch(trace)

    def test_other_transform_configurations_use_general_path(self):
        trace = {Feats.TIMES: torch.tensor([[.2, .4]]), Feats.DIRS: torch.ones(1, 2)}
        for trs in (
            transforms(prune_empty_bins=True),
            [get_feature_tr(Feats.DIRS, None)],
            [*transforms(), get_feature_tr(
                Feats.TAM_UP_COUNTS, None, tam_kwargs={"max_matrix_len": 5},
            )],
        ):
            self.assertIsNone(transform_tam_batch(trs, trace))
            features = FeatureTrs(feature_trs=trs)
            expected = features({k: v[0] for k, v in trace.items()})
            torch.testing.assert_close(
                features.transform_batch(trace),
                {k: v.unsqueeze(0) for k, v in expected.items()},
            )
