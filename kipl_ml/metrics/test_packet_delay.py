import unittest

import torch

from kipl_ml.metrics.packet_delay import delay_to_percentile, normal_delivery
from kipl_ml.trace.enums import Feats


class TestPacketDelay(unittest.TestCase):
    def test_exact_rank_ignores_decoys_padding_and_late_tail(self):
        base = normal_delivery({
            Feats.TIMES: torch.arange(20., 0., -1), Feats.DIRS: torch.ones(20),
        })
        sent = normal_delivery({
            Feats.TIMES: torch.tensor([0., *range(1, 19), 28.5, 200., .1, 500.]),
            Feats.DIRS: torch.tensor([0, *([1] * 22)]),
            Feats.DECOY: torch.tensor([False] * 21 + [True, True]),
        })
        # 19th packet: 28.5 / 19 - 1. No interpolation towards packet 20.
        self.assertEqual(delay_to_percentile(base, sent).item(), .5)
        self.assertEqual(delay_to_percentile(base, sent, 90).item(), 0.)
        self.assertEqual(delay_to_percentile(base, sent, 100).item(), 9.)

    def test_round_up_and_require_complete_direction_counts(self):
        base = normal_delivery({
            Feats.TIMES: torch.tensor([[.1, .2, .4]]).expand(4, -1),
            Feats.DIRS: torch.tensor([[1, 1, -1]]).expand(4, -1),
        })
        sent = normal_delivery({
            Feats.TIMES: torch.tensor([[.2, .4, .6]]).expand(4, -1),
            Feats.DIRS: torch.tensor([[1, -1, 1], [1, 1, 0], [1, 1, 1], [0, 0, 0]]),
        })
        torch.testing.assert_close(
            delay_to_percentile(base, sent),
            torch.tensor([.5, torch.nan, torch.nan, torch.nan]), equal_nan=True,
        )
