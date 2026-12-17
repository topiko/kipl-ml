"""Window statistics, endpoint alignment and packet-buffer ownership."""

import unittest
from typing import Any

import numpy as np
import torch

from kipl_ml.rl.brick_simulate import brick_policy_rollout
from kipl_ml.rl.rollout_end import RolloutEnd
from kipl_ml.rl.tests import FakeBrickController, FakeBrickPolicy
from kipl_ml.trace.enums import Feats


def window(times, dirs, decoys):
    return tuple(np.array(values, dtype=np.float64) for values in (times, dirs, decoys))


class ScriptedController(FakeBrickController):
    def __init__(self, scripts):
        super().__init__(len(scripts))
        self.scripts = scripts

    def step_current(self, active_mask):
        self.step_count += 1
        # Completed rows deliberately return stale nonempty data.
        return [
            script[min(self.step_count - 1, len(script) - 1)]
            for script in self.scripts
        ]

    def is_done(self):
        return [self.step_count >= len(script) for script in self.scripts]


def rollout(controller, budget_pct=50.):
    policy: Any = FakeBrickPolicy()
    policy.features = (*policy.features, Feats.BW_BUDGET,
                       Feats.CUM_NORMAL_COUNT, Feats.CUM_DECOY_COUNT,
                       Feats.BW_UTILIZATION)
    policy.train_env = {"bw_budgets_pct": [budget_pct]}
    endpoint = RolloutEnd(controller.batch_size, torch.device("cpu"))
    result = brick_policy_rollout(
        policy, ["unused"] * controller.batch_size, "cpu", client_bricks=None,
        server_bricks=None, network_context=None, max_packets=None,
        max_duration_s=10., trim_raw=0, seed=42, sample=False, relative=False,
        max_steps=100, controller=controller, endpoint=endpoint,
    )
    return result, endpoint


class TestBrickObservations(unittest.TestCase):
    def test_empty_windows_decoys_and_finished_rows(self):
        result, end = rollout(ScriptedController([
            [
                window([1e8, 1e8, 2e8, 3e8], [1, -1, 1, -1], [0, 0, 1, 1]),
                window([], [], []),
                # Counts use the float32 packet representation, including
                # rounding of directions and underflow of a tiny decoy flag.
                window([4e8], [1. + 1e-8], [1e-50]),
            ],
            [window([1e8], [-1], [2])],
        ]))
        fd, packets = result[0], result[-1]
        self.assertEqual(fd[Feats.SEQ_LENS].tolist(), [3, 1])
        for feature in (
            Feats.UP_COUNT, Feats.DOWN_COUNT,
            Feats.UP_DECOY_COUNT, Feats.DOWN_DECOY_COUNT,
        ):
            self.assertEqual(fd[feature][0].tolist(), [0., 1., 0.])
            self.assertEqual(fd[feature][1].tolist(), [0., 0., 0.])
        self.assertEqual(fd[Feats.SILENCE_FLAG][0].tolist(), [1., 0., 1.])
        self.assertEqual(fd[Feats.CUM_NORMAL_COUNT][0].tolist(), [0., 2., 2.])
        self.assertEqual(fd[Feats.CUM_DECOY_COUNT][0].tolist(), [0., 2., 2.])
        self.assertEqual(fd[Feats.BW_BUDGET][0].tolist(), [.5, .5, .5])
        self.assertEqual(fd[Feats.BW_UTILIZATION].tolist(), [[0., 2., 2.], [0.] * 3])
        torch.testing.assert_close(end.features[Feats.BW_UTILIZATION].flatten(),
                                   torch.tensor([4 / 3, 2.]))
        self.assertEqual(fd[Feats.TIME_BINS].dtype, torch.long)
        self.assertEqual(fd[Feats.UP_COUNT].dtype, torch.float32)
        self.assertEqual(end.features[Feats.TIME_BINS].flatten().tolist(), [2, 0])
        self.assertEqual(end.features[Feats.UP_COUNT].flatten().tolist(), [1., 0.])
        self.assertEqual(end.features[Feats.DOWN_DECOY_COUNT].flatten().tolist(),
                         [0., 1.])
        self.assertEqual(end.features[Feats.CUM_NORMAL_COUNT].flatten().tolist(),
                         [3., 0.])
        self.assertEqual(end.features[Feats.CUM_DECOY_COUNT].flatten().tolist(),
                         [2., 1.])
        self.assertEqual(end.terminated.tolist(), [True, True])
        torch.testing.assert_close(packets[Feats.TIMES], torch.tensor([
            [.1, .1, .2, .3, .4], [.1, -1., -1., -1., -1.],
        ]), rtol=0, atol=0)
        self.assertEqual(packets[Feats.DIRS].tolist(),
                         [[1., -1., 1., -1., 1.], [-1., 0., 0., 0., 0.]])
        self.assertEqual(packets[Feats.DECOY].tolist(),
                         [[0., 0., 1., 1., 0.], [2., 0., 0., 0., 0.]])

    def test_utilization_before_first_normal_and_at_allowance(self):
        windows = [window([1e8], [1], [1]), window([2e8, 3e8], [1, -1], [0, 0]),
                   window([], [], [])]
        result, _ = rollout(ScriptedController([windows]))
        self.assertEqual(result[0][Feats.BW_UTILIZATION].tolist(), [[0., 2., 1.]])
        with self.assertRaisesRegex(ValueError, "positive finite"):
            rollout(ScriptedController([windows]), budget_pct=0.)

    def test_packet_history_owns_reused_controller_buffers(self):
        class ReusedController(FakeBrickController):
            def __init__(self):
                super().__init__(1)
                self.buffers = tuple(np.zeros(1, dtype=np.float32) for _ in range(3))

            def step_current(self, active_mask):
                self.step_count += 1
                self.buffers[0][0] = self.step_count * 1e8
                self.buffers[1][0] = 1 if self.step_count == 1 else -1
                self.buffers[2][0] = self.step_count - 1
                return [self.buffers]

        result, end = rollout(ReusedController())
        self.assertEqual(result[-1][Feats.DIRS].tolist(), [[1., -1.]])
        self.assertEqual(result[-1][Feats.DECOY].tolist(), [[0., 1.]])
        self.assertEqual(result[0][Feats.UP_COUNT].tolist(), [[0., 1.]])
        self.assertEqual(end.features[Feats.CUM_NORMAL_COUNT].item(), 1.)
        self.assertEqual(end.features[Feats.CUM_DECOY_COUNT].item(), 1.)
