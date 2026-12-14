"""Packed transfers and ragged history assembly preserve values and gradients."""

import unittest

import numpy as np
import torch

from kipl_ml.rl.brick_simulate import _assemble_history, _feature_tensors
from kipl_ml.trace.enums import Feats


class TestBrickPacking(unittest.TestCase):
    def test_feature_dtypes_precision_and_owned_storage(self):
        values = {
            Feats.UP_COUNT: np.array([1. + 1e-8, 2.]),
            Feats.TIME_BINS: np.array([2**55 + 1, 2**55 + 3], dtype=np.int64),
            Feats.Dt_BINS: np.array([0, 1], dtype=np.int64),
            Feats.SILENCE_FLAG: np.array([True, False]),
        }
        tensors = _feature_tensors(values)
        self.assertEqual(list(tensors), list(values))
        for key, array in values.items():
            dtype = (
                torch.long if key in (Feats.TIME_BINS, Feats.Dt_BINS)
                else torch.float32
            )
            torch.testing.assert_close(
                tensors[key], torch.tensor(array, dtype=dtype).reshape(-1, 1),
                rtol=0, atol=0,
            )
            self.assertTrue(tensors[key].is_contiguous())
        values[Feats.TIME_BINS][:] = -1
        self.assertEqual(tensors[Feats.TIME_BINS][0].item(), 2**55 + 1)

    def test_shrinking_reordered_rows_and_gradients(self):
        rows_by_step = [
            torch.tensor([2, 0, 3]), torch.tensor([3, 0]), torch.tensor([3]),
        ]
        rows = torch.cat([
            indices + step * 4 for step, indices in enumerate(rows_by_step)
        ])
        for tail in ((), (5,)):
            with self.subTest(tail=tail):
                generator = torch.Generator().manual_seed(7)
                steps = [
                    torch.randn((len(indices), 1, *tail), generator=generator,
                                dtype=torch.float64, requires_grad=True)
                    for indices in rows_by_step
                ]
                reference_steps = [
                    value.detach().clone().requires_grad_() for value in steps
                ]
                expected = torch.cat([
                    torch.full((4, 1, *tail), -1., dtype=torch.float64)
                    .index_copy(0, indices, value)
                    for indices, value in zip(
                        rows_by_step, reference_steps, strict=True,
                    )
                ], dim=1)
                actual = _assemble_history(steps, rows, 4, -1)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertTrue(actual.is_contiguous())
                # Nonuniform upstream gradients catch permuted trace/step axes.
                weights = torch.randn(
                    actual.shape, generator=generator, dtype=actual.dtype,
                )
                (actual * weights).sum().backward()
                (expected * weights).sum().backward()
                for value, reference in zip(steps, reference_steps, strict=True):
                    torch.testing.assert_close(
                        value.grad, reference.grad, rtol=0, atol=0,
                    )
