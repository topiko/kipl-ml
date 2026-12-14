"""Finite-horizon GAE identities, independent of critic prediction quality."""

import unittest

import torch

from kipl_ml.rl.advantages import get_gae, get_returns


class TestGAE(unittest.TestCase):
    def setUp(self):
        self.rewards = torch.tensor([[1., 2., 3.], [4., 5., 999.],
                                     [6., 999., 999.], [999., 999., 999.]],
                                    dtype=torch.float64)
        self.values = torch.tensor([[3., -1., 2.], [7., 4., 999.],
                                    [-2., 999., 999.], [999., 999., 999.]],
                                   dtype=torch.float64)
        self.lengths = torch.tensor([3, 2, 1, 0])
        self.bootstrap = torch.tensor([8., 0., -3., 100.], dtype=torch.float64)
        self.mask = torch.arange(3)[None, :] < self.lengths[:, None]

    def test_lambda_zero_is_td_error_at_each_rows_endpoint(self):
        # gamma=.5; row 0/2 bootstrap, row 1 terminates, row 3 is empty.
        expected = torch.tensor([[-2.5, 4., 5.], [-1., 1., 0.],
                                 [6.5, 0., 0.], [0., 0., 0.]], dtype=torch.float64)
        result = get_gae(self.rewards, self.values, self.lengths,
                         lambda_=0., gamma=.5, bootstrap=self.bootstrap)
        torch.testing.assert_close(result, expected)

    def test_lambda_one_matches_returns_with_and_without_bootstrap(self):
        for gamma in (0., .5, .99, 1.):
            for bootstrap in (None, self.bootstrap):
                with self.subTest(gamma=gamma, bootstrap=bootstrap):
                    returns = get_returns(self.rewards, self.lengths, gamma, bootstrap)
                    result = get_gae(self.rewards, self.values, self.lengths,
                                     lambda_=1., gamma=gamma, bootstrap=bootstrap)
                    expected = (returns - self.values).masked_fill(~self.mask, 0.)
                    torch.testing.assert_close(result, expected)

    def test_intermediate_lambda_matches_explicit_n_step_mixture(self):
        gamma, lambda_ = .8, .6
        expected = torch.zeros_like(self.rewards)
        for row, length in enumerate(self.lengths.tolist()):
            for t in range(length):
                horizon = length - t
                target = 0.
                for n in range(1, horizon + 1):
                    continuation = (self.bootstrap[row] if n == horizon
                                    else self.values[row, t + n])
                    estimate = sum(gamma ** k * self.rewards[row, t + k]
                                   for k in range(n)) + gamma ** n * continuation
                    weight = lambda_ ** (n - 1)
                    if n < horizon:
                        weight *= 1 - lambda_
                    target += weight * estimate
                expected[row, t] = target - self.values[row, t]
        result = get_gae(self.rewards, self.values, self.lengths,
                         lambda_=lambda_, gamma=gamma, bootstrap=self.bootstrap)
        torch.testing.assert_close(result, expected)

    def test_padding_is_inert_even_with_nonfinite_values(self):
        expected = get_gae(self.rewards, self.values, self.lengths,
                           lambda_=.7, gamma=.9, bootstrap=self.bootstrap)
        for padding in (float("nan"), float("inf"), -1e20):
            result = get_gae(self.rewards.masked_fill(~self.mask, padding),
                             self.values.masked_fill(~self.mask, padding),
                             self.lengths, lambda_=.7, gamma=.9,
                             bootstrap=self.bootstrap)
            torch.testing.assert_close(result, expected)
        empty = get_gae(torch.empty(2, 0), torch.empty(2, 0), torch.zeros(2).long(),
                        lambda_=.95, gamma=.99, bootstrap=torch.ones(2))
        self.assertEqual(empty.shape, (2, 0))

    def test_endpoint_dtype_device_and_shape(self):
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            rewards = self.rewards.to(device)
            result = get_gae(rewards, self.values.float(), self.lengths,
                             lambda_=.7, gamma=.9, bootstrap=self.bootstrap.float())
            self.assertEqual(result.dtype, rewards.dtype)
            self.assertEqual(result.device, rewards.device)
            expected = get_gae(self.rewards, self.values, self.lengths,
                               lambda_=.7, gamma=.9, bootstrap=self.bootstrap)
            torch.testing.assert_close(result.cpu(), expected)
        with self.assertRaisesRegex(ValueError, "bootstrap"):
            get_gae(self.rewards, self.values, self.lengths, .7, .9,
                    bootstrap=torch.ones(4, 1))


if __name__ == "__main__":
    unittest.main()
