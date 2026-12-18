"""Controller semantics, history gradients and serialized-model compatibility."""

import copy
import io
import unittest

import torch

from kipl_ml.defences.models.brick_selection_agent import BrickSelectionAgent
from kipl_ml.trace.enums import Feats


def make_actor(controller, **kwargs):
    return BrickSelectionAgent(
        time_step_s=.1, n_time_steps=2, n_client_bricks=3, n_server_bricks=4,
        features=(Feats.TIME_BINS, Feats.UP_COUNT, Feats.DOWN_COUNT),
        feature_hidden_size=8, controller=controller, prob_eps=.05, **kwargs,
    )


def observation(time=0., count=0.):
    return {Feats.TIME_BINS: torch.tensor([[time]]),
            Feats.Dt_BINS: torch.ones(1, 1),
            Feats.UP_COUNT: torch.tensor([[count]]),
            Feats.DOWN_COUNT: torch.ones(1, 1)}


class TestBrickControllers(unittest.TestCase):
    def test_bw_mlps_add_independent_logit_biases_and_leave_history_intact(self):
        def build(width):
            torch.manual_seed(42)
            return BrickSelectionAgent(
                time_step_s=.5, n_time_steps=1, n_client_bricks=3, n_server_bricks=4,
                features=(Feats.BW_UTILIZATION, Feats.UP_COUNT, Feats.BW_BUDGET),
                controller="rnn", bw_mlp_hidden_size=width, stay_bias=.2,
            )

        actor, baseline = build(32), build(0)
        x = {k: v.expand(3, 1) for k, v in observation().items()}
        x[Feats.BW_BUDGET] = torch.tensor([[.5], [3.], [.5]])
        x[Feats.BW_UTILIZATION] = torch.tensor([[0.], [0.], [1.5]])
        current = torch.tensor([1, 1, 1])
        args = (x, actor._action_time_bins(x), current, current, None)
        reference = baseline._recurrent_outputs(*args)
        torch.testing.assert_close(actor._recurrent_outputs(*args), reference,
                                   atol=0, rtol=0)

        # Isolate allowance on the client and utilization on the server.
        with torch.no_grad():
            for i, head in enumerate((actor.client_bw_mlp, actor.server_bw_mlp)):
                head[0].weight.zero_()
                head[0].weight[0, i] = 1.
                head[0].bias.zero_()
                head[-1].weight[0, 0] = 1.
        client, server, values, state = actor._recurrent_outputs(*args)
        for logits, old, feature in (
            (client, reference[0], Feats.BW_BUDGET),
            (server, reference[1], Feats.BW_UTILIZATION),
        ):
            expected = torch.zeros_like(logits)
            expected[:, :1] = torch.nn.functional.silu(x[feature].log1p())
            torch.testing.assert_close(logits - old, expected)
        torch.testing.assert_close((values, state), reference[2:])
        actor.act_step(x, current, current, sample=False)[2].sum().backward()
        for head in (actor.client_bw_mlp, actor.server_bw_mlp):
            self.assertGreater(head[0].weight.grad.abs().sum().item(), 0.)
            self.assertGreater(head[-1].weight.grad.abs().sum().item(), 0.)

    def test_bw_mlp_requires_gru_and_both_features(self):
        with self.assertRaisesRegex(ValueError, "rnn controller"):
            make_actor("hybrid", bw_mlp_hidden_size=32)
        with self.assertRaisesRegex(ValueError, "bw_budget and bw_utilization"):
            make_actor("rnn", bw_mlp_hidden_size=32)
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            make_actor("rnn", bw_mlp_hidden_size=-1)

    def test_table_only_uses_current_brick_including_initial_action(self):
        actor = make_actor("table", learn_values=False)
        self.assertEqual(actor.features, ())
        self.assertEqual(set(dict(actor.named_parameters())),
                         {"client_transition_logits", "server_transition_logits"})
        self.assertEqual(actor.client_transition_logits.shape, (1, 3, 3))
        with torch.no_grad():
            actor.client_transition_logits.normal_()
            actor.server_transition_logits.normal_()
        current = torch.tensor([1])
        first = observation()
        first[Feats.Dt_BINS].zero_()
        initial = actor.act_step(first, current, current, sample=False)
        later = actor.act_step(observation(500., 1000.), current, current, sample=False)
        torch.testing.assert_close(initial[3], later[3])
        different = actor.act_step(first, torch.tensor([2]), current, sample=False)
        self.assertFalse(torch.equal(initial[3], different[3]))

    def test_chybrid_tables_own_current_brick_dependence(self):
        actor = make_actor("chybrid", learn_values=True)
        self.assertEqual(actor.n_time_steps, 2)
        self.assertEqual(actor.client_feature_head[0].in_features, 8)
        self.assertEqual(actor.server_feature_head[0].in_features, 8)
        old_hybrid = make_actor("hybrid")
        self.assertEqual(old_hybrid.client_feature_head[0].in_features, 8 + 3)
        self.assertEqual(old_hybrid.server_feature_head[0].in_features, 8 + 4)
        # The value head still sees both current bricks.
        self.assertEqual(actor.value_feature_head[0].in_features, 8 + 3 + 4)
        with torch.no_grad():
            actor.client_transition_logits.normal_()
            actor.server_transition_logits.normal_()
            actor.client_feature_head[-1].weight.normal_()
            actor.server_feature_head[-1].weight.normal_()

        x = observation(time=0., count=3.)
        first = actor._tabular_outputs(x, torch.tensor([[0]]),
                                       torch.tensor([0]), torch.tensor([0]))
        second = actor._tabular_outputs(x, torch.tensor([[0]]),
                                        torch.tensor([1]), torch.tensor([2]))
        for side, table, old, new in (
            (0, actor.client_transition_logits, 0, 1),
            (1, actor.server_transition_logits, 0, 2),
        ):
            torch.testing.assert_close(
                first[side] - table[0, old], second[side] - table[0, new],
            )
        # Both sources of logits receive gradients during training.
        (first[0].square().sum() + first[1].square().sum()).backward()
        self.assertGreater(actor.client_transition_logits.grad.abs().sum(), 0.)
        self.assertGreater(actor.server_transition_logits.grad.abs().sum(), 0.)
        self.assertGreater(actor.client_feature_head[-1].weight.grad.abs().sum(), 0.)
        self.assertGreater(actor.server_feature_head[-1].weight.grad.abs().sum(), 0.)

    def test_chybrid_uses_time_indexed_table_and_observation_dependent_head(self):
        actor = make_actor("chybrid")
        with torch.no_grad():
            actor.client_transition_logits[0, 0, 1] = 2.
            actor.client_transition_logits[1, 0, 2] = 3.
            actor.client_feature_head[-1].weight.normal_()
        current = torch.tensor([0])
        early = actor._tabular_outputs(observation(time=0.), torch.tensor([[0]]),
                                       current, current)[0]
        later = actor._tabular_outputs(observation(time=1.), torch.tensor([[1]]),
                                       current, current)[0]
        early_head = actor.client_feature_head(actor.feature_encoder(
            actor._feature_vector(observation(time=0.), torch.tensor([[0]]))))
        later_head = actor.client_feature_head(actor.feature_encoder(
            actor._feature_vector(observation(time=1.), torch.tensor([[1]]))))
        torch.testing.assert_close(
            early[0], actor.client_transition_logits[0, 0] + early_head[0],
        )
        torch.testing.assert_close(
            later[0], actor.client_transition_logits[1, 0] + later_head[0],
        )
        self.assertFalse(torch.allclose(early_head, later_head))

    def test_rnn_history_changes_probabilities_and_receives_gradients(self):
        torch.manual_seed(42)
        actor = make_actor("rnn")
        current = torch.tensor([0])
        past = observation(count=10.)
        past[Feats.UP_COUNT].requires_grad_()
        history = actor.act_step(past, current, current, sample=False)[-1]
        self.assertIsNotNone(history)
        result = actor.act_step(observation(2.), current, current,
                                sample=False, state=history)
        fresh = actor.act_step(observation(2.), current, current, sample=False)
        self.assertFalse(torch.allclose(result[3], fresh[3]))
        result[2].sum().backward()
        self.assertGreater(past[Feats.UP_COUNT].grad.abs().sum().item(), 0.)
        self.assertGreater(actor.client_rnn.weight_hh.grad.abs().sum().item(), 0.)
        self.assertFalse(any("transition" in name
                             for name, _ in actor.named_parameters()))

    def test_rnn_value_head_detaches_both_histories_when_requested(self):
        for detached in (False, True):
            actor = make_actor("rnn", detach_before_value_head=detached)
            result = actor.act_step(observation(count=10.), torch.tensor([0]),
                                    torch.tensor([1]), sample=False)
            result[4].sum().backward()
            self.assertEqual(actor.client_rnn.weight_ih.grad is None, detached)
            self.assertEqual(actor.server_rnn.weight_ih.grad is None, detached)
            self.assertIsNotNone(actor.rnn_value_head.weight.grad)

    def test_rnn_reuses_feature_scaling(self):
        actor = make_actor("rnn")
        actor.features = (Feats.TIME_BINS, Feats.Dt_BINS, Feats.UP_COUNT,
                          Feats.DOWN_COUNT, Feats.SILENCE_FLAG)
        x = observation(99., 9.)
        x[Feats.SILENCE_FLAG] = torch.ones(1, 1)
        scaled = actor._feature_vector(x, actor._action_time_bins(x))
        expected = torch.tensor([[.5, .1, 9., 1., 1.]])
        expected[:, 1:4] = expected[:, 1:4].log1p()
        torch.testing.assert_close(scaled, expected)

    def test_checkpoints_and_legacy_hybrid_without_controller_attribute(self):
        current = torch.tensor([0])
        for kind in ("hybrid", "chybrid", "table", "rnn", "transformer"):
            actor = make_actor(kind)
            expected = actor.act_step(observation(), current, current, sample=False)
            if kind == "hybrid":
                del actor.controller
            checkpoint = io.BytesIO()
            torch.save(actor, checkpoint)
            checkpoint.seek(0)
            restored = torch.load(checkpoint, weights_only=False)
            clone = copy.deepcopy(restored)
            clone.load_state_dict(actor.state_dict(), strict=True)
            actual = clone.act_step(observation(), current, current, sample=False)
            torch.testing.assert_close(expected[3], actual[3])
            torch.testing.assert_close(expected[4], actual[4])
