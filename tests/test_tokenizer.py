import unittest

import torch
from torch import nn

from mambagir.runtime import load_config
from mambagir.tokenizer import SemanticTokenizer


class TinyEncoder(nn.Module):
    feature_dim = 4

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 4)

    def forward_global(self, images):
        return self.projection(images.mean((-2, -1)))


class TokenizerTests(unittest.TestCase):
    def test_default_projection_trains_in_rvq_space(self):
        config = load_config()
        self.assertEqual(config['tokenizer']['rvq_dim'], 768)
        encoder = TinyEncoder()
        encoder.feature_dim = 1024
        encoder.projection = nn.Linear(3, encoder.feature_dim)
        model = SemanticTokenizer(encoder, 3, depth=2, rvq_dim=config['tokenizer']['rvq_dim'])
        images = torch.randn(2, 3, 4, 4)
        self.assertEqual(model.forward_global(images).shape, (2, 768))
        self.assertEqual(model.head[0].in_features, 768)
        out = model(images, torch.tensor([0, 1]), torch.randn(2, 4, 768), rq_weight=0.2)
        out['loss'].backward()
        for layer in (encoder.projection, model.rvq_projection):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    def test_native_width_and_legacy_configs_need_no_projection(self):
        for dim in (None, TinyEncoder.feature_dim):
            encoder = TinyEncoder()
            model = SemanticTokenizer(encoder, 3, depth=1, rvq_dim=dim)
            self.assertIsInstance(model.rvq_projection, nn.Identity)
            images = torch.randn(2, 3, 4, 4)
            torch.testing.assert_close(model.forward_global(images), encoder.forward_global(images))
        for invalid in (0, -1, True, 3.5):
            with self.assertRaisesRegex(ValueError, 'rvq_dim'):
                SemanticTokenizer(TinyEncoder(), 3, rvq_dim=invalid)

    def test_semantic_and_partial_losses_train_encoder_without_training_codes(self):
        torch.manual_seed(4)
        tokenizer = SemanticTokenizer(TinyEncoder(), 3, depth=12, hidden_dim=8)
        images = torch.randn(2, 3, 4, 4)
        labels = torch.tensor([0, 2])
        reconstructed = torch.randn(2, 4, 4, requires_grad=True)
        out = tokenizer(images, labels, reconstructed, rq_weight=0.2)
        self.assertTrue(torch.isfinite(out['loss']))
        self.assertTrue(torch.allclose(out['loss'], out['loss_ce'] + .2 * (out['loss_ce_rq'] + out['loss_quant'])))
        out['loss'].backward()
        self.assertGreater(tokenizer.encoder.projection.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(reconstructed.grad)

    def test_partial_penalty_is_squared_l2_summed_across_levels(self):
        encoder = TinyEncoder()
        nn.init.zeros_(encoder.projection.weight)
        nn.init.zeros_(encoder.projection.bias)
        tokenizer = SemanticTokenizer(encoder, 2, depth=2, hidden_dim=4)
        out = tokenizer(torch.zeros(1, 3, 2, 2), torch.tensor([0]), torch.tensor([[[1., 1., 1., 1.], [2., 2., 2., 2.]]]))
        self.assertEqual(out['loss_quant'].item(), 20.0)


if __name__ == '__main__':
    unittest.main()
