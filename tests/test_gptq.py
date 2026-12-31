"""GPTQ baseline checks: reconstruction, code range, exact export and a tiny end-to-end run."""
import tempfile
import unittest
import torch
from torch import nn
from maq.gptq import gptq_calibrate, gptq_layer, install
from maq.quant import CalibratedLinear, calibration_parameters, load_packed, save_packed, wrap_model
from tests.test_pilot import TinyTokenizer, fixture_cache, tiny_config, tiny_model

torch.set_num_threads(1)


def correlated_inputs(n, dim, seed=0):
    generator = torch.Generator().manual_seed(seed)
    mixing = torch.randn(dim, dim, generator=generator) / dim**0.5
    return torch.randn(n, dim, generator=generator).matmul(mixing) + 0.3 * torch.randn(
        n, dim, generator=generator)


class GPTQTests(unittest.TestCase):
    def test_gptq_beats_round_to_nearest_on_layer_output(self):
        torch.manual_seed(0)
        for bits in (3, 4):
            with self.subTest(bits=bits):
                linear = nn.Linear(256, 64)
                x = correlated_inputs(1024, 256)
                hessian = 2 * x.t().matmul(x) / x.shape[0]
                layer = CalibratedLinear(linear, 128, bits=bits)
                codes, scale = layer.codes_and_scale(ste=False)
                rtn = (codes * scale).reshape(64, 256)
                gptq, _ = gptq_layer(linear.weight, hessian, 128, layer.qmax)
                error = lambda w: (x.matmul((linear.weight - w).t())).pow(2).mean().item()
                self.assertLess(error(gptq), error(rtn))

    def test_codes_stay_on_the_grid_and_export_is_exact(self):
        torch.manual_seed(1)
        linear = nn.Linear(256, 32)
        x = correlated_inputs(512, 256, seed=1)
        layer = CalibratedLinear(linear, 128, bits=3)
        dequantized, scales = gptq_layer(linear.weight, x.t().matmul(x), 128, layer.qmax)
        codes = dequantized.reshape(32, 2, 128) / scales.unsqueeze(-1)
        self.assertTrue(torch.allclose(codes, codes.round(), atol=1e-4))
        self.assertLessEqual(codes.round().abs().max().item(), 3)
        self.assertTrue(torch.equal(scales, scales.half().float()))
        install(layer, dequantized, scales)
        self.assertTrue(torch.equal(layer.theta, torch.zeros_like(layer.theta)))
        packed = layer.to_packed()
        probe = torch.randn(8, 256)
        expected = probe.matmul(dequantized.t()) + linear.bias
        with torch.no_grad():
            self.assertTrue(torch.allclose(packed(probe), expected, atol=1e-5))
            self.assertTrue(torch.allclose(layer(probe), expected, atol=1e-5))

    def test_tiny_model_end_to_end(self):
        config = tiny_config()
        tokenizer = TinyTokenizer()
        torch.manual_seed(8)
        model = tiny_model()
        cache = fixture_cache(model, tokenizer, config)
        wrap_model(model, 8, 3)
        stats = gptq_calibrate(model, tokenizer, config, cache, "cpu")
        self.assertEqual(stats["calibration_contexts"], 8)
        self.assertEqual(stats["layers"], sum(isinstance(m, CalibratedLinear) for m in model.modules()))
        self.assertTrue(all(m.enabled for m in model.modules() if isinstance(m, CalibratedLinear)))
        self.assertTrue(all(torch.equal(p, torch.zeros_like(p)) for p in calibration_parameters(model)))
        source = torch.tensor([[5, 7, 9, 2]])
        target = torch.tensor([[2, 4, 8, 10]])
        with torch.no_grad():
            before = model(input_ids=source, decoder_input_ids=target).logits
        with tempfile.TemporaryDirectory() as folder:
            save_packed(model, None, folder, {"variant": "q4"})
            reloaded, _ = load_packed(folder)
            with torch.no_grad():
                after = reloaded(input_ids=source, decoder_input_ids=target).logits
        self.assertTrue(torch.allclose(before, after, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
