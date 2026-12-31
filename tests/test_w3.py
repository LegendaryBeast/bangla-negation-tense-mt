"""3-bit add-on checks: code range, packed round trip and unchanged 4-bit default."""
import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from maq.common import read_json
from maq.quant import CalibratedLinear,load_packed,quant_enabled,save_packed,wrap_model
from tests.test_pilot import tiny_model

torch.set_num_threads(1)


class ThreeBitTests(unittest.TestCase):
    def test_default_stays_four_bit(self):
        layer = CalibratedLinear(nn.Linear(20,6),8)
        self.assertEqual(layer.qmax,7)

    def test_three_bit_codes_and_packed_layer(self):
        torch.manual_seed(0)
        layer = CalibratedLinear(nn.Linear(20,6),8,bits=3)
        codes,_ = layer.codes_and_scale(ste=False)
        self.assertLessEqual(codes.abs().max().item(),3)
        self.assertEqual(codes.abs().max().item(),3)
        packed = layer.to_packed()
        x = torch.randn(4,20)
        with torch.no_grad():
            self.assertTrue(torch.allclose(packed(x),layer(x),atol=1e-5))

    def test_three_bit_error_exceeds_four_bit(self):
        torch.manual_seed(0)
        linear = nn.Linear(256,64)
        errors = {}
        for bits in (3,4):
            codes,scale = CalibratedLinear(linear,128,bits=bits).codes_and_scale(ste=False)
            weight = (codes*scale).reshape(64,256)
            errors[bits] = (weight-linear.weight).pow(2).mean().item()
        self.assertGreater(errors[3],errors[4])

    def test_three_bit_export_and_reload(self):
        torch.manual_seed(0)
        model = tiny_model()
        wrap_model(model,8,3)
        quant_enabled(model,True)
        source = torch.tensor([[5,7,9,2]])
        target = torch.tensor([[2,4,8,10]])
        with torch.no_grad():
            before = model(input_ids=source,decoder_input_ids=target).logits
        with tempfile.TemporaryDirectory() as folder:
            save_packed(model,None,folder,{"variant":"test"})
            manifest = read_json(Path(folder)/"manifest.json")
            self.assertEqual({s["qmax"] for s in manifest["linear_modules"]},{3})
            self.assertEqual(manifest["weight_bits"],[3])
            reloaded,_ = load_packed(folder)
            with torch.no_grad():
                after = reloaded(input_ids=source,decoder_input_ids=target).logits
        self.assertTrue(torch.allclose(before,after,atol=1e-4))
