import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from fura.btt_layer import BTTLayer
from fura.vllm import BlockTTProjection, PackedBlockTTLinear, _install


class BlockTTInferenceTests(unittest.TestCase):
    def test_s_only_update_without_bias(self):
        for mode in ("output_one_block", "input_one_block"):
            layer = BTTLayer(12, 20, "full", lr_act=False, bias=False, decomp_mode=mode).double()
            layer.requires_grad_(False)
            layer.btt_s = nn.Parameter(torch.ones(layer.m, layer.n, layer.rank, dtype=torch.double))
            native = BlockTTProjection(layer)
            with torch.no_grad():
                layer.btt_s.mul_(3)
            x = torch.randn(2, 12, dtype=torch.double)
            for _ in range(2):
                native.sync(layer)
                torch.testing.assert_close(native(x), layer(x))

    def test_partial_packed_projection(self):
        class QKVParallelLinear(nn.Module):
            def __init__(self):
                super().__init__()
                self.input_size, self.output_size = 12, 36
                self.output_sizes = [20, 8, 8]
                self.weight = nn.Parameter(torch.randn(36, 12))
                self.bias = nn.Parameter(torch.randn(36))
                self.return_bias, self.skip_bias_add, self.tp_size = True, False, 1
                self.quant_method = type("UnquantizedLinearMethod", (), {})()

        model = nn.Module()
        model.packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
        model.qkv_proj = QKVParallelLinear()
        q = BTTLayer(12, 20, 2, lr_act=False)
        x = torch.randn(4, 12)
        expected = torch.cat([q(x), F.linear(x, model.qkv_proj.weight[20:], model.qkv_proj.bias[20:])], -1)
        self.assertEqual(_install(model, {"q_proj": q}), 1)
        torch.testing.assert_close(model.qkv_proj(x)[0], expected)

    def test_layouts_updates_and_gradients(self):
        torch.manual_seed(42)
        for mode in ("square", "output_one_block", "input_one_block"):
            for train_side in ("btt_r", "btt_l", "both"):
                for use_s in (False, True):
                    with self.subTest(mode=mode, train_side=train_side, use_s=use_s):
                        layer = BTTLayer(12, 20, rank=2, lr_act=False, decomp_mode=mode).double()
                        if use_s:
                            layer.btt_s = nn.Parameter(torch.randn(layer.m, layer.n, layer.rank, dtype=torch.double))
                        for name, p in layer.named_parameters():
                            p.requires_grad_(name in (train_side, "btt_s", "bias") or train_side == "both")
                        native = BlockTTProjection(layer)
                        ptrs = [v.data_ptr() for v in native.buffers()]
                        for _ in range(2):
                            x = torch.randn(2, 3, 12, dtype=torch.double)
                            expected = F.linear(x, layer.materialize_dense_weight(), layer.bias)
                            torch.testing.assert_close(native(x), expected)
                            torch.testing.assert_close(native(x), layer(x))
                            layer(x).sum().backward()
                            for p in layer.parameters():
                                if p.requires_grad:
                                    self.assertIsNotNone(p.grad)
                                    with torch.no_grad():
                                        p.add_(0.001 * p.grad)
                                    p.grad = None
                            native.sync(layer)
                        self.assertEqual(ptrs, [v.data_ptr() for v in native.buffers()])
                        self.assertEqual(list(native.parameters()), [])

    def test_packed_order_and_return_contract(self):
        parts = [BlockTTProjection(BTTLayer(12, d, 2, lr_act=False)) for d in (20, 8, 8)]
        original = SimpleNamespace(return_bias=True, skip_bias_add=False)
        packed = PackedBlockTTLinear(original, parts)
        x = torch.randn(3, 12)
        y, bias = packed(x)
        self.assertIsNone(bias)
        torch.testing.assert_close(y, torch.cat([p(x) for p in parts], -1))
        packed.return_bias = False
        torch.testing.assert_close(packed(x), y)

    def test_reject_activation(self):
        with self.assertRaises(ValueError):
            BlockTTProjection(BTTLayer(12, 20, 2, lr_act=True))

    def test_unmapped_install_is_atomic(self):
        model = nn.Sequential(nn.Linear(12, 20))
        original = model[0]
        with self.assertRaisesRegex(ValueError, "Unmapped"):
            _install(model, {"missing": BTTLayer(12, 20, 2, lr_act=False)})
        self.assertIs(model[0], original)


if __name__ == "__main__":
    unittest.main()
