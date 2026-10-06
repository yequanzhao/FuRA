import unittest

import torch

from fura import BTTLayer, convert_linear_to_btt


def assert_relative(test, actual, expected, tolerance):
    actual, expected = actual.float(), expected.float()
    error = (actual - expected).norm() / expected.norm().clamp_min(1e-10)
    test.assertLess(error.item(), tolerance)


class FallbackTests(unittest.TestCase):
    def test_cpu_fallback_and_conversion(self):
        model = torch.nn.Sequential(torch.nn.Linear(24, 32))
        x = torch.randn(3, 24)
        expected = model(x)
        convert_linear_to_btt(model, "full", decomp_mode="output_one_block",
                              forward_impl="triton", allow_non_cuda=True,
                              s_merged_to="keep_trainable")
        self.assertEqual(model[0].forward_impl, "triton")
        torch.testing.assert_close(model(x), expected, atol=2e-6, rtol=2e-5)

    def test_invalid_backend(self):
        with self.assertRaises(ValueError):
            BTTLayer(8, 8, 4, forward_impl="invalid")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TritonTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.device_count() > 1, "Two GPUs required")
    def test_noncurrent_device(self):
        original_device = torch.cuda.current_device()
        other_device = (original_device + 1) % torch.cuda.device_count()
        device = torch.device("cuda", other_device)
        layer = BTTLayer(64, 64, "full", bias=False, lr_act=False,
                         decomp_mode="output_one_block").to(device, torch.bfloat16)
        x = torch.randn(5, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
        expected = layer(x)
        expected_dx = torch.autograd.grad(expected.sum(), x)[0]
        layer.forward_impl = "triton"
        actual = layer(x)
        dx = torch.autograd.grad(actual.sum(), x)[0]
        torch.cuda.synchronize(device)
        assert_relative(self, actual, expected, .01)
        assert_relative(self, dx, expected_dx, .01)
        self.assertEqual(torch.cuda.current_device(), original_device)

    def test_forward_and_all_gradients(self):
        from fura.triton_blocktt import blocktt_reassociated
        torch.manual_seed(19)
        for dtype in (torch.bfloat16, torch.float16):
            for tokens, n, b, rank, out in ((35, 3, 19, 13, 57), (129, 4, 64, 64, 256), (1, 2, 32, 32, 64)):
                for singular in ("none", "frozen", "trainable"):
                    with self.subTest(dtype=dtype, tokens=tokens, singular=singular):
                        layer = BTTLayer(n * b, out, rank, bias=True, lr_act=False,
                                         decomp_mode="output_one_block",
                                         input_factorization=(n, b)).to("cuda", dtype)
                        if singular != "none":
                            layer.btt_s = torch.nn.Parameter(
                                torch.rand(1, n, rank, device="cuda", dtype=dtype) + .5,
                                requires_grad=singular == "trainable")
                        # Deliberately noncontiguous input with arbitrary batch shape.
                        x = torch.randn(1, tokens, n * b * 2, device="cuda", dtype=dtype)
                        x = x[..., ::2].detach().requires_grad_()
                        dy = torch.randn(1, tokens, out, device="cuda", dtype=dtype)
                        targets = (x,) + tuple(p for p in layer.parameters() if p.requires_grad)
                        reference = blocktt_reassociated(x, layer.btt_r, layer.btt_l, layer.btt_s, layer.bias)
                        ref_grads = torch.autograd.grad(reference, targets, dy)
                        baseline = layer(x)
                        base_grads = torch.autograd.grad(baseline, targets, dy)
                        layer.forward_impl = "triton"
                        actual = layer(x)
                        gradients = torch.autograd.grad(actual, targets, dy)
                        assert_relative(self, actual, reference, .008)
                        assert_relative(self, actual, baseline, .025)
                        for grad, ref, base in zip(gradients, ref_grads, base_grads):
                            assert_relative(self, grad, ref, .015)
                            assert_relative(self, grad, base, .04)

    def test_frozen_inputs_and_repeated_optimizer_steps(self):
        torch.manual_seed(20)
        for train_x, train_r, train_s in ((False, True, True), (True, False, False), (False, False, True)):
            layer = BTTLayer(256, 128, "full", bias=False, lr_act=False,
                             decomp_mode="output_one_block", forward_impl="triton").to("cuda", torch.bfloat16)
            layer.btt_l.requires_grad_(False)
            layer.btt_r.requires_grad_(train_r)
            layer.btt_s = torch.nn.Parameter(
                torch.ones(1, layer.n, layer.rank, device="cuda", dtype=torch.bfloat16),
                requires_grad=train_s)
            x = torch.randn(5, 256, device="cuda", dtype=torch.bfloat16, requires_grad=train_x)
            targets = tuple(t for t in (x, layer.btt_r, layer.btt_s) if t.requires_grad)
            for _ in range(2):
                grads = torch.autograd.grad(layer(x).float().square().mean(), targets)
                for tensor, grad in zip(targets, grads):
                    self.assertTrue(torch.isfinite(grad).all())
                    with torch.no_grad():
                        tensor.add_(grad, alpha=-.01)

    def test_unsupported_layouts_and_dtype(self):
        for mode, activation, dtype in (("square", False, torch.bfloat16),
                                        ("output_one_block", True, torch.bfloat16),
                                        ("output_one_block", False, torch.float32)):
            layer = BTTLayer(64, 64, "full", lr_act=activation,
                             decomp_mode=mode).to("cuda", dtype)
            x = torch.randn(7, 64, device="cuda", dtype=dtype)
            expected = layer(x)
            layer.forward_impl = "triton"
            self.assertFalse(layer._supports_triton(x))
            torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)

    def test_autocast_and_empty_input(self):
        layer = BTTLayer(64, 64, "full", bias=False, lr_act=False,
                         decomp_mode="output_one_block").to("cuda", torch.bfloat16)
        layer.btt_s = torch.nn.Parameter(torch.ones(1, layer.n, layer.rank,
                                                   device="cuda", dtype=torch.bfloat16))
        x = torch.randn(7, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for dtype in (torch.bfloat16, torch.float16):
            with torch.autocast("cuda", dtype=dtype):
                layer.forward_impl = "torch"
                expected = layer(x)
                layer.forward_impl = "triton"
                self.assertEqual(layer._supports_triton(x), dtype == torch.bfloat16)
                actual = layer(x)
                assert_relative(self, actual, expected, .01)
            self.assertTrue(torch.isfinite(torch.autograd.grad(actual.sum(), x)[0]).all())
        empty = x[:0]
        self.assertFalse(layer._supports_triton(empty))
        self.assertEqual(layer(empty).shape, (0, 64))

    def test_svd_initialization_zero_scales_and_long_reduction(self):
        from fura.triton_blocktt import blocktt_reassociated
        torch.manual_seed(21)
        layer = BTTLayer(96, 80, "full", bias=False, lr_act=False,
                         decomp_mode="output_one_block").to("cuda", torch.bfloat16)
        weight = torch.randn(80, 96, device="cuda", dtype=torch.bfloat16) / 10
        layer.init_from_linear_weight(weight, s_merged_to="keep_trainable")
        # Exercise both SVD-derived values and zero singular values without division.
        with torch.no_grad():
            layer.btt_s.flatten()[::3] = 0
        x = torch.randn(4353, 96, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(4353, 80, device="cuda", dtype=torch.bfloat16)
        targets = (x, layer.btt_r, layer.btt_l, layer.btt_s)
        reference = blocktt_reassociated(x, layer.btt_r, layer.btt_l, layer.btt_s)
        expected = torch.autograd.grad(reference, targets, dy)
        layer.forward_impl = "triton"
        actual = layer(x)
        gradients = torch.autograd.grad(actual, targets, dy)
        assert_relative(self, actual, reference, .008)
        for grad, ref in zip(gradients, expected):
            assert_relative(self, grad, ref, .015)

    def test_noncontiguous_parameters_and_state_dict(self):
        layer = BTTLayer(64, 64, "full", lr_act=False,
                         decomp_mode="output_one_block").to("cuda", torch.bfloat16)
        layer.btt_l = torch.nn.Parameter(layer.btt_l.transpose(1, 2).contiguous().transpose(1, 2))
        x = torch.randn(5, 64, device="cuda", dtype=torch.bfloat16)
        expected = layer(x)
        keys = set(layer.state_dict())
        layer.forward_impl = "triton"
        self.assertFalse(layer._supports_triton(x))
        torch.testing.assert_close(layer(x), expected, atol=0, rtol=0)
        self.assertEqual(set(layer.state_dict()), keys)


if __name__ == "__main__":
    unittest.main()
