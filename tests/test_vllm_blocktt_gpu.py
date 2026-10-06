"""Opt-in integration test: FURA_TEST_VLLM=1 python -m unittest discover -s tests.

Creates a tiny random Qwen3 locally; no downloads, datasets or model access needed.
"""

import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from fura.btt_layer import convert_linear_to_btt, configure_blocktt_trainability
from fura.vllm import create_blocktt_llm


@unittest.skipUnless(os.environ.get("FURA_TEST_VLLM") == "1" or __name__ == "__main__",
                     "opt-in vLLM GPU integration")
class VLLMIntegrationTests(unittest.TestCase):
    def test_graph_rollout_after_optimizer_update(self):
        os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        from transformers import Qwen3Config, Qwen3ForCausalLM
        torch.manual_seed(42)
        config = Qwen3Config(vocab_size=256, hidden_size=64, intermediate_size=128,
                             num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                             head_dim=32, max_position_embeddings=64, eos_token_id=255)
        source = Qwen3ForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).eval()
        with tempfile.TemporaryDirectory(prefix="fura-vllm-test-") as directory:
            source.save_pretrained(directory)
            convert_linear_to_btt(source, "full", decomp_mode="output_one_block",
                                  s_merged_to="keep_trainable", train_position="small")
            configure_blocktt_trainability(source, train_singular_values=True)
            llm = create_blocktt_llm(source, model=directory, dtype="bfloat16",
                                    skip_tokenizer_init=True, gpu_memory_utilization=0.05,
                                    max_model_len=64, max_num_batched_tokens=128, max_num_seqs=4,
                                    max_logprobs=256)
            from vllm import SamplingParams
            optimizer = torch.optim.SGD([p for p in source.parameters() if p.requires_grad], lr=0.5)
            prompt = [12, 23, 34, 45]
            old_probs = None
            ptrs = llm.apply_model(lambda m: [b.data_ptr() for t in m._fura_targets.values()
                                             for b in t.buffers()])[0]
            for iteration in range(2):
                if iteration:
                    tokens = torch.tensor([prompt + [56, 67, 78, 89]], device="cuda")
                    loss = source(tokens, labels=tokens).loss
                    loss.backward()
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    llm._fura_rollout.sync()
                output = llm.generate([{"prompt_token_ids": prompt}], SamplingParams(
                    temperature=0, max_tokens=4, ignore_eos=True, logprobs=256, detokenize=False,
                ), use_tqdm=False)[0].outputs[0]
                tokens = torch.tensor([prompt + list(output.token_ids[:-1])], device="cuda")
                with torch.no_grad():
                    expected = source(tokens).logits[0, len(prompt) - 1:].float().log_softmax(-1).cpu()
                actual = torch.tensor([[entry[i].logprob for i in range(256)] for entry in output.logprobs])
                torch.testing.assert_close(actual, expected, rtol=0, atol=0.035)
                if old_probs is not None:
                    self.assertGreater((actual[0] - old_probs).abs().max().item(), 0.035)
                old_probs = actual[0].clone()
            self.assertEqual(ptrs, llm.apply_model(lambda m: [b.data_ptr() for t in m._fura_targets.values()
                                                            for b in t.buffers()])[0])
            captured = llm.collective_rpc(lambda w: len(w.model_runner.model.concrete_cudagraph_entries))[0]
            self.assertGreater(captured, 0)


if __name__ == "__main__":
    unittest.main()
