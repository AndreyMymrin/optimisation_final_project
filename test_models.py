"""Exercise the actual main architecture classes without downloading checkpoints."""

import pytest
import torch
from transformers import AutoModelForCausalLM, Phi3Config, Qwen2Config

from run import score


@pytest.mark.parametrize("config", [Phi3Config, Qwen2Config])
def test_batched_logits(config):
    torch.manual_seed(42)
    cfg = config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        max_position_embeddings=64,
        original_max_position_embeddings=64,
    )
    model = AutoModelForCausalLM.from_config(cfg).eval()
    items = [(0, [1, 5, 7]), (1, [1, 6, 9, 10, 11])]
    letters = [4, 5, 6, 7]
    values, tops = score(model, items, letters, 0, "cpu")
    with torch.inference_mode():
        for i, ids in items:
            ref = model(torch.tensor([ids])).logits[0, -1]
            torch.testing.assert_close(torch.tensor(values[i]), ref[letters])
            assert tops[i] == int(ref.argmax())
