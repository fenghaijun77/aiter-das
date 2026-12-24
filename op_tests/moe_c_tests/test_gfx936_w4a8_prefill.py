# SPDX-License-Identifier: MIT
"""Check the complete Marlin expert path, including its token routing and sum."""

import importlib

import pytest
import torch


@pytest.fixture(scope="module")
def weights():
    if not torch.cuda.is_available():
        pytest.skip("requires gfx936")
    props = torch.cuda.get_device_properties(0)
    if getattr(props, "gcnArchName", "").split(":")[0] != "gfx936":
        pytest.skip("requires gfx936")
    torch.manual_seed(310)

    def pack(n, k):
        return (
            torch.randint(-128, 128, (256, n, k // 2), device="cuda", dtype=torch.int8),
            torch.rand((256, n, 1), device="cuda") * 0.001,
        )

    return pack(1024, 2048), pack(2048, 512)


def test_glu_registration():
    mod = importlib.import_module("aiter.fused_moe_c")
    with pytest.raises(TypeError):
        mod.register_w4a8_silu_quant(42)


@pytest.mark.parametrize("m,skew", [(64, 0), (8191, 1), (8192, 0), (16385, 2), (32768, 0), (32905, 3)])
@torch.inference_mode()
def test_gfx936_w4a8_prefill(weights, monkeypatch, m, skew):
    mod = importlib.import_module("aiter.fused_moe_c")
    (w1, s1), (w2, s2) = weights
    x = torch.randn(m, 2048, device="cuda", dtype=torch.bfloat16) * 0.05
    logits = torch.randn(m, 256, device="cuda")
    logits[:, :32] += skew
    values, ids = logits.topk(8)
    probs, ids = values.softmax(1), ids.int()

    def run():
        return mod.fused_experts_impl_marlin(
            x, w1, w2, probs, ids, 1, 1, 16,
            inplace=False, is_gated=True, use_int8_w4a8=True,
            w1_scale=s1, w2_scale=s2, global_num_experts=256,
        ).clone()

    # Exercise both the optional dispatch and per-chunk fallback. A small
    # final chunk must not reuse the previous chunk's quantized scratch.
    monkeypatch.setattr(mod, "_w4a8_silu_quant", None)
    monkeypatch.setenv("AITER_GFX936_W4A8_PREFILL", "0")
    reference = run()
    assert torch.isfinite(reference).all()
    calls = []

    def quantize(gate_up, scratch):
        calls.append(gate_up.shape[0])
        if gate_up.size(0) < 8192 * 8:
            return None
        mod.moe_c_silu_and_mul(scratch, gate_up)
        return mod.per_token_quant_int8(scratch)

    mod.register_w4a8_silu_quant(quantize)
    monkeypatch.setenv("AITER_GFX936_W4A8_PREFILL", "1")
    actual = run()
    assert calls == [8 * min(32768, m - i) for i in range(0, m, 32768)]
    assert torch.equal(reference.view(torch.int16), actual.view(torch.int16))
