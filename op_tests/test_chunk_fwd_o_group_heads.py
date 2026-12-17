# SPDX-License-Identifier: MIT
"""Indexed varlen output must be independent of the CTA mapping."""

import pytest
import torch


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("index_type", [torch.int32, torch.int64])
def test_group_heads(monkeypatch, strided, index_type):
    if not torch.cuda.is_available() or not getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", ""
    ).startswith("gfx936"):
        pytest.skip("requires gfx936")
    from aiter.ops.fla import chunk_fwd_o_vllm_hip_blockdim64

    gen = torch.Generator(device="cuda").manual_seed(936)

    def make(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.05

    step = 2 if strided else 1
    cu = torch.tensor([0, 64, 65, 194], device="cuda", dtype=index_type)
    chunks = torch.tensor(
        [[0, 0], [1, 0], [2, 0], [2, 1], [2, 2]], device="cuda", dtype=index_type
    )
    q, k = make(2, 1, 194 * step, 16, 128)[:, :, ::step].unbind()
    v = make(1, 194 * step, 32, 128)[:, ::step]
    h = make(1, len(chunks), 32, 128, 128)
    g = make(1, 194, 32).float()

    def run():
        return chunk_fwd_o_vllm_hip_blockdim64(
            q=q, k=k, v=v, h=h, g=g, cu_seqlens=cu, chunk_indices=chunks
        )

    monkeypatch.delenv("AITER_GFX936_GDN_GROUP_HEADS", raising=False)
    reference = run()
    monkeypatch.setenv("AITER_GFX936_GDN_GROUP_HEADS", "1")
    actual = run()
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, reference)
