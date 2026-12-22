"""Regression tests for B300 FlashSCA/SoftDelta BOS isolation and native causal reader NaN propagation."""

import math
import struct

import pytest
import torch

import xattn
import xattn_cuda


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")


def _make_bos_mask(batch: int, seg_splits: list[int], device: torch.device) -> torch.Tensor:
    length = sum(seg_splits)
    bos = torch.zeros((batch, length), dtype=torch.bool, device=device)
    pos = 0
    for s in seg_splits:
        bos[:, pos] = True
        pos += s
    return bos


def _make_segment_ids(batch: int, seg_splits: list[int], device: torch.device) -> torch.Tensor:
    length = sum(seg_splits)
    seg = torch.empty((batch, length), dtype=torch.int64, device=device)
    pos = 0
    for idx, s in enumerate(seg_splits):
        seg[:, pos : pos + s] = idx + 1
        pos += s
    return seg


def _bf16_bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint16)


@pytest.mark.parametrize(
    "hq,hkv,seg_splits,poison_mode",
    [
        # Odd GQA (G=3): 128-aligned BOS M-pair + H36 scale isolation
        (12, 4, [128, 128], "nan_1e30"),
        (18, 6, [128, 128], "nan_1e30"),
        (24, 8, [128, 128], "nan_1e30"),
        (12, 4, [128, 128], "1e30_only"),
        (12, 4, [128, 128], "v_inf"),
        # Even GQA (G=2) and G=1: 128-aligned BOS H36 scale isolation
        (8, 4, [128, 128], "nan_1e30"),
        (8, 4, [128, 128], "1e30_only"),
        (4, 4, [128, 128], "nan_1e30"),
        # Unaligned BOS within-tile 0.0 * NaN / 0.0 * Inf + per-local-segment H36 scale isolation
        (12, 4, [64, 96, 96], "nan_only"),
        (12, 4, [64, 96, 96], "nan_1e30"),
        (8, 4, [64, 96, 96], "nan_only"),
        (8, 4, [64, 96, 96], "1e30_only"),
        (12, 4, [37, 91, 128], "nan_1e30"),
    ],
)
def test_flash_sca_cross_bos_and_batch_isolation(hq, hkv, seg_splits, poison_mode):
    """Poisoning segment 0 with NaN/Inf/1e30 must leave clean segments bit-identical in fwd & bwd."""
    _require_cuda()
    device = torch.device("cuda")
    torch.manual_seed(1234)
    batch = 2
    length = sum(seg_splits)
    dim = 128
    chunk = 128
    clean_start = seg_splits[0]
    scale = 1.0 / math.sqrt(dim)

    q_clean = (torch.randn((batch, length, hq, dim), dtype=torch.bfloat16, device=device) * 0.5)
    k_clean = (torch.randn((batch, length, hkv, dim), dtype=torch.bfloat16, device=device) * 0.5)
    v_clean = (torch.randn((batch, length, hkv, dim), dtype=torch.bfloat16, device=device) * 0.5)
    dy_clean = (torch.randn((batch, length, hq, dim), dtype=torch.bfloat16, device=device) * 0.5)
    bos = _make_bos_mask(batch, seg_splits, device)

    def run_pair(q0, k0, v0, dy0):
        q = q0.detach().clone().requires_grad_(True)
        k = k0.detach().clone().requires_grad_(True)
        v = v0.detach().clone().requires_grad_(True)
        out = xattn.flash_sca(
            q, k, v,
            chunk_size=chunk,
            scale=scale,
            bos_mask=bos,
            deterministic=True,
        )
        out.backward(dy0)
        return out.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

    out_ref, dq_ref, dk_ref, dv_ref = run_pair(q_clean, k_clean, v_clean, dy_clean)

    q_p = q_clean.clone()
    k_p = k_clean.clone()
    v_p = v_clean.clone()
    dy_p = dy_clean.clone()
    if poison_mode == "nan_1e30":
        q_p[:, 0, :, 0] = float("nan")
        k_p[:, 0, :, 0] = float("nan")
        v_p[:, 0, :, 0] = float("nan")
        dy_p[:, 0, :, 0] = float("nan")
        k_p[:, 1:clean_start, :, :] = 1e30
        v_p[:, 1:clean_start, :, :] = 1e30
    elif poison_mode == "1e30_only":
        k_p[:, :clean_start, :, :] = 1e30
        v_p[:, :clean_start, :, :] = 1e30
    elif poison_mode == "nan_only":
        q_p[:, 0, :, 0] = float("nan")
        k_p[:, 0, :, 0] = float("nan")
        v_p[:, 0, :, 0] = float("nan")
        dy_p[:, 0, :, 0] = float("nan")
    elif poison_mode == "v_inf":
        v_p[:, 0, :, 0] = float("inf")
        v_p[:, 1, :, 1] = float("-inf")

    out_p, dq_p, dk_p, dv_p = run_pair(q_p, k_p, v_p, dy_p)

    # Clean segments [clean_start:] must have 0 NaNs and 0 bit mismatches vs clean twin.
    for name, actual, ref in [
        ("out", out_p[:, clean_start:], out_ref[:, clean_start:]),
        ("dq", dq_p[:, clean_start:], dq_ref[:, clean_start:]),
        ("dk", dk_p[:, clean_start:], dk_ref[:, clean_start:]),
        ("dv", dv_p[:, clean_start:], dv_ref[:, clean_start:]),
    ]:
        assert not torch.isnan(actual).any(), f"{name} leaked NaNs into clean segment"
        mismatches = int((_bf16_bits(actual) != _bf16_bits(ref)).sum().item())
        assert mismatches == 0, f"{name} had {mismatches} bit mismatches in clean segment"

    # Poisoned segment 0 must still propagate visible V NaN/Inf (no silent NaN laundering).
    if poison_mode in ("nan_1e30", "nan_only"):
        assert torch.isnan(out_p[:, :clean_start, :, 0]).all(), "Visible V NaN was swallowed in seg 0"
    elif poison_mode == "v_inf":
        assert torch.isinf(out_p[:, :clean_start, :, 0]).all(), "Visible V +Inf was swallowed in seg 0"


@pytest.mark.parametrize("dim,high_prec", [(64, 0), (128, 1), (256, 0)])
def test_flash_sca_pipe_and_leaf_unaligned_bos_v_nan(dim, high_prec):
    """Non-pair2 forward paths (PipeForwardKernel D=64/256 and ForwardKernel level=1) isolate V NaN."""
    _require_cuda()
    device = torch.device("cuda")
    torch.manual_seed(42)
    seg_splits = [64, 96, 96]
    length = sum(seg_splits)
    q = torch.randn((1, length, 8, dim), dtype=torch.bfloat16, device=device) * 0.5
    k = torch.randn((1, length, 4, dim), dtype=torch.bfloat16, device=device) * 0.5
    v = torch.randn((1, length, 4, dim), dtype=torch.bfloat16, device=device) * 0.5
    bos = _make_bos_mask(1, seg_splits, device)

    out_ref = xattn.flash_sca(q, k, v, chunk_size=128, bos_mask=bos, high_precision_level=high_prec)
    v_p = v.clone()
    v_p[0, 0, :, 0] = float("nan")
    v_p[0, 1, :, dim - 1] = float("inf")
    out_p = xattn.flash_sca(q, k, v_p, chunk_size=128, bos_mask=bos, high_precision_level=high_prec)

    assert not torch.isnan(out_p[:, 64:]).any()
    assert not torch.isinf(out_p[:, 64:]).any()
    assert torch.equal(_bf16_bits(out_p[:, 64:]), _bf16_bits(out_ref[:, 64:]))
    assert torch.isnan(out_p[:, :64, :, 0]).all()


@pytest.mark.parametrize("mode", ["sca", "causal"])
def test_softdelta_unaligned_bos_v_nan_isolation(mode):
    """SoftDelta SCA and Causal must not leak V NaNs across an unaligned BOS boundary."""
    _require_cuda()
    device = torch.device("cuda")
    torch.manual_seed(99)
    seg_splits = [64, 96, 96]
    length = sum(seg_splits)
    hq, hkv, dim = 12, 4, 128
    q = torch.randn((1, length, hq, dim), dtype=torch.bfloat16, device=device) * 0.5
    k = torch.randn((1, length, hkv, dim), dtype=torch.bfloat16, device=device) * 0.5
    v = torch.randn((1, length, hkv, dim), dtype=torch.bfloat16, device=device) * 0.5
    g = torch.randn((1, length, hq), dtype=torch.bfloat16, device=device) * 0.2
    bos = _make_bos_mask(1, seg_splits, device)

    def run_sd(v_in):
        if mode == "sca":
            return xattn.sliding_chunk_softdelta_attention(
                q, k, None, v_in, g, chunk_size=128, bos_mask=bos, deterministic=True
            )
        return xattn.softdelta_attention(q, k, None, v_in, g, bos_mask=bos, deterministic=True)

    out_ref = run_sd(v)
    v_p = v.clone()
    v_p[0, 0, :, 0] = float("nan")
    out_p = run_sd(v_p)

    assert not torch.isnan(out_p[:, 64:]).any(), f"softdelta_{mode} leaked NaNs across unaligned BOS"
    assert torch.equal(_bf16_bits(out_p[:, 64:]), _bf16_bits(out_ref[:, 64:]))
    assert torch.isnan(out_p[:, :64, :, 0]).all()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("regime", ["all_nan", "single_qnan", "neg_qnan", "snan", "inf_pos_neg", "v_nan"])
def test_native_causal_reader_nan_propagation(dtype, regime):
    """Native causal reader must never silently launder NaN/Inf scores or values into zeros."""
    _require_cuda()
    device = torch.device("cuda")
    torch.manual_seed(7)
    batch, length, hq, hkv, dim = 1, 64, 4, 2, 64
    scale = 1.0 / math.sqrt(dim)

    q = torch.randn((batch, length, hq, dim), dtype=dtype, device=device) * 0.5
    k = torch.randn((batch, length, hkv, dim), dtype=dtype, device=device) * 0.5
    v = torch.randn((batch, length, hkv, dim), dtype=dtype, device=device) * 0.5
    dy = torch.randn((batch, length, hq, dim), dtype=dtype, device=device) * 0.5
    seg = _make_segment_ids(batch, [32, 32], device)

    def _make_special(bits_f32: int) -> float:
        return struct.unpack("<f", struct.pack("<I", bits_f32))[0]

    if regime == "all_nan":
        q.fill_(float("nan"))
        k.fill_(float("nan"))
        v.fill_(float("nan"))
    elif regime == "single_qnan":
        q[:, 0, :, 0] = float("nan")
    elif regime == "neg_qnan":
        q[:, 0, :, 0] = _make_special(0xFFC00001)
    elif regime == "snan":
        if dtype == torch.bfloat16:
            q.view(torch.uint16)[:, 0, :, 0] = 0x7F81
        else:
            q.view(torch.uint16)[:, 0, :, 0] = 0x7C01
    elif regime == "inf_pos_neg":
        q[:, 0, :, 0] = float("inf")
        k[:, 0, :, 0] = float("inf")
        q[:, 0, :, 1] = float("-inf")
        k[:, 0, :, 1] = float("inf")
    elif regime == "v_nan":
        v[:, 0, :, 0] = float("nan")

    out, lse = xattn_cuda.ops._native_attention_fwd(
        q, k, v, scale, None, None, seg, seg, False, 0, None
    )
    dq, dk, dv, _, _ = xattn_cuda.ops._native_attention_bwd(
        dy, q, k, v, out, lse, scale, None, None, seg, seg, False, 0, True
    )

    if regime == "all_nan":
        assert torch.isnan(out).all()
        assert torch.isnan(lse).all()
        assert torch.isnan(dq).all()
        assert torch.isnan(dk).all()
        assert torch.isnan(dv).all()
    elif regime == "v_nan":
        # Segment 0 sees V[:, 0, :, 0] = NaN; segment 1 must stay clean.
        assert torch.isnan(out[:, :32, :, 0]).all()
        assert not torch.isnan(out[:, 32:]).any()
        assert torch.isnan(dq[:, :32]).any()
        assert not torch.isnan(dq[:, 32:]).any()
        assert not torch.isnan(dk[:, 32:]).any()
        assert not torch.isnan(dv[:, 32:]).any()
    else:
        # Row 0 of segment 0 has non-finite score -> out[:, 0], lse[:, :, 0], dq[:, 0], dk[:, 0], dv[:, 0] must be NaN.
        assert torch.isnan(out[:, 0]).all(), f"fwd output laundered NaN in regime {regime}"
        assert torch.isnan(lse[:, :, 0]).all(), f"fwd lse laundered NaN in regime {regime}"
        assert torch.isnan(dq[:, 0]).all(), f"bwd dq laundered NaN in regime {regime}"
        assert torch.isnan(dk[:, 0]).all(), f"bwd dk laundered NaN in regime {regime}"
        assert torch.isnan(dv[:, 0]).all(), f"bwd dv laundered NaN in regime {regime}"
        # Segment 1 must remain completely clean.
        assert not torch.isnan(out[:, 32:]).any()
        assert not torch.isnan(dq[:, 32:]).any()
        assert not torch.isnan(dk[:, 32:]).any()
        assert not torch.isnan(dv[:, 32:]).any()


def test_native_causal_reader_strict_past_empty_row_and_healthy_parity():
    """Verify empty row (strict_past row 0) stays exact 0/-inf and healthy outputs match FP64."""
    _require_cuda()
    device = torch.device("cuda")
    torch.manual_seed(11)
    batch, length, hq, hkv, dim = 2, 48, 6, 2, 64
    scale = 1.0 / math.sqrt(dim)

    q = torch.randn((batch, length, hq, dim), dtype=torch.bfloat16, device=device) * 0.5
    k = torch.randn((batch, length, hkv, dim), dtype=torch.bfloat16, device=device) * 0.5
    v = torch.randn((batch, length, hkv, dim), dtype=torch.bfloat16, device=device) * 0.5
    dy = torch.randn((batch, length, hq, dim), dtype=torch.bfloat16, device=device) * 0.5
    seg = _make_segment_ids(batch, [24, 24], device)

    # strict_past=True: first row of each segment (0 and 24) has 0 admitted keys -> out=0, lse=-inf.
    out_s, lse_s = xattn_cuda.ops._native_attention_fwd(
        q, k, v, scale, None, None, seg, seg, True, 0, None
    )
    assert (out_s[:, 0] == 0).all() and (out_s[:, 24] == 0).all()
    assert torch.isneginf(lse_s[:, :, 0]).all() and torch.isneginf(lse_s[:, :, 24]).all()
    assert torch.isfinite(out_s).all()

    # Healthy inclusive fwd+bwd parity against FP64 reference.
    out, lse = xattn_cuda.ops._native_attention_fwd(
        q, k, v, scale, None, None, seg, seg, False, 0, None
    )
    dq, dk, dv, _, _ = xattn_cuda.ops._native_attention_bwd(
        dy, q, k, v, out, lse, scale, None, None, seg, seg, False, 0, True
    )

    qf = q.double().detach().requires_grad_(True)
    kf = k.double().detach().requires_grad_(True)
    vf = v.double().detach().requires_grad_(True)
    kr = kf.repeat_interleave(hq // hkv, dim=2)
    vr = vf.repeat_interleave(hq // hkv, dim=2)
    pos = torch.arange(length, device=device)
    allowed = (pos[None, :] <= pos[:, None])[None] & (seg[:, :, None] == seg[:, None, :])
    scores = torch.einsum("bqhd,bkhd->bhqk", qf, kr) * scale
    scores = scores.masked_fill(~allowed[:, None], -torch.inf)
    probs = scores.softmax(-1)
    out_ref = torch.einsum("bhqk,bkhd->bqhd", probs, vr)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (qf, kf, vf), dy.double())

    torch.testing.assert_close(out.float(), out_ref.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(dq.float(), dq_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dk.float(), dk_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dv.float(), dv_ref.float(), atol=2e-2, rtol=2e-2)
