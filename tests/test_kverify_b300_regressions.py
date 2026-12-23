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
        assert torch.isposinf(out_p[:, :clean_start, :, 0]).all(), "Visible V +Inf was swallowed in seg 0"
        assert torch.isneginf(out_p[:, 1:clean_start, :, 1]).all(), "Visible V -Inf was swallowed in seg 0"


def test_flash_sca_single_batch_isolation():
    """Poisoning batch 0 alone must leave ALL of batch 1 bit-identical in fwd & bwd."""
    _require_cuda()
    device = torch.device("cuda")
    torch.manual_seed(2026)
    batch, length, hq, hkv, dim = 2, 256, 12, 4, 128
    scale = 1.0 / math.sqrt(dim)
    bos = _make_bos_mask(batch, [128, 128], device)

    q_c = torch.randn((batch, length, hq, dim), dtype=torch.bfloat16, device=device) * 0.5
    k_c = torch.randn((batch, length, hkv, dim), dtype=torch.bfloat16, device=device) * 0.5
    v_c = torch.randn((batch, length, hkv, dim), dtype=torch.bfloat16, device=device) * 0.5
    dy_c = torch.randn((batch, length, hq, dim), dtype=torch.bfloat16, device=device) * 0.5

    def run(q0, k0, v0, dy0):
        q = q0.detach().clone().requires_grad_(True)
        k = k0.detach().clone().requires_grad_(True)
        v = v0.detach().clone().requires_grad_(True)
        out = xattn.flash_sca(q, k, v, chunk_size=128, scale=scale, bos_mask=bos, deterministic=True)
        out.backward(dy0)
        return out.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

    out_ref, dq_ref, dk_ref, dv_ref = run(q_c, k_c, v_c, dy_c)

    q_p, k_p, v_p, dy_p = q_c.clone(), k_c.clone(), v_c.clone(), dy_c.clone()
    q_p[0, 0, :, 0] = float("nan")
    k_p[0, 0, :, 0] = float("nan")
    v_p[0, 0, :, 0] = float("nan")
    dy_p[0, 0, :, 0] = float("nan")
    k_p[0, 1:128, :, :] = 1e30
    v_p[0, 1:128, :, :] = 1e30

    out_p, dq_p, dk_p, dv_p = run(q_p, k_p, v_p, dy_p)
    for name, actual, ref in [
        ("out", out_p[1], out_ref[1]),
        ("dq", dq_p[1], dq_ref[1]),
        ("dk", dk_p[1], dk_ref[1]),
        ("dv", dv_p[1], dv_ref[1]),
    ]:
        assert not torch.isnan(actual).any(), f"{name} leaked NaNs from batch 0 into batch 1"
        assert torch.equal(_bf16_bits(actual), _bf16_bits(ref)), f"{name} changed bits in batch 1"


@pytest.mark.parametrize(
    "hq,hkv,dim,high_prec,env_override",
    [
        (12, 4, 128, 0, {}),
        (4, 4, 128, 0, {}),
        (8, 4, 64, 0, {}),
        (8, 4, 128, 1, {}),
        (8, 4, 128, 0, {"XATTN_SCA_UMMA_FWD": "1"}),
    ],
)
def test_flash_sca_alpha_zero_preserves_nonfinite_v(
    monkeypatch, hq, hkv, dim, high_prec, env_override
):
    """A large score jump (alpha == 0) must never erase an already-admitted +Inf or NaN V."""
    _require_cuda()
    for k_env, v_env in env_override.items():
        monkeypatch.setenv(k_env, v_env)
    device = torch.device("cuda")
    length = 128
    # Descending tile walks (Pair2/Persistent/Pipe) visit tile 1 [64..127] first, then tile 0 [0..63].
    # Ascending tile walks (Leaf/Generic) visit tile 0 [0..63] first, then tile 1 [64..127].
    # Test BOTH directions so every walk hits (tile with non-finite V, low score) -> (tile with huge score jump).
    for high_on_second in (True, False):
        q = torch.zeros((1, length, hq, dim), dtype=torch.bfloat16, device=device)
        k = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
        v = torch.ones((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
        q[:, :, :, 0] = 1.0
        if high_on_second:
            # Tile 0 has score 0 and V=+Inf/NaN; tile 1 has score +200 and finite V.
            k[:, 64:, :, 0] = 200.0
            v[:, 0, :, 0] = float("inf")
            v[:, 1, :, 1] = float("nan")
        else:
            # Tile 1 has score 0 and V=+Inf/NaN; tile 0 has score +200 and finite V.
            k[:, :64, :, 0] = 200.0
            v[:, 64, :, 0] = float("inf")
            v[:, 65, :, 1] = float("nan")
        bos = _make_bos_mask(1, [length], device)
        out = xattn.flash_sca(
            q, k, v, chunk_size=128, scale=1.0, bos_mask=bos, high_precision_level=high_prec
        )
        # Query row 127 sees all 128 keys -> both walk directions evaluate (+Inf)*0 = NaN in col 0 and NaN in col 1.
        assert torch.isnan(out[0, 127, :, 0]).all(), (
            f"Admitted +Inf V did not produce NaN on alpha==0/P==0 (high_on_second={high_on_second})"
        )
        assert torch.isnan(out[0, 127, :, 1]).all(), (
            f"Admitted NaN V erased on alpha==0 (high_on_second={high_on_second})"
        )


@pytest.mark.parametrize(
    "hq,hkv,dim,high_prec,env_override",
    [
        (12, 4, 128, 0, {}),
        (4, 4, 128, 0, {}),
        (8, 4, 64, 0, {}),
        (8, 4, 128, 0, {"XATTN_SCA_UMMA_FWD": "0"}),
        (8, 4, 128, 1, {}),
        (8, 4, 128, 0, {"XATTN_SCA_UMMA_FWD": "1"}),
    ],
)
def test_flash_sca_finite_pv_overflow_then_alpha_zero_recovers(
    monkeypatch, hq, hkv, dim, high_prec, env_override
):
    """Overflow of purely finite PV terms (2^127 + 2^127) before a score jump (alpha == 0) must not produce NaN."""
    _require_cuda()
    for k_env, v_env in env_override.items():
        monkeypatch.setenv(k_env, v_env)
    device = torch.device("cuda")
    length = 128
    for high_on_second in (True, False):
        q = torch.zeros((1, length, hq, dim), dtype=torch.bfloat16, device=device)
        k = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
        v = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
        q[:, :, :, 0] = 1.0
        if high_on_second:
            k[:, 64:, :, 0] = 200.0
            v[:, 0, :, 0] = 2.0**127
            v[:, 1, :, 0] = 2.0**127
            v[:, 64:, :, 0] = 1.0
        else:
            k[:, :64, :, 0] = 200.0
            v[:, 64, :, 0] = 2.0**127
            v[:, 65, :, 0] = 2.0**127
            v[:, :64, :, 0] = 1.0
        bos = _make_bos_mask(1, [length], device)
        out = xattn.flash_sca(
            q, k, v, chunk_size=128, scale=1.0, bos_mask=bos, high_precision_level=high_prec
        )
        torch.testing.assert_close(
            out[0, 127, :, 0].float(),
            torch.ones(hq, device=device),
            atol=1e-2,
            rtol=1e-2,
            msg=f"Finite PV overflow turned into NaN on alpha==0 (high_on_second={high_on_second})",
        )

    # Also test finite PV overflow surviving a positive correction (exp(-1)):
    # 64 (or 128) scores of 0 followed by score 1, all V = 2^127 -> exact output is 2^127.
    q_pos = torch.zeros((1, length, hq, dim), dtype=torch.bfloat16, device=device)
    k_pos = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
    v_pos = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
    q_pos[:, :, :, 0] = 1.0
    k_pos[:, length - 1, :, 0] = 1.0
    v_pos[:, :, :, 0] = 2.0**127
    bos_pos = _make_bos_mask(1, [length], device)
    out_pos = xattn.flash_sca(
        q_pos, k_pos, v_pos, chunk_size=128, scale=1.0, bos_mask=bos_pos, high_precision_level=high_prec
    )
    assert torch.isfinite(out_pos[0, length - 1, :, 0]).all(), (
        "Finite PV overflow with positive correction stayed Inf"
    )
    torch.testing.assert_close(
        out_pos[0, length - 1, :, 0].float(),
        torch.full((hq,), 2.0**127, device=device),
        atol=0.0,
        rtol=2e-2,
    )


@pytest.mark.parametrize("high_prec", [0, 1])
def test_flash_sca_generic_first_vis_and_score_diff_overflow(monkeypatch, high_prec):
    """Generic forward must preserve earlier admitted 0*Inf=NaN across first_vis and handle finite score-diff overflow."""
    _require_cuda()
    monkeypatch.setenv("XATTN_SCA_UMMA_FWD", "0")
    device = torch.device("cuda")
    length, hq, hkv, dim = 65, 4, 2, 64

    # 1. Tile 0 has scores [-Inf]*64 and V[0,0]=+Inf (admitted 0*Inf=NaN, row_max stays -Inf);
    #    Tile 1 has score 0 and V[64,0]=1 -> first_vis must NOT erase tile 0's NaN!
    q = torch.zeros((1, length, hq, dim), dtype=torch.bfloat16, device=device)
    k = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
    v = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
    q[:, :, :, 0] = 1.0
    k[:, :64, :, 0] = float("-inf")
    v[:, 0, :, 0] = float("inf")
    v[:, 64, :, 0] = 1.0
    out = xattn.flash_sca(q, k, v, chunk_size=128, scale=1.0, high_precision_level=high_prec)
    assert torch.isnan(out[0, 64, :, 0]).all(), "Generic first_vis erased earlier admitted 0*Inf NaN"

    # 2. Finite BF16 score-difference overflow: [-2^127]*64 then +2^127 at scale=1e-100 and 2^-126.
    k2 = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
    v2 = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
    k2[:, :64, :, 0] = -(2.0**127)
    k2[:, 64, :, 0] = 2.0**127
    v2[:, :64, :, 0] = 1.0
    out_tiny = xattn.flash_sca(q, k2, v2, chunk_size=128, scale=1e-100, high_precision_level=high_prec)
    assert torch.isfinite(out_tiny[0, 64, :, 0]).all()
    torch.testing.assert_close(
        out_tiny[0, 64, :, 0].float(),
        torch.full((hq,), 64.0 / 65.0, device=device),
        atol=2e-2,
        rtol=2e-2,
    )
    out_sub = xattn.flash_sca(q, k2, v2, chunk_size=128, scale=2.0**-126, high_precision_level=high_prec)
    assert torch.isfinite(out_sub[0, 64, :, 0]).all()
    expected_sub = 64.0 / (64.0 + math.exp(4.0))
    torch.testing.assert_close(
        out_sub[0, 64, :, 0].float(),
        torch.full((hq,), expected_sub, device=device),
        atol=2e-2,
        rtol=2e-2,
    )

    # 3. Single admitted key with large negative score (-3 * 2^31) and scale=1 must keep unit weight
    #    (not lose its sole key to m_use * log2(e) rounding cancellation).
    q3 = torch.zeros((1, 1, hq, dim), dtype=torch.bfloat16, device=device)
    k3 = torch.zeros((1, 1, hkv, dim), dtype=torch.bfloat16, device=device)
    v3 = torch.zeros((1, 1, hkv, dim), dtype=torch.bfloat16, device=device)
    q3[:, :, :, 0] = 1.0
    k3[:, :, :, 0] = -3.0 * (2.0**31)
    v3[:, :, :, 0] = 1.0
    out3, lse3 = xattn.flash_sca_fwd(q3, k3, v3, 128, 1.0, high_precision_level=high_prec)
    torch.testing.assert_close(
        out3[0, 0, :, 0].float(),
        torch.ones(hq, device=device),
        atol=1e-3,
        rtol=1e-3,
    )
    torch.testing.assert_close(
        lse3[0, :, 0].float(),
        torch.full((hq,), -3.0 * (2.0**31), device=device),
        atol=0.0,
        rtol=1e-5,
    )

    # 4. Finite PV overflow surviving positive correction exp(-1) on L=65 generic row 64:
    #    64 scores of 0 then score 1, all V = 2^127 -> exact output 2^127.
    k4 = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
    v4 = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
    k4[:, 64, :, 0] = 1.0
    v4[:, :, :, 0] = 2.0**127
    out4 = xattn.flash_sca(q, k4, v4, chunk_size=128, scale=1.0, high_precision_level=high_prec)
    assert torch.isfinite(out4[0, 64, :, 0]).all()
    torch.testing.assert_close(
        out4[0, 64, :, 0].float(),
        torch.full((hq,), 2.0**127, device=device),
        atol=0.0,
        rtol=2e-2,
    )

    # 5. Finite PV overflow cleared by FTZ ex2(-128)==0 (scale=ln(2), score 0*64 then 128, V=2^127 then 0)
    #    must replay in FP64 -> 64*2^127/(64+2^128) = 32 (not 0).
    k5 = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
    v5 = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
    k5[:, 64, :, 0] = 128.0
    v5[:, :64, :, 0] = 2.0**127
    out5 = xattn.flash_sca(q, k5, v5, chunk_size=128, scale=math.log(2.0), high_precision_level=high_prec)
    torch.testing.assert_close(
        out5[0, 64, :, 0].float(),
        torch.full((hq,), 32.0, device=device),
        atol=0.5,
        rtol=2e-2,
    )

    # 6. Finite PV overflow prefix followed by admitted V=-Inf at score 1 (scale=1) must return -Inf (not NaN).
    k6 = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
    v6 = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
    k6[:, 64, :, 0] = 1.0
    v6[:, :64, :, 0] = 2.0**127
    v6[:, 64, :, 0] = float("-inf")
    out6 = xattn.flash_sca(q, k6, v6, chunk_size=128, scale=1.0, high_precision_level=high_prec)
    assert (out6[0, 64, :, 0] == float("-inf")).all(), f"Expected -Inf, got {out6[0, 64, :, 0]}"

    # 7. FP64 replay must preserve FP32 dot == -Inf exclusion at tiny scale (2^-160):
    #    Q=2^100*e0, K=[0, 0, -2^100*e0], V=[2^127, 2^127, 0] -> exact output 2^127 (not 2/3 * 2^127).
    q7 = torch.zeros((1, 3, hq, dim), dtype=torch.bfloat16, device=device)
    k7 = torch.zeros((1, 3, hkv, dim), dtype=torch.bfloat16, device=device)
    v7 = torch.zeros((1, 3, hkv, dim), dtype=torch.bfloat16, device=device)
    q7[:, :, :, 0] = 2.0**100
    k7[:, 2, :, 0] = -(2.0**100)
    v7[:, :2, :, 0] = 2.0**127
    out7 = xattn.flash_sca(q7, k7, v7, chunk_size=128, scale=2.0**-160, high_precision_level=high_prec)
    torch.testing.assert_close(
        out7[0, 2, :, 0].float(),
        torch.full((hq,), 2.0**127, device=device),
        atol=0.0,
        rtol=2e-2,
    )

    # 8. Huge finite scale (3*2^126) whose scale_log2 overflows FP32 to +Inf must keep unit weight
    #    on sole key AND accurate softmax weights for subnormal score differences ([0, -2^-126]).
    q8 = torch.zeros((1, 2, hq, dim), dtype=torch.bfloat16, device=device)
    k8 = torch.zeros((1, 2, hkv, dim), dtype=torch.bfloat16, device=device)
    v8 = torch.zeros((1, 2, hkv, dim), dtype=torch.bfloat16, device=device)
    q8[:, :, :, 0] = 1.0
    k8[:, 0, :, 0] = 0.0
    k8[:, 1, :, 0] = -(2.0**-126)
    v8[:, 0, :, 0] = 0.0
    v8[:, 1, :, 0] = 1.0
    out8 = xattn.flash_sca(q8, k8, v8, chunk_size=128, scale=3.0 * (2.0**126), high_precision_level=high_prec)
    torch.testing.assert_close(
        out8[0, 0, :, 0].float(),
        torch.zeros(hq, device=device),
        atol=1e-3,
        rtol=1e-3,
    )
    torch.testing.assert_close(
        out8[0, 1, :, 0].float(),
        torch.full((hq,), 1.0 / (1.0 + math.exp(3.0)), device=device),
        atol=2e-3,
        rtol=2e-2,
    )
    q8s = torch.zeros((1, 1, hq, dim), dtype=torch.bfloat16, device=device)
    k8s = torch.zeros((1, 1, hkv, dim), dtype=torch.bfloat16, device=device)
    v8s = torch.zeros((1, 1, hkv, dim), dtype=torch.bfloat16, device=device)
    q8s[:, :, :, 0] = 1.0
    k8s[:, :, :, 0] = 1.0
    v8s[:, :, :, 0] = 1.0
    out8s = xattn.flash_sca(q8s, k8s, v8s, chunk_size=128, scale=3.0 * (2.0**126), high_precision_level=high_prec)
    torch.testing.assert_close(
        out8s[0, 0, :, 0].float(),
        torch.ones(hq, device=device),
        atol=1e-3,
        rtol=1e-3,
    )

    # 9. FP16 constant V=65504 row with 1 score 0 and 63 scores -1.25 must not overflow FP16 store to +Inf.
    q9 = torch.zeros((1, 64, hq, dim), dtype=torch.float16, device=device)
    k9 = torch.zeros((1, 64, hkv, dim), dtype=torch.float16, device=device)
    v9 = torch.zeros((1, 64, hkv, dim), dtype=torch.float16, device=device)
    q9[:, :, :, 0] = 1.0
    k9[:, 1:, :, 0] = -1.25
    v9[:, :, :, 0] = 65504.0
    out9 = xattn.flash_sca(q9, k9, v9, chunk_size=128, scale=1.0, high_precision_level=high_prec)
    assert torch.isfinite(out9[0, 63, :, 0]).all(), f"FP16 store overflowed: {out9[0, 63, :, 0]}"
    torch.testing.assert_close(
        out9[0, 63, :, 0].float(),
        torch.full((hq,), 65504.0, device=device),
        atol=64.0,
        rtol=1e-3,
    )

    # 10. Same-tile sanitation of V[0]=-Inf with V[16]=V[32]=2^127 must return -Inf (not NaN).
    q10 = torch.zeros((1, 33, hq, dim), dtype=torch.bfloat16, device=device)
    k10 = torch.zeros((1, 33, hkv, dim), dtype=torch.bfloat16, device=device)
    v10 = torch.zeros((1, 33, hkv, dim), dtype=torch.bfloat16, device=device)
    v10[:, 0, :, 0] = float("-inf")
    v10[:, 16, :, 0] = 2.0**127
    v10[:, 32, :, 0] = 2.0**127
    out10 = xattn.flash_sca(q10, k10, v10, chunk_size=128, scale=1.0, high_precision_level=high_prec)
    assert (out10[0, 32, :, 0] == float("-inf")).all(), f"Expected -Inf, got {out10[0, 32, :, 0]}"

    # 11. Sticky replay must preserve required 0 * Inf = NaN when key 64 has V=+Inf and score=-200 or -Inf.
    for tail_score in (-200.0, float("-inf")):
        k11 = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
        v11 = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
        k11[:, 64, :, 0] = tail_score
        v11[:, :64, :, 0] = 2.0**127
        v11[:, 64, :, 0] = float("inf")
        out11 = xattn.flash_sca(q, k11, v11, chunk_size=128, scale=1.0, high_precision_level=high_prec)
        assert torch.isnan(out11[0, 64, :, 0]).all(), (
            f"Replay overwrote required 0*Inf=NaN for tail_score={tail_score}: {out11[0, 64, :, 0]}"
        )

    # 12. Full-tile V=+Inf followed by positive-correction higher-score tiles must stay +Inf (not NaN):
    #     both FP16 cross-tile (score 0 -> 50) and BF16 3-tile (score 0 -> 50 -> 100).
    q12f = torch.zeros((1, 65, hq, dim), dtype=torch.float16, device=device)
    k12f = torch.zeros((1, 65, hkv, dim), dtype=torch.float16, device=device)
    v12f = torch.zeros((1, 65, hkv, dim), dtype=torch.float16, device=device)
    q12f[:, :, :, 0] = 1.0
    k12f[:, 64, :, 0] = 50.0
    v12f[:, 0, :, 0] = float("inf")
    v12f[:, 64, :, 0] = 1.0
    out12f = xattn.flash_sca(q12f, k12f, v12f, chunk_size=128, scale=1.0, high_precision_level=high_prec)
    assert (out12f[0, 64, :, 0] == float("inf")).all(), (
        f"FP16 full-tile V=+Inf + score=50 lost +Inf: {out12f[0, 64, :, 0]}"
    )

    q12b = torch.zeros((1, 129, hq, dim), dtype=torch.bfloat16, device=device)
    k12b = torch.zeros((1, 129, hkv, dim), dtype=torch.bfloat16, device=device)
    v12b = torch.zeros((1, 129, hkv, dim), dtype=torch.bfloat16, device=device)
    q12b[:, :, :, 0] = 1.0
    k12b[:, 64, :, 0] = 50.0
    k12b[:, 128, :, 0] = 100.0
    v12b[:, 0, :, 0] = float("inf")
    v12b[:, 1:63, :, 0] = 2.0**127
    out12b = xattn.flash_sca(q12b, k12b, v12b, chunk_size=256, scale=1.0, high_precision_level=high_prec)
    assert (out12b[0, 128, :, 0] == float("inf")).all(), (
        f"BF16 3-tile V=+Inf + score 0->50->100 lost +Inf: {out12b[0, 128, :, 0]}"
    )


def test_flash_sca_generic_bwd_inf_lse_zero_probability(monkeypatch):
    """Generic backward must force P=0 on +-Inf LSE even when score=-Inf and scale=1e-100 (scale_log2==0)."""
    _require_cuda()
    monkeypatch.setenv("XATTN_SCA_UMMA_FWD", "0")
    monkeypatch.setenv("XATTN_SCA_BWD_ARM", "generic")
    device = torch.device("cuda")
    for dim in (64, 128, 256):
        q = torch.zeros((1, 1, 4, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        k = torch.zeros((1, 1, 2, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        v = torch.ones((1, 1, 2, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        dy = torch.ones((1, 1, 4, dim), dtype=torch.bfloat16, device=device)
        with torch.no_grad():
            q[:, :, :, 0] = 1.0
            k[:, :, :, 0] = float("-inf")
        out = xattn.flash_sca(q, k, v, chunk_size=128, scale=1e-100, deterministic=True)
        out.backward(dy)
        assert not torch.isnan(v.grad).any(), f"dim={dim}: generic bwd turned -Inf LSE into NaN dV"
        assert (v.grad == 0).all(), f"dim={dim}: expected exact zero dV for -Inf LSE"

        # 2. Large finite natural LSE (3*2^126) whose base-2 conversion overflows FP32 to +Inf
        #    must NOT trigger the infinity sentinel: sole key must receive P=1 and dV=2 (G=2 heads).
        qf = torch.zeros((1, 1, 4, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        kf = torch.zeros((1, 1, 2, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        vf = torch.ones((1, 1, 2, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        with torch.no_grad():
            qf[:, :, :, 0] = 1.0
            kf[:, :, :, 0] = 3.0 * (2.0**126)
        out_f = xattn.flash_sca(qf, kf, vf, chunk_size=128, scale=1.0, deterministic=True)
        out_f.backward(dy)
        torch.testing.assert_close(
            vf.grad.float(),
            torch.full_like(vf, 2.0).float(),
            atol=1e-2,
            rtol=1e-2,
            msg=f"dim={dim}: finite natural LSE 3*2^126 falsely triggered Inf sentinel",
        )

        # 3. Mixed finite/-Inf row at tiny scale (1e-100 -> scale_log2=0): causal row 1 sees
        #    [0, -Inf] so key 1 has P=0 and must NOT produce NaN dV via fmaf(-Inf, 0, 0).
        qm = torch.zeros((1, 2, 4, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        km = torch.zeros((1, 2, 2, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        vm = torch.ones((1, 2, 2, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        dym = torch.ones((1, 2, 4, dim), dtype=torch.bfloat16, device=device)
        with torch.no_grad():
            qm[:, :, :, 0] = 1.0
            km[:, 1, :, 0] = float("-inf")
        out_m = xattn.flash_sca(qm, km, vm, chunk_size=128, scale=1e-100, deterministic=True)
        out_m.backward(dym)
        assert torch.isfinite(vm.grad).all(), f"dim={dim}: mixed finite/-Inf row at scale=1e-100 produced NaN dV"
        torch.testing.assert_close(
            vm.grad[0, 1].float(),
            torch.zeros((2, dim), device=device),
            atol=0.0,
            rtol=0.0,
            msg=f"dim={dim}: key 1 with score -Inf must have exact zero dV",
        )

        # 4. Large sole key with scale=ln(2) (score=17*2^28) must not suffer FMA residual cancellation
        #    between score*scale and rounded saved LSE: P=1, dV=2 (G=2 heads).
        ql = torch.zeros((1, 1, 4, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        kl = torch.zeros((1, 1, 2, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        vl = torch.ones((1, 1, 2, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        with torch.no_grad():
            ql[:, :, :, 0] = 1.0
            kl[:, :, :, 0] = 17.0 * (2.0**28)
        out_l = xattn.flash_sca(ql, kl, vl, chunk_size=128, scale=math.log(2.0), deterministic=True)
        out_l.backward(dy)
        torch.testing.assert_close(
            vl.grad.float(),
            torch.full_like(vl, 2.0).float(),
            atol=1e-2,
            rtol=1e-2,
            msg=f"dim={dim}: BwdProb FMA residual discarded sole key at score=17*2^28, scale=ln(2)",
        )

        # 5. Tied large BF16 scores S=5*2^23 at scale=1 must keep 0.5 weight per key on row 1
        #    (not double gradients to [1, 1]).
        qt = torch.zeros((1, 2, 1, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        kt = torch.zeros((1, 2, 1, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        vt = torch.ones((1, 2, 1, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        dyt = torch.zeros((1, 2, 1, dim), dtype=torch.bfloat16, device=device)
        dyt[:, 1] = 1.0
        with torch.no_grad():
            qt[:, :, :, 0] = 1.0
            kt[:, :, :, 0] = 5.0 * (2.0**23)
        out_t = xattn.flash_sca(qt, kt, vt, chunk_size=128, scale=1.0, deterministic=True)
        out_t.backward(dyt)
        torch.testing.assert_close(
            vt.grad.float(),
            torch.full_like(vt, 0.5).float(),
            atol=1e-2,
            rtol=1e-2,
            msg=f"dim={dim}: tied S=5*2^23 row doubled dV gradients",
        )


def test_flash_sca_umma_baseline_parity_and_r128_bwd_edges(monkeypatch):
    """UMMA persistent/pair2 full tiles must preserve baseline FMA discrimination (M+4 vs M+6),
    recover FTZ-cleared finite PV overflow (score=128, V=2^127, scale=ln(2) -> 32), match
    persistent forward LSE in backward (score=2^32, scale=0.9 -> dV=1), and handle finite 3*2^126
    LSE and mixed [0, -Inf] at scale=1e-100 in R128 backward."""
    _require_cuda()
    device = torch.device("cuda")

    # 1. Persistent (G=1) full-tile FMA preserves 8:1 weight ratio between M+4 and M+6 (M=3*2^23).
    M = 3.0 * (2.0**23)
    q = torch.zeros((1, 128, 4, 128), dtype=torch.bfloat16, device=device)
    k = torch.zeros((1, 128, 4, 128), dtype=torch.bfloat16, device=device)
    v = torch.zeros((1, 128, 4, 128), dtype=torch.bfloat16, device=device)
    q[:, :, :, 0] = 1.0
    q[:, :, :, 16] = 1.0
    k[:, :64, :, 0] = M
    k[:, :32, :, 16] = 4.0
    k[:, 32:64, :, 16] = 6.0
    v[:, 32:64, :, 0] = 1.0
    out = xattn.flash_sca(q, k, v, chunk_size=128, scale=1.5 * math.log(2.0))
    torch.testing.assert_close(
        out[0, 127, :, 0].float(),
        torch.full((4,), 8.0 / 9.0, device=device),
        atol=1e-2,
        rtol=1e-2,
        msg="Persistent full tile collapsed distinct M+4 vs M+6 scores",
    )

    # 2. Persistent row 127 FTZ-cleared finite PV overflow (score=128 at key 0, V=2^127 on 64..127, scale=ln(2) -> 32)
    #    plus same-tile V[0]=-Inf + V[16]=V[32]=2^127 on UMMA Persistent/Pair2 -> -Inf, and
    #    score=128, V[0]=+Inf + V[64..127]=2^127 -> +Inf.
    qp = torch.zeros((1, 128, 4, 128), dtype=torch.bfloat16, device=device)
    kp = torch.zeros((1, 128, 4, 128), dtype=torch.bfloat16, device=device)
    vp = torch.zeros((1, 128, 4, 128), dtype=torch.bfloat16, device=device)
    qp[:, :, :, 0] = 1.0
    kp[:, 0, :, 0] = 128.0
    vp[:, 64:, :, 0] = 2.0**127
    out_p = xattn.flash_sca(qp, kp, vp, chunk_size=128, scale=math.log(2.0))
    torch.testing.assert_close(
        out_p[0, 127, :, 0].float(),
        torch.full((4,), 32.0, device=device),
        atol=0.5,
        rtol=2e-2,
        msg="Persistent forward lost FTZ-cleared finite PV overflow (expected 32)",
    )
    vp_inf = vp.clone()
    vp_inf[:, 0, :, 0] = float("inf")
    out_pinf = xattn.flash_sca(qp, kp, vp_inf, chunk_size=128, scale=math.log(2.0))
    assert (out_pinf[0, 127, :, 0] == float("inf")).all(), (
        f"Persistent V[0]=+Inf + overflowed finite V[64..127]=2^127 gave {out_pinf[0, 127, :, 0]}"
    )
    for hq_u, hkv_u in ((4, 4), (12, 4)):
        qu = torch.zeros((1, 128, hq_u, 128), dtype=torch.bfloat16, device=device)
        ku = torch.zeros((1, 128, hkv_u, 128), dtype=torch.bfloat16, device=device)
        vu = torch.zeros((1, 128, hkv_u, 128), dtype=torch.bfloat16, device=device)
        vu[:, 0, :, 0] = float("-inf")
        vu[:, 16, :, 0] = 2.0**127
        vu[:, 32, :, 0] = 2.0**127
        out_u = xattn.flash_sca(qu, ku, vu, chunk_size=128, scale=1.0)
        assert (out_u[0, 32, :, 0] == float("-inf")).all(), (
            f"UMMA ({hq_u}/{hkv_u}) row 32 V[0]=-Inf + V[16,32]=2^127 gave {out_u[0, 32, :, 0]}"
        )

    # 2b. Level-0 UMMA replay must preserve required 0 * Inf = NaN when full-tile FMA flushes
    #     the lower key's packed probability to 0 while raw subtraction would stay positive:
    #     - FP16: M=3*2^24, scores M+8 & M-8, scale=1.5*ln(2) (FMA=-28 -> half 0, diff=-24 -> 2^-24)
    #     - BF16: M=3*2^26, scores M+32 & M-48, scale=1.5*ln(2) (FMA=-136 -> ftz 0, diff=-120 -> 2^-120)
    qf16 = torch.zeros((1, 128, 4, 128), dtype=torch.float16, device=device)
    kf16 = torch.zeros((1, 128, 4, 128), dtype=torch.float16, device=device)
    vf16 = torch.zeros((1, 128, 4, 128), dtype=torch.float16, device=device)
    qf16[:, :, :, 0:3] = 4096.0
    qf16[:, :, :, 16] = 1.0
    kf16[:, :64, :, 0:3] = 4096.0
    kf16[:, 0, :, 16] = 8.0
    kf16[:, 1:64, :, 16] = -8.0
    vf16[:, 1, :, 0] = float("inf")
    out_f16 = xattn.flash_sca(qf16, kf16, vf16, chunk_size=128, scale=1.5 * math.log(2.0))
    assert torch.isnan(out_f16[0, 127, :, 0]).all(), (
        f"FP16 level-0 full-tile FMA 0*Inf overwrote NaN: {out_f16[0, 127, :, 0]}"
    )

    qbf = torch.zeros((1, 128, 4, 128), dtype=torch.bfloat16, device=device)
    kbf = torch.zeros((1, 128, 4, 128), dtype=torch.bfloat16, device=device)
    vbf = torch.zeros((1, 128, 4, 128), dtype=torch.bfloat16, device=device)
    qbf[:, :, :, 0] = 1.0
    qbf[:, :, :, 16] = 1.0
    kbf[:, :64, :, 0] = 3.0 * (2.0**26)
    kbf[:, 0, :, 16] = 32.0
    kbf[:, 1:64, :, 16] = -48.0
    vbf[:, 1, :, 0] = float("inf")
    out_bf = xattn.flash_sca(qbf, kbf, vbf, chunk_size=128, scale=1.5 * math.log(2.0))
    assert torch.isnan(out_bf[0, 127, :, 0]).all(), (
        f"BF16 level-0 full-tile FMA 0*Inf overwrote NaN: {out_bf[0, 127, :, 0]}"
    )

    # 2c. FP16 Persistent causal row 127: CTA sanitizes keys 0..63 while warp uses full-warp FMA;
    #     dot0 = 3 * 8192^2 + 96 at sl2 = 1.5 gives FMA exp +16 (FP16 packed +Inf):
    #     - single high key with V[0]=+Inf -> +Inf
    #     - duplicate high key K[1]=K[0] with original V[1]=0 -> genuine +Inf * 0 = NaN
    #     - sl2 = 24 (FMA residual +256 -> lsum = +Inf, inv = 0) -> genuine +Inf * 0 = NaN
    qr1 = torch.zeros((1, 128, 4, 128), dtype=torch.float16, device=device)
    kr1 = torch.zeros((1, 128, 4, 128), dtype=torch.float16, device=device)
    vr1 = torch.zeros((1, 128, 4, 128), dtype=torch.float16, device=device)
    qr1[:, :, :, 0:3] = 8192.0
    qr1[:, :, :, 16] = 1.0
    kr1[:, 0, :, 0:3] = 8192.0
    kr1[:, 0, :, 16] = 96.0
    vr1[:, 0, :, 0] = float("inf")
    out_r1 = xattn.flash_sca(qr1, kr1, vr1, chunk_size=128, scale=1.5 * math.log(2.0))
    assert (out_r1[0, 127, :, 0] == float("inf")).all(), (
        f"FP16 Persistent packed +Inf * V[0]=+Inf lost +Inf: {out_r1[0, 127, :, 0]}"
    )
    kr1_dup = kr1.clone()
    kr1_dup[:, 1] = kr1[:, 0]
    out_r1_dup = xattn.flash_sca(qr1, kr1_dup, vr1, chunk_size=128, scale=1.5 * math.log(2.0))
    assert torch.isnan(out_r1_dup[0, 127, :, 0]).all(), (
        f"FP16 Persistent duplicate high key +Inf * V[1]=0 overwrote NaN: {out_r1_dup[0, 127, :, 0]}"
    )
    out_r1_inf_lsum = xattn.flash_sca(qr1, kr1, vr1, chunk_size=128, scale=24.0 * math.log(2.0))
    assert torch.isnan(out_r1_inf_lsum[0, 127, :, 0]).all(), (
        f"FP16 Persistent lsum=+Inf normalization overwrote NaN: {out_r1_inf_lsum[0, 127, :, 0]}"
    )

    # 2d. Segmented level-0 UMMA leaf (seg=True, sub=False) still contracts s*sl2 - m2 via FMA:
    #     BF16 M=15*2^28, scores M+512 & M+256, sl2=9/8 -> FMA=-224 (0*Inf=NaN), split=0 (+Inf).
    monkeypatch.setenv("XATTN_SCA_UMMA_FWD", "1")
    qr2 = torch.zeros((1, 64, 4, 128), dtype=torch.bfloat16, device=device)
    kr2 = torch.zeros((1, 64, 4, 128), dtype=torch.bfloat16, device=device)
    vr2 = torch.zeros((1, 64, 4, 128), dtype=torch.bfloat16, device=device)
    seg2 = torch.ones((1, 64), dtype=torch.int64, device=device)
    seg2[:, 2] = 2  # non-monotonic segment forces seg=True in UMMA leaf
    qr2[:, :, :, 0] = 1.0
    qr2[:, :, :, 16] = 1.0
    kr2[:, 0, :, 0] = 15.0 * (2.0**28)
    kr2[:, 0, :, 16] = 512.0
    kr2[:, 1, :, 0] = 15.0 * (2.0**28)
    kr2[:, 1, :, 16] = 256.0
    vr2[:, 1, :, 0] = float("inf")
    out_r2 = xattn.flash_sca(qr2, kr2, vr2, chunk_size=128, scale=(9.0 / 8.0) * math.log(2.0), segment_idx=seg2)
    assert torch.isnan(out_r2[0, 3, :, 0]).all(), (
        f"Segmented level-0 UMMA leaf FMA 0*Inf overwrote NaN: {out_r2[0, 3, :, 0]}"
    )
    monkeypatch.delenv("XATTN_SCA_UMMA_FWD", raising=False)

    # 2e. Masked BF16 Persistent row 32: M=3*2^32, sl2=1.5, scores M+3072 (keys 0,16,32) and
    #     M+2048 (key 1, V=-Inf), V[16]=V[32]=2^127. Split weight is 1.0 while raw FP64 diff is -1536;
    #     replay must return -Inf (not 0.0 * -Inf = NaN).
    qr3 = torch.zeros((1, 128, 4, 128), dtype=torch.bfloat16, device=device)
    kr3 = torch.zeros((1, 128, 4, 128), dtype=torch.bfloat16, device=device)
    vr3 = torch.zeros((1, 128, 4, 128), dtype=torch.bfloat16, device=device)
    qr3[:, :, :, 0] = 1.0
    qr3[:, :, :, 16] = 1.0
    for kk in (0, 16, 32):
        kr3[:, kk, :, 0] = 3.0 * (2.0**32)
        kr3[:, kk, :, 16] = 3072.0
    kr3[:, 1, :, 0] = 3.0 * (2.0**32)
    kr3[:, 1, :, 16] = 2048.0
    vr3[:, 1, :, 0] = float("-inf")
    vr3[:, 16, :, 0] = 2.0**127
    vr3[:, 32, :, 0] = 2.0**127
    out_r3 = xattn.flash_sca(qr3, kr3, vr3, chunk_size=128, scale=1.5 * math.log(2.0))
    assert (out_r3[0, 32, :, 0] == float("-inf")).all(), (
        f"Masked BF16 Persistent replay reintroduced 0*-Inf=NaN: {out_r3[0, 32, :, 0]}"
    )

    # 3. Persistent forward + R128/generic backward on sole row 0 with score=2^32, scale=0.9 -> dV[0]=1.
    for bwd_arm in (None, "generic"):
        if bwd_arm is None:
            monkeypatch.delenv("XATTN_SCA_BWD_ARM", raising=False)
        else:
            monkeypatch.setenv("XATTN_SCA_BWD_ARM", bwd_arm)
        qs = torch.zeros((1, 128, 4, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
        ks = torch.zeros((1, 128, 4, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
        vs = torch.ones((1, 128, 4, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
        dys = torch.zeros((1, 128, 4, 128), dtype=torch.bfloat16, device=device)
        dys[:, 0] = 1.0
        with torch.no_grad():
            qs[:, :, :, 0] = 1.0
            ks[:, :, :, 0] = 2.0**32
        out_s = xattn.flash_sca(qs, ks, vs, chunk_size=128, scale=0.9, deterministic=True)
        out_s.backward(dys)
        torch.testing.assert_close(
            vs.grad[0, 0].float(),
            torch.ones((4, 128), device=device),
            atol=1e-2,
            rtol=1e-2,
            msg=f"bwd_arm={bwd_arm}: persistent fwd/bwd LSE mismatch at score=2^32, scale=0.9",
        )

    # 4. Level-0 R128 UMMA backward (D=Dv=128) on finite 3*2^126 LSE and [0, -Inf] at scale=1e-100.
    monkeypatch.setenv("XATTN_SCA_UMMA_FWD", "0")
    monkeypatch.delenv("XATTN_SCA_BWD_ARM", raising=False)
    qf = torch.zeros((1, 1, 4, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
    kf = torch.zeros((1, 1, 2, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
    vf = torch.ones((1, 1, 2, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
    dyf = torch.ones((1, 1, 4, 128), dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        qf[:, :, :, 0] = 1.0
        kf[:, :, :, 0] = 3.0 * (2.0**126)
    out_f = xattn.flash_sca(qf, kf, vf, chunk_size=128, scale=1.0, deterministic=True)
    out_f.backward(dyf)
    torch.testing.assert_close(
        vf.grad.float(),
        torch.full_like(vf, 2.0).float(),
        atol=1e-2,
        rtol=1e-2,
        msg="UMMA R128 bwd turned finite 3*2^126 LSE into zero dV",
    )

    qm = torch.zeros((1, 2, 4, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
    km = torch.zeros((1, 2, 2, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
    vm = torch.ones((1, 2, 2, 128), dtype=torch.bfloat16, device=device, requires_grad=True)
    dym = torch.ones((1, 2, 4, 128), dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        qm[:, :, :, 0] = 1.0
        km[:, 1, :, 0] = float("-inf")
    out_m = xattn.flash_sca(qm, km, vm, chunk_size=128, scale=1e-100, deterministic=True)
    out_m.backward(dym)
    assert torch.isfinite(vm.grad).all(), "UMMA R128 bwd produced NaN dV on [0, -Inf] at scale=1e-100"
    torch.testing.assert_close(
        vm.grad[0, 1].float(),
        torch.zeros((2, 128), device=device),
        atol=0.0,
        rtol=0.0,
    )


def test_softdelta_default_stream_backward_join():
    """Paired SoftDelta backward on CUDA default stream (stream 0) must join fork stream before returning."""
    _require_cuda()
    device = torch.device("cuda")
    torch.manual_seed(123)
    B, L, Hq, Hkv, D = 1, 256, 12, 4, 128
    scale = 1.0 / math.sqrt(D)
    bos = _make_bos_mask(B, [64, 96, 96], device)
    q0 = torch.randn((B, L, Hq, D), dtype=torch.bfloat16, device=device) * 0.5
    qk0 = torch.randn((B, L, Hkv, D), dtype=torch.bfloat16, device=device) * 0.5
    kk0 = torch.randn((B, L, Hkv, D), dtype=torch.bfloat16, device=device) * 0.5
    v0 = torch.randn((B, L, Hkv, D), dtype=torch.bfloat16, device=device) * 0.5
    g0 = torch.randn((B, L, Hq), dtype=torch.bfloat16, device=device) * 0.2
    dy0 = torch.randn((B, L, Hq, D), dtype=torch.bfloat16, device=device) * 0.5

    def run_once(stream):
        with torch.cuda.stream(stream):
            q = q0.clone().requires_grad_(True)
            qk = qk0.clone().requires_grad_(True)
            kk = kk0.clone().requires_grad_(True)
            v = v0.clone().requires_grad_(True)
            g = g0.clone().requires_grad_(True)
            y = xattn.sliding_chunk_softdelta_attention(
                q, kk, qk, v, g, chunk_size=128, scale=scale, bos_mask=bos, deterministic=True
            )
            y.backward(dy0)
            # Immediately consume dQ on the same stream (stream 0) without synchronizing host.
            dq_copy = q.grad.clone()
            dk_read_copy = qk.grad.clone()
        return dq_copy, dk_read_copy

    s_nondefault = torch.cuda.Stream()
    s_nondefault.wait_stream(torch.cuda.current_stream())
    ref_dq, ref_dkr = run_once(s_nondefault)
    torch.cuda.synchronize()
    for _ in range(10):
        dq_def, dkr_def = run_once(torch.cuda.default_stream())
        torch.cuda.synchronize()
        assert torch.equal(_bf16_bits(dq_def), _bf16_bits(ref_dq))
        assert torch.equal(_bf16_bits(dkr_def), _bf16_bits(ref_dkr))


@pytest.mark.parametrize(
    "hq,hkv,dim,high_prec,env_override,check_bwd",
    [
        (12, 4, 128, 0, {}, True),
        (4, 4, 128, 0, {}, True),
        (8, 4, 64, 0, {}, True),
        (8, 4, 128, 0, {"XATTN_SCA_UMMA_FWD": "0"}, True),
        (8, 4, 128, 1, {}, False),
        (8, 4, 128, 0, {"XATTN_SCA_UMMA_FWD": "1"}, True),
    ],
)
@pytest.mark.parametrize("poison_target", ["q_only", "k_only"])
def test_flash_sca_admitted_qk_nan_propagates_lse_and_bwd(
    monkeypatch, hq, hkv, dim, high_prec, env_override, check_bwd, poison_target
):
    """Admitted Q-only or K-only NaN must write NaN LSE (not -Inf) and propagate through bwd."""
    _require_cuda()
    for k_env, v_env in env_override.items():
        monkeypatch.setenv(k_env, v_env)
    device = torch.device("cuda")
    torch.manual_seed(321)
    seg_splits = [128, 128]
    length = sum(seg_splits)
    clean_start = seg_splits[0]
    scale = 1.0 / math.sqrt(dim)
    bos = _make_bos_mask(1, seg_splits, device)

    q = torch.randn((1, length, hq, dim), dtype=torch.bfloat16, device=device) * 0.5
    k = torch.randn((1, length, hkv, dim), dtype=torch.bfloat16, device=device) * 0.5
    v = torch.randn((1, length, hkv, dim), dtype=torch.bfloat16, device=device) * 0.5
    dy = torch.randn((1, length, hq, dim), dtype=torch.bfloat16, device=device) * 0.5

    q_p, k_p = q.clone(), k.clone()
    if poison_target == "q_only":
        q_p[0, 0, :, 0] = float("nan")
    else:
        k_p[0, 0, :, 0] = float("nan")

    out_p, lse_p = xattn.flash_sca_fwd(
        q_p, k_p, v, 128, scale, bos_mask=bos, high_precision_level=high_prec
    )
    assert torch.isnan(out_p[0, 0]).all(), "Admitted Q/K NaN was swallowed in fwd output"
    assert torch.isnan(lse_p[0, :, 0]).all(), f"Admitted {poison_target} NaN wrote non-NaN LSE: {lse_p[0, :, 0]}"
    assert torch.isfinite(lse_p[0, :, clean_start:]).all(), "Clean segment LSE corrupted"
    assert torch.isfinite(out_p[0, clean_start:]).all(), "Clean segment output corrupted"

    if not check_bwd:
        return

    # Also verify full autograd backward propagates NaN on seg 0 and stays bit-exact on seg 1.
    q_ref = q.clone().requires_grad_(True)
    k_ref = k.clone().requires_grad_(True)
    v_ref = v.clone().requires_grad_(True)
    xattn.flash_sca(q_ref, k_ref, v_ref, chunk_size=128, scale=scale, bos_mask=bos,
                    high_precision_level=high_prec, deterministic=True).backward(dy)

    q_g = q_p.clone().requires_grad_(True)
    k_g = k_p.clone().requires_grad_(True)
    v_g = v.clone().requires_grad_(True)
    xattn.flash_sca(q_g, k_g, v_g, chunk_size=128, scale=scale, bos_mask=bos,
                    high_precision_level=high_prec, deterministic=True).backward(dy)

    assert torch.isnan(q_g.grad[0, 0]).all(), "Backward dq laundered Q/K NaN"
    assert torch.isnan(k_g.grad[0, 0]).all(), "Backward dk laundered Q/K NaN"
    assert torch.isnan(v_g.grad[0, 0]).all(), "Backward dv laundered Q/K NaN"
    assert torch.equal(_bf16_bits(q_g.grad[:, clean_start:]), _bf16_bits(q_ref.grad[:, clean_start:]))
    assert torch.equal(_bf16_bits(k_g.grad[:, clean_start:]), _bf16_bits(k_ref.grad[:, clean_start:]))
    assert torch.equal(_bf16_bits(v_g.grad[:, clean_start:]), _bf16_bits(v_ref.grad[:, clean_start:]))


@pytest.mark.parametrize("high_prec", [0, 1])
def test_flash_sca_generic_fp16_underflow_and_tiny_scale(monkeypatch, high_prec):
    """Generic ForwardKernel replays rounded FP16 P (0 * Inf = NaN) and handles scale=1e-100."""
    _require_cuda()
    monkeypatch.setenv("XATTN_SCA_UMMA_FWD", "0")
    device = torch.device("cuda")
    # 1. FP16 partial tile with admitted scores 0 and -20, scale=1, V[1]=+Inf -> FP16 P[1]=0 -> NaN.
    length, hq, hkv, dim = 64, 4, 2, 64
    q = torch.zeros((1, length, hq, dim), dtype=torch.float16, device=device)
    k = torch.zeros((1, length, hkv, dim), dtype=torch.float16, device=device)
    v = torch.zeros((1, length, hkv, dim), dtype=torch.float16, device=device)
    q[0, 1, :, 0] = 1.0
    k[0, 0, :, 0] = 0.0
    k[0, 1, :, 0] = -20.0
    v[0, 1, :, 0] = float("inf")
    bos = _make_bos_mask(1, [2, 62], device)
    out = xattn.flash_sca(q, k, v, chunk_size=64, scale=1.0, bos_mask=bos, high_precision_level=high_prec)
    assert torch.isnan(out[0, 1, :, 0]).all(), f"Expected NaN from FP16 0*Inf replay, got {out[0, 1, :, 0]}"
    assert torch.isfinite(out[0, 2:]).all(), "Masked +Inf leaked across BOS in FP16 generic forward"

    # 2. Tiny positive scale narrowed to FP32 0.0 must not evaluate (-Inf) * 0 = NaN on Q=K=0.
    q0 = torch.zeros((1, length, hq, dim), dtype=torch.bfloat16, device=device)
    k0 = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
    v0 = torch.ones((1, length, hkv, dim), dtype=torch.bfloat16, device=device)
    out0, lse0 = xattn.flash_sca_fwd(
        q0, k0, v0, 64, 1e-100, bos_mask=bos, high_precision_level=high_prec
    )
    assert torch.isfinite(out0).all() and torch.allclose(out0.float(), torch.ones_like(out0.float()))
    assert torch.isfinite(lse0).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dim", [64, 128, 256])
def test_flash_sca_generic_bwd_masked_do_q_k_isolation(monkeypatch, dtype, dim):
    """Forced XATTN_SCA_BWD_ARM=generic (DkdvKernel, DkdvRegKernel, DqKernel) isolates masked NaNs."""
    _require_cuda()
    monkeypatch.setenv("XATTN_SCA_BWD_ARM", "generic")
    device = torch.device("cuda")
    torch.manual_seed(55)
    seg_splits = [32, 96]
    length = sum(seg_splits)
    hq, hkv = 4, 2
    scale = 1.0 / math.sqrt(dim)
    bos = _make_bos_mask(1, seg_splits, device)

    q_c = torch.randn((1, length, hq, dim), dtype=dtype, device=device) * 0.5
    k_c = torch.randn((1, length, hkv, dim), dtype=dtype, device=device) * 0.5
    v_c = torch.randn((1, length, hkv, dim), dtype=dtype, device=device) * 0.5
    dy_c = torch.randn((1, length, hq, dim), dtype=dtype, device=device) * 0.5

    def run(q0, k0, v0, dy0):
        q = q0.detach().clone().requires_grad_(True)
        k = k0.detach().clone().requires_grad_(True)
        v = v0.detach().clone().requires_grad_(True)
        out = xattn.flash_sca(q, k, v, chunk_size=128, scale=scale, bos_mask=bos, deterministic=True)
        out.backward(dy0)
        return q.grad.detach(), k.grad.detach(), v.grad.detach()

    dq_ref, dk_ref, dv_ref = run(q_c, k_c, v_c, dy_c)

    # Poison ONLY dO in segment 0 first (tests DkdvKernel / DkdvRegKernel dV isolation),
    # then also Q and K (tests dK / dQ isolation).
    for poison_all in (False, True):
        q_p, k_p, v_p, dy_p = q_c.clone(), k_c.clone(), v_c.clone(), dy_c.clone()
        dy_p[0, 0, :, 0] = float("nan")
        if poison_all:
            q_p[0, 0, :, 0] = float("nan")
            k_p[0, 0, :, 0] = float("nan")
        dq_p, dk_p, dv_p = run(q_p, k_p, v_p, dy_p)
        for name, actual, ref in [
            ("dq", dq_p[:, 32:], dq_ref[:, 32:]),
            ("dk", dk_p[:, 32:], dk_ref[:, 32:]),
            ("dv", dv_p[:, 32:], dv_ref[:, 32:]),
        ]:
            assert not torch.isnan(actual).any(), f"generic bwd ({dtype}, D={dim}) leaked {name} NaN"
            assert torch.equal(_bf16_bits(actual), _bf16_bits(ref))
        assert torch.isnan(dv_p[0, 0, :, 0]).all(), "Visible dO NaN was swallowed in generic dV"


def test_flash_sca_h36_extreme_scale_and_per_row_do_isolation():
    """H36 must neither turn exact-zero dQ into NaN on scale*2^-sh overflow nor zero unit dQ via another row's dO."""
    _require_cuda()
    device = torch.device("cuda")
    length, hq, hkv, dim = 128, 4, 2, 128
    bos = _make_bos_mask(1, [length], device)

    # 1. Exact zero dQ with K=2^120*e0, V=dO=e0, scale=256 (row_fwd overflows FP32 without wider scale fallback).
    q = torch.zeros((1, length, hq, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
    k = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
    v = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
    dy = torch.zeros((1, length, hq, dim), dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        k[:, :, :, 0] = 2.0**120
        v[:, :, :, 0] = 1.0
        dy[:, :, :, 0] = 1.0
    out = xattn.flash_sca(q, k, v, chunk_size=128, scale=256.0, bos_mask=bos, deterministic=True)
    out.backward(dy)
    assert torch.isfinite(q.grad[:, 0]).all(), f"H36 turned exact-zero dQ into NaN: {q.grad[0, 0, 0, :4]}"
    assert (q.grad[:, 0] == 0).all()

    # 2. Per-row dO/delta shift isolation: query 1 has exact dQ1 = e0 even when query 100 has dO = 2^100*e0.
    q2 = torch.zeros((1, length, hq, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
    k2 = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
    v2 = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
    dy2 = torch.zeros((1, length, hq, dim), dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        k2[:, 0, :, 0] = 1.0
        v2[:, 0, :, 0] = 1.0
        k2[:, 1, :, 0] = -1.0
        v2[:, 1, :, 0] = -1.0
        dy2[:, 1, :, 0] = 1.0
        dy2[:, 100, :, 0] = 2.0**100
    out2 = xattn.flash_sca(q2, k2, v2, chunk_size=128, scale=1.0, bos_mask=bos, deterministic=True)
    out2.backward(dy2)
    # Inclusive query 1: P0=P1=0.5, dP0=1, dP1=-1, delta1=0 -> dS0=0.5, dS1=-0.5 -> dQ1 = (0.5*1 + (-0.5)*(-1))*e0 = 1.0*e0.
    torch.testing.assert_close(
        q2.grad[0, 1, :, 0].float(), torch.ones(hq, device=device), atol=1e-2, rtol=1e-2
    )


def test_flash_sca_h36_causal_future_and_out_of_window_kv_isolation():
    """H36 per-row shift must depend strictly on [row_lo[r], row_hi[r]]: neither future causal keys nor out-of-window past keys may alter dQ."""
    _require_cuda()
    device = torch.device("cuda")
    hq, hkv, dim = 4, 2, 128

    # 1. Single-segment causal tile (L=128): huge future K/V at key 127 must not alter query 1's unit dQ.
    length = 128
    for perturb_target in ("future_k", "future_v"):
        q = torch.zeros((1, length, hq, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        k = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        v = torch.zeros((1, length, hkv, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
        dy = torch.zeros((1, length, hq, dim), dtype=torch.bfloat16, device=device)
        with torch.no_grad():
            k[:, 0, :, 0] = 1.0
            v[:, 0, :, 0] = 1.0
            k[:, 1, :, 0] = -1.0
            v[:, 1, :, 0] = -1.0
            dy[:, 1, :, 0] = 1.0
            if perturb_target == "future_k":
                k[:, 127, :, 0] = 2.0**100
            else:
                v[:, 127, :, 0] = 2.0**100
        out = xattn.flash_sca(q, k, v, chunk_size=128, scale=1.0, deterministic=True)
        out.backward(dy)
        torch.testing.assert_close(
            q.grad[0, 1, :, 0].float(),
            torch.ones(hq, device=device),
            atol=1e-2,
            rtol=1e-2,
            msg=f"H36 {perturb_target} leaked into earlier query 1's dQ",
        )

    # 2. Sliding-window out-of-window past key isolation (L=256, chunk_size=64):
    # Query row 193 (chunk 3, window [128, 193]) must not be shifted by huge K/V at key 0 (outside window).
    length2 = 256
    q2 = torch.zeros((1, length2, hq, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
    k2 = torch.zeros((1, length2, hkv, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
    v2 = torch.zeros((1, length2, hkv, dim), dtype=torch.bfloat16, device=device, requires_grad=True)
    dy2 = torch.zeros((1, length2, hq, dim), dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        k2[:, 0, :, 0] = 2.0**100
        v2[:, 0, :, 0] = 2.0**100
        k2[:, 192, :, 0] = 1.0
        v2[:, 192, :, 0] = 1.0
        k2[:, 193, :, 0] = -1.0
        v2[:, 193, :, 0] = -1.0
        dy2[:, 193, :, 0] = 1.0
    out2 = xattn.flash_sca(q2, k2, v2, chunk_size=64, scale=1.0, deterministic=True)
    out2.backward(dy2)
    # Row 193 attends keys 128..193 (66 keys): k[192]=+1, v[192]=+1, k[193]=-1, v[193]=-1, rest 0.
    # Uniform P = 1/66, dP[192]=+1, dP[193]=-1, rest 0 -> delta=0 -> dQ[193] = (1/66)*1 + (-1/66)*(-1) = 2/66.
    expected = torch.full((hq,), 2.0 / 66.0, device=device)
    torch.testing.assert_close(q2.grad[0, 193, :, 0].float(), expected, atol=2e-3, rtol=5e-2)


def test_flash_sca_h36_128_single_row_segments():
    """H36 backward handles a 128-row tile with 128 one-row BOS segments accurately."""
    _require_cuda()
    device = torch.device("cuda")
    torch.manual_seed(77)
    length, hq, hkv, dim = 128, 24, 8, 128
    scale = 1.0 / math.sqrt(dim)
    bos = torch.ones((1, length), dtype=torch.bool, device=device)
    q = (torch.randn((1, length, hq, dim), dtype=torch.bfloat16, device=device) * 0.5).requires_grad_(True)
    k = (torch.randn((1, length, hkv, dim), dtype=torch.bfloat16, device=device) * 0.5).requires_grad_(True)
    v = (torch.randn((1, length, hkv, dim), dtype=torch.bfloat16, device=device) * 0.5).requires_grad_(True)
    dy = torch.randn((1, length, hq, dim), dtype=torch.bfloat16, device=device) * 0.5
    out = xattn.flash_sca(q, k, v, chunk_size=128, scale=scale, bos_mask=bos, deterministic=True)
    out.backward(dy)
    # With 1-token BOS segments, softmax weight is 1.0 on diagonal -> out == repeat(v), dQ == 0, dK == 0, dV == sum_g(dy).
    v_rep = v.detach().repeat_interleave(hq // hkv, dim=2)
    torch.testing.assert_close(out.float(), v_rep.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(q.grad.float(), torch.zeros_like(q.grad.float()), atol=1e-4, rtol=0.0)
    torch.testing.assert_close(k.grad.float(), torch.zeros_like(k.grad.float()), atol=1e-4, rtol=0.0)
    dv_ref = dy.float().view(1, length, hkv, hq // hkv, dim).sum(dim=3)
    torch.testing.assert_close(v.grad.float(), dv_ref, atol=2e-2, rtol=2e-2)


def test_flash_sca_concurrent_streams_dense_forward():
    """Overlapping dense persistent forward launches on distinct streams must not share a work counter."""
    _require_cuda()
    device = torch.device("cuda")
    torch.manual_seed(88)
    for hq, hkv in [(12, 4), (4, 4)]:
        q1 = torch.randn((1, 256, hq, 128), dtype=torch.bfloat16, device=device) * 0.5
        k1 = torch.randn((1, 256, hkv, 128), dtype=torch.bfloat16, device=device) * 0.5
        v1 = torch.randn((1, 256, hkv, 128), dtype=torch.bfloat16, device=device) * 0.5
        q2 = torch.randn((1, 256, hq, 128), dtype=torch.bfloat16, device=device) * 0.5
        k2 = torch.randn((1, 256, hkv, 128), dtype=torch.bfloat16, device=device) * 0.5
        v2 = torch.randn((1, 256, hkv, 128), dtype=torch.bfloat16, device=device) * 0.5
        ref1 = xattn.flash_sca(q1, k1, v1, chunk_size=128)
        ref2 = xattn.flash_sca(q2, k2, v2, chunk_size=128)
        torch.cuda.synchronize()
        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        for _ in range(10):
            with torch.cuda.stream(s1):
                o1 = xattn.flash_sca(q1, k1, v1, chunk_size=128)
            with torch.cuda.stream(s2):
                o2 = xattn.flash_sca(q2, k2, v2, chunk_size=128)
            torch.cuda.synchronize()
            assert torch.equal(_bf16_bits(o1), _bf16_bits(ref1))
            assert torch.equal(_bf16_bits(o2), _bf16_bits(ref2))


def test_flash_sca_leaf_consecutive_partial_tiles(monkeypatch):
    """Single-CTA UMMA leaf preserves admitted V NaNs across consecutive partial tiles without races."""
    _require_cuda()
    monkeypatch.setenv("XATTN_SCA_UMMA_FWD", "1")
    device = torch.device("cuda")
    torch.manual_seed(66)
    seg_splits = [32, 64, 160]
    length = sum(seg_splits)
    q = torch.randn((1, length, 8, 128), dtype=torch.bfloat16, device=device) * 0.5
    k = torch.randn((1, length, 4, 128), dtype=torch.bfloat16, device=device) * 0.5
    v = torch.randn((1, length, 4, 128), dtype=torch.bfloat16, device=device) * 0.5
    bos = _make_bos_mask(1, seg_splits, device)

    out_ref = xattn.flash_sca(q, k, v, chunk_size=128, bos_mask=bos)
    v_p = v.clone()
    v_p[0, 0, :, 0] = float("nan")
    v_p[0, 32, :, 1] = float("nan")
    for _ in range(10):
        out_p = xattn.flash_sca(q, k, v_p, chunk_size=128, bos_mask=bos)
        assert torch.isnan(out_p[0, :32, :, 0]).all()
        assert torch.isnan(out_p[0, 32:96, :, 1]).all()
        assert not torch.isnan(out_p[0, 32:96, :, 0]).any()
        assert torch.equal(_bf16_bits(out_p[:, 96:]), _bf16_bits(out_ref[:, 96:]))


def test_flash_sca_128key_pipe_split_prev_map():
    """128-key PipeForwardKernel (D=64, Dv=256) with 64-row prev_k/prev_v resolves each 64-row box independently."""
    _require_cuda()
    device = torch.device("cuda")
    torch.manual_seed(101)
    q = torch.randn((1, 128, 4, 64), dtype=torch.bfloat16, device=device) * 0.5
    k = torch.randn((1, 128, 2, 64), dtype=torch.bfloat16, device=device) * 0.5
    v = torch.randn((1, 128, 2, 256), dtype=torch.bfloat16, device=device) * 0.5
    prev_k = torch.randn((1, 64, 2, 64), dtype=torch.bfloat16, device=device) * 0.5
    prev_v = torch.randn((1, 64, 2, 256), dtype=torch.bfloat16, device=device) * 0.5
    scale = 1.0 / math.sqrt(64)
    out = xattn.flash_sca(q, k, v, prev_k=prev_k, prev_v=prev_v, chunk_size=64, scale=scale)
    # Reference using generic path (high_precision_level=1) over the same 64-row prev prefix.
    out_ref = xattn.flash_sca(
        q, k, v, prev_k=prev_k, prev_v=prev_v, chunk_size=64, scale=scale, high_precision_level=1
    )
    torch.testing.assert_close(out.float(), out_ref.float(), atol=2e-2, rtol=2e-2)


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
@pytest.mark.parametrize(
    "regime", ["all_nan", "single_qnan", "neg_qnan", "snan", "inf_pos_neg", "pure_posinf", "v_nan"]
)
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
    elif regime == "pure_posinf":
        q[:, 0, :, :] = 0.0
        k[:, 0, :, :] = 0.0
        q[:, 0, :, 0] = 1.0
        k[:, 0, :, 0] = float("inf")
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


def test_native_causal_reader_neginf_prefix_and_max_finite_bf16():
    """Reader must recover from a 16-key all--Inf prefix and never overflow max-finite BF16 numerators."""
    _require_cuda()
    device = torch.device("cuda")
    # 1. 17 admitted keys: scores [-Inf]*16 followed by 0, V[16] = 1 -> out = 1, lse = 0, dv[16] = dy.
    q = torch.zeros((1, 17, 2, 16), dtype=torch.bfloat16, device=device)
    k = torch.zeros((1, 17, 2, 16), dtype=torch.bfloat16, device=device)
    v = torch.zeros((1, 17, 2, 16), dtype=torch.bfloat16, device=device)
    dy = torch.zeros((1, 17, 2, 16), dtype=torch.bfloat16, device=device)
    q[:, 16, :, 0] = 1.0
    k[:, :16, :, 0] = float("-inf")
    k[:, 16, :, 0] = 0.0
    v[:, 16, :, :] = 1.0
    dy[:, 16, :, :] = 2.0
    out, lse = xattn_cuda.ops._native_attention_fwd(
        q, k, v, 1.0, None, None, None, None, False, 0, None
    )
    torch.testing.assert_close(out[0, 16].float(), torch.ones((2, 16), device=device))
    torch.testing.assert_close(lse[0, :, 16], torch.zeros(2, device=device))
    _, _, dv, _, _ = xattn_cuda.ops._native_attention_bwd(
        dy, q, k, v, out, lse, 1.0, None, None, None, None, False, 0, True
    )
    torch.testing.assert_close(dv[0, 16].float(), torch.full((2, 16), 2.0, device=device))

    # Terminal all--Inf row (only 16 keys, all -Inf): out = NaN (0/0), lse = -Inf.
    out_t, lse_t = xattn_cuda.ops._native_attention_fwd(
        q[:, :16], k[:, :16], v[:, :16], 1.0, None, None, None, None, False, 0, None
    )
    # Row 15 has q = 0; set q[0, 15, :, 0] = 1 so all 16 scores are -Inf.
    q_t = q[:, :16].clone()
    q_t[:, 15, :, 0] = 1.0
    out_t, lse_t = xattn_cuda.ops._native_attention_fwd(
        q_t, k[:, :16], v[:, :16], 1.0, None, None, None, None, False, 0, None
    )
    assert torch.isnan(out_t[0, 15]).all()
    assert torch.isneginf(lse_t[0, :, 15]).all()

    # 2. Two equal scores with identical max-finite BF16 values must return max-finite BF16 (no FP32 numerator overflow).
    max_bf16 = torch.tensor(0x7F7F, dtype=torch.uint16, device=device).view(torch.bfloat16)
    q_m = torch.zeros((1, 2, 2, 16), dtype=torch.bfloat16, device=device)
    k_m = torch.zeros((1, 2, 2, 16), dtype=torch.bfloat16, device=device)
    v_m = torch.empty((1, 2, 2, 16), dtype=torch.bfloat16, device=device).fill_(max_bf16.item())
    out_m, _ = xattn_cuda.ops._native_attention_fwd(
        q_m, k_m, v_m, 1.0, None, None, None, None, False, 0, None
    )
    assert torch.isfinite(out_m[0, 1]).all(), f"Max-finite BF16 numerator overflowed: {out_m[0, 1, 0, :4]}"
    assert torch.equal(_bf16_bits(out_m[0, 1]), _bf16_bits(v_m[0, 1]))


def test_flash_sca_pair2_bf16_fma_pv_overflow_and_disjoint_bos_isolation():
    """Pair2 BF16 finite-V FMA-residual PV overflow must recover and stay invariant across disjoint BOS."""
    _require_cuda()
    device = torch.device("cuda")
    B, L, Hq, Hkv, D = 1, 256, 8, 4, 128
    scale = (1.0 + 2.0**-23) / 1.4426950408889634
    q = torch.zeros((B, L, Hq, D), dtype=torch.bfloat16, device=device)
    k = torch.zeros((B, L, Hkv, D), dtype=torch.bfloat16, device=device)
    v = torch.zeros((B, L, Hkv, D), dtype=torch.bfloat16, device=device)
    q[:, :, :, 0] = 1.0
    k[:, 0:2, :, 0] = 5.0 * (2.0**29)
    v[:, 0:2, :, 0] = 2.0**63
    bos = _make_bos_mask(B, [128, 128], device)

    out_clean = xattn.flash_sca(q, k, v, chunk_size=128, scale=scale, bos_mask=bos)
    assert torch.isfinite(out_clean[0, 127, :, 0]).all(), (
        f"Pair2 BF16 FMA-residual PV overflow stayed non-finite: {out_clean[0, 127, :, 0]}"
    )
    torch.testing.assert_close(
        out_clean[0, 127, :, 0].float(),
        torch.full((Hq,), 2.0**63, device=device),
        atol=0.0,
        rtol=2e-2,
    )

    v_poison = v.clone()
    v_poison[:, 128, :, 0] = float("nan")
    out_poison = xattn.flash_sca(q, k, v_poison, chunk_size=128, scale=scale, bos_mask=bos)
    assert torch.equal(_bf16_bits(out_clean[0, :128]), _bf16_bits(out_poison[0, :128])), (
        "Disjoint BOS segment V=NaN changed segment 0 Pair2 output"
    )


def test_flash_sca_pair2_fp16_prepack_range_recovery():
    """Pair2 FP16 pre-pack overflow in (65504, 65520) must trigger FP64 replay and preserve cross-BOS isolation."""
    _require_cuda()
    device = torch.device("cuda")
    B, L, Hq, Hkv, D = 1, 256, 8, 4, 128
    scale = (2048.0 + 2.0**-12) / 1.4426950408889634
    q = torch.zeros((B, L, Hq, D), dtype=torch.float16, device=device)
    k = torch.zeros((B, L, Hkv, D), dtype=torch.float16, device=device)
    v = torch.zeros((B, L, Hkv, D), dtype=torch.float16, device=device)
    q[:, :, :, 0] = 1.0
    k[:, 0:3, :, 0] = 11.0
    v[:, 0, :, 0] = 65472.0
    v[:, 1, :, 0] = 65472.0
    v[:, 2, :, 0] = 65504.0
    bos = _make_bos_mask(B, [128, 128], device)

    expected = torch.full((Hq,), 65472.0, dtype=torch.float16, device=device)
    # Note: V values >= 32768 select PipeForwardPair2SlowKernel directly via ScanVHasNonFiniteKernel,
    # validating the pre-pack FP32 range check on the slow epilogue (fast->slow replay is covered by
    # test_flash_sca_pair2_bf16_fma_pv_overflow_and_disjoint_bos_isolation).
    out_clean = xattn.flash_sca(q, k, v, chunk_size=128, scale=scale, bos_mask=bos)
    assert torch.equal(out_clean[0, 127, :, 0], expected), (
        f"Expected FP64-replayed 65472 on clean-seg1 slow route, got {out_clean[0, 127, :, 0]}"
    )

    v_poison = v.clone()
    v_poison[:, 128, :, 0] = float("nan")
    out_poison = xattn.flash_sca(q, k, v_poison, chunk_size=128, scale=scale, bos_mask=bos)
    assert torch.equal(out_poison[0, 127, :, 0], expected), (
        f"Expected FP64-replayed 65472 on poisoned-seg1 slow route, got {out_poison[0, 127, :, 0]}"
    )
    assert torch.equal(out_clean[0, :128], out_poison[0, :128])


def test_flash_sca_h36_finalize_single_stripe_masks():
    """H36Finalize<2> must cleanly handle live tiles with single-stripe presence masks 1 (kt=0) and 2 (kt=1)."""
    _require_cuda()
    device = torch.device("cuda")
    B, L, Hq, Hkv, D = 1, 256, 12, 4, 128
    g = torch.Generator(device=device).manual_seed(2026)
    q = (torch.randn((B, L, Hq, D), dtype=torch.bfloat16, device=device, generator=g) * 0.25).requires_grad_(True)
    k = (torch.randn((B, L, Hkv, D), dtype=torch.bfloat16, device=device, generator=g) * 0.25).requires_grad_(True)
    v = (torch.randn((B, L, Hkv, D), dtype=torch.bfloat16, device=device, generator=g) * 0.25).requires_grad_(True)
    dy = torch.randn((B, L, Hq, D), dtype=torch.bfloat16, device=device, generator=g) * 0.25
    # Two 128-token segments: qt=0 attends only to kt=0 (stripe mask 1); qt=1 attends only to kt=1 (stripe mask 2).
    bos = _make_bos_mask(B, [128, 128], device)
    scale = 1.0 / math.sqrt(D)

    out = xattn.flash_sca(q, k, v, chunk_size=128, scale=scale, bos_mask=bos, deterministic=True)
    out.backward(dy)

    qf = q.detach().double().requires_grad_(True)
    kf = k.detach().double().requires_grad_(True)
    vf = v.detach().double().requires_grad_(True)
    kr = kf.repeat_interleave(Hq // Hkv, dim=2)
    vr = vf.repeat_interleave(Hq // Hkv, dim=2)
    seg = _make_segment_ids(B, [128, 128], device)
    pos = torch.arange(L, device=device)
    allowed = (pos[None, :] <= pos[:, None])[None] & (seg[:, :, None] == seg[:, None, :])
    scores = torch.einsum("bqhd,bkhd->bhqk", qf, kr) * scale
    scores = scores.masked_fill(~allowed[:, None], -torch.inf)
    probs = scores.softmax(-1)
    out_ref = torch.einsum("bhqk,bkhd->bqhd", probs, vr)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (qf, kf, vf), dy.double())

    torch.testing.assert_close(out.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(q.grad.float(), dq_ref.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k.grad.float(), dk_ref.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(v.grad.float(), dv_ref.float(), atol=3e-2, rtol=3e-2)
