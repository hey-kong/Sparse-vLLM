from __future__ import annotations

import torch


def turboquant_roundtrip_(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
) -> None:
    """Apply the LMCache turboquant_k8v4 representation and restore in place.

    The compressed tensors deliberately have a short lifetime: this method is an
    accuracy ablation, so the dense cache is replaced by its reconstructed value.
    """
    if k_cache.shape != v_cache.shape or k_cache.ndim != 3:
        raise ValueError(
            "turboquant expects matching [slots, kv_heads, head_dim] K/V caches, "
            f"got K={tuple(k_cache.shape)} V={tuple(v_cache.shape)}."
        )
    if k_cache.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"turboquant requires FP16/BF16 KV, got {k_cache.dtype}.")
    slots = slots.to(device=k_cache.device, dtype=torch.long).reshape(-1)
    if slots.numel() == 0:
        return

    # K8: E4M3 values carry no auxiliary scale.
    k_fp8 = k_cache.index_select(0, slots).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    # V4: one affine quantizer per token and KV head.  Compute scale/zero in
    # FP16 before quantization, matching turboquant_k8v4's stored metadata.
    v = v_cache.index_select(0, slots)
    v_min = v.amin(dim=-1)
    v_max = v.amax(dim=-1)
    scale = torch.clamp((v_max.float() - v_min.float()) / 15.0, min=1e-8).half()
    zero = v_min.half()
    q = torch.clamp(
        torch.floor((v.float() - zero.float().unsqueeze(-1)) / scale.float().unsqueeze(-1) + 0.5),
        0,
        15,
    ).to(torch.uint8)
    packed_dim = (q.shape[-1] + 1) // 2
    packed_v = torch.empty((*q.shape[:-1], packed_dim), dtype=torch.uint8, device=q.device)
    packed_v.copy_(q[..., 0::2])
    odd = q[..., 1::2]
    packed_v[..., : odd.shape[-1]].bitwise_or_(odd << 4)

    # Unpack the actual byte representation rather than reusing q, then replace
    # only the prompt slots.  Future decode stores therefore remain full precision.
    restored_q = torch.empty_like(q)
    restored_q[..., 0::2] = packed_v & 0x0F
    restored_q[..., 1::2] = (packed_v[..., : odd.shape[-1]] >> 4) & 0x0F
    restored_v = (
        restored_q.float() * scale.float().unsqueeze(-1) + zero.float().unsqueeze(-1)
    ).to(v_cache.dtype)
    k_cache.index_copy_(0, slots, k_fp8.to(k_cache.dtype))
    v_cache.index_copy_(0, slots, restored_v)
