from __future__ import annotations

import torch


def kv_quant_roundtrip_(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    scheme: str = "k8v4",
) -> None:
    """Apply a supported KV quantization representation and restore in place.

    The compressed tensors deliberately have a short lifetime: this method is an
    accuracy ablation, so the dense cache is replaced by its reconstructed value.
    """
    if k_cache.shape != v_cache.shape or k_cache.ndim != 3:
        raise ValueError(
            "KV quantization expects matching [slots, kv_heads, head_dim] K/V caches, "
            f"got K={tuple(k_cache.shape)} V={tuple(v_cache.shape)}."
        )
    if k_cache.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError(f"KV quantization requires FP16/BF16 KV, got {k_cache.dtype}.")
    if scheme not in {"k16v4", "k8v8", "k8v4", "k4v4"}:
        raise ValueError(f"Unsupported KV quantization scheme {scheme!r}.")
    slots = slots.to(device=k_cache.device, dtype=torch.long).reshape(-1)
    if slots.numel() == 0:
        return

    def int4_roundtrip(x: torch.Tensor) -> torch.Tensor:
        x_min = x.amin(dim=-1)
        x_max = x.amax(dim=-1)
        scale = torch.clamp((x_max.float() - x_min.float()) / 15.0, min=1e-8).half()
        zero = x_min.half()
        q = torch.clamp(
            torch.floor((x.float() - zero.float().unsqueeze(-1)) / scale.float().unsqueeze(-1) + 0.5),
            0,
            15,
        ).to(torch.uint8)
        packed_dim = (q.shape[-1] + 1) // 2
        packed = torch.empty((*q.shape[:-1], packed_dim), dtype=torch.uint8, device=q.device)
        packed.copy_(q[..., 0::2])
        odd = q[..., 1::2]
        packed[..., : odd.shape[-1]].bitwise_or_(odd << 4)
        restored_q = torch.empty_like(q)
        restored_q[..., 0::2] = packed & 0x0F
        restored_q[..., 1::2] = (packed[..., : odd.shape[-1]] >> 4) & 0x0F
        return (restored_q.float() * scale.float().unsqueeze(-1) + zero.float().unsqueeze(-1)).to(x.dtype)

    def fp8_roundtrip(x: torch.Tensor) -> torch.Tensor:
        return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(x.dtype)

    k = k_cache.index_select(0, slots)
    if scheme == "k16v4":
        restored_k = k
    elif scheme in {"k8v8", "k8v4"}:
        restored_k = fp8_roundtrip(k)
    else:
        restored_k = int4_roundtrip(k)

    v = v_cache.index_select(0, slots)
    restored_v = fp8_roundtrip(v) if scheme == "k8v8" else int4_roundtrip(v)
    k_cache.index_copy_(0, slots, restored_k)
    v_cache.index_copy_(0, slots, restored_v)
