from __future__ import annotations

import torch

from sparsevllm.engine.sequence import Sequence
from sparsevllm.triton_kernel.kv_quant import kv_quant_roundtrip_

from .omnikv import OmniKVCacheManager
from .quest import QuestCacheManager
from .standard import StandardCacheManager


class PrefillQuantRoundtripMixin:
    """Apply a KV quantization round trip after every prefill chunk."""

    _UNQUANTIZED_EDGE_LAYERS = 2

    def __init__(self, config, parallel_context):
        super().__init__(config, parallel_context)
        self._quantized_prefill_phases: dict[int, tuple[bool, int]] = {}

    def _on_prefill_cache_roundtripped(self, kv_idx: int, slots: torch.Tensor) -> None:
        del kv_idx, slots

    def _roundtrip_prefill_chunk(self, seq: Sequence) -> None:
        seq_id = int(seq.seq_id)
        replay_phase = bool(getattr(seq, "is_recompute_replay", False))
        row_idx = self.seq_id_to_row.get(seq_id)
        if row_idx is None:
            raise RuntimeError(f"Cannot quantize prefill KV for unknown seq_id={seq_id}.")
        chunk_start = int(seq.num_prefilled_tokens)
        chunk_end = chunk_start + int(seq.current_chunk_size)
        if int(self.row_seq_lens[row_idx]) != chunk_end:
            raise RuntimeError(
                "Quant prefill chunk requires the newly written cache range: "
                f"seq_id={seq_id} cached={int(self.row_seq_lens[row_idx])} "
                f"chunk=[{chunk_start}, {chunk_end})."
            )
        previous = self._quantized_prefill_phases.get(seq_id)
        if previous is not None and previous == (replay_phase, chunk_end):
            raise RuntimeError(
                f"Prefill KV chunk ending at {chunk_end} was already quantized "
                f"for seq_id={seq_id}."
            )
        slots = self.buffer_req_to_token_slots[row_idx, chunk_start:chunk_end]
        edge = self._UNQUANTIZED_EDGE_LAYERS
        for kv_idx in range(edge, max(edge, self.num_kv_layers - edge)):
            kv_quant_roundtrip_(
                self.kv_cache[0, kv_idx],
                self.kv_cache[1, kv_idx],
                slots,
                scheme=self.config.prefill_quant_scheme,
            )
            self._on_prefill_cache_roundtripped(kv_idx, slots)
        self._quantized_prefill_phases[seq_id] = (replay_phase, chunk_end)

    @torch.no_grad()
    def on_forward_end(self, seqs: list[Sequence], is_prefill: bool):
        result = super().on_forward_end(seqs, is_prefill)
        if is_prefill:
            for seq in seqs:
                self._roundtrip_prefill_chunk(seq)
        return result

    def free_seq(self, seq_id: int):
        self._quantized_prefill_phases.pop(int(seq_id), None)
        return super().free_seq(seq_id)


class QuantCacheManager(PrefillQuantRoundtripMixin, StandardCacheManager):
    """Dense cache with a configured KV quantization round trip per prefill chunk."""


class OmniKVQuantCacheManager(PrefillQuantRoundtripMixin, OmniKVCacheManager):
    """OmniKV decode over prompt KV reconstructed from KV quantization."""


class QuestQuantCacheManager(PrefillQuantRoundtripMixin, QuestCacheManager):
    """QuEST decode over prompt KV reconstructed from KV quantization."""

    @torch.no_grad()
    def _on_prefill_cache_roundtripped(self, kv_idx: int, slots: torch.Tensor) -> None:
        page_slots, counts = torch.unique(
            torch.div(slots, self.page_size, rounding_mode="floor"),
            return_counts=True,
        )
        page_slots = page_slots[counts == self.page_size].long()
        if page_slots.numel() == 0:
            return
        token_slots = page_slots[:, None] * self.page_size + self.page_offsets_i64[None, :]
        page_k = self.kv_cache[0, kv_idx].index_select(0, token_slots.reshape(-1)).view(
            -1, self.page_size, self.num_kv_heads, self.head_dim
        )
        page_min, page_max = torch.aminmax(page_k, dim=1)
        self.metadata_cache[0, kv_idx].index_copy_(0, page_slots, page_max)
        self.metadata_cache[1, kv_idx].index_copy_(0, page_slots, page_min)
