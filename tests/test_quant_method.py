from types import SimpleNamespace

import torch

from sparsevllm.engine.cache_manager.quant import QuantCacheManager
from sparsevllm.method_registry import (
    PREFILL_POLICY_ALL_CHUNKED,
    get_default_prefill_schedule_policy,
)
from sparsevllm.triton_kernel.turboquant import turboquant_roundtrip_


def test_quant_method_uses_chunked_prefill_policy():
    assert get_default_prefill_schedule_policy("quant") == PREFILL_POLICY_ALL_CHUNKED


def test_turboquant_roundtrip_matches_k8v4_reference():
    k_cache = torch.tensor(
        [[[-500.0, -1.2, 0.2, 500.0]], [[-9.0, -9.0, -9.0, -9.0]]],
        dtype=torch.float16,
    ).reshape(2, 1, 4)
    v_cache = torch.tensor(
        [[[0.0, 1.0, 2.0, 3.0]], [[-9.0, -9.0, -9.0, -9.0]]],
        dtype=torch.float16,
    ).reshape(2, 1, 4)
    untouched_k = k_cache[1].clone()
    untouched_v = v_cache[1].clone()

    turboquant_roundtrip_(k_cache, v_cache, torch.tensor([0], dtype=torch.int32))

    expected_k = torch.tensor(
        [[-448.0, -1.25, 0.203125, 448.0]], dtype=torch.float16
    )
    expected_v = torch.tensor([[0.0, 1.0, 2.0, 3.0]], dtype=torch.float16)
    torch.testing.assert_close(k_cache[0], expected_k)
    torch.testing.assert_close(v_cache[0], expected_v, atol=2e-3, rtol=0)
    torch.testing.assert_close(k_cache[1], untouched_k)
    torch.testing.assert_close(v_cache[1], untouched_v)


def test_quant_finalizes_only_after_last_chunk_and_only_once():
    manager = object.__new__(QuantCacheManager)
    manager._quantized_prefill_phases = {}
    calls = []
    manager._roundtrip_prefill_cache = lambda seq: calls.append(seq.seq_id)
    seq = SimpleNamespace(seq_id=7, is_last_chunk_prefill=False)

    # Skip StandardCacheManager state: this test targets Quant's lifecycle gate.
    original = StandardOnForwardEndPatch.install()
    try:
        manager.on_forward_end([seq], True)
        seq.is_last_chunk_prefill = True
        manager.on_forward_end([seq], True)
        manager.on_forward_end([seq], False)
    finally:
        StandardOnForwardEndPatch.restore(original)
    assert calls == [7]


class StandardOnForwardEndPatch:
    @staticmethod
    def install():
        from sparsevllm.engine.cache_manager.standard import StandardCacheManager

        original = StandardCacheManager.on_forward_end
        StandardCacheManager.on_forward_end = lambda self, seqs, is_prefill: None
        return original

    @staticmethod
    def restore(original):
        from sparsevllm.engine.cache_manager.standard import StandardCacheManager

        StandardCacheManager.on_forward_end = original
