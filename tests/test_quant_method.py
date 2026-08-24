from types import SimpleNamespace
from unittest.mock import patch

import torch

from sparsevllm.engine.cache_manager.quant import (
    OmniKVQuantCacheManager,
    QuantCacheManager,
    QuestQuantCacheManager,
)
from sparsevllm.engine.cache_manager.base import SparseSelection
from sparsevllm.engine.sparse_controller import LayerBatchSparseState, SparseController
from sparsevllm.method_registry import (
    PREFILL_POLICY_ALL_CHUNKED,
    get_default_prefill_schedule_policy,
)
from sparsevllm.triton_kernel.kv_quant import kv_quant_roundtrip_


def test_quant_method_uses_chunked_prefill_policy():
    for method in ("quant", "quest-quant", "omnikv-quant"):
        assert get_default_prefill_schedule_policy(method) == PREFILL_POLICY_ALL_CHUNKED


def test_quant_sparse_variants_preserve_sparse_manager_behavior():
    from sparsevllm.engine.cache_manager.omnikv import OmniKVCacheManager
    from sparsevllm.engine.cache_manager.quest import QuestCacheManager

    assert issubclass(OmniKVQuantCacheManager, OmniKVCacheManager)
    assert issubclass(QuestQuantCacheManager, QuestCacheManager)


def test_quant_controller_builds_full_dense_selection_for_full_attention_layer():
    controller = object.__new__(SparseController)
    controller.sparse_method = "quant"
    controller.is_deltakv_family = False
    controller.full_attn_layers = [0]
    controller.config = SimpleNamespace(runtime_layout=None)
    state = LayerBatchSparseState(
        req_indices=torch.tensor([0], dtype=torch.int32),
        context_lens=torch.tensor([16], dtype=torch.int32),
        max_context_len=16,
    )
    controller.layer_batch_sparse_states = {0: state}

    with patch(
        "sparsevllm.engine.sparse_controller.get_context",
        return_value=SimpleNamespace(cu_seqlens_q=None),
    ):
        selection = controller.get_prefill_selection(0)

    assert isinstance(selection, SparseSelection)
    assert selection.kind == "full"
    assert selection.req_indices is state.req_indices
    assert selection.context_lens is state.context_lens


def test_kv_quant_roundtrip_matches_k8v4_reference():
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

    kv_quant_roundtrip_(k_cache, v_cache, torch.tensor([0], dtype=torch.int32))

    expected_k = torch.tensor(
        [[-448.0, -1.25, 0.203125, 448.0]], dtype=torch.float16
    )
    expected_v = torch.tensor([[0.0, 1.0, 2.0, 3.0]], dtype=torch.float16)
    torch.testing.assert_close(k_cache[0], expected_k)
    torch.testing.assert_close(v_cache[0], expected_v, atol=2e-3, rtol=0)
    torch.testing.assert_close(k_cache[1], untouched_k)
    torch.testing.assert_close(v_cache[1], untouched_v)


def test_kv_quant_roundtrip_supports_k16v4_k8v8_and_k4v4():
    original_k = torch.tensor([[[-2.0, -0.7, 0.4, 2.0]]], dtype=torch.float16)
    original_v = torch.tensor([[[-3.0, -0.9, 0.8, 3.0]]], dtype=torch.float16)

    k16, v4 = original_k.clone(), original_v.clone()
    kv_quant_roundtrip_(k16, v4, torch.tensor([0]), scheme="k16v4")
    torch.testing.assert_close(k16, original_k)
    assert not torch.equal(v4, original_v)

    k8, v8 = original_k.clone(), original_v.clone()
    kv_quant_roundtrip_(k8, v8, torch.tensor([0]), scheme="k8v8")
    expected_k8 = original_k.to(torch.float8_e4m3fn).to(original_k.dtype)
    expected_v8 = original_v.to(torch.float8_e4m3fn).to(original_v.dtype)
    torch.testing.assert_close(k8, expected_k8)
    torch.testing.assert_close(v8, expected_v8)

    k4, _ = original_k.clone(), original_v.clone()
    kv_quant_roundtrip_(k4, original_v.clone(), torch.tensor([0]), scheme="k4v4")
    assert not torch.equal(k4, original_k)


def test_quant_methods_leave_two_edge_layers_unquantized():
    assert QuantCacheManager._UNQUANTIZED_EDGE_LAYERS == 2


def test_quant_roundtrips_each_prefill_chunk():
    manager = object.__new__(QuantCacheManager)
    manager._quantized_prefill_phases = {}
    calls = []
    manager._roundtrip_prefill_chunk = lambda seq: calls.append(
        (seq.seq_id, seq.num_prefilled_tokens, seq.current_chunk_size)
    )
    seq = SimpleNamespace(seq_id=7, is_last_chunk_prefill=False)
    seq.num_prefilled_tokens = 0
    seq.current_chunk_size = 4

    # Skip StandardCacheManager state: this test targets Quant's lifecycle gate.
    original = StandardOnForwardEndPatch.install()
    try:
        manager.on_forward_end([seq], True)
        seq.num_prefilled_tokens = 4
        seq.current_chunk_size = 2
        seq.is_last_chunk_prefill = True
        manager.on_forward_end([seq], True)
        manager.on_forward_end([seq], False)
    finally:
        StandardOnForwardEndPatch.restore(original)
    assert calls == [(7, 0, 4), (7, 4, 2)]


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
