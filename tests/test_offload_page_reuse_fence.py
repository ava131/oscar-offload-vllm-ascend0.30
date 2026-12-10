"""#37-49/#127/#128/#157/#163/#171/#179: finish GDN reads before page reuse.

Two CPU queues execute the pinned native fused postprocess decision function
and native temporal copy specification. Scalar ``tl`` and byte copies stand in
for device execution; this is an ordering counterexample, not an NPU test.
"""
from dataclasses import dataclass
import inspect
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from oscar_ascend import plugin
from oscar_ascend.offload import state
from test_plugin import Provider, runner_module
from test_runtime_native import definitions


class Queue:
    def __init__(self):
        self.operations = []
        self.done = 0
        self.waits = []

    def enqueue(self, operation):
        self.operations.append(operation)

    def drain(self, end=None):
        end = len(self.operations) if end is None else end
        while self.done < end:
            operation = self.operations[self.done]
            self.done += 1
            operation()

    def wait_event(self, event):
        self.waits.append(event)
        self.enqueue(event.synchronize)


class Event:
    def __init__(self, queue):
        self.queue = queue
        self.end = 0
        self.synchronizations = 0

    def record(self):
        self.end = len(self.queue.operations)

    def synchronize(self):
        self.synchronizations += 1
        self.queue.drain(self.end)


class Pointer:
    def __init__(self, values, offset=0):
        self.values, self.offset = values, offset

    def __add__(self, offset):
        return Pointer(self.values, self.offset + offset)


def native_postprocess(monkeypatch, table, states, copies):
    """Compile native decision code unchanged, with scalar Triton operations."""
    spec_api = definitions(
        'references/vllm-v0.30.0/vllm/model_executor/layers/mamba/mamba_utils.py',
        'reuse_native_temporal_spec', {'MambaCopySpec', 'get_temporal_copy_spec'},
        dict(dataclass=dataclass, torch=torch), monkeypatch)

    def copy_state(_state_index, row, source, destination, bias, block_tables, *_args):
        ids = block_tables[row]
        spec = spec_api.get_temporal_copy_spec(states, ids, source, bias + 1)
        offset = (spec.start_addr - states.data_ptr()) // states.element_size()
        values = states.view(-1)[offset:offset + spec.num_elements].clone()
        states[ids[destination]].copy_(values.view_as(states[ids[destination]]))
        copies.append((ids[source + bias], ids[destination], bias))

    def jit(*args, **kwargs):
        return args[0] if args else lambda function: function

    tl = NS(program_id=lambda _axis: 0,
            load=lambda pointer: pointer.values[pointer.offset],
            store=lambda pointer, value: pointer.values.__setitem__(pointer.offset, value))
    api = definitions(
        'references/vllm-v0.30.0/vllm/v1/worker/mamba_utils.py',
        'reuse_native_fused_postprocess', {'postprocess_mamba_fused_kernel'},
        dict(triton=NS(jit=jit), tl=tl, _copy_mamba_state_block=copy_state), monkeypatch)
    function = api.postprocess_mamba_fused_kernel
    arguments = {name: None for name, parameter in inspect.signature(function).parameters.items()
                 if parameter.default is inspect.Parameter.empty}
    arguments.update(
        num_accepted_tokens_ptr=Pointer([2]), mamba_state_idx_ptr=Pointer([0]),
        num_scheduled_tokens_ptr=Pointer([4]), num_computed_tokens_ptr=Pointer([6]),
        num_draft_tokens_ptr=Pointer([3]), num_accepted_tokens_out_ptr=Pointer([2]),
        block_table_ptrs_ptr=table, num_reqs=1, block_size=8,
        COPY_BLOCK_SIZE=1024, CONV_STATE_DIM_FIRST=False)
    return lambda: function(**arguments)


@pytest.mark.parametrize('use_fence', [False, True])
def test_native_gdn_postprocess_keeps_previous_table_until_page_reuse(monkeypatch, use_fence):
    model, postprocess = Queue(), Queue()
    # The same persistent device row is remapped from an old request to a new
    # one. Native postprocess resolves physical pages when it executes.
    table = [[3, 5]]
    states = torch.arange(16, dtype=torch.float32).reshape(16, 1)
    copies = []
    postprocess.enqueue(native_postprocess(monkeypatch, table, states, copies))
    accepted_ready = Event(postprocess)
    accepted_ready.record()
    # b81136a extends this event through checkpoint clones. That extension
    # alone cannot protect an earlier table upload on the other stream.
    postprocess.enqueue(lambda: None)
    accepted_ready.record()
    runner = NS(device=NS(type='cpu'), num_accepted_tokens_event=accepted_ready)
    monkeypatch.setattr(torch.cpu, 'current_stream', lambda _device: model, raising=False)
    if use_fence:
        state.fence_cache_reuse(runner)
        assert model.waits == [accepted_ready]
        assert accepted_ready.synchronizations == 0  # device wait, no new host wait

    # _update_states zero/copy and _prepare_inputs' early block-table commit
    # precede the existing host accepted-event wait in the native runner.
    model.enqueue(lambda: states[9].zero_())
    model.enqueue(lambda: table.__setitem__(0, [9, 11]))
    producer = Event(model)
    producer.record()
    # The async loader inherits this same stream boundary. Consuming its
    # producer event must also leave the previous GDN producer complete.
    producer.synchronize()
    accepted_ready.synchronize()  # native late wait cannot undo wrong writes
    if use_fence:
        assert copies == [(5, 3, 1)]
        assert states[3].item() == 5
        assert states[9].item() == 0
    else:
        assert copies == [(11, 9, 1)]  # negative control: writes another request
        assert states[3].item() == 3
        assert states[9].item() == 11


@pytest.mark.parametrize('owns_runner', [False, True])
def test_plugin_fences_owned_offload_before_native_zero_or_copy(monkeypatch, owns_runner):
    module = runner_module()
    cls = module.NPUModelRunner
    cls._reshape_kv_cache_tensors = lambda self, config, raw, kernel_block_sizes=None: raw
    calls = []
    cls._update_states = lambda self, output: calls.append('native') or 'deferred corrections'
    runner = cls()
    provider = Provider()
    provider._offload_runner = runner if owns_runner else object()
    monkeypatch.setattr(plugin, '_patches', [])
    monkeypatch.setattr(plugin, 'require_runtime', lambda: provider)
    monkeypatch.setattr(state, 'fence_cache_reuse', lambda _: calls.append('fence'))
    from oscar_ascend.integration import cache_release
    monkeypatch.setattr(cache_release, 'prepare_cache_block_copies',
                        lambda _runner, output: calls.append('copy') or output)
    transfer = ModuleType('vllm.distributed.kv_transfer')
    transfer.get_kv_transfer_group = lambda: NS(
        after_native_update_states=lambda *_: calls.append('after'))
    monkeypatch.setitem(sys.modules, transfer.__name__, transfer)
    plugin._patch_runner(module)
    assert runner._update_states(NS(kv_cache_block_copies=[(1, 2)])) == 'deferred corrections'
    assert calls == (['fence', 'copy', 'native', 'after'] if owns_runner else ['copy', 'native'])


def test_missing_native_event_does_not_create_a_stream_dependency():
    state.fence_cache_reuse(NS(num_accepted_tokens_event=None))
