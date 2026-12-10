"""#37-49/#157/#163: ordered CPU queue counterexample for native source reuse.

Model device queues and event cutoffs, not NPU performance or kernel execution.
The production tracker and committed-position calculation run unchanged.
"""
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.offload.state import WorkerCheckpointTracker, committed_position
from oscar_ascend.offload import state as checkpoint_state


class Queue:
    def __init__(self):
        self.ops = []
        self.done = 0

    def drain(self, end):
        while self.done < end:
            operation = self.ops[self.done]
            self.done += 1
            operation()


class Event:
    def __init__(self, queue, *, drop_extension=False):
        self.queue = queue
        self.end = 0
        self.records = 0
        self.drop_extension = drop_extension

    def record(self):
        self.records += 1
        if not self.drop_extension or self.records == 1:
            self.end = len(self.queue.ops)

    def synchronize(self):
        self.queue.drain(self.end)


class Tensor:
    def __init__(self, queue, getter):
        self.queue = queue
        self.getter = getter

    def __getitem__(self, index):
        return Tensor(self.queue, lambda: self.getter()[index])

    def detach(self):
        return self

    def clone(self):
        data = []
        self.queue.ops.append(lambda: data.extend(list(self.getter())))
        return Tensor(self.queue, lambda: data)

    def item(self):
        return self.getter()


@pytest.mark.parametrize('drop_extension', [False, True])
def test_native_input_reuse_waits_for_offload_cursor_clones(monkeypatch, drop_extension):
    queue = Queue()
    base = [100]
    accepted = [2]
    ready = Event(queue, drop_extension=drop_extension)
    ready.record()  # original native postprocess records before custom tracking
    runner = NS(device=NS(type='cpu'), cache_config=NS(mamba_cache_mode='none'),
        input_batch=NS(req_ids=['r']),
        num_computed_tokens=Tensor(queue, lambda: base),
        num_accepted_tokens=NS(gpu=Tensor(queue, lambda: accepted)),
        num_accepted_tokens_event=ready, requests={'r': NS(block_ids=([1],))})
    monkeypatch.setattr(torch.cpu, 'Event', lambda: Event(queue), raising=False)
    tracker = WorkerCheckpointTracker()
    tracker.record_step(runner, NS(num_scheduled_tokens={'r': 4},
        scheduled_spec_decode_tokens={'r': [1, 2, 3]}), generations={'r': 1}, step_id=1)
    # Same dependency as pinned _prepare_inputs: wait native event, overwrite
    # reusable device counters, then allow the old bookkeeping stream to run.
    ready.synchronize()
    base[:] = [102]
    accepted[:] = [4]
    record = tracker._records['r']
    record.ready_event.synchronize()
    saved_position = committed_position(record.base.item(), record.scheduled,
                                         record.speculative, record.accepted.item())
    if drop_extension:
        assert saved_position == 106  # negative control: snapshots future counters
    else:
        assert saved_position == 102
    assert ready.records == 2
    columns = []
    monkeypatch.setattr(checkpoint_state, 'copy_canonical_mamba',
        lambda _runner, _blocks, _running, accepted, **_: columns.append(accepted) or ())
    checkpoint = tracker.resolve(runner, NS(request_id='r', generation=1,
        mamba_mode='none', num_computed_hint=100))
    assert checkpoint.committed_tokens == saved_position
    assert columns == ([4] if drop_extension else [2])
