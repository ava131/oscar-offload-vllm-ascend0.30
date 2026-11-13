"""Host-only diagnostic ABI/lifecycle tests; not NPU timing acceptance."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import threading

import pytest

from oscar_ascend import internal_breakdown as internal, plugin
from oscar_ascend.internal_breakdown_schema import (
    ACTORS, HEADER_WORDS, MAX_SAMPLES, PHASES, RECORD_WORDS,
    STATE_WORDS, bank_words, decode_bank,
)

ROOT=Path(__file__).resolve().parents[1]


def raw_bank(actor=0, mixed=True, samples=8, node=1):
    raw=[0]*bank_words(samples)
    base=actor*(STATE_WORDS+MAX_SAMPLES*RECORD_WORDS)
    core,engine,lane=(actor//3,actor%3,actor%3-1) if mixed else (actor,1,0)
    raw[base:base+2]=[3,1]
    start=base+STATE_WORDS
    raw[start:start+HEADER_WORDS]=[0x4f534349,1,actor,engine,core,lane,100,80,0,1,
                                  2,0,1000,1100,3,node,4,samples,len(PHASES),RECORD_WORDS,int(mixed),0,0,0]
    raw[start+HEADER_WORDS:start+HEADER_WORDS+2]=[80,1]
    return raw


@pytest.mark.parametrize('actor,mixed',[(0,True),(1,True),(2,True),(95,True),(0,False),(63,False),(95,False)])
def test_actor_accounting_and_fixed_graph_stride(actor,mixed):
    for cap in (1,8):
        result=decode_bank(raw_bank(actor,mixed,cap),cap,3)
        assert result['counters_valid'] and result['actors'][0]['other_ticks']==20
        assert result['actors'][0]['core']==(actor//3 if mixed else actor)
    assert bank_words(1)==bank_words(8)
    assert bank_words()*8*22<64*1024**2


@pytest.mark.parametrize('offset,value',[(0,0),(2,2),(3,8),(4,100),(5,3),(6,0),(7,81),(8,1),
                                       (9,0),(11,1),(13,1101),(14,5),(15,0),(17,9),(18,39),(20,5)])
def test_invalid_counter_header_never_claims_valid(offset,value):
    raw=raw_bank();raw[STATE_WORDS+offset]=value
    result=decode_bank(raw,8,3)
    assert not result['counters_valid'] and result['issues']
    assert result['actors'], 'invalid raw records must remain available'


def test_empty_bank_and_invalid_sample_limits():
    result=decode_bank([0]*bank_words(),8,1)
    assert not result['counters_valid'] and result['coverage']=='not_observed'
    for cap in (0,9,True,1.5):
        with pytest.raises(ValueError):bank_words(cap)


@pytest.fixture(scope='module')
def generated(tmp_path_factory):
    spec=importlib.util.spec_from_file_location('diag_generator',ROOT/'csrc/experiments/internal_breakdown/generate.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    target=tmp_path_factory.mktemp('internal-generated')
    return module.generate(target),target


def test_generated_clones_cover_current_kernel_routes(generated):
    data,target=generated
    assert len(data['sources'])==9 and len(data['operators'])==11
    assert len(set(data['operators']))==11
    for name in ('attention_cv_official_decode_out','attention_cv_official_decode_q1_out',
                 'attention_cv_official_pipeline_cluster4_out','attention_cv_official_resident_cluster4_out',
                 'attention_cv_official_pipeline_cluster16_out','prepare_official_attention_tasks_out'):
        assert name in data['operators']
        assert data['operator_sources'][name]['source_sha256']
    for source in data['sources']:
        text=Path(source['generated']).read_text()
        assert 'op.timer.Start(' in text and 'op.timer.Finish()' in text
        assert 'diagTicks' in text and source['source_sha256'] in text
        if 'attention_cv' in source['source']:
            for stage in ('diagLoad.Stop()', 'diagMask.Stop()', 'diagTiling.Stop()', 'diagAlpha.Stop()',
                          'oscar_internal::SoftmaxCompute','oscar_internal::CrossWait'):
                assert stage in text
    bindings='\n'.join(Path(p).read_text() for p in data['bindings'])
    assert 'TORCH_LIBRARY_FRAGMENT(oscar_internal_ops' in bindings
    assert 'diagTicks.numel()==96*(8+8*128)' in bindings
    assert 'Tensor(z!) diag_ticks, Tensor diag_selector, int diag_node' in bindings
    assert 'status_guard' not in '\n'.join(data['kernels'])


def lightweight_observer(tmp_path):
    value=internal.Observer.__new__(internal.Observer)
    value.directory=tmp_path;value.lock=threading.RLock();value.control_key=None
    value.session=None;value.epoch=0;value.batch=0;value.mode='eager';value.stream=None
    value.device='npu:0';value.errors=[]
    value.events=[]
    value.torch=SimpleNamespace(npu=SimpleNamespace(synchronize=lambda d:value.events.append('sync'),
                current_stream=lambda:SimpleNamespace(npu_stream=7)))
    value._publish=lambda enabled:value.events.append(('enable',enabled))
    value.flush=lambda:value.events.append('flush')
    return value


def test_idle_start_stop_does_not_need_another_batch(tmp_path):
    value=lightweight_observer(tmp_path)
    (tmp_path/'control.json').write_text(json.dumps({'command':'idle'}))
    value.begin_step()
    assert value.events==[] and value.session is None
    value.control('start','session','capture')
    assert value.events==['sync',('enable',True),'sync']
    with pytest.raises(RuntimeError,match='mismatch'):value.control('stop','session','other')
    value.control('stop','session','capture')
    assert value.events[-3:]==[('enable',False),'sync','flush'] and value.session is None


def test_modes_and_stream_safety(tmp_path):
    value=lightweight_observer(tmp_path)
    with value.graph_scope(True):
        assert value.mode=='graph'
    assert value.mode=='eager'
    value._stream();value.torch.npu.current_stream=lambda:SimpleNamespace(npu_stream=9)
    with pytest.raises(RuntimeError,match='one submission stream'):value._stream()


def test_control_stream_is_not_submission_stream(tmp_path):
    value=lightweight_observer(tmp_path)
    value.stream=1  # stale warmup identity from older observer lifecycle
    value.control('start','s','c')  # RPC stream 7
    assert value.stream is None
    value.torch.npu.current_stream=lambda:SimpleNamespace(npu_stream=9)
    value.begin_step()
    assert value.stream==9
    value.torch.npu.current_stream=lambda:SimpleNamespace(npu_stream=10)
    with pytest.raises(RuntimeError,match='one submission stream'):value.begin_step()
    value.control('stop','s','c')  # control stream 10 is allowed after draining
    assert value.events[-4:]==['sync',('enable',False),'sync','flush']
    assert value.stream is None


def test_failed_publication_does_not_install_session(tmp_path):
    value=lightweight_observer(tmp_path)
    def publish(enabled):
        value.events.append(('enable',enabled))
        if enabled:raise RuntimeError('publication failed')
    value._publish=publish
    with pytest.raises(RuntimeError,match='publication failed'):value.control('start','s','c')
    assert value.session is None
    assert value.events[-2:]==[('enable',False),'sync']


@pytest.mark.parametrize('boolean_api',[True,False])
def test_worker_idle_rpc_and_stop_finally(tmp_path,monkeypatch,boolean_api):
    plugin.unregister()
    events=[]
    diagnostic=SimpleNamespace(directory=tmp_path,control=lambda *args:events.append(args))
    monkeypatch.setenv('OSCAR_INTERNAL_BREAKDOWN_DIR',str(tmp_path))
    monkeypatch.setattr(internal,'observer',lambda:diagnostic)
    class Worker:pass
    if boolean_api:
        Worker.profile=lambda self,is_start=True,profile_prefix=None:events.append(('native',is_start))
    else:
        Worker.start_profile=lambda self:events.append(('native',True))
        Worker.stop_profile=lambda self:events.append(('native',False))
    plugin._patch_internal_profile_rpc(SimpleNamespace(NPUWorker=Worker))
    worker=Worker()
    def invoke(start):
        return worker.profile(start) if boolean_api else (worker.start_profile() if start else worker.stop_profile())
    (tmp_path/'control.json').write_text(json.dumps({'command':'start','session_id':'s','capture_id':'c'}))
    invoke(True)
    assert events==[('native',True),('start','s','c')]
    (tmp_path/'control.json').write_text(json.dumps({'command':'stop','session_id':'s','capture_id':'c'}))
    invoke(False)
    assert events[-2:]==[('stop','s','c'),('native',False)]
    (tmp_path/'control.json').write_text('{broken')
    with pytest.raises(ValueError):invoke(False)
    assert events[-1]==('native',False)
    with pytest.raises(ValueError):invoke(True)
    assert events[-2:]==[('native',True),('native',False)]
    plugin.unregister()


def test_flush_sidecar_per_node_identity_and_report_join(tmp_path):
    from tools.profile_breakdown import evidence
    value=lightweight_observer(tmp_path/'internal')
    value.rank=0;value.pid=123;value.run_id='r';value.epoch=3;value.samples=8;value.pool_bytes=bank_words()*8
    value.session=dict(session_id='s',capture_id='c');value.errors=[]
    value.nodes={1:dict(node_id=1,op='op',mode='graph')}
    value.build={'source_sha256':{'kernel.cpp':'a'*64},'signature':'build',
                 'generation':{'operator_sources':{'op':{'source':'kernel.cpp','source_sha256':'a'*64}}}}
    class Bank:
        def cpu(self):return self
        def tolist(self):return raw_bank()
    value.banks={('op','graph'):Bank()}
    result=internal.Observer.flush(value)
    assert result['nodes'][0]['site_id']=='node-1'
    assert result['nodes'][0]['actor_set_complete'] is False
    joined=evidence(tmp_path,{'session_id':'s','capture_id':'c'})
    assert joined['nodes'][0]['counters_valid']


def test_disabled_wrapper_does_no_work(monkeypatch):
    monkeypatch.delenv('OSCAR_INTERNAL_BREAKDOWN_DIR',raising=False)
    source=object()
    assert internal.wrap_ops(source) is source


def test_fake_graph_replays_fixed_buffers_without_duplicate_store(tmp_path,monkeypatch):
    value=lightweight_observer(tmp_path)
    class Tensor:
        shape=(4,256);dtype='bfloat16'
        def data_ptr(self):return 1234
    cache=Tensor();mutations=[];launches=[]
    def diagnostic(*args, **kwargs):
        mutations.append(args[0]);launches.append((args, kwargs))
    value.torch.Tensor=Tensor
    value.torch.ops=SimpleNamespace(oscar_internal_ops=SimpleNamespace(store_aligned_int2_out=diagnostic))
    name='store_aligned_int2_out'
    value.operators={name};value.banks={(name,'graph'):object(),(name,'eager'):object()}
    value.selectors={'graph':object(),'eager':object()};value.nodes={};value.node_keys={}
    monkeypatch.setattr(internal,'observer',lambda:value)
    class Production:
        def store_aligned_int2_out(self,*args):raise AssertionError('production twin must not execute')
    proxy=internal.OpsProxy(Production())
    with value.graph_scope(True):proxy.store_aligned_int2_out(cache)
    captured=launches[-1]
    assert captured[1]['diag_ticks'] is value.banks[name,'graph']
    assert captured[1]['diag_selector'] is value.selectors['graph']
    # Fake native graph replays retain the captured addresses and node ID.
    for _ in range(2):diagnostic(*captured[0], **captured[1])
    assert len(mutations)==3 and all(args[1] == captured[1] for args in launches)
    proxy.store_aligned_int2_out(cache)
    assert len(mutations)==4 and launches[-1][1]['diag_ticks'] is value.banks[name,'eager']
    assert launches[-1][1]['diag_node']!=captured[1]['diag_node']


def test_all_generated_schemas_register_and_prepare_defaults_dispatch(generated):
    import torch
    from tools.build_internal_breakdown import validate_schemas
    data, _ = generated
    schemas = validate_schemas(data)
    lib = torch.library.Library('oscar_diag_schema_regression', 'DEF')
    for schema in schemas:
        lib.define(schema)
    calls=[]
    def prepare(*args, **kwargs):
        calls.append((args, kwargs))
    lib.impl('prepare_official_attention_tasks_out', prepare, 'CPU')
    tensor=torch.empty(0)
    op=torch.ops.oscar_diag_schema_regression.prepare_official_attention_tasks_out
    op(tensor,tensor,tensor,tensor,tensor,4,1,64,256,1,
       diag_ticks=tensor,diag_selector=tensor,diag_node=7)
    assert calls[-1][1]['diag_node']==7
    op(tensor,tensor,tensor,tensor,tensor,4,1,64,256,1,None,False,
       diag_ticks=tensor,diag_selector=tensor,diag_node=8)
    assert len(calls)==2 and calls[-1][1]['diag_node']==8
