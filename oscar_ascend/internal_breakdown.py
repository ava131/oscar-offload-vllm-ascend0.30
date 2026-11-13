"""Independent, opt-in diagnostic process. Never duplicate live KV mutations.

All banks and selectors have stable addresses before graph capture. Counters
sample bounded invocations separately per actor/operator/execution mode.
"""
from __future__ import annotations
import atexit
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time

from .internal_breakdown_schema import (SCHEMA_ID,CLOCK_HZ,CLOCK_SOURCE,PHASES,
                                       bank_words,decode_bank)

_observer=None
_libs=[]


def requested():
    return bool(os.environ.get('OSCAR_INTERNAL_BREAKDOWN_DIR'))


def _atomic(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,allow_nan=False));temp.replace(path)


def _id(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9_.-]{1,100}',value):
        raise ValueError('diagnostic session/capture IDs must be safe nonempty identifiers')
    return value


def load_build():
    path=Path(os.environ['OSCAR_INTERNAL_BREAKDOWN_MANIFEST'])
    receipt=json.loads(path.read_text())
    if receipt.get('status')!='built' or receipt.get('schema_id')!=SCHEMA_ID or receipt.get('soc')!='ascend910b4':
        raise RuntimeError('diagnostic build schema/SoC mismatch')
    root=Path(__file__).resolve().parents[1]
    for source,expected in receipt['source_sha256'].items():
        p=root/source
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f'diagnostic source changed after build: {source}')
    import torch
    for key in ('kernel_library','library'):
        p=Path(receipt[key])
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=receipt[key+'_sha256']:
            raise RuntimeError(f'diagnostic library identity mismatch: {p}')
        torch.ops.load_library(str(p))
    lib=torch.library.Library('oscar_internal_ops','IMPL','Meta')
    for name in receipt['generation']['operators']:
        lib.impl(name,lambda *args,**kwargs:None)
    _libs.append(lib)
    return receipt


class Observer:
    def __init__(self):
        import torch
        from .diagnostic_timer import _rank
        self.torch=torch;self.rank=_rank();self.pid=os.getpid();self.lock=threading.RLock()
        self.directory=Path(os.environ['OSCAR_INTERNAL_BREAKDOWN_DIR']).resolve()
        self.samples=int(os.environ.get('OSCAR_INTERNAL_BREAKDOWN_SAMPLES','8'))
        self.words=bank_words(self.samples)
        self.max_bytes=int(os.environ.get('OSCAR_INTERNAL_BREAKDOWN_MAX_MIB','64'))*1024**2
        if not 0<self.max_bytes<=64*1024**2:raise ValueError('diagnostic pool limit must be in (0,64] MiB')
        self.build=load_build();self.operators=set(self.build['generation']['operators'])
        self.device=torch.device('npu',torch.npu.current_device())
        needed=(len(self.operators)*2*self.words+16)*8
        if needed>self.max_bytes:raise RuntimeError(f'diagnostic counters need {needed} bytes, cap={self.max_bytes}')
        self.banks={(name,mode):torch.zeros(self.words,dtype=torch.int64,device=self.device)
                    for name in sorted(self.operators) for mode in ('eager','graph')}
        self.selectors={mode:torch.zeros(8,dtype=torch.int64,device=self.device) for mode in ('eager','graph')}
        self.pool_bytes=needed;self.epoch=0;self.batch=0;self.session=None;self.mode='eager'
        self.nodes={};self.node_keys={};self.stream=None;self.control_key=None;self.errors=[]
        self.run_id=os.environ.get('OSCAR_INTERNAL_BREAKDOWN_RUN_ID')
        atexit.register(self.close)

    def _stream(self):
        current=self.torch.npu.current_stream()
        identity=int(current.npu_stream)
        if self.stream is None:self.stream=identity
        if self.stream!=identity:
            raise RuntimeError('internal diagnostics require one submission stream; concurrent stream sampling is unsupported')
        return current

    def _publish(self,enabled):
        # Model-step fills share the checked submission stream. Control RPC
        # fills are fenced by device synchronization on both sides in control().
        # No mutable pinned host staging is reused before DMA completion.
        for selector in self.selectors.values():
            for index,value in enumerate((self.epoch,int(enabled),self.samples,self.batch)):
                selector[index:index+1].fill_(value)

    def control(self,command,session_id,capture_id):
        with self.lock:
            session_id=_id(session_id);capture_id=_id(capture_id)
            if command=='start':
                if self.session:
                    if (self.session['session_id'],self.session['capture_id'])==(session_id,capture_id):return
                    raise RuntimeError('cannot start an overlapping internal diagnostic session')
                self.torch.npu.synchronize(self.device)
                self.epoch+=1;self.batch=0
                # Control RPC and warmup streams need not be the model stream.
                # Drain both sides of publication before accepting submissions.
                self.stream=None
                try:
                    self._publish(True)
                    self.torch.npu.synchronize(self.device)
                except BaseException:
                    self._publish(False)
                    self.torch.npu.synchronize(self.device)
                    raise
                self.session=dict(session_id=session_id,capture_id=capture_id,started_wall_time=time.time())
            elif command=='stop':
                if not self.session:return
                if (self.session['session_id'],self.session['capture_id'])!=(session_id,capture_id):
                    raise RuntimeError('diagnostic stop session/capture mismatch')
                self.torch.npu.synchronize(self.device)
                self._publish(False)
                self.torch.npu.synchronize(self.device)
                try:self.flush()
                finally:
                    self.session=None
                    self.stream=None
            else:raise ValueError(f'unknown internal diagnostic command {command}')

    def poll(self):
        path=self.directory/'control.json'
        if not path.is_file():return
        command=json.loads(path.read_text())
        if command.get('command')=='idle':return
        key=(command.get('command'),command.get('session_id'),command.get('capture_id'))
        if key!=self.control_key:
            self.control(*key);self.control_key=key

    def begin_step(self,output=None):
        self.poll()
        if self.session:
            self._stream()
            self.batch+=1;self._publish(True)

    def end_step(self,error=None):
        if error is not None:
            self.errors.append(f'{type(error).__name__}: {error}')
            if self.session:
                # Device context may be poisoned; do not conceal original error.
                try:self.close()
                except BaseException:pass
        else:self.poll()

    @contextmanager
    def graph_scope(self,active,descriptor=None):
        previous=self.mode
        if active:self.mode='graph'
        try:yield
        finally:self.mode=previous

    def route(self,name,args):
        # Warmup capture may use a private capture stream; its counter selector
        # is disabled. Recording submission and replays use one checked stream.
        if self.session is not None:self._stream()
        mode=self.mode
        # Tensor storage identities distinguish graph nodes/layers without
        # reading any tensor values. Eager repeated sites retain one identity.
        tensors=[a for a in args if isinstance(a,self.torch.Tensor)]
        key=(name,mode,tuple((int(a.data_ptr()),tuple(a.shape)) for a in tensors))
        node=self.node_keys.get(key)
        if node is None:
            if len(self.nodes)>=65536:
                raise RuntimeError('internal diagnostic node metadata limit exceeded (65536)')
            node=len(self.nodes)+1;self.node_keys[key]=node
            self.nodes[node]=dict(node_id=node,op=name,mode=mode,
                shapes=[list(a.shape) for a in tensors],dtypes=[str(a.dtype) for a in tensors])
        return getattr(self.torch.ops.oscar_internal_ops,name)(
            *args, diag_ticks=self.banks[name,mode],
            diag_selector=self.selectors[mode], diag_node=node)

    def flush(self):
        rows=[];banks=[]
        for (name,mode),bank in self.banks.items():
            decoded=decode_bank(bank.cpu().tolist(),self.samples,self.epoch)
            by_node={}
            for actor in decoded['actors']:
                node=self.nodes.get(actor['node_id'])
                if node is None or node['op']!=name or node['mode']!=mode:
                    decoded['issues'].append('counter node identity does not match operator/mode bank')
                    decoded['counters_valid']=False
                by_node.setdefault(actor['node_id'],[]).append(actor)
            source=self.build['generation']['operator_sources'][name]
            banks.append(dict(op=name,mode=mode,coverage=decoded['coverage'],issues=decoded['issues']))
            for node_id,actors in by_node.items():
                rows.append(dict(op=name,family=name,mode=mode,node_id=node_id,
                    site_id=f'node-{node_id}',source=source['source'],source_sha256=source['source_sha256'],
                    actors=actors,counters_valid=decoded['counters_valid'],issues=decoded['issues'],
                    sample_semantics=decoded['sample_semantics'],coverage='sampled_actors',
                    actor_set_complete=False,actor_set_limit='independent per-actor caps; complete invocation sets unavailable'))
        issues=[issue for bank in banks for issue in bank['issues']]
        if not rows:issues.append('no sampled actor records; internal coverage unavailable')
        result=dict(schema_id=SCHEMA_ID,status='failed' if self.errors or issues else 'complete',
            rank=self.rank,pid=self.pid,run_id=self.run_id,**self.session,finished_wall_time=time.time(),
            epoch=self.epoch,pool_bytes=self.pool_bytes,samples_per_actor=self.samples,
            source_sha256=self.build['source_sha256'],build_signature=self.build['signature'],
            clock_hz=CLOCK_HZ,clock_source=CLOCK_SOURCE,timebase_check='no per-kernel Event bound; raw ticks only until joined',
            timing_kind='completion-instrumented diagnostic actor intervals; not production wall time',
            aggregation='same-actor exclusive accounting; never sum cores, ranks, or independent phase maxima',
            nodes=rows,banks=banks,node_manifest=[self.nodes[n] for n in sorted({r['node_id'] for r in rows}) if n in self.nodes],
            errors=self.errors,issues=issues,
            unavailable=self.build['generation'].get('unavailable',[]))
        target=self.directory/f'rank-{self.rank}-pid-{self.pid}'/f'session-{self.session["session_id"]}.json'
        _atomic(target,result)
        print(f'[oscar-internal] rank={self.rank} status={result["status"]} records={sum(len(r["actors"]) for r in rows)} path={target}',flush=True)
        if result['status']=='failed':raise RuntimeError(f'internal diagnostic capture invalid: {target}')
        return result

    def close(self):
        if self.session:
            session=dict(self.session)
            try:self.control('stop',session['session_id'],session['capture_id'])
            except BaseException as error:
                target=self.directory/f'rank-{self.rank}-pid-{self.pid}'/f'session-{session["session_id"]}.json'
                # Preserve invalid raw evidence already written by flush().
                existing=json.loads(target.read_text()) if target.is_file() else {}
                _atomic(target,dict(existing,schema_id=SCHEMA_ID,status='failed',rank=self.rank,pid=self.pid,**session,error=str(error)))
                self.session=None
                raise


def observer():
    global _observer
    if _observer is None:_observer=Observer()
    return _observer


class OpsProxy:
    def __init__(self,original):self.original=original;self.observer=observer();self.cache={}
    def __getattr__(self,name):
        if name in self.observer.operators:
            if name not in self.cache:self.cache[name]=lambda *args:self.observer.route(name,args)
            return self.cache[name]
        if name.startswith('attention_cv_official'):
            raise RuntimeError(f'active CV operator lacks internal diagnostic clone: {name}')
        return getattr(self.original,name)


def wrap_ops(original):
    return OpsProxy(original) if requested() else original
