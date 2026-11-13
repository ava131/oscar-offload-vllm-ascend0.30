import json
from tools.profile_breakdown import evidence,lines


def fixture(tmp_path):
    path=tmp_path/'internal/rank-0-pid-1/session-a.json';path.parent.mkdir(parents=True)
    node=dict(op='cluster4',mode='graph',site_id='layer.1',source_sha256='f'*64,counters_valid=True,
        actors=[dict(sample=0,core=0,engine='AIC',total_ticks=10,phase_ticks={'qk':5,'pv':3},phase_counts={},other_ticks=2)],issues=[])
    data=dict(schema_id='oscar_internal_cycles_v1',session_id='a',capture_id='b',rank=0,pid=1,
        status='complete',source_sha256='e'*64,clock_hz=50000000,nodes=[node])
    path.write_text(json.dumps(data))
    return path,data


def test_explicit_link_closure_filters_and_no_invented_overhead(tmp_path):
    fixture(tmp_path)
    result=evidence(tmp_path,dict(session_id='a',capture_id='b'))
    assert result['nodes'][0]['counters_valid']
    text='\n'.join(lines(result,kernel='cluster4',call='layer.1',actor='AIC'))
    assert 'phase_work_share' in text and 'unavailable' in text
    assert 'NODE ' not in '\n'.join(lines(result,kernel='missing'))
    assert not evidence(tmp_path,dict(session_id='different',capture_id='b'))['nodes']


def test_bad_counters_and_unknown_schema_are_not_valid(tmp_path):
    path,data=fixture(tmp_path)
    data['nodes'][0]['actors'][0]['total_ticks']=11;path.write_text(json.dumps(data))
    result=evidence(tmp_path,dict(session_id='a',capture_id='b'))
    assert not result['nodes'][0]['counters_valid']
    data['schema_id']='other';path.write_text(json.dumps(data))
    assert not evidence(tmp_path,dict(session_id='a',capture_id='b'))['nodes']


def test_real_backend_flush_schema_is_consumed_without_device(tmp_path):
    """Exercise the production decoder/flush->report ABI with a synthetic bank."""
    from types import SimpleNamespace as NS
    from oscar_ascend.internal_breakdown import Observer
    from oscar_ascend.internal_breakdown_schema import bank_words, STATE_WORDS, HEADER_WORDS, PHASES, RECORD_WORDS
    raw=[0]*bank_words(1);raw[0:2]=[1,1]
    start=STATE_WORDS
    raw[start:start+10]=[0x4f534349,1,0,0,0,-1,10,8,0,1]
    raw[start+12:start+21]=[20,30,1,3,2,1,len(PHASES),RECORD_WORDS,1]
    raw[start+HEADER_WORDS]=8;raw[start+HEADER_WORDS+1]=1
    observer=Observer.__new__(Observer)
    observer.banks={('cluster4','graph'):NS(cpu=lambda:NS(tolist=lambda:raw))}
    observer.samples=1;observer.epoch=1;observer.nodes={3:dict(node_id=3,op='cluster4',mode='graph')}
    observer.build={'generation':{'operator_sources':{'cluster4':{'source':'kernel.cpp','source_sha256':'f'*64}}},
        'source_sha256':{'kernel.cpp':'f'*64},'signature':'a'*64}
    observer.rank=0;observer.pid=1;observer.run_id='fixture';observer.pool_bytes=len(raw)*8
    observer.session=dict(session_id='a',capture_id='b');observer.errors=[];observer.directory=tmp_path/'internal'
    produced=observer.flush()
    assert produced['status']=='complete'
    result=evidence(tmp_path,dict(session_id='a',capture_id='b'))
    node,=result['nodes']
    assert node['site_id']=='node-3' and node['counters_valid']
    text='\n'.join(lines(result,actor='AIC'))
    assert 'PHASE_PER_ACTOR' in text and '"mean_us":0.16' in text
