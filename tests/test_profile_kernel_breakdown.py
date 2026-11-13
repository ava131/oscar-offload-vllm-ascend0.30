from contextlib import contextmanager
import json
from types import SimpleNamespace as NS
import sys
import pytest
from tools import profile_kernel_breakdown as launch


def test_plan_preserves_target_and_reuses_profiler_config(tmp_path,capsys):
    config=tmp_path/'target.json'
    config.write_text(json.dumps({'enable_prefix_caching':True,'speculative_config':{'num_speculative_tokens':3},
        'profiler_config':{'profiler':'torch','torch_profiler_with_stack':True}}))
    before=config.read_bytes()
    assert launch.main(['--config',str(config),'--mode','detailed','--run-id','bs4','--plan'])==0
    data=json.loads(capsys.readouterr().out)
    assert data['mode']=='detailed' and data['config_unchanged']
    assert data['profiler_config']['torch_profiler_with_stack'] is False
    assert config.read_bytes()==before
    assert launch.profiler_config({},tmp_path,{'torch_profiler_record_shapes'})['torch_profiler_record_shapes'] is True
    assert 'torch_profiler_record_shapes' not in launch.profiler_config({},tmp_path,set())


def test_finish_selects_exact_mode_and_session(tmp_path,monkeypatch):
    monkeypatch.setattr(launch,'ROOT',tmp_path)
    root=tmp_path/'logs/kernel-breakdown-bs8-oscar-detailed';root.mkdir(parents=True)
    (root/'kernel-breakdown-run.json').write_text(json.dumps({'status':'profiling','session_id':'right'}))
    assert launch.main(['--mode','detailed','--run-id','bs8','--finish'])==0
    assert json.loads((root/'finish.json').read_text())['session_id']=='right'


@pytest.mark.parametrize('option,value',[('--samples','9'),('--max-mib','65'),('--run-id','../escape')])
def test_invalid_bounds_fail_before_install(option,value):
    with pytest.raises(SystemExit):launch.main([option,value,'--plan'])


@pytest.mark.parametrize('ack',[True,False])
def test_idle_stop_rpc_before_cleanup_and_missing_ack_fails(tmp_path,monkeypatch,ack):
    from tools import service_probe,npu_resources
    args=NS(mode='detailed',native=False,samples=8,max_mib=64,rpc_timeout=20,
            run_id='test',workload_timeout=60,drain_timeout=10)
    run={'run_id':'test','session_id':'session','capture_id':'capture'}
    config={'soc_version':'ascend910b4','tensor_parallel_size':2}
    order=[]
    @contextmanager
    def server(*a,**kw):
        try:
            yield NS(base_url='http://local',check_alive=lambda:None)
        finally:
            order.append('cleanup');kw['lifecycle']['cleanup_complete']=True
    def http(url,**kwargs):
        if url.endswith('/start_profile'):
            assert json.loads((tmp_path/'internal/control.json').read_text())['command']=='start'
            launch.atomic(tmp_path/'finish.json',{'session_id':'session'})
            order.append('start')
        elif url.endswith('/stop_profile'):
            assert json.loads((tmp_path/'internal/control.json').read_text())['command']=='stop'
            order.append('stop')
            if ack:
                for rank in range(2):
                    launch.atomic(tmp_path/f'internal/rank-{rank}-pid-{rank}/session-session.json',
                        dict(session_id='session',capture_id='capture',rank=rank,pid=rank,status='complete'))
        return 'vllm:num_requests_running 0\nvllm:num_requests_waiting 0'
    monkeypatch.setattr(service_probe,'managed_server',server)
    monkeypatch.setattr(service_probe,'_http',http)
    monkeypatch.setattr(npu_resources,'read_npu_resources',lambda *a,**k:{})
    monkeypatch.setattr(npu_resources,'wait_for_release',lambda *a,**k:{'status':'passed'})
    monkeypatch.setattr(launch.subprocess,'run',lambda *a,**k:None)
    monkeypatch.setattr(launch.time,'sleep',lambda *a:None)
    monkeypatch.setitem(sys.modules,'vllm',NS(envs=NS(environment_variables={})))
    rc=launch.supervise(tmp_path,args,run,config,tmp_path/'config.json',{},tmp_path/'service')
    assert rc==(0 if ack else 1)
    assert order==['start','stop','cleanup']
    assert run['resource_release']['status']=='passed'


def test_ack_rejects_duplicate_rank_even_same_capture(tmp_path):
    for pid in range(2):
        launch.atomic(tmp_path/f'rank-0-pid-{pid}/session-a.json',dict(session_id='a',capture_id='b',rank=0,status='complete'))
    with pytest.raises(RuntimeError):launch.acknowledgements(tmp_path,dict(session_id='a',capture_id='b'),2)
