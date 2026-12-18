"""Archive #23-25/#86/#97/#123/#164: TP ownership and numerical regressions.

Native v0.30 QKVParallelLinear replicates KV by rank // replicas. Independent
einsum/dense attention and FP64 fitting references detect wrong broadcasts.
These are host tests, not NPU graph, model-quality or performance evidence.
"""
import copy
import json

import pytest
import torch

from oscar_ascend.tensor_parallel import kv_head_indices
from oscar_ascend.integration.official_math import rotate_inputs, finalize_output, reader_rotation
from tools.target_cli import target_env
from tools.npu_resources import _validate_snapshot, compare_release
from test_official_runtime import workspace, state, Ops
from test_center_runtime import setup_provider
from test_center_rotations import artifact, OPTIONS, NAME
from oscar_ascend.rotations import prepare_device_rotations, validate_artifact


@pytest.mark.parametrize('tp,expected', [
    (1, [(0, 1, 2, 3)]), (2, [(0, 1), (2, 3)]),
    (4, [(0,), (1,), (2,), (3,)]),
    (8, [(0,), (0,), (1,), (1,), (2,), (2,), (3,), (3,)]),
])
def test_native_kv_shards_and_replicas_own_the_correct_constants(tp, expected):
    valid = validate_artifact(artifact(), **OPTIONS)
    for rank, indices in enumerate(expected):
        assert kv_head_indices(4, rank, tp) == indices
        rotation = prepare_device_rotations(valid, device='cpu', testing=True, tp_rank=rank, tp_size=tp)[NAME]
        selected = indices[0] if len(indices) == 1 else list(indices)
        assert torch.equal(rotation.key_transposed.transpose(-1, -2), valid['layers'][NAME]['Rk'][selected])
        assert torch.equal(rotation.inverse_value_transposed, valid['layers'][NAME]['Rv'][selected])
        assert torch.equal(rotation.key_mean, valid['layers'][NAME]['k_mean'][selected])


@pytest.mark.parametrize('heads,rank,tp', [(3,0,2), (3,0,8), (4,2,2), (0,0,2), (4,0,0), (4,True,2)])
def test_invalid_native_head_layout_fails_explicitly(heads, rank, tp):
    with pytest.raises(ValueError): kv_head_indices(heads, rank, tp)


@pytest.mark.parametrize('tp', [1,2,4,8])
def test_devices_and_resource_snapshots_follow_selected_capacity(tp):
    devices = list(range(4, 4 + tp))
    env = target_env({'devices':devices, 'tensor_parallel_size':tp, 'data_parallel_size':1}, base={})
    assert env['ASCEND_RT_VISIBLE_DEVICES'] == ','.join(map(str,devices))
    snapshot = {'devices':devices, 'memory':[
        {'physical_device':physical, 'logical_device':logical, 'free_bytes':1024, 'total_bytes':2048}
        for logical,physical in enumerate(devices)]}
    assert _validate_snapshot(snapshot, devices) is snapshot
    assert compare_release(snapshot, copy.deepcopy(snapshot))['status'] == 'passed'


@pytest.mark.parametrize('devices,tp,dp', [([],2,1), ([4,4],2,1), ([4,-1],2,1), ([4,True],2,1),
                                          ([[4],5],2,1), ([4,5],4,1), ([4,5],2,2), ([4,5],True,1)])
def test_bad_device_placement_is_rejected_before_npu_import(devices,tp,dp):
    with pytest.raises(ValueError): target_env({'devices':devices,'tensor_parallel_size':tp,'data_parallel_size':dp},base={})


@pytest.mark.parametrize('tp,rank', [(1,0),(2,0),(2,1),(8,0),(8,1),(8,6),(8,7)])
def test_runtime_keeps_per_head_tables_and_separate_draft_identity(monkeypatch,tp,rank):
    provider,name,matrices,means = setup_provider(monkeypatch,world=tp,rank=rank)
    provider.config['tensor_parallel_size'] = tp
    prepared = provider._prepare_rotations(256,'cpu')
    indices = kv_head_indices(4,rank,tp)
    selection = indices[0] if len(indices)==1 else list(indices)
    assert torch.equal(provider.bf16_key_rotations[('cpu',256)][name],matrices[selection].bfloat16())
    assert torch.equal(provider.bf16_key_means[('cpu',256)][name],means[selection].bfloat16())
    assert torch.equal(prepared[None].key_transposed,torch.eye(256))
    draft_mean = provider.bf16_key_means[('cpu',256)][None]
    assert draft_mean.shape == ((256,) if len(indices)==1 else (len(indices),256))
    assert torch.count_nonzero(draft_mean)==0


@pytest.mark.parametrize('current_only', [False,True])
@pytest.mark.parametrize('strided', [False,True])
@pytest.mark.parametrize("tp", [1, 2])
def test_grouped_rotation_and_dense_attention_use_each_head(current_only,strided,tp):
    n,h,hk,d = 3,24//tp,4//tp,64
    w = workspace(n=n,h=h,hk=hk,d=d)
    w.centered_key_bf16 = torch.empty_like(w.key_input)
    s = state(w)
    s.rotation_k_bf16 = torch.stack([(-1)**i * torch.eye(d).roll(2*i+1,1) for i in range(hk)]).bfloat16()
    s.rotation_v_bf16 = torch.stack([-(-1)**i * torch.eye(d).roll(2*i+2,1) for i in range(hk)]).bfloat16()
    s.key_mean_bf16 = torch.stack([torch.full((d,), (-1)**i*(i+1)) for i in range(hk)]).bfloat16()
    generator = torch.Generator().manual_seed(713)
    q = torch.randn(n,h,d,generator=generator).bfloat16()
    k = torch.randint(-3,4,(n,hk,d),generator=generator).bfloat16()
    v = torch.randn(n,hk,d,generator=generator).bfloat16()
    if strided:
        q,k,v=(torch.cat((x,torch.zeros_like(x)),dim=1)[:,:x.shape[1]] for x in (q,k,v))
        assert all(not x.is_contiguous() for x in (q,k,v))
    addresses = [buffer.data_ptr() for buffer in (w.query_rot_bf16,w.key_rot_bf16,w.value_rot_bf16,w.centered_key_bf16)]
    qr,kr,vr = rotate_inputs(Ops(),s,q,k,v,torch.arange(n),current_only=current_only)
    centered = (k-s.key_mean_bf16).bfloat16()
    expected_q = torch.einsum('nhgd,hde->nhge',q.view(n,hk,h//hk,d),s.rotation_k_bf16).reshape(n,h,d)
    assert torch.equal(qr,expected_q)
    assert torch.equal(kr,torch.einsum('nhd,hde->nhe',centered,s.rotation_k_bf16))
    assert torch.equal(vr,torch.einsum('nhd,hde->nhe',v,s.rotation_v_bf16))
    from oscar_ascend.integration.official_math import store_rotated
    writes=[]
    class StoreOps(Ops):
        def store_aligned_int2_out(self,rotated_k,rotated_v,window_k,window_v,*args):
            assert torch.equal(rotated_k,torch.einsum('nhd,hde->nhe',centered,s.rotation_k_bf16))
            assert torch.equal(rotated_v,torch.einsum('nhd,hde->nhe',v,s.rotation_v_bf16))
            assert rotated_k.data_ptr()==window_k.data_ptr() and rotated_v.data_ptr()==window_v.data_ptr()
            writes.append(True)
    slots=torch.arange(n)
    store_rotated(StoreOps(),s,k,v,slots,slots,{},rotated_kv=(kr,vr))
    store_rotated(StoreOps(),s,k,v,slots,slots,{})
    assert len(writes)==2
    def dense(query,key,value):
        grouped=query.float().reshape(n,hk,h//hk,d)
        scores=torch.einsum('nhgd,mhd->nhgm',grouped,key.float()) / d**.5
        weights=scores.softmax(-1)
        return torch.einsum('nhgm,mhd->nhgd',weights,value.float()).reshape(n,h,d)
    partial = dense(qr,kr,vr)
    output=torch.empty_like(q)
    # Independent inverse equation checks the sole BF16 round after merging.
    expected_inverse=torch.einsum('nhgd,hed->nhge',partial.bfloat16().view(n,hk,h//hk,d),s.rotation_v_bf16).reshape(n,h,d)
    finalize_output(Ops(),s,partial,torch.zeros(n,h),output)
    assert torch.equal(output,expected_inverse)
    torch.testing.assert_close(output,dense(q,k,v).bfloat16(),atol=0,rtol=0)
    assert addresses == [buffer.data_ptr() for buffer in (w.query_rot_bf16,w.key_rot_bf16,w.value_rot_bf16,w.centered_key_bf16)]
    assert reader_rotation(s).shape==(d,d)  # Reserved reader ABI, no inverse there.


@pytest.mark.parametrize('tp', [1,2,4,8])
def test_install_phases_and_service_receive_same_tp_config(monkeypatch,tmp_path,tp):
    from tools import install_serve
    from tools.phase import PhaseResult
    config=json.loads((install_serve.ROOT/'configs/target.json').read_text())
    model=tmp_path/'model';model.mkdir()
    (model/'config.json').write_text(json.dumps({'architectures':['Qwen3_5ForConditionalGeneration']}))
    devices=list(range(4,4+tp))
    config.update(model=str(model),devices=devices,tensor_parallel_size=tp)
    source=tmp_path/'target.json';source.write_text(json.dumps(config));before=source.read_bytes()
    phases=[]
    def check(path,env):
        effective=json.loads(path.read_text())
        assert effective['tensor_parallel_size']==tp and effective['devices']==devices
        assert effective['rotation_variant']=='perhead_center'
        assert env['ASCEND_RT_VISIBLE_DEVICES']==','.join(map(str,devices))
        assert env['CUDA_VISIBLE_DEVICES']==env['ASCEND_RT_VISIBLE_DEVICES']
    def run_phase(name,command,*,env,log_dir,**kwargs):
        from pathlib import Path
        check(Path(env['OSCAR_TARGET_CONFIG']),env)
        phases.append(name)
        return PhaseResult(name,command,0,0.,False,False,str(log_dir/name),True)
    def serve(effective,path,env,log_dir):
        check(path,env)
        assert phases==list(install_serve.BUILD_PHASES)
        return 0
    monkeypatch.setattr(install_serve,'run_phase',run_phase)
    assert install_serve.main(['--config',str(source),'--log-dir',str(tmp_path/'logs'),
                               '--variant','candidate'],serve=serve)==0
    assert source.read_bytes()==before


@pytest.mark.parametrize('tp', [1,2,4,8])
@pytest.mark.parametrize('offload', [False,True])
def test_candidate_install_plan_uses_configured_tp_and_devices(tmp_path,capsys,tp,offload):
    from tools import install_serve
    config=json.loads((install_serve.ROOT/'configs/target.json').read_text())
    config.update(devices=list(range(tp)),tensor_parallel_size=tp)
    path=tmp_path/'target.json';path.write_text(json.dumps(config))
    flags = [] if offload else ['--no-kv-offload']
    assert install_serve.main(['--plan','--config',str(path),'--variant','candidate',*flags])==0
    plan=json.loads(capsys.readouterr().out)
    argv=plan['vllm_argv']
    assert argv[argv.index('--tensor-parallel-size')+1]==str(tp)
    assert ('--kv-transfer-config' in argv) == offload
    assert plan['target_devices']==list(range(tp))
    assert plan['runtime_selection']['rotation_variant']=='perhead_center'


@pytest.mark.parametrize("entry", ["deploy", "install_serve", "observe_serve"])
def test_launch_plans_reject_insufficient_devices_before_build(tmp_path, entry):
    from importlib import import_module
    launcher = import_module("tools." + entry)
    config = json.loads((launcher.ROOT / "configs/target.json").read_text())
    config.update(devices=[1, 2], tensor_parallel_size=4)
    path = tmp_path / "target.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="requires at least 4"):
        launcher.main(["--plan", "--config", str(path), "--variant", "candidate"])


def calibration_ranks(tp):
    from oscar_ascend.rotation_calibration import OfflineLayerAccumulator
    generator=torch.Generator().manual_seed(208)
    q=torch.randn(37,24,8,generator=generator).bfloat16()
    k=(torch.randn(37,4,8,generator=generator)+torch.arange(4)[None,:,None]).bfloat16()
    v=torch.randn(37,4,8,generator=generator).bfloat16()
    result=[]
    for rank in range(tp):
        indices=list(kv_head_indices(4,rank,tp))
        local=q[:,rank*(24//tp):(rank+1)*(24//tp)]
        accumulator=OfflineLayerAccumulator(head_dim=8,local_kv_heads=len(indices),local_q_heads=24//tp,
                                             token_budget=37,testing=True)
        accumulator.observe(local,k[:,indices],v[:,indices])
        result.append({'rank':rank,'tp_size':tp,'global_q_heads':24,'global_kv_heads':4,
                       'prompt_sha256':'prompt','model_fingerprint':'model','layers':{3:accumulator.export_payload()}})
    return result


def fit_replica_samples(ranks,tp):
    from oscar_ascend.rotation_calibration import fit_checkpoint_pair
    from test_center_calibration import profile
    return fit_checkpoint_pair(ranks,layer_names=[NAME],head_dim=8,model_path='/model',
        model_fingerprint='model',global_q_heads=24,global_kv_heads=4,tp_size=tp,
        prompt_sha256='prompt',max_tokens=128,calibration_profile=profile(),testing=True)


def test_tp8_calibration_merges_query_grams_before_weighted_v_covariance():
    # Same global Q/K/V forward, partitioned as TP1, TP2, TP4 or TP8. An average
    # of normalized replica V covariances does not satisfy this equality.
    reference=fit_replica_samples(calibration_ranks(4),4)
    for tp in (1,2,8):
        fitted=fit_replica_samples(list(reversed(calibration_ranks(tp))),tp)
        for expected,actual in zip(reference,fitted):
            for key in ('rotation','eigenvalues'):
                torch.testing.assert_close(actual['layers'][3][key],expected['layers'][3][key],atol=1e-6,rtol=1e-6)
        assert torch.equal(reference[0]['layers'][3]['k_mean'],fitted[0]['layers'][3]['k_mean'])


@pytest.mark.parametrize('field',['k','v'])
def test_tp8_calibration_rejects_different_replica_rows(field):
    ranks=calibration_ranks(8)
    ranks[1]['layers'][3][field][0,0,0]+=1
    with pytest.raises(ValueError,match='replicated KV calibration rows'):
        fit_replica_samples(ranks,8)
