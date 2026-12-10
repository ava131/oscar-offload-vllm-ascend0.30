"""Explicit normal/detailed native-profiler passes for external benchmark traffic.

This diagnostic launcher owns one profiler. The production installer is reused
unchanged; only a derived configuration receives profiler settings.
"""
import argparse
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def output_root(args):
    return (args.log_dir or ROOT / 'logs' / ('kernel-breakdown-' + args.run_id +
        ('-native-' if args.native else '-oscar-') + args.mode)).resolve()


def profiler_config(config, directory, supported=None):
    current = dict(config.get('profiler_config') or {})
    if current.get('profiler') not in (None, 'torch'):
        raise ValueError('kernel breakdown requires the torch native profiler')
    current.update(profiler='torch', torch_profiler_dir=str(directory), torch_profiler_with_stack=False)
    if supported is not None and 'torch_profiler_record_shapes' in supported:
        current['torch_profiler_record_shapes'] = True
    return current


def installed_profiler_fields():
    from vllm.config.profiler import ProfilerConfig
    if dataclasses.is_dataclass(ProfilerConfig):
        return {field.name for field in dataclasses.fields(ProfilerConfig)}
    return set(getattr(ProfilerConfig, 'model_fields', getattr(ProfilerConfig, '__annotations__', {})))


def write_control(directory, command, run):
    atomic(directory / 'control.json', {k:run[k] for k in ('session_id','capture_id')} | {'command':command})


def acknowledgements(directory, run, expected_ranks):
    rows=[]
    for path in sorted(directory.glob('rank-*-pid-*/session-*.json')):
        row=json.loads(path.read_text())
        if row.get('session_id') == run['session_id'] and row.get('capture_id') == run['capture_id']:
            rows.append(row)
    ranks=[r.get('rank') for r in rows]
    if (sorted(ranks) != list(range(expected_ranks)) or any(r.get('status') != 'complete' for r in rows)):
        raise RuntimeError(f'internal diagnostic stop acknowledgements incomplete/failed: ranks={ranks}')
    return [{k:r.get(k) for k in ('rank','pid','status','session_id','capture_id')} for r in rows]


def supervise(root, args, run, config, path, environment, log_dir):
    from tools.service_probe import managed_server, _http
    from tools.profile_report import gauges
    from tools.npu_resources import read_npu_resources, wait_for_release
    detailed = args.mode == 'detailed' and not args.native
    internal = root / 'internal'
    previous=dict(os.environ)
    os.environ.update(environment)
    before=None
    profiler_started=False
    try:
        if detailed:
            subprocess.run([sys.executable,'-m','tools.build_internal_breakdown','--output',str(internal/'build.json'),
                '--log-dir',str(internal/'build-logs'),'--soc',config['soc_version']],check=True)
            os.environ.update(OSCAR_INTERNAL_BREAKDOWN_DIR=str(internal),
                OSCAR_INTERNAL_BREAKDOWN_MANIFEST=str(internal/'build.json'),
                OSCAR_INTERNAL_BREAKDOWN_RUN_ID=run['run_id'],
                OSCAR_INTERNAL_BREAKDOWN_SAMPLES=str(args.samples),
                OSCAR_INTERNAL_BREAKDOWN_MAX_MIB=str(args.max_mib))
            # Idle during startup/capture. The worker start_profile RPC arms it.
            write_control(internal,'idle',run)
        os.environ['OSCAR_PROFILE_SESSION_ID']=run['session_id']
        os.environ['OSCAR_PROFILE_CAPTURE_ID']=run['capture_id']
        # Declare the developer-route switch only when the installed release
        # exposes it. Older releases register profiler routes directly.
        from vllm import envs
        if 'VLLM_SERVER_DEV_MODE' in getattr(envs,'environment_variables',{}):
            os.environ['VLLM_SERVER_DEV_MODE']='1'
        run.update(status='starting',config=config,lifecycle={},resource_release={})
        atomic(root/'kernel-breakdown-run.json',run)
        before=read_npu_resources(config,log_dir=root/'resources')
        with managed_server(config,path,log_dir=log_dir,lifecycle=run['lifecycle'],native=args.native) as server:
            try:
                if detailed:
                    write_control(internal,'start',run)
                _http(server.base_url+'/start_profile',payload={},timeout=args.rpc_timeout)
                profiler_started=True
                run.update(status='profiling',capture_started_wall=time.time())
                atomic(root/'kernel-breakdown-run.json',run)
                print(f'[oscar-breakdown] READY mode={args.mode} run_id={args.run_id}; run benchmark in another terminal.',flush=True)
                print(f'[oscar-breakdown] Finish: bash scripts/profile_kernel_breakdown.sh --finish {root}',flush=True)
                started=time.monotonic(); finish_at=None; stable=0
                while True:
                    server.check_alive()
                    marker=root/'finish.json'
                    finish=json.loads(marker.read_text()) if marker.exists() else {}
                    requested=finish.get('session_id')==run['session_id']
                    if requested and finish_at is None:
                        finish_at=time.monotonic()
                    counters=gauges(_http(server.base_url+'/metrics',timeout=5))
                    empty=all(counters.get(k)==0 for k in ('vllm:num_requests_running','vllm:num_requests_waiting'))
                    stable=stable+1 if requested and empty else 0
                    if stable>=2:
                        break
                    now=time.monotonic()
                    if now-started>args.workload_timeout or finish_at is not None and now-finish_at>args.drain_timeout:
                        raise TimeoutError('benchmark finish/drain deadline exceeded')
                    time.sleep(1)
                run['workload']={'finish_requested':True,'metrics_drained':True,
                    'request_success':'unavailable from profiler','cutoff_wall_time':time.time()}
                if detailed:
                    write_control(internal,'stop',run)
                # Serialized worker RPC flushes an idle worker before shutdown.
                _http(server.base_url+'/stop_profile',payload={},timeout=args.rpc_timeout)
                profiler_started=False
                if detailed:
                    run['internal_acknowledgements']=acknowledgements(internal,run,
                        int(config.get('tensor_parallel_size',4))*int(config.get('pipeline_parallel_size',1)))
                from tools.profile_native import captures, capture_rank
                run['native_captures']=[{'path':str(source),'rank':capture_rank(source),
                    'session_id':run['session_id'],'capture_id':run['capture_id']}
                    for source in captures(root/'profiles')]
                run.update(status='finished',capture_stopped_wall=time.time())
            finally:
                if profiler_started:
                    if detailed:
                        write_control(internal,'stop',run)
                    try:
                        _http(server.base_url+'/stop_profile',payload={},timeout=args.rpc_timeout)
                    except Exception as error:
                        run['stop_error']=str(error)
    except BaseException as error:
        run.update(status='failed',error=f'{type(error).__name__}: {error}')
        print('[oscar-breakdown] '+run['error'],flush=True)
    finally:
        if detailed:
            write_control(internal,'stop',run)
        if before is not None and run.get('lifecycle',{}).get('cleanup_complete'):
            run['resource_release']=wait_for_release(config,before,log_dir=root/'resources')
        atomic(root/'kernel-breakdown-run.json',run)
        os.environ.clear();os.environ.update(previous)
    return 0 if run['status']=='finished' else 1


def main(argv=None):
    from tools.serving_variants import add_offload_option, select_offload
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=('normal','detailed'),default='normal')
    parser.add_argument('--run-id',default='diagnostic')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/target.json')
    parser.add_argument('--native',action='store_true')
    parser.add_argument('--finish',nargs='?',const='',metavar='DIRECTORY')
    parser.add_argument('--log-dir',type=Path)
    parser.add_argument('--samples',type=int,default=8)
    parser.add_argument('--max-mib',type=int,default=64)
    parser.add_argument('--workload-timeout',type=float,default=14400)
    parser.add_argument('--drain-timeout',type=float,default=120)
    parser.add_argument('--rpc-timeout',type=float,default=1800)
    parser.add_argument('--plan',action='store_true')
    add_offload_option(parser)
    args,rest=parser.parse_known_args(argv)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',args.run_id):
        parser.error('--run-id must be a safe 1..64 character label')
    root=Path(args.finish).resolve() if args.finish else output_root(args)
    if args.finish is not None:
        run=json.loads((root/'kernel-breakdown-run.json').read_text())
        if run.get('status')!='profiling':
            parser.error('selected pass is not profiling')
        atomic(root/'finish.json',{'session_id':run['session_id'],'requested_wall':time.time()})
        return 0
    if not 1<=args.samples<=8 or not 1<=args.max_mib<=64 or any(
            not math.isfinite(t) or t<=0 for t in (args.workload_timeout,args.drain_timeout,args.rpc_timeout)):
        parser.error('samples1..8, max-mib1..64 and positive finite deadlines required')
    if '--diagnose-trap' in rest:
        parser.error('trap synchronization cannot be combined with profiling')
    if args.kv_offload:
        parser.error('kernel breakdown requires --no-kv-offload for its local-cache comparison')
    if any(os.environ.get(k) for k in ('OSCAR_PROFILE_CONTROL','OSCAR_TIMER_CONTROL',
            'OSCAR_PASSIVE_TIMING_CONTROL','OSCAR_C16_BREAKDOWN_DIR','OSCAR_INTERNAL_BREAKDOWN_DIR')):
        parser.error('another profiling/timing controller is active')
    original=args.config.read_bytes();config=json.loads(original)
    if config.get('kv_transfer_config') or config.get('oscar_kv_offload',{}).get('enabled'):
        parser.error('kernel breakdown requires the local KV cache')
    config = select_offload(config, False)
    supported=None if args.plan else installed_profiler_fields()
    config['profiler_config']=profiler_config(config,root/'profiles',supported)
    if args.plan:
        print(json.dumps({'mode':args.mode,'run_id':args.run_id,'output':str(root),
            'profiler_config':config['profiler_config'],'kv_offload':config['kv_offload'],'install_args':rest,
            'config_unchanged':True,'native_internal_phases':'unavailable' if args.native else 'bounded detailed pass'},indent=2))
        return 0
    root.mkdir(parents=True,exist_ok=False)
    effective=root/'input-config.json';atomic(effective,config)
    run={'schema_id':'oscar_kernel_breakdown_run_v1','run_id':args.run_id,
         'session_id':uuid.uuid4().hex,'capture_id':uuid.uuid4().hex,
         'mode':args.mode,'native':args.native,'config_sha256':hashlib.sha256(original).hexdigest(),
         'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
         'profiler_fields_supported':sorted(supported),'samples':args.samples,'max_mib':args.max_mib,
         'internal_phases':'unavailable_native_closed_operators' if args.native else 'disabled' if args.mode=='normal' else 'bounded_actor_samples'}
    from tools.install_serve import main as install
    rc=install(['--config',str(effective),'--log-dir',str(root/'service'),*rest],native=args.native,
        serve=lambda *values:supervise(root,args,run,*values))
    print(f'[oscar-breakdown] Analyze existing raw data: python3 -m tools.profile_report {root} --analyze --engine-audit --skip-trace',flush=True)
    if args.mode=='detailed':
        print(f'[oscar-breakdown] Internal phases: python3 -m tools.profile_report {root} --section breakdown --skip-trace',flush=True)
    return rc


if __name__=='__main__':
    sys.exit(main())
