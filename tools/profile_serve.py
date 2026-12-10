"""Launch the normal service with bounded profiling for external traffic."""
import argparse
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
import time


class Workload:
    """Incremental journal reader; retain incomplete lines for the next poll."""
    def __init__(self):
        self.offsets = {}
        self.registered = set()
        self.completed = set()
        self.failed = set()

    def poll(self, directory):
        for path in directory.glob('*.jsonl'):
            with path.open() as stream:
                stream.seek(self.offsets.get(path, 0))
                while True:
                    position = stream.tell()
                    line = stream.readline()
                    if not line.endswith('\n'):
                        stream.seek(position)
                        break
                    row = json.loads(line)
                    key = (row.get('run_id'), row.get('request_key'))
                    if row.get('event') == 'REQUEST_REGISTERED':
                        self.registered.add(key)
                    if row.get('event') == 'REQUEST_COMPLETE':
                        self.completed.add(key)
                        if row.get('status') not in ('FINISHED_STOPPED', 'FINISHED_LENGTH_CAPPED'):
                            self.failed.add(key)
                self.offsets[path] = stream.tell()

    def drained(self, expected, gauges, scheduler):
        return (len(self.completed) >= expected and not self.registered - self.completed
                and all(gauges.get(k) == 0 for k in
                        ('vllm:num_requests_running', 'vllm:num_requests_waiting'))
                and scheduler.get('jobs') == 0 and scheduler.get('pending_saves') == 0)


def supervise(root, settings, args, config, path, environment, log_dir):
    from tools.service_probe import managed_server, _http
    from tools.npu_resources import read_npu_resources, wait_for_release
    from tools.profile_report import gauges
    from oscar_ascend.serving_profile import atomic
    control = root / 'profile-control.json'
    captures = root / 'profiles'
    previous = dict(os.environ)
    os.environ.update(environment)
    run = dict(status='starting', mode=args.mode, config=config, expected_ranks=4,
               expected_requests=args.expected_requests, run_id=root.name, scene=getattr(args, 'scene', 'accuracy'), lifecycle={}, resource_release={})
    run['source_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    before = None
    work = Workload()
    try:
        atomic(root / 'run.json', run)
        before = read_npu_resources(config, log_dir=root / 'resources')
        with managed_server(config, path, log_dir=log_dir, lifecycle=run['lifecycle'], native=getattr(args, 'native', False)) as server:
            print('[oscar-profile] READY: run your benchmark; completion and reporting are automatic.', flush=True)
            print(f'[oscar-profile] Finish: bash scripts/profile_serve.sh --finish {root}', flush=True)
            started = time.monotonic()
            first = reached = None
            stable = 0
            while True:
                server.check_alive()
                work.poll(log_dir / 'statistics')
                now = time.monotonic()
                if work.registered and first is None:
                    first = now
                if getattr(args, 'scene', 'accuracy') != 'accuracy' and len(work.completed) >= args.expected_requests and reached is None:
                    reached = now
                snapshot = captures / 'scheduler.json'
                scheduler = json.loads(snapshot.read_text()) if snapshot.exists() else {}
                values = gauges(_http(server.base_url + '/metrics', timeout=5))
                manual = getattr(args, 'scene', 'accuracy') == 'accuracy'
                marker = root / 'finish.json'
                finished = marker.exists() and json.loads(marker.read_text()).get('run_id') == run['run_id']
                if manual and finished and reached is None:
                    reached = now
                expected = len(work.registered) if manual and finished else args.expected_requests
                stable = stable + 1 if (not manual or finished) and work.drained(expected, values, scheduler) else 0
                if stable >= 2:
                    break
                if (first is None and now-started > args.idle_timeout or
                    first is not None and now-first > args.workload_timeout or
                    reached is not None and now-reached > args.drain_timeout):
                    raise TimeoutError('workload/drain deadline exceeded')
                time.sleep(1)
            run['workload'] = dict(registered=len(work.registered), completed=len(work.completed),
                                  failed=len(work.failed), cutoff_wall_time=time.time())
            settings['enabled'] = False
            atomic(control, settings)
            _http(server.base_url + '/v1/completions', payload={
                'model': config['served_model_name'], 'prompt': [1], 'max_tokens': 1,
                'stream': False}, timeout=args.drain_timeout)
            acknowledged = [r for r in range(4) if (captures / f'rank{r}' / 'finalized.json').exists()]
            if len(acknowledged) != 4 or not (captures / 'statistics-cutoff.json').exists():
                raise RuntimeError(f'incomplete profiler finalization: ranks={acknowledged}')
            run['status'] = 'finished' if not work.failed else 'partial'
    except BaseException as error:
        run.update(status='partial', error=f'{type(error).__name__}: {error}')
        print('[oscar-profile] ' + run['error'], flush=True)
    finally:
        settings['enabled'] = False
        atomic(control, settings)
        if before is not None and run['lifecycle'].get('cleanup_complete'):
            run['resource_release'] = wait_for_release(config, before, log_dir=root / 'resources')
        atomic(root / 'run.json', run)
        os.environ.clear()
        os.environ.update(previous)
    return 0 if run['status'] == 'finished' else 1


def main(argv=None):
    from tools.install_serve import ROOT, main as install
    from tools.serving_variants import add_offload_option, select_offload
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('--scene', choices=['accuracy'], default='accuracy')
    parser.add_argument('--native', action='store_true')
    parser.add_argument('--finish', type=Path)
    parser.add_argument('--decode-steps', type=int, default=30)
    parser.add_argument('--expected-requests', type=int, default=250)
    parser.add_argument('--mode', choices=['profile', 'control'], default='profile')
    parser.add_argument('--report-mode', choices=['quick', 'full'], default='quick',
                        help='quick: export/report rank 0 without trace attribution; full: analyze all ranks and traces')
    parser.add_argument('--idle-timeout', type=float, default=900)
    parser.add_argument('--workload-timeout', type=float, default=3600)
    parser.add_argument('--drain-timeout', type=float, default=120)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/target.json')
    parser.add_argument('--log-dir', type=Path)
    add_offload_option(parser)
    args, rest = parser.parse_known_args(argv)
    if args.finish:
        from oscar_ascend.serving_profile import atomic
        run = json.loads((args.finish / 'run.json').read_text())
        if run.get('status') != 'starting':
            parser.error('run is not active')
        atomic(args.finish / 'finish.json', {'requested': time.time(), 'run_id': run['run_id']})
        return 0
    if args.native and args.scene != 'accuracy':
        parser.error('--native requires --scene accuracy')
    if args.kv_offload:
        parser.error('managed profiling requires --no-kv-offload to send profiler commands to workers')
    import math
    if args.expected_requests < 1 or any(not math.isfinite(v) or v <= 0 for v in
            (args.idle_timeout, args.workload_timeout, args.drain_timeout)):
        parser.error('request count and timeouts must be positive and finite')
    if '--plan' in rest or '--help' in rest:
        return install(['--config', str(args.config), *rest, '--no-kv-offload'], native=args.native)
    if not 1 <= args.decode_steps <= 120:
        parser.error('--decode-steps must be in 1..120')
    if '--diagnose-trap' in rest:
        parser.error('profiling requires normal graph execution, without --diagnose-trap')
    root = (args.log_dir or ROOT / 'logs' / ('profile-' + uuid.uuid4().hex[:12])).resolve()
    config = json.loads(args.config.read_text())
    if config.get('kv_transfer_config') or config.get('oscar_kv_offload', {}).get('enabled'):
        parser.error('managed profiling requires the local KV cache')
    # The profiling controller uses SchedulerOutput.kv_connector_metadata.
    config = select_offload(config, False)
    if args.workload_timeout == 3600:
        args.workload_timeout = 14400
    root.mkdir(parents=True, exist_ok=False)
    effective = root / 'input-config.json'
    effective.write_text(json.dumps(config, indent=2))
    control = root / 'profile-control.json'
    captures = root / 'profiles'
    settings = dict(enabled=True, scene=args.scene, min_decode_requests=1 if args.scene == 'accuracy' else 24, mode=args.mode, decode_steps=args.decode_steps, output_dir=str(captures))
    control.write_text(json.dumps(settings))
    if any(os.environ.get(k) for k in ('OSCAR_TIMER_CONTROL', 'OSCAR_PASSIVE_TIMING_CONTROL', 'OSCAR_PROFILE_CONTROL')):
        parser.error('another timing controller is already enabled')
    os.environ['OSCAR_PROFILE_CONTROL'] = str(control)
    print(f'[oscar-profile] report_dir={root}', flush=True)
    print('[oscar-profile] Wait for READY, then run the benchmark in another terminal.', flush=True)
    try:
        rc = install(['--config', str(effective), '--log-dir', str(root / 'service'), *rest],
                     serve=lambda *values: supervise(root, settings, args, *values), native=args.native)
    finally:
        from oscar_ascend.serving_profile import atomic
        settings['enabled'] = False
        atomic(control, settings)
        os.environ.pop('OSCAR_PROFILE_CONTROL', None)
        report_command = [sys.executable, '-m', 'tools.profile_report', str(captures), '--analyze']
        if args.report_mode == 'quick':
            report_command += ['--rank', '0', '--skip-trace']
            print('[oscar-profile] Quick report: rank 0 only; trace attribution deferred. All raw captures retained.', flush=True)
        import shlex
        print('[oscar-profile] Offline report: ' + shlex.join(report_command), flush=True)
        print(f'[oscar-profile] Full follow-up: python3 -m tools.profile_report {shlex.quote(str(captures))} --analyze', flush=True)
        status_path = root / 'run.json'
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        stopped = status.get('lifecycle', {}).get('cleanup_complete') is True and status.get('resource_release', {}).get('status') == 'passed'
        if stopped:
            try:
                subprocess.run(report_command, check=True)
            except (subprocess.SubprocessError, OSError) as error:
                print(f'[oscar-profile] analysis incomplete: {error}', flush=True)
                rc = 1
                print('[oscar-profile] Raw data retained. Recover with the offline report command above.', flush=True)
        else:
            print('[oscar-profile] analysis deferred: service cleanup not confirmed', flush=True)
            print('[oscar-profile] Raw data retained; report with --skip-trace after cleanup.', flush=True)
    return rc


if __name__ == '__main__':
    sys.exit(main())
