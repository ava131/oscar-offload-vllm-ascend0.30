"""Actual CANN CPU-debug ablations against finite kernels; never a timing run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import torch

from csrc.experiments.cluster_finite_20261112.run_cpu import fixture as finite_fixture, current_fault_checks
from csrc.experiments.official_math_20261021.fixture import golden, dump
from tools.phase import atomic_json, run_phase

ACTUAL_EXPORTS = ('tasks.bin', 'partial.bin', 'lse.bin', 'status.bin',
                  'cluster_stats.bin', 'output.bin', 'output_lse.bin')


def fixture(folder, family, *, full=False, fault=None, cores=16):
    finite_fixture(folder, family, full=full, fault=None if fault == 'query' else fault, cores=cores)
    if fault == 'query':
        value = torch.load(folder / 'fixture.pt', weights_only=False)
        data = value['cpu'];data['qr'][22, 0, 255] = float('nan')
        hk = 2 if family == 'c4' else 1
        data['required_status_checks'] = torch.tensor([[21 * hk * 3, 0, 2]], dtype=torch.int64)
        torch.save(value, folder / 'fixture.pt')
        dump(folder / 'qr.bin', data['qr']);dump(folder / 'required_status_checks.bin', data['required_status_checks'])
        (folder / 'case_flags.txt').write_text('1\n')
        flags = (folder / 'cluster_flags.txt').read_text().split();flags[3] = '22'
        (folder / 'cluster_flags.txt').write_text(' '.join(flags) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', action='append')
    parser.add_argument('--masks', default='0,1,2,4,8,15')
    parser.add_argument('--cores', type=int, default=16)
    parser.add_argument('--keep-instruction-traces', action='store_true')
    args = parser.parse_args();torch.set_num_threads(1)
    masks = [int(value) for value in args.masks.split(',')]
    if any(mask < 0 or mask > 15 for mask in masks): parser.error('mask outside [0,15]')
    if not 1 <= args.cores <= 32: parser.error('--cores must be in [1,32]')
    out = args.output.resolve();out.mkdir(parents=True, exist_ok=False)
    report = {'backend': 'official_AscendC_CPU_debug', 'npu': 'not_run', 'performance': 'not_run', 'cases': [], 'phases': []}
    def phase(name, command):
        result = run_phase(name, command, cwd=out, log_dir=out / 'logs', timeout=900)
        report['phases'].append({'name': name, 'returncode': result.returncode, 'log': result.log})
        atomic_json(out / 'summary.json', report)
        if result.returncode:
            report.update(status='failed', failed_phase=name);atomic_json(out / 'summary.json', report)
            raise RuntimeError(f'{name}: rc={result.returncode}; {result.log}')
        # SDK instruction traces can consume many GiB. Completed phase logs,
        # exit receipts, fixture/output tensors and guard results are retained.
        if not args.keep_instruction_traces:
            for generated in ('npuchk', 'cceprint'):
                shutil.rmtree(out / generated, ignore_errors=True)
    cases = args.case or ['c4:0', 'c16:0:full', 'c4:0:key', 'c4:1:query', 'c16:1:metadata']
    control = str(args.build.resolve() / 'oscar_cluster_perf_control')
    candidate = str(args.build.resolve() / 'oscar_cluster_perf_candidate')
    for case in cases:
        fields = case.split(':');family, mode = fields[:2]
        extra = fields[2] if len(fields) > 2 else None
        fault = extra if extra in ('metadata', 'key', 'value', 'both', 'query') else None
        name = case.replace(':', '_');folder = out / name / 'fixture'
        fixture(folder, family, full=extra == 'full', fault=fault, cores=args.cores)
        old = out / name / 'control';old.mkdir()
        phase(name + '-prepare', [control, family, str(folder), str(old), mode, 'prepare-only'])
        if fault in ('key', 'value', 'both'): current_fault_checks(folder, old, fault)
        golden(folder, old, int(mode))
        phase(name + '-control', [control, family, str(folder), str(old), mode])
        for mask in masks:
            new = out / name / f'mask{mask}';new.mkdir()
            for path in old.iterdir(): shutil.copyfile(path, new / path.name)
            phase(name + f'-mask{mask}', ['env', f'OSCAR_TEST_OPT_MASK={mask}', candidate, family, str(folder), str(new), mode])
            compared = []
            # The guarded harness intentionally stops before merge on faults.
            for filename in (ACTUAL_EXPORTS if fault is None else ACTUAL_EXPORTS[:-2]):
                path = old / filename
                if path.read_bytes() != (new / path.name).read_bytes():
                    report.update(status='failed', mismatch=f'{name}:mask{mask}:{path.name}')
                    atomic_json(out / 'summary.json', report)
                    raise RuntimeError(f'{name}: mask{mask} byte mismatch in {path.name}')
                compared.append(path.name)
            report['cases'].append({'case': case, 'mask': mask, 'status': 'passed', 'byte_equal': compared})
            atomic_json(out / 'summary.json', report)
    report['status'] = 'passed';atomic_json(out / 'summary.json', report)
    print(json.dumps({'status': 'passed', 'comparisons': len(report['cases']), 'summary': str(out / 'summary.json')}))


if __name__ == '__main__':
    main()
