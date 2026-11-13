"""Exact old/per-feature/all-on comparisons using actual CANN CPU-debug kernels.

Archive #126/#145/#148/#154/#164/#172 and D.4: bounded functional fixtures,
poisoned workspace, unchanged oracle/guards; never NPU or performance testing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import torch

from csrc.experiments.cluster_perf_20261112.run_cpu import fixture, current_fault_checks, ACTUAL_EXPORTS
from csrc.experiments.official_math_20261021.fixture import golden
from tools.phase import atomic_json, run_phase


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', action='append')
    parser.add_argument('--arms', default='pipeline:0,pipeline:1,resident:0,resident:1')
    parser.add_argument('--mask', type=int, choices=range(16), default=15)
    parser.add_argument('--cores', type=int, choices=range(1, 33), default=16)
    parser.add_argument('--keep-instruction-traces', action='store_true')
    args = parser.parse_args(); torch.set_num_threads(1)
    arms = [item.split(':') for item in args.arms.split(',')]
    if any(name not in ('pipeline', 'resident') or lazy not in ('0', '1') for name, lazy in arms):
        parser.error('arms must be comma-separated pipeline/resident:0/1')
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    sources = list((root / 'kernels').glob('attention_cv_official_*cluster*.cpp'))
    report = {'backend': 'official_AscendC_CPU_debug', 'npu': 'not_run', 'performance': 'not_run',
              'optimization_mask': args.mask, 'sources': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
              'cases': [], 'phases': []}

    def phase(name, command):
        result = run_phase(name, ['env', f'OSCAR_TEST_OPT_MASK={args.mask}', *command],
                           cwd=out, log_dir=out / 'logs', timeout=900)
        report['phases'].append({'name': name, 'returncode': result.returncode, 'log': result.log})
        atomic_json(out / 'summary.json', report)
        if result.returncode:
            report.update(status='failed', failed_phase=name); atomic_json(out / 'summary.json', report)
            raise RuntimeError(f'{name}: rc={result.returncode}; {result.log}')
        if not args.keep_instruction_traces:
            for generated in ('npuchk', 'cceprint'):
                shutil.rmtree(out / generated, ignore_errors=True)

    control = str(args.build.resolve() / 'oscar_cluster_pipeline_control')
    cases = args.case or ['c4:0', 'c4:0:full', 'c16:0:full', 'c4:0:key', 'c4:1:query', 'c16:1:metadata']
    for case in cases:
        fields = case.split(':'); family, mode = fields[:2]
        extra = fields[2] if len(fields) > 2 else None
        fault = extra if extra in ('metadata', 'key', 'value', 'both', 'query') else None
        name = case.replace(':', '_'); folder = out / name / 'fixture'
        fixture(folder, family, full=extra == 'full', fault=fault, cores=args.cores)
        old = out / name / 'control'; old.mkdir()
        phase(name + '-prepare', [control, family, str(folder), str(old), mode, 'prepare-only'])
        if fault in ('key', 'value', 'both'): current_fault_checks(folder, old, fault)
        golden(folder, old, int(mode))
        phase(name + '-control', [control, family, str(folder), str(old), mode])
        for variant, lazy in arms:
            if family == 'c16' and variant == 'resident': continue
            arm = f'{variant}_lazy{lazy}'; new = out / name / arm; new.mkdir()
            for path in old.iterdir(): shutil.copyfile(path, new / path.name)
            binary = str(args.build.resolve() / f'oscar_cluster_pipeline_{variant}')
            phase(name + '-' + arm, ['env', f'OSCAR_TEST_LAZY_ACC={lazy}', binary, family, str(folder), str(new), mode])
            compared = []
            for filename in (ACTUAL_EXPORTS if fault is None else ACTUAL_EXPORTS[:-2]):
                if (old / filename).read_bytes() != (new / filename).read_bytes():
                    report.update(status='failed', mismatch=f'{name}:{arm}:{filename}')
                    atomic_json(out / 'summary.json', report)
                    raise RuntimeError(report['mismatch'])
                compared.append(filename)
            report['cases'].append({'case': case, 'arm': arm, 'status': 'passed', 'byte_equal': compared})
            atomic_json(out / 'summary.json', report)
    report['status'] = 'passed'; atomic_json(out / 'summary.json', report)
    print(json.dumps({'status': 'passed', 'comparisons': len(report['cases']), 'summary': str(out / 'summary.json')}))


if __name__ == '__main__':
    main()
