"""Archive #92/#126/#134/#145/#148/#164/#172: old/new functional pair.

D.4: only bounded fixture histories; never an NPU or timing run. Uses actual
SDK CPU-debug kernels with original v4 oracle, byte comparisons and GM guards.
Build CMakeLists.txt in a fresh directory, then pass --build to this runner.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import torch

from tools import probe_history_reuse as reuse
from tools.aligned_fixture import make_fixture
from tools.official_reference import CACHE_FORMAT, rotate_bf16
from csrc.experiments.official_math_20261021.fixture import dump, golden
from tools.phase import atomic_json, run_phase

ROOT = Path(__file__).resolve().parents[3]


def fixture(folder, family, *, full=False, fault=None, cores=16):
    folder.mkdir(parents=True)
    active, context, recent = (337, 1024, 512) if full else (85 if family == 'c4' else 337, 96, 16)
    hk = 2 if family == 'c4' else 1
    shape = reuse.Shape('finite_' + family, (active,), (context,), 256, hk, 1, True,
                        recent_tokens=recent, padded_tokens=active + 1,
                        corrupt_metadata=fault == 'metadata', corrupt_position=80)
    value = make_fixture(torch, shape)
    data = value['cpu']
    data['q'] = data['qr'].clone()
    for name, matrix in (('ck', value['rotation_k']), ('cv', data['rv'])):
        data[name] = rotate_bf16(data[name], matrix)
    valid = data['tags'] >= 0
    for name, matrix in (('wk', value['rotation_k']), ('wv', data['rv'])):
        data[name][valid] = rotate_bf16(data[name][valid], matrix)
    if fault in ('key', 'value', 'both'):
        if fault in ('key', 'both'): data['ck'][7, 0, 255] = float('nan')
        if fault in ('value', 'both'): data['cv'][15, 0, 255] = float('inf')
    value.update(cache_format=CACHE_FORMAT, cached_quant_ends=[max(min(64, context), context + 1 - recent)])
    data['expected_positions'] = torch.full((active + 1,), -1, dtype=torch.int64)
    data['expected_positions'][:active] = torch.arange(context, context + active)
    checks = [((qb * hk + hk - 1) * 3, 1, 3) for qb in range(0, active, 21)] if fault == 'metadata' else []
    data['required_status_checks'] = torch.tensor(checks, dtype=torch.int64).reshape(-1, 3)
    torch.save(value, folder / 'fixture.pt')
    for name, tensor in data.items(): dump(folder / (name + '.bin'), tensor)
    dump(folder / 'raw_striped.bin', data['raw'])
    dims = (active + 1, 6 * hk, hk, 256, context, 64, recent, 3, reuse.BLOCK_TOKENS,
            value['blocks'], reuse.PREFIX, value['stride'], cores, 1, 1, data['table'].shape[1])
    (folder / 'shape.txt').write_text(' '.join(map(str, dims)) + '\n')
    (folder / 'case_flags.txt').write_text(str(int(fault is not None)) + '\n')
    clusters = (active // (21 * (4 if family == 'c4' else 16))) * hk
    (folder / 'cluster_flags.txt').write_text(f"0 {clusters} {80 if fault == 'metadata' else -1} {-2 if fault in ('key', 'value', 'both') else -1}\n")


def current_fault_checks(folder, prepared, fault):
    # Independent guaranteed error for source2's 16-row-per-AIV loads.
    # Downstream matmul NaN propagation is not an additional error oracle:
    # paired byte comparisons below check *every* task/lane against the old
    # kernel, including lanes that did not load the poisoned row themselves.
    rows = torch.frombuffer(bytearray((prepared / 'tasks.bin').read_bytes()), dtype=torch.int64).reshape(-1, 16)
    checks = []
    for task_id, task in enumerate(rows.tolist()):
        for lane in (0, 1):
            bad = False
            if task[1] > 0 and task[7] == 2 and task[2] == 0:
                for token in ([7] if fault == 'key' else [15] if fault == 'value' else [7, 15]):
                    position = task[8] + token
                    loaded = task[3] <= position < task[4]
                    owner = ((position - task[3]) % 32) // 16 == lane
                    bad |= loaded and owner
                if not bad:
                    continue
            checks.append((task_id, lane, 2 if bad else 0))
    dump(folder / 'required_status_checks.bin', torch.tensor(checks, dtype=torch.int64))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', action='append')
    parser.add_argument('--cores', type=int, default=16)
    args = parser.parse_args(); torch.set_num_threads(1)
    if not 1 <= args.cores <= 32: parser.error('--cores must be in [1,32]')
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    report = {'backend': 'official_AscendC_CPU_debug', 'npu': 'not_run', 'performance': 'not_run', 'cases': [], 'phases': []}
    def phase(name, command):
        result = run_phase(name, command, cwd=out, log_dir=out / 'logs', timeout=600)
        report['phases'].append({'name': name, 'returncode': result.returncode, 'log': result.log})
        atomic_json(out / 'summary.json', report)
        if result.returncode:
            report.update(status='failed', failed_phase=name)
            atomic_json(out / 'summary.json', report)
            raise RuntimeError(f'{name}: rc={result.returncode}; {result.log}')
    cases = args.case or ['c4:0', 'c4:0:full', 'c16:0:full',
                          'c4:0:key', 'c4:0:value', 'c16:0:both',
                          'c4:1:metadata', 'c16:1:metadata']
    for case in cases:
        fields = case.split(':'); family, mode = fields[:2]
        extra = fields[2] if len(fields) > 2 else None
        fault = extra if extra in ('metadata', 'key', 'value', 'both') else None
        name = case.replace(':', '_'); folder = out / name / 'fixture'
        fixture(folder, family, full=extra == 'full', fault=fault, cores=args.cores)
        old, new = out / name / 'old', out / name / 'candidate'
        old.mkdir(); new.mkdir()
        binaries = {kind: str(args.build.resolve() / ('oscar_cluster_finite_' + kind)) for kind in ('old', 'candidate')}
        phase(name + '-prepare', [binaries['old'], family, str(folder), str(old), mode, 'prepare-only'])
        if fault in ('key', 'value', 'both'): current_fault_checks(folder, old, fault)
        golden(folder, old, int(mode))
        for path in old.iterdir(): shutil.copyfile(path, new / path.name)
        for kind, destination in (('old', old), ('candidate', new)):
            phase(name + '-' + kind, [binaries[kind], family, str(folder), str(destination), mode])
        compared = []
        for path in sorted(old.glob('*.bin')):
            if path.read_bytes() != (new / path.name).read_bytes():
                raise RuntimeError(f'{name}: byte mismatch in {path.name}')
            compared.append(path.name)
        report['cases'].append({'case': case, 'status': 'passed', 'byte_equal': compared})
        atomic_json(out / 'summary.json', report)
    report['status'] = 'passed'; atomic_json(out / 'summary.json', report)
    print(json.dumps({'status': 'passed', 'cases': len(cases), 'summary': str(out / 'summary.json')}))


if __name__ == '__main__':
    main()
