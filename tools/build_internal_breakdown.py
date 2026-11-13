"""Build a source-identity checked internal-phase library; never query a device."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
import re
from pathlib import Path
import sys
import uuid
from .build_c16_timer import discover_toolchain, _phase, _signature, _writable_destination
from .environment import file_fingerprint
from .phase import atomic_json
from oscar_ascend.internal_breakdown_schema import SCHEMA_ID, CLOCK_HZ, CLOCK_SOURCE

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'csrc/experiments/internal_breakdown'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_schemas(generation):
    """Reject invalid dispatcher schemas before the expensive CANN build."""
    import torch
    schemas=[]
    for binding in generation['bindings']:
        for definition in re.findall(r'm\.def\((.*?)\);', Path(binding).read_text(), re.S):
            schema=ast.literal_eval("(" + definition.strip() + ")")
            torch._C.parse_schema(schema)
            schemas.append(schema)
    if len(schemas)!=len(generation['operators']):
        raise ValueError('diagnostic schema count differs from operator manifest')
    return schemas


def source_hashes():
    hashes={"csrc/"+k:v for k,v in file_fingerprint(ROOT/'csrc').items()}
    for name in ('oscar_ascend/internal_breakdown_schema.py','tools/build_internal_breakdown.py'):
        hashes[name]=digest(ROOT/name)
    return hashes


def build(*,output,log_dir,soc='ascend910b4',output_dir=None,jobs=2,timeout=1800):
    if soc!='ascend910b4' or type(jobs) is not int or jobs<1 or not 0<timeout<float('inf'):
        raise ValueError('diagnostic requires ascend910b4 and positive jobs/timeout')
    output=_writable_destination(output);log_dir=_writable_destination(log_dir)
    base=_writable_destination(output_dir or ROOT/'build/internal_breakdown')
    hashes=source_hashes();toolchain,env=discover_toolchain(soc,os.environ.copy())
    for key in tuple(env):
        if key.startswith('OSCAR_INTERNAL_BREAKDOWN'):env.pop(key)
    config={'source_sha256':hashes,'toolchain':toolchain,'schema_id':SCHEMA_ID,'clock_hz':CLOCK_HZ}
    signature=_signature(config);cache=base/signature;receipt_path=cache/'completed.json'
    if receipt_path.is_file():
        try:
            old=json.loads(receipt_path.read_text())
            reusable=(old.get('status')=='built' and old.get('schema_id')==SCHEMA_ID
                and old.get('signature')==signature and old.get('source_sha256')==hashes
                and _signature(old['configuration'])==signature
                and bool(old['generation']['operator_sources'])
                and all(Path(old[k]).is_file() and digest(old[k])==old[k+'_sha256'] for k in ('library','kernel_library')))
        except (OSError,ValueError,KeyError,TypeError):reusable=False
        if reusable:atomic_json(output,old);return old
    attempt=cache/('attempt-'+uuid.uuid4().hex);generated=attempt/'generated';cmake=attempt/'cmake'
    attempt.mkdir(parents=True)
    common=dict(log_dir=log_dir,env=env,timeout=timeout)
    _phase('internal-generate',[sys.executable,str(SOURCE/'generate.py'),'--output-dir',str(generated)],**common)
    generation=json.loads((generated/'generation.json').read_text())
    validate_schemas(generation)
    args=[toolchain['cmake'],'-S',str(SOURCE),'-B',str(cmake),f'-DASCEND_HOME_PATH={toolchain["cann"]}',
          f'-DSOC_VERSION={soc}',f'-DTORCH_NPU_PATH={toolchain["package_paths"]["torch_npu"]}',
          f'-DPython3_EXECUTABLE={sys.executable}',f'-DOSCAR_BUILD_SIGNATURE={signature}',
          f'-DOSCAR_DIAG_GENERATED_DIR={generated}']
    _phase('internal-configure',args,**common)
    _phase('internal-compile',[toolchain['cmake'],'--build',str(cmake),'--parallel',str(jobs)],**common)
    artifacts=json.loads((cmake/'build_manifest.json').read_text())
    if artifacts.get('soc') != soc:
        raise ValueError('diagnostic artifact SoC does not match requested SoC')
    for key in ('library','kernel_library'):
        path=Path(artifacts[key]).resolve()
        if not path.is_relative_to(cmake.resolve()) or not path.is_file():raise ValueError('missing diagnostic artifact')
        artifacts[key+'_sha256']=digest(path)
    if source_hashes()!=hashes:raise RuntimeError('sources changed during build; refusing stale diagnostic library')
    receipt=dict(artifacts)
    receipt.update(status='built',schema_id=SCHEMA_ID,signature=signature,source_sha256=hashes,
                 clock_hz=CLOCK_HZ,clock_source=CLOCK_SOURCE,soc=soc,configuration=config,
                 generation=generation,device_validation='not_run')
    atomic_json(receipt_path,receipt);atomic_json(output,receipt)
    return receipt


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--log-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path)
    p.add_argument('--soc',default='ascend910b4');p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--timeout',type=float,default=1800);p.add_argument('--plan',action='store_true')
    args=p.parse_args(argv)
    if args.plan:
        print(json.dumps(dict(schema_id=SCHEMA_ID,source_sha256=source_hashes(),device_validation='not_run')));return 0
    values=vars(args);values.pop('plan');print(json.dumps(build(**values)));return 0


if __name__=='__main__':raise SystemExit(main())
