import csv
import json

from tools.profile_engines import audit, engine_fields, read_tasks, task_exports
from tools.profile_report import report, bounded_text


def test_explicit_engine_wins_over_type_and_column_order(tmp_path):
    path = tmp_path / 'kernel_details.csv'
    path.write_text('Name,Type,Accelerator Core,Duration(us),Start Time(us),Task Id,Stream Id,Device Id,Input Data Types\n'
                    'ArgSort,ArgSort,AI_CPU,100,10,1,2,0,int64\n'
                    ',missing,AI_CORE,100,20,2,2,0,float32\n'
                    'MatMul,MatMul,MIX_AIC,200,30,3,2,0,bfloat16\n')
    rows = read_tasks(path)
    assert rows[0]['op_type'] == 'ArgSort'  # frozen interpretation unchanged
    assert rows[0]['placement']['engine'] == 'AI_CPU'
    assert rows[1]['row'] == 4 and rows[1]['placement']['engine'] == 'MIX_AIC'
    result = audit(rows)
    assert result['known_engine_records'] == 2
    assert result['kernels']['ArgSort']['signatures'][0]['inputdatatypes'] == 'int64'


def test_never_guess_placement_from_names_or_pmu():
    assert engine_fields({'Type':'AI_CORE','Name':'MatMul','aic_mac_ratio':1})['engine'] == 'UNKNOWN'
    assert engine_fields({'Task Type':'MIX_AIC','Accelerator Core':'AI_VECTOR_CORE'})['engine'] == 'CONFLICT'
    assert engine_fields({'Task Type':'new hardware'})['engine'] == 'OTHER'
    assert engine_fields({'Task Type':'COMPUTE','Accelerator Core':'MIX_AIC'})['engine'] == 'MIX_AIC'


def row(engine, **kwargs):
    return dict(name='ArgSort', duration_ms=1.0, start_ms=2.0, device_id='0',
                stream_id='1', task_id='2', placement=engine_fields({'Task Type':engine}), **kwargs)


def test_aicpu_exact_dedup_mixed_components_and_missing_identity():
    cpu = row('AI_CPU')
    result = audit([cpu,dict(cpu)], [cpu])
    assert result['records'] == 1 and result['engines']['AI_CPU']['task_ms'] == 1
    assert result['duplicates_excluded'] == 2
    result = audit([row('MIX_AIC'),row('MIX_AIV')])
    assert result['records'] == 2 and result['mixed_component_records'] == 2
    assert audit([], [dict(cpu, task_id=None)])['trace_aicpu_unidentified'] == 1
    assert audit([dict(cpu,task_id=None)], [cpu])['trace_aicpu_ambiguous'] == 1
    assert audit([], [cpu])['trace_aicpu_added'] == 1


def test_op_summary_fallback_native_report_and_all_kernel_coverage(tmp_path):
    output = tmp_path / 'worker_ascend_pt' / 'ASCEND_PROFILER_OUTPUT'
    output.mkdir(parents=True)
    path = output / 'op_summary_0.csv'
    with path.open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['Op Name','OP Type','Task Type','Task Duration(us)','Task Start Time(us)','Device_id'])
        for i in range(30):
            writer.writerow([f'op{i}','custom','AI_VECTOR_CORE',10,10*i,0])
    assert task_exports(output) == [path]
    text=report(tmp_path, top=1,section='placement',skip_trace=True,kernel='op2')
    assert 'ENGINE op2' in text
    data=json.loads((tmp_path/'profile-report.json').read_text())
    assert len(data['windows'][0]['placement']['kernels']) == 30
    assert data['windows'][0]['task_sum_ms'] is not None


def test_output_is_bounded_utf8():
    text=bounded_text(['x'*1000 for _ in range(1000)],'END')
    assert len(text.splitlines()) <= 200 and len(text.encode()) <= 50*1024
    assert text.endswith('END')


def test_exact_cohort_comparison_and_no_inferred_engine_requirement():
    from tools.profile_engines import compare_placement
    fields={'Input Shapes':'[4,256]','Input Data Types':'int32','Input Formats':'ND',
        'Execution Mode':'eager','Role':'target'}
    a=row('AI_CPU');a['placement']=engine_fields(dict(fields,**{'Task Type':'AI_CPU'}))
    b=row('AI_VECTOR_CORE');b['placement']=engine_fields(dict(fields,**{'Task Type':'AI_VECTOR_CORE'}))
    result=compare_placement(audit([b]),audit([a]))
    assert result[0]['status']=='matched_exported_cohort' and result[0]['placement_changed']
    assert 'not a regression' in result[0]['note']


def test_auxiliary_aicpu_csv_is_strictly_deduplicated(tmp_path):
    from tools.profile_engines import aicpu_exports
    path=tmp_path/'op_summary.csv'
    path.write_text('Op Name,Task Type,Task Duration(us),Task Start Time(us),Task Id,Stream Id,Device Id\nArgSort,AI_CPU,1000,2000,2,1,0\n')
    extra=aicpu_exports(tmp_path)
    result=audit([row('AI_CPU')],auxiliary_tasks=extra)
    assert result['records']==1 and result['duplicates_excluded']==1
    assert result['auxiliary_aicpu_records']==1
