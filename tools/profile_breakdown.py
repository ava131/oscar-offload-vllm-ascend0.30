"""Read explicitly identified diagnostic sidecars; never guess task joins."""
import json
import re
from pathlib import Path


def evidence(root, run, rank=None):
    result={'schema_id':'oscar_internal_report_v1','sessions':[], 'nodes':[], 'missing':[],
            'task_join':'unavailable: no exact exported launch ID mapping',
            'overhead':'unavailable: matched uninstrumented/instrumented call durations required'}
    directory=Path(root)/'internal'
    session_id,capture_id=run.get('session_id'),run.get('capture_id')
    paths=sorted(directory.glob('rank-*-pid-*/session-*.json'))
    if not paths:
        result['missing'].append('no internal sidecars; native closed operator phases are unavailable')
        return result
    for path in paths:
        try:
            data=json.loads(path.read_text())
        except (OSError,ValueError):
            result['missing'].append('unreadable sidecar: '+str(path));continue
        if (not session_id or not capture_id or data.get('session_id')!=session_id
                or data.get('capture_id')!=capture_id):
            result['missing'].append('unlinked sidecar identity: '+str(path));continue
        if rank is not None and data.get('rank')!=rank:
            continue
        if data.get('schema_id')!='oscar_internal_cycles_v1':
            result['missing'].append('unsupported internal schema: '+str(path));continue
        result['sessions'].append({k:data.get(k) for k in ('session_id','capture_id','rank','pid','status','source_sha256','clock_hz')})
        if data.get('status')!='complete':
            result['missing'].append('internal capture incomplete: '+str(path))
        nodes=data.get('nodes',[])
        if not isinstance(nodes,list):
            result['missing'].append('invalid node list: '+str(path));continue
        for node in nodes:
            if not isinstance(node,dict):
                result['missing'].append('invalid node record: '+str(path));continue
            valid=node.get('counters_valid') is True and data.get('status')=='complete'
            issues=list(node.get('issues',[]))
            actors=node.get('actors',[])
            if not isinstance(actors,list) or any(not isinstance(a,dict) for a in actors):
                actors=[];valid=False;issues.append('invalid actor records')
            for actor in actors:
                total,other=actor.get('total_ticks'),actor.get('other_ticks')
                phases=actor.get('phase_ticks')
                if (type(total) is not int or total<0 or type(other) is not int or other<0
                        or not isinstance(phases,dict)
                        or any(type(v) is not int or v<0 for v in phases.values())
                        or isinstance(phases,dict) and sum(phases.values())+other!=total
                        or actor.get('valid') is False):
                    valid=False;issues.append('actor phase closure/clock invalid')
            # A valid record must identify a source and call site; time proximity
            # is never used to connect it to native profiler kernels.
            if not node.get('site_id') or not re.fullmatch('[0-9a-f]{64}',str(node.get('source_sha256',''))):
                valid=False;issues.append('source/call identity missing')
            result['nodes'].append(dict(node,rank=data.get('rank'),pid=data.get('pid'),
                session_id=session_id,capture_id=capture_id,counters_valid=valid,issues=issues,
                actors=actors,clock_hz=data.get('clock_hz'),clock_source=data.get('clock_source'),sidecar=str(path)))
    return result


def lines(result, top=10, kernel=None, call=None, actor=None):
    output=['INTERNAL diagnostic actor cycles; sampled instrumentation perturbs pipeline overlap.',
        '  Task joins: '+result['task_join'], '  Instrumentation overhead: '+result['overhead']]
    if result.get('source_run'):
        output.append('  SIDECAR_SOURCE independent diagnostic pass '+result['source_run']+' capture='+str(result.get('source_capture_id')))
    output.extend('  MISSING '+value for value in result['missing'])
    nodes=[n for n in result['nodes'] if (kernel is None or kernel in str(n.get('op','')))
           and (call is None or call==str(n.get('site_id')))]
    for node in nodes[:top]:
        output.append(f"  NODE rank={node['rank']} op={node.get('op')} mode={node.get('mode')} site={node.get('site_id')} valid={node['counters_valid']}")
        if not node['counters_valid']:
            output.append('    INVALID '+json.dumps(node['issues']));continue
        groups={}
        for value in node.get('actors',[]):
            raw_engine=value.get('engine','UNKNOWN')
            engine={0:'AIC',1:'AIV0',2:'AIV1'}.get(raw_engine,str(raw_engine))
            if actor is not None and actor!=engine:
                continue
            rows=groups.setdefault(engine,[]);rows.append(value)
        for engine,rows in groups.items():
            # Phase shares of sampled actor work, never critical-path latency.
            total=sum(r['total_ticks'] for r in rows)
            phases={};samples={}
            for row in rows:
                for key,value in dict(row['phase_ticks'],other=row['other_ticks']).items():
                    phases[key]=phases.get(key,0)+value
                    samples.setdefault(key,[]).append(value)
            units={k:{'mean_ticks':round(sum(v)/len(v),3),'max_ticks':max(v)} for k,v in samples.items()}
            if (node.get('clock_hz') == 50000000 and
                node.get('clock_source') == 'csrc/experiments/c16_timer_20261019/clock_contract.json'):
                for values in units.values():
                    values['mean_us']=round(values['mean_ticks']/50,6)
                    values['max_us']=values['max_ticks']/50
            output.append('    ACTOR '+engine+' '+json.dumps({'records':len(rows),
                'max_actor_ticks':max(r['total_ticks'] for r in rows),
                'phase_work_share':{k:round(v/total,5) if total else None for k,v in phases.items()}},separators=(',',':')))
            output.append('    PHASE_PER_ACTOR '+json.dumps(units,separators=(',',':')))
    output.append('  Full per-core samples/source identities retained in JSON; closed native operators expose placement/PMU only.')
    return output
