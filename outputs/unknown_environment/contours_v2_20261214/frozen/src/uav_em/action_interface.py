"""Public semantic actions and exact JSON grammar for learning tool use.

The model generates the chosen complete JSON. No invalid response is repaired
into an action, and no numerical selector replaces its choice. This is a
declared finite action domain, distinct from unrestricted parameter generation.
"""
from copy import deepcopy
import itertools
import json
import math
import random
import numpy as np
from .io import wire


def display_numbers(value):
    if type(value) is float:return float(f'{value:.6g}')
    if isinstance(value,list):return [display_numbers(v) for v in value]
    if isinstance(value,dict):return {k:display_numbers(v) for k,v in value.items()}
    return value


def initial_actions(public):
    bounds=np.asarray(public['bounds'],float)
    examples=np.asarray(public['numeric_examples'],float).reshape(-1,12)
    genomes=[]
    for original in examples:
        for offset in (0.,-4.,4.):
            row=original.copy();row[[1,7]]+=offset
            row=np.clip(row,bounds[:,0],bounds[:,1])
            row=np.round(row,4)
            row=np.clip(row,bounds[:,0],bounds[:,1]).tolist()
            if row not in genomes:genomes.append(row)
    result=[dict(population=[row]) for row in genomes]
    if len(genomes)>1:
        result.extend(dict(population=[genomes[i],genomes[(i+1)%len(genomes)]]) for i in range(len(genomes)))
    return result


def evolution_actions(public):
    candidates=public['candidates']
    residuals=candidates[0]['residuals']
    evidence=max(residuals,key=lambda r:abs(r['predicted_minus_measured_db']))['point_id']
    results=[]
    for index in range(6):
        results.append(dict(intent='hold',operator_id=f'O{index}',focus='boundary',changes=[],
                            justification='保持无方向偏置，继续执行公共DE；不是停止源优化。'))
    parameters=public['parameter_order']
    for source in public['component_order']:
        for parameter in parameters:
            step=public['maximum_absolute_step'][source][parameter]*.5
            for sign in (-1.,1.):
                delta=float(f'{sign*step:.6g}')
                index=len(results)%6
                results.append(dict(intent='adjust',operator_id=f'O{index}',focus=('route' if index%2 else 'boundary'),
                    changes=[dict(source_id=source,parameter=parameter,delta=delta,evidence_point_ids=[evidence])],
                    justification=f'引用{evidence}的公开残差，尝试{source}.{parameter}变化{delta}；是否保留由同版本DE实际评价。'))
    return results


def node_actions(public):
    nodes=public['nodes'];all_ids=[n['id'] for n in nodes];offered=set(all_ids)
    groups={g['id']:[i for i in g['node_ids'] if i in offered] for g in public['corridor_groups']}
    required=public['required_groups']
    combos=list(itertools.product(*(groups[g] for g in required))) if required else [()]
    result=[dict(node_ids=list(dict.fromkeys(combo)),new_xy=[]) for combo in combos]
    result.append(dict(node_ids=all_ids,new_xy=[]))
    if not result:result=[dict(node_ids=[],new_xy=[])]
    base=list(result[0]['node_ids'])
    position=np.asarray(public['position_m'],float);goal=np.asarray(public['goal_m'],float)
    direction=(goal-position)/max(float(np.linalg.norm(goal-position)),1e-12)
    normal=np.array([-direction[1],direction[0]])
    for side in (-1.,1.):
        point=np.round(position+10.*direction+8.*side*normal,3).tolist()
        necessary=float(np.linalg.norm(np.asarray(point)-position)+np.linalg.norm(goal-np.asarray(point)))
        if (0<=point[0]<=120 and 0<=point[1]<=100 and
            necessary<=float(public['remaining_original_m'])+1e-8):
            result.append(dict(node_ids=base,new_xy=[point]))
    return result


def selection_actions(public):
    rows={r['id']:r for r in public['rows']};reference=rows[public['reference_route_id']]
    result=[dict(route_id=reference['id'],reference_id=reference['id'],decision='minimum_objective',
                 tradeoff_metric=None,selected_value=None,reference_value=None,
                 reason='采用公开条件目标最小路线；条件world和GP启发不保证未知区域安全。')]
    for row in rows.values():
        if row['id']==reference['id']:continue
        for metric in ('T_s','GP_common_risk_I','mission_margin_m','max_turn_deg','unknown_tail_s'):
            gain=row[metric]-reference[metric]
            if (gain>1e-6 if metric=='mission_margin_m' else gain< -1e-6):
                result.append(dict(route_id=row['id'],reference_id=reference['id'],decision='tradeoff',
                    tradeoff_metric=metric,selected_value=round(row[metric],5),reference_value=round(reference[metric],5),
                    reason=f'相对{reference["id"]}，{metric}从{reference[metric]:.5f}变为{row[metric]:.5f}；接受公开条件目标取舍，未知仍未知。'))
    return result


def actions(phase,public):
    functions=dict(initial=initial_actions,evolve=evolution_actions,nodes=node_actions,select=selection_actions)
    result=functions[phase](public)
    return [json.loads(raw) for raw in dict.fromkeys(wire(item).decode() for item in result)]


def prepare(phase,messages,seed):
    original=json.loads(messages[-1]['content']);public=deepcopy(original['public'])
    # A compact score summary cannot be mistaken for the current action object.
    if phase=='evolve':
        public['previous_controls']=[{k:c[k] for k in ('generation_end','best_before','best_after','actual_improvement')}
                                     for c in public.get('previous_controls',[])]
    options=actions(phase,public);random.Random(seed).shuffle(options)
    if phase=='evolve':
        columns=['point_id','predicted_margin_db','predicted_minus_measured_db']
        public['residual_measured_values']='Measured value for Pn is observation_table row n; every original point measurement is retained once.'
        for candidate in public['candidates']:
            candidate['residual_columns']=columns
            candidate['residual_table']=[[row[k] for k in columns] for row in candidate.pop('residuals')]
        public['observation_columns']=['position_m','time_seconds','interference_margin_db']
        if public['observations'] and 'observed_SINR_db' in public['observations'][0]:public['observation_columns'].append('observed_SINR_db')
        public['observation_table']=[[row[k] for k in public['observation_columns']] for row in public.pop('observations')]
        trace=public.pop('evaluated_generation_trace',[])
        public['generation_trace_columns']=list(trace[0]) if trace else []
        public['generation_trace_table']=[[row[k] for k in public['generation_trace_columns']] for row in trace]
    if phase=='nodes':
        public['new_point_precheck']='Optional fan points whose current-to-point-to-goal Euclidean lower bound exceeds remaining_original_m are not offered; buildings and GP still require tool validation. All listed IDs remain available.'
        columns=['id','xy','layer','group_id','GP_margin_db','seed_objective_J','remaining_margin_m']
        public['node_columns']=columns;public['node_table']=[[row[k] for k in columns] for row in public.pop('nodes')]
    if phase=='select':
        columns=list(public['rows'][0]);public['route_columns']=columns
        public['route_table']=[[row.get(k) for k in columns] for row in public.pop('rows')]
    public=display_numbers(public)
    public['display_precision']='public facts: six significant figures; executed actions and tool checks retain full precision'
    public['offered_actions']=[dict(id=f'A{i:03d}',action=value) for i,value in enumerate(options)]
    system=('你为无人机选择一个实际执行的算子动作。只用公开因果点测/GP/条件world/工具评价。'
            '从offered_actions选择一个action，逐字返回该完整action JSON；不要返回A编号，不要外包action或action_schema字段。'
            '动作域有限，参数精调由公共DE/RRT执行。表格数组依对应columns逐列读取。较大干扰裕量更危险，较大SINR更好。'
            '未知不是安全，条件world不是真实场。你的实际选择不会被数值最小值覆盖。')
    result=[dict(role='system',content=system),dict(role='user',content=wire(dict(task=phase,public=public,feedback=original.get('feedback'))).decode())]
    return result,[wire(value).decode() for value in options]


class TokenTrie:
    def __init__(self,sequences,eos):
        self.root={};self.eos=int(eos)
        for sequence in sequences:
            node=self.root
            for token in sequence:node=node.setdefault(int(token),{})
            node[self.eos]={}

    def allowed(self,prefix):
        node=self.root
        for token in prefix:
            if int(token) not in node:raise ValueError('decoder left the published action grammar')
            node=node[int(token)]
        return sorted(node) or [self.eos]
