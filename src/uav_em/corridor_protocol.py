"""P9 finite-domain ID amendment: keep every valid offered ID; fixed search budget.

No silent truncation or relaxation of physical/GP constraints. The original P9
parser and its failed replies remain frozen as evidence.
"""
from dataclasses import dataclass
import json
from . import corridors as prior
from .corridors import *

@dataclass(frozen=True)
class GraphSettings(prior.GraphSettings):
    max_active_per_layer:int=12


def _domain_proposal(text,price,prepared,incumbent):
    try:
        raw=json.loads(text)
        if not isinstance(raw,dict) or set(raw)!={'node_ids','new_xy'}:raise ValueError('return exactly node_ids and new_xy')
        if not isinstance(raw['node_ids'],list) or not isinstance(raw['new_xy'],list) or len(raw['new_xy'])>2:raise ValueError('node_ids must be an array; new_xy has at most2 optional points')
        offered={n['id'] for n in prepared['nodes']};accepted=[];rejected=[]
        for identifier in raw['node_ids']:
            if isinstance(identifier,str) and identifier in offered:
                if identifier not in accepted:accepted.append(identifier)
            else:rejected.append(dict(value=identifier,reason='unknown_node_id',available_ids=sorted(offered)))
        # P8's geometric validator still checks optional coordinates individually.
        part=prior.previous.parse_proposal(wire(dict(node_ids=accepted[:4],new_xy=raw['new_xy'])).decode(),price,prepared,incumbent)
        if not part['schema_valid'] and not accepted:
            return dict(part,rejected=rejected+part.get('rejected',[]))
        if not part['schema_valid']:return part  # Structural coordinate errors remain real errors.
        part.update(node_ids=accepted,rejected=rejected+part['rejected'],raw=raw,
                    partial_acceptance=bool(rejected or part['rejected']),all_offered_valid_IDs_retained=True)
        if (raw['node_ids'] or raw['new_xy']) and not accepted and not part['new_nodes']:
            return dict(schema_valid=False,error='no offered ID or optional point survived validation',rejected=part['rejected'])
        return part
    except (ValueError,TypeError,KeyError) as error:return dict(schema_valid=False,error=str(error),rejected=[])


def parse_proposal(text,price,prepared,incumbent,*,diverse=True):
    answer=_domain_proposal(text,price,prepared,incumbent)
    if not answer['schema_valid']:return answer
    menu={n['id']:n for n in prepared['nodes']};by_signature={prior._key(g['signature']):g['id'] for g in prepared['groups']}
    for n in answer['new_nodes']:
        signature=corridor(n['seed_xy'],price);n['corridor_signature']=signature
        n['group_id']=by_signature.get(prior._key(signature),'XG'+n['id']);menu[n['id']]=n
    covered=sorted({menu[i]['group_id'] for i in answer['node_ids']}|{n['group_id'] for n in answer['new_nodes']})
    missing=sorted(set(prepared['required_groups'])-set(covered))
    if diverse and missing:
        return dict(schema_valid=False,error='cover each offered feasible required corridor group',accepted_node_ids=answer['node_ids'],new_nodes=answer['new_nodes'],rejected=answer['rejected'],
                    missing_groups=missing,feasible_ids_by_group={g['id']:g['node_ids'] for g in prepared['groups'] if g['id'] in missing})
    answer.update(covered_groups=covered,required_groups=prepared['required_groups'],coverage_enforced=diverse)
    return answer


def build_graph(price,incumbent,prepared,proposal,*,seed,settings=GraphSettings()):
    # Same ordinary RRT,384 samples,32 seed paths,4 searched paths,6 catalog paths.
    return prior.build_graph(price,incumbent,prepared,proposal,seed=seed,settings=settings)


