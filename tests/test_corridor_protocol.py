from copy import deepcopy
from dataclasses import replace
import json,numpy as np,pytest
from src.uav_em import corridors as original
from src.uav_em import corridor_protocol as amended
from test_branch_spread_core import prepared,INCUMBENT
def test_five_legal_offered_IDs_are_all_retained_and_bad_optional_point_is_individual():
 p,menu=prepared();assert len(menu['nodes'])>=5
 ids=[n['id'] for n in menu['nodes'][:5]];text=json.dumps(dict(node_ids=ids,new_xy=[[55.,50.]]))
 assert not original.parse_proposal(text,p,menu,INCUMBENT,diverse=False)['schema_valid']
 result=amended.parse_proposal(text,p,menu,INCUMBENT,diverse=False)
 assert result['schema_valid'] and result['node_ids']==ids and len(result['rejected'])==1
 assert result['all_offered_valid_IDs_retained'] and result['partial_acceptance']


def test_node_count_amendment_preserves_numerical_sampling_paths_and_prices():
 p,menu=prepared();q,other=prepared();proposal=dict(node_ids=original.cover(menu['nodes']),new_nodes=[],numeric=True)
 a=original.build_graph(p,INCUMBENT,menu,proposal,seed=993033,settings=original.GraphSettings(sample_limit=16,optimize_paths=1))
 b=amended.build_graph(q,INCUMBENT,other,proposal,seed=993033,settings=amended.GraphSettings(sample_limit=16,optimize_paths=1))
 assert [(r['xy'],r['proxy']) for r in a['candidates']]==[(r['xy'],r['proxy']) for r in b['candidates']]
 assert [s['tree'] for s in a['searches']]==[s['tree'] for s in b['searches']]
 assert a['resources']==b['resources']


