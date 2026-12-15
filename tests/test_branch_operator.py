"""Handwritten causal fixtures, never registered fields, labels or model calls."""
from copy import deepcopy
from dataclasses import replace
import json,math
import numpy as np
import pytest
from src.uav_em import branch_operator as graph
from test_gp_branch_core import pricing,Posterior
INCUMBENT=[[30.,35.],[80.,35.],[110.,50.]]
HISTORY=[dict(position_m=[10.+5*i,40.+i],time_seconds=float(i),interference_dbm=-95.+3*i) for i in range(5)]

@pytest.mark.parametrize('optimized',[False,True])
def test_both_connectors_preserve_legal_routes_and_sample_budget(optimized):
 p=pricing();p.settings=replace(p.settings,score_limit=50000,receiver_limit=900000)
 prepared=graph.prepare(p,INCUMBENT)
 built=graph.build_graph(p,INCUMBENT,prepared,dict(node_ids=[],new_nodes=[]),seed=42,optimized=optimized,settings=graph.GraphSettings(sample_limit=24,optimize_paths=1))
 assert built['resources']['samples']<=24 and built['graph']['ordinary_RRT'] is not optimized
 assert all(p.legal(r['xy'],True) for r in built['candidates'])
 assert built['candidates'][0]['xy']==INCUMBENT
 if optimized:assert built['local_repairs'] and any(s['warm_nodes'] for s in built['searches'])
 else:assert not built['local_repairs'] and all(not s['warm_nodes'] for s in built['searches'])

def test_false_comparison_rejected_without_substituting_legal_model_choice():
 def row(i,j):return dict(id=i,travel_s=20.,proxy=j,outlook=dict(window=dict(J_marginal_q90=j+4),tail=dict(unknown_s=5.)),turns=dict(max_turn_deg=40.))
 built=dict(candidates=[row(0,22.),row(1,25.)]);value=dict(route_id='R1',alternative_id='R0',comparison=dict(metric='q90_J',left_value=29.,relation='gt',right_value=26.),reason='我愿意为这条公开合法路线付出代价，未知仍未知。')
 parsed=graph.parse_selection(json.dumps(value),built)
 assert parsed['schema_valid'] and parsed['route_id']==1 and parsed['comparison_tool_verified']
 value['comparison']['relation']='lt';bad=graph.parse_selection(json.dumps(value),built)
 assert not bad['schema_valid'] and bad['expected']['relation']=='gt'
 assert graph.turns([[0,0],[1,0],[1,0],[1,1]])['max_turn_deg']==90.


def test_valid_public_complete_corridors_survive_shortest_reconnection():
 p=pricing();p.settings=replace(p.settings,score_limit=50000,receiver_limit=900000)
 prepared=graph.prepare(p,INCUMBENT)
 built=graph.build_graph(p,INCUMBENT,prepared,dict(node_ids=[],new_nodes=[]),seed=42,optimized=True,
     settings=graph.GraphSettings(sample_limit=8,optimize_paths=1))
 for group in prepared['groups']:
  assert any(graph._key(row['corridor_signature'])==graph._key(group['signature']) for row in built['candidates'])

