"""Literal GP/known geometry only; no registered simulator or model calls."""
from dataclasses import replace
from copy import deepcopy
import json,math
import numpy as np
import pytest
from src.uav_em import corridors as graph
from src.uav_em import gp_pricing as gp
from test_gp_branch_core import pricing,Posterior
INCUMBENT=[[30.,35.],[80.,35.],[110.,50.]]


def prepared():
 p=pricing();p.settings=replace(p.settings,score_limit=50000,receiver_limit=900000)
 return p,graph.prepare(p,INCUMBENT)


def test_grouping_uses_complete_bypasses_and_includes_all_known_obstacles():
 p=pricing()
 above=[[30.,35.],[46.,60.],[64.,60.],[110.,50.]]
 above_other_anchor=[[30.,35.],[40.,32.],[46.,60.],[64.,60.],[110.,50.]]
 below=[[30.,35.],[46.,40.],[64.,40.],[110.,50.]]
 assert graph.corridor(above,p)==graph.corridor(above_other_anchor,p)
 assert graph.corridor(above,p)!=graph.corridor(below,p)
 nodes=[dict(id='A1',group_id='C1',side=-1,layer=1,seed_J=1.),dict(id='A2',group_id='C1',side=1,layer=2,seed_J=2.),dict(id='A3',group_id='C2',side=-1,layer=1,seed_J=10.)]
 assert 'A3' in graph.cover(nodes,limit=2)  # Costlier distinct corridor cannot disappear.


def test_real_menu_feedback_enforces_corridor_coverage_without_inventing_infeasible_groups():
 p,menu=prepared();assert menu['groups'] and len(menu['required_groups'])<=2
 for node in menu['nodes']:
  assert p.legal(node['seed_xy'],True) and math.isfinite(node['seed_J'])
  assert node['group_id'] in [g['id'] for g in menu['groups']]
 ids=[]
 for g in menu['groups']:
  if g['id'] in menu['required_groups']:ids.append(g['node_ids'][0])
 result=graph.parse_proposal(json.dumps(dict(node_ids=ids,new_xy=[])),p,menu,INCUMBENT)
 assert result['schema_valid'] and set(result['covered_groups'])>=set(menu['required_groups'])
 if len(menu['required_groups'])>1:
  missing=graph.parse_proposal(json.dumps(dict(node_ids=[ids[0]],new_xy=[])),p,menu,INCUMBENT)
  assert not missing['schema_valid'] and missing['missing_groups'] and missing['accepted_node_ids']
 free=graph.parse_proposal('{"node_ids":[],"new_xy":[]}',p,menu,INCUMBENT,diverse=False)
 assert free['schema_valid'] and not free['coverage_enforced']


def test_plain_RRT_graph_keeps_common_corridors_and_all_actual_proposal_nodes():
 p,menu=prepared();private=[menu['nodes'][0]['id']]
 result=graph.build_graph(p,INCUMBENT,menu,dict(node_ids=private,new_nodes=[]),seed=992011,settings=graph.GraphSettings(sample_limit=24,optimize_paths=2))
 assert result['graph']['ordinary_RRT'] and result['resources']['samples']<=24 and not result['local_repairs']
 assert result['graph']['catalog_corridors']==result['graph']['seed_corridors']
 assert private[0] in [n['id'] for n in result['graph']['nodes']]
 assert all(s['informed_samples']==0 and s['warm_nodes']==0 and s['connection']=='ordinary_RRT_star_only' for s in result['searches'])
 assert all(p.legal(r['xy'],True) for r in result['candidates'])
 assert result['candidates'][0]['id']==0 and result['candidates'][0]['xy']==INCUMBENT
 assert result['selected'] is None


def test_unknown_tail_never_enters_mean_or_upper_I_or_supported_summary():
 class Sentinel(Posterior):
  def predict(self,xy,t):
   mean,std,code=super().predict(xy,t);bad=np.asarray(xy)[:,0]>60.;code[bad]=2;mean[bad]=np.nan;std[bad]=np.nan
   return mean,std,code
 p=gp.GPPricing([],4.,[30.,35.],20.,INCUMBENT,posterior=Sentinel())
 row=dict(xy=INCUMBENT,**p.describe(INCUMBENT));outlook=graph.route_outlook(p,row)
 assert not outlook['unknown_I_used'] and outlook['tail']['unknown_s']>0 and outlook['tail']['supported_mean_dbm'] is None
 assert outlook['window']['I_marginal_q90']>=row['gp_I'] and math.isfinite(outlook['window']['J_marginal_q90'])
 graph.wire(outlook)  # allow_nan=False must succeed, not hide sentinel leakage.


def test_future_features_do_not_change_mean_objective_and_survive_wire_roundtrip():
 p,menu=prepared();result=graph.build_graph(p,INCUMBENT,menu,dict(node_ids=[],new_nodes=[]),seed=992012,settings=graph.GraphSettings(sample_limit=16,optimize_paths=1))
 before=[r['proxy'] for r in result['candidates']]
 history=[dict(time_seconds=t,interference_dbm=-90.+t) for t in (1.,2.,3.,4.)]
 graph.enrich_graph(p,result,history);public=graph.selection_public(p,result)
 assert [r['proxy'] for r in result['candidates']]==before
 assert abs(public['facts']['history.trend']['recent_measurement_slope_db_per_s']-1.)<1e-9
 stored=json.loads(graph.wire(public))
 from src.uav_em.decision import decision_messages
 a=decision_messages(public,'select');b=decision_messages(stored,'select')
 assert a[0]==b[0] and json.loads(a[1]['content'])==json.loads(b[1]['content'])
 assert all(r['outlook']['window']['J_marginal_q90']>=r['proxy'] for r in result['candidates'])


def test_short_reason_must_cite_actual_selected_and_compared_route_facts():
 built=dict(candidates=[dict(id=0),dict(id=4)])
 value=dict(route_id='R4',alternative_id='R0',evidence_ids=['R4.window','R0.tail'],reason='均值代价略高，但当前GP趋势与支持情况支持该备选；未知区域仍未知。')
 parsed=graph.parse_selection(json.dumps(value),built,reason=True)
 assert parsed['schema_valid'] and parsed['route_id']==4 and parsed['reason_citations_validated']
 assert not parsed['reason_semantic_truth_independently_verified']
 bad=deepcopy(value);bad['evidence_ids']=['R0.tail'];assert not graph.parse_selection(json.dumps(bad),built,reason=True)['schema_valid']
 bad=deepcopy(value);bad['evidence_ids']=['R4.future_truth','R0.tail'];assert not graph.parse_selection(json.dumps(bad),built,reason=True)['schema_valid']
 assert graph.parse_selection('{"route_id":"R4"}',built)['schema_valid']
 assert not graph.parse_selection('{"route_id":"R4"}',built,reason=True)['schema_valid']
