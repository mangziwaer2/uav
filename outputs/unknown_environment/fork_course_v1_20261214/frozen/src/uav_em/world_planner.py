"""P11 full-world route pricing, GP discrepancy events, and causal LLM interface."""
from copy import deepcopy
import json,math,time
import numpy as np
from . import source_search as source
from . import branch_operator as branch
from .gp_pricing import FastGPPricing
from . import gp_pricing as gp
from .path_metrics import path_length
from . import warning as guided

class WorldPricing(FastGPPricing):
 def __init__(self,*args,worlds=(),**kwargs):
  self.worlds=worlds;self.world_cache={};self.world_receivers=0
  super().__init__(*args,**kwargs)
 def describe(self,route,*,complete=True,target=None,suffix_length=0.):
  v=super().describe(route,complete=complete,target=target,suffix_length=suffix_length)
  if not math.isfinite(v['proxy']) or not self.worlds:return v
  key=(tuple(map(tuple,route)),complete,tuple(target) if target is not None else None,suffix_length)
  if key in self.world_cache:return self.world_cache[key]
  xy,t,w=gp.receivers(route,self.now,step=.5);self.world_receivers+=len(xy)*len(self.worlds)
  if self.world_receivers>1000000:raise gp.ResourceStop('P11 world receiver budget exhausted')
  values=[float(w@source.evaluate_world(world['model'],xy,times=t)) for world in self.worlds]
  raw=[float(w@source.evaluate_world(world['model'],xy,'power_mean',times=t)) for world in self.worlds]
  # Same frozen GP pricing interval in every candidate, plus explicitly separate
  # complete conditional worlds. No cellwise maximum across exclusive worlds.
  qxy,qt,qw=gp.receivers(route,self.now,horizon=self.horizon,step=.25);mu,sd,code=self.query(qxy,qt)
  if np.any(code>=2):raise ValueError('GP unknown entered supported common interval')
  gp_risk=float(qw@10.**((mu+1.281551565545*sd+80)/10))
  model_cost=max(values);base_time=v['travel_s'];lower_time=(math.dist(route[-1],target)+suffix_length)/5 if not complete and target is not None else 0.
  result=dict(v,GP_common_mean_J=v['proxy'],world_I=raw,world_risk_I=values,world_ids=[x['id'] for x in self.worlds],
   model_assumption_s=path_length(route)/5.,GP_common_q90_I=gp_risk,
   proxy=self.cost_scale*(base_time+lower_time+max(model_cost,gp_risk)),
   world_power_ds_m=[5.*x for x in raw],world_risk_power_ds_m=[5.*x for x in values],GP_common_q90_power_ds_m=5.*gp_risk,
   objective='L_complete + max(full conditional power integrals ds, common GP q90 ds)' if self.cost_scale==5. else 'T_complete + max(full conditional world integrals, common GP q90 I)',full_world_priced=True,world_extrapolation_is_not_GP_observation=True)
  self.world_cache[key]=result;return result

class WarningDetector:
 def __init__(self,state=None):self.base=guided.EventWarningDetector.from_dict(state) if state else guided.EventWarningDetector()
 def to_dict(self):return self.base.to_dict()
 def evaluate(self,history,now,route,posterior=None,forecast=None,worlds=()):
  warning=self.base.evaluate(history,now,route,posterior=posterior,forecast=forecast)
  if not warning.get('new_sample') or not worlds:return warning
  sample=history[-1];xy=np.array([sample['position_m']]);mu,sd,code=posterior.predict(xy,np.array([now]));model=worlds[0]['model']
  previous=float(10*np.log10(source.evaluate_world(model,xy,'power_mean',times=[now])[0])-80)
  # New causal GP evidence, not periodic refreshing: only observed supported
  # rising risk that the old version underpredicted by at least 4dB.
  mismatch=bool(code[0]<2 and sample['interference_dbm']>=-84 and mu[0]>=-84 and mu[0]-previous>=4.)
  warning['old_world_check']=dict(issued_s=model['issued_s'],old_prediction_dbm=previous,current_GP_dbm=float(mu[0]),new_point_dbm=sample['interference_dbm'],mismatch=mismatch)
  if mismatch and not warning['event']:
   warning['event']=True;warning['reasons'].append('gp_supported_old_world_underprediction');self.base.state.update(last_alert_t=now,alert_count=self.base.state['alert_count']+1)
   warning['state']=deepcopy(self.base.state)
  return warning

def prepare(price,incumbent,worlds=()):
 model=None
 if worlds:
  raw=worlds[0]['model'];cells=[dict(c,mean_dbm=c['peak_dbm']) for c in raw['leaves'] if c['supported_fraction']>0]
  model=dict(parameters=raw['parameters'],leaves=cells)
 return branch.prepare(price,incumbent,source=model,representation='tree')

def enrich(price,built,history):
 branch.enrich_graph(price,built,history)
 if price.worlds:
  for r in built['candidates']:
   # q90_J in the interface is the complete conditional risk objective.
   r['GP_window_q90_J']=r['outlook']['window']['J_marginal_q90'];r['outlook']['window']['J_marginal_q90']=r['proxy']
  built['numeric_risk_best']=min(built['candidates'],key=lambda r:(r['proxy'],r['travel_s'],r['id']))['id']
 built['resources']['world_receivers']=price.world_receivers
 return built

def selection_public(price,built):
 p=branch.selection_public(price,built);p['allowed_route_ids']=[f"R{r['id']}" for r in built['candidates']]
 p['q90_J_semantics']='T + max of independent full-world risk integrals and common GP-window risk integral' if price.worlds else 'GP common-window marginal q90 heuristic'
 if price.worlds:
  p['equivalent_worlds']=source.compact_worlds(price.worlds)
  p['world_route_facts']={f"R{r['id']}":dict(worlds=r['world_ids'],full_world_I=r['world_I'],full_world_risk_I=r['world_risk_I'],GP_common_q90_I=r['GP_common_q90_I'],full_world_priced=True) for r in built['candidates']}
 p['required_schema']=dict(route_id=p['allowed_route_ids'][0],alternative_id=p['allowed_route_ids'][1] if len(p['allowed_route_ids'])>1 else p['allowed_route_ids'][0],comparison=dict(metric='q90_J',left_value='copy selected actual table number',relation='lt|eq|gt',right_value='copy alternative actual table number'),reason='brief factual tradeoff')
 if len(p['allowed_route_ids'])==1:
  row=built['candidates'][0];q=round(row['outlook']['window']['J_marginal_q90'],4)
  p['single_route_reply_template']=dict(route_id=p['allowed_route_ids'][0],alternative_id=p['allowed_route_ids'][0],comparison=dict(metric='q90_J',left_value=q,relation='eq',right_value=q),reason='唯一已核完整路线，明确采用，模型外推非安全保证。')
 return p

def parse_selection(text,built):return branch.parse_selection(source.unwrap(text),built)
def parse_nodes(text,price,prepared,route):return branch.parse_proposal(source.unwrap(text),price,prepared,route,diverse=True)

