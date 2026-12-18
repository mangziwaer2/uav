"""Validate every offered node ID and optional point without batch truncation."""
from copy import deepcopy
import json,math
from . import source_search as source
from . import world_planner as core
from .io import wire
ORIGINAL_NODE_PARSER=core.parse_nodes


def parse_nodes(text,price,prepared,route):
 try:
  raw=json.loads(source.unwrap(text))
  if not isinstance(raw,dict) or set(raw)!={'node_ids','new_xy'} or not isinstance(raw['node_ids'],list) or not isinstance(raw['new_xy'],list):return ORIGINAL_NODE_PARSER(text,price,prepared,route)
  ids=deepcopy(raw['node_ids']);new=[];mapped=[];rejected=[]
  for i,point in enumerate(raw['new_xy']):
   hit=None
   if isinstance(point,list) and len(point)==2 and all(type(v) in (int,float) and math.isfinite(v) for v in point):
    hit=next((n for n in prepared['nodes'] if [round(float(x),2) for x in n['xy']]==point),None)
   if hit:
    if hit['id'] not in ids:ids.append(hit['id'])
    mapped.append(dict(raw_index=i,coordinate=point,offered_id=hit['id']))
   elif len(new)<2:new.append(point)
   else:rejected.append(dict(raw_index=i,value=point,reason='exceeds_new_coordinate_domain'))
  parsed=ORIGINAL_NODE_PARSER(wire(dict(node_ids=ids,new_xy=new)).decode(),price,prepared,route)
  parsed.update(canonicalized_offered_coordinates=mapped,excess_new_points_rejected=rejected,original_raw=raw,legal_IDs_not_discarded_for_coordinate_count=True)
  return parsed
 except (ValueError,TypeError,KeyError):return ORIGINAL_NODE_PARSER(text,price,prepared,route)


