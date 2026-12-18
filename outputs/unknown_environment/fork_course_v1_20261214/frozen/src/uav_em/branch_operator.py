"""P10 explicit ordinary/optimized connector and verifiable branch decisions."""
from dataclasses import dataclass
from copy import deepcopy
import json,math,random
import numpy as np
from . import corridors as old
from . import corridor_protocol as amended
from .corridors import *
from .corridors import _key, _profile
from .corridor_protocol import GraphSettings,parse_proposal
from .path_metrics import path_length

@dataclass(frozen=True)
class GraphSettings(amended.GraphSettings):
    max_active_per_layer:int=30

def build_graph(price,incumbent,prepared,proposal,*,seed,settings=GraphSettings(),optimized=False):
    nodes=deepcopy(prepared['nodes'])+deepcopy(proposal.get('new_nodes',[]));lookup={n['id']:n for n in nodes}
    common=cover(prepared['nodes']);private=proposal.get('node_ids',[])+[n['id'] for n in proposal.get('new_nodes',[])]
    active=[]
    for layer in (1,2):
        ids=[i for i in common+private if i in lookup and lookup[i]['layer']==layer]
        for i in ids:
            if i not in active and sum(lookup[j]['layer']==layer for j in active)<settings.max_active_per_layer:active.append(i)
    nodes=[lookup[i] for i in active];geometry=base.simple_candidates(price,incumbent,[n['xy'] for n in nodes]);shortest=visibility(geometry)
    candidates=[];seen={};searches=[];repairs=[];rejected=[]
    def add(route,via,origin):
        key=shape_key(route)
        if key in seen:
            existing=candidates[seen[key]]
            if via not in existing['via_aliases']:existing['via_aliases'].append(via)
            return existing
        value=price.describe(route)
        if not math.isfinite(value['proxy']):return None
        row=dict(id=len(candidates),xy=deepcopy(route),via=via,via_aliases=[via],origin=origin,corridor_signature=corridor(route,price),**value)
        seen[key]=row['id'];candidates.append(row);return row
    incumbent_row=add(incumbent,[],'incumbent')
    if incumbent_row is None:raise ValueError('committed incumbent is not fully legal/comparable')
    # A shortest geometric reconnection can leave the common supported GP
    # window even when the original complete corridor was legal and priced.
    # Preserve that actual channel before trying alternative connections.
    for group in prepared['groups']:
        route=group['example_complete_xy']
        via=sorted((i for i in active if any(math.dist(lookup[i]['xy'],p)<1e-8 for p in route[1:-1])),
                   key=lambda i:next(k for k,p in enumerate(route) if math.dist(lookup[i]['xy'],p)<1e-8))
        add(route,via,'public_complete_corridor')
    sequences=[[n['id']] for n in nodes]
    sequences += [[a['id'],b['id']] for a in nodes if a['layer']==1 for b in nodes if b['layer']==2 and a['group_id']==b['group_id']]
    for via in sequences[:settings.max_seed_paths-1]:
        stops=[price.position,*[lookup[i]['xy'] for i in via],[110.,50.]]
        pieces=[shortest(a,b) for a,b in zip(stops,stops[1:])]
        if not all(pieces):rejected.append(dict(via=via,reason='no_geometry_connection'));continue
        route=[*pieces[0]]
        for piece in pieces[1:]:route.extend(piece[1:])
        row=add(route,via,'graph_seed')
        if row is None:rejected.append(dict(via=via,reason='complete_resource_or_common_GP_window'))
    required=[g['signature'] for g in prepared['groups']]
    seeds=representatives(candidates[1:],price,settings.optimize_paths,required_signatures=required)
    segment_counts=sum(len(r['via'])+1 for r in seeds);remaining_samples=settings.sample_limit;remaining_segments=segment_counts
    try:
        for row in seeds:
            route=deepcopy(row['xy']);via=row['via'];stops=[lookup[i]['xy'] for i in via]+[[110.,50.]];cursor=0
            for target in stops:
                index=next(i for i in range(cursor+1,len(route)) if math.dist(route[i],target)<1e-8)
                prefix=route[:cursor+1];segment=route[cursor:index+1];suffix=route[index:]
                prefix_length=path_length(prefix);suffix_length=path_length(suffix)
                def callback(local):
                    joined=prefix[:-1]+[list(p) for p in local]
                    if math.dist(local[-1],target)<1e-8:return price.describe(joined+suffix[1:])['proxy']
                    return price.describe(joined,complete=False,target=target,suffix_length=suffix_length)['proxy']
                samples=max(1,remaining_samples//max(1,remaining_segments));remaining_segments-=1;remaining_samples-=samples
                if optimized:
                    variants=[segment[:j]+segment[j+1:] for j in range(1,len(segment)-1)]
                    delta=np.asarray(target)-segment[0];normal=np.array([-delta[1],delta[0]])/max(np.linalg.norm(delta),1e-9)
                    for frac in (.33,.66):
                        center=(1-frac)*np.asarray(segment[0])+frac*np.asarray(target)
                        for offset in (-8.,-4.,4.,8.):variants.append([segment[0],(center+offset*normal).tolist(),target])
                    best=callback(segment);accepted=0
                    for variant in variants[:12]:
                        value=callback(variant)
                        if value<best:segment=variant;best=value;accepted+=1
                    repairs.append(dict(via=via,trials=min(12,len(variants)),accepted=accepted))
                result=search(price.geo,segment[0],target,callback,seed=seed+101*len(searches),samples=samples,
                    incumbent=segment,edge_limit=settings.edge_limit,score_limit=settings.per_search_score_limit,record_tree=True,
                    informed=optimized,length_bound=(lambda score: min(125.-price.flown-prefix_length-suffix_length,5./price.cost_scale*min(score if score is not None else row["proxy"],row["proxy"])-prefix_length-suffix_length)) if optimized else None,warm_start=optimized)
                result.update(graph_via=via,segment_from=prefix[-1],segment_to=target,prefix_xy=prefix,
                              suffix_xy=suffix,connection='optimized_RRT_star' if optimized else 'ordinary_RRT_star_only',edge_cost_context='whole root prefix and arrival time')
                searches.append(result)
                chosen=[list(p) for p in result['route']] if result['route'] is not None else segment
                route=prefix[:-1]+chosen+suffix[1:];cursor=len(prefix)-1+len(chosen)-1
            add(route,via,'ordinary_RRT_graph_path')
    except base.ResourceStop as error:stop_reason=str(error)
    else:stop_reason=None
    kept=representatives(candidates,price,settings.catalog_paths,keep_first=True,required_signatures=required)
    tail=kept[1:];random.Random(seed+9001).shuffle(tail);kept=[kept[0],*tail]
    # Catalog IDs are stable small IDs; R0 explicitly retains the old legal route.
    catalog=[];edges=[];graph_nodes=[dict(id='C',xy=price.position,layer=0,origin='current'),dict(id='G',xy=[110.,50.],layer=3,origin='mission_goal')]
    used=set()
    for i,row in enumerate(kept):
        row=deepcopy(row);row['archive_id']=row['id'];row['id']=i;catalog.append(row)
        node_ids=['C',*row['via'],'G'];stops=[price.position,*[lookup[n]['xy'] for n in row['via']],[110.,50.]]
        start=0;edge_ids=[]
        for j,target in enumerate(stops[1:]):
            end=next(k for k in range(start+1,len(row['xy'])) if math.dist(row['xy'][k],target)<1e-8)
            edge_id=f'E{len(edges)+1}';edge_ids.append(edge_id)
            edges.append(dict(id=edge_id,from_node=node_ids[j],to_node=node_ids[j+1],xy=row['xy'][start:end+1],route_id=i,
                arrival_start_s=(price.arrival_time(row['xy'][:start+1],speed=row.get('speed_mps',5.)) if hasattr(price,'arrival_time') else price.now+path_length(row['xy'][:start+1])/5.),
                arrival_end_s=(price.arrival_time(row['xy'][:end+1],speed=row.get('speed_mps',5.)) if hasattr(price,'arrival_time') else price.now+path_length(row['xy'][:end+1])/5.),
                context='path-specific; price whole route, not sum independent edge maxima'))
            start=end
        row['node_ids']=node_ids;row['edge_ids']=edge_ids;used.update(row['via'])
    graph_nodes.extend(dict({k:v for k,v in lookup[n].items() if k!='seed_xy'},actor_priority=('llm' if n in private and not proposal.get('numeric') else 'numeric'),in_catalog=n in used) for n in active)
    return dict(candidates=catalog,all_candidates=candidates,selected=None,
        graph=dict(nodes=graph_nodes,edges=edges,paths=[dict(id=r['id'],node_ids=r['node_ids'],edge_ids=r['edge_ids'],xy=r['xy']) for r in catalog],
                   actual_multi_anchor_paths=sum(len(r['via'])>=2 for r in catalog),incumbent_route_id='R0',
                   seed_corridors=len({_key(corridor(r['xy'],price)) for r in candidates}),catalog_corridors=len({_key(corridor(r['xy'],price)) for r in catalog}),
                   public_groups=prepared['groups'],required_groups=prepared['required_groups'],ordinary_RRT=not optimized,proposal_node_ids=private),
        searches=searches,local_repairs=repairs,rejected_connections=rejected,common_window_s=price.horizon,stop_reason=stop_reason,
        resources=dict(samples=sum(s['samples'] for s in searches),score_calls=price.calls,gp_receivers=price.points,
            actual_GP_evaluations=getattr(price.model,'evaluated',price.points),unknown_rejections=price.unknown_rejections,
            geometry_cache=dict(getattr(price.geo,'statistics',{}))),
        proposal=deepcopy(proposal),numeric_best=min(catalog,key=lambda r:(r['proxy'],r['travel_s'],r['id']))['id'])



def turns(route):
 delta=np.diff(np.asarray(route,float),axis=0);norm=np.linalg.norm(delta,axis=1);delta=delta[norm>1e-7];norm=norm[norm>1e-7]
 if len(delta)<2:return dict(total_turn_deg=0.,max_turn_deg=0.,effective_bends=0)
 angles=np.degrees(np.arccos(np.clip(np.sum(delta[:-1]*delta[1:],axis=1)/(norm[:-1]*norm[1:]),-1,1)))
 return dict(total_turn_deg=float(angles.sum()),max_turn_deg=float(angles.max()),effective_bends=int((angles>3.).sum()))

def prepare(price,incumbent,*,source=None,representation='tree'):
 result=old.prepare(price,incumbent,settings=GraphSettings())
 if source is None:return result
 # Source-guided coordinates are checked by the existing public geometry and GP
 # kernel. They supplement, never remove, public numerical corridors.
 if representation=='tree':
  cells=[c for c in source['leaves'] if c['mean_dbm'] is not None]
  cells=sorted(cells,key=lambda c:c['mean_dbm'],reverse=True)[:2]
  pts=[]
  for c in cells:
   x0,y0,x1,y1=c['bounds'];pts.extend([[(x0+x1)/2,y0-3],[(x0+x1)/2,y1+3]])
 else:
  p=source['parameters'];pts=[]
  for j in (0,6):pts.extend([[p[j],p[j+1]-1.5*p[j+3]],[p[j],p[j+1]+1.5*p[j+3]]])
 for i,point in enumerate(pts):
  if any(math.dist(point,n['xy'])<1 for n in result['nodes']):continue
  parsed=amended.parse_proposal(wire(dict(node_ids=[],new_xy=[point])).decode(),price,result,incumbent,diverse=False)
  if parsed.get('schema_valid') and parsed.get('new_nodes'):
   n=parsed['new_nodes'][0];n['id']='Q'+str(i+1);n['origin']='public_equivalent_boundary';result['nodes'].append(n)
 # Recompute whole-route corridor membership after supplementation.
 for n in result['nodes']:
  signature=old.corridor(n['seed_xy'],price);key=_key(signature)
  found=next((g for g in result['groups'] if _key(g['signature'])==key),None)
  if found is None:
   found=dict(id='C'+str(len(result['groups'])+1),node_ids=[],signature=signature,example_complete_xy=n['seed_xy']);result['groups'].append(found)
  n['group_id']=found['id'];n['corridor_signature']=signature
  if n['id'] not in found['node_ids']:found['node_ids'].append(n['id'])
 return result

def enrich_graph(price,built,history):
 old.enrich_graph(price,built,history)
 for row in built['candidates']:row['turns']=turns(row['xy'])
 return built

def selection_public(price,built):
 result=old.selection_public(price,built)
 result['comparison_columns']=['route','T','mean_J','q90_J','max_turn_deg','unknown_tail_s']
 result['comparison_table']=[[f"R{r['id']}",round(r['travel_s'],4),round(r['proxy'],4),round(r['outlook']['window']['J_marginal_q90'],4),round(r['turns']['max_turn_deg'],4),round(r['outlook']['tail']['unknown_s'],4)] for r in built['candidates']]
 result['required_schema']=dict(route_id='R#',alternative_id='R#',comparison=dict(metric='q90_J',left_value=0.,relation='lt|eq|gt',right_value=0.),reason='brief tradeoff, no invented future')
 return result

def parse_selection(text,built,*,checked=True):
 if not checked:return old.parse_selection(text,built,reason=True)
 try:
  o=json.loads(text)
  if set(o)!={'route_id','alternative_id','comparison','reason'}:raise ValueError('return route_id,alternative_id,comparison,reason exactly')
  chosen=old.parse_selection(wire(dict(route_id=o['route_id'])).decode(),built)
  alt=old.parse_selection(wire(dict(route_id=o['alternative_id'])).decode(),built)
  if not chosen['schema_valid'] or not alt['schema_valid']:raise ValueError('listed R IDs required')
  rows={r['id']:r for r in built['candidates']};a=rows[chosen['route_id']];b=rows[alt['route_id']]
  if len(rows)>1 and a['id']==b['id']:raise ValueError('compare a distinct listed alternative')
  def metrics(r):return dict(T=r['travel_s'],mean_J=r['proxy'],q90_J=r['outlook']['window']['J_marginal_q90'],max_turn_deg=r['turns']['max_turn_deg'],unknown_tail_s=r['outlook']['tail']['unknown_s'])
  c=o['comparison']
  if not isinstance(c,dict) or set(c)!={'metric','left_value','relation','right_value'}:raise ValueError('exact metric,left_value,relation,right_value comparison')
  if c['metric'] not in metrics(a):raise ValueError('metric must use comparison_table columns')
  x=metrics(a)[c['metric']];y=metrics(b)[c['metric']]
  if any(type(c[k]) not in (int,float) or not math.isfinite(c[k]) for k in ('left_value','right_value')):raise ValueError('finite numeric compared values required')
  rel='eq' if abs(x-y)<=.0002 else 'lt' if x<y else 'gt'
  if abs(x-c['left_value'])>.002 or abs(y-c['right_value'])>.002 or c['relation']!=rel:
   return dict(schema_valid=False,error='comparison differs from tool facts; reconsider and resend actual model decision',expected=dict(metric=c['metric'],left_value=round(x,4),relation=rel,right_value=round(y,4)))
  if not isinstance(o['reason'],str) or not 1<=len(o['reason'])<=600:raise ValueError('brief reason required')
  if any(w in o['reason'].lower() for w in ('保证安全','未知区域安全','source is strengthening','源正在增强')):raise ValueError('unsupported safety/temporal claim')
  chosen.update(alternative_id=alt['route_id'],comparison=c,reason=o['reason'],comparison_tool_verified=True,natural_language_fully_verified=False)
  return chosen
 except (ValueError,TypeError,KeyError) as e:return dict(schema_valid=False,error=str(e))

