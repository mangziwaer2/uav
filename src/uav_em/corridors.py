"""P9: corridor coverage, ordinary RRT*, public outlook and brief decision reasons.

Only causal GP-derived features are used. Unknown means never enter any I;
window-external support summaries are facts, not an invented whole-route cost.
"""
from copy import deepcopy
from dataclasses import dataclass
import json,math,random
import numpy as np
from . import branch_graph as previous
from . import gp_pricing as base
from .rrt import search
from .path_metrics import path_length

wire=previous.wire
shape_key=previous.shape_key
visibility=previous.visibility

@dataclass(frozen=True)
class GraphSettings:
    sample_limit:int=384
    edge_limit:int=4000
    per_search_score_limit:int=3000
    max_seed_paths:int=32
    optimize_paths:int=4  # Number of ordinary-RRT connection paths; no optimized variant.
    catalog_paths:int=6
    max_active_per_layer:int=10
    offsets_m:tuple=(-20.,-15.,-10.,-5.,0.,5.,10.,15.,20.)


def corridor(route,price):
    """Actual complete-path crossings of ALL known rectangular footprints.

    P8 selected common anchors by their local point-side labels. Two such
    anchors can both connect through the same complete-route bypass corridor.
    """
    result=[];start=np.asarray(price.position,float);goal=np.asarray([110.,50.]);axis=goal-start
    length=float(np.linalg.norm(axis));tangent=axis/max(length,1e-12);normal=np.array([-tangent[1],tangent[0]])
    footprints=[*price.geo.boxes,*price.geo.building_bounds]
    for number,(lo,hi) in enumerate(footprints):
        center=(np.asarray(lo)+hi)/2;advance=float((center-start)@tangent)
        if advance<=.1 or advance>=length-.1:continue
        crossings=[]
        for a,b in zip(route,route[1:]):
            a=np.asarray(a);b=np.asarray(b);da=float((a-center)@tangent);db=float((b-center)@tangent)
            if da*db<=0 and abs(db-da)>1e-9:
                point=a+(-da/(db-da))*(b-a);crossings.append(float((point-center)@normal))
        if crossings:
            # A looping path is a separate mixed corridor, not a fake shortcut.
            signs=tuple(sorted(set(int(np.sign(x)) for x in crossings)))
            result.append((number,signs))
    if result:return ('obstacle',*result)
    xy,_,_=base.receivers(route,price.now,horizon=min(6.,path_length(route)/5.),step=.5)
    signed=(xy-start)@normal if len(xy) else np.array([0.])
    low=float(signed.min());high=float(signed.max())
    side=1 if high>1.5 and high>=abs(low) else -1 if low< -1.5 else 0
    return ('lateral',side)


def _key(value):return wire(value).decode()

def _profile(route,price):
    # Fixed progress samples compare whole shapes, not just waypoint coordinates.
    fractions=np.linspace(0.,1.,17);length=path_length(route)
    return np.asarray([base.at_distance(route,float(f*length))[:2] for f in fractions])

def prepare(price,incumbent,*,settings=GraphSettings()):
    result=previous.prepare(price,incumbent,settings=settings)
    keys=sorted({_key(corridor(n['seed_xy'],price)) for n in result['nodes']})
    groups={key:f'C{i+1}' for i,key in enumerate(keys)}
    descriptions=[]
    for key in keys:
        members=[n for n in result['nodes'] if _key(corridor(n['seed_xy'],price))==key]
        for n in members:n['group_id']=groups[key];n['corridor_signature']=json.loads(key)
        # Public geometry-only summaries, useful even when only one side is legal.
        representative=min(members,key=lambda n:(n['seed_J'],n['id']))
        descriptions.append(dict(id=groups[key],node_ids=[n['id'] for n in members],signature=json.loads(key),
                                 example_complete_xy=representative['seed_xy']))
    # At most two most spatially separated feasible corridor groups are mandatory.
    required=[g['id'] for g in descriptions]
    if len(required)>2:
        pairs=[(float(np.linalg.norm(_profile(a['example_complete_xy'],price)-_profile(b['example_complete_xy'],price),axis=1).mean()),a['id'],b['id'])
               for i,a in enumerate(descriptions) for b in descriptions[i+1:]]
        _,a,b=max(pairs);required=[a,b]
    result.update(groups=descriptions,required_groups=required,point_sides_are_not_corridors=True)
    return result


def cover(nodes,limit=4):
    """Keep whole-route corridor coverage before using predicted cost."""
    ids=[];groups=sorted({n['group_id'] for n in nodes})
    for group in groups:
        rows=sorted((n for n in nodes if n['group_id']==group),key=lambda n:(n['seed_J'],n['id']))
        if rows and len(ids)<limit:ids.append(rows[0]['id'])
    for layer in (1,2):
        for group in groups:
            rows=sorted((n for n in nodes if n['group_id']==group and n['layer']==layer and n['id'] not in ids),key=lambda n:(n['seed_J'],n['id']))
            if rows and len(ids)<limit:ids.append(rows[0]['id'])
    return ids


def proposal_public(price,history,incumbent,warning,prepared):
    result=previous.proposal_public(price,history,incumbent,warning,prepared)
    result['node_columns'].append('corridor_group')
    for row,n in zip(result['feasible_nodes'],prepared['nodes']):row.append(n['group_id'])
    result.update(corridor_groups=prepared['groups'],required_groups=prepared['required_groups'],
                  coverage_rule='Whole complete-route corridors, not the side of individual points. Shared numerical coverage remains available in every arm.')
    return result


def parse_proposal(text,price,prepared,incumbent,*,diverse=True):
    try:
        value=json.loads(text)
        if not isinstance(value,dict) or set(value)!={'node_ids','new_xy'}:raise ValueError('return exactly node_ids and new_xy')
        answer=previous.parse_proposal(text,price,prepared,incumbent)
        if not answer['schema_valid']:return answer
        menu={n['id']:n for n in prepared['nodes']};by_signature={_key(g['signature']):g['id'] for g in prepared['groups']}
        for n in answer['new_nodes']:
            signature=corridor(n['seed_xy'],price);n['corridor_signature']=signature
            n['group_id']=by_signature.get(_key(signature),'XG'+n['id'])
            menu[n['id']]=n
        covered=sorted({menu[i]['group_id'] for i in answer['node_ids']}|{n['group_id'] for n in answer['new_nodes']})
        missing=sorted(set(prepared['required_groups'])-set(covered))
        if diverse and missing:
            return dict(schema_valid=False,error='proposals describe alternatives, not a single chosen route; cover the offered feasible corridor groups',
                        accepted_node_ids=answer['node_ids'],new_nodes=answer['new_nodes'],rejected=answer['rejected'],
                        missing_groups=missing,feasible_ids_by_group={g['id']:g['node_ids'] for g in prepared['groups'] if g['id'] in missing})
        answer.update(covered_groups=covered,required_groups=prepared['required_groups'],coverage_enforced=diverse)
        return answer
    except (ValueError,TypeError,KeyError) as error:return dict(schema_valid=False,error=str(error),rejected=[])


def representatives(rows,price,limit,keep_first=False,required_signatures=()):
    if not rows:return []
    ordered=sorted(rows,key=lambda r:(r['proxy'],r['travel_s'],r.get('id',0)))
    selected=[rows[0]] if keep_first else []
    if ordered[0] not in selected:selected.append(ordered[0])
    for signature in required_signatures:
        choices=[r for r in ordered if _key(corridor(r['xy'],price))==_key(signature)]
        if choices and choices[0] not in selected and len(selected)<limit:selected.append(choices[0])
    seen={_key(corridor(r['xy'],price)) for r in selected}
    for row in ordered:
        key=_key(corridor(row['xy'],price))
        if key not in seen and len(selected)<limit:selected.append(row);seen.add(key)
    # Fill remaining slots by spatial separation, never many near-identical cheap paths.
    profiles={id(r):_profile(r['xy'],price) for r in rows}
    while len(selected)<min(limit,len(rows)):
        eligible=[r for r in rows if r not in selected and all(shape_key(r['xy'])!=shape_key(s['xy']) for s in selected)]
        if not eligible:break
        def key(r):
            distance=min(float(np.linalg.norm(profiles[id(r)]-profiles[id(s)],axis=1).mean()) for s in selected)
            return (distance,-r['proxy'],-r.get('id',0))
        selected.append(max(eligible,key=key))
    return selected


def build_graph(price,incumbent,prepared,proposal,*,seed,settings=GraphSettings()):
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
                result=search(price.geo,segment[0],target,callback,seed=seed+101*len(searches),samples=samples,
                    incumbent=segment,edge_limit=settings.edge_limit,score_limit=settings.per_search_score_limit,record_tree=True,
                    informed=False,length_bound=None,warm_start=False)
                result.update(graph_via=via,segment_from=prefix[-1],segment_to=target,prefix_xy=prefix,
                              suffix_xy=suffix,connection='ordinary_RRT_star_only',edge_cost_context='whole root prefix and arrival time')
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
                arrival_start_s=price.now+path_length(row['xy'][:start+1])/5.,arrival_end_s=price.now+path_length(row['xy'][:end+1])/5.,
                context='path-specific; price whole route, not sum independent edge maxima'))
            start=end
        row['node_ids']=node_ids;row['edge_ids']=edge_ids;used.update(row['via'])
    graph_nodes.extend(dict({k:v for k,v in lookup[n].items() if k!='seed_xy'},actor_priority=('llm' if n in private and not proposal.get('numeric') else 'numeric'),in_catalog=n in used) for n in active)
    return dict(candidates=catalog,all_candidates=candidates,selected=None,
        graph=dict(nodes=graph_nodes,edges=edges,paths=[dict(id=r['id'],node_ids=r['node_ids'],edge_ids=r['edge_ids'],xy=r['xy']) for r in catalog],
                   actual_multi_anchor_paths=sum(len(r['via'])>=2 for r in catalog),incumbent_route_id='R0',
                   seed_corridors=len({_key(corridor(r['xy'],price)) for r in candidates}),catalog_corridors=len({_key(corridor(r['xy'],price)) for r in catalog}),
                   public_groups=prepared['groups'],required_groups=prepared['required_groups'],ordinary_RRT=True,proposal_node_ids=private),
        searches=searches,local_repairs=repairs,rejected_connections=rejected,common_window_s=price.horizon,stop_reason=stop_reason,
        resources=dict(samples=sum(s['samples'] for s in searches),score_calls=price.calls,gp_receivers=price.points,
            actual_GP_evaluations=getattr(price.model,'evaluated',price.points),unknown_rejections=price.unknown_rejections,
            geometry_cache=dict(getattr(price.geo,'statistics',{}))),
        proposal=deepcopy(proposal),numeric_best=min(catalog,key=lambda r:(r['proxy'],r['travel_s'],r['id']))['id'])



def route_outlook(price,row):
    """Public forecast summaries; unknown means are never averaged/exponentiated."""
    xy,t,w=base.receivers(row['xy'],price.now,horizon=price.horizon,step=price.settings.quadrature_s)
    mean,std,code=price.query(xy,t)
    if np.any(code>=2):raise ValueError('catalog has unknown in common price window')
    third=max(1,len(mean)//3)
    window=dict(progress_trend_db=float(np.mean(mean[-third:])-np.mean(mean[:third])),peak_mean_dbm=float(mean.max()),
                mean_std_db=float(w@std/w.sum()),I_marginal_q90=float(w@10.**((mean+1.281551565545*std+80.)/10.)))
    window['J_marginal_q90']=row['travel_s']+window['I_marginal_q90']
    # Future-clock GP queries are predictions from the frozen past, never measurements.
    xy,t,w=base.receivers(row['xy'],price.now,step=.5);mean,std,code=price.query(xy,t)
    tail=t>=price.now+price.horizon-1e-9;known=(code<2)&tail;unknown=(code>=2)&tail
    future=dict(supported_s=float(w[known].sum()),unknown_s=float(w[unknown].sum()),
                supported_mean_dbm=float(np.average(mean[known],weights=w[known])) if known.any() else None,
                supported_max_std_db=float(std[known].max()) if known.any() else None,
                outside_window_I='UNPRICED')
    return dict(window=window,tail=future,margin=dict(remaining_m=125.-row['total_length_m']),unknown_I_used=False)


def enrich_graph(price,built,history):
    for row in built['candidates']:row['outlook']=route_outlook(price,row)
    recent=history[-4:]
    if len(recent)>1:
        t=np.array([p['time_seconds'] for p in recent],float);y=np.array([p['interference_dbm'] for p in recent],float)
        trend=float((t-t.mean())@(y-y.mean())/max(float((t-t.mean())@(t-t.mean())),1e-12))
    else:trend=None
    built['history_outlook']=dict(recent_measurement_slope_db_per_s=trend,
        note='UAV moved between measurements: this combines spatial and temporal change; not proof of source motion.')
    built['numeric_risk_best']=min(built['candidates'],key=lambda r:(r['outlook']['window']['J_marginal_q90'],r['proxy'],r['id']))['id']
    built['resources'].update(gp_receivers=price.points,actual_GP_evaluations=getattr(price.model,'evaluated',price.points))
    return built


def selection_public(price,built):
    result=previous.selection_public(price,built);facts={}
    for row in built['candidates']:
        rid=f"R{row['id']}"
        for kind,value in row['outlook'].items():
            if kind!='unknown_I_used':facts[rid+'.'+kind]={k:round(v,4) if type(v) is float else v for k,v in value.items()}
    facts['history.trend']=built['history_outlook']
    order=list(range(len(result['routes'])));random.Random(98211+int(price.now*1000)).shuffle(order)
    result['routes']=[result['routes'][i] for i in order]
    result.update(facts=facts,numeric_risk_reference='T + common-window integral of marginal GP q90 power. A heuristic, not a joint confidence/safety guarantee.',
        outlook_caveats='progress_trend_db follows position along the planned path, not a pure temporal derivative. Tail GP values summarize only supported locations; other locations remain unknown. Never infer a safe field beyond the GP domain.',
        decision_goal='Trade complete travel time against exposure and evidence-supported future risk; current mean J is a reference, not a command to choose argmin. A longer route needs a concrete forecast/risk justification; unknown is not automatically good or bad.')
    return result


def parse_selection(text,built,*,reason=False):
    if not reason:return previous.parse_selection(text,built)
    try:
        value=json.loads(text)
        if not isinstance(value,dict) or set(value)!={'route_id','alternative_id','evidence_ids','reason'}:raise ValueError('return route_id, alternative_id, evidence_ids and a brief reason')
        parsed=previous.parse_selection(wire(dict(route_id=value['route_id'])).decode(),built)
        alternative=previous.parse_selection(wire(dict(route_id=value['alternative_id'])).decode(),built)
        if not parsed['schema_valid']:return parsed
        if not alternative['schema_valid']:return dict(schema_valid=False,error='alternative_id must also be listed')
        if not isinstance(value['reason'],str) or not 1<=len(value['reason'].strip())<=400:raise ValueError('reason must be a brief 1..400-character decision summary')
        ids=value['evidence_ids'];allowed={f"R{r['id']}.{kind}" for r in built['candidates'] for kind in ('window','tail','margin')}|{'history.trend'}
        if not isinstance(ids,list) or not 1<=len(ids)<=4 or any(not isinstance(x,str) or x not in allowed for x in ids):raise ValueError('cite 1..4 exact public fact IDs')
        chosen=parsed['external_route_id'];other=alternative['external_route_id']
        if not any(x.startswith(chosen+'.') for x in ids):raise ValueError('cite a fact of the selected route')
        if chosen!=other and not any(x.startswith(other+'.') for x in ids):raise ValueError('cite a fact of the compared alternative too')
        parsed.update(reason=value['reason'].strip(),alternative_id=alternative['route_id'],evidence_ids=ids,
                      reason_citations_validated=True,reason_semantic_truth_independently_verified=False)
        return parsed
    except (ValueError,TypeError,KeyError) as error:return dict(schema_valid=False,error=str(error))




