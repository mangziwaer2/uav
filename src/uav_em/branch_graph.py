"""Explicit GP branch graph and two-stage LLM interface.

Only feasible public anchors are offered. Every graph path is completed to the
mission goal and scored with the same frozen GP window. Edge geometry carries
its prefix/arrival context; whole-path costs must not be added as scalar edges.
"""
from copy import deepcopy
from dataclasses import dataclass
import heapq
import json
import math
import time
import numpy as np
from . import gp_pricing as base
from .fan import path_frame
from .gp_pricing import FastGPPricing
from .rrt import search
from .path_metrics import path_length


def wire(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


@dataclass(frozen=True)
class GraphSettings:
    sample_limit: int=384
    edge_limit: int=4000
    per_search_score_limit: int=3000
    max_seed_paths: int=32
    optimize_paths: int=4
    catalog_paths: int=6
    max_active_per_layer: int=4
    offsets_m: tuple=(-20.,-15.,-10.,-5.,0.,5.,10.,15.,20.)


def shape_key(route):
    points=[]
    for p in route:
        p=tuple(map(float,p))
        if points and math.dist(points[-1],p)<1e-9:continue
        while len(points)>=2:
            u=np.asarray(points[-1])-points[-2];v=np.asarray(p)-points[-1]
            if abs(float(u[0]*v[1]-u[1]*v[0]))>1e-8 or float(u@v)<0:break
            points.pop()
        points.append(p)
    return tuple(tuple(round(v,8) for v in p) for p in points)


def visibility(result):
    graph={}
    for a,b in result['connection_edges']:
        a,b=tuple(a),tuple(b);d=math.dist(a,b)
        graph.setdefault(a,[]).append((b,d));graph.setdefault(b,[]).append((a,d))
    def shortest(a,b):
        a,b=tuple(a),tuple(b)
        if a==b:return [list(a)]
        q=[(0.,a)];cost={a:0.};parent={}
        while q:
            d,p=heapq.heappop(q)
            if d!=cost[p]:continue
            if p==b:
                route=[p]
                while route[-1]!=a:route.append(parent[route[-1]])
                return [list(p) for p in reversed(route)]
            for child,step in graph.get(p,[]):
                value=d+step
                if value<cost.get(child,math.inf)-1e-10:
                    cost[child]=value;parent[child]=p;heapq.heappush(q,(value,child))
        return None
    return shortest


def prepare(price,incumbent,*,settings=GraphSettings()):
    """Offer only anchors with a complete legal, GP-comparable seed route."""
    raw=[];seen=set()
    horizons=(min(3.,.35*price.horizon),min(6.,.75*price.horizon))
    for layer,horizon in enumerate(horizons,1):
        anchor,tangent=path_frame(incumbent,5.*horizon)
        if anchor is None:continue
        normal=np.array([-tangent[1],tangent[0]])
        for offset in settings.offsets_m:
            point=anchor+offset*normal;key=tuple(np.round(point,8))
            if key in seen or not price.geo.free(point):continue
            if math.dist(point,price.position)+math.dist(point,[110,50])+price.flown>125.+1e-8:continue
            seen.add(key);raw.append(dict(xy=point.tolist(),layer=layer,side=int(np.sign(offset)),offset_m=offset,origin='public_numeric_menu'))
    geometry=base.simple_candidates(price,incumbent,[r['xy'] for r in raw]);shortest=visibility(geometry)
    nodes=[];counts={1:0,2:0};rejected=[]
    for row in raw:
        first,second=shortest(price.position,row['xy']),shortest(row['xy'],[110.,50.])
        if first is None or second is None:continue
        route=first+second[1:];value=price.describe(route)
        if not math.isfinite(value['proxy']):
            rejected.append(dict(xy=row['xy'],reason=value.get('reason')));continue
        arrival=price.now+path_length(first)/5.
        mean,std,code=price.query(np.asarray([row['xy']]),np.asarray([arrival]))
        if code[0]>=2:
            rejected.append(dict(xy=row['xy'],reason='anchor_unknown_at_actual_seed_arrival'));continue
        layer=row['layer'];counts[layer]+=1;identifier=('A' if layer==1 else 'B')+str(counts[layer])
        nodes.append(dict(row,id=identifier,seed_xy=route,seed_J=value['proxy'],gp_dbm=float(mean[0]),gp_std=float(std[0]),
                          source_code=int(code[0]),remaining_margin_m=125.-price.flown-value['length_m']))
    return dict(nodes=nodes,common_window_s=price.horizon,rejected_candidates=rejected,horizons=horizons)


def cover(nodes,limit=4):
    chosen=[]
    for layer in (1,2):
        for side in (-1,1):
            group=[n for n in nodes if n['layer']==layer and n['side']==side]
            if group:
                value=min(group,key=lambda n:(n['seed_J'],n['id']))
                if value['id'] not in chosen:chosen.append(value['id'])
    for n in sorted(nodes,key=lambda n:(n['seed_J'],n['id'])):
        if len(chosen)>=limit:break
        if n['id'] not in chosen:chosen.append(n['id'])
    return chosen[:limit]


def proposal_public(price,history,incumbent,warning,prepared):
    return dict(position=price.position,goal=[110,50],remaining_original_m=round(125-price.flown,3),H_s=round(price.horizon,4),
        node_columns=['id','layer','side','x','y','GP_dBm','complete_seed_J','remaining_margin_m'],
        feasible_nodes=[[n['id'],n['layer'],n['side'],round(n['xy'][0],2),round(n['xy'][1],2),round(n['gp_dbm'],2),round(n['seed_J'],3),round(n['remaining_margin_m'],3)] for n in prepared['nodes']],
        available_ids=[n['id'] for n in prepared['nodes']],incumbent=incumbent,
        history=[[round(p['position_m'][0],2),round(p['position_m'][1],2),round(p['time_seconds']-price.now,2),round(p['interference_dbm'],2)] for p in history[-12:]],
        warning=warning['reasons'],blocked_rectangles_m=[[*lo.tolist(),*hi.tolist()] for lo,hi in [*price.geo.boxes,*price.geo.building_bounds]],
        instructions='Choose feasible node IDs; new coordinates optional. Empty both arrays means no extra anchors; you still select a complete graph path next. Unknown I is not zero.')


def parse_proposal(text,price,prepared,incumbent):
    try:
        value=json.loads(text,parse_constant=lambda s:(_ for _ in ()).throw(ValueError('nonfinite JSON')))
        if not isinstance(value,dict) or set(value)!={'node_ids','new_xy'}:raise ValueError('return node_ids and new_xy arrays')
        if not isinstance(value['node_ids'],list) or len(value['node_ids'])>4 or not isinstance(value['new_xy'],list) or len(value['new_xy'])>2:raise ValueError('at most4 IDs and2 optional coordinates')
        menu={n['id']:n for n in prepared['nodes']};accepted=[];rejected=[]
        for identifier in value['node_ids']:
            if isinstance(identifier,str) and identifier in menu:
                if identifier not in accepted:accepted.append(identifier)
            else:rejected.append(dict(value=identifier,reason='unknown_node_id',available_ids=list(menu)))
        extras=[]
        for point in value['new_xy']:
            if not isinstance(point,list) or len(point)!=2 or any(type(x) not in (int,float) or not math.isfinite(x) for x in point):
                rejected.append(dict(value=point,reason='finite XY required'));continue
            if not price.geo.free(point):rejected.append(dict(value=point,reason='blocked_or_outside'));continue
            lower=math.dist(price.position,point)+math.dist(point,[110,50])
            if lower+price.flown>125.+1e-8:
                rejected.append(dict(value=point,reason='original_remaining_cap',necessary_m=lower,remaining_m=125.-price.flown));continue
            geometry=base.simple_candidates(price,incumbent,[point]);paths=visibility(geometry)
            first,second=paths(price.position,point),paths(point,[110.,50.])
            if not first or not second:rejected.append(dict(value=point,reason='no_complete_geometry_connection'));continue
            value_at=price.describe(first+second[1:])
            if not math.isfinite(value_at['proxy']):rejected.append(dict(value=point,reason=value_at.get('reason')));continue
            mean,std,code=price.query(np.asarray([point]),np.asarray([price.now+path_length(first)/5.]))
            if code[0]>=2:rejected.append(dict(value=point,reason='unknown_at_arrival'));continue
            # Layer follows forward progress on the incumbent, not a source center.
            nearest=[];arc=0.
            for a,b in zip(incumbent,incumbent[1:]):
                d=np.asarray(b)-a;length=float(np.linalg.norm(d));fraction=float(np.clip((np.asarray(point)-a)@d/max(length*length,1e-12),0,1))
                nearest.append((float(np.linalg.norm(np.asarray(point)-(np.asarray(a)+fraction*d))),arc+fraction*length));arc+=length
            progress=min(nearest)[1];layer=1 if progress<=5.*sum(prepared['horizons'])/2 else 2
            if any(math.dist(point,n['xy'])<1e-6 for n in prepared['nodes']):
                identifier=next(n['id'] for n in prepared['nodes'] if math.dist(point,n['xy'])<1e-6)
                if identifier not in accepted:accepted.append(identifier)
                continue
            extras.append(dict(id=f'X{len(extras)+1}',xy=point,layer=layer,side=int(np.sign(point[1]-price.position[1])),origin='llm_new_coordinate',
                seed_xy=first+second[1:],seed_J=value_at['proxy'],gp_dbm=float(mean[0]),gp_std=float(std[0]),source_code=int(code[0]),remaining_margin_m=125.-price.flown-value_at['length_m']))
        requested=bool(value['node_ids'] or value['new_xy'])
        if requested and not accepted and not extras:
            return dict(schema_valid=False,error='no proposed node survived public validation; use offered IDs or explicitly empty both arrays',rejected=rejected,available_ids=list(menu))
        return dict(schema_valid=True,node_ids=accepted,new_nodes=extras,rejected=rejected,raw=value,
                    explicit_no_extra_nodes=not requested,partial_acceptance=bool(rejected))
    except (ValueError,TypeError,KeyError) as error:return dict(schema_valid=False,error=str(error),rejected=[])


def _signature(route,price):
    # Different sides of the forward known building are useful route classes.
    xy,t,_=base.receivers(route,0.,horizon=min(6.,path_length(route)/5.),step=.5)
    side=float(np.mean(xy[:,1]-price.position[1])) if len(xy) else 0.
    building=[]
    for lo,hi in price.geo.building_bounds:
        x=float((lo[0]+hi[0])/2);cross=[]
        for a,b in zip(route,route[1:]):
            if min(a[0],b[0])<=x<=max(a[0],b[0]) and abs(b[0]-a[0])>1e-9:
                f=(x-a[0])/(b[0]-a[0]);cross.append(a[1]+f*(b[1]-a[1]))
        building.append(int(np.sign(np.mean(cross)-(lo[1]+hi[1])/2)) if cross else 0)
    return (*building,int(np.sign(side)))


def representatives(rows,price,limit,keep_first=False):
    if not rows:return []
    ordered=sorted(rows,key=lambda r:(r['proxy'],r['travel_s'],r.get('id',0)));selected=[rows[0]] if keep_first else []
    def include(row):
        if row not in selected:selected.append(row)
    include(ordered[0]);seen={_signature(r['xy'],price) for r in selected}
    for row in ordered:
        sig=_signature(row['xy'],price)
        if sig not in seen:
            include(row);seen.add(sig)
            if len(selected)>=limit:return selected
    # Avoid representing a single corridor with cosmetic point reorderings.
    for row in ordered:
        if len(selected)>=limit:break
        key=shape_key(row['xy'])
        if any(shape_key(r['xy'])==key for r in selected):continue
        include(row)
    return selected[:limit]


def build_graph(price,incumbent,prepared,proposal,*,seed,settings=GraphSettings()):
    nodes=deepcopy(prepared['nodes'])+deepcopy(proposal.get('new_nodes',[]));lookup={n['id']:n for n in nodes}
    common=cover(prepared['nodes']);private=proposal.get('node_ids',[])+[n['id'] for n in proposal.get('new_nodes',[])]
    active=[]
    for layer in (1,2):
        ids=[i for i in private+common if i in lookup and lookup[i]['layer']==layer]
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
        row=dict(id=len(candidates),xy=deepcopy(route),via=via,via_aliases=[via],origin=origin,**value)
        seen[key]=row['id'];candidates.append(row);return row
    incumbent_row=add(incumbent,[],'incumbent')
    if incumbent_row is None:raise ValueError('committed incumbent is not fully legal/comparable')
    sequences=[[a['id'],b['id']] for a in nodes if a['layer']==1 for b in nodes if b['layer']==2]
    sequences += [[n['id']] for n in nodes]
    for via in sequences[:settings.max_seed_paths-1]:
        stops=[price.position,*[lookup[i]['xy'] for i in via],[110.,50.]]
        pieces=[shortest(a,b) for a,b in zip(stops,stops[1:])]
        if not all(pieces):rejected.append(dict(via=via,reason='no_geometry_connection'));continue
        route=[*pieces[0]]
        for piece in pieces[1:]:route.extend(piece[1:])
        row=add(route,via,'graph_seed')
        if row is None:rejected.append(dict(via=via,reason='complete_resource_or_common_GP_window'))
    seeds=representatives(candidates[1:],price,settings.optimize_paths)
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
                best=callback(segment);trials=0;accepted=0
                variants=[segment[:j]+segment[j+1:] for j in range(1,len(segment)-1)]
                delta=np.asarray(target)-segment[0];length=float(np.linalg.norm(delta));normal=np.array([-delta[1],delta[0]])/max(length,1e-12)
                for fraction in (.33,.66):
                    center=(1-fraction)*np.asarray(segment[0])+fraction*np.asarray(target)
                    for offset in (-min(10.,length*.33),min(10.,length*.33)):
                        variants.append([segment[0],(center+offset*normal).tolist(),target])
                for variant in variants[:12]:
                    trials+=1;value=callback(variant)
                    if value<best:segment=variant;best=value;accepted+=1
                def bound(local_best):
                    # Improve this branch; do not remove other branches using the global winner.
                    J=min(best,local_best) if local_best is not None else best
                    return min(125.-price.flown-prefix_length-suffix_length,5.*J-prefix_length-suffix_length)
                samples=max(1,remaining_samples//max(1,remaining_segments));remaining_segments-=1;remaining_samples-=samples
                result=search(price.geo,segment[0],target,callback,seed=seed+101*len(searches),samples=samples,
                    incumbent=segment,edge_limit=settings.edge_limit,score_limit=settings.per_search_score_limit,record_tree=True,
                    informed=True,length_bound=bound,warm_start=True)
                result.update(graph_via=via,segment_from=prefix[-1],segment_to=target,prefix_xy=prefix,
                              suffix_xy=suffix,connection='optimized_RRT_star_only',edge_cost_context='whole root prefix and arrival time')
                searches.append(result);repairs.append(dict(via=via,target=target,trials=trials,accepted=accepted))
                chosen=[list(p) for p in result['route']] if result['route'] is not None else segment
                route=prefix[:-1]+chosen+suffix[1:];cursor=len(prefix)-1+len(chosen)-1
            add(route,via,'optimized_graph_path')
    except base.ResourceStop as error:stop_reason=str(error)
    else:stop_reason=None
    kept=representatives(candidates,price,settings.catalog_paths,keep_first=True)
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
    graph_nodes.extend({k:v for k,v in lookup[n].items() if k!='seed_xy'} for n in active if n in used)
    return dict(candidates=catalog,all_candidates=candidates,selected=None,
        graph=dict(nodes=graph_nodes,edges=edges,paths=[dict(id=r['id'],node_ids=r['node_ids'],edge_ids=r['edge_ids'],xy=r['xy']) for r in catalog],
                   actual_multi_anchor_paths=sum(len(r['via'])>=2 for r in catalog),incumbent_route_id='R0'),
        searches=searches,local_repairs=repairs,rejected_connections=rejected,common_window_s=price.horizon,stop_reason=stop_reason,
        resources=dict(samples=sum(s['samples'] for s in searches),score_calls=price.calls,gp_receivers=price.points,
            actual_GP_evaluations=getattr(price.model,'evaluated',price.points),unknown_rejections=price.unknown_rejections,
            geometry_cache=dict(getattr(price.geo,'statistics',{}))),
        proposal=deepcopy(proposal),numeric_best=min(catalog,key=lambda r:(r['proxy'],r['travel_s'],r['id']))['id'])


def selection_public(price,graph):
    return dict(H_s=round(price.horizon,4),remaining_original_m=round(125-price.flown,3),
        nodes=[[n['id'],*[round(x,2) for x in n['xy']]] for n in graph['graph']['nodes']],
        route_columns=['id','via','T_complete','I_GP_common_window','J','remaining_margin_m','unpriced_future_s'],
        routes=[[f"R{r['id']}",r['node_ids'],round(r['travel_s'],4),round(r['gp_I'],4),round(r['proxy'],4),round(125-r['total_length_m'],4),round(r['unpriced_future_s'],4)] for r in graph['candidates']],
        route_shapes={f"R{r['id']}":[[round(x,2) for x in p] for p in r['xy']] for r in graph['candidates']},
        all_routes_validated_complete=True,unknown_I_used=False,retain_route_id='R0',
        note='R0 explicitly keeps the old legal route. Window-external I remains unpriced and unknown is not safe. Choose a listed path; you are the final selector.')


def parse_selection(text,graph):
    try:
        v=json.loads(text)
        if not isinstance(v,dict) or set(v)!={'route_id'}:raise ValueError('return exactly route_id')
        raw=v['route_id'];identifier=f'R{raw}' if type(raw) is int else raw.strip().upper() if isinstance(raw,str) else None
        ids={f"R{r['id']}":r['id'] for r in graph['candidates']}
        if identifier not in ids:raise ValueError('choose a listed route_id: '+','.join(ids))
        return dict(schema_valid=True,route_id=ids[identifier],external_route_id=identifier,explicit_retain=identifier=='R0')
    except (ValueError,TypeError,KeyError) as error:return dict(schema_valid=False,error=str(error))




