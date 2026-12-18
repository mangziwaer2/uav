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
        arrival=(price.arrival_time(first,speed=value.get('speed_mps',5.))
                 if hasattr(price,'arrival_time') else price.now+path_length(first)/5.)
        mean,std,code=price.query(np.asarray([row['xy']]),np.asarray([arrival]))
        if code[0]>=2:
            rejected.append(dict(xy=row['xy'],reason='anchor_unknown_at_actual_seed_arrival'));continue
        layer=row['layer'];counts[layer]+=1;identifier=('A' if layer==1 else 'B')+str(counts[layer])
        nodes.append(dict(row,id=identifier,seed_xy=route,seed_J=value['proxy'],gp_dbm=float(mean[0]),gp_std=float(std[0]),
                          source_code=int(code[0]),remaining_margin_m=125.-price.flown-value['length_m']))
    return dict(nodes=nodes,common_window_s=price.horizon,rejected_candidates=rejected,horizons=horizons)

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

