"""Path-relative fan proposals and simple public-geometry connections.

The default is the early operator: look ahead on the unflown path and spread
points to both sides. Source hypotheses never define this geometric fan.
The caller owns the GP event trigger and the complete-route T+I objective.
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math

import numpy as np

from .path_metrics import path_length


@dataclass(frozen=True)
class FanSettings:
    lookahead_seconds: tuple = (3., 6.)
    lateral_seconds: tuple = (-2., -1., 0., 1., 2.)
    corner_extra_m: float = 1.
    edge_limit: int = 4000
    complete_route_limit: int = 64


def path_frame(route, distance):
    """Position and local tangent at an arc distance on the original suffix."""
    values=np.asarray(route,float)
    if values.ndim!=2 or values.shape[1]!=2 or len(values)<2 or not np.isfinite(values).all():
        raise ValueError('finite unflown XY polyline required')
    remaining=float(distance)
    if not math.isfinite(remaining) or remaining<0:raise ValueError('nonnegative arc distance required')
    for a,b in zip(values,values[1:]):
        delta=b-a;length=float(np.linalg.norm(delta))
        if length<1e-12:continue
        if remaining<length-1e-9:return a+remaining/length*delta,delta/length
        remaining-=length
    return None,None


def fan_points(incumbent, speed_mps, geometry, settings=FanSettings()):
    if not math.isfinite(speed_mps) or speed_mps<=0:raise ValueError('positive speed required')
    rows=[];seen=set()
    for horizon in settings.lookahead_seconds:
        if not math.isfinite(horizon) or horizon<=0:raise ValueError('positive lookahead required')
        anchor,tangent=path_frame(incumbent,horizon*speed_mps)
        if anchor is None:continue
        normal=np.array([-tangent[1],tangent[0]])
        for lateral in settings.lateral_seconds:
            if not math.isfinite(lateral):raise ValueError('finite lateral offset required')
            offset=lateral*speed_mps;point=anchor+offset*normal;key=tuple(np.round(point,9))
            if key in seen:continue
            seen.add(key)
            rows.append(dict(id=f'F{len(rows)+1}',xy=point.tolist(),anchor_xy=anchor.tolist(),
                lookahead_seconds=horizon,forward_arc_m=horizon*speed_mps,offset_m=offset,
                tangent=tangent.tolist(),origin='basic_path_fan',free=bool(geometry.free(point))))
    return rows


def _corners(geometry, extra):
    if not math.isfinite(extra) or extra<=0:raise ValueError('positive corner offset required')
    rectangles=[*getattr(geometry,'boxes',()),*getattr(geometry,'building_bounds',())]
    points=[]
    for low,high in rectangles:
        for x,y in ((low[0]-extra,low[1]-extra),(low[0]-extra,high[1]+extra),
                    (high[0]+extra,low[1]-extra),(high[0]+extra,high[1]+extra)):
            if geometry.free((x,y)):points.append((float(x),float(y)))
    return points


def plan(incumbent, *, geometry, speed_mps, original_start, now, flown_m,
         energy_left_wh, reserve_wh, flight_power_w, maximum_time_s,
         score_route=None, additional_waypoints=(), additional_branches=(), settings=FanSettings()):
    """Connect every retained fan point; keep full routes and their provenance.

    Straight visible edges and known building corners form a small visibility
    graph. Extra LLM points use the same connector and resource checks. No
    top-three/prefix truncation is performed. RRT* is not the default connector.
    This function never senses, fits a field, reads truth or calls a model.
    """
    values=np.asarray(incumbent,float)
    path_frame(values,0.)
    if speed_mps<=0 or not all(math.isfinite(x) and x>=0 for x in (now,flown_m,energy_left_wh,reserve_wh,flight_power_w,maximum_time_s)):
        raise ValueError('invalid public resources')
    start,goal=tuple(values[0]),tuple(values[-1]);cap=1.25*math.dist(original_start,goal)
    if settings.edge_limit<0 or settings.complete_route_limit<1:raise ValueError('invalid connector limits')
    proposals=fan_points(values,speed_mps,geometry,settings)
    for index,raw in enumerate(additional_waypoints):
        point=np.asarray(raw,float)
        if point.shape!=(2,) or not np.isfinite(point).all():raise ValueError('finite additional XY required')
        proposals.append(dict(id=f'L{index+1}',xy=point.tolist(),origin='llm_additional_point',free=bool(geometry.free(point))))
    for branch in additional_branches:
        if not branch['waypoints_m']:raise ValueError('nonempty LLM branch required')
        for index,raw in enumerate(branch['waypoints_m']):
            point=np.asarray(raw,float)
            if point.shape!=(2,) or not np.isfinite(point).all():raise ValueError('finite LLM branch XY required')
            proposals.append(dict(id=f"{branch['id']}-A{index+1}",branch_id=branch['id'],xy=point.tolist(),
                origin='llm_branch_anchor',free=bool(geometry.free(point))))
    nodes=list(dict.fromkeys([start,goal,*map(tuple,values[1:-1]),*_corners(geometry,settings.corner_extra_m),
                             *(tuple(p['xy']) for p in proposals if p['free'])]))
    adjacency=[[] for _ in nodes];node_index={p:i for i,p in enumerate(nodes)}
    edge_checks=0;edges=[];stopped=False;cache={}
    def visible(a,b):
        nonlocal edge_checks
        key=tuple(sorted((a,b)))
        if key in cache:return cache[key]
        if edge_checks>=settings.edge_limit:raise RuntimeError('geometry resource exhausted')
        edge_checks+=1;cache[key]=bool(geometry.edge_free(a,b));return cache[key]
    rows=[];seen={};proposal_results=[]
    def retain(route,origin,via=None):
        points=[list(p) for i,p in enumerate(route) if i==0 or p!=route[i-1]]
        key=tuple(map(tuple,points));length=path_length(points);duration=length/speed_mps
        if (points[0]!=list(start) or points[-1]!=list(goal) or flown_m+length>cap+1e-8
            or now+duration>maximum_time_s+1e-8 or energy_left_wh-duration*flight_power_w/3600<reserve_wh-1e-8):
            return None,'resources'
        if key in seen:
            row=rows[seen[key]]
            row['proposals'].append(via) if via is not None and via not in row['proposals'] else None
            return row['id'],'duplicate_route'
        if len(rows)>=settings.complete_route_limit:return None,'route_resource_exhausted'
        if not all(visible(tuple(a),tuple(b)) for a,b in zip(points,points[1:])):return None,'blocked'
        score=None if score_route is None else float(score_route(points))
        if score is not None and not math.isfinite(score):return None,'nonfinite_score'
        row=dict(id=len(rows),xy=points,origin=origin,proposals=[] if via is None else [via],
            length_m=length,total_length_m=flown_m+length,travel_s=duration,proxy=score)
        seen[key]=row['id'];rows.append(row);return row['id'],'retained'
    try:
        identifier,status=retain([tuple(p) for p in values],'incumbent')
        if identifier is None:raise ValueError('incumbent must remain complete legal under original resources: '+status)
        for i,a in enumerate(nodes):
            for j in range(i+1,len(nodes)):
                b=nodes[j]
                if visible(a,b):
                    distance=math.dist(a,b);adjacency[i].append((j,distance));adjacency[j].append((i,distance));edges.append([list(a),list(b)])
        def shortest(a,b):
            source,target=node_index[a],node_index[b];queue=[(0.,source)];dist={source:0.};parent={}
            while queue:
                cost,node=heapq.heappop(queue)
                if cost!=dist[node]:continue
                if node==target:
                    path=[node]
                    while path[-1]!=source:path.append(parent[path[-1]])
                    return [nodes[k] for k in reversed(path)]
                for child,weight in adjacency[node]:
                    candidate=cost+weight
                    if candidate<dist.get(child,math.inf)-1e-10:
                        dist[child]=candidate;parent[child]=node;heapq.heappush(queue,(candidate,child))
            return None
        direct=shortest(start,goal)
        if direct:retain(direct,'geometry_connection')
        for proposal in proposals:
            status='blocked_point';identifier=None
            if proposal['free']:
                point=tuple(proposal['xy']);first,second=shortest(start,point),shortest(point,goal)
                if first and second:
                    route=first+second[1:]
                    identifier,status=retain(route,proposal['origin'],proposal['id'])
                else:status='no_visible_connection'
            proposal_results.append(dict(proposal_id=proposal['id'],proposal_kind='anchor',route_id=identifier,status=status))
        for branch in additional_branches:
            stops=[start,*map(tuple,branch['waypoints_m']),goal];route=[start];status='blocked_point';identifier=None
            if all(geometry.free(p) for p in stops):
                segments=[shortest(a,b) for a,b in zip(stops,stops[1:])]
                if all(segment is not None for segment in segments):
                    for segment in segments:route.extend(segment[1:])
                    identifier,status=retain(route,'llm_branch_connection',branch['id'])
                else:status='no_visible_connection'
            proposal_results.append(dict(proposal_id=branch['id'],proposal_kind='llm_branch',route_id=identifier,status=status))
    except RuntimeError as error:
        stopped=True;stop_reason=str(error)
    else:stop_reason=None
    if not stopped and any(r['status']=='route_resource_exhausted' for r in proposal_results):
        stopped=True;stop_reason='complete route resource exhausted'
    selected=min(rows,key=lambda r:(r['proxy'],r['travel_s'],r['id']))['id'] if rows and score_route else None
    return dict(operator='basic_path_fan_v1',connector='simple_visibility_graph',proposals=proposals,
        proposal_results=proposal_results,candidates=rows,selected=selected,connection_edges=edges,
        original_cap_m=cap,resources=dict(geometry_edge_checks=edge_checks,complete_routes=len(rows)),
        partial=stopped,stop_reason=stop_reason,fan_uses_field_parameters=False)
