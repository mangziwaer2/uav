"""Paper-style uncertainty target/edge costs adapted to a bounded task detour.

No sensor or world access. The original full-route branch catalogue remains;
one informative route can be appended after causal risk and budget checks.
"""
from copy import deepcopy
import heapq
import math
import numpy as np

from .cooperative import GridConnector
from .corridors import route_outlook,corridor
from .gp_pricing import receivers,at_distance
from .path_metrics import path_length
from .world_planner import WorldPricing
from .branch_operator import turns


def weighted_path(connector,start,target,values,speed=5.,eta=.75):
    """Equation (32) on allowed 8-neighbor grid nodes, nonnegative weights."""
    nodes=connector.nodes;spacing=connector.spacing
    distances={start:0.};parent={};queue=[(0.,start)];expanded=0
    while queue:
        value,key=heapq.heappop(queue)
        if value>distances[key]+1e-10:continue
        expanded+=1
        if key==target:
            path=[key]
            while path[-1]!=start:path.append(parent[path[-1]])
            return [nodes[k] for k in path[::-1]],value,expanded
        for dx,dy in ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)):
            other=(key[0]+dx,key[1]+dy)
            if other not in values or not connector.edge(nodes[key],nodes[other]):continue
            c1=(1-eta)/speed+eta/(values[key]+.01)
            c2=(1-eta)/speed+eta/(values[other]+.01)
            candidate=value+spacing*math.hypot(dx,dy)*.5*(c1+c2)
            if candidate<distances.get(other,math.inf)-1e-10:
                distances[other]=candidate;parent[other]=key;heapq.heappush(queue,(candidate,other))
    return None,None,expanded


def expected_variance_reduction(model,queries,query_times,samples,sample_times):
    if not len(sample_times):return 0.
    covariance=model.covariance(samples,sample_times)+np.eye(len(sample_times))
    cross=model.covariance(queries,query_times,samples,sample_times)
    return float(np.trace(cross@np.linalg.solve(covariance,cross.T))/len(queries))


def augment(plan,history,now,position,flown,incumbent,scene,version,deadline):
    """Same unchanged GP, strict causal probe check; no forced unknown entry."""
    baseline=next(r for r in plan['candidates'] if r['id']==plan['selection']['route_id'])
    price=WorldPricing(history,now,position,flown,incumbent,deadline=deadline)
    horizon=plan['candidates'][0]['common_window_s']
    if abs(price.horizon-horizon)>1e-8:raise ValueError('information probe changed event pricing window')
    connector=GridConnector();model=price.model.model
    radius=min(12.,5.*horizon)
    grid={k:p for k,p in connector.nodes.items() if .1<=math.dist(position,p)<=radius and p[0]>=position[0]-2.}
    audit=dict(method='Spectrum Surveying (27)-(33) adapted to task; covariance check added',
        eta=.75,epsilon=.01,beta=.25,maximum_extra_length_m=6.,radius_m=radius,
        unknown_promoted=0,truth_queries=0,target_is_geometric_not_free_measurement=True,
        task_objective_unchanged='actual L + linear power integral ds',candidates=[],rejected=[])
    if not grid:
        plan['information_decision']=dict(audit,selected=False,reason='no_local_grid')
        return plan
    keys=list(grid);xy=np.asarray([grid[k] for k in keys])
    clocks=now+np.linalg.norm(xy-position,axis=1)/5.
    mu,sd,code=model.predict(xy,clocks)
    raw=sd**2/225.
    # A single frozen event has no persistent smoothed uncertainty image. Keep
    # beta recorded as unimplemented rather than claiming temporal smoothing.
    audit['beta_applied']=False
    eligible={k:float(u) for k,m,s,c,u in zip(keys,mu,sd,code,raw)
        if c<2 and m+1.281551565545*s < -76.}
    if not eligible:
        plan['information_decision']=dict(audit,selected=False,reason='no_supported_low_risk_probe')
        return plan
    start=min(eligible,key=lambda k:math.dist(position,grid[k]))
    start_route=connector.route(position,grid[start])
    if not start_route:
        plan['information_decision']=dict(audit,selected=False,reason='no_grid_attachment')
        return plan
    targets=sorted((k for k in eligible if math.dist(position,grid[k])>=4.
        and math.dist(position,grid[k])+math.dist(grid[k],[110.,50.])<=baseline['length_m']+6.),
        key=lambda k:(-eligible[k],math.dist(position,grid[k]),k))[:8]
    # Equal absolute-time samples and equal total weight for every retained
    # task corridor; acquiring information may change the later route choice.
    offsets=(np.arange(max(1,math.ceil(horizon/.5)))+.5)*horizon/max(1,math.ceil(horizon/.5))
    query_xy=np.asarray([at_distance(r['xy'],float(t*5.))[:2]
        for r in plan['candidates'] for t in offsets])
    query_t=np.tile(now+offsets,len(plan['candidates']))
    options=[]
    for target in targets:
        local,paper_cost,expanded=weighted_path(connector,start,target,eligible)
        if local is None:
            audit['rejected'].append(dict(target=grid[target],reason='disconnected_supported_grid'));continue
        probe=start_route[:-1]+local
        duration=path_length(probe)/5.
        if duration>min(3.,horizon):
            audit['rejected'].append(dict(target=grid[target],reason='probe_not_short'));continue
        full=None
        for index in range(1,len(baseline['xy'])):
            join=connector.route(probe[-1],baseline['xy'][index])
            if join:
                route=probe[:-1]+join+baseline['xy'][index+1:]
                if full is None or path_length(route)<path_length(full):full=route
        if full is None or path_length(full)>baseline['length_m']+6.+1e-8:
            audit['rejected'].append(dict(target=grid[target],reason='extra_length_budget'));continue
        described=price.describe(full)
        if not math.isfinite(described['proxy']):
            audit['rejected'].append(dict(target=grid[target],reason=described.get('reason')));continue
        px,pt,_=receivers(full,now,horizon=duration,step=.1)
        mean,std,support=model.predict(px,pt)
        if np.any(support>=2) or np.max(mean+1.281551565545*std)>=-76.:
            audit['rejected'].append(dict(target=grid[target],reason='actual_probe_clock_risk'));continue
        times=np.arange(math.floor(now+1e-8)+1,now+duration+1e-8,1.)
        if not len(times):
            audit['rejected'].append(dict(target=grid[target],reason='no_natural_measurement'));continue
        samples=np.asarray([at_distance(full,(t-now)*5.)[:2] for t in times])
        default_samples=np.asarray([at_distance(baseline['xy'],(t-now)*5.)[:2] for t in times])
        gain=expected_variance_reduction(model,query_xy,query_t,samples,times)
        reference_gain=expected_variance_reduction(model,query_xy,query_t,default_samples,times)
        if gain<=reference_gain+.1:
            audit['rejected'].append(dict(target=grid[target],reason='no_additional_route_information',
                gain_db2=gain,baseline_gain_db2=reference_gain));continue
        row=dict(target=grid[target],uncertainty=eligible[target],paper_cost=paper_cost,
            extra_length_m=path_length(full)-baseline['length_m'],probe_duration_s=duration,
            expected_route_variance_reduction_db2=gain,baseline_expected_reduction_db2=reference_gain,
            scheduled_sample_positions=samples.tolist(),scheduled_sample_times=times.tolist(),expanded_grid_nodes=expanded)
        audit['candidates'].append(row)
        options.append((paper_cost,full,described,row))
    if not options:
        plan['information_decision']=dict(audit,selected=False,reason='no_feasible_useful_detour')
        return plan
    _,route,description,row=min(options,key=lambda x:(x[0],path_length(x[1])))
    result=deepcopy(plan);identifier=max(r['id'] for r in result['candidates'])+1
    candidate=dict(description,id=identifier,xy=route,via=['PINFO'],via_aliases=[['PINFO']],
        origin='paper_information_short_probe',corridor_signature=corridor(route,price),
        node_ids=['C','PINFO','G'],edge_ids=['PINFO_IN','PINFO_OUT'])
    candidate['outlook']=route_outlook(price,candidate)
    candidate['turns']=turns(route)
    result['candidates'].append(candidate)
    result['graph']['nodes'].append(dict(id='PINFO',xy=row['target'],layer=1,
        origin='paper_uncertainty_target',actor_priority='numeric',in_catalog=True))
    split=next(i for i,p in enumerate(route) if math.dist(p,row['target'])<1e-8)
    result['graph']['edges'].extend([
        dict(id='PINFO_IN',from_node='C',to_node='PINFO',xy=route[:split+1],route_id=identifier),
        dict(id='PINFO_OUT',from_node='PINFO',to_node='G',xy=route[split:],route_id=identifier)])
    result['graph']['paths'].append(dict(id=identifier,node_ids=candidate['node_ids'],edge_ids=candidate['edge_ids'],xy=route))
    result['selection']=dict(schema_valid=True,route_id=identifier)
    result['route']=route
    result['selection_public']['allowed_route_ids']=[f"R{r['id']}" for r in result['candidates']]
    result['selection_public']['comparison_table'].append([f'R{identifier}',round(candidate['travel_s'],4),
        round(candidate['proxy'],4),round(candidate['outlook']['window']['J_marginal_q90'],4),
        round(candidate['turns']['max_turn_deg'],4),round(candidate['outlook']['tail']['unknown_s'],4)])
    result['information_decision']=dict(audit,selected=True,adopted=row,reference_route_id=baseline['id'],
        reason='bounded short information acquisition; numerical paper-style policy, no LLM',
        actual_extra_sampling_cost_included=True)
    result['resources']['information_grid_candidate_points']=len(grid)
    return result
