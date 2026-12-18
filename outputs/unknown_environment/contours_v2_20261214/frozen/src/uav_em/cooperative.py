"""Public numerical dual-UAV planning. No private field or model access."""
from dataclasses import dataclass
from copy import deepcopy
import heapq
import math
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from .mission import geometry, fit, menu_routes, NOMINAL
from .path_metrics import path_length
from .gp_pricing import at_distance
from .rrt import search


@dataclass(frozen=True)
class SamplingSettings:
    horizon_s: float = 8.
    prefix_s: float = 2.
    refresh_s: float = 4.
    grid_m: float = 2.
    corridor_m: float = 8.
    sensor_period_s: float = 1.
    uplink_s: float = .2
    update_s: float = .05
    timing_reserve_s: float = .15
    main_speed: float = 5.
    main_slow_speed: float = 3.
    scout_speed: float = 8.
    scan_speed: float = 4.
    main_acceleration: float = 3.
    scout_acceleration: float = 5.
    separation_m: float = 2.
    # Outbound + a separate probing allowance + recovery, each <= main cap.
    scout_cap_m: float = 375.
    max_candidates: int = 512
    rrt_samples: int = 384
    flight_power_w: float = 350.
    initial_energy_wh: float = 100.
    reserve_energy_wh: float = 15.
    maximum_seconds: float = 90.
    minimum_lead_m: float = 8.
    resume_lead_m: float = 12.
    maximum_lead_m: float = 28.
    mapping_lead_m: float = 20.
    front_sample_age_s: float = 3.
    scout_warn_margin_db: float = -10.
    scout_clear_margin_db: float = -14.
    scout_warning_horizon_s: float = 3.


class Trajectory:
    """Point-mass polyline; finite longitudinal acceleration, stop at corners.

    Heading may change only at zero speed. This is not an aircraft flight
    dynamics model; yaw at rest has no extra time/energy in this simulator.
    """
    def __init__(self, route, speed, acceleration, start_s, initial_speed=0., first_limit=None):
        self.route = [list(map(float, route[0]))]
        for p in route[1:]:
            if math.dist(self.route[-1], p) > 1e-8:
                self.route.append(list(map(float, p)))
        self.start_s = float(start_s); self.speed = float(speed); self.acceleration = acceleration
        self.segments = []; elapsed = 0.
        for i, (a, b) in enumerate(zip(self.route, self.route[1:])):
            length = math.dist(a, b); v0 = initial_speed if i == 0 else 0.
            limit = max(speed, v0, first_limit or 0.) if i == 0 else speed
            if v0*v0 > 2*acceleration*length+1e-6:
                raise ValueError('route changes before a feasible stopping point')
            peak = min(limit, math.sqrt(acceleration*length+.5*v0*v0))
            ta = max(0., (peak-v0)/acceleration); td = peak/acceleration
            da = (peak*peak-v0*v0)/(2*acceleration)
            dc = max(0., length-da-peak*peak/(2*acceleration)); tc = dc/max(peak, 1e-12)
            duration = ta+tc+td
            self.segments.append(dict(a=np.asarray(a), b=np.asarray(b), length=length,
                offset=elapsed, duration=duration, v0=v0, peak=peak, ta=ta, tc=tc, da=da, dc=dc))
            elapsed += duration
        self.duration = elapsed; self.end_s = self.start_s+elapsed

    def state(self, clock):
        relative = max(0., clock-self.start_s)
        for i, s in enumerate(self.segments):
            if relative < s['offset']+s['duration']-1e-10:
                t = max(0., relative-s['offset']); a = self.acceleration
                if t < s['ta']:
                    d = s['v0']*t+.5*a*t*t; v = s['v0']+a*t
                elif t < s['ta']+s['tc']:
                    d = s['da']+s['peak']*(t-s['ta']); v = s['peak']
                else:
                    u = t-s['ta']-s['tc']
                    d = s['da']+s['dc']+s['peak']*u-.5*a*u*u; v = max(0., s['peak']-a*u)
                xy = s['a']+np.clip(d/s['length'], 0., 1.)*(s['b']-s['a'])
                return xy.tolist(), float(v), i
        return list(self.route[-1]), 0., len(self.segments)

    def suffix(self, clock):
        xy, _, i = self.state(clock)
        return [xy, *deepcopy(self.route[i+1:])] if i < len(self.segments) else [xy]

    def continuation(self, clock):
        """A moving agent brakes along its heading before it can turn."""
        xy, speed, i = self.state(clock)
        if speed > 1e-7 and i < len(self.segments):
            direction=(np.asarray(self.route[i+1])-xy)
            remaining=np.linalg.norm(direction);direction/=max(remaining,1e-12)
            distance=min(remaining,speed**2/(2*self.acceleration))
            endpoint=(np.asarray(xy)+distance*direction).tolist()
            return [xy,endpoint],speed,speed
        return [xy], 0., 0.

    def samples(self, next_sample, until=None):
        end = self.end_s if until is None else min(self.end_s, until)
        clocks = np.arange(next_sample, end+1e-8, 1.)
        return np.asarray([self.state(t)[0] for t in clocks], float).reshape(-1, 2), clocks

    def quadrature(self, horizon, step=.25):
        points=[]; clocks=[]; weights=[]
        end=min(self.end_s, self.start_s+horizon)
        count=max(1, math.ceil((end-self.start_s)/step))
        bounds=np.linspace(self.start_s, end, count+1)
        for left,right in zip(bounds,bounds[1:]):
            if right-left < 1e-10:continue
            a=self.state(left)[0];b=self.state(right)[0]
            points.append(self.state((left+right)/2)[0]);clocks.append((left+right)/2)
            weights.append(math.dist(a,b))
        return np.asarray(points,float).reshape(-1,2),np.asarray(clocks),np.asarray(weights)


class GridConnector:
    def __init__(self, geo=None, spacing=2.):
        self.geo=geo or geometry(); self.spacing=spacing; self.cache={}; self.edge_cache={}
        self.nodes={(x,y):[x*spacing,y*spacing]
            for x in range(int(self.geo.high[0]/spacing)+1)
            for y in range(int(self.geo.high[1]/spacing)+1)
            if self.geo.free([x*spacing,y*spacing])}
    def edge(self,a,b):
        key=tuple(sorted((tuple(a),tuple(b))))
        if key not in self.edge_cache:self.edge_cache[key]=self.geo.edge_free(a,b)
        return self.edge_cache[key]
    def route(self,a,b):
        a=list(map(float,a));b=list(map(float,b));key=(tuple(a),tuple(b))
        if key in self.cache:return deepcopy(self.cache[key])
        if not self.geo.free(a) or not self.geo.free(b):return None
        if self.edge(a,b):return [a,b] if math.dist(a,b)>1e-8 else [a]
        def attach(p):
            ranked=sorted(self.nodes,key=lambda n:math.dist(p,self.nodes[n]))
            for n in ranked:
                if self.edge(p,self.nodes[n]):return n
            return None
        start,goal=attach(a),attach(b)
        if start is None or goal is None:return None
        queue=[(0.,0.,start)];parent={start:None};cost={start:0.}
        while queue:
            _,g,n=heapq.heappop(queue)
            if g>cost[n]+1e-9:continue
            if n==goal:break
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                m=(n[0]+dx,n[1]+dy)
                if m not in self.nodes:continue
                if dx and dy and ((n[0]+dx,n[1]) not in self.nodes or (n[0],n[1]+dy) not in self.nodes):continue
                if not self.edge(self.nodes[n],self.nodes[m]):continue
                value=g+self.spacing*math.hypot(dx,dy)
                if value < cost.get(m,math.inf)-1e-9:
                    cost[m]=value;parent[m]=n
                    heapq.heappush(queue,(value+math.dist(self.nodes[m],self.nodes[goal]),value,m))
        if goal not in parent:return None
        chain=[];n=goal
        while n is not None:chain.append(self.nodes[n]);n=parent[n]
        raw=[a,*reversed(chain),b];result=[raw[0]];cursor=0
        while cursor<len(raw)-1:
            nxt=len(raw)-1
            while nxt>cursor+1 and not self.edge(raw[cursor],raw[nxt]):nxt-=1
            if math.dist(result[-1],raw[nxt])>1e-8:result.append(raw[nxt])
            cursor=nxt
        self.cache[key]=result;return deepcopy(result)


def joined(connector, prefix, targets):
    route=deepcopy(prefix)
    for target in targets:
        part=connector.route(route[-1],target)
        if part is None:return None
        route.extend(part[1:])
    return route


def history_received(observations, now):
    seen=set();result=[]
    for p in observations:
        if p['receive_time_s']>now+1e-8:continue
        if p['observation_id'] in seen:continue
        if p['sample_time_s']>p['receive_time_s']+1e-8:raise ValueError('receipt before sample')
        seen.add(p['observation_id'])
        result.append(dict(position_m=p['position_m'],time_seconds=p['sample_time_s'],
            interference_dbm=p['margin_db']-70.))
    return sorted(result,key=lambda p:p['time_seconds'])


def information_gain(model, query_xy, query_t, weights, deadlines, sample_xy, sample_t,
                     uplink=.2, update=.05):
    """Expected GP variance reduction; no future sample values accepted."""
    sample_t=np.asarray(sample_t,float);deadlines=np.asarray(deadlines,float)
    if not len(sample_t) or not len(query_t):return 0.
    cross=model.covariance(query_xy,query_t,sample_xy,sample_t)
    covariance=model.covariance(sample_xy,sample_t)
    total=0.
    available=np.sum(sample_t[None,:]+uplink+update<=deadlines[:,None]+1e-8,axis=1)
    for count in range(1,len(sample_t)+1):
        use=np.flatnonzero(available==count)
        if not len(use):continue
        gram=covariance[:count,:count]+np.eye(count)*model.settings.measured_error_db**2
        values=cross[use,:count]
        reduction=np.sum(values*cho_solve(cho_factor(gram,lower=True),values.T).T,axis=1)
        total+=float(np.asarray(weights)[use]@np.maximum(0.,reduction))
    return total


def risk_check(model, trajectory, until, *, threshold=-70., require_supported=True):
    until=min(until,trajectory.end_s)
    clocks=np.unique(np.r_[np.arange(trajectory.start_s,until,.25),until])
    points=np.asarray([trajectory.state(t)[0] for t in clocks])
    if not len(clocks):return dict(ok=True,unknown=0,peak_q90=None)
    mu,sd,codes=model.predict(points,clocks);unknown=int(np.sum(codes>=2))
    peak=float(np.max(mu+1.281551565545*sd))
    return dict(ok=bool((not require_supported or unknown==0) and peak<threshold),
        unknown=unknown,peak_q90=peak+70.)


def main_routes(position, incumbent, connector, prefix):
    origin=prefix[-1];routes=[]
    for suffix in [incumbent, *menu_routes(origin,[origin,[110.,50.]])]:
        if np.allclose(suffix[0],position) and len(prefix)>1:
            if len(suffix)>1 and np.allclose(suffix[1],prefix[-1]):suffix=suffix[1:]
            elif len(suffix)>1 and connector.edge(prefix[-1],suffix[1]):suffix=[prefix[-1],*suffix[1:]]
            else:continue
        if not np.allclose(suffix[0],origin):continue
        if all(connector.edge(a,b) for a,b in zip(suffix,suffix[1:])):
            routes.append(prefix[:-1]+deepcopy(suffix))
    for height in (34.,38.,62.,66.):
        gates=[[x,height] for x in (30.,46.,64.) if x>origin[0]+2.]
        route=joined(connector,prefix,[*gates,[110.,50.]])
        if route:routes.append(route)
    direct=joined(connector,prefix,[[110.,50.]])
    if direct:routes.append(direct)
    seen=set();result=[]
    for route in routes:
        key=tuple(map(tuple,route))
        if key not in seen:seen.add(key);result.append(route)
    return result


def plan_main(model, now, position, incumbent, flown, old_motion, settings, connector, seed, scout_motion=None):
    from .cooperative_branch import branch_plan
    return branch_plan(model,now,position,incumbent,flown,old_motion,settings,connector,seed,scout_motion)


class ScoutPlanner:
    def __init__(self, settings, connector, home):
        self.settings=settings;self.connector=connector;self.home=home;self.serial=0

    def propose(self, model, now, motion, main_motion, main_position, routes,
                observations, flown, next_sample, *, holding=False, separation_motion=None):
        from .cooperative_control import route_progress
        s=self.settings;prefix,initial,first=motion.continuation(now)
        position=prefix[0];start=prefix[-1]
        current_lead,_=route_progress(position,main_motion.route)
        acquiring=current_lead<s.mapping_lead_m
        # All offered routes contribute equal mass, resampled every 4m.
        qxy=[];qt=[];weights=[];deadlines=[]
        for route in routes:
            delay=4. if holding else 0.
            trajectory=Trajectory(route,main_motion.speed,s.main_acceleration,now+delay,
                main_motion.state(now)[1],main_motion.speed)
            points,ts,ds=trajectory.quadrature(s.horizon_s-delay,1.)
            if not len(ts):continue
            deadline=now+max(.1,min(s.horizon_s,trajectory.duration)-s.timing_reserve_s)
            # Public conservative decision plane before the next building:
            # braking distance plus 2m before its inflated western face.
            planes=sorted(low[0]-(s.main_speed**2/(2*s.main_acceleration)+2.)
                for low,high in self.connector.geo.building_bounds
                if low[0]-(s.main_speed**2/(2*s.main_acceleration)+2.)>main_position[0]+.1)
            if planes:
                probes=np.arange(now,min(trajectory.end_s,now+s.horizon_s)+.001,.1)
                crossings=[t for t in probes if trajectory.state(t)[0][0]>=planes[0]]
                if crossings:deadline=min(deadline,crossings[0]-s.timing_reserve_s)
            qxy.extend(points);qt.extend(ts);weights.extend((ds/max(ds.sum(),1e-9)).tolist())
            deadlines.extend(np.minimum(ts,deadline))
        if not qt:return None,dict(reason='no_task_queries',evaluated=0)
        qxy=np.asarray(qxy);qt=np.asarray(qt);weights=np.asarray(weights);weights/=weights.sum();deadlines=np.asarray(deadlines)
        options=[];seen=set()
        def offer(kind,targets,anchor=None,due=False):
            # Lateral/revisit work starts only after establishing a useful
            # lead buffer. It must not consume the entire lead while the main
            # repeatedly brakes to catch up with a stationary probe.
            if acquiring and kind!='forward':return
            route=joined(self.connector,prefix,targets)
            if not route or len(route)<2:return
            key=(kind,tuple(map(tuple,route)))
            if key in seen:return
            seen.add(key);speed=s.scout_speed if kind=='forward' else s.scan_speed
            try:trajectory=Trajectory(route,speed,s.scout_acceleration,now,initial,first)
            except ValueError:return
            if trajectory.duration>s.horizon_s+1e-8:return
            if flown+path_length(route)+math.dist(route[-1],self.home)>s.scout_cap_m:return
            if now+trajectory.duration+math.dist(route[-1],self.home)/s.scout_speed>90.:return
            progress,lateral=route_progress(route[-1],main_motion.route)
            target_lead=s.resume_lead_m+4. if current_lead<s.minimum_lead_m else s.mapping_lead_m+4.
            required=min(target_lead,path_length(main_motion.route)+4.)
            if progress<required-1e-6 or progress>s.maximum_lead_m+6. or lateral>s.corridor_m: return
            anticipated_main=separation_motion or main_motion
            main_advance,_=route_progress(anticipated_main.state(trajectory.end_s)[0],main_motion.route)
            if progress-main_advance<min(s.resume_lead_m,path_length(main_motion.route)+2.)-1e-6:return
            options.append(dict(kind=kind,xy=route,anchor=anchor,due=due,motion=trajectory))
        anchors={}
        for row in observations:
            if row['receive_time_s']>now+1e-8:continue
            p=row['position_m'];key=tuple(p)
            progress,lateral=route_progress(p,main_motion.route)
            if progress>=s.minimum_lead_m and lateral<=s.corridor_m and min(math.dist(p,q) for q in qxy)<s.corridor_m:
                cell=tuple(np.rint(np.asarray(p)/4.).astype(int))
                if cell not in anchors or row['sample_time_s']>anchors[cell][1]:
                    anchors[cell]=(tuple(p),row['sample_time_s'])
        # Due evidence is enumerated before regular action quotas.
        for anchor,stamp in sorted(anchors.values(),key=lambda item:item[1]):
            if now-stamp<s.refresh_s:continue
            for offset in (-4.,4.):
                offer('revisit',[list(anchor),[anchor[0],anchor[1]+offset],list(anchor)],list(anchor),True)
        for route in routes:
            length=path_length(route)
            for distance in np.arange(4.,min(length,48.)+.1,4.):
                x,y,seg=at_distance(route,float(distance));center=np.array([x,y])
                direction=np.asarray(route[min(seg+1,len(route)-1)])-route[seg]
                normal=np.array([-direction[1],direction[0]])/max(np.linalg.norm(direction),1e-9)
                for offset in (0.,-4.,4.,-8.,8.):
                    target=(np.round((center+offset*normal)/s.grid_m)*s.grid_m).tolist()
                    offer('forward',[target])
                a=(np.round((center-4*normal)/s.grid_m)*s.grid_m).tolist()
                b=(np.round((center+4*normal)/s.grid_m)*s.grid_m).tolist()
                offer('cross_scan',[a,b]);offer('cross_scan',[b,a])
        last=np.asarray(main_motion.route[-1]);direction=last-np.asarray(main_motion.route[-2])
        direction/=max(np.linalg.norm(direction),1e-9)
        offer('forward',[(last+6.*direction).tolist()])
        candidates=[];rejections={};evaluated=0
        for row in options[:s.max_candidates]:
            evaluated+=1;trajectory=row['motion']
            risk=risk_check(model,trajectory,trajectory.end_s)
            if not risk['ok']:
                why='unknown' if risk['unknown'] else 'forecast_risk'
                rejections[why]=rejections.get(why,0)+1;continue
            other=separation_motion or main_motion
            if any(math.dist(trajectory.state(t)[0],other.state(t)[0])<s.separation_m-1e-6
                   for t in np.arange(now,trajectory.end_s+.001,.1)):
                # A visible shortest path can cut too close to the stationary
                # main UAV. Try the same sensing target through side steps.
                repaired=None
                for offset in ([-4.,0.],[4.,0.],[0.,-4.],[0.,4.]):
                    side=(np.asarray(prefix[-1])+offset).tolist()
                    path=joined(self.connector,prefix,[side,*row['xy'][len(prefix):]])
                    if not path:continue
                    alternative=Trajectory(path,trajectory.speed,s.scout_acceleration,now,initial,first)
                    if alternative.duration>s.horizon_s:continue
                    if any(math.dist(alternative.state(t)[0],other.state(t)[0])<s.separation_m-1e-6
                           for t in np.arange(now,alternative.end_s+.001,.1)):continue
                    if not risk_check(model,alternative,alternative.end_s)['ok']:continue
                    repaired=alternative;break
                if repaired is None:
                    rejections['separation']=rejections.get('separation',0)+1;continue
                trajectory=repaired;row=dict(row,xy=trajectory.route)
            # Return geometry and a supported immediate exit are required.
            home=self.connector.route(trajectory.route[-1],self.home)
            if home is None:rejections['no_return_geometry']=rejections.get('no_return_geometry',0)+1;continue
            if flown+path_length(row['xy'])+path_length(home)>s.scout_cap_m:continue
            recovery=Trajectory(home,s.scout_speed,s.scout_acceleration,trajectory.end_s)
            if recovery.end_s+s.timing_reserve_s>s.maximum_seconds:
                rejections['recovery_time_reserve']=rejections.get('recovery_time_reserve',0)+1;continue
            sample_xy,sample_t=trajectory.samples(next_sample)
            gain=information_gain(model,qxy,qt,weights,deadlines,sample_xy,sample_t,s.uplink_s,s.update_s)
            if gain<=1e-8:continue
            score=gain/(trajectory.duration+s.uplink_s+s.update_s)
            candidates.append(dict({k:v for k,v in row.items() if k!='motion'},
                duration_s=trajectory.duration,speed_mps=trajectory.speed,expected_variance_gain_db2=gain,
                gain_per_s=score,predicted_sample_xy=sample_xy.tolist(),predicted_sample_times=sample_t.tolist(),
                risk=risk,return_length_m=path_length(home)))
        due=[c for c in candidates if c['due']];pool=due or candidates
        audit=dict(evaluated=evaluated,generated=len(options),truncated=max(0,len(options)-evaluated),
            rejections=rejections,query_count=len(qt),accepted=len(candidates),
            candidates=candidates,objective='timely joint GP variance reduction / information availability time',
            temporal_evidence_insufficient=bool(any(r['due'] for r in options) and not due))
        if not pool:return None,dict(audit,reason='no_supported_timely_sampling_action')
        chosen=min(pool,key=lambda c:(-c['gain_per_s'],c['duration_s'],path_length(c['xy']),c['kind']))
        self.serial+=1;chosen=deepcopy(chosen);chosen['task_id']=f'S{self.serial:03d}'
        chosen['issued_s']=now;chosen['decision_deadline_s']=float(max(deadlines))
        variance=float(weights@(model.predict(qxy,qt)[1]**2))
        chosen['gain_fraction']=chosen['expected_variance_gain_db2']/max(variance,1e-9)
        audit['weighted_task_variance_db2']=variance
        chosen['reason']='refresh_due_anchor' if chosen['due'] else 'largest_task_variance_reduction_per_second'
        return chosen,audit
