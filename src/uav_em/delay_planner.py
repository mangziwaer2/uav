"""Fixed-latency fork requests. Only the cached trajectory is extrapolated."""
import math
import time

from .contour_bank import Bank
from .contour_trial import score_options, score_segment
from .fork_planner import expand, route_ok
from .io import digest
from .path_metrics import path_length


def propose(public, geo, belief, points, motion, length, delay):
    sent = belief.now
    due = sent + delay
    xy, speed, _ = motion.state(due)
    advance = path_length(motion.suffix(sent)) - path_length(motion.suffix(due))
    options, rejected = expand(public, geo, motion, due, length + advance)
    bank = Bank(public, points, sent)
    prefix = score_segment(belief, bank, motion, sent, due, 'blend') if delay else None
    rows = score_options(public, belief, bank, options, range(len(options)), due, 'blend')
    # Every option shares the complete cached motion until delivery.
    best = min(rows, key=lambda row: row['predicted_T_I'])
    return dict(sent=sent, due=due, observed_until=points[-1]['received'],
                checksum=digest(points), xy=xy, speed=speed, advance_m=advance,
                prefix=prefix, scored=rows, chosen=best, rejected=rejected,
                fields=bank.describe(public), bank_queries=bank.calls)


class DelayedForks:
    """One submission per eligible sample, with results visible only on delivery."""
    def __init__(self, delay):
        if delay not in (0, 1, 2):
            raise ValueError('unregistered delay')
        self.delay = delay
        self.requests = []
        self.pending = {}
        self.version = 0

    def step(self, public, geo, model, points, motion, length, warn, events, online):
        t = model.now
        mid = (public['center'][0] + public['center'][2]) / 2
        before = points[-1]['xy'][0] < mid
        if t in self.pending:
            motion = self.receive(t, geo, motion, length, points[-1], events, online, before)
        if (online and before and len(points) >= 5 and len(self.requests) < 12
                and (self.requests or warn['alert'])):
            start = time.perf_counter()
            req = propose(public, geo, model, points, motion, length, self.delay)
            req.update(id=len(self.requests), version=self.version, warning=warn,
                       sent_length=length, status='pending', wall_s=time.perf_counter()-start)
            self.requests.append(req)
            self.pending[req['due']] = req
            if self.delay == 0:
                motion = self.receive(t, geo, motion, length, points[-1], events, online, before)
        return motion

    def receive(self, t, geo, motion, length, point, events, online, before):
        req = self.pending.pop(t)
        xy, speed, _ = motion.state(t)
        req.update(checked_at=t, flown_m=length-req['sent_length'], actual_xy=xy)
        chosen = req['chosen']
        if not online:
            req['status'] = 'offline'
        elif not before:
            req['status'] = 'past_midpoint'
        elif req['version'] != self.version:
            req['status'] = 'superseded'
        elif math.dist(xy, req['xy']) > 1e-7 or abs(speed-req['speed']) > 1e-7:
            req['status'] = 'state_mismatch'
        else:
            checked = route_ok(geo, chosen['xy'], t, length, speed)
            if checked is None or (speed > 1e-5 and
                    math.dist(checked.state(t+1e-5)[0], motion.state(t+1e-5)[0]) > 1e-7):
                req['status'] = 'infeasible'
                return motion
            changed = chosen['id'] != 0
            parent = events[-1] if events else None
            req['status'] = 'changed' if changed else 'hold'
            events.append(dict(now=t, node=len(events), request_id=req['id'],
                               parent=parent['node'] if parent else None,
                               parent_choice=parent['chosen']['id'] if parent else None,
                               xy=xy, t_received=point['received'], dbm=point['dbm'],
                               observed_until=req['observed_until'], warning=req['warning'],
                               scored=req['scored'], chosen=chosen, changed=changed,
                               switch=chosen['channel'] != req['scored'][0]['channel']))
            if changed:
                self.version += 1
                return checked
        return motion

    def details(self):
        for req in self.pending.values():
            req['status'] = 'flight_ended'
        return dict(delay_s=self.delay, requests=self.requests, llm_calls=0)
