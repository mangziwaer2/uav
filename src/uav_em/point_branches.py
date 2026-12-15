"""Finite candidate library. Both selectors have two refinement slots."""
import numpy as np
from .cooperative import Trajectory
from .mission import geometry, settings
from .path_metrics import path_length
from .point_belief import information_fraction

GOAL = [110., 50.]


def feasible(route, now, flown, speed=0.):
    if len(route) < 2 or route[-1] != GOAL or flown + path_length(route) > 125. + 1e-8:
        return None
    geo = geometry()
    if not all(geo.edge_free(a, b) for a, b in zip(route, route[1:])):
        return None
    motion = Trajectory(route, 5., 3., now, speed)
    craft = settings()[1]
    if (motion.end_s <= 90. and
        craft.initial_energy_wh - motion.end_s * craft.flight_power_w / 3600 >= craft.reserve_energy_wh):
        return motion
    return None


def score(belief, motion, now, family):
    # Identical absolute 8 s window. Arrival ends cost, with a separate tail forecast.
    end = motion.end_s
    mid = min(now + 8., end)
    times = np.unique(np.r_[np.arange(now, end, .25), mid, end])
    q = [[*motion.state(t)[0], t] for t in (times[:-1] + times[1:]) / 2]
    _, sd, exposure, outage, _ = belief.predict(q)
    dt = np.diff(times)
    win = times[1:] <= mid
    return dict(family=family, xy=motion.suffix(now), time=end-now,
                window_I=float(dt[win] @ exposure[win]), tail_I=float(dt[~win] @ exposure[~win]),
                predicted_T_I=float(end-now + dt @ exposure), peak_sd=float(max(sd)),
                predicted_off_s=float(dt @ outage))


def library(motion, now, flown):
    prefix, v, _ = motion.continuation(now)
    x, y = prefix[-1]
    families = {}
    tried = rejected = 0
    seen = set()
    for side, sign in [('up', 1), ('down', -1)]:
        for span, dist in [('near', 10.), ('far', 23.)]:
            key = side + '_' + span
            attempts = []
            for offset in [6., 3., 10., 15., 20.]:
                gate = [min(105., x + dist), y + sign * offset]
                if gate[0] <= x or not 1 <= gate[1] <= 99:
                    continue
                attempts.append([gate, GOAL])
                for level in [60., 40., 69., 31.]:
                    gates = [[xx, level] for xx in (46., 64.) if xx > gate[0]]
                    attempts.append([gate, *gates, GOAL])
                    if x < 46. and (level - y) * sign > 0:
                        attempts.append([[46., level], [64., level], GOAL])
                        attempts.append([[46., level], [64., level], [80., gate[1]], GOAL])
            for tail in attempts:
                route = prefix + tail
                signature = tuple(map(tuple, route))
                if signature in seen:
                    continue
                seen.add(signature)
                tried += 1
                candidate = feasible(route, now, flown, v)
                if candidate is not None:
                    families.setdefault(key, []).append(candidate)
                else:
                    rejected += 1
    # A stop is mandatory at a turn, but not necessarily at the earliest
    # braking point. Delay braking along the current heading if feasible.
    if v > 1e-6:
        pos = np.asarray(prefix[0])
        direction = np.asarray(prefix[-1]) - pos
        direction /= np.linalg.norm(direction)
        for advance in (0., 2., 4., 6., 8., 10., 12., 14., 16., 18., 20., 22., 24.):
            corner = (np.asarray(prefix[-1]) + advance*direction).tolist()
            if not (0. <= corner[0] <= 120. and 0. <= corner[1] <= 100.):
                continue
            route = [prefix[0], corner, GOAL]
            tried += 1
            candidate = feasible(route, now, flown, v)
            if candidate is None:
                rejected += 1
            else:
                families.setdefault('coast', []).append(candidate)
    return families, dict(tried=tried, rejected=rejected)


def decide(model, points, motion, flown, warning, ask=None):
    now = model.now
    incumbent = score(model, motion, now, 'keep')
    families, counts = library(motion, now, flown)
    pilot = {}
    pool = [(incumbent, motion)]
    x, y, t = warning['xy_t']
    contrast = [[x, min(99., y+6), t], [x, max(1., y-6), t]]
    for key, choices in families.items():
        # Cheapest geometry is the coarse public representative. Remaining routes
        # in the same family require a search slot.
        choices.sort(key=lambda c: c.end_s)
        c = choices[0]
        row = score(model, c, now, key)
        samples = [[*c.state(now+i)[0], now+i] for i in range(1, 5)
                   if now+i <= min(c.end_s, t)]
        row['info'] = information_fraction(model, samples, contrast)
        if len(choices) > 1:
            pilot[key] = row
        pool.append((row, c))
    ranked = sorted(pilot, key=lambda k: pilot[k]['predicted_T_I'])
    numeric = ranked[:1] + sorted(ranked[1:], key=lambda k: -pilot[k]['info'])[:1]
    selection = numeric
    record = None
    if ask is not None and len(ranked) > 2:
        packet = dict(now=now, points_t_x_y_dbm=np.round([[p['t'], *p['xy'], p['dbm']]
                          for p in points], 2).tolist(), warning=warning, field=model.summary(points[-1]['xy']),
                      remaining_m=125.-flown, keep=incumbent, pilots=pilot)
        record = ask(packet)
        selection = record['choice'] if record['valid'] else []
    for key in selection:
        extra = families[key][1:7]
        if key == 'coast' and len(families[key]) > 7:
            extra = [families[key][i] for i in np.linspace(1, len(families[key])-1, 6, dtype=int)]
        for c in extra:
            pool.append((score(model, c, now, key), c))
    best, picked = min(pool, key=lambda pair: pair[0]['predicted_T_I'])
    return picked, dict(now=now, warning=warning, numeric_slots=numeric, slots=selection,
                        proposed=record, counts=counts, scored=[r for r, c in pool],
                        chosen=best, changed=picked is not motion, origin=(
                        'refinement' if all(picked is not c for r,c in pool[:1+len(families)])
                        else 'public'))
