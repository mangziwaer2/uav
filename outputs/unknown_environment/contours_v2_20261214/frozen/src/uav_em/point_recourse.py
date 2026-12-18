"""Offline two-stage decision on an archived, kinematically feasible menu.

The prefix is committed for one second. At its end the measured power can
select a continuation only when the service link is available.
"""
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr

from .cooperative import Trajectory
from .io import digest, read, write
from .link import reference_link
from .point_belief import Belief, K, kernel
from .point_branches import score

LIMIT = reference_link().interference_limit_dbm


def groups(motions, t):
    """Equality at interval ends and midpoints determines each quadratic piece."""
    knots = {t, t + 1.}
    for m in motions:
        if m.end_s <= t + 1.:
            raise ValueError('all alternatives must extend beyond next observation')
        for seg in m.segments:
            for offset in (0., seg['ta'], seg['ta'] + seg['tc'], seg['duration']):
                s = m.start_s + seg['offset'] + offset
                if t < s < t + 1.:
                    knots.add(s)
    ends = sorted(knots)
    probes = ends + [(a+b)/2 for a,b in zip(ends, ends[1:])]
    classes = []
    for i, m in enumerate(motions):
        states = np.array([[*m.state(s)[0], m.state(s)[1]] for s in probes])
        for ref, ids in classes:
            if np.allclose(ref, states, atol=1e-7, rtol=0):
                ids.append(i)
                break
        else:
            classes.append((states, [i]))
    return [ids for _, ids in classes]


def future_cost(belief, motion, readings, dy):
    """Return online joint cost masses and remaining offline cost mass.

    For each GP, Z is the latent dBm at the next sample, Y=Z+noise, F the
    latent dBm on the suffix. Exponential tilting handles E[exp(k F) 1(Z<=L)|Y].
    """
    start = belief.now + 1.
    end = motion.end_s
    grid = np.unique(np.r_[np.arange(start, end, .25), end])
    dt = np.diff(grid)
    times = np.r_[start, (grid[1:] + grid[:-1])/2]
    query = np.array([[*motion.state(s)[0], s] for s in times])
    online = np.zeros_like(readings)
    online_prob = np.zeros_like(readings)
    offline = 0.
    total = 0.
    duration = end - start
    for weight, (scales, factor, alpha) in zip(belief.w, belief.components):
        cross = kernel(belief.x, query, scales)
        proj = solve_triangular(factor, cross, lower=True)
        mu = -85. + alpha @ cross
        var = np.maximum(1e-12, 36. - (proj**2).sum(axis=0))
        cz = kernel(query[:1], query[1:], scales)[0] - proj[:,0] @ proj[:,1:]
        vz = var[0]
        vy = vz + 1.
        z = (readings - mu[0])/vy
        mass = weight * dy * np.exp(-.5*vy*z*z)/np.sqrt(2*np.pi*vy)
        zsd = np.sqrt(vz/vy)
        gap = LIMIT - mu[0] - vz*z
        pon = ndtr(gap / zsd)
        online_prob += mass * pon
        base = K*(mu[1:]+80.) + .5*K*K*var[1:]
        tilt = base - .5*K*K*cz**2/vy
        power = np.exp(tilt + K*np.outer(z, cz))
        link = ndtr((gap[:, None] - K*cz/vy)/zsd)
        online += mass * (duration * pon + (power * link) @ dt)
        offline += weight * (duration * ndtr((mu[0]-LIMIT)/np.sqrt(vz)) +
            (np.exp(base)*ndtr((mu[0] + K*cz - LIMIT)/np.sqrt(vz))) @ dt)
        total += weight * (duration + np.exp(base) @ dt)
    error = abs(offline + online.sum() - total)
    if error > 1e-7:
        raise ArithmeticError('quadrature failed to recover unconditional cost')
    return online, float(offline), online_prob, float(error)


def evaluate(belief, motions, dy=.05):
    now = belief.now
    costs = [score(belief, m, now, '')['predicted_T_I'] for m in motions]
    y = np.arange(-160.+dy/2, -10., dy)
    rows = []
    for ids in groups(motions, now):
        parts = [future_cost(belief, motions[i], y, dy) for i in ids]
        online = np.array([v[0] for v in parts])
        offline = np.array([v[1] for v in parts])
        p = parts[0][2]
        # Online and offline have different recourse. Separate value of
        # observing the link alone from value of observing the noisy dBm too.
        joint = online.sum(axis=1) + offline
        root = int(np.argmin(joint))
        arm = int(np.argmin(online.sum(axis=1)))
        backup = int(np.argmin(offline))
        delta_link = max(0., float(joint[root] - online[arm].sum() - offline[backup]))
        saving = online[arm] - online.min(axis=0)
        delta_y = float(saving.sum())
        winners = online.argmin(axis=0)
        policy = []
        boundaries = np.r_[0, np.flatnonzero(np.diff(winners)) + 1, len(y)]
        for l, r in zip(boundaries, boundaries[1:]):
            probability = float(p[l:r].sum())
            if probability >= 1e-5:
                policy.append(dict(route=ids[winners[l]], p_joint=probability,
                                   lower_dbm=round(float(y[l]-dy/2), 4),
                                   upper_dbm=round(float(y[r-1]+dy/2), 4)))
        if max(abs((costs[i]-costs[ids[0]]) - (joint[j]-joint[0]))
               for j,i in enumerate(ids)) > 1e-7:
            raise ArithmeticError('candidate prefix or pricing mismatch')
        base = min(costs[i] for i in ids)
        rows.append(dict(routes=ids, committed=ids[root], cached=ids[backup],
                         online_before_reading=ids[arm], committed_cost=base,
                         link_value_s=delta_link, measurement_value_s=delta_y,
                         conditional_cost=base-delta_link-delta_y, online_policy=policy,
                         p_online_switch_vs_link_only=float(p[saving > 1e-8*p].sum()),
                         max_integration_error=max(v[-1] for v in parts)))
    best = min(rows, key=lambda r:r['conditional_cost'])
    return dict(t=now, count=len(motions), fixed_s=min(costs),
                decision_s=best['conditional_cost'], gain_s=min(costs)-best['conditional_cost'],
                preferred_prefix_ids=best['routes'], groups=rows)


def review(source, dest):
    data = read(source)
    results = []
    for event in data['events']:
        t = event['now']
        points = [p for p in data['points'] if p['received'] <= t]
        speed = next(r['speed'] for r in data['executed'] if r['t']==t)
        belief = Belief(points, t)
        motions = [Trajectory(r['xy'], 5., 3., t, speed) for r in event['scored']]
        result = evaluate(belief, motions)
        if abs(result['fixed_s'] - min(r['predicted_T_I'] for r in event['scored'])) > 1e-7:
            raise ValueError('archived prices not reproduced')
        fine = evaluate(belief, motions, .025)
        fine['gain_grid_change_s'] = abs(result['gain_s'] - fine['gain_s'])
        results.append(fine)
        print(t, fine['preferred_prefix_ids'], fine['gain_s'], fine['gain_grid_change_s'])
    write(Path(dest), dict(source=str(source), source_sha256=digest(Path(source).read_bytes()),
                          analysis='offline one sample, no cooldown, model-expected seconds',
                          events=results))
