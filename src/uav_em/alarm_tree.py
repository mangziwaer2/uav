"""Finite, two-stage history tree over checked full trajectories."""

import numpy as np
from scipy.special import softmax

from .point_branches import feasible, library, score
from .point_recourse import groups, future_cost

GRID = np.arange(-159.95, -10., .1)
BUDGET = 96
ACTIONS = ('keep', 'early', 'late', 'up', 'down')


def menu(b, motion, flown):
    """Preset action families, with one identical, price-blind menu per state."""
    candidates, counts = library(motion, b.now, flown)
    pool = [('keep', motion)]
    for name, paths in candidates.items():
        paths.sort(key=lambda m: m.end_s)
        n = 7 if name == 'coast' else 2
        for i in np.unique(np.linspace(0, len(paths)-1, min(n, len(paths)), dtype=int)):
            label = ('early' if i < len(paths)/2 else 'late') if name == 'coast' else name.split('_')[0]
            if not any(np.array_equal(m.suffix(b.now), paths[i].route) for _, m in pool):
                pool.append((label, paths[i]))
    records = [score(b, m, b.now, a) for a,m in pool]
    return [m for _,m in pool], records, counts


def prior(labels, costs, advice):
    # Always retain numerical guidance and nonzero mass on each legal action.
    base = .70*softmax(-np.array(costs)/3.) + .30/len(labels)
    if not advice:
        return base
    hint = np.array([sum(w for a,w in zip(advice, (2.,1.)) if a in acts)
                     for acts in labels])
    return .55*base + .45*hint/hint.sum() if hint.sum() else base


def pick(values, visits, probability):
    # Positive values are costs. Root must try each distinct prefix once.
    bonus = 4.*probability*np.sqrt(1.+sum(visits))/(1.+visits)
    return int(np.argmin(values - bonus))


def search(belief, paths, rows, advice, seed, budget=BUDGET):
    """Sampling and backup in cost units. Each rollout draws a new observation.

    Use the unconditional cost of the cached route as a control variate. Only
    the conditional difference to that route has to be sampled at the leaf.
    """
    rng = np.random.default_rng(seed)
    prefixes = groups(paths, belief.now)
    costs = np.array([r['predicted_T_I'] for r in rows])
    labels = [r['family'] for r in rows]
    cached = [min(ids, key=costs.__getitem__) for ids in prefixes]
    pr = prior([{labels[i] for i in ids} for ids in prefixes], costs[cached], advice)
    Q = costs[cached].copy()
    N = np.zeros(len(Q), dtype=int)
    branches, trace, tables = {}, [], {}

    def table(i):
        if i not in tables:
            tables[i] = future_cost(belief, paths[i], GRID, .1)
        return tables[i]

    for iteration in range(budget):
        g = iteration if iteration < len(Q) else pick(Q, N, pr)
        ids, backup = prefixes[g], cached[g]
        ref, _, p, _ = table(backup)
        cdf = np.cumsum(p)
        u = rng.random()
        k = int(np.searchsorted(cdf, u))
        selected, delta, bucket = backup, 0., -1
        if k < len(p):
            bucket = min(4, int(5*u/cdf[-1]))
            if len(ids) > 1:
                key = (g,bucket)
                if key not in branches:
                    pi = prior([{labels[i]} for i in ids], costs[ids], advice)
                    branches[key] = (np.zeros(len(ids)), np.zeros(len(ids), int), pi)
                q, n, pi = branches[key]
                j = pick(q, n, pi)
                selected = ids[j]
                delta = float((table(selected)[0][k] - ref[k])/p[k])
                n[j] += 1
                q[j] += (delta-q[j])/n[j]
        sampled = costs[backup]+delta
        N[g] += 1
        Q[g] += (sampled-Q[g])/N[g]
        trace.append([g, bucket, selected, None if bucket < 0 else float(GRID[k]), float(sampled)])
    g = int(Q.argmin())
    return dict(prefixes=prefixes, cached=cached[g], group=g, visits=N.tolist(),
                root_cost=Q.tolist(), prior=pr.tolist(), budget=budget, simulations=trace,
                gp_tables=len(tables), nodes=[dict(g=x, bin=y, advantage_cost=q.tolist(),
                 visits=n.tolist(), prior=pi.tolist()) for (x,y),(q,n,pi) in branches.items()])


def expand(b, motion, flown, options, slots):
    """Keep the cached route. At most two newly scored full routes after one tick."""
    best = score(b, motion, b.now, 'keep')
    rows, paths = [best], [motion]
    for idx in slots:
        name, m = options[idx]
        route = m.suffix(b.now)
        speed = motion.state(b.now)[1]
        if not np.allclose(m.state(b.now)[0], motion.state(b.now)[0], rtol=0, atol=1e-7):
            raise ValueError('incompatible prefix')
        if not feasible(route, b.now, flown, speed):
            raise ValueError('infeasible recourse')
        rows.append(score(b, m, b.now, name))
        paths.append(m)
    i = min(range(len(rows)), key=lambda j:rows[j]['predicted_T_I'])
    return paths[i], rows, i


def continuation_options(b, motion, paths, rows, tree, flown):
    """Reopen the reached history. Allow new feasible routes from the next observed position."""
    options = []
    now = b.now
    for i in tree['prefixes'][tree['group']]:
        if paths[i] is not motion:
            options.append((rows[i]['family'],paths[i]))
    # Rebuild proposals from the observed position. These actions are legal
    # now even when their previous one-second prefixes would have differed.
    fresh, counts = library(motion, now, flown)
    for family, choices in fresh.items():
        ordered = sorted(choices,key=lambda m:m.end_s)
        for i in ([0,len(ordered)-1] if family == 'coast' else [0]):
            label = ('early' if i == 0 else 'late') if family == 'coast' else family.split('_')[0]
            options.append((label,ordered[i]))
    unique = []
    seen = set()
    for a,m in [('keep',motion),*options]:
        key = tuple(map(tuple, np.round(m.suffix(now), 6)))
        if key in seen:
            continue
        seen.add(key)
        if m is not motion:
            unique.append((a,m))
    # A cheap 3-point surrogate is shared by numeric and language selectors.
    pilots = []
    for i,(a,m) in enumerate(unique):
        duration = m.end_s-now
        times = now + duration*np.array([1.,3.,5.])/6.
        q = [[*m.state(t)[0],t] for t in times]
        _,sd,power,_,_ = b.predict(q)
        pilots.append(dict(id=i, action=a, turn=np.round(m.suffix(now)[1],1).tolist(),
                      seconds=round(duration,2), approx=round(float(duration*(1+power.mean())),3),
                      uncertainty=round(float(sd.max()),2)))
    return unique, pilots, counts
