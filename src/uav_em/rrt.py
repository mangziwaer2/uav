"""GP branch connector: whole-prefix RRT*, optional valid informed bound and warm path.

The historical source-world connector remains unchanged in priced_rrt_repair.
"""

from __future__ import annotations

import math
from numbers import Real
import random
import time


class _BudgetExhausted(Exception):
    pass


def _xy(value, label):
    try:
        coordinates = tuple(value)
    except TypeError as exc:
        raise ValueError(f"{label} must be a finite XY pair") from exc
    if len(coordinates) != 2 or any(
        isinstance(number, bool) or not isinstance(number, Real)
        or not math.isfinite(number) for number in coordinates
    ):
        raise ValueError(f"{label} must be a finite XY pair")
    return tuple(float(number) for number in coordinates)


def search(geometry, start, goal, score_route, *, seed, samples=80, guides=(),
           incumbent=None, edge_limit=12000, score_limit=20000, record_tree=False,
           receipt_callback=None, informed=False, length_bound=None, warm_start=False) -> dict:
    """Price immutable root paths using the callback's actual arrival clock.

    The callback must be deterministic, accept prefixes, and return finite costs
    or positive infinity for infeasibility. Exceptions propagate. Incumbent is
    an optional complete XY path; its validation consumes the same budgets.
    Unverified incumbents cannot be returned if validation exhausts a budget.
    ``status`` names the stopping condition, not optimality or infeasibility.
    With no solution, ``route`` and ``score`` are None. Other than elapsed time,
    results repeat for the same seed and deterministic geometry/callbacks.
    Samples mix 10% goal, 30% guide Gaussian (std=2*resolution), and 60%
    uniform; without guides the uniform probability is 90%. Edges count only
    uncached directed geometry checks; every callback consumes score budget.
    Optional tree recording changes no samples, prices, or budgets. Guides are
    soft sampling biases, not mandatory waypoints. Trace paths are snapshots.
    An optional receipt_callback receives the final counters/tree even if an
    external scoring or geometry exception propagates out of this search.
    """
    started = time.perf_counter()
    for label, budget, minimum in (("samples", samples, 1),
                                   ("edge_limit", edge_limit, 0),
                                   ("score_limit", score_limit, 0)):
        if type(budget) is not int or budget < minimum:
            raise ValueError(f"{label} must be an integer >= {minimum}")
    high = _xy(geometry.high, "geometry.high")
    resolution = geometry.config.resolution_m
    if min(high) < 0 or isinstance(resolution, bool) or not isinstance(resolution, Real) \
            or not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("geometry bounds and resolution must be finite and valid")

    def point(value, label):
        parsed = _xy(value, label)
        if any(coordinate < 0 or coordinate > bound
               for coordinate, bound in zip(parsed, high)):
            raise ValueError(f"{label} is outside geometry bounds")
        return parsed

    start, goal = point(start, "start"), point(goal, "goal")
    guides = tuple(guides)
    if len(guides) > 2:
        raise ValueError("at most two guides are allowed")
    guides = tuple(point(guide, "guide") for guide in guides)
    if incumbent is not None:
        incumbent = tuple(point(vertex, "incumbent vertex") for vertex in incumbent)
        if not incumbent or incumbent[0] != start or incumbent[-1] != goal:
            raise ValueError("incumbent must be a complete start-to-goal path")
    result = dict(route=None, score=None, samples=0, edges=0, score_calls=0,
                  status="sample_limit", sample_limit=samples, edge_limit=edge_limit,
                  score_limit=score_limit, sample_counts=dict(goal=0, guide=0, uniform=0),
                  edge_cache_hits=0, rewires=0, rejected_rewires=0,
                  informed_samples=0, bound_rejections=0, warm_nodes=0,
                  descendant_rescores=0, completed_routes=0)
    cache = {}
    exhausted = _BudgetExhausted()
    nodes, routes, costs, parents, children = [start], [(start,)], [], [-1], [set()]
    modes, improvements = ["root"], []

    def edge_free(first, second):
        key = (first, second)
        if key in cache:
            result["edge_cache_hits"] += 1
            return cache[key]
        if result["edges"] >= edge_limit:
            result["status"] = "edge_limit"
            raise exhausted
        result["edges"] += 1
        cache[key] = bool(geometry.edge_free(first, second))
        return cache[key]

    def price(route):
        if result["score_calls"] >= score_limit:
            result["status"] = "score_limit"
            raise exhausted
        result["score_calls"] += 1
        value = float(score_route(route))
        if math.isnan(value) or value == -math.inf:
            raise ValueError("score_route must return a finite value or positive infinity")
        return value

    def complete(route):
        if not all(geometry.free(vertex) for vertex in route):
            return
        if not all(edge_free(first, second) for first, second in zip(route, route[1:])):
            return
        value = price(route)
        if math.isfinite(value):
            result["completed_routes"] += 1
            if result["score"] is None or value < result["score"]:
                result["route"], result["score"] = route, value
                if record_tree:
                    improvements.append(dict(sample=result["samples"], score=value, xy=route))

    def reprice_subtree(root, route, value):
        updates, pending = {root: (route, value)}, [root]
        while pending:
            ancestor = pending.pop()
            for descendant in sorted(children[ancestor]):
                updated = updates[ancestor][0] + (nodes[descendant],)
                updated_cost = price(updated)
                result["descendant_rescores"] += 1
                if not math.isfinite(updated_cost):
                    return None
                updates[descendant] = (updated, updated_cost)
                pending.append(descendant)
        return updates

    try:
        if not geometry.free(start) or not geometry.free(goal):
            result["status"] = "invalid_endpoint"
        else:
            if incumbent is not None:
                complete(incumbent)
            if start == goal:
                complete((start,))
                result["status"] = "start_is_goal"
            else:
                costs.append(price(routes[0]))
                complete((start, goal))
                rng, step = random.Random(seed), 1.5 * float(resolution)
                if warm_start and incumbent is not None:
                    previous=0
                    for vertex in incumbent[1:-1]:
                        route=routes[previous]+(vertex,)
                        if not edge_free(nodes[previous],vertex):break
                        value=price(route)
                        if not math.isfinite(value):break
                        if vertex in nodes:break
                        current=len(nodes);nodes.append(vertex);routes.append(route);costs.append(value)
                        parents.append(previous);children.append(set());children[previous].add(current)
                        if record_tree:modes.append('warm_path')
                        previous=current;result['warm_nodes']+=1
                def ellipse_sample():
                    major=float(length_bound(result['score']))
                    direct=math.dist(start,goal)
                    if not math.isfinite(major) or major<direct-1e-9:return None
                    angle=math.atan2(goal[1]-start[1],goal[0]-start[0]);c,s=math.cos(angle),math.sin(angle)
                    radius=math.sqrt(rng.random());phase=2*math.pi*rng.random()
                    u=.5*major*radius*math.cos(phase);v=.5*math.sqrt(max(0.,major*major-direct*direct))*radius*math.sin(phase)
                    return ((start[0]+goal[0])/2+c*u-s*v,(start[1]+goal[1])/2+s*u+c*v)
                for _ in range(samples):
                    result["samples"] += 1
                    draw = rng.random()
                    if draw < 0.1:
                        proposed, mode = goal, "goal"
                    elif guides and draw < 0.4:
                        guide = rng.choice(guides)
                        proposed = tuple(min(bound, max(0.0, rng.gauss(center, 2 * resolution)))
                                         for center, bound in zip(guide, high))
                        mode = "guide"
                    else:
                        if informed and length_bound is not None:
                            proposed=ellipse_sample();mode='uniform'
                            result['informed_samples']+=1
                            if proposed is None:
                                result['bound_rejections']+=1;continue
                        else:proposed=tuple(rng.uniform(0.0,bound) for bound in high)
                        mode='uniform'
                    if any(not 0<=p<=bound for p,bound in zip(proposed,high)):
                        result['bound_rejections']+=1;continue
                    if informed and length_bound is not None and math.dist(start,proposed)+math.dist(proposed,goal)>length_bound(result['score'])+1e-8:
                        result['bound_rejections']+=1;continue
                    result["sample_counts"][mode] += 1
                    nearest = min(range(len(nodes)), key=lambda index: math.dist(nodes[index], proposed))
                    distance = math.dist(nodes[nearest], proposed)
                    if distance == 0:
                        continue
                    candidate = proposed if distance <= step else tuple(
                        origin + (target - origin) * step / distance
                        for origin, target in zip(nodes[nearest], proposed))
                    if not geometry.free(candidate) or any(math.dist(vertex, candidate) < 1e-9 for vertex in nodes):
                        continue
                    count = len(nodes) + 1
                    radius = min(3 * step, 6 * step * math.sqrt(math.log(count) / count))
                    near = sorted({nearest} | {index for index, vertex in enumerate(nodes)
                                               if math.dist(vertex, candidate) <= radius})
                    parent, chosen, cost = None, None, math.inf
                    for neighbor in near:
                        if not edge_free(nodes[neighbor], candidate):
                            continue
                        route = routes[neighbor] + (candidate,)
                        if candidate == goal:
                            complete(route)
                            continue
                        value = price(route)
                        if value < cost:
                            parent, chosen, cost = neighbor, route, value
                    if parent is None:
                        continue
                    current = len(nodes)
                    nodes.append(candidate)
                    if record_tree:
                        modes.append(mode)
                    routes.append(chosen)
                    costs.append(cost)
                    parents.append(parent)
                    children.append(set())
                    children[parent].add(current)
                    complete(chosen + (goal,))
                    for neighbor in near:
                        if nodes[neighbor] in routes[current] or not edge_free(candidate, nodes[neighbor]):
                            continue
                        route = routes[current] + (nodes[neighbor],)
                        value = price(route)
                        if value >= costs[neighbor]:
                            continue
                        updates = reprice_subtree(neighbor, route, value)
                        if updates is None:
                            result["rejected_rewires"] += 1
                            continue
                        children[parents[neighbor]].remove(neighbor)
                        parents[neighbor] = current
                        children[current].add(neighbor)
                        for descendant, (updated, updated_cost) in updates.items():
                            routes[descendant], costs[descendant] = updated, updated_cost
                        result["rewires"] += 1
                        for updated, _ in updates.values():
                            complete(updated + (goal,))
    except _BudgetExhausted as exc:
        if exc is not exhausted:
            raise
    finally:
        result["nodes"] = len(nodes)
        result["elapsed_seconds"] = time.perf_counter() - started
        if record_tree:
            result["tree"] = dict(xy=tuple(nodes), parents=tuple(parents),
                sampling_modes=tuple(modes), guides=guides, guide_semantics="soft_sampling_bias",
                improvements=improvements)
        if receipt_callback is not None:
            receipt_callback(result)
    return result
