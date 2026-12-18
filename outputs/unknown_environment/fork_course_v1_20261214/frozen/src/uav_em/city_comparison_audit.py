"""Independent, read-only audit of a completed registered city comparison.

Call ``audit(run_directory, new_report_file)`` after all 14 groups complete.
The module never calls a planner, modifies evidence, or imports the experiment
runner/its verifier/event function.  Gaussian risk, arrival costs, trigger rules,
and ledger sums are recomputed from saved inputs.  A failed flight can pass this
audit when its saved failure prefix is internally consistent.
"""
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.special import expit


METHODS = ("author_periodic", "author_event", "strong_event", "weighted_event",
           "eta_event", "numeric_portfolio", "llm_portfolio")
FORECAST_METHODS = {"eta_event", "numeric_portfolio", "llm_portfolio"}
PORTFOLIOS = {"numeric_portfolio", "llm_portfolio"}
ENTERING = 1.0 + np.exp(np.array([-.5, 0., .5, 1., 1.5], dtype=np.float32)).astype(np.float64)


def _read(path):
    return json.loads(Path(path).read_bytes())


def _sha(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(value).hexdigest()


class _Checks:
    def __init__(self):
        self.count = 0
        self.failures = []

    def check(self, condition, where, check, detail=None):
        self.count += 1
        if not bool(condition):
            entry = dict(location=where, check=check)
            if detail is not None:
                entry["detail"] = str(detail)
            self.failures.append(entry)

    def near(self, actual, expected, where, check, *, atol=1e-8, rtol=1e-10):
        try:
            okay = (math.isfinite(float(actual)) and math.isfinite(float(expected)) and
                    math.isclose(float(actual), float(expected), abs_tol=atol, rel_tol=rtol))
        except (TypeError, ValueError):
            okay = False
        self.check(okay, where, check, f"recorded={actual}, recomputed={expected}")


def _levels(risk):
    risk = np.asarray(risk, dtype=np.float64)
    if not np.isfinite(risk).all() or np.any((risk < 0) | (risk > 1)):
        raise ValueError("risk must be finite and within [0,1]")
    return np.minimum((risk * 5).astype(np.int64), 4)


def _fees(risk):
    return ENTERING[_levels(risk)]


class _Risk:
    """Formula reconstruction from JSON, independent of SlowRisk methods."""
    def __init__(self, model):
        self.shape = tuple(model["shape"])
        self.components = model["components"]
        self.schedules = model["schedules"]
        self.scale = float(model["scale"])
        if len(self.components) != len(self.schedules) or self.scale <= 0:
            raise ValueError("invalid risk model")
        self.coordinates = np.indices(self.shape, dtype=np.float64)

    def parameters(self, component, settings, times):
        t = np.asarray(times, dtype=np.float64)
        center = np.asarray(component["center"]) + np.sin(2 * np.pi * t / settings["motion_period_s"])[..., None] * np.asarray(settings["displacement"])
        center = np.clip(center, 0., np.asarray(self.shape) - 1.)
        radius = component["radius"] * (1. + settings["radius_fraction"] * np.sin(2 * np.pi * t / settings["radius_period_s"]))
        activation = 1. - settings["activation_fraction"] + settings["activation_fraction"] * expit((t - settings["activation_mid_s"]) / settings["activation_width_s"])
        amplitude = component["intensity"] * (1. + settings["amplitude_fraction"] * np.sin(2 * np.pi * t / settings["amplitude_period_s"])) * activation
        return center, radius, amplitude

    def points(self, points, times):
        points = np.asarray(points, dtype=np.float64)
        times = np.broadcast_to(np.asarray(times, dtype=np.float64), points.shape[:-1])
        raw = np.zeros(points.shape[:-1], dtype=np.float64)
        for component, settings in zip(self.components, self.schedules):
            center, radius, amplitude = self.parameters(component, settings, times)
            distance = sum((points[..., axis] - center[..., axis]) ** 2 for axis in range(3))
            raw += amplitude * np.exp(-distance / (2. * radius ** 2))
        return np.clip(raw / self.scale, 0., 1.).astype(np.float32)

    def field(self, position, step, forecast):
        if forecast:
            times = step + sum(abs(axis - position[i]) for i, axis in enumerate(self.coordinates))
            return self.points(np.moveaxis(self.coordinates, 0, -1), times)
        raw = np.zeros(self.shape, dtype=np.float64)
        for component, settings in zip(self.components, self.schedules):
            center, radius, amplitude = self.parameters(component, settings, float(step))
            distance = sum((axis - center[i]) ** 2 for i, axis in enumerate(self.coordinates))
            raw += float(amplitude) * np.exp(-distance / (2. * float(radius) ** 2))
        return np.clip(raw / self.scale, 0., 1.).astype(np.float32)


def _path(raw, occupancy, start=None, goal=None):
    points = np.asarray(raw)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or points.dtype.kind not in "iu":
        raise ValueError("path must be nonempty integer (N,3)")
    if np.any(points < 0) or np.any(points >= np.array(occupancy.shape)):
        raise ValueError("path leaves grid bounds")
    if occupancy[tuple(points.T)].any():
        raise ValueError("path intersects occupancy")
    if not np.all(np.abs(np.diff(points, axis=0)).sum(axis=1) == 1):
        raise ValueError("path violates six-neighbor actions")
    if start is not None and not np.array_equal(points[0], start):
        raise ValueError("path start mismatch")
    if goal is not None and not np.array_equal(points[-1], goal):
        raise ValueError("path goal mismatch")
    return points


def _arrival_cost(risk, path, step):
    return float(_fees(risk.points(path[1:], step + np.arange(1, len(path)))).sum())


def _event(current, adopted, elapsed):
    """Literal contract thresholds; no import of the production event checker."""
    current, adopted = np.asarray(current, dtype=np.float64), np.asarray(adopted, dtype=np.float64)
    current_bin, adopted_bin = _levels(current), _levels(adopted)
    n = len(current)
    baseline, now = float(ENTERING[adopted_bin].sum()), float(ENTERING[current_bin].sum())
    change = now - baseline
    cost_threshold = max(4., .05 * baseline)
    bin_threshold = max(3, math.ceil(.08 * n))
    worsened, improved = int((current_bin > adopted_bin).sum()), int((current_bin < adopted_bin).sum())
    raw = current - adopted
    increased, decreased = int((raw > 0).sum()), int((raw < 0).sum())
    cost_exceeded, bins_exceeded = change >= cost_threshold, worsened >= bin_threshold
    cooldown = elapsed < 15
    if not n:
        reason, candidate = "route_exhausted", True
    elif cost_exceeded and bins_exceeded:
        reason, candidate = "remaining_cost_and_risk_bins_deteriorated", True
    elif cost_exceeded:
        reason, candidate = "remaining_cost_deteriorated", True
    elif bins_exceeded:
        reason, candidate = "remaining_risk_bins_deteriorated", True
    else:
        candidate = False
        reason = ("risk_decreased_only" if decreased and not increased else
                  "change_below_threshold" if increased or decreased else "unchanged")
    bypass = not n and cooldown
    return dict(should_replan=candidate and (not cooldown or not n),
                reason="cooldown" if candidate and cooldown and n else reason,
                cooldown=cooldown, cooldown_bypassed=bool(bypass),
                elapsed_since_plan_s=elapsed, min_replan_interval_s=15., remaining_points=n,
                baseline_remaining_cost=baseline, current_remaining_cost=now,
                cost_change=change, cost_increase=max(0., change), cost_threshold=cost_threshold,
                cost_threshold_exceeded=bool(cost_exceeded), worsened_bin_points=worsened,
                improved_bin_points=improved, bin_threshold=bin_threshold,
                bin_threshold_exceeded=bool(bins_exceeded), increased_risk_points=increased,
                decreased_risk_points=decreased,
                max_risk_increase=max(0., float(raw.max())) if n else 0.,
                max_risk_decrease=max(0., float(-raw.min())) if n else 0.,
                invalid=False, exhausted=not n, at_goal=False,
                trigger_candidate=candidate, trigger_candidate_reason=reason if candidate else None)


def _compare_event(checks, recorded, expected, where):
    for key, value in expected.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            checks.near(recorded.get(key), value, where, key)
        else:
            checks.check(recorded.get(key) == value, where, key)


def _proposals(packet, method, folder):
    if method == "llm_portfolio":
        return _read(folder / "actor_response.json")["proposals"]
    candidates = sorted(packet["waypoint_candidates"], key=lambda row: (row["numeric_proxy_score"], row["id"]))
    return [[row["id"]] for row in candidates[:2]]


def _flight(checks, folder, method, flight, occupancy, start, goal, risk, packet):
    where = folder.name + "/" + method
    trajectory = flight["trajectory"]
    path = _path([row["voxel"] for row in trajectory], occupancy, start,
                 goal if flight["success"] else None)
    steps = len(path) - 1
    checks.check(steps <= 400, where, "maximum_steps")
    checks.check(flight["steps"] == steps, where, "steps")
    checks.near(flight["distance_m"], 5. * steps, where, "distance_m")
    checks.near(flight["flight_seconds"], steps, where, "flight_seconds")
    checks.check([row["step"] for row in trajectory] == list(range(steps + 1)), where, "trajectory_step_sequence")
    checks.check([row["time_s"] for row in trajectory] == list(range(steps + 1)), where, "trajectory_time_sequence")
    goal_visits = np.flatnonzero(np.all(path == goal, axis=1))
    checks.check(not len(goal_visits) or int(goal_visits[0]) == steps, where, "first_goal_termination")
    observed = risk.points(path, np.arange(steps + 1))
    checks.check(np.array_equal(observed, np.asarray([r["risk"] for r in trajectory], dtype=np.float32)), where, "arrival_risk_values")
    entering = np.r_[0., _fees(observed[1:])]
    checks.check(np.allclose(entering, [r["transition_cost"] for r in trajectory], rtol=1e-10, atol=1e-8), where, "per_step_fees")
    checks.check(np.allclose(np.cumsum(entering), [r["cumulative_cost"] for r in trajectory], rtol=1e-10, atol=1e-8), where, "cumulative_fees")
    total = float(entering.sum())
    checks.near(flight["path_cost"], total, where, "arrival_cost")
    checks.near(flight["electromagnetic_cost"], total - steps, where, "electromagnetic_cost")
    plans, events = flight.get("plans", []), flight.get("check_events", [])
    checks.check(flight["planning_calls"] == len(plans), where, "planning_calls")
    plan_steps = [p["step"] for p in plans]
    checks.check(not plans or plan_steps[0] == 0, where, "first_plan_at_zero")
    checks.check(all(a < b for a, b in zip(plan_steps, plan_steps[1:])), where, "plan_step_order")
    lookup = {row["id"]: tuple(row["voxel"]) for row in packet["waypoint_candidates"]}
    proposals = _proposals(packet, method, folder) if method in PORTFOLIOS and plans else []
    if method in PORTFOLIOS and plans:
        checks.check(len(proposals) == 2 and proposals[0] != proposals[1], where, "two_distinct_registered_proposals")
    candidate_count = search_calls = expanded = 0
    search_seconds = 0.
    for index, plan in enumerate(plans):
        location = f"{where}/plan{index}"
        step = plan["step"]
        if not isinstance(step, int) or step < 0 or step > steps:
            raise ValueError("plan step outside executed trajectory")
        checks.near(plan["time_s"], step, location, "plan_time")
        origin = path[step]
        forecast = method in FORECAST_METHODS
        checks.check(plan["forecast_eta_proxy"] == forecast, location, "forecast_protocol")
        field = risk.field(origin, step, forecast)
        checks.check(_sha(field.tobytes()) == plan["planning_field_sha256"], location, "planning_field_sha256")
        prefix = _path(plan["committed_prefix"], occupancy, origin)
        endpoint = plan_steps[index + 1] if index + 1 < len(plans) else steps
        checks.check(np.array_equal(prefix, path[step:endpoint + 1]), location, "committed_prefix_covers_execution")
        records = plan["candidates"]
        candidate_count += len(records)
        expected_names = ["direct"]
        if method in PORTFOLIOS:
            seen = set()
            for proposal in proposals:
                if not isinstance(proposal, list) or len(proposal) != 1 or proposal[0] not in lookup:
                    raise ValueError("invalid portfolio proposal")
                point = lookup[proposal[0]]
                if sum(abs(point[i] - goal[i]) for i in range(3)) >= sum(abs(origin[i] - goal[i]) for i in range(3)) or point in seen:
                    continue
                seen.add(point)
                expected_names.append("via:" + ",".join(proposal))
        checks.check([r["candidate"] for r in records] == expected_names, location, "candidate_filter_and_budget")
        checks.check(len(records) <= (3 if method in PORTFOLIOS else 1), location, "maximum_candidates")
        valid = []
        plan_calls = 0
        for record in records:
            entry = location + "/" + record["candidate"]
            runtime = float(record["runtime"])
            checks.check(math.isfinite(runtime) and runtime >= 0, entry, "nonnegative_runtime")
            if "legs" in record:
                legs = record["legs"]
                checks.check(1 <= len(legs) <= 2, entry, "waypoint_leg_budget")
                checks.near(runtime, sum(leg["runtime"] for leg in legs), entry, "leg_runtime_sum")
                checks.check(record["expanded_nodes"] == sum(leg["expanded_nodes"] for leg in legs), entry, "leg_expansion_sum")
                waypoint = lookup[record["candidate"].split(":", 1)[1]]
                route = [tuple(origin)]
                endpoints = [waypoint, tuple(goal)]
                for leg_index, leg in enumerate(legs):
                    if leg["success"]:
                        leg_path = _path(leg["path"], occupancy, route[-1], endpoints[leg_index])
                        leg_times = (step + np.abs(leg_path[1:] - origin).sum(axis=1)
                                     if forecast else float(step))
                        checks.near(leg["path_cost"], float(_fees(risk.points(leg_path[1:], leg_times)).sum()), entry,
                                    "leg_entering_cost_in_shared_field")
                        route.extend(map(tuple, leg_path[1:]))
                    else:
                        checks.check(leg_index == len(legs) - 1, entry, "failed_leg_is_last")
                checks.check(record["success"] == (len(legs) == 2 and all(leg["success"] for leg in legs)), entry, "candidate_leg_success")
                if record["success"]:
                    first_goal = next(i for i, point in enumerate(route) if point == tuple(goal))
                    checks.check(np.array_equal(record["path"], route[:first_goal + 1]), entry, "candidate_leg_concatenation")
                plan_calls += len(legs)
            else:
                plan_calls += 1
            if record["success"]:
                candidate = _path(record["path"], occupancy, origin, goal)
                matches = np.flatnonzero(np.all(candidate == goal, axis=1))
                checks.check(int(matches[0]) == len(candidate) - 1, entry, "candidate_first_goal_termination")
                times = step + np.abs(candidate - origin).sum(axis=1) if forecast else float(step)
                proxy_cost = float(_fees(risk.points(candidate[1:], np.asarray(times)[1:] if forecast else times)).sum())
                arrival = _arrival_cost(risk, candidate, step)
                checks.near(record["complete_eta_field_cost"], proxy_cost, entry, "complete_eta_field_cost")
                if "legs" not in record:
                    checks.near(record["path_cost"], proxy_cost, entry, "direct_entering_cost_in_shared_field")
                checks.near(record["complete_arrival_forecast_cost"], arrival, entry, "complete_arrival_forecast_cost")
                valid.append((arrival, len(candidate), record["candidate"], candidate))
        checks.check(plan_calls <= (5 if method in PORTFOLIOS else 1), location, "maximum_search_calls")
        search_calls += plan_calls
        checks.near(plan["runtime"], sum(r["runtime"] for r in records), location, "candidate_runtime_sum")
        checks.check(plan["expanded_nodes"] == sum(r["expanded_nodes"] for r in records), location, "candidate_expansion_sum")
        checks.check(plan["wall_s"] + 1e-6 >= plan["runtime"], location, "pipeline_includes_candidate_search")
        if plan["success"]:
            adopted = _path(plan["path"], occupancy, origin, goal)
            checks.check(np.array_equal(prefix, adopted[:len(prefix)]), location, "prefix_matches_adopted_path")
            frozen = risk.points(adopted, float(step))
            checks.check(np.array_equal(frozen, np.asarray(plan["adopted_snapshot_risk"], dtype=np.float32)), location, "frozen_snapshot_risk")
            chosen = min(valid, key=lambda row: row[:3])
            checks.check(plan["chosen_candidate"] == chosen[2] and np.array_equal(adopted, chosen[3]), location, "lowest_arrival_cost_candidate_selected")
        else:
            checks.check(not valid, location, "failed_plan_has_no_valid_candidate")
        expanded += plan["expanded_nodes"]
        search_seconds += plan["runtime"]
    checks.check(flight["expanded_nodes"] == expanded, where, "flight_expansion_sum")
    checks.near(flight["planner_runtime_s"], search_seconds, where, "flight_search_runtime_sum")
    checks.near(flight["field_build_s"], sum(p["field_wall_s"] for p in plans), where, "field_build_sum")
    ordinary_pipeline = sum(p["wall_s"] for p in plans) + flight["trigger_check_s"]
    if not str(flight.get("failure_reason", "")).startswith("execution_exception:"):
        checks.near(flight["planning_pipeline_s"], ordinary_pipeline, where, "planning_pipeline_sum")
    else:
        checks.check(flight["planning_pipeline_s"] + 1e-6 >= ordinary_pipeline, where, "exception_pipeline_includes_completed_work")
    if method == "author_periodic":
        checks.check(not events, where, "periodic_has_no_route_events")
        checks.check(all(b - a == 10 for a, b in zip(plan_steps, plan_steps[1:])), where, "periodic_plan_interval")
    else:
        expected_steps = [step for step in range(5, steps + 1, 5) if not np.array_equal(path[step], goal)]
        checks.check([e["step"] for e in events] == expected_steps, where, "five_second_check_cadence")
        events_by_step = {event["step"]: event for event in events}
        for event in events:
            event_step = event["step"]
            prior = [p for p in plans if p["success"] and p["step"] < event_step]
            active = prior[-1]
            elapsed = event_step - active["step"]
            suffix = np.asarray(active["path"][elapsed + 1:], dtype=int).reshape(-1, 3)
            current = risk.points(suffix, float(event_step))
            frozen = risk.points(suffix, float(active["step"]))
            expected = _event(current, frozen, elapsed)
            checks.check(event["plan_step"] == active["step"], where, "event_active_plan_reference")
            checks.near(event["time_s"], event_step, where, "event_time")
            _compare_event(checks, event, expected, f"{where}/event{event_step}")
            if expected["should_replan"] and event_step < steps:
                checks.check(event_step in plan_steps, where, "trigger_followed_by_plan")
        for old, new in zip(plans, plans[1:]):
            step = new["step"]
            event = events_by_step.get(step)
            checks.check(event is not None and event["should_replan"], where, "new_plan_requires_route_trigger")
            checks.check(step - old["step"] >= 15 or bool(event and (event["invalid"] or event["exhausted"])), where, "fifteen_second_minimum_interval")
    llm_seconds = flight.get("llm_wall_s")
    if method != "llm_portfolio":
        checks.near(llm_seconds, 0., where, "non_llm_has_zero_llm_time")
    if llm_seconds is not None:
        checks.near(flight["total_planning_with_llm_s"], flight["planning_pipeline_s"] + llm_seconds, where, "llm_time_in_total")
        checks.near(flight["standalone_total_planning_s"], flight["total_planning_with_llm_s"] + flight["shared_preparation_s"], where, "shared_preparation_in_total")
    else:
        checks.check(flight["total_planning_with_llm_s"] is None and flight["standalone_total_planning_s"] is None, where, "unknown_llm_time_not_zero")
    if method == "llm_portfolio" and flight["success"]:
        provenance = _read(folder / "actor_provenance.json")
        checks.check(provenance["prompt_sha256"] == _sha((folder / "actor_prompt.txt").read_bytes()), where, "actor_prompt_provenance_sha256")
        response_bytes = (folder / "actor_response.txt").read_bytes()
        checks.check(provenance["response_sha256"] == _sha(response_bytes), where, "actor_response_provenance_sha256")
        checks.check(json.loads(response_bytes) == _read(folder / "actor_response.json"), where, "raw_and_parsed_actor_response_equal")
        checks.check(provenance.get("fork_turns_none") is True and provenance.get("tools_used") is False, where, "recorded_actor_isolation")
        checks.near(llm_seconds, provenance["response_wall_s"], where, "recorded_actor_time")
        checks.check(0 <= provenance["response_wall_s"] <= 180, where, "registered_actor_soft_limit")
    return dict(method=method, experiment_success=bool(flight["success"]), steps=steps,
                recomputed_arrival_cost=total, plans=len(plans), event_checks=len(events),
                candidate_records=candidate_count, search_calls=search_calls,
                expanded_nodes=expanded, candidate_search_seconds=search_seconds)


def audit(run_directory, output_file, *, source_root=None):
    """Audit existing evidence and exclusively create a new JSON report.

    Missing completion marker, any group count other than 14, or an existing
    output filename raises before case/flight evidence is read.  Other failures
    are collected in the report, whose ``ok`` describes audit consistency, not
    navigation success or LLM performance.  No metrics are changed.
    """
    run_directory, output_file = Path(run_directory).resolve(), Path(output_file).resolve()
    if output_file.exists():
        raise FileExistsError(output_file)
    marker = _read(run_directory / "numerical_completed.json")
    if marker.get("groups") != 14:
        raise ValueError("audit requires numerical_completed.json with groups=14")
    began = time.monotonic()
    root = Path(source_root).resolve() if source_root is not None else Path(__file__).resolve().parents[2]
    checks = _Checks()
    registration = _read(run_directory / "registration.json")
    case_names = [row[0] for row in registration["cases"]]
    checks.check(len(case_names) == 2 and len(set(case_names)) == 2, "registration", "two_distinct_cases")
    checks.check(tuple(registration["methods"]) == METHODS, "registration", "seven_registered_methods")
    for name, expected in registration["frozen_sha256"].items():
        for label, path in (("active", root / name), ("frozen", run_directory / "frozen_source" / name)):
            checks.check(path.is_file() and _sha(path.read_bytes()) == expected, "source/" + name, label + "_sha256")
    archive = root / "downloads/radio_planning_papers/li_2026_supplement_s1.zip"
    checks.check(archive.is_file() and _sha(archive.read_bytes()) == registration["author_archive_sha256"], "source", "author_archive_sha256")
    checks.check(bool(registration.get("input_sha256")), "registration", "input_hash_manifest_present")
    for name, expected in registration.get("input_sha256", {}).items():
        path = run_directory / name
        checks.check(path.is_file() and _sha(path.read_bytes()) == expected, "input/" + name, "sha256")
    cases = []
    for name in case_names:
        folder = run_directory / name
        case = dict(case=name, flights=[])
        try:
            with np.load(folder / "scene.npz", allow_pickle=False) as scene:
                occupancy, start, goal, saved_t0 = (scene[key].copy() for key in ("occupancy", "start", "goal", "risk_t0"))
            model = _read(folder / "risk_model.json")
            risk = _Risk(model)
            packet, preparation = _read(folder / "public_packet.json"), _read(folder / "preparation.json")
            checks.check(occupancy.shape == risk.shape, name, "scene_model_shape")
            checks.check(np.array_equal(saved_t0, risk.field(start, 0, False)), name, "saved_initial_field")
            checks.check(_sha(packet) == preparation["packet_sha256"], name, "packet_sha256")
            checks.check(_sha((folder / "actor_prompt.txt").read_bytes()) == preparation["prompt_sha256"], name, "prompt_sha256")
            checks.check(packet["risk_components"] == model["components"] and packet["risk_schedules"] == model["schedules"] and packet["risk_normalization"] == model["scale"], name, "actor_and_planner_same_risk_model")
            checks.check(np.array_equal(packet["start"], start) and np.array_equal(packet["goal"], goal), name, "actor_and_planner_same_endpoints")
            for method in METHODS:
                flight_where = name + "/" + method
                before = len(checks.failures)
                try:
                    flight = _read(folder / (method + ".json"))
                    summary = _flight(checks, folder, method, flight, occupancy, start, goal, risk, packet)
                    summary["audit_ok"] = len(checks.failures) == before
                except Exception as exc:
                    checks.check(False, flight_where, "audit_exception", repr(exc))
                    summary = dict(method=method, audit_ok=False, error=repr(exc))
                case["flights"].append(summary)
        except Exception as exc:
            checks.check(False, name, "case_input_exception", repr(exc))
            case["error"] = repr(exc)
        cases.append(case)
    summaries = [flight for case in cases for flight in case["flights"]]
    checks.check(len(summaries) == 14, "completion", "fourteen_flight_records_audited")
    successes = sum(row.get("experiment_success", False) for row in summaries)
    checks.check(successes == marker.get("successes"), "completion", "success_count_matches_marker")
    report = dict(schema="uav.slow_city_independent_audit.v1", run_directory=str(run_directory),
                  ok=not checks.failures, checks=checks.count, failures=checks.failures,
                  experiment_successes=successes, experiment_groups=14, cases=cases,
                  independent_of_runner_verifier=True, planners_called=0,
                  input_evidence_modified=False, wall_s=time.monotonic() - began,
                  audit_source_sha256=_sha(Path(__file__).read_bytes()),
                  limitations=["Checks saved evidence and registered formulas, not physical propagation validity.",
                               "Does not prove search optimality or evaluate unseen cases.",
                               "Wall-clock accounting is checked by ledger sums, not independent timing measurement."])
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("xb") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, sort_keys=True,
                                separators=(",", ":"), allow_nan=False).encode())
    return report
