"""Read-only, search-free audit of the restored-paper LLM-A* experiment.

The completion marker must contain groups=14 before any case is read.  This
auditor reconstructs the signed Gaussian formulas, author geometry/endpoints
and original Gaussian draws, trajectory fees, frozen plans, target sequences,
switch logs, and event thresholds.  It never calls make_scene or a planner.
Only the new caller-specified report is written, with exclusive creation.
"""
import json
import math
from pathlib import Path
import time

import numpy as np

from .city_comparison_audit import (_Checks, _Risk, _sha, _read, _path, _fees,
                                    _event, _compare_event)
from .voxel_city import author_modules


METHODS = ("author_periodic", "author_event", "strong_event", "matched_astar",
           "goal_guided", "numeric_guided", "llm_guided")
PAPER_METHODS = {"matched_astar", "goal_guided", "numeric_guided", "llm_guided"}


class _PaperRisk(_Risk):
    """Independent signed formula; unlike the earlier field, no center clipping."""
    def parameters(self, component, schedule, times):
        t = np.asarray(times, dtype=np.float64)
        center = (np.asarray(component["center"]) + np.sin(2. * np.pi * t / schedule["motion_period_s"])[..., None]
                  * np.asarray(schedule["displacement"]))
        radius = component["radius"] * (1. + schedule["radius_direction"] * schedule["radius_fraction"]
                                        * np.sin(2. * np.pi * t / schedule["radius_period_s"]))
        amplitude = component["intensity"] * (1. + schedule["amplitude_direction"] * schedule["amplitude_fraction"]
                                              * np.sin(2. * np.pi * t / schedule["amplitude_period_s"]))
        return center, radius, amplitude


def _original_components(shape, seed, start, goal):
    rng = np.random.default_rng(seed)
    components = []
    for _ in range(int(rng.integers(3, 9))):
        center = np.array([int(rng.integers(0, size)) for size in shape], dtype=np.float32)
        radius = float(rng.uniform(max(2, min(shape) / 10), max(3, min(shape) / 3)))
        intensity = float(rng.uniform(.5, 1.5))
        components.append(dict(center=center.tolist(), radius=radius, intensity=intensity, kind="base"))
    center = .5 * (np.array(start, dtype=np.float32) + np.array(goal, dtype=np.float32)) + rng.normal(0., 1.5, size=3)
    components.append(dict(center=center.tolist(), radius=max(2., min(shape) / 6.), intensity=1.75, kind="barrier"))
    return components


def _original_geometry(shape, seed):
    generator = author_modules()["data.grid_generator"]
    rng = np.random.default_rng(seed)
    occupied = generator._generate_dense(shape, rng, "test", density_scale=2.)
    pair = generator._force_long_distance_pair(occupied, rng)
    start, goal = pair if pair is not None else generator._sample_free_voxels(occupied, rng)
    return occupied, start, goal


def _schedule_audit(checks, model, seed, location):
    rng = np.random.default_rng(seed)
    for index, schedule in enumerate(model["schedules"]):
        place = location + f"/schedule{index}"
        displacement = [float(rng.uniform(-2., 2.)), float(rng.uniform(-2., 2.)), 0.]
        if (index + 1) % 3:
            displacement = [0., 0., 0.]
        direction = 1 if index % 2 == 0 else -1
        expected = dict(displacement=displacement, motion_period_s=float(rng.uniform(600., 900.)),
                        amplitude_fraction=.2, amplitude_period_s=float(rng.uniform(600., 900.)),
                        amplitude_direction=direction, radius_fraction=.1,
                        radius_period_s=float(rng.uniform(600., 900.)), radius_direction=direction,
                        activation_fraction=0., activation_mid_s=0., activation_width_s=1.)
        checks.check(schedule == expected, place, "seeded_bounded_schedule")


def _numeric_targets(packet):
    items = sorted(packet["waypoint_candidates"], key=lambda row: (
        row["line_occupied_fraction"], row["manhattan_steps"], sum(row["line_mean_risk_t0_80_160"]), row["id"]))
    return [tuple(items[0]["voxel"])] if items else []


def _actor(checks, folder, packet):
    location = folder.name + "/actor"
    meta = _read(folder / "actor_provenance.json")
    response = _read(folder / "actor_response.json")
    raw = (folder / "actor_response.txt").read_bytes()
    checks.check(meta.get("fork_turns_none") is True and meta.get("tools_used") is False, location, "recorded_isolation")
    checks.check(meta["prompt_sha256"] == _sha((folder / "actor_prompt.txt").read_bytes()), location, "prompt_sha256")
    checks.check(meta["response_sha256"] == _sha(raw), location, "response_sha256")
    checks.check(json.loads(raw) == response, location, "raw_and_parsed_answer_equal")
    ids = response.get("waypoint_ids") if isinstance(response, dict) else None
    lookup = {row["id"]: tuple(row["voxel"]) for row in packet["waypoint_candidates"]}
    valid_ids = (isinstance(ids, list) and 1 <= len(ids) <= 3 and
                 all(isinstance(v, str) and v in lookup for v in ids) and len(set(ids)) == len(ids))
    checks.check(valid_ids, location, "proposal_schema")
    targets = [lookup[key] for key in ids] if valid_ids else []
    duration = meta.get("response_wall_s")
    valid_time = isinstance(duration, (int, float)) and math.isfinite(duration) and 0 <= duration <= 180
    return targets, duration, valid_ids and valid_time, dict(
        response_wall_s=duration, within_registered_180s=valid_time,
        proposal_valid=bool(valid_ids),
        interpretation="Call admissibility is separate from navigation-method quality.")


def _expected_sequence(targets, origin, goal):
    points = [tuple(point) for point in targets
              if sum(abs(a - b) for a, b in zip(point, goal)) < sum(abs(a - b) for a, b in zip(origin, goal))]
    intermediate = []
    for point in points:
        if point in (tuple(origin), tuple(goal)):
            continue
        if not intermediate or point != intermediate[-1]:
            intermediate.append(point)
    return [tuple(origin)] + intermediate + ([tuple(goal)] if tuple(origin) != tuple(goal) else [])


def _switches(checks, plan, targets, where):
    sequence = [tuple(point) for point in plan["target_sequence"]]
    checks.check(sequence == targets, where, "targets_match_registered_proposals_and_filter")
    checks.check(plan["initial_target"] == list(targets[1] if len(targets) > 1 else targets[-1]), where, "initial_target_after_start")
    checks.check(bool(plan.get("target_initialization")), where, "initialization_ambiguity_recorded")
    checks.check(plan.get("removed_waypoint_count") == 0, where, "public_targets_need_no_invalid_coordinate_repair")
    switches = plan["target_switches"]
    checks.check(plan["target_switch_count"] == len(switches), where, "switch_count")
    checks.check(plan["reprioritizations"] == len(switches), where, "reprioritization_count")
    checks.check(plan["reprioritized_nodes"] == sum(row["live_open_nodes"] for row in switches), where, "reprioritized_node_sum")
    if plan["mode"] == "astar":
        checks.check(not switches, where, "matched_astar_has_no_target_switches")
        checks.check(plan["method"] == "matched_astar", where, "matched_search_mode")
    else:
        checks.check(plan["method"] == "meng_llm_astar", where, "paper_search_mode")
        checks.check(plan["proven_optimal"] is False and plan["suboptimality_bound"] is None, where, "no_false_llm_optimality_bound")
    checks.check(plan["closed_not_reopened"] is True and plan["reopened_nodes"] == 0, where, "closed_not_reopened")
    checks.check(plan["expanded_unique_nodes"] == plan["expanded_nodes"], where, "unique_expansion_ledger")
    checks.check(plan["base_heuristic"] == "euclidean" and plan["guide_distance"] == "euclidean_voxels", where, "registered_euclidean_metrics")
    previous_expansion = 0
    for index, event in enumerate(switches):
        position = where + f"/switch{index}"
        checks.check(index + 2 < len(sequence), position, "switch_has_next_target")
        if index + 2 >= len(sequence):
            continue
        checks.check(tuple(event["from_target"]) == sequence[index + 1] and
                     tuple(event["to_target"]) == sequence[index + 2], position, "target_order")
        checks.check(event["generated_neighbor"] == event["from_target"], position, "neighbor_hits_old_target")
        checks.check(sum(abs(a - b) for a, b in zip(event["expanding_node"], event["generated_neighbor"])) == 1,
                     position, "target_generated_by_six_neighbor_move")
        checks.check(previous_expansion <= event["expanded_nodes"] <= plan["expanded_nodes"], position, "switch_expansion_order")
        checks.check(event["target_index"] == index + 2, position, "target_index")
        checks.check(isinstance(event["neighbor_was_closed"], bool), position, "closed_flag_recorded")
        checks.check(0 <= event["live_open_nodes"] <= plan["maximum_open_nodes"], position, "live_open_count_within_recorded_peak")
        checks.check(event["live_open_nodes"] <= plan["generated_nodes"] + 1, position, "live_open_count_within_generated_budget")
        previous_expansion = event["expanded_nodes"]


def _flight(checks, folder, method, flight, occupancy, start, goal, risk, packet,
            llm_targets, actor_duration, actor_admissible):
    where = folder.name + "/" + method
    trajectory = flight["trajectory"]
    path = _path([r["voxel"] for r in trajectory], occupancy, start, goal if flight["success"] else None)
    steps = len(path) - 1
    checks.check(flight["steps"] == steps and steps <= 400, where, "executed_steps")
    checks.check([r["step"] for r in trajectory] == list(range(steps + 1)), where, "step_sequence")
    checks.check([r["time_s"] for r in trajectory] == list(range(steps + 1)), where, "one_second_times")
    checks.near(flight["distance_m"], steps * 5., where, "distance")
    checks.near(flight["flight_seconds"], steps, where, "flight_seconds")
    visits = np.flatnonzero(np.all(path == goal, axis=1))
    checks.check(not len(visits) or int(visits[0]) == steps, where, "first_goal_termination")
    risks = risk.points(path, np.arange(steps + 1))
    checks.check(np.array_equal(risks, np.array([r["risk"] for r in trajectory], dtype=np.float32)), where, "actual_arrival_risk")
    charges = np.r_[0., _fees(risks[1:])]
    checks.check(np.allclose(charges, [r["transition_cost"] for r in trajectory], rtol=1e-10, atol=1e-8), where, "entering_fees")
    checks.check(np.allclose(charges.cumsum(), [r["cumulative_cost"] for r in trajectory], rtol=1e-10, atol=1e-8), where, "cumulative_fees")
    total = float(charges.sum())
    checks.near(flight["path_cost"], total, where, "full_or_prefix_arrival_cost")
    checks.near(flight["electromagnetic_cost"], total - steps, where, "electromagnetic_cost")
    if method == "llm_guided":
        checks.near(flight["llm_wall_s"], actor_duration, where, "actor_wall_accounting")
        if not actor_admissible:
            checks.check(not flight["success"] and steps == 0 and not flight["plans"] and
                         str(flight["failure_reason"]).startswith("actor_invalid:"), where, "inadmissible_call_stops_llm_group")
    else:
        checks.near(flight["llm_wall_s"], 0., where, "no_llm_time_for_numeric_method")
    if flight["llm_wall_s"] is not None:
        checks.near(flight["total_planning_s"], flight["planning_pipeline_s"] + flight["llm_wall_s"], where, "total_includes_llm_call")
    else:
        checks.check(flight["total_planning_s"] is None, where, "unknown_actor_time_not_zero")
    plans = flight["plans"]
    plan_steps = [p["step"] for p in plans]
    checks.check(flight["planning_calls"] == len(plans), where, "one_search_per_plan")
    checks.check(not plans or plan_steps[0] == 0, where, "initial_plan_step")
    checks.check(all(a < b for a, b in zip(plan_steps, plan_steps[1:])), where, "plan_order")
    checks.near(flight["planner_runtime_s"], sum(p["runtime"] for p in plans), where, "search_time_sum")
    checks.check(flight["expanded_nodes"] == sum(p["expanded_nodes"] for p in plans), where, "expansion_sum")
    checks.near(flight["planning_pipeline_s"], sum(p["wall_s"] for p in plans) + flight["trigger_check_s"], where, "planning_and_trigger_time_sum")
    numeric = _numeric_targets(packet)
    for index, plan in enumerate(plans):
        location = where + f"/plan{index}"
        step = plan["step"]
        checks.check(isinstance(step, int) and 0 <= step <= steps, location, "plan_step_bounds")
        origin = path[step]
        checks.near(plan["time_s"], step, location, "plan_time")
        checks.check(plan["forecast_eta_proxy"] is False, location, "snapshot_only")
        checks.check("candidates" not in plan and "legs" not in plan, location, "no_portfolio_or_connector_searches")
        field = risk.field(origin, step, False)
        checks.check(_sha(field.tobytes()) == plan["planning_field_sha256"], location, "frozen_field_sha256")
        prefix = _path(plan["committed_prefix"], occupancy, origin)
        end = plan_steps[index + 1] if index + 1 < len(plans) else steps
        checks.check(np.array_equal(prefix, path[step:end + 1]), location, "execution_prefix_matches_plan_ledger")
        checks.check(plan["wall_s"] + 1e-6 >= plan["runtime"], location, "pipeline_includes_search_and_reprioritization")
        if method in PAPER_METHODS:
            targets = llm_targets if method == "llm_guided" else ([] if method == "goal_guided" else numeric)
            _switches(checks, plan, _expected_sequence(targets, origin, goal), location)
        if plan["success"]:
            complete = _path(plan["path"], occupancy, origin, goal)
            checks.check(np.array_equal(prefix, complete[:len(prefix)]), location, "executed_prefix_is_adopted_route")
            frozen = risk.points(complete, float(step))
            checks.check(np.array_equal(frozen, np.asarray(plan["adopted_snapshot_risk"], dtype=np.float32)), location, "adopted_frozen_risk")
            checks.near(plan["path_cost"], float(_fees(frozen[1:]).sum()), location, "search_snapshot_entering_cost")
    events = flight["check_events"]
    if method == "author_periodic":
        checks.check(not events, where, "periodic_no_event_checks")
        checks.check(all(b - a == 10 for a, b in zip(plan_steps, plan_steps[1:])), where, "ten_second_periodic_replanning")
    else:
        expected_steps = [i for i in range(5, steps + 1, 5) if not np.array_equal(path[i], goal)]
        checks.check([e["step"] for e in events] == expected_steps, where, "five_second_check_cadence")
        for event in events:
            event_step = event["step"]
            active = [p for p in plans if p["success"] and p["step"] < event_step][-1]
            elapsed = event_step - active["step"]
            suffix = np.asarray(active["path"][elapsed + 1:], dtype=int).reshape(-1, 3)
            expected = _event(risk.points(suffix, event_step), risk.points(suffix, active["step"]), elapsed)
            checks.check(event["plan_step"] == active["step"], where, "event_uses_adopted_frozen_reference")
            checks.near(event["time_s"], event_step, where, "event_time")
            _compare_event(checks, event, expected, where + f"/event{event_step}")
            if expected["should_replan"] and event_step < steps:
                checks.check(event_step in plan_steps, where, "trigger_followed_by_search")
        by_step = {e["step"]: e for e in events}
        for previous, following in zip(plans, plans[1:]):
            step = following["step"]
            checks.check(step - previous["step"] >= 15, where, "fifteen_second_cooldown")
            checks.check(step in by_step and by_step[step]["should_replan"], where, "replanning_requires_event")
    return dict(method=method, experiment_success=bool(flight["success"]), executed_steps=steps,
                recomputed_arrival_cost=total, plans=len(plans), search_calls=len(plans),
                event_checks=len(events), target_switches=sum(p.get("target_switch_count", 0) for p in plans),
                reprioritized_nodes=sum(p.get("reprioritized_nodes", 0) for p in plans),
                actor_admissible=actor_admissible if method == "llm_guided" else None,
                interpretation=("Call rejected; no navigation-method result." if method == "llm_guided" and not actor_admissible
                                else "Audits evidence consistency, not method superiority."))


def audit(run_directory, output_file=None, *, source_root=None):
    """Audit only after the 14-group completion marker; never rerun a search."""
    run_directory = Path(run_directory).resolve()
    output_file = Path(output_file).resolve() if output_file is not None else run_directory / "independent_audit.json"
    if output_file.exists():
        raise FileExistsError(output_file)
    marker = _read(run_directory / "numerical_completed.json")
    if marker.get("groups") != 14:
        raise ValueError("audit requires numerical_completed.json with groups=14")
    began = time.monotonic()
    root = Path(source_root).resolve() if source_root else Path(__file__).resolve().parents[2]
    checks = _Checks()
    registration = _read(run_directory / "registration.json")
    checks.check(tuple(registration["methods"]) == METHODS, "registration", "seven_registered_methods")
    checks.check(len(registration["cases"]) == 2, "registration", "two_registered_cases")
    for name, expected in registration["frozen_sha256"].items():
        for label, file in (("active", root / name), ("frozen", run_directory / "frozen_source" / name)):
            checks.check(file.is_file() and _sha(file.read_bytes()) == expected, "source/" + name, label + "_sha256")
    for name, expected in registration["input_sha256"].items():
        file = run_directory / name
        checks.check(file.is_file() and _sha(file.read_bytes()) == expected, "input/" + name, "sha256")
    archive = root / "downloads/radio_planning_papers/li_2026_supplement_s1.zip"
    checks.check(_sha(archive.read_bytes()) == registration["author_archive_sha256"], "source", "author_archive_sha256")
    cases = []
    for name, city_seed, risk_seed, schedule_seed in registration["cases"]:
        folder = run_directory / name
        case = dict(case=name, flights=[])
        try:
            with np.load(folder / "scene.npz", allow_pickle=False) as scene:
                occupancy, start, goal, saved = (scene[key].copy() for key in ("occupancy", "start", "goal", "risk_t0"))
            model, packet = _read(folder / "risk_model.json"), _read(folder / "public_packet.json")
            risk = _PaperRisk(model)
            original_occupancy, original_start, original_goal = _original_geometry(occupancy.shape, city_seed)
            checks.check(np.array_equal(occupancy, original_occupancy), name, "unchanged_author_geometry")
            checks.check(np.array_equal(start, original_start) and np.array_equal(goal, original_goal), name, "unchanged_author_endpoint_sampling")
            checks.check(model["components"] == _original_components(occupancy.shape, risk_seed, start, goal), name, "unchanged_original_gaussian_components")
            checks.check(model["metadata"]["radius_multiplier"] == 1. and model["metadata"]["initial_components_modified"] is False,
                         name, "no_radius_amplification")
            _schedule_audit(checks, model, schedule_seed, name)
            rebuilt = risk.field(start, 0, False)
            reference = author_modules()["data.interference_generator"].generate_interference_field(
                tuple(occupancy.shape), np.random.default_rng(risk_seed), start=tuple(start), goal=tuple(goal), scenario="dense", split="test")
            error = float(np.max(np.abs(reference - rebuilt)))
            checks.check(error <= 1e-6, name, "author_t0_field_equivalence", error)
            checks.check(np.array_equal(saved, rebuilt), name, "saved_t0_matches_independent_formula")
            checks.check(packet["risk_components"] == model["components"] and packet["risk_schedules"] == model["schedules"] and
                         packet["risk_normalization"] == model["scale"], name, "actor_and_planners_share_risk")
            checks.check(packet["start"] == start.tolist() and packet["goal"] == goal.tolist(), name, "actor_and_planners_share_endpoints")
            checks.check(all("numeric_proxy_score" not in c for c in packet["waypoint_candidates"]), name, "no_solved_candidate_scores_in_packet")
            llm_targets, duration, admissible, actor_summary = _actor(checks, folder, packet)
            case.update(actor=actor_summary, author_t0_max_error=error)
            for method in METHODS:
                before = len(checks.failures)
                try:
                    flight = _read(folder / (method + ".json"))
                    summary = _flight(checks, folder, method, flight, occupancy, start, goal, risk, packet,
                                      llm_targets, duration, admissible)
                    summary["audit_ok"] = len(checks.failures) == before
                except Exception as exc:
                    checks.check(False, name + "/" + method, "audit_exception", repr(exc))
                    summary = dict(method=method, audit_ok=False, error=repr(exc))
                case["flights"].append(summary)
        except Exception as exc:
            checks.check(False, name, "case_exception", repr(exc))
            case["error"] = repr(exc)
        cases.append(case)
    flights = [flight for case in cases for flight in case["flights"]]
    checks.check(len(flights) == 14, "completion", "fourteen_groups_audited")
    successes = sum(flight.get("experiment_success", False) for flight in flights)
    checks.check(successes == marker["successes"], "completion", "success_count")
    report = dict(schema="uav.paper_city_independent_audit.v1", run_directory=str(run_directory),
                  ok=not checks.failures, checks=checks.count, failures=checks.failures, cases=cases,
                  experiment_groups=14, experiment_successes=successes, planners_called=0,
                  flights_rerun=0, input_evidence_modified=False, wall_s=time.monotonic() - began,
                  audit_source_sha256=_sha(Path(__file__).read_bytes()),
                  audit_helper_sha256=_sha(Path(__file__).with_name("city_comparison_audit.py").read_bytes()),
                  limitations=["No search is repeated; exact OPEN membership and true argmin expansion order are not reconstructible from aggregate switch logs.",
                               "Switch adjacency/order and OPEN-count ledgers are checked, not independently observed OPEN states.",
                               "Passing verifies evidence consistency, not physical propagation validity, optimality, or LLM superiority.",
                               "An inadmissible LLM call produces no navigation-method performance observation."])
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("xb") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, sort_keys=True,
                                separators=(",", ":"), allow_nan=False).encode())
    return report
