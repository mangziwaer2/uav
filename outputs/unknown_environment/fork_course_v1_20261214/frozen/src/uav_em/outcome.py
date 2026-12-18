"""Executed-point outage termination, arrival accounting and terminal RL reward.

This module never queries a future map. The environment supplies only the power
at the next executed position; that private evaluator is not passed to actors.
"""
from dataclasses import dataclass
import math
from .power import PowerReference, _finite


@dataclass(frozen=True)
class MissionRules:
    reference: PowerReference = PowerReference()
    maximum_seconds: float = 90.0
    reward_scale: float = 100.0
    failure_penalty: float = 1000.0
    maximum_check_step_s: float = .05
    objective: str = 'time_power'
    maximum_distance_m: float = 125.0

    def __post_init__(self):
        if self.objective not in ('time_power', 'distance_power'):
            raise ValueError('explicit objective required')
        for name in ("maximum_seconds", "maximum_distance_m", "reward_scale", "failure_penalty", "maximum_check_step_s"):
            if _finite(getattr(self, name), name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.failure_penalty <= self.maximum_success_cost/self.reward_scale:
            raise ValueError("failure penalty must dominate the entire successful mission cost bound")

    @property
    def maximum_success_cost(self):
        bound = self.maximum_distance_m if self.objective == 'distance_power' else self.maximum_seconds
        return bound*(1.+self.reference.exposure_power(0.0))


class MissionTracker:
    """Observe already executed instants, with linear-power trapezoid integration."""
    def __init__(self, rules=MissionRules()):
        self.rules = rules
        self.time_s = 0.0
        self.interference_I = 0.0
        self.distance_m = 0.0
        self.power_ds_m = 0.0
        self.last_margin_db = None
        self.last_position_m = None
        self.reason = None
        self._stage_rewards = []
        self._penalty_charged = False

    def observe_executed(self, time_s, position_m, true_margin_db, *, goal_reached=False,
                         mission_constraints_ok=True):
        if self.reason is not None:
            raise ValueError("terminal missions cannot continue flying, sensing or path_metrics")
        t = _finite(time_s, "time_s")
        m = _finite(true_margin_db, "true_margin_db")
        if len(position_m) != 2 or any(not math.isfinite(_finite(x, "position_m")) for x in position_m):
            raise ValueError("finite XY position required")
        if self.last_margin_db is None:
            if t != 0.0:
                raise ValueError("mission must check the initial position at time zero")
            dt = dI = ds = dPds = 0.0
        else:
            dt = t-self.time_s
            if dt <= 0 or dt > self.rules.maximum_check_step_s+1e-9:
                raise ValueError("executed outage checks must be ordered and within the frozen step")
            average_power = .5*(self.rules.reference.exposure_power(self.last_margin_db)
                                + self.rules.reference.exposure_power(m))
            dI = dt*average_power
            ds = math.dist(self.last_position_m, position_m)
            dPds = ds*average_power
        self.time_s = t
        self.interference_I += dI
        self.distance_m += ds
        self.power_ds_m += dPds
        self.last_margin_db = m
        self.last_position_m = [float(x) for x in position_m]
        cost = ds+dPds if self.rules.objective == 'distance_power' else dt+dI
        reward = -cost/self.rules.reward_scale
        # Outage wins even if the same executed point is also the goal.
        if self.rules.reference.outage(m):
            self.reason = "link_lost"
        elif (not mission_constraints_ok or t > self.rules.maximum_seconds
              or self.distance_m > self.rules.maximum_distance_m+1e-7):
            self.reason = "mission_constraint"
        elif goal_reached:
            self.reason = "arrived"
        elif t >= self.rules.maximum_seconds:
            self.reason = "time_limit"
        if self.reason is not None and self.reason != "arrived":
            reward -= self.rules.failure_penalty
            self._penalty_charged = True
        self._stage_rewards.append(reward)
        return dict(terminal=self.reason is not None, stop_reason=self.reason,
                    position_m=self.last_position_m, time_s=t,
                    private_evaluation=dict(actual_margin_db=m, increment_I=dI,
                                            increment_power_ds_m=dPds), reward=reward)

    def terminate(self, reason):
        if self.reason is not None:
            raise ValueError("a terminal reward may be charged only once")
        if reason not in ("policy_invalid", "mission_constraint", "time_limit", "infrastructure_interrupted"):
            raise ValueError("explicit terminal reason required")
        self.reason = reason
        if reason == "infrastructure_interrupted":
            return None
        self._stage_rewards.append(-self.rules.failure_penalty)
        self._penalty_charged = True
        return -self.rules.failure_penalty

    def metrics(self):
        if self.reason is None:
            raise ValueError("unfinished progress is not a terminal training label")
        arrived = self.reason == "arrived"
        trainable = self.reason != "infrastructure_interrupted"
        j = self.time_s+self.interference_I
        distance_j = self.distance_m+self.power_ds_m
        return dict(arrived=arrived, link_lost=self.reason == "link_lost", stop_reason=self.reason,
                    length_m=self.distance_m, power_integral_ds_m=self.power_ds_m,
                    L_plus_power_ds=distance_j, primary_objective=self.rules.objective,
                    full_L_plus_power_ds=distance_j if arrived else None,
                    prefix_L_plus_power_ds=None if arrived else distance_j,
                    T=self.time_s, I=self.interference_I, full_T_plus_I=j if arrived else None,
                    prefix_T_plus_I=None if arrived else j, trainable=trainable,
                    reward=sum(self._stage_rewards) if trainable else None,
                    outage_boundary_db=0., exposure_reference_margin_db=self.rules.reference.exposure_reference_margin_db,
                    outage_check_step_s=self.rules.maximum_check_step_s,
                    outage_semantics="first exceeded executed sample, not continuous-space certification")


def summarize_arrivals(records):
    """Denominator includes every registered outcome, with failures broken out."""
    rows = list(records)
    if any(not isinstance(r.get("arrived"), bool) or "stop_reason" not in r for r in rows):
        raise ValueError("terminal arrival records required")
    total = len(rows)
    arrived = sum(r["arrived"] for r in rows)
    reasons = {name: sum(r["stop_reason"] == name for r in rows)
               for name in sorted({r["stop_reason"] for r in rows})}
    costs = [r["full_T_plus_I"] for r in rows if r["arrived"]]
    return dict(registered=total, arrived=arrived, arrival_rate=arrived/total if total else None,
                link_loss_count=reasons.get("link_lost", 0), stop_reasons=reasons,
                infrastructure_interrupted=reasons.get("infrastructure_interrupted", 0),
                success_only_mean_T_plus_I=sum(costs)/len(costs) if costs else None,
                failure_prefixes_not_complete_scores=True)


def execute_committed_segment(tracker, target_m, duration_s, actual_margin_at, *,
                              charge=lambda **amounts:None, constraints_at=lambda xy,t:True,
                              reaches_goal=False):
    """Advance an already committed straight segment, stopping at first outage.

    The private callback is evaluated chronologically at the actual positions,
    never on an unexecuted alternative or on the rest of the route after loss.
    It represents environment termination physics, not additional actor sensing.
    """
    if tracker.reason is not None or tracker.last_position_m is None:
        raise ValueError("check an alive initial position before executing a segment")
    duration=_finite(duration_s,"duration_s")
    if duration<=0 or len(target_m)!=2:
        raise ValueError("a positive duration and finite XY target required")
    target=[_finite(v,"target_m") for v in target_m]
    start=list(tracker.last_position_m);t0=tracker.time_s
    count=max(1,math.ceil(duration/tracker.rules.maximum_check_step_s))
    transition=None
    for i in range(1,count+1):
        phase=i/count;time_s=t0+duration*phase
        point=[a+phase*(b-a) for a,b in zip(start,target)]
        charge(truth_receivers=1)
        margin=actual_margin_at(point,time_s)
        transition=tracker.observe_executed(time_s,point,margin,
            goal_reached=reaches_goal and i==count,mission_constraints_ok=constraints_at(point,time_s))
        if transition['terminal']:
            break
    return transition
