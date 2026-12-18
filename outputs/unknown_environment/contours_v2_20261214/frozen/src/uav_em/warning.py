"""Causal GP warning events with hysteresis; no periodic replanning."""
from copy import deepcopy
from dataclasses import dataclass,asdict
import math
import numpy as np
from .io import wire,digest
from .mission import fit as public_fit
from .path_metrics import path_length
FORMAT = "event-guided-public-v1"
def _finite(value, name):
    try:
        valid = type(value) in (int,float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(name + " must be a finite JSON number")
    return float(value)


def _history(history, now):
    now = _finite(now, "now")
    if now < 0 or not isinstance(history, list) or not history:
        raise ValueError("nonempty causal raw point history required")
    previous = -math.inf
    for row in history:
        if not isinstance(row, dict) or set(row) != {"position_m", "time_seconds", "interference_dbm"}:
            raise ValueError("raw point history has a non-public field")
        point = row["position_m"]
        if not isinstance(point, list) or len(point) != 2:
            raise ValueError("point position must contain XY")
        for value in point:
            _finite(value, "point coordinate")
        stamp = _finite(row["time_seconds"], "point time")
        _finite(row["interference_dbm"], "point reading")
        if not previous < stamp <= now:
            raise ValueError("point history must be strictly increasing and causal")
        previous = stamp
    if history[-1]["time_seconds"] != now:
        raise ValueError("current state needs its latest natural point observation")
    return now


@dataclass(frozen=True)
class WarningSettings:
    enter_dbm: float = -78.
    clear_dbm: float = -81.
    worsening_db: float = 2.5
    ucb_scale: float = 1.645
    risk_mean_floor_dbm: float = -84.
    horizon_s: float = 6.
    step_s: float = .5
    speed_mps: float = 5.
    surprise_min_db: float = 4.
    surprise_sigma: float = 2.5

    def validate(self):
        values = asdict(self)
        for key, value in values.items():
            _finite(value, key)
        if (self.clear_dbm >= self.enter_dbm or self.risk_mean_floor_dbm > self.enter_dbm
            or min(self.worsening_db, self.ucb_scale, self.horizon_s, self.step_s,
                   self.speed_mps, self.surprise_min_db, self.surprise_sigma) <= 0):
            raise ValueError("invalid GP warning thresholds")
        return self


class EventWarningDetector:
    """GP risk crossing/worsening and frozen-GP surprise with evidence hysteresis.

    UCB is a trigger heuristic, not a calibrated probability or safety bound.
    Weakly supported high-variance prior extrapolations cannot alone activate
    risk: their mean must also reach risk_mean_floor_dbm. Unknown receivers are
    counted separately, never filled by nearest observed power or called safe.
    """

    def __init__(self, settings=None, state=None):
        self.settings = (settings or WarningSettings()).validate()
        self.state = dict(active=False, last_alert_score_dbm=None, last_alert_t=None,
                          last_sample_t=None, last_history_sha256=None, alert_count=0)
        if state is not None:
            if not isinstance(state, dict) or set(state) != set(self.state):
                raise ValueError("invalid serialized warning state")
            if type(state["active"]) is not bool or type(state["alert_count"]) is not int or state["alert_count"] < 0:
                raise ValueError("invalid warning latch or audit counter")
            for key in ("last_alert_score_dbm", "last_alert_t", "last_sample_t"):
                if state[key] is not None:
                    _finite(state[key], key)
            if state["last_sample_t"] is not None and not isinstance(state["last_history_sha256"], str):
                raise ValueError("warning sample digest is missing")
            self.state = deepcopy(state)

    def to_dict(self):
        return dict(format=FORMAT, settings=asdict(self.settings), state=deepcopy(self.state))

    @classmethod
    def from_dict(cls, record):
        if not isinstance(record, dict) or set(record) != {"format", "settings", "state"} or record["format"] != FORMAT:
            raise ValueError("unsupported warning state format")
        return cls(WarningSettings(**record["settings"]), record["state"])

    def _receivers(self, route):
        values = np.asarray(route, float)
        if values.ndim != 2 or values.shape[1] != 2 or len(values) < 2 or not np.isfinite(values).all():
            raise ValueError("finite complete incumbent XY route required")
        duration = path_length(values) / self.settings.speed_mps
        if duration <= 0:
            raise ValueError("warning is not evaluated at an already reached goal")
        horizon = min(self.settings.horizon_s, duration)
        offsets = np.unique(np.r_[np.arange(0., horizon, self.settings.step_s), horizon])
        knots = np.r_[0., np.cumsum(np.linalg.norm(np.diff(values, axis=0), axis=1) / self.settings.speed_mps)]
        points = np.column_stack([np.interp(offsets, knots, values[:, axis]) for axis in (0, 1)])
        return points, offsets

    def evaluate(self, history, now, route, posterior=None, forecast=None):
        now = _history(history, now)
        history_sha = digest(history)
        previous_t = self.state["last_sample_t"]
        if previous_t is not None and now <= previous_t:
            if now != previous_t or self.state["last_history_sha256"] != history_sha:
                raise ValueError("warning state cannot consume changed or older measurements")
            return dict(event=False, new_sample=False, duplicate_sample=True, t=now,
                        reasons=[], history_sha256=history_sha, state=deepcopy(self.state))
        if not np.allclose(route[0], history[-1]["position_m"], atol=1e-8, rtol=0):
            raise ValueError("warning route must start at the current observed position")
        posterior = posterior if posterior is not None else public_fit(history, now)
        if getattr(posterior, "now", now) != now:
            raise ValueError("warning posterior must be frozen at the current point")
        points, offsets = self._receivers(route)
        mean, std, codes = (np.asarray(part) for part in posterior.predict(points, now+offsets))
        if (any(part.shape != (len(points),) for part in (mean, std, codes))
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std < 0).any()
            or not np.isin(codes, (0, 1, 2)).all()):
            raise ValueError("invalid public GP warning vectors")
        supported = codes < 2
        ucb = mean+self.settings.ucb_scale*std
        risk_supported = supported & (mean >= self.settings.risk_mean_floor_dbm)
        score = float(ucb[risk_supported].max()) if risk_supported.any() else None
        high = score is not None and score >= self.settings.enter_dbm
        current_ucb = float(ucb[0]) if supported[0] else None
        reasons = []
        next_state = deepcopy(self.state)
        if high:
            if not self.state["active"]:
                reasons.append("gp_risk_crossing")
            elif self.state["last_alert_score_dbm"] is None or score >= self.state["last_alert_score_dbm"]+self.settings.worsening_db:
                reasons.append("gp_risk_worsening")
        elif current_ucb is not None and current_ucb <= self.settings.clear_dbm:
            next_state["active"] = False

        surprise = None
        if forecast is not None:
            issued = _finite(forecast["issued_s"], "forecast issue time")
            stamp = _finite(forecast["t"], "forecast sample time")
            if not issued < now or stamp != now:
                raise ValueError("GP surprise requires an older frozen prediction for this new point")
            if "xy" in forecast and not np.allclose(forecast["xy"], history[-1]["position_m"], atol=1e-8, rtol=0):
                raise ValueError("GP forecast position differs from the natural new point")
            frozen_mean = _finite(forecast["gp_mean"], "frozen GP mean")
            frozen_std = _finite(forecast["gp_std"], "frozen GP observation std")
            if frozen_std <= 0 or type(forecast.get("gp_supported")) is not bool:
                raise ValueError("frozen GP prediction needs positive std and support flag")
            residual = float(history[-1]["interference_dbm"]-frozen_mean)
            threshold = max(self.settings.surprise_min_db, self.settings.surprise_sigma*frozen_std)
            exceeded = bool(forecast["gp_supported"] and abs(residual) >= threshold)
            surprise = dict(issued_s=issued, residual_db=residual, threshold_db=threshold,
                            supported=forecast["gp_supported"], exceeded=exceeded)
            if exceeded:
                reasons.append("gp_frozen_new_point_surprise")
        if reasons:
            next_state.update(active=bool(high), last_alert_score_dbm=score,
                              last_alert_t=now, alert_count=self.state["alert_count"]+1)
        next_state.update(last_sample_t=now, last_history_sha256=history_sha)
        self.state = next_state
        return dict(event=bool(reasons), new_sample=True, duplicate_sample=False, t=now,
            reasons=reasons, history_sha256=history_sha, score_dbm=score, current_ucb_dbm=current_ucb,
            high=bool(high), supported_receivers=int(supported.sum()),
            weak_prior_receivers=int((supported & ~risk_supported).sum()), unknown_receivers=int((~supported).sum()),
            receiver_count=len(points), horizon_s=float(offsets[-1]), surprise=surprise,
            gp_receivers=[dict(xy=point.tolist(), tau=float(tau), mean_dbm=float(mu), std_db=float(sd),
                               source_code=int(code), risk_mean_eligible=bool(eligible))
                for point,tau,mu,sd,code,eligible in zip(points,offsets,mean,std,codes,risk_supported)],
            state=deepcopy(self.state), settings=asdict(self.settings),
            trigger_kind="public GP evidence; no periodic replan or inquiry count cutoff")
