"""Interference relative to a configurable receiver outage limit.

Margin is in dB, absolute power in dBm. No physical dBm limit is invented.
The canonical frame is solely an adapter to frozen P11 numerical tools.
"""
from dataclasses import dataclass
import math
import numpy as np

CANONICAL_LOSS_DBM = -70.0


def _finite(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _array(value, name):
    original = np.asarray(value)
    if original.dtype.kind not in "iuf" or not np.isfinite(original).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return original.astype(float)


def _result(value):
    return float(value) if np.ndim(value) == 0 else value


@dataclass(frozen=True)
class PowerReference:
    loss_threshold_dbm: float | None = None
    # This preserves the old T/I weighting in the canonical numerical frame.
    exposure_reference_margin_db: float = -10.0

    def __post_init__(self):
        if self.loss_threshold_dbm is not None:
            _finite(self.loss_threshold_dbm, "loss_threshold_dbm")
        _finite(self.exposure_reference_margin_db, "exposure_reference_margin_db")
        if self.exposure_reference_margin_db > 0:
            raise ValueError("exposure reference must be at or below the outage boundary")

    def to_margin(self, absolute_dbm):
        if self.loss_threshold_dbm is None:
            raise ValueError("absolute dBm conversion requires a calibrated loss_threshold_dbm")
        return _result(_array(absolute_dbm, "absolute_dbm") - self.loss_threshold_dbm)

    def to_dbm(self, margin_db):
        if self.loss_threshold_dbm is None:
            raise ValueError("absolute dBm conversion requires a calibrated loss_threshold_dbm")
        return _result(_array(margin_db, "margin_db") + self.loss_threshold_dbm)

    def to_canonical(self, margin_db):
        return _result(_array(margin_db, "margin_db") + CANONICAL_LOSS_DBM)

    def from_canonical(self, canonical_dbm):
        return _result(_array(canonical_dbm, "canonical_dbm") - CANONICAL_LOSS_DBM)

    def outage(self, margin_db):
        # User requested strictly above the limit. Equality is the boundary.
        result = _array(margin_db, "margin_db") > 0.0
        return bool(result) if result.ndim == 0 else result

    def exposure_power(self, margin_db):
        values = _array(margin_db, "margin_db")
        with np.errstate(over="raise", invalid="raise"):
            try:
                result = np.power(10.0, (values-self.exposure_reference_margin_db)/10.0)
            except FloatingPointError as exc:
                raise ValueError("relative exposure power overflow") from exc
        return _result(result)

    def supported_exposure(self, margin_db, weights_s, support_codes):
        # Unsupported entries may be NaN; never evaluate/exponentiate them.
        values = np.asarray(margin_db, float)
        weights = _array(weights_s, "weights_s")
        codes = np.asarray(support_codes)
        if values.shape != weights.shape or codes.shape != values.shape or values.ndim != 1:
            raise ValueError("power, weights and support must be equal-length vectors")
        if np.any(weights < 0) or codes.dtype.kind not in "iu" or np.any((codes < 0) | (codes > 2)):
            raise ValueError("nonnegative weights and explicit support codes 0/1/2 required")
        if np.any(codes >= 2):
            raise ValueError("unknown interference cannot enter a priced GP window")
        return float(weights @ self.exposure_power(values))

    def public_contract(self):
        # Calibration and the canonical compatibility anchor are not actor inputs.
        return dict(quantity="interference_margin_db", unit="dB", outage_boundary_db=0.0,
                    outage_rule="margin_db > 0", smaller_is_better=True,
                    exposure_reference_margin_db=self.exposure_reference_margin_db,
                    unknown_is_safe=False)


def interference_limit_from_link_budget(desired_signal_dbm, required_sinr_db=0.0, noise_dbm=None):
    """I_max = S/gamma - N in linear power; constant S is a link assumption.

    With noise_dbm=None this is explicitly the interference-limited SIR model.
    0 dB is an example SIR target used by SNARM, not a receiver standard.
    """
    signal = _finite(desired_signal_dbm, "desired_signal_dbm")
    target = _finite(required_sinr_db, "required_sinr_db")
    total_limit_dbm = signal-target
    _finite(total_limit_dbm, "link budget result")
    if noise_dbm is None:
        return total_limit_dbm
    noise = _finite(noise_dbm, "noise_dbm")
    if noise >= total_limit_dbm:
        raise ValueError("link budget cannot meet the SINR target even without interference")
    # Stable subtraction avoids subtracting two tiny powers in mW.
    noise_fraction = 10.0 ** ((noise-total_limit_dbm)/10.0)
    return total_limit_dbm+10.0*math.log10(1.0-noise_fraction)


def canonical_history(history, reference):
    result = []
    last = -math.inf
    for p in history:
        if set(p) != {"position_m", "time_seconds", "interference_margin_db"}:
            raise ValueError("relative observations require position/time/interference_margin_db only")
        xy = _array(p["position_m"], "position_m")
        t = _finite(p["time_seconds"], "time_seconds")
        if xy.shape != (2,) or t < 0 or t < last:
            raise ValueError("causal ordered XY observations required")
        last = t
        result.append(dict(position_m=xy.tolist(), time_seconds=t,
                           interference_dbm=reference.to_canonical(p["interference_margin_db"])))
    return result


class MarginGP:
    """Frozen causal GP with public relative outputs and unchanged support codes."""
    def __init__(self, history, geometry, now, settings, reference=PowerReference()):
        from .gp import FixedPriorPosterior
        self.reference = reference
        self._canonical = FixedPriorPosterior(canonical_history(history, reference), geometry,
                                               now, settings, exact_segment=True)
        self.now = now

    def predict(self, positions, times):
        mu, sd, codes = self._canonical.predict(positions, times)
        margin = self.reference.from_canonical(mu)
        return np.where(codes < 2, margin, np.nan), sd, codes


def canonical_genomes(margin_genomes, reference):
    rows = _array(margin_genomes, "source genomes").copy()
    if rows.shape[-1:] != (12,):
        raise ValueError("two six-parameter components required")
    rows[..., [5, 11]] = reference.to_canonical(rows[..., [5, 11]])
    return rows


def margin_genomes(canonical, reference):
    rows = _array(canonical, "canonical genomes").copy()
    if rows.shape[-1:] != (12,):
        raise ValueError("two six-parameter components required")
    rows[..., [5, 11]] = reference.from_canonical(rows[..., [5, 11]])
    return rows


def predict_source_margin(parameters, xy, reference=PowerReference()):
    from .source_kernel import predict
    return reference.from_canonical(predict(canonical_genomes(parameters, reference), xy))


def margin_world(canonical_world, reference=PowerReference()):
    """Export an adaptive world without absolute/canonical dBm actor fields."""
    scale = reference.exposure_power(reference.from_canonical(-80.0))
    leaves = []
    for c in canonical_world["leaves"]:
        row = {k: c[k] for k in ("bounds", "depth", "id", "support", "supported_fraction")}
        for old, new in (("mean_dbm", "mean_margin_db"), ("peak_dbm", "peak_margin_db"),
                         ("risk_dbm", "risk_margin_db"), ("supported_min_dbm", "supported_min_margin_db"),
                         ("supported_max_dbm", "supported_max_margin_db")):
            row[new] = None if c[old] is None else reference.from_canonical(c[old])
        for old in ("power_mean", "power_peak", "risk_power"):
            row[old] = float(c[old])*scale
        leaves.append(row)
    result = dict(format="relative.adaptive_world.v1", issued_s=canonical_world["issued_s"],
                parameters=margin_genomes(canonical_world["parameters"], reference).tolist(),
                parameter_power_unit="dB relative to outage limit", leaves=leaves,
                semantics=canonical_world["semantics"], unknown_is_safe=False,
                validation_points=canonical_world["validation_points"], power=reference.public_contract())
    if canonical_world.get('forecast'):
        from copy import deepcopy
        result['forecast']=deepcopy(canonical_world['forecast'])
    return result


def main(argv=None):
    import argparse
    import json
    parser=argparse.ArgumentParser(description="Inspect the relative power contract; no simulation or model calls.")
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--loss-threshold-dbm',type=float)
    group.add_argument('--desired-signal-dbm',type=float)
    parser.add_argument('--required-sinr-db',type=float,default=0.)
    parser.add_argument('--noise-dbm',type=float)
    args=parser.parse_args(argv)
    if args.desired_signal_dbm is None and (args.noise_dbm is not None or args.required_sinr_db!=0.):
        parser.error('noise/SINR derivation requires desired-signal-dbm')
    loss=args.loss_threshold_dbm
    if args.desired_signal_dbm is not None:
        loss=interference_limit_from_link_budget(args.desired_signal_dbm,args.required_sinr_db,args.noise_dbm)
    reference=PowerReference(loss)
    print(json.dumps(dict(absolute_loss_threshold_dbm=loss,
        calibration='explicit or link-budget-derived' if loss is not None else 'unset; relative simulation only',
        public_power_contract=reference.public_contract(),
        reference_SIR_example='SNARM uses 0 dB SIR; this is not a universal interference dBm threshold'),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
