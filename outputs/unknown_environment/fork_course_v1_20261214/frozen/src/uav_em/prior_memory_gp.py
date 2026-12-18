"""Persistent initial spectrum and a causal GP over point-measured residuals."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from .point_gp import validate_points


class SpectrumPrior:
    def __init__(self, values, *, spacing=4.):
        values = np.array(values, dtype=float, copy=True)
        if values.shape != (26, 31) or not np.isfinite(values).all():
            raise ValueError('finite 26x31 initial spectrum required')
        values.flags.writeable = False
        self.values = values
        self.spacing = spacing
        self._interpolate = RegularGridInterpolator((np.arange(26) * spacing, np.arange(31) * spacing), values)

    def mean(self, xy):
        return self._interpolate(np.asarray(xy, dtype=float)[:, ::-1])


class PriorMemoryGP:
    """Initial-map mean + spatial memory + anchored time-varying residual.

    Every observation remains in the fit. Persistent covariance retains spatial
    correction, while the dynamic covariance forgets transient correlation and
    increases future uncertainty. Source code 1 means prior/model support, not
    a recent measurement or a safety certificate.
    """
    def __init__(self, history, geometry, now, settings, prior=None):
        points = validate_points(history, geometry, now)
        self.now, self.settings, self.prior = now, settings, prior
        self.history = points
        self.xy = np.array([p['position_m'] for p in points], dtype=float).reshape(-1, 2)
        self.times = np.array([p['time_seconds'] for p in points], dtype=float)
        self.memory_variance = 1. if prior is not None else 81.
        self.dynamic_variance = 9. if prior is not None else 144.
        self._factor = None
        if points:
            gram = self.kernel(self.xy, self.times, self.xy, self.times)
            gram.flat[::len(gram) + 1] += settings.measured_error_db ** 2
            self._factor = cho_factor(gram, lower=True)
            residual = np.array([p['interference_dbm'] for p in points]) - self.prior_mean(self.xy)
            self._weights = cho_solve(self._factor, residual)

    def prior_mean(self, xy):
        return self.prior.mean(xy) if self.prior is not None else np.full(len(xy), -90.)

    def kernel(self, a, ta, b, tb):
        radius = np.sqrt(3.) * np.linalg.norm(np.asarray(a)[:, None] - np.asarray(b)[None, :], axis=-1) / self.settings.gp_length_scale_m
        space = (1 + radius) * np.exp(-radius)
        ta, tb = np.asarray(ta)[:, None], np.asarray(tb)[None, :]
        tau = self.settings.gp_time_scale_seconds
        temporal = np.exp(-np.abs(ta - tb) / tau)
        if self.prior is not None:
            temporal -= np.exp(-(ta + tb) / tau)
        return space * (self.memory_variance + self.dynamic_variance * temporal)

    def predict(self, positions, times):
        xy, clocks = np.asarray(positions, dtype=float), np.asarray(times, dtype=float)
        if (xy.shape != (len(clocks), 2) or not np.isfinite(xy).all()
                or not np.isfinite(clocks).all() or np.any(clocks < self.now)):
            raise ValueError('finite current/future points required')
        mean = self.prior_mean(xy)
        variance = np.full(len(xy), self.memory_variance + self.dynamic_variance)
        if self.prior is not None:
            variance -= self.dynamic_variance * np.exp(-2 * clocks / self.settings.gp_time_scale_seconds)
        reduction = np.zeros(len(xy))
        if self._factor is not None and len(xy):
            cross = self.kernel(self.xy, self.times, xy, clocks)
            mean += cross.T @ self._weights
            whitened = solve_triangular(self._factor[0], cross, lower=True)
            reduction = np.sum(whitened ** 2, axis=0)
        source = np.full(len(xy), 1 if self.prior is not None else 2, dtype=np.uint8)
        if len(self.xy):
            distance = np.linalg.norm(self.xy[:, None] - xy[None, :], axis=-1)
            age = clocks[None, :] - self.times[:, None]
            recent = ((distance <= self.settings.support_radius_m) & (age <= self.settings.max_age_seconds)).any(axis=0)
            supported = reduction >= .10 * variance
            source[supported] = 1
            source[supported & recent] = 0
        return mean, np.sqrt(np.maximum(0., variance - reduction)), source

    def covariance(self, first_xy, first_t, second_xy=None, second_t=None):
        a, ta = np.asarray(first_xy, float), np.asarray(first_t, float)
        b = a if second_xy is None else np.asarray(second_xy, float)
        tb = ta if second_t is None else np.asarray(second_t, float)
        if np.any(ta < 0) or np.any(tb < 0):
            raise ValueError('nonnegative times required')
        value = self.kernel(a, ta, b, tb)
        if self._factor is not None:
            value -= self.kernel(a, ta, self.xy, self.times) @ cho_solve(
                self._factor, self.kernel(self.xy, self.times, b, tb))
        return value

    def memory_snapshot(self, now=None):
        """Original measurements and current revisit estimates use distinct fields."""
        when = self.now if now is None else now
        if not len(self.xy):
            return []
        mean, std, codes = self.predict(self.xy, np.full(len(self.xy), when))
        return [dict(position_m=p['position_m'], observed_at_s=p['time_seconds'],
                     observed_dbm=p['interference_dbm'], age_s=when - p['time_seconds'],
                     estimated_now_dbm=float(m), current_std_db=float(s), source_code=int(c))
                for p, m, s, c in zip(self.history, mean, std, codes)]
