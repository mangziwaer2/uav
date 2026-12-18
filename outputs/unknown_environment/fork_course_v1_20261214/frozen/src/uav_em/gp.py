"""Causal fixed-prior GP; support never implies safety."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from .point_gp import space_time_kernel,training_points,validate_points
PRIOR_DBM = -90.0
MIN_REDUCTION = 0.10

class FixedPriorPosterior:
    """One frozen causal posterior. Distant receivers revert to a fixed prior."""

    def __init__(self, history, geometry, now, settings, *, exact_segment=False):
        points = (validate_points(history, geometry, now) if exact_segment else
                  training_points(history, geometry, now, settings))
        self.now, self.settings = now, settings
        self.xy = np.array([point["position_m"] for point in points], float).reshape(-1, 2)
        self.times = np.array([point["time_seconds"] for point in points], float)
        self.prior_variance = settings.unknown_error_db ** 2
        if points:
            gram = space_time_kernel(self.xy, self.times, self.xy, self.times, settings)
            gram.flat[::len(gram) + 1] += settings.measured_error_db ** 2
            self._factor = cho_factor(gram, lower=True)
            values = np.array([point["interference_dbm"] for point in points])
            self._weights = cho_solve(self._factor, values - PRIOR_DBM)

    def predict(self, positions, times):
        points, clocks = np.asarray(positions, float), np.asarray(times, float)
        if (points.ndim != 2 or points.shape[1] != 2 or clocks.shape != (len(points),)
                or not np.isfinite(points).all() or not np.isfinite(clocks).all() or (clocks < self.now).any()):
            raise ValueError("finite current/future XY and times required")
        mean = np.full(len(points), PRIOR_DBM)
        reduction = np.zeros(len(points))
        source = np.full(len(points), 2, dtype=np.uint8)
        if len(self.xy) and len(points):
            covariance = space_time_kernel(self.xy, self.times, points, clocks, self.settings)
            mean += covariance.T @ self._weights
            whitened = solve_triangular(self._factor[0], covariance, lower=True)
            reduction = np.clip(np.sum(whitened ** 2, axis=0) / self.prior_variance, 0, 1)
            distance = np.linalg.norm(self.xy[:, None, :] - points[None, :, :], axis=-1)
            age = clocks[None, :] - self.times[:, None]
            near = ((distance <= self.settings.support_radius_m)
                    & (age <= self.settings.max_age_seconds)).any(axis=0)
            supported = reduction >= MIN_REDUCTION
            source[supported] = 1
            source[supported & near] = 0
        return mean, np.sqrt((1 - reduction) * self.prior_variance), source

    def covariance(self, first_xy, first_t, second_xy=None, second_t=None):
        """Conditional latent covariance, including hypothetical sampling sites.

        This is a model query, never a new measurement or support upgrade.
        Unlike predict, historical query times are allowed for delayed packets.
        """
        a, ta = np.asarray(first_xy, float), np.asarray(first_t, float)
        b = a if second_xy is None else np.asarray(second_xy, float)
        tb = ta if second_t is None else np.asarray(second_t, float)
        for xy, clocks in ((a, ta), (b, tb)):
            if (xy.shape != (len(clocks), 2) or clocks.ndim != 1
                    or not np.isfinite(xy).all() or not np.isfinite(clocks).all() or (clocks < 0).any()):
                raise ValueError('finite nonnegative space-time covariance queries required')
        value = space_time_kernel(a, ta, b, tb, self.settings)
        if len(self.xy):
            ka = space_time_kernel(self.xy, self.times, a, ta, self.settings)
            kb = space_time_kernel(self.xy, self.times, b, tb, self.settings)
            value -= ka.T @ cho_solve(self._factor, kb)
        return value
