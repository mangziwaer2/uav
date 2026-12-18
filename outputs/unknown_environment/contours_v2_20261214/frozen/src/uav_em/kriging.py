"""Ordinary space-time kriging: estimate a constant mean from causal samples.

Simple kriging with the same fixed mean/kernel/noise is already FixedPriorPosterior.
This module changes the unknown-mean assumption, not the covariance or sensors.
"""
import numpy as np
from scipy.linalg import cho_solve

from .gp import FixedPriorPosterior, PRIOR_DBM
from .point_gp import space_time_kernel


class OrdinaryKriging(FixedPriorPosterior):
    def __init__(self, history, geometry, now, settings, *, exact_segment=False):
        super().__init__(history, geometry, now, settings, exact_segment=exact_segment)
        self.mean_dbm = PRIOR_DBM
        if len(self.xy):
            self._ones_solved = cho_solve(self._factor, np.ones(len(self.xy)))
            self._mean_precision = float(self._ones_solved.sum())
            if not np.isfinite(self._mean_precision) or self._mean_precision <= 0:
                raise ValueError('ordinary-kriging constant mean is not identifiable')
            # Existing fixed-mean weights give K^-1(y-m0).
            self.mean_dbm += float(self._weights.sum()) / self._mean_precision

    def _drift(self, xy, times):
        cross = space_time_kernel(self.xy, self.times, xy, times, self.settings)
        return 1. - cross.T @ self._ones_solved

    def predict(self, positions, times):
        mean, sd, codes = super().predict(positions, times)
        if len(self.xy):
            drift = self._drift(np.asarray(positions, float), np.asarray(times, float))
            mean += drift * (self.mean_dbm - PRIOR_DBM)
            sd = np.sqrt(sd**2 + drift**2 / self._mean_precision)
        # The drift model must never turn an unsupported extrapolation into support.
        return mean, sd, codes

    def covariance(self, first_xy, first_t, second_xy=None, second_t=None):
        value = super().covariance(first_xy, first_t, second_xy, second_t)
        if len(self.xy):
            a, ta = np.asarray(first_xy, float), np.asarray(first_t, float)
            b = a if second_xy is None else np.asarray(second_xy, float)
            tb = ta if second_t is None else np.asarray(second_t, float)
            value += np.outer(self._drift(a, ta), self._drift(b, tb)) / self._mean_precision
        return value


def fit_ordinary(history, now):
    from .mission import geometry, settings
    return OrdinaryKriging(history, geometry(), now, settings()[2], exact_segment=True)
