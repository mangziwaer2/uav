"""Causal historical survey snapshots for display, never current-risk support.

Each cell retains its latest supported estimate and estimation time. Estimates
remain estimates: neither age nor storage confers a current safety guarantee.
"""
import math
import numpy as np


class HistoricalSurvey:
    def __init__(self, size):
        self.dbm = np.full(size, np.nan)
        self.std_db = np.full(size, np.nan)
        self.estimated_at_s = np.full(size, np.nan)
        self.ever_supported = np.zeros(size, dtype=bool)
        self.now = None

    def update(self, now, dbm, std_db, supported):
        if not math.isfinite(now) or now < 0 or (self.now is not None and now < self.now):
            raise ValueError('historical survey requires chronological finite snapshots')
        values, errors = np.asarray(dbm, float), np.asarray(std_db, float)
        mask = np.asarray(supported, bool)
        if any(a.shape != self.dbm.shape for a in (values, errors, mask)):
            raise ValueError('survey grid shape changed')
        if not np.isfinite(values[mask]).all() or not np.isfinite(errors[mask]).all() or (errors[mask] < 0).any():
            raise ValueError('supported estimates must be finite with nonnegative uncertainty')
        self.dbm[mask] = values[mask]
        self.std_db[mask] = errors[mask]
        self.estimated_at_s[mask] = now
        self.ever_supported |= mask
        self.now = now

    def snapshot(self):
        return dict(dbm=self.dbm.copy(), std_db=self.std_db.copy(),
                    estimated_at_s=self.estimated_at_s.copy(),
                    ever_supported=self.ever_supported.copy())


def historical_snapshot(frames, index):
    """Only consume the requested prefix, including when later frames exist."""
    if not 0 <= index < len(frames):
        raise IndexError('historical snapshot frame index outside record')
    memory = HistoricalSurvey(len(frames[0]['gp']['dbm']))
    for frame in frames[:index + 1]:
        gp = frame['gp']
        memory.update(frame['t'], gp['dbm'], gp['std'], gp['support'])
    return memory.snapshot()
