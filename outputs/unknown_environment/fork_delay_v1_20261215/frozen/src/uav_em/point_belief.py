"""Causal model averaging over spatial footprints and time scales, in dBm."""
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import ndtr, softmax

# Scale hypotheses, not physical emitter parameters. Broad offset uncertainty.
HYPOTHESES = {
    f'{shape}-{name}': (a, b, tau)
    for shape, a, b in [('local', 10, 10), ('wide', 24, 24),
                        ('longX', 26, 10), ('longY', 10, 26)]
    for name, tau in [('fast', 5), ('slow', 22)]
}
K = np.log(10.) / 10.


def kernel(u, v, scales):
    a, b, tau = scales
    delta = u[:, None, :] - v[None, :, :]
    radius = np.sqrt(3.) * np.hypot(delta[:, :, 0] / a, delta[:, :, 1] / b)
    dt = delta[:, :, 2] / tau
    return (1 + radius) * np.exp(-radius) * (12. + 24. * np.exp(-.5 * dt**2))


class Belief:
    """Each component conditions on every observation received so far."""

    def __init__(self, points, now):
        if not points or any(p['t'] > p['received'] or p['received'] > now for p in points):
            raise ValueError('missing observation or noncausal receipt')
        self.x = np.array([[*p['xy'], p['t']] for p in points], float)
        self.now = now
        self.calls = 0
        residual = np.array([p['dbm'] for p in points]) + 85.
        self.components = []
        logits = []
        for scales in HYPOTHESES.values():
            factor = np.linalg.cholesky(kernel(self.x, self.x, scales) + np.eye(len(points)))
            weights = cho_solve((factor, True), residual)
            logits.append(-.5 * residual @ weights - np.log(np.diag(factor)).sum())
            self.components.append((scales, factor, weights))
        self.w = softmax(logits)

    def predict(self, q, joint=False):
        q = np.asarray(q, float).reshape(-1, 3)
        if np.any(q[:, 2] < self.now - 1e-8):
            raise ValueError('only current or later predictions')
        self.calls += len(q)
        means, variances, covariances = [], [], []
        for scales, factor, weights in self.components:
            cross = kernel(self.x, q, scales)
            projection = solve_triangular(factor, cross, lower=True)
            means.append(-85. + weights @ cross)
            variances.append(np.maximum(0., 36. - (projection**2).sum(axis=0)))
            if joint:
                covariances.append(kernel(q, q, scales) - projection.T @ projection)
        m, v = np.array(means), np.array(variances)
        mu = self.w @ m
        sd = np.sqrt(self.w @ (v + (m - mu)**2))
        # Expected linear exposure, integrating the log-normal tail within each model.
        exposure = self.w @ np.exp(K * (m + 80.) + .5 * K**2 * v)
        outage = self.w @ ndtr((m + 70.) / np.sqrt(np.maximum(v, 1e-10)))
        cov = None
        if joint:
            cov = sum(w * (c + np.outer(d, d))
                      for w, c, d in zip(self.w, covariances, m - mu))
        return mu, sd, exposure, outage, cov

    def warning(self, motion):
        times = np.arange(self.now, min(motion.end_s, self.now + 8.) + 1e-7, .5)
        q = np.array([[*motion.state(t)[0], t] for t in times])
        mu, sd, _, probability, _ = self.predict(q)
        supported = np.linalg.norm(q[:, :2] - q[0, :2], axis=1) <= 18.
        i = int(np.argmax(np.where(supported, mu + 1.282 * sd, -np.inf)))
        return dict(alert=bool(mu[i] + 1.282 * sd[i] >= -76.),
                    xy_t=q[i].tolist(), mean=float(mu[i]), sd=float(sd[i]),
                    outage_probability=float(probability[i]))

    def summary(self, xy):
        x, y = xy
        q = [[x, y, self.now], [x, y, self.now + 3]]
        for dx, dy in [(6, 0), (-6, 0), (0, 6), (0, -6)]:
            q.append([x + dx, y + dy, self.now])
        m, s, _, p, cov = self.predict(q, joint=True)
        return dict(hypotheses={k: round(float(w), 4) for k, w in zip(HYPOTHESES, self.w)},
                    same_place_delta_3s=round(float(m[1] - m[0]), 3),
                    delta_sd=round(float(np.sqrt(max(0, cov[0,0]+cov[1,1]-2*cov[0,1]))), 3),
                    local_xy_t_mean_sd_pout=np.round(np.c_[q, m, s, p], 3).tolist())


def information_fraction(belief, queries, contrast):
    """Variance fraction of a route contrast explained by prospective 1 Hz samples."""
    if not queries:
        return 0.
    cov = belief.predict(contrast + queries, joint=True)[-1]
    cross = cov[0, 2:] - cov[1, 2:]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    reduced = cross @ np.linalg.solve(cov[2:, 2:] + np.eye(len(queries)), cross)
    return float(np.clip(reduced / max(var, 1e-10), 0., 1.))
