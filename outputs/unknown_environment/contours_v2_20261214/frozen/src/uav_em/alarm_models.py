"""Causal diagnostics: local equivalent source and discounted GP evidence."""
import numpy as np
from scipy.special import softmax
from .point_belief import Belief, kernel


class Equivalent:
    """One effective radial footprint plus slope in dB. Not a transmitter location."""
    def __init__(self, points):
        last = points[-1]
        self.t = last['t']
        self.centre = np.array(last['xy'])
        self.dx, self.dy, self.width, self.slope = np.meshgrid(
            np.arange(-24.,25.,6.), np.arange(-24.,25.,6.), [4.,10.,20.], [-.4,0.,.4], indexing='ij')
        self.dx,self.dy,self.width,self.slope = [a.ravel() for a in
            (self.dx,self.dy,self.width,self.slope)]
        samples = np.array([self.offset(p['xy'],p['t']) for p in points])
        residual = np.array([p['dbm'] for p in points])[:,None]-samples
        weights = np.exp([(p['t']-self.t)/8. for p in points])
        self.height = weights @ residual / weights.sum()
        err = weights @ ((residual-self.height)**2)
        self.weights = softmax(-err/(2*2.**2))

    def offset(self, xy, t):
        x,y = np.array(xy)-self.centre
        return self.slope*(t-self.t) - 10*np.log10(1.+((x-self.dx)**2+(y-self.dy)**2)/self.width**2)

    def predict(self, xy, t):
        return float(self.weights @ (self.height + self.offset(xy,t)))

    def summary(self):
        def marginal(v):
            return [round(float(self.weights[v==x].sum()),3) for x in sorted(set(v))]
        return dict(width_4_10_20=marginal(self.width), slope_negative_flat_positive=marginal(self.slope),
                    side_below_equal_above=marginal(np.sign(self.dy)))


class Discounted(Belief):
    """Preserve every observation. Discount only past log predictive scores."""
    def __init__(self, points, now):
        super().__init__(points,now)
        z = np.array([p['dbm']+85. for p in points])
        scores = []
        for _,factor,_ in self.components:
            innovation = np.linalg.solve(factor,z)
            increments = -.5*innovation**2 - np.log(np.diag(factor))
            scores.append(np.exp((self.x[:,2]-now)/8.) @ increments)
        self.w = softmax(scores)


def forecasts(points):
    """Read-only, at realized locations. No under-test value used to fit."""
    rows = []
    for i,p in enumerate(points[:-1]):
        history = points[:i+1]
        mixture = Belief(history,p['t'])
        shifted = Discounted(history,p['t'])
        local = Equivalent(history)
        for horizon in (1,3,6):
            if i+horizon >= len(points):
                continue
            end = points[i+horizon]
            q = np.array([[*end['xy'],end['t']]])
            _,_,alpha = mixture.components[3]  # fixed wide, slow
            pred = dict(single=float(-85.+(alpha @ kernel(mixture.x,q,(24.,24.,22.)))[0]),
                        mixture=float(mixture.predict(q)[0][0]),
                        discounted=float(shifted.predict(q)[0][0]),
                        equivalent=local.predict(end['xy'],end['t']))
            rows.append(dict(issued=p['t'], horizon=horizon, target=end['dbm'], prediction=pred))
    return rows
