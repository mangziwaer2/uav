import numpy as np
import pytest
from scipy.special import ndtr

from src.uav_em.contour_bank import Bank
from src.uav_em.cooperative import Trajectory
from src.uav_em.fork_course import layout
from src.uav_em.gp_review import predict_window, score, site_grids
from src.uav_em.point_belief import Belief, HYPOTHESES


def test_probability_and_trigger():
    m = Trajectory(layout('A')['initial'],5.,3.,0.,0.)
    pts = [dict(t=t,received=t,xy=m.state(t)[0],dbm=-90.+t) for t in range(9)]
    row = predict_window(pts,8.,m)
    b = Belief(pts,8.)
    old = b.warning(m)
    assert old['alert']==row['alerts']['current']
    assert old['xy_t']==row['q'][row['peak']]
    assert old['outage_probability']==pytest.approx(row['p70'][row['peak']])
    probs = row['p76']
    assert sum(row['weights'])==pytest.approx(1.)
    np.testing.assert_allclose(probs['adaptive'],
                               b.w@np.array([probs[key] for key in HYPOTHESES]))
    np.testing.assert_allclose(row['p70'],
                               b.w@ndtr((np.array(row['means'])+70)/np.array(row['sd'])))
    assert np.all(np.array(probs['adaptive'])>=np.array(row['p70']))
    with pytest.raises(ValueError):
        predict_window(pts,7.,m)


def test_forecast_excludes_current_but_alert_includes_it():
    rows = [dict(now=5.,alerts={'current':True},p76={'adaptive':[.01,.2,.5]},
                 truth=[-75.,-80.,-80.])]
    result = score(rows)
    assert result['alerts']['current']['tp']==1
    assert result['future_points']==2
    assert result['brier']['adaptive']==pytest.approx((.2**2+.5**2)/2.)


def test_location_priors_are_estimation_only():
    public = layout('A')
    grids = site_grids(public)
    points = [dict(t=0,received=0,xy=[10.,50.],dbm=-86.)]
    banks = {key:Bank(dict(walls=value),points,0.) for key,value in grids.items()}
    assert public==layout('A')
    assert len(banks['uniform'].sites)==len(banks['buildings'].sites)==54
    x,y = banks['uniform'].sites.T
    np.testing.assert_allclose(np.unique(x),(np.arange(9)+.5)*120/9)
    np.testing.assert_allclose(np.unique(y),(np.arange(6)+.5)*100/6)
    np.testing.assert_allclose(banks['mixed'].sites,
                               np.vstack([banks[k].sites for k in ('buildings','uniform')]))
