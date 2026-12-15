"""Relative reference invariance and explicit unknown handling; literal data only."""
import math
import numpy as np
import pytest
from src.uav_em.power import (PowerReference,MarginGP,canonical_genomes,margin_genomes,
    predict_source_margin,interference_limit_from_link_budget)
from src.uav_em.mission import geometry,settings


def history(reference,shift=0.):
    return [dict(position_m=[10.+3*i,35.],time_seconds=float(i),
                 interference_margin_db=reference.to_margin(-96.+2*i+shift)) for i in range(5)]


def test_joint_physical_power_and_threshold_shift_preserves_GP_source_and_cost():
    first=PowerReference(-70.);second=PowerReference(-45.)
    h1=history(first);h2=history(second,25.)
    assert h1==h2
    a=MarginGP(h1,geometry(),4.,settings()[2],first)
    b=MarginGP(h2,geometry(),4.,settings()[2],second)
    xy=np.array([[22.,35.],[110.,90.]])
    ma,sa,ca=a.predict(xy,np.array([4.,8.]));mb,sb,cb=b.predict(xy,np.array([4.,8.]))
    assert np.allclose(ma,mb,equal_nan=True) and np.allclose(sa,sb) and np.array_equal(ca,cb)
    assert np.isnan(ma[1]) and ca[1]==2
    genome=[35,40,7,5,0,-4,80,55,5,4,0,-2]
    assert np.allclose(predict_source_margin(genome,xy,first),predict_source_margin(genome,xy,second))
    assert first.exposure_power([-10.,-3.,0.])==pytest.approx(second.exposure_power([-10.,-3.,0.]))
    assert np.allclose(margin_genomes(canonical_genomes(genome,first),first),genome)


def test_changing_only_receiver_limit_changes_margin_and_risk():
    a=PowerReference(-70.);b=PowerReference(-75.)
    assert a.to_margin(-72.)==-2. and b.to_margin(-72.)==3.
    assert not a.outage(a.to_margin(-72.)) and b.outage(b.to_margin(-72.))
    assert a.outage(0.) is False and a.outage(.0001) is True


def test_zero_relative_boundary_has_no_invented_absolute_default():
    r=PowerReference()
    assert r.public_contract()['outage_boundary_db']==0.
    with pytest.raises(ValueError,match='calibrated'):
        r.to_margin(-70.)
    assert r.exposure_power([-10.,0.])==pytest.approx([1.,10.])
    assert not any('dbm' in k.lower() for k in r.public_contract())


def test_unsupported_GP_is_never_zero_filled_or_exponentiated():
    r=PowerReference()
    with pytest.raises(ValueError,match='unknown'):
        r.supported_exposure([-10.,np.nan],[1.,1.],[0,2])
    assert r.supported_exposure([-10.,0.],[2.,1.],[0,1])==pytest.approx(12.)
    with pytest.raises(ValueError):r.to_canonical([True])
    with pytest.raises(ValueError):r.exposure_power([float('inf')])


def test_link_budget_subtracts_noise_in_linear_power_and_checks_feasibility():
    assert interference_limit_from_link_budget(-70.,0.)==-70.
    limit=interference_limit_from_link_budget(-70.,0.,-100.)
    assert limit==pytest.approx(-70.00434511774018)
    assert 10**(-70/10)/(10**(limit/10)+10**(-100/10))==pytest.approx(1.)
    with pytest.raises(ValueError,match='without interference'):
        interference_limit_from_link_budget(-70.,3.,-72.)
    with pytest.raises(ValueError):PowerReference(loss_threshold_dbm=float('nan'))
