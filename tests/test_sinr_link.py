import numpy as np
import pytest
from src.uav_em.link import SINRLink,reference_link


def test_sinr_uses_linear_interference_plus_receiver_noise():
    link=SINRLink(-70.,-100.,0.)
    assert link.sinr_db(-70.)==pytest.approx(-.004340774793184)
    assert link.interference_limit_dbm==pytest.approx(-70.00434511774018)
    assert link.sinr_db(link.interference_limit_dbm)==pytest.approx(0.,abs=1e-12)
    assert link.outage(link.interference_limit_dbm+1.)
    assert not link.outage(link.interference_limit_dbm-1.)
    # Adding dBm values would produce a different, physically invalid answer.
    assert link.sinr_db(-100.)==pytest.approx(26.989700043360187)


def test_shared_power_shift_preserves_SINR_and_reference_case_preserves_I_scale():
    a=reference_link();b=SINRLink(a.desired_signal_dbm+25.,a.receiver_noise_dbm+25.,0.)
    assert a.interference_limit_dbm==pytest.approx(-70.,abs=1e-12)
    assert a.sinr_db(np.array([-95.,-75.,-65.]))==pytest.approx(b.sinr_db(np.array([-70.,-50.,-40.])))
    assert a.sinr_from_margin([-25.,-5.,5.])==pytest.approx(a.sinr_db([-95.,-75.,-65.]))
    assert a.reference.to_canonical(a.reference.to_margin(-82.))==pytest.approx(-82.,abs=1e-12)


def test_link_budget_fails_when_noise_alone_violates_required_SINR():
    with pytest.raises(ValueError):SINRLink(-70.,-72.,5.)
