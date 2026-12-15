"""Explicit fixed-service-link SINR model, separate from interference inference.

All powers refer to the same receiver bandwidth. Interference excludes the
receiver noise term below. Measurement noise in dB is a different quantity.
"""
from dataclasses import dataclass
import numpy as np
from .power import PowerReference,_finite,_array,_result,interference_limit_from_link_budget


@dataclass(frozen=True)
class SINRLink:
    desired_signal_dbm: float
    receiver_noise_dbm: float
    minimum_sinr_db: float = 0.0

    def __post_init__(self):
        for name in ('desired_signal_dbm','receiver_noise_dbm','minimum_sinr_db'):
            _finite(getattr(self,name),name)
        self.interference_limit_dbm  # Check even the zero-interference budget.

    @property
    def interference_limit_dbm(self):
        return interference_limit_from_link_budget(self.desired_signal_dbm,self.minimum_sinr_db,
                                                  self.receiver_noise_dbm)

    @property
    def reference(self):
        return PowerReference(self.interference_limit_dbm)

    def sinr_db(self,interference_dbm):
        interference=_array(interference_dbm,'interference_dbm')
        factor=np.log(10.)/10.
        denominator_dbm=np.logaddexp(interference*factor,self.receiver_noise_dbm*factor)/factor
        return _result(self.desired_signal_dbm-denominator_dbm)

    def sinr_from_margin(self,interference_margin_db):
        return self.sinr_db(self.reference.to_dbm(interference_margin_db))

    def margin_to_required_sinr_db(self,interference_dbm):
        return self.sinr_db(interference_dbm)-self.minimum_sinr_db

    def outage(self,interference_dbm):
        result=np.asarray(self.sinr_db(interference_dbm))<self.minimum_sinr_db
        return bool(result) if result.ndim==0 else result

    def public_contract(self):
        return dict(quantity='SINR_dB',minimum_sinr_db=self.minimum_sinr_db,
                    outage_rule='SINR_dB < minimum_sinr_db',higher_is_better=True,
                    denominator='linear interference power + receiver noise power',
                    service_link_assumption='fixed desired receive power and receiver noise, same bandwidth',
                    interference_representation=self.reference.public_contract())


def reference_link():
    """P12 engineering reference: preserve the old -70/-80 numerical scales.

    0 dB is a literature example, not a calibrated receiver specification.
    The chosen fixed signal/noise values are explicit simulation assumptions.
    """
    noise_dbm=-100.
    # Nearest representation whose inverse link-budget conversion is exactly
    # -70.0 in float64; avoids tie-breaking drift in coordinate-only regression.
    desired_dbm=-69.99565922520681
    return SINRLink(desired_dbm,noise_dbm,0.)
