"""Two public street layouts. Matched private radio conditions per layout."""
from dataclasses import replace
import numpy as np

from .environment import Geometry
from .mission import settings
from .radio_world import response_specification

START, GOAL = [10.,50.], [110.,50.]
CASES = tuple(f'{i}_{s}' for i in 'AB' for s in ('front','other','quiet'))


def layout(label):
    if label == 'A':
        center = [57.,39.,75.,58.]
        walls = [[23.,32.,30.,53.], center, [52.,72.,80.,86.],
                 [48.,16.,76.,26.], [88.,67.,99.,78.], [12.,72.,30.,82.]]
        initial = [START,[21.,55.],[55.,60.],[77.,60.],GOAL]
    elif label == 'B':
        center = [62.,41.,78.,60.]
        walls = [[25.,46.,33.,65.], center, [50.,12.,81.,27.],
                 [56.,73.,82.,89.],[90.,21.,99.,34.],[9.,13.,29.,25.]]
        initial = [START,[23.,44.],[60.,39.],[80.,39.],GOAL]
    else:
        raise ValueError(label)
    return dict(walls=walls,center=center,initial=initial)


def geometry(public):
    config, craft, _ = settings()
    buildings=tuple(dict(id=f'B{i}',height_m=40.,
        footprint_m=[[a,b],[c,b],[c,d],[a,d]]) for i,(a,b,c,d) in enumerate(public['walls']))
    return Geometry(replace(config,buildings=buildings),craft.clearance_m,
                    craft.altitude_m,craft.vertical_clearance_m)


def create_case(name):
    if name not in CASES:
        raise ValueError(name)
    label, condition = name.split('_')
    public = layout(label)
    # Preserve the previous free-space law, correlated shadow and 1 Hz noise.
    spec = response_specification('fork_'+name, 20261215 if label=='A' else 20261216)
    a,b,c,d = public['center']
    above = (label=='A') != (condition=='other')
    site = [a+2.,d-1. if above else b+1.,28.]
    weak = condition=='quiet'
    spec['sources'][0].update(position_m=site, transmit_power_dbm=-27. if weak else -13.,
        power_amplitude_db=4.,period_s=40.,phase_rad=-.45)
    spec['sources'][1].update(position_m=[91.,71. if label=='A' else 31.,28.],
        transmit_power_dbm=-25. if weak else -20.,power_amplitude_db=3.,
        period_s=31.,phase_rad=1.2)
    spec['scenario_family']='matched_fork_course'
    return public,spec


def side(route, public):
    a,b,c,d=public['center']
    x=(a+c)/2
    for p,q in zip(route,route[1:]):
        if p[0]<=x<=q[0] and q[0]>p[0]:
            y=p[1]+(q[1]-p[1])*(x-p[0])/(q[0]-p[0])
            if b<=y<=d:
                raise ValueError('inside central block')
            return 'north' if y>d else 'south'
    return 'past'
