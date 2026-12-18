"""Pinned author urban generator and an explicit time-varying risk extension."""
import ast
import sys
import types
from functools import lru_cache
from zipfile import ZipFile
import numpy as np
from .io import ROOT

AUTHOR_ZIP = ROOT/'downloads/radio_planning_papers/li_2026_supplement_s1.zip'
AUTHOR_FILES = ('src/planners/utils.py','src/planners/astar_3d.py',
                'src/data/grid_generator.py','src/data/interference_generator.py')


@lru_cache(maxsize=1)
def author_modules():
    """Execute unchanged author algorithms with one absolute import redirected."""
    prefix = '_uav_pinned_voxel_author'
    for name in (prefix,prefix+'.planners',prefix+'.data'):
        package = types.ModuleType(name)
        package.__path__ = []
        sys.modules[name] = package
    loaded = {}
    with ZipFile(AUTHOR_ZIP) as archive:
        for member in AUTHOR_FILES:
            text = archive.read(member).decode()
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom) and node.module == 'src.planners.astar_3d':
                    node.module = prefix+'.planners.astar_3d'
            relative = member[4:-3].replace('/','.')
            module = types.ModuleType(prefix+'.'+relative)
            module.__file__ = str(AUTHOR_ZIP)+'!'+member
            module.__package__ = module.__name__.rsplit('.',1)[0]
            sys.modules[module.__name__] = module
            exec(compile(ast.fix_missing_locations(tree),module.__file__,'exec'),module.__dict__)
            loaded[relative] = module
    return loaded


def risk_components(shape, rng, start, goal):
    """Reproduce the author's test generator draws and capture Gaussian metadata."""
    count = int(rng.integers(3,9))
    components = []
    for _ in range(count):
        center = np.array([int(rng.integers(0,size)) for size in shape],dtype=np.float32)
        radius = float(rng.uniform(max(2,min(shape)/10),max(3,min(shape)/3)))
        intensity = float(rng.uniform(.5,1.5))
        components.append(dict(center=center.tolist(),radius=radius,intensity=intensity,kind='base'))
    center = .5*(np.array(start,dtype=np.float32)+np.array(goal,dtype=np.float32))+rng.normal(0.,1.5,size=3)
    components.append(dict(center=center.tolist(),radius=max(2.,min(shape)/6.),intensity=1.75,kind='barrier'))
    return components


class DynamicRisk:
    """Global deterministic normalized planning-risk field, supplied to all planners."""
    def __init__(self,shape,components,schedules,scale=None):
        self.shape = tuple(shape)
        self.components = components
        self.schedules = schedules
        self.coordinates = np.indices(self.shape)
        self.scale = float(scale) if scale is not None else float(self.raw(0.).max())

    def parameters(self,time_s):
        result = []
        for component,schedule in zip(self.components,self.schedules):
            offset = np.asarray(schedule['displacement'])*np.sin(2*np.pi*time_s/schedule['motion_period_s'])
            center = np.clip(np.asarray(component['center'])+offset,0,np.asarray(self.shape)-1)
            amplitude = component['intensity']*(1+.55*np.sin(2*np.pi*time_s/schedule['amplitude_period_s']))
            result.append((center,float(component['radius']),float(amplitude)))
        return result

    def raw(self,time_s):
        field = np.zeros(self.shape,dtype=np.float32)
        for center,radius,amplitude in self.parameters(time_s):
            squared = sum((axis-center[i])**2 for i,axis in enumerate(self.coordinates))
            field += amplitude*np.exp(-squared/(2*radius**2))
        return field

    def field(self,time_s):
        return np.clip(self.raw(float(time_s))/self.scale,0.,1.).astype(np.float32)


def make_scene(shape=(96,96,24),city_seed=2026121011,risk_seed=2026121013,schedule_seed=2026121017):
    modules = author_modules()
    generator = modules['data.grid_generator']
    rng = np.random.default_rng(city_seed)
    occupancy = generator._generate_dense(tuple(shape),rng,'test',density_scale=2.)
    pair = generator._force_long_distance_pair(occupancy,rng)
    start,goal = pair if pair is not None else generator._sample_free_voxels(occupancy,rng)
    geometric = modules['planners.astar_3d'].astar_3d(occupancy,np.zeros(shape,dtype=np.float32),start,goal,beta=0.,connectivity=6)
    components = risk_components(shape,np.random.default_rng(risk_seed),start,goal)
    dynamic_rng = np.random.default_rng(schedule_seed)
    schedules = []
    for _ in components:
        schedules.append(dict(displacement=[float(dynamic_rng.uniform(-14,14)),
                                            float(dynamic_rng.uniform(-14,14)),0.],
                              motion_period_s=float(dynamic_rng.uniform(70,160)),
                              amplitude_period_s=float(dynamic_rng.uniform(70,160))))
    world = DynamicRisk(shape,components,schedules)
    reference = modules['data.interference_generator'].generate_interference_field(
        tuple(shape),np.random.default_rng(risk_seed),start=start,goal=goal,scenario='dense',split='test')
    discrepancy = float(np.max(np.abs(reference-world.field(0.))))
    if discrepancy>1e-6:
        raise AssertionError(f't=0 author field discrepancy: {discrepancy}')
    return occupancy,start,goal,world,geometric,discrepancy
