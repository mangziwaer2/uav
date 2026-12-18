"""Dense route graph with explicit path-dependent edge times.

Subdivision preserves the validated catalog and cannot invent cross-route
connections. It is a representation experiment, not additional search coverage.
"""
import math
import numpy as np


def dense(graph, aliases, spacing_m=5.):
    if not math.isfinite(spacing_m) or spacing_m<=0:raise ValueError('positive finite graph spacing')
    nodes=[];lookup={};paths=[]
    def vertex(xy):
        key=tuple(round(float(v),7) for v in xy)
        if key not in lookup:
            lookup[key]=f'V{len(nodes)}';nodes.append([lookup[key],*map(float,xy)])
        return lookup[key]
    for path in graph['paths']:
        sequence=[];times=[];elapsed=0.
        for a,b in zip(path['xy'],path['xy'][1:]):
            length=math.dist(a,b);count=max(1,math.ceil(length/spacing_m))
            if not sequence:sequence.append(vertex(a));times.append(elapsed)
            for j in range(1,count+1):
                p=np.asarray(a)+(np.asarray(b)-a)*j/count
                sequence.append(vertex(p));times.append(elapsed+length*j/count/5.)
            elapsed+=length/5.
        paths.append(dict(route_id=aliases[path['id']],node_ids=sequence,arrival_offsets_s=[round(t,4) for t in times]))
    return dict(spacing_m=spacing_m,node_columns=['id','x_m','y_m'],nodes=nodes,
        paths=paths,edges='each consecutive node pair in each path; arrival_offsets_s indexes its nodes',
        semantics='subdivides validated full paths; edge times depend on route prefix; recombination is not validated; no new corridors')
