"""Lossless decision facts with compact causal world/graph representations."""
from copy import deepcopy
import json
from .action_interface import display_numbers
from .io import wire
import math


def compact(messages,*,residual_tables=False):
    result=deepcopy(messages);payload=json.loads(result[-1]['content']);public=payload['public']
    worlds=public.get('equivalent_worlds',[])
    if worlds and 'cells' in worlds[0] and 'columns' in worlds[0]:
        for w in worlds:
            columns=w['columns'];rows=[dict(zip(columns,r)) for r in w['cells']]
            w['cells']=[[int(round(r[k]/scale)) for k,scale in (('x0',3.75),('y0',3.125),('x1',3.75),('y1',3.125))]+[
                {'GP_supported':0,'mixed_model_assumption':1,'source_model_assumption':2}[r['support']],
                r['mean_margin_db'],r['risk_margin_db']] for r in rows]
            w.pop('columns')
        public['world_cell_columns']=['ix0','iy0','ix1','iy1','support_code_0_GP_1_mixed_2_assumed','mean_margin_db','risk_margin_db']
        public['world_cell_coordinate_scale_m']=[3.75,3.125]
        public['world_compaction']='All spatial cells and mean/risk retained. Cell IDs and redundant peak column omitted; worlds remain mutually exclusive.'
        public['world_semantics']=worlds[0].pop('semantics','conditional hypotheses, not measured truth')
        for w in worlds:w.pop('semantics',None)
        if worlds[0].get('forecast'):
            first=worlds[0]['forecast']
            public['forecast_contract']={k:first[k] for k in ('schema','motion_columns','settings','likelihood_uses','calibrated','source_identification_claimed')}
            for w in worlds:
                f=w.get('forecast')
                if f:
                    for k in public['forecast_contract']:f.pop(k,None)
    if residual_tables and 'candidates' in public and all('residuals' in c for c in public['candidates']):
        columns=['point_id','predicted_margin_db','measured_margin_db','predicted_minus_measured_db']
        for c in public['candidates']:
            c['residual_columns']=columns;c['residual_table']=[[r[k] for k in columns] for r in c.pop('residuals')]
    payload=display_numbers(payload)
    result[-1]['content']=wire(payload).decode()
    return result


def brief_worlds(messages):
    """Declared lossy spatial view; exact full-route integrals stay in rows.

    Four-by-four bins preserve linear area means and maximum cell risks. This
    reduces redundant LLM input, not the actual tool world or route catalog.
    """
    result=deepcopy(messages);payload=json.loads(result[-1]['content']);p=payload['public']
    if 'world_cell_coordinate_scale_m' in p:
        for w in p.get('equivalent_worlds',[]):
            rows=w.pop('cells',[]);bins=[]
            for iy in range(4):
                for ix in range(4):
                    total=power=known=0.;risk=-math.inf
                    for x0,y0,x1,y1,code,mean,upper in rows:
                        a=max(0.,min(x1,(ix+1)*8)-max(x0,ix*8))*max(0.,min(y1,(iy+1)*8)-max(y0,iy*8))
                        if a:
                            total+=a;power+=a*10**(mean/10);known+=a*(code==0);risk=max(risk,upper)
                    if total<=0:raise ValueError('conditional world brief has missing coverage')
                    bins.append([round(10*math.log10(power/total),3),risk,round(known/total,3)])
            w['region_rows_y_then_x']=bins
        p['world_region_columns']=['area_linear_mean_margin_db','max_cell_risk_margin_db','fully_GP_supported_area_fraction']
        p['world_region_grid']=dict(columns=4,rows=4,dx_m=30,dy_m=25,origin_m=[0,0])
        p['world_view_note']='LOSSY 4x4 spatial view; exact full world integrals remain in route rows; mixed cells are not counted as fully GP-supported; no truth input.'
        p.pop('world_cell_columns',None);p.pop('world_cell_coordinate_scale_m',None);p.pop('world_compaction',None)
    if 'branch_graph' in p:
        g=p.pop('branch_graph')
        p['route_graph_view']=dict(routes=[dict(route_id=r['id'],xy=r['xy']) for r in p['rows']],
            dense_nodes=len(g['nodes']),spacing_m=g['spacing_m'],
            semantics='Exact complete route polylines retained. Redundant dense subdivisions omitted in actor brief; edges/path times are prefix-dependent; arbitrary recombination unvalidated.')
    result[-1]['content']=wire(display_numbers(payload)).decode();return result
