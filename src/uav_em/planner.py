"""Five genuine actor actions per sourced GP event, all in relative power units.

This is an injectable path_metrics API, not a scientific-run launcher. A new run
must freeze scenes, budgets, transport and the outage execution contract first.
"""
from copy import deepcopy
import json
import time
import numpy as np
from . import source_search as base
from .power import (PowerReference,MarginGP,canonical_history,canonical_genomes,margin_genomes)
from .source_control import RelativeSourceSearch,evolution_messages
from .decision import RelativeBranchEvent,decision_messages


class IncompleteRelativePlan(RuntimeError):
    def __init__(self,message,evidence):
        super().__init__(message)
        self.evidence=deepcopy(evidence)


def parse_initial_population(text,reference):
    try:
        value=json.loads(base.unwrap(text))
        if not isinstance(value,dict) or set(value)!={'population'} or not isinstance(value['population'],list):
            raise ValueError('return population list of relative twelve-parameter genomes')
        accepted=[];rejected=[]
        for i,row in enumerate(value['population']):
            try:
                canonical=canonical_genomes(row,reference)
                result=base.parse_initial(json.dumps(dict(population=[canonical.tolist()]),allow_nan=False))
                if not result['schema_valid']:
                    raise ValueError(result['error'])
                relative=margin_genomes(result['population'][0],reference).tolist()
                if relative not in accepted:
                    if len(accepted)<8:accepted.append(relative)
                    else:rejected.append(dict(index=i,reason='exceeds eight physical initial actor slots'))
            except (ValueError,TypeError) as exc:
                rejected.append(dict(index=i,reason=str(exc)))
        if not accepted:raise ValueError('no legal individual; correct the reported domain')
        return dict(schema_valid=True,population=accepted,rejected_individuals=rejected,original_reply_unchanged=True)
    except (ValueError,TypeError,KeyError) as exc:
        return dict(schema_valid=False,error=str(exc))


def plan_event(history,now,position,flown,incumbent,warning,actor,*,seed,
               reference=PowerReference(),source_enabled=True,warm_parameters=(),
               charge=lambda **amounts:None,graph_settings=None,deadline=None,link_alive=True,
               persist=lambda evidence:None):
    if not link_alive:
        raise ValueError('link loss terminates the mission before any model or path_metrics action')
    if not warning.get('event') or warning.get('t')!=now:
        raise ValueError('only a genuine current GP-warning event may invoke the planner')
    if not callable(actor):
        raise ValueError('LLM event requires an actual actor callback; no numeric substitute')
    from .mission import geometry,settings
    posterior=MarginGP(history,geometry(),now,settings()[2],reference)
    evidence=[]
    def tool(function,*args,**kwargs):
        try:
            return function(*args,**kwargs)
        except IncompleteRelativePlan:
            raise
        except Exception as exc:
            raise IncompleteRelativePlan('tool/resource failure; retain accepted and actually adopted actions',evidence) from exc
    def consult(phase,public,parser,messages):
        feedback=None
        while True:
            if deadline is not None and time.perf_counter()>deadline:
                raise IncompleteRelativePlan('event wall exhausted; retain original attempts',evidence)
            request=messages(public,feedback)
            reply=None
            try:
                if hasattr(actor,'prepare'):
                    request=actor.prepare(phase,deepcopy(request))
                reply=actor(phase,deepcopy(request))
                if not isinstance(reply,str):raise ValueError('actor must return its raw textual response')
                result=parser(reply)
            except Exception as exc:
                evidence.append(dict(phase=phase,messages=request,reply=reply,
                                     error=type(exc).__name__+': '+str(exc),accepted=False,adopted=False))
                persist(deepcopy(evidence))
                raise IncompleteRelativePlan('actor or tool failure, no numerical fallback',evidence) from exc
            evidence.append(dict(phase=phase,messages=request,reply=reply,validation=deepcopy(result),
                                 accepted=bool(result['schema_valid']),adopted=False))
            persist(deepcopy(evidence))
            if result['schema_valid']:
                result['_evidence_index']=len(evidence)-1
                return result
            feedback=dict(previous_reply=reply,validation=result)
    worlds=[];source_record=None
    if source_enabled:
        bounds=base.BOUNDS.copy();bounds[[5,11]]=reference.from_canonical(bounds[[5,11]])
        warm=[canonical_genomes(p,reference).tolist() for p in warm_parameters]
        numeric=base.numeric_population(canonical_history(history,reference),np.random.default_rng(seed),warm)
        initial_public=dict(power=reference.public_contract(),now=now,observations=deepcopy(history),position_m=position,
            goal_m=[110.,50.],incumbent_m=incumbent,remaining_original_m=125.-flown,
            component_parameter_order=['cx_m','cy_m','sx_m','sy_m','angle_rad','peak_margin_db'],
            bounds=bounds.tolist(),numeric_examples=margin_genomes(numeric[:3],reference).tolist(),
            schema=dict(population='1..8 distinct two-component twelve-parameter genomes; each peak is margin dB'))
        def initial_messages(public,feedback):
            return [dict(role='system',content='你提议等效源初始种群。每行两个分量共12数，参数名称/顺序/范围见公开数据；峰值是相对失联边界的dB。基于原始点测提出候选，数值优化器将真实评价它们。严格只返回population JSON，用简短数字。无工具/真场/未来数据。'),
                    dict(role='user',content=json.dumps(dict(public=public,feedback=feedback),ensure_ascii=False,allow_nan=False))]
        initial=consult('initial',initial_public,lambda t:parse_initial_population(t,reference),initial_messages)
        optimizer=tool(RelativeSourceSearch,history,posterior,now,seed,initial['population'],warm_parameters,
                       reference=reference,charge=charge)
        evidence[initial['_evidence_index']]['adopted']=True
        persist(deepcopy(evidence))
        for _ in range(2):
            public=tool(optimizer.feedback)
            action=consult('evolve',public,optimizer.parse_action,evolution_messages)
            advanced=tool(optimizer.advance,json.dumps(action['action'],ensure_ascii=False))
            if not advanced['schema_valid']:
                raise IncompleteRelativePlan('accepted source action failed execution',evidence)
            evidence[action['_evidence_index']]['adopted']=True
            persist(deepcopy(evidence))
        source_record=tool(optimizer.worlds,incumbent);worlds=source_record['worlds']
    event=tool(RelativeBranchEvent,history,now,position,flown,incumbent,worlds=worlds,reference=reference,
               posterior=posterior,deadline=deadline,link_alive=link_alive)
    nodes=consult('nodes',tool(event.node_public),event.parse_nodes,lambda p,f:decision_messages(p,'nodes',f))
    public=tool(event.build,nodes,seed,graph_settings)
    evidence[nodes['_evidence_index']]['adopted']=True
    persist(deepcopy(evidence))
    selection=consult('select',public,event.parse_selection,lambda p,f:decision_messages(p,'select',f))
    route=tool(event.selected_route,selection)
    evidence[selection['_evidence_index']]['adopted']=True
    persist(deepcopy(evidence))
    return dict(route=route,selection=selection,source=source_record,
                power=reference.public_contract(),source_evaluations=800 if source_enabled else 0,
                source_model=worlds,warning=deepcopy(warning),history=deepcopy(history),
                evidence=evidence,selection_public=public,new_worlds_validation_points=0,
                candidates=deepcopy(event.built['candidates']),graph=deepcopy(event.built['graph']),
                searches=deepcopy(event.built['searches']),resources=deepcopy(event.built['resources']),
                local_repairs=deepcopy(event.built['local_repairs']),node_decision=nodes,
                no_numerical_model_fallback=True,connector='optimized_RRT_star')
