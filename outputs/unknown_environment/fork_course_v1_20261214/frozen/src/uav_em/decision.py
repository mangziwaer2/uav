"""Relative-power event interface for shared optimized RRT* and genuine LLM actions.

Shared numerical tools are used behind an explicit canonical-unit adapter. Public
observations, GP values, equivalent worlds and prompts expose only margin dB.
No registered scenes, model backend or private field are queried by this module.
"""
from copy import deepcopy
import json
import math
import random
import numpy as np
from . import world_planner as core
from . import branch_operator as graph
from .power import PowerReference, MarginGP, canonical_history, canonical_genomes, _finite


def _canonical_worlds(worlds, reference):
    result = []
    scale = reference.exposure_power(reference.from_canonical(-80.0))
    for w in worlds:
        model = w["model"]
        if model["format"] != "relative.adaptive_world.v1":
            raise ValueError("explicit relative equivalent world required")
        if model["power"] != reference.public_contract():
            raise ValueError("world and pricing use different relative power conventions")
        leaves = []
        for c in model["leaves"]:
            row = {k:c[k] for k in ("bounds","depth","id","support","supported_fraction")}
            for old,new in (("mean_margin_db","mean_dbm"),("peak_margin_db","peak_dbm"),
                            ("risk_margin_db","risk_dbm"),("supported_min_margin_db","supported_min_dbm"),
                            ("supported_max_margin_db","supported_max_dbm")):
                row[new] = None if c[old] is None else reference.to_canonical(c[old])
            for key in ("power_mean","power_peak","risk_power"):
                row[key] = c[key]/scale
            leaves.append(row)
        restored = dict(issued_s=model["issued_s"],parameters=canonical_genomes(model["parameters"],reference).tolist(),
                        leaves=leaves,validation_points=model["validation_points"],semantics=model["semantics"])
        if model.get('forecast'):restored['forecast']=deepcopy(model['forecast'])
        result.append(dict(id=w["id"],fitness=w["fitness"],model=restored))
    return result


def compact_relative_worlds(worlds):
    """Fixed-width regional rows keep all leaves while reducing repeated keys."""
    return [dict(id=w['id'],issued_s=w['model']['issued_s'],
        columns=['id','x0','y0','x1','y1','support','mean_margin_db','peak_margin_db','risk_margin_db'],
        cells=[[c['id'],*c['bounds'],c['support'],round(c['mean_margin_db'],2),
                round(c['peak_margin_db'],2),round(c['risk_margin_db'],2)] for c in w['model']['leaves']],
        forecast=deepcopy(w['model'].get('forecast')),semantics=w['model']['semantics']) for w in worlds]


class RelativeWarningDetector:
    def __init__(self, reference=PowerReference(), state=None):
        self.reference = reference
        self._detector = core.WarningDetector(state)

    def evaluate(self, history, now, route, posterior, forecast=None, worlds=(), *, link_alive=True):
        if not link_alive:
            raise ValueError("a lost link terminates the task; it cannot trigger another plan")
        canonical_forecast = None
        if forecast is not None:
            canonical_forecast = deepcopy(forecast)
            for source,target in (("gp_mean_margin_db","gp_mean"),("measured_margin_db","measured_dbm")):
                if source in canonical_forecast:
                    canonical_forecast[target]=self.reference.to_canonical(canonical_forecast.pop(source))
        return self._detector.evaluate(canonical_history(history,self.reference),now,route,
            posterior=posterior._canonical,forecast=canonical_forecast,worlds=_canonical_worlds(worlds,self.reference))

    def to_dict(self):
        return self._detector.to_dict()


class RelativeBranchEvent:
    def __init__(self, history, now, position, flown, incumbent, *, worlds=(),
                 reference=PowerReference(), posterior=None, deadline=None, link_alive=True):
        if not link_alive:
            raise ValueError("cannot construct a branch event after link loss")
        if reference.exposure_reference_margin_db != -10.:
            raise ValueError("the P11 connector adapter currently requires the documented -10 dB exposure reference")
        self.reference=reference
        self.history=deepcopy(history)
        self.incumbent=deepcopy(incumbent)
        self.worlds=deepcopy(list(worlds))
        if posterior is None:
            from .mission import geometry,settings
            posterior=MarginGP(history,geometry(),now,settings()[2],reference)
        if posterior.reference.public_contract()!=reference.public_contract():
            raise ValueError("GP and planner power conventions differ")
        self._price=core.WorldPricing(canonical_history(history,reference),now,position,flown,incumbent,
            worlds=_canonical_worlds(worlds,reference),posterior=posterior._canonical,deadline=deadline)
        self.prepared=core.prepare(self._price,incumbent,self._price.worlds)
        self.built=None
        self.alias_to_internal={}
        self.public_selection=None

    def node_public(self):
        nodes=self.prepared["nodes"]
        return dict(power=self.reference.public_contract(),now=self._price.now,position_m=self._price.position,
            goal_m=[110.,50.],remaining_original_m=125.-self._price.flown,
            common_GP_window_s=self._price.horizon,incumbent_m=self.incumbent,
            observations=deepcopy(self.history),
            known_buildings_m=[[*lo.tolist(),*hi.tolist()] for lo,hi in [*self._price.geo.boxes,*self._price.geo.building_bounds]],
            nodes=[dict(id=n["id"],xy=n["xy"],layer=n["layer"],group_id=n["group_id"],
                        GP_margin_db=self.reference.from_canonical(n["gp_dbm"]),seed_objective_J=n["seed_J"],
                        remaining_margin_m=n["remaining_margin_m"]) for n in nodes],
            corridor_groups=deepcopy(self.prepared["groups"]),required_groups=self.prepared["required_groups"],
            equivalent_worlds=compact_relative_worlds(self.worlds),
            schema=dict(node_ids="all useful offered IDs, deduplicated",new_xy="at most two optional new XY points"))

    def parse_nodes(self,text):
        from .node_protocol import parse_nodes
        return parse_nodes(text,self._price,self.prepared,self.incumbent)

    def build(self,parsed_nodes,seed,settings=None):
        if self.built is not None:
            raise ValueError("a frozen event graph cannot be silently rebuilt")
        if not parsed_nodes.get("schema_valid"):
            raise ValueError("a valid actual node action is required")
        kwargs={} if settings is None else dict(settings=settings)
        self.built=graph.build_graph(self._price,self.incumbent,self.prepared,parsed_nodes,
                                     seed=seed,optimized=True,**kwargs)
        core.enrich(self._price,self.built,canonical_history(self.history,self.reference))
        rows=self.built["candidates"]
        labels=list(range(101,101+len(rows)))
        random.Random(seed+4409).shuffle(labels)
        self.alias_to_internal={f"C{label}":r["id"] for label,r in zip(labels,rows)}
        aliases={v:k for k,v in self.alias_to_internal.items()}
        public=[]
        for r in rows:
            window=r["outlook"]["window"]
            row=dict(id=aliases[r["id"]],xy=r["xy"],retains_incumbent=r["id"]==0,
                T_s=r["travel_s"],length_m=r['length_m'],GP_common_mean_I=r["gp_I"],GP_common_mean_power_ds_m=5.*r['gp_I'],
                GP_common_risk_I=r.get("GP_common_q90_I",window["I_marginal_q90"]),
                objective_J=window["J_marginal_q90"],objective_unit=r['objective_unit'],mission_margin_m=125.-r["total_length_m"],
                max_turn_deg=r["turns"]["max_turn_deg"],unknown_tail_s=r["outlook"]["tail"]["unknown_s"],
                GP_common_peak_margin_db=self.reference.from_canonical(window["peak_mean_dbm"]),
                GP_outside_window_I="UNPRICED")
            if self.worlds:
                row.update(conditional_full_world_I=r["world_I"],conditional_full_world_risk_I=r["world_risk_I"],
                           model_extrapolation_is_not_measurement=True)
            public.append(row)
        ranked=sorted(public,key=lambda r:(r["objective_J"],r["T_s"],r["id"]))
        self.public_selection=dict(power=self.reference.public_contract(),rows=ranked,
            objective="complete L + max(independent complete-world power integrals ds, common-GP q90 integral ds)" if self.worlds else "complete L + same-window normalized GP marginal-q90 power integral ds",
            reference_route_id=ranked[0]["id"],common_GP_window_s=self._price.horizon,
            equivalent_worlds=compact_relative_worlds(self.worlds),
            schema=dict(route_id="offered ID",reference_id="reference_route_id",decision="minimum_objective | tradeoff",
                        tradeoff_metric="T_s | GP_common_risk_I | mission_margin_m | max_turn_deg | unknown_tail_s, or null",
                        selected_value="tool number, or null",reference_value="tool number, or null",reason="brief consistent reason"),
            note="The reference is a comparable model estimate, not a true future score or safety certificate. A legal model choice is actually executed.")
        if any(w['model'].get('forecast') for w in self.worlds):
            from .graph_view import dense
            self.public_selection['branch_graph']=dense(self.built['graph'],aliases)
        return deepcopy(self.public_selection)

    def parse_selection(self,text):
        try:
            if self.public_selection is None:
                raise ValueError("construct and freeze the graph before selection")
            raw=json.loads(text)
            if set(raw)!={"route_id","reference_id","decision","tradeoff_metric","selected_value","reference_value","reason"}:
                raise ValueError("exact selection fields required")
            rows={r["id"]:r for r in self.public_selection["rows"]}
            if raw["route_id"] not in rows or raw["reference_id"]!=self.public_selection["reference_route_id"]:
                raise ValueError("choose an offered route and compare the actual objective reference")
            if not isinstance(raw["reason"],str) or not raw["reason"].strip():
                raise ValueError("brief consistent reason required")
            selected=rows[raw["route_id"]];ref=rows[raw["reference_id"]]
            if raw["route_id"]==raw["reference_id"]:
                if raw["decision"]!="minimum_objective" or any(raw[k] is not None for k in ("tradeoff_metric","selected_value","reference_value")):
                    raise ValueError("reference choice uses minimum_objective and null tradeoff fields")
            else:
                metric=raw["tradeoff_metric"]
                if raw["decision"]!="tradeoff" or metric not in ("T_s","GP_common_risk_I","mission_margin_m","max_turn_deg","unknown_tail_s"):
                    raise ValueError("departure requires a declared metric relative to the objective reference")
                left=_finite(raw["selected_value"],"selected_value");right=_finite(raw["reference_value"],"reference_value")
                if abs(left-selected[metric])>.002 or abs(right-ref[metric])>.002:
                    raise ValueError("tradeoff numbers disagree with the frozen tool facts")
                advantage=left>right+1e-6 if metric=="mission_margin_m" else left<right-1e-6
                if not advantage:
                    raise ValueError("the claimed tradeoff must improve its declared metric")
            return dict(schema_valid=True,route_id=self.alias_to_internal[raw["route_id"]],actual_model_action=raw,
                        comparative_facts_verified=True,natural_language_fully_verified=False,numerical_override=False)
        except (ValueError,TypeError,KeyError) as exc:
            return dict(schema_valid=False,error=str(exc))

    def selected_route(self,parsed):
        if not parsed.get("schema_valid"):
            raise ValueError("invalid model answer cannot select or numerically fall back")
        return deepcopy(next(r["xy"] for r in self.built["candidates"] if r["id"]==parsed["route_id"]))


def decision_messages(public,phase,feedback=None):
    if phase not in ("nodes","select"):
        raise ValueError("nodes/select phase required")
    role=("提出备选节点，覆盖required_groups，保留全部有用合法ID，新增坐标逐点核。" if phase=="nodes" else
          "从同一冻结完整目录选择最终路径。核全目录objective_J和reference_route_id；偏离参考时必须提交一个真实改善的取舍指标。程序按你合法的route_id执行，理由应与动作一致。")
    return [dict(role="system",content="你参与UAV因果GP事件规划。所有干扰均为相对失联阈值的dB；0为失联边界，越大越强，未知不能叫安全。"+role+"严格只返回schema规定的JSON；只用公开输入，不用文件/工具/真实场/未来测量。"),
            dict(role="user",content=json.dumps(dict(public=public,feedback=feedback),ensure_ascii=False,allow_nan=False))]
