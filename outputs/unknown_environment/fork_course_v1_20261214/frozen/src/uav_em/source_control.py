"""Named source edits with scored feedback, inspired by OPRO/ReEvo.

Two eight-generation control blocks retain 800 fitness evaluations. Inputs and
public feedback use relative interference margins exclusively. No model backend
or simulator is imported here; the caller supplies each genuine actor response.
"""
from copy import deepcopy
import json
import numpy as np
from . import source_search as base
from .power import (PowerReference, canonical_history, canonical_genomes,
                             margin_genomes, margin_world, _finite)

PARAMETERS = ("cx_m", "cy_m", "sx_m", "sy_m", "angle_rad", "peak_margin_db")


class RelativeSourceSearch:
    def __init__(self, history, posterior, now, seed, initial_population=None,
                 warm_parameters=(), reference=PowerReference(), charge=lambda **amounts: None):
        self.history = deepcopy(history)
        self.reference = reference
        self.posterior = posterior
        self.now = now
        self.seed = seed
        self.charge = charge
        history_c = canonical_history(history, reference)
        if not history_c or any(p["time_seconds"] > now for p in history_c):
            raise ValueError("nonempty causal relative history required")
        initial = None
        if initial_population is not None:
            genomes = canonical_genomes(initial_population, reference)
            parsed = base.parse_initial(json.dumps(dict(population=genomes.tolist()), allow_nan=False))
            if not parsed["schema_valid"]:
                raise ValueError(parsed["error"])
            initial = parsed
        warm = [canonical_genomes(p, reference).tolist() for p in warm_parameters]
        charge(source_evaluations=288, source_GP_points=81)
        self.checkpoint = base.burnin(history_c, posterior._canonical, now, seed, initial, warm)
        self.pop = np.array(self.checkpoint["population"])
        self.scores = np.array(self.checkpoint["scores"])
        self.raw = np.array(self.checkpoint["raw"])
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = self.checkpoint["rng_state"]
        self.trace = deepcopy(self.checkpoint["trace"])
        self.generation = 8
        self.controls = []

    def feedback(self):
        order = np.argsort(self.scores)[:4]
        xy = [p["position_m"] for p in self.history]
        predicted = self.reference.from_canonical(base.old.predict(self.pop[order], xy))
        # Diagnostic forward predictions are explicit resource use, not new data.
        self.charge(source_diagnostic_receivers=len(order)*len(xy))
        measured = np.array([p["interference_margin_db"] for p in self.history])
        bounds = base.BOUNDS.copy()
        bounds[[5, 11]] = self.reference.from_canonical(bounds[[5, 11]])
        candidates = []
        for i, k in enumerate(order):
            genome = margin_genomes(self.pop[k], self.reference)
            candidates.append(dict(id=f"E{i}", fitness=float(self.scores[k]), measured_mse=float(self.raw[k]),
                components={f"S{j+1}": dict(zip(PARAMETERS, genome[6*j:6*j+6].tolist())) for j in range(2)},
                residuals=[dict(point_id=f"P{n}", predicted_margin_db=float(predicted[i,n]),
                                measured_margin_db=float(measured[n]),
                                predicted_minus_measured_db=float(predicted[i,n]-measured[n]))
                           for n in range(len(xy))]))
        span = base.BOUNDS[:,1]-base.BOUNDS[:,0]
        return dict(now=self.now, generation=self.generation, completed_fitness_evaluations=32*(self.generation+1),
                    power=self.reference.public_contract(), observations=deepcopy(self.history),
                    parameter_order=list(PARAMETERS), component_order=["S1", "S2"],
                    parameter_bounds={f"S{j+1}":dict(zip(PARAMETERS,bounds[6*j:6*j+6].tolist())) for j in range(2)},
                    maximum_absolute_step={f"S{j+1}":dict(zip(PARAMETERS,(.04*span[6*j:6*j+6]).tolist())) for j in range(2)},
                    candidates=candidates, evaluated_generation_trace=deepcopy(self.trace),
                    previous_controls=deepcopy(self.controls),
                    operator_library=[dict(id=f"O{i}",F=f,CR=cr) for i,(f,cr) in enumerate(base.old.ACTIONS)],
                    action_schema=dict(intent="adjust | hold",operator_id="one offered ID",focus="boundary | route | uniform",
                                       changes="list of {source_id,parameter,delta,evidence_point_ids}",
                                       justification="brief relation to scored candidates/residuals"),
                    note="positive residual overpredicts; negative underpredicts. GP is derived. Each block controls the next eight generations; zero movement must explicitly choose hold.")

    def parse_action(self, text):
        try:
            value = json.loads(base.unwrap(text))
            if set(value) != {"intent", "operator_id", "focus", "changes", "justification"}:
                raise ValueError("exact named action fields required")
            if value["intent"] not in ("adjust", "hold") or value["focus"] not in ("boundary", "route", "uniform"):
                raise ValueError("invalid intent or focus")
            offered = [f"O{i}" for i in range(len(base.old.ACTIONS))]
            if value["operator_id"] not in offered:
                raise ValueError("operator_id must be offered")
            if not isinstance(value["justification"],str) or not value["justification"].strip():
                raise ValueError("nonempty brief justification required")
            if not isinstance(value["changes"],list):
                raise ValueError("changes must be a list")
            direction = np.zeros(12)
            used = set()
            for change in value["changes"]:
                if not isinstance(change,dict) or set(change) != {"source_id", "parameter", "delta", "evidence_point_ids"}:
                    raise ValueError("named source/parameter/delta/evidence required")
                if change["source_id"] not in ("S1", "S2") or change["parameter"] not in PARAMETERS:
                    raise ValueError("unknown source or parameter")
                k = 6*(int(change["source_id"][1:])-1)+PARAMETERS.index(change["parameter"])
                if k in used:
                    raise ValueError("duplicate parameter edit")
                used.add(k)
                delta = _finite(change["delta"], "delta")
                maximum = .04*(base.BOUNDS[k,1]-base.BOUNDS[k,0])
                if abs(delta) > maximum+1e-12:
                    raise ValueError("edit exceeds the published physical step")
                evidence = change["evidence_point_ids"]
                if not isinstance(evidence,list) or not evidence or any(x not in [f"P{i}" for i in range(len(self.history))] for x in evidence):
                    raise ValueError("cite actual observed point IDs")
                direction[k] = delta/maximum
            if value["intent"] == "hold" and value["changes"]:
                raise ValueError("hold must contain no edits")
            if value["intent"] == "adjust" and not np.any(direction):
                raise ValueError("adjust needs at least one nonzero edit; otherwise explicitly hold")
            return dict(schema_valid=True, action=value, direction=direction.tolist(),
                        operator_index=offered.index(value["operator_id"]),
                        evidence_references_valid=True, natural_language_fully_verified=False)
        except (ValueError, TypeError, KeyError) as exc:
            return dict(schema_valid=False, error=str(exc))

    def advance(self, text):
        if self.generation not in (8,16):
            raise ValueError("source optimization has already completed")
        parsed = self.parse_action(text)
        if not parsed["schema_valid"]:
            return parsed
        self.charge(source_evaluations=256, source_GP_points=81)
        fitness = base.Fitness(self.checkpoint["history"],self.posterior._canonical,self.now)
        before = float(self.scores.min())
        for _ in range(8):
            self.pop,self.scores,self.raw,row = base.generation(self.pop,self.scores,self.raw,self.rng,
                fitness,parsed["operator_index"],parsed["direction"])
            self.trace.append(row)
            self.generation += 1
        assert fitness.calls == 256
        self.controls.append(dict(action=parsed["action"], direction=parsed["direction"],
                                  generation_end=self.generation, best_before=before,
                                  best_after=float(self.scores.min()), actual_improvement=before-float(self.scores.min())))
        return dict(parsed, generation=self.generation, actual_improvement=self.controls[-1]["actual_improvement"])

    def worlds(self, route):
        if self.generation != 24:
            raise ValueError("freeze worlds only after all 800 evaluations")
        selected = [int(np.argmin(self.scores))]
        for k in np.argsort(self.scores):
            if k in selected or self.scores[k] > self.scores[selected[0]]+9.:
                continue
            distance = min(np.linalg.norm((self.pop[k]-self.pop[j])/(base.BOUNDS[:,1]-base.BOUNDS[:,0])) for j in selected)
            if distance > .12:
                selected.append(int(k))
            if len(selected)==3:
                break
        result=[]
        focus=self.controls[-1]["action"]["focus"]
        for i,k in enumerate(selected):
            self.charge(source_GP_points=1089)
            model=base.adaptive_world(self.pop[k].tolist(),self.posterior._canonical,self.now,route,focus)
            result.append(dict(id=f"W{i+1}",fitness=float(self.scores[k]),model=margin_world(model,self.reference)))
        return dict(worlds=result, evaluations=800, initial_actor_genomes=margin_genomes(
            np.asarray(self.checkpoint["initial_actor_genomes"]).reshape(-1,12),self.reference).tolist(),
            controls=deepcopy(self.controls), validation_points=0)


def evolution_messages(public, feedback=None):
    return [dict(role="system",content="你为因果等效源优化提出有名称的参数变化。所有功率为相对失联边界的dB，0为失联边界，越大干扰越强。只用公开点测、候选实评分和残差；逐项核参数名称/单位/步幅。选择有依据的少量变化和一个已列DE算子。没有方向依据可明确hold并说明，不复制零向量。只返回action_schema要求的JSON，不用文件/工具/真场/未来数据。"),
            dict(role="user",content=json.dumps(dict(public=public,feedback=feedback),ensure_ascii=False,allow_nan=False))]
