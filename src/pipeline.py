"""
pipeline.py — The integrated CyberDetective investigation agent.

A model-based intelligent agent:
  PERCEIVE  : load + validate + clean evidence (case selection / custom upload / new evidence)
  MODEL     : case features, ML predictions, knowledge graph, rule-based reasoning
  REASON    : forward/backward chaining, hypotheses, contradictions, CSP timeline
  ACT       : GA-optimised investigation plan + defensive recommendations + report

Every module consumes the SAME Case_ID / Evidence_ID / Account_ID / Device_ID
identifiers, so results can be traced across the whole workflow.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import config
from .classification import load_model as load_classifier, predict_case
from .genetic_optimizer import optimise_case
from .investigation_tasks import plan_tasks
from .knowledge_graph import EvidenceGraph, nx_rule_unauthorized_then_transfer
from .preprocessing import build_case_features, detect_contradictions, prepare_evidence
from .reasoning_engine import facts_table, reason_about_case
from .regression import load_model as load_regressor, predict_duration
from .scenarios import SCENARIOS, get_scenario
from .search_algorithms import (bfs_related_evidence, clue_game_from_priority, dfs_explore,
                                greedy_evidence_priority)
from .timeline_csp import reconstruct_timeline


class InvestigationAgent:
    def __init__(self, classifier=None, regressor=None, residual_q=None):
        self.classifier = classifier or load_classifier()
        self.regressor = regressor or load_regressor()
        if residual_q is None:
            try:
                res = np.load(config.MODELS_DIR / "regression_test_residuals.npy")
                residual_q = (float(np.quantile(res, 0.1)), float(np.quantile(res, 0.9)))
            except FileNotFoundError:
                residual_q = (0.0, 0.0)
        self.residual_q = residual_q

    # ------------------------------------------------------------------ inputs
    @staticmethod
    def scenario_input(case_id: str) -> dict:
        s = get_scenario(case_id)          # raises KeyError for unknown identifiers
        return {"case_id": case_id, "title": s["title"], "background": s["background"],
                "questions": s["questions"], "known_facts": s["known_facts"],
                "evidence": pd.DataFrame(s["evidence"]), "sessions": pd.DataFrame(s["sessions"]),
                "accounts": pd.DataFrame(s["accounts"]), "devices": pd.DataFrame(s["devices"]),
                "ordering": list(s["ordering"]), "case_info": dict(s["case_info"]),
                "ground_truth": s["ground_truth"]}

    @staticmethod
    def custom_input(evidence: pd.DataFrame, sessions: pd.DataFrame | None = None, case_id: str | None = None,
                     analysts: int = 2, priority: int = 2) -> dict:
        from .casework import strict_intake
        ev, case_id, intake = strict_intake(evidence, case_id)
        return {"case_id": case_id, "title": "Custom case (user-provided evidence)", "background": "",
                "questions": [], "known_facts": [], "evidence": ev,
                "sessions": sessions if sessions is not None else pd.DataFrame(
                    columns=["Session_ID", "Case_ID", "Account_ID", "Device_ID", "Session_Start", "Session_End"]),
                "accounts": None, "devices": None, "ordering": [], "custom": True, "intake": intake,
                "case_info": {"Case_ID": case_id, "Available_Analysts": analysts, "Case_Priority": priority},
                "ground_truth": None}

    # ------------------------------------------------------------------ run
    def investigate(self, case: dict, extra_evidence: list[dict] | None = None, ga_generations: int = 120) -> dict:
        t0 = time.perf_counter()
        timings = {}
        raw = case["evidence"]
        if extra_evidence:
            raw = pd.concat([raw, pd.DataFrame(extra_evidence)], ignore_index=True)
        # 1-3 load, validate, clean
        if case.get("custom"):
            from .casework import strict_intake
            raw, _, intake = strict_intake(raw, case["case_id"])
        ev, vrep = prepare_evidence(raw)
        if ev.empty:
            raise ValueError("No valid evidence records remain. Check Event_Type values; rejected events: "+str(vrep.invalid_event_types))
        sessions = case["sessions"]
        if case.get("custom"):
            from .casework import sessions_for
            # Only use uploaded boundaries for referenced sessions; excluded evidence can remove a session.
            supplied = sessions[sessions.Session_ID.isin(ev.Session_ID)] if len(sessions) else sessions
            sessions = sessions_for(ev, supplied)
            times = [pd.Timestamp(x) for c in ("Time_Earliest","Time_Latest") for x in ev[c] if x]
            times += [pd.Timestamp(x) for c in ("Session_Start","Session_End") for x in sessions[c] if x]
            if times and (max(times)-min(times)).days>31:
                raise ValueError("Custom timeline spans more than 31 days. This educational CSP demo supports one investigation window of up to 31 days.")
            vrep.warnings.extend(f"Generated event ID for {i}" for i in sorted(set(intake["generated_event_ids"]) | (set(case.get("intake",{}).get("generated_event_ids",[])) & set(ev.Evidence_ID))))
        elif len(sessions):
            sessions = sessions.assign(Boundary_Source="scenario session records")
        contradictions = detect_contradictions(ev, sessions)
        timings["preprocess_ms"] = _ms(t0)
        # 4 features
        tasks = plan_tasks(ev, case["case_id"])
        info = {**case["case_info"], "n_planned_tasks": len(tasks)}
        feats = build_case_features(ev, sessions, info)
        # 5-6 ML predictions
        t = time.perf_counter()
        cls = predict_case(self.classifier, feats)
        dur = predict_duration(self.regressor, feats)
        dur_lo, dur_hi = max(0.0, dur + self.residual_q[0]), dur + self.residual_q[1]
        timings["ml_ms"] = _ms(t)
        # 7-8 knowledge graph + traversal
        t = time.perf_counter()
        kg = EvidenceGraph.from_evidence(case["case_id"], ev, sessions, case.get("accounts"), case.get("devices"),
                                         case.get("ordering"))
        acc_dev: dict[str, set] = {}
        for a, d in kg.connected_accounts_devices():
            acc_dev.setdefault(a, set()).add(d)
        # 9-11 reasoning
        reasoning = reason_about_case(ev, contradictions, acc_dev, ml_category=cls["label"])
        timings["reasoning_ms"] = _ms(t)
        priority = greedy_evidence_priority(ev, reasoning["hypotheses"], contradictions)
        focus = _focus_entity(reasoning, kg)
        bfs = bfs_related_evidence(kg, focus, max_depth=3) if focus else []
        dfs = dfs_explore(kg, focus) if focus else {"visit_order": [], "chains": []}
        graph_rule = nx_rule_unauthorized_then_transfer(kg)
        # 12 CSP timeline
        t = time.perf_counter()
        timeline = reconstruct_timeline(ev, sessions, case.get("ordering"))
        timings["csp_ms"] = _ms(t)
        # 13 GA plan — task values boosted by relevance to hypotheses / missing evidence
        support = {e for h in reasoning["hypotheses"][:2] for e in h["supporting_evidence"]}
        contra_ev = {e for c in contradictions for e in c["evidence_ids"]}
        for task in tasks:
            if task.evidence_ids:
                rel = len(set(task.evidence_ids) & (support | contra_ev)) / len(task.evidence_ids)
                task.value = round(task.value * (1 + 0.6 * rel), 2)
            if task.task_type == "AUTHZ" and any(h["contradicting_evidence"] for h in reasoning["hypotheses"]):
                task.value = round(task.value * 1.4, 2)
            if task.task_type == "TIMELINE" and timeline.get("status") in ("unsatisfiable", "multiple"):
                task.value = round(task.value * 1.3, 2)
        budget = max(90.0, 0.6 * sum(tk.effort for tk in tasks) / max(1, info["Available_Analysts"]))
        t = time.perf_counter()
        plan = optimise_case(tasks, info["Available_Analysts"], budget, generations=ga_generations)
        timings["ga_ms"] = _ms(t)
        game = clue_game_from_priority(priority, n_clues=min(6, len(priority)), depth=3)
        kg.add_reasoning(reasoning["hypotheses"], cls["label"], tasks, reasoning["recommendations"])
        timings["total_ms"] = _ms(t0)

        agreement = reasoning["conclusion"] == cls["label"]
        return {
            "case_id": case["case_id"], "title": case["title"], "background": case["background"],
            "questions": case["questions"], "known_facts": case["known_facts"],
            "ground_truth": case.get("ground_truth"), "case_info": info,
            "evidence": ev, "sessions": sessions, "validation": vrep.as_dict(), "contradictions": contradictions,
            "features": feats, "classification": cls,
            "duration": {"prediction": round(dur, 1), "interval_80": (round(dur_lo, 1), round(dur_hi, 1))},
            "graph": kg, "graph_summary": kg.summary(), "focus_entity": focus, "bfs": bfs, "dfs": dfs,
            "graph_rule_matches": graph_rule,
            "reasoning": reasoning, "facts": facts_table(reasoning["observed_facts"] + reasoning["derived_facts"]),
            "ml_rule_agreement": agreement, "timeline": timeline, "priority": priority,
            "tasks": tasks, "plan": plan, "clue_game": game, "timings": timings,
            "status": _status(reasoning, timeline, contradictions),
        }


def _ms(t) -> float:
    return round((time.perf_counter() - t) * 1000, 1)


def _focus_entity(reasoning: dict, kg: EvidenceGraph) -> str | None:
    for h in reasoning["hypotheses"]:
        for s in h["subjects"]:
            if s in kg.g:
                return s
    accs = kg.nodes_of("Account")
    return accs[0] if accs else (kg.nodes_of("Device") or [None])[0]


def _status(reasoning, timeline, contradictions) -> str:
    if timeline.get("status") == "unsatisfiable" or contradictions:
        return "OPEN — contradictions must be resolved"
    if reasoning["missing_evidence"]:
        return "OPEN — additional evidence required"
    if reasoning["hypotheses"] and reasoning["hypotheses"][0]["level"] == "suspected":
        return "OPEN — hypothesis requires human verification"
    return "REVIEW — no supported incident hypothesis"


def compare_runs(before: dict, after: dict) -> pd.DataFrame:
    """What changed after new evidence was introduced."""
    rows = []

    def add(item, a, b):
        rows.append({"Item": item, "Before": a, "After": b, "Changed": "yes" if str(a) != str(b) else ""})

    add("Evidence records", len(before["evidence"]), len(after["evidence"]))
    add("ML predicted category", before["classification"]["label"], after["classification"]["label"])
    top = lambda r: next(iter(r["classification"]["probabilities"].values()), 0)
    add("ML top-class confidence", f"{top(before):.2f}", f"{top(after):.2f}")
    add("Predicted duration (min)", before["duration"]["prediction"], after["duration"]["prediction"])
    add("Rule-engine conclusion", before["reasoning"]["conclusion"], after["reasoning"]["conclusion"])
    hb = {h["id"]: f"{h['score']} ({h['level']})" for h in before["reasoning"]["hypotheses"]}
    ha = {h["id"]: f"{h['score']} ({h['level']})" for h in after["reasoning"]["hypotheses"]}
    for k in sorted(set(hb) | set(ha)):
        add(f"Hypothesis {k} score", hb.get(k, "—"), ha.get(k, "—"))
    add("Contradictions", len(before["contradictions"]), len(after["contradictions"]))
    add("Missing-evidence items", len(before["reasoning"]["missing_evidence"]),
        len(after["reasoning"]["missing_evidence"]))
    add("Timeline status", before["timeline"]["status"], after["timeline"]["status"])
    add("Investigation status", before["status"], after["status"])
    return pd.DataFrame(rows)


def load_metrics() -> dict:
    path = config.OUTPUTS_DIR / "metrics.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def evaluate_scenarios(agent: InvestigationAgent | None = None) -> pd.DataFrame:
    """Compare ML + rule conclusions with the documented fictional ground truth."""
    agent = agent or InvestigationAgent()
    rows = []
    for cid in SCENARIOS:
        r = agent.investigate(agent.scenario_input(cid), ga_generations=60)
        gt = r["ground_truth"]["category"]
        rows.append({"Case": cid, "Title": r["title"], "Ground truth": gt,
                     "ML prediction": r["classification"]["label"], "ML correct": r["classification"]["label"] == gt,
                     "Rule conclusion": r["reasoning"]["conclusion"], "Rules correct": r["reasoning"]["conclusion"] == gt,
                     "Timeline": r["timeline"]["status"], "Contradictions": len(r["contradictions"]),
                     "GA vs greedy %": r["plan"]["improvement_vs_greedy_pct"]})
    return pd.DataFrame(rows)
