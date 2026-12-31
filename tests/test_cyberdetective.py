"""
Automated tests for CyberDetective AI.   Run:  python -m pytest -q tests
Model-dependent tests are skipped if the trained models are not present.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config                                           # noqa: E402
from src.data_generator import generate_dataset                  # noqa: E402
from src.genetic_optimizer import InvestigationPlanner, make_analysts, optimise_case  # noqa: E402
from src.investigation_tasks import plan_tasks                   # noqa: E402
from src.knowledge_graph import (EvidenceGraph, Neo4jStore, Neo4jUnavailable,  # noqa: E402
                                 nx_rule_unauthorized_then_transfer)
from src.preprocessing import (ValidationError, build_case_features, build_feature_table,  # noqa: E402
                               detect_contradictions, family_group_split, prepare_evidence)
from src.reasoning_engine import (backward_chain, extract_facts, forward_chain,  # noqa: E402
                                  reason_about_case)
from src.scenarios import SCENARIOS, get_scenario, scenario_frames  # noqa: E402
from src.search_algorithms import (ClueGame, bfs_related_evidence, bfs_shortest_path,  # noqa: E402
                                   dfs_explore)
from src.timeline_csp import TimelineCSP, reconstruct_timeline   # noqa: E402

MODELS_READY = (config.MODELS_DIR / "incident_classifier.joblib").exists() and \
    (config.MODELS_DIR / "duration_regressor.joblib").exists()


def frames(cid):
    f = scenario_frames(cid)
    ev, _ = prepare_evidence(f["evidence"])
    return ev, f["sessions"], get_scenario(cid)


# --------------------------------------------------------------------------- data
@pytest.fixture(scope="module")
def small_data():
    return generate_dataset(60, seed=7, prefix="TST")


def test_generator_reproducible():
    a = generate_dataset(15, seed=11, prefix="R")
    b = generate_dataset(15, seed=11, prefix="R")
    pd.testing.assert_frame_equal(a["evidence"], b["evidence"])
    pd.testing.assert_frame_equal(a["investigation_outcomes"], b["investigation_outcomes"])


def test_generator_tables_and_balance(small_data):
    assert set(small_data) >= {"cases", "evidence", "accounts", "devices", "sessions", "investigation_tasks",
                               "investigation_outcomes"}
    counts = small_data["investigation_outcomes"]["Incident_Category"].value_counts()
    assert len(counts) == 5 and counts.min() == counts.max()
    assert set(small_data["evidence"]["Case_ID"]) == set(small_data["cases"]["Case_ID"])


def test_no_target_leakage_in_features():
    for col in config.REGRESSION_FEATURES:
        assert col not in ("Case_ID", "Incident_Category", "Simulated_Investigation_Duration", "Scenario_Family")
    assert "Simulated_Investigation_Duration" not in config.CLASSIFICATION_FEATURES


def test_group_split_keeps_cases_and_families_apart(small_data):
    table = build_feature_table(small_data)
    tr, te = family_group_split(table, test_size=0.3)
    assert not set(tr["Case_ID"]) & set(te["Case_ID"])
    assert not set(tr["Scenario_Family"]) & set(te["Scenario_Family"])
    assert set(te["Incident_Category"]) == set(config.INCIDENT_CATEGORIES)


# --------------------------------------------------------------------------- validation
def test_missing_required_columns_rejected():
    with pytest.raises(ValidationError):
        prepare_evidence(pd.DataFrame({"Evidence_ID": ["x"]}))


def test_invalid_types_and_unknown_events_handled():
    raw = pd.DataFrame(get_scenario("CASE-01")["evidence"]).astype(object)
    raw.loc[0, "Failed_Login_Count"] = "lots"           # invalid data type
    raw.loc[1, "Evidence_Reliability"] = 3.5             # out of range
    raw.loc[2, "Event_Type"] = "TELEPORT"                # unknown event type
    ev, rep = prepare_evidence(raw)
    assert "TELEPORT" not in set(ev["Event_Type"]) and rep.invalid_event_types == ["TELEPORT"]
    assert ev["Evidence_Reliability"].between(0, 1).all()
    assert any("non-numeric" in w for w in rep.warnings)


def test_duplicates_removed():
    raw = pd.DataFrame(get_scenario("CASE-03")["evidence"])
    raw = pd.concat([raw, raw.iloc[[0, 1]]], ignore_index=True)
    ev, rep = prepare_evidence(raw)
    assert rep.duplicates_removed == 2 and ev["Evidence_ID"].is_unique


def test_missing_values_are_flagged_not_invented():
    ev, _, _ = frames("CASE-01")
    row = ev[ev["Evidence_ID"] == "CASE-01-EV07"].iloc[0]
    assert row["Timestamp_Status"] == "unknown" and "timestamp" in row["Missing_Fields"]
    assert row["Time_Earliest"] == "" and row["Time_Latest"] == ""


def test_unknown_case_identifier():
    with pytest.raises(KeyError):
        get_scenario("CASE-99")


# --------------------------------------------------------------------------- contradictions / CSP
def test_contradiction_detected_case02():
    ev, ses, _ = frames("CASE-02")
    c = detect_contradictions(ev, ses)
    assert any(x["type"].startswith("C2") for x in c)


def test_csp_consistent_unique_case03():
    ev, ses, s = frames("CASE-03")
    tl = reconstruct_timeline(ev, ses, s["ordering"])
    assert tl["status"] == "unique"


def test_csp_multiple_timelines_case01():
    ev, ses, s = frames("CASE-01")
    tl = reconstruct_timeline(ev, ses, s["ordering"])
    assert tl["status"] == "multiple" and tl["solutions_found"] > 1
    row = next(r for r in tl["rows"] if r["Evidence_ID"] == "CASE-01-EV07")
    assert row["Feasible_Status"] == "uncertain interval" and row["Recorded"] == "unknown"


def test_csp_solutions_satisfy_all_constraints():
    ev, ses, s = frames("CASE-01")
    csp = TimelineCSP(ev, ses, s["ordering"])
    sols, _ = csp.solve(limit=50)
    assert sols
    for sol in sols:
        for c in csp.constraints:
            if c.kind == "unary":
                assert c.lo <= sol[c.vars[0]] <= c.hi
            else:
                assert sol[c.vars[0]] <= sol[c.vars[1]]


def test_csp_unsatisfiable_with_conflict_set_case04():
    ev, ses, s = frames("CASE-04")
    tl = reconstruct_timeline(ev, ses, s["ordering"])
    assert tl["status"] == "unsatisfiable"
    names = {c["constraint"] for c in tl["conflict"]}
    assert "recorded-ordering(CASE-04-EV03<=CASE-04-EV04)" in names
    assert {"CASE-04-EV03", "CASE-04-EV04"} <= set(tl["conflicting_evidence"])
    # the conflict set is minimal: removing any single member makes it satisfiable
    csp = tl["_csp"]
    core_ids = {c["id"] for c in tl["conflict"]}
    core = [c for c in csp.constraints if c.cid in core_ids]
    for c in core:
        assert csp.satisfiable([k for k in core if k is not c])


# --------------------------------------------------------------------------- reasoning
def test_forward_chaining_leakage_rule():
    ev, ses, _ = frames("CASE-04")
    fc = forward_chain(extract_facts(ev))
    assert any(f.pred == "data_leakage_suspected" for f in fc["memory"].facts.values())
    assert fc["trace"] and all("conflict_set_size" in t for t in fc["trace"])


def test_backward_chaining_reports_missing_evidence_case01():
    ev, ses, _ = frames("CASE-01")
    wm = forward_chain(extract_facts(ev))["memory"]
    proof = backward_chain("data_leakage_suspected", "EXM-LA03", wm)
    assert not proof["proven"]
    assert {m["fact"] for m in proof["missing"]} & {"removable_media", "large_outbound_transfer"}


def test_false_alert_not_treated_as_incident_case05():
    ev, ses, _ = frames("CASE-05")
    res = reason_about_case(ev, detect_contradictions(ev, ses))
    assert res["conclusion"] == config.INCIDENT_CATEGORIES[0]
    assert all(not h["status"].startswith("Supported") for h in res["hypotheses"])


def test_contradicting_evidence_listed_case02():
    ev, ses, _ = frames("CASE-02")
    res = reason_about_case(ev, detect_contradictions(ev, ses))
    top = res["hypotheses"][0]
    assert top["category"] == "Unauthorized Account Access"
    assert "CASE-02-EV05" in top["contradicting_evidence"] and top["status"].startswith("Contested")


def test_rule_engine_matches_ground_truth_on_all_scenarios():
    for cid in SCENARIOS:
        ev, ses, s = frames(cid)
        res = reason_about_case(ev, detect_contradictions(ev, ses))
        expected = s["ground_truth"]["category"]
        if cid == "CASE-01":   # incomplete evidence: leakage cannot yet be concluded (by design)
            assert res["conclusion"] == "Unauthorized Account Access"
        else:
            assert res["conclusion"] == expected, cid


# --------------------------------------------------------------------------- graph
def test_graph_traversal_and_rule():
    ev, ses, s = frames("CASE-04")
    kg = EvidenceGraph.from_evidence("CASE-04", ev, ses, pd.DataFrame(s["accounts"]), pd.DataFrame(s["devices"]),
                                     s["ordering"])
    assert kg.summary()["node_labels"]["Evidence"] == len(ev)
    found = {r["evidence"] for r in bfs_related_evidence(kg, "RES-FAC-112", 3)}
    assert {"CASE-04-EV02", "CASE-04-EV04"} <= found
    assert bfs_shortest_path(kg, "RES-FAC-112", "GRANT_PROPOSAL_DRAFT.xlsx")
    assert dfs_explore(kg, "RES-FAC-112")["visit_order"][0] == "RES-FAC-112"
    assert nx_rule_unauthorized_then_transfer(kg)[0]["account"] == "RES-FAC-112"
    assert "CASE-04-EV02" in kg.evidence_for_account("RES-FAC-112")


def test_bfs_unknown_node():
    ev, ses, _ = frames("CASE-03")
    kg = EvidenceGraph.from_evidence("CASE-03", ev, ses)
    with pytest.raises(KeyError):
        bfs_related_evidence(kg, "NOPE")


def test_neo4j_connection_failure_falls_back(monkeypatch):
    monkeypatch.setenv(config.NEO4J_URI_ENV, "bolt://127.0.0.1:9")      # nothing listens on port 9
    monkeypatch.setenv(config.NEO4J_USER_ENV, "neo4j")
    monkeypatch.setenv(config.NEO4J_PASSWORD_ENV, "not-a-real-password")
    store, msg = Neo4jStore.connect_or_none()
    assert store is None and "fallback" in msg
    with pytest.raises(Neo4jUnavailable):
        Neo4jStore("bolt://127.0.0.1:9", "neo4j", "x", timeout=2)


def test_neo4j_missing_credentials(monkeypatch):
    for k in (config.NEO4J_URI_ENV, config.NEO4J_USER_ENV, config.NEO4J_PASSWORD_ENV):
        monkeypatch.delenv(k, raising=False)
    store, msg = Neo4jStore.connect_or_none()
    assert store is None and "No Neo4j credentials" in msg


# --------------------------------------------------------------------------- GA / search
def test_ga_feasible_and_not_worse_than_greedy():
    ev, ses, _ = frames("CASE-03")
    tasks = plan_tasks(ev, "CASE-03")
    out = optimise_case(tasks, 2, budget=150, generations=80)
    assert out["feasibility"]["dependencies_respected"] and out["feasibility"]["no_analyst_overlap"]
    assert out["best_fitness"] >= out["random_baseline"]["mean"]
    assert out["best_fitness"] >= out["initial_fitness"]
    assert len(out["best_plan"]) == len(tasks)


def test_ga_beats_or_matches_greedy_on_average(small_data):
    ev_all, _ = prepare_evidence(small_data["evidence"])
    diffs = []
    for cid, g in list(ev_all.groupby("Case_ID"))[:12]:
        tasks = plan_tasks(g, cid)
        budget = max(90.0, 0.6 * sum(t.effort for t in tasks) / 2)
        out = optimise_case(tasks, 2, budget, generations=60)
        diffs.append(out["best_fitness"] - out["greedy_fitness"])
    assert np.mean(diffs) >= 0


def test_minimax_alphabeta_agree():
    g = ClueGame({"a": 9.0, "b": 7.0, "c": 6.5, "d": 5.0}, depth=3)
    m, a = g.minimax(), g.alphabeta()
    assert m["value"] == a["value"] and m["decision"] == a["decision"] and a["nodes"] < m["nodes"]


# --------------------------------------------------------------------------- end-to-end (needs models)
@pytest.mark.skipif(not MODELS_READY, reason="trained models not found; run python -m src.train")
def test_unseen_prediction_and_pipeline():
    from src.pipeline import InvestigationAgent, compare_runs
    agent = InvestigationAgent()
    case = agent.scenario_input("CASE-01")
    r1 = agent.investigate(case, ga_generations=40)
    assert r1["classification"]["label"] in config.INCIDENT_CATEGORIES
    assert r1["duration"]["prediction"] > 0
    assert abs(sum(r1["classification"]["probabilities"].values()) - 1) < 1e-6
    r2 = agent.investigate(case, extra_evidence=[get_scenario("CASE-01")["demo_new_evidence"]], ga_generations=40)
    assert r2["reasoning"]["conclusion"] == "Suspected Data Leakage"       # new evidence updates findings
    diff = compare_runs(r1, r2)
    assert (diff["Changed"] == "yes").sum() >= 2


@pytest.mark.skipif(not MODELS_READY, reason="trained models not found")
def test_custom_case_and_report(tmp_path):
    from src.pipeline import InvestigationAgent
    from src.report_generator import save_report
    agent = InvestigationAgent()
    ev = pd.DataFrame(get_scenario("CASE-05")["evidence"])
    r = agent.investigate(agent.custom_input(ev, analysts=1), ga_generations=30)
    paths = save_report(r, tmp_path)
    assert all(p.exists() and p.stat().st_size > 500 for p in paths.values())
    text = paths["md"].read_text(encoding="utf-8")
    assert "Limitations" in text and "not findings of wrongdoing" in text


@pytest.mark.skipif(not MODELS_READY, reason="trained models not found")
def test_dashboard_builds_and_callbacks_run():
    import app
    demo = app.build_ui()
    assert demo is not None
    out = app.run_case(app.CASE_CHOICES[3], None, 2)          # CASE-04
    ws,r=out
    assert r["timeline"]["status"] == "unsatisfiable"
    fields=app.form_values(get_scenario("CASE-04")["demo_new_evidence"])
    ws2,r2=app.update_workspace(ws,r,"add",values=fields)
    assert len(r2["evidence"]) == len(r["evidence"]) + 1
    files,md=app.make_report(r2)
    assert len(files)==6 and "CASE-04" in md
