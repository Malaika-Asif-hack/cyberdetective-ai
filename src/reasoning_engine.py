"""
reasoning_engine.py — Module 4 (part 2): explainable rule-based reasoning.

Knowledge levels kept strictly separate:
  OBSERVED facts   — extracted 1:1 from recorded evidence (with evidence IDs)
  DERIVED facts    — concluded by rules during forward chaining
  ML predictions   — produced by the classifier (shown side by side, never a fact)
  HYPOTHESES       — aggregated derived conclusions per incident category
  CONTRADICTIONS   — evidence that conflicts with a hypothesis
  MISSING evidence — found by backward chaining
  RECOMMENDATIONS  — defensive investigation actions

Forward chaining uses an agenda with explicit CONFLICT RESOLUTION:
  1. refraction (a rule fires at most once per subject),
  2. rule priority (salience),
  3. specificity (more conditions first),
  4. mean reliability of the matched evidence.

Scores are *Evidence Support Scores* (0-100) — rule-based and UNCALIBRATED,
never presented as probabilities.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import config


# =============================================================================
# facts and rules
# =============================================================================
@dataclass(frozen=True)
class Fact:
    pred: str
    subject: str
    evidence: frozenset = frozenset()
    confidence: float = 1.0
    kind: str = "observed"          # observed | derived
    rule: str | None = None
    note: str = ""

    @property
    def key(self) -> tuple[str, str]:
        return self.pred, self.subject


@dataclass
class Rule:
    rid: str
    name: str
    conditions: list[tuple[str, ...]]   # AND over groups, OR inside a group
    conclusion: str
    priority: int
    category: str | None = None
    level: str = "suspected"            # suspected | possible | context
    explanation: str = ""


ACCESS, LEAK, MAL, TAMP, NORM = config.INCIDENT_CATEGORIES[1], config.INCIDENT_CATEGORIES[2], \
    config.INCIDENT_CATEGORIES[3], config.INCIDENT_CATEGORIES[4], config.INCIDENT_CATEGORIES[0]

RULES: list[Rule] = [
    Rule("R1", "Credential-attack pattern", [("failed_login_burst",), ("unusual_login",)],
         "account_compromise_suspected", 78, ACCESS,
         explanation="IF a burst of failed logins AND an unusual successful login are recorded for the same "
                     "account THEN possible account compromise."),
    Rule("R2", "Access after suspected compromise",
         [("account_compromise_suspected",), ("unauthorized_file_access", "unauthorized_permission_change")],
         "unauthorized_access_suspected", 82, ACCESS,
         explanation="IF an account is suspected compromised AND it accessed resources without authorisation "
                     "THEN unauthorised account access is suspected."),
    Rule("R2c", "Unusual login with unauthorised access", [("unusual_login",), ("unauthorized_file_access",)],
         "unauthorized_access_suspected", 70, ACCESS,
         explanation="IF an unusual login AND unauthorised file access are recorded for the same account THEN "
                     "unauthorised access is suspected."),
    Rule("R2b", "Unauthorised file access recorded", [("unauthorized_file_access",)],
         "unauthorized_access_possible", 40, ACCESS, level="possible",
         explanation="A single unauthorised file access is weak evidence on its own."),
    Rule("R3", "Data-leakage pattern (access + transfer)",
         [("unusual_login", "unauthorized_access_suspected"), ("unauthorized_file_access",),
          ("large_outbound_transfer",)], "data_leakage_suspected", 92, LEAK,
         explanation="IF an unusual login is recorded AND unauthorised file access is observed AND a related "
                     "unexpected outbound transfer is recorded THEN possible data leakage."),
    Rule("R3b", "Copy to removable media", [("file_copied",), ("removable_media",),
                                            ("unauthorized_file_access", "unauthorized_access_suspected")],
         "data_leakage_suspected", 88, LEAK,
         explanation="IF files were copied without authorisation AND removable media was connected in the same "
                     "account's activity THEN possible data leakage via removable media."),
    Rule("R3c", "Copy followed by outbound transfer", [("file_copied",), ("large_outbound_transfer",)],
         "data_leakage_suspected", 84, LEAK,
         explanation="IF a file copy AND a large unexpected outbound transfer are recorded for the same account "
                     "THEN possible data leakage."),
    Rule("R3d", "Unexplained outbound transfer", [("large_outbound_transfer",)],
         "data_leakage_possible", 45, LEAK, level="possible",
         explanation="A large unexpected transfer alone is weak evidence of leakage."),
    Rule("R4", "Malware indicators on device", [("malware_alert",), ("suspicious_process", "beaconing")],
         "malware_suspected", 90, MAL,
         explanation="IF an AV/EDR alert AND anomalous process or beaconing are observed on the same device THEN "
                     "a malware-related incident is suspected."),
    Rule("R4b", "Behavioural malware pattern", [("suspicious_process",), ("beaconing",)],
         "malware_suspected", 76, MAL,
         explanation="IF anomalous processes AND periodic beaconing are observed on a device THEN malware is suspected."),
    Rule("R4c", "Single endpoint alert", [("malware_alert", "beaconing", "suspicious_process")],
         "malware_possible", 35, MAL, level="possible",
         explanation="One endpoint indicator alone is weak evidence."),
    Rule("R5", "Unauthorised change with misuse",
         [("unauthorized_permission_change",), ("unauthorized_deletion", "unauthorized_file_access")],
         "tampering_suspected", 74, TAMP,
         explanation="IF permissions were changed without authorisation AND files were deleted/accessed without "
                     "authorisation THEN suspicious file/permission tampering."),
    Rule("R5b", "Unauthorised permission change", [("unauthorized_permission_change",)],
         "tampering_possible", 52, TAMP, level="possible",
         explanation="An unauthorised permission change alone needs verification."),
    Rule("R5c", "Unauthorised deletion", [("unauthorized_deletion",)], "tampering_possible", 52, TAMP,
         level="possible", explanation="An unauthorised deletion alone needs verification."),
    Rule("R6", "Documented authorisation", [("authorization_record",)], "authorized_activity", 95, None,
         level="context", explanation="IF a change-management authorisation exists for an account THEN its "
                                      "activity has a documented benign explanation that must be checked."),
]
PREDICATE_CATEGORY = {"account_compromise_suspected": ACCESS, "unauthorized_access_suspected": ACCESS,
                      "unauthorized_access_possible": ACCESS, "data_leakage_suspected": LEAK,
                      "data_leakage_possible": LEAK, "malware_suspected": MAL, "malware_possible": MAL,
                      "tampering_suspected": TAMP, "tampering_possible": TAMP}
GOALS = {ACCESS: "unauthorized_access_suspected", LEAK: "data_leakage_suspected",
         MAL: "malware_suspected", TAMP: "tampering_suspected"}

EVIDENCE_NEEDED = {
    "failed_login_burst": "authentication logs showing repeated failed logins",
    "unusual_login": "login geolocation / device-fingerprint records",
    "unauthorized_file_access": "file-access audit records with permission status",
    "file_copied": "file-copy audit records",
    "removable_media": "USB / removable-media connection logs",
    "large_outbound_transfer": "DLP / proxy records of outbound transfers with volume",
    "malware_alert": "EDR / antivirus alert records",
    "suspicious_process": "process-execution telemetry from the device",
    "beaconing": "netflow records showing periodic outbound connections",
    "unauthorized_permission_change": "ACL change history with approval status",
    "unauthorized_deletion": "file-deletion audit records",
    "authorization_record": "change-management ticket or data-owner approval",
}


# =============================================================================
# observed fact extraction
# =============================================================================
def extract_facts(evidence: pd.DataFrame) -> list[Fact]:
    """Map each recorded evidence row to zero or more OBSERVED facts."""
    facts: list[Fact] = []

    def add(pred, subj, r, note=""):
        if subj:
            facts.append(Fact(pred, subj, frozenset([r["Evidence_ID"]]), float(r["Evidence_Reliability"]),
                              "observed", None, note))

    for _, r in evidence.iterrows():
        et, acc, dev, perm = r["Event_Type"], r["Account_ID"], r["Device_ID"], r["Permission_Status"]
        if et == "LOGIN_FAILED" and r["Failed_Login_Count"] >= 5:
            add("failed_login_burst", acc, r, f"{int(r['Failed_Login_Count'])} failed attempts")
        if et == "LOGIN_UNUSUAL" or r["Unusual_Login_Indicator"] > 0:
            add("unusual_login", acc, r)
        if et in ("FILE_READ", "FILE_COPY") and perm == "unauthorized":
            add("unauthorized_file_access", acc, r, r["File_ID"])
        if et == "FILE_COPY":
            add("file_copied", acc, r, r["File_ID"])
        if et == "DATA_TRANSFER_OUT":
            mb = r["Data_Transfer_MB"]
            if perm == "authorized" or r["Destination"] == "approved_backup":
                add("authorized_transfer", acc, r, f"{mb} MB to {r['Destination']}")
            elif perm == "unauthorized" or (pd.notna(mb) and mb >= 100):
                add("large_outbound_transfer", acc, r, f"{mb if pd.notna(mb) else 'unknown'} MB")
        if et == "USB_CONNECT":
            add("removable_media", acc or dev, r)
        if et == "AV_ALERT":
            add("malware_alert", dev, r)
        if et == "PROCESS_ANOMALY":
            add("suspicious_process", dev, r)
        if et == "NETWORK_BEACON":
            add("beaconing", dev, r)
        if et == "PERMISSION_CHANGE":
            add({"unauthorized": "unauthorized_permission_change", "authorized": "authorized_change"}
                .get(perm, "unverified_permission_change"), acc, r)
        if et == "FILE_DELETE" and perm == "unauthorized":
            add("unauthorized_deletion", acc, r, r["File_ID"])
        if et == "MAINTENANCE_TICKET" and perm == "authorized":
            add("authorization_record", acc, r, r.get("Description", ""))
            add("maintenance_window", dev, r, r.get("Description", ""))
    return facts


# =============================================================================
# working memory + forward chaining
# =============================================================================
class WorkingMemory:
    def __init__(self, facts: list[Fact]):
        self.facts: dict[tuple[str, str], Fact] = {}
        for f in facts:
            self.add(f)

    def add(self, f: Fact) -> bool:
        old = self.facts.get(f.key)
        if old is None:
            self.facts[f.key] = f
            return True
        if f.kind == "observed":   # merge evidence of repeated observations
            ev = old.evidence | f.evidence
            conf = max(old.confidence, f.confidence)
            self.facts[f.key] = Fact(f.pred, f.subject, ev, conf, "observed", None, old.note or f.note)
        return False

    def get(self, pred: str, subject: str) -> Fact | None:
        return self.facts.get((pred, subject))

    def subjects(self) -> set[str]:
        return {s for _, s in self.facts}


def _match(rule: Rule, wm: WorkingMemory, subject: str) -> list[Fact] | None:
    matched = []
    for group in rule.conditions:
        options = [wm.get(p, subject) for p in group]
        options = [o for o in options if o is not None]
        if not options:
            return None
        matched.append(max(options, key=lambda f: f.confidence))
    return matched


def forward_chain(facts: list[Fact], rules: list[Rule] = RULES, max_cycles: int = 200) -> dict:
    """Data-driven inference with an agenda and explicit conflict resolution."""
    wm = WorkingMemory(facts)
    fired: set[tuple[str, str]] = set()
    trace = []
    for cycle in range(1, max_cycles + 1):
        conflict_set = []
        for rule in rules:
            for subj in sorted(wm.subjects()):
                if (rule.rid, subj) in fired:            # refraction
                    continue
                m = _match(rule, wm, subj)
                if m is not None:
                    rel = sum(f.confidence for f in m) / len(m)
                    conflict_set.append((rule, subj, m, rel))
        if not conflict_set:
            break
        conflict_set.sort(key=lambda x: (-x[0].priority, -len(x[0].conditions), -x[3]))
        rule, subj, m, rel = conflict_set[0]
        fired.add((rule.rid, subj))
        ev = frozenset().union(*[f.evidence for f in m])
        new = Fact(rule.conclusion, subj, ev, round(rel, 3), "derived", rule.rid)
        added = wm.add(new)
        trace.append({"cycle": cycle, "rule": rule.rid, "rule_name": rule.name, "subject": subj,
                      "matched": [f"{f.pred}({f.subject})" for f in m], "conclusion": f"{rule.conclusion}({subj})",
                      "new_fact": added, "conflict_set_size": len(conflict_set),
                      "competing": [f"{r.rid}/{s}" for r, s, _, _ in conflict_set[1:4]]})
    return {"memory": wm, "trace": trace}


# =============================================================================
# backward chaining
# =============================================================================
def missing_options(goal: str, subject: str, wm: WorkingMemory) -> list[dict]:
    """For every rule that could prove `goal`, which observable facts are missing?
    Returns the alternatives with the fewest missing facts (any ONE alternative suffices)."""
    opts = []
    for r in [r for r in RULES if r.conclusion == goal]:
        node = backward_chain(goal, subject, wm, only_rule=r.rid)
        opts.append({"rule": r.rid, "rule_name": r.name, "proven": node["proven"], "missing": node["missing"]})
    if not opts or any(o["proven"] for o in opts):
        return []
    k = min(len(o["missing"]) for o in opts)
    return [o for o in opts if len(o["missing"]) == k]


def backward_chain(goal: str, subject: str, wm: WorkingMemory, rules: list[Rule] = RULES,
                   depth: int = 0, visited=None, only_rule: str | None = None) -> dict:
    """Goal-driven proof search. Returns a proof tree with the missing leaves.

    A goal is PROVEN if it is a known fact or some rule concluding it has every
    condition group satisfied (recursively). Unprovable observable leaves are
    reported as MISSING evidence together with what should be collected.
    """
    visited = set() if visited is None else visited
    f = wm.get(goal, subject)
    if f is not None:
        return {"goal": f"{goal}({subject})", "proven": True, "evidence": sorted(f.evidence), "missing": [],
                "children": []}
    candidates = [r for r in rules if r.conclusion == goal and (only_rule is None or r.rid == only_rule)]
    if not candidates or (goal, subject) in visited or depth > 6:
        need = EVIDENCE_NEEDED.get(goal, goal)
        return {"goal": f"{goal}({subject})", "proven": False, "evidence": [], "children": [],
                "missing": [{"fact": goal, "subject": subject, "collect": need}]}
    visited = visited | {(goal, subject)}
    best = None
    for r in sorted(candidates, key=lambda r: -r.priority):
        children, missing, ok = [], [], True
        for group in r.conditions:
            alts = [backward_chain(p, subject, wm, rules, depth + 1, visited) for p in group]
            proven = [a for a in alts if a["proven"]]
            if proven:
                children.append(proven[0])
            else:
                ok = False
                cheapest = min(alts, key=lambda a: len(a["missing"]))
                children.append(cheapest)
                missing += cheapest["missing"]
        node = {"goal": f"{goal}({subject})", "rule": r.rid, "proven": ok, "children": children,
                "missing": missing, "evidence": sorted({e for c in children for e in c["evidence"]})}
        if ok:
            return node
        if best is None or len(missing) < len(best["missing"]):
            best = node
    return best


def explain_proof(node: dict, indent: int = 0) -> list[str]:
    pad = "  " * indent
    status = "PROVEN" if node["proven"] else "NOT PROVEN"
    rule = f" via {node['rule']}" if node.get("rule") else ""
    ev = f" [evidence: {', '.join(node['evidence'])}]" if node["proven"] and node["evidence"] else ""
    lines = [f"{pad}- {node['goal']}{rule}: {status}{ev}"]
    if not node["proven"] and not node["children"]:
        for m in node["missing"]:
            lines[-1] += f" -> collect {m['collect']}"
    for c in node["children"]:
        lines += explain_proof(c, indent + 1)
    return lines


# =============================================================================
# hypothesis generation, contradiction analysis, conflict resolution
# =============================================================================
CONTRA_PREDS = {ACCESS: ("authorization_record", "authorized_change"),
                LEAK: ("authorized_transfer", "authorization_record"),
                TAMP: ("authorized_change", "authorization_record"),
                MAL: ("maintenance_window",)}
STAGE = {LEAK: 3, ACCESS: 2, MAL: 2, TAMP: 1}


def generate_hypotheses(wm: WorkingMemory, evidence: pd.DataFrame, contradictions: list[dict],
                        account_devices: dict[str, set] | None = None) -> list[dict]:
    """Aggregate derived conclusions into one hypothesis per category and score them."""
    rel = evidence.set_index("Evidence_ID")["Evidence_Reliability"].to_dict()
    perm = evidence.set_index("Evidence_ID")["Permission_Status"].to_dict()
    rule_by_id = {r.rid: r for r in RULES}
    hyps: dict[str, dict] = {}
    for f in wm.facts.values():
        cat = PREDICATE_CATEGORY.get(f.pred)
        if f.kind != "derived" or cat is None:
            continue
        r = rule_by_id[f.rule]
        h = hyps.setdefault(cat, {"category": cat, "subjects": set(), "support": set(), "rules": [],
                                  "priority": 0, "level": "possible"})
        h["subjects"].add(f.subject)
        h["support"] |= set(f.evidence)
        h["rules"].append({"rule": r.rid, "name": r.name, "subject": f.subject, "explanation": r.explanation,
                           "evidence": sorted(f.evidence)})
        h["priority"] = max(h["priority"], r.priority)
        if r.level == "suspected":
            h["level"] = "suspected"
    out = []
    for cat, h in hyps.items():
        support = sorted(h["support"])
        # contradicting evidence: authorisation records on the same subjects (or devices they use)
        contra, contra_notes = set(), []
        subjects = set(h["subjects"])
        if account_devices:
            for s in list(subjects):
                subjects |= account_devices.get(s, set())
        for p in CONTRA_PREDS.get(cat, ()):
            for s in subjects:
                f = wm.get(p, s)
                if f:
                    contra |= set(f.evidence)
                    contra_notes.append(f"{p}({s}) recorded in {', '.join(sorted(f.evidence))}")
        for c in contradictions:   # record-level conflicts touching supporting evidence
            if set(c["evidence_ids"]) & set(support):
                others = [e for e in c["evidence_ids"] if e not in support]
                contra |= set(others)
                contra_notes.append(f"{c['type']}: {c['detail']}")
                if not others:
                    contra |= set(c["evidence_ids"]) & set(support)
        contra -= set(support) - {e for c in contradictions for e in c["evidence_ids"]}
        mean_rel = sum(rel.get(e, 0.6) for e in support) / max(1, len(support))
        explicit_unauth = sum(perm.get(e) == "unauthorized" for e in support) / max(1, len(support))
        contra_strength = max((rel.get(e, 0.6) for e in contra), default=0.0)
        penalty = 30 * contra_strength * (1 - 0.5 * explicit_unauth)
        score = h["priority"] * (0.6 + 0.4 * mean_rel) + min(6, len(support)) - penalty
        score = max(0.0, min(100.0, score))
        if contra and penalty >= 18 and h["level"] != "suspected":
            status = "Benign explanation more likely — verify authorisation"
        elif contra:
            status = "Contested — contradictory evidence must be resolved"
        elif h["level"] == "suspected":
            status = "Supported — requires human verification"
        else:
            status = "Weak — insufficient evidence"
        out.append({
            "id": config.CATEGORY_SHORT[cat], "category": cat, "title": f"{cat}",
            "level": h["level"], "score": round(score, 1), "status": status,
            "subjects": sorted(h["subjects"]), "rules_triggered": h["rules"],
            "supporting_evidence": support, "contradicting_evidence": sorted(contra),
            "contradiction_notes": contra_notes, "mean_support_reliability": round(mean_rel, 2),
        })
    return resolve_conflicts(out)


def resolve_conflicts(hyps: list[dict]) -> list[dict]:
    """Rank competing hypotheses.

    Order: (1) 'suspected' before 'possible'; (2) Evidence Support Score;
    (3) investigation stage (leakage > access/malware > tampering) as tie-break.
    The first hypothesis is PRIMARY; the rest are ALTERNATIVE hypotheses.
    """
    hyps.sort(key=lambda h: (h["level"] != "suspected", -h["score"], -STAGE.get(h["category"], 0)))
    for i, h in enumerate(hyps):
        h["rank"] = i + 1
        h["role"] = "primary" if i == 0 else "alternative"
    return hyps


def conclude_category(hyps: list[dict], threshold: float = 45.0) -> tuple[str, str]:
    """Rule-engine case-level conclusion (used for evaluation against ground truth)."""
    strong = [h for h in hyps if h["level"] == "suspected" and h["score"] >= threshold
              and not h["status"].startswith("Benign")]
    if strong:
        return strong[0]["category"], f"primary hypothesis {strong[0]['id']} (score {strong[0]['score']})"
    weak = [h for h in hyps if h["score"] >= 30 and not h["contradicting_evidence"]]
    if weak:
        return weak[0]["category"], (f"only a WEAK, uncontested hypothesis ({weak[0]['id']}, score "
                                     f"{weak[0]['score']}) — retained but needs more evidence")
    return NORM, "no supported incident hypothesis — consistent with authorised/normal activity (verify)"


# =============================================================================
# defensive recommendations
# =============================================================================
def recommend_actions(hyps: list[dict], contradictions: list[dict], missing: list[dict]) -> list[dict]:
    acts, n = [], 0

    def add(text, hyp=None, why=""):
        nonlocal n
        n += 1
        acts.append({"id": f"A{n:02d}", "action": text, "hypothesis_id": hyp, "reason": why})

    add("Preserve and hash all collected evidence sources before further analysis (chain of custody).",
        None, "standard first step")
    for h in hyps[:3]:
        subj = ", ".join(h["subjects"][:3])
        if h["category"] == ACCESS:
            add(f"Review every session initiated by account(s) {subj}.", h["id"], h["status"])
            add(f"Coordinate a credential reset and MFA check for {subj} with the account owner, pending verification.",
                h["id"], "limit further unauthorised use while investigation continues")
        elif h["category"] == LEAK:
            add(f"Verify with the data owner whether files handled by {subj} were authorised to leave the system.",
                h["id"], h["status"])
            add("Preserve DLP / removable-media records and image the involved device for copy artefacts.",
                h["id"], "needed to confirm or reject leakage")
        elif h["category"] == MAL:
            add(f"Isolate device(s) {subj} from the network for forensic imaging (defensive containment).",
                h["id"], h["status"])
            add("Check neighbouring devices for the same indicators (EDR sweep).", h["id"], "possible spread")
        elif h["category"] == TAMP:
            add(f"Compare current ACLs touched by {subj} against the approved baseline and restore if unapproved.",
                h["id"], h["status"])
        if h["contradicting_evidence"]:
            add(f"Resolve contradiction for {h['id']}: verify records {', '.join(h['contradicting_evidence'][:4])} "
                "with their source owners.", h["id"], "contradictory evidence")
    for c in contradictions:
        if c["type"].startswith("C1") or c["type"].startswith("C3"):
            add(f"Verify clock synchronisation of the source for {', '.join(c['evidence_ids'])}.", None, c["type"])
    for m in missing[:4]:
        add(f"Collect {m['collect']} for {m['subject']}.", None, "missing evidence (backward chaining)")
    if not hyps or all(h["status"].startswith("Benign") for h in hyps):
        add("Confirm the change ticket scope with the approver; if confirmed, document as a false positive and "
            "tune the alert rule.", None, "benign explanation")
    return acts


# =============================================================================
# public entry point
# =============================================================================
def reason_about_case(evidence: pd.DataFrame, contradictions: list[dict],
                      account_devices: dict[str, set] | None = None, ml_category: str | None = None) -> dict:
    observed = extract_facts(evidence)
    fc = forward_chain(observed)
    wm = fc["memory"]
    hyps = generate_hypotheses(wm, evidence, contradictions, account_devices)
    subjects = sorted({f.subject for f in observed})
    # backward chaining: a proof tree for every incident goal (best subject)
    proofs, options = {}, {}
    for cat, goal in GOALS.items():
        best, best_opts = None, None
        for s in subjects:
            p = backward_chain(goal, s, wm)
            if best is None or (p["proven"] and not best["proven"]) or \
                    (p["proven"] == best["proven"] and len(p["missing"]) < len(best["missing"])):
                best = p
                best_opts = missing_options(goal, s, wm)
        if best is not None:
            proofs[cat], options[cat] = best, best_opts or []
    # which goals deserve an evidence request?  (hypothesised, ML-predicted, or one fact away)
    hyp_cats = {h["category"] for h in hyps}
    targets = [c for c in GOALS if not proofs.get(c, {"proven": True})["proven"] and (
        c in hyp_cats or c == ml_category or (options[c] and len(options[c][0]["missing"]) == 1))]
    missing = []
    for cat in targets:
        alts = options[cat]
        for o in alts:
            for m in o["missing"]:
                missing.append({**m, "for_hypothesis": config.CATEGORY_SHORT[cat], "rule": o["rule"],
                                "alternatives": len(alts)})
    for h in hyps:
        p = proofs.get(h["category"])
        h["evidence_needed"] = [m for m in missing if m["for_hypothesis"] == h["id"]]
        h["proof"] = explain_proof(p) if p else []
    conclusion, why = conclude_category(hyps)
    seen, uniq_missing = set(), []
    for m in missing:
        if (m["fact"], m["subject"]) not in seen:
            seen.add((m["fact"], m["subject"]))
            uniq_missing.append(m)
    return {
        "observed_facts": [f for f in wm.facts.values() if f.kind == "observed"],
        "derived_facts": [f for f in wm.facts.values() if f.kind == "derived"],
        "trace": fc["trace"], "hypotheses": hyps, "conclusion": conclusion, "conclusion_reason": why,
        "proofs": {k: explain_proof(v) for k, v in proofs.items()}, "missing_evidence": uniq_missing,
        "recommendations": recommend_actions(hyps, contradictions, uniq_missing),
    }


def facts_table(facts: list[Fact]) -> pd.DataFrame:
    return pd.DataFrame([{"Kind": f.kind, "Fact": f"{f.pred}({f.subject})", "Rule": f.rule or "",
                          "Evidence": ", ".join(sorted(f.evidence)), "Confidence": round(f.confidence, 2),
                          "Note": f.note} for f in facts])
