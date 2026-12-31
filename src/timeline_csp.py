"""
timeline_csp.py — Constraint Satisfaction Problem for timeline reconstruction (Lab 11).

Variables   : occurrence time of every evidence record that can be placed in time
              (minutes after a case reference time, 5-minute grid + recorded points).
Domains     : the recorded timestamp (confirmed), the recorded interval, the
              enclosing session window, or — if nothing is recorded — the case window.
Constraints : every constraint is an explicit, named object so it can appear in
              an explanation or in a conflict set:
                * recorded-time     (unary)   lo <= t(e) <= hi
                * session-window    (unary)   event lies inside its login session
                * login-first       (binary)  t(login) <= t(e) for events of that session
                * logout-last       (binary)  t(e) <= t(logout)
                * recorded-ordering (binary)  t(a) <= t(b) from explicit evidence facts
Solver      : backtracking search with MRV variable ordering and forward checking
              (bounds propagation on the precedence constraints).

Results distinguish: a unique timeline, MULTIPLE valid timelines (never claims one is
established; missing times are shown as feasible intervals, not invented values) and
UNSATISFIABLE timelines, for which a minimal conflicting constraint set is computed
with a deletion filter.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import timedelta

import pandas as pd

STEP = 5


@dataclass
class Constraint:
    cid: str
    kind: str           # unary | prec
    vars: tuple
    lo: int | None = None
    hi: int | None = None
    name: str = ""
    explanation: str = ""


class TimelineCSP:
    def __init__(self, evidence: pd.DataFrame, sessions: pd.DataFrame | None = None,
                 ordering: list | None = None, step: int = STEP):
        self.ev = evidence.copy()
        self.sessions = sessions if sessions is not None else pd.DataFrame(
            columns=["Session_ID", "Session_Start", "Session_End"])
        self.ordering = ordering or []
        self.step = step
        self._build()

    # ------------------------------------------------------------------ build
    def _to_min(self, s) -> int | None:
        if s is None or (isinstance(s, float) and pd.isna(s)) or str(s) in ("", "nan", "NaT"):
            return None
        return int((pd.Timestamp(str(s)).to_pydatetime() - self.t0_py).total_seconds() // 60)

    def label(self, m: int) -> str:
        return (self.t0_py + timedelta(minutes=int(m))).strftime("%Y-%m-%d %H:%M")

    def _build(self) -> None:
        times = []
        for c in ("Time_Earliest", "Time_Latest"):
            times += [pd.Timestamp(t) for t in self.ev[c] if t]
        for c in ("Session_Start", "Session_End"):
            times += [pd.Timestamp(str(t)) for t in self.sessions[c] if pd.notna(t) and str(t) not in ("", "nan")]
        if not times:
            times = [pd.Timestamp("2026-01-01 00:00")]
        self.t0 = min(times).floor("h").to_pydatetime() - timedelta(hours=1)
        self.t0_py = self.t0
        end = max(times).ceil("h").to_pydatetime() + timedelta(hours=1)
        self.horizon = int((end - self.t0_py).total_seconds() // 60)
        sess = {r["Session_ID"]: r for _, r in self.sessions.iterrows()}
        self.vars, self.meta, self.constraints = [], {}, []
        n = 0

        def add(kind, vars_, lo=None, hi=None, name="", expl=""):
            nonlocal n
            n += 1
            self.constraints.append(Constraint(f"K{n:02d}", kind, tuple(vars_), lo, hi, name, expl))

        for _, r in self.ev.iterrows():
            e = r["Evidence_ID"]
            in_session = r["Session_ID"] in sess and any(pd.notna(sess[r["Session_ID"]][c]) and str(sess[r["Session_ID"]][c]) not in ("", "nan", "NaT") for c in ("Session_Start","Session_End"))
            has_time = bool(r["Time_Earliest"] or r["Time_Latest"])
            if not has_time and (not in_session or not all(pd.notna(sess[r["Session_ID"]][c]) and str(sess[r["Session_ID"]][c]) not in ("", "nan", "NaT") for c in ("Session_Start","Session_End"))):
                continue                               # cannot be placed in time at all
            self.vars.append(e)
            lo, hi = self._to_min(r["Time_Earliest"]), self._to_min(r["Time_Latest"])
            status = "unknown" if lo is None and hi is None else ("confirmed" if lo == hi else "interval")
            self.meta[e] = {"type": r["Event_Type"], "status": status, "recorded": (lo, hi),
                            "session": r["Session_ID"], "reliability": r.get("Evidence_Reliability", None)}
            if status != "unknown":
                lo = 0 if lo is None else lo
                hi = self.horizon if hi is None else hi
                add("unary", [e], lo, hi, f"recorded-time({e})",
                    f"{e} was recorded at {r['Time_Earliest']}" + ("" if status == "confirmed" else f" .. {r['Time_Latest']}"))
            if in_session:
                s = sess[r["Session_ID"]]
                s_lo, s_hi = self._to_min(s["Session_Start"]), self._to_min(s["Session_End"])
                if r["Event_Type"] == "LOGIN_FAILED":
                    if s_lo is not None:
                        add("unary", [e], 0, s_lo, f"session-window({e},{r['Session_ID']})",
                            f"failed attempts precede session {r['Session_ID']} start")
                else:
                    add("unary", [e], s_lo if s_lo is not None else 0, s_hi if s_hi is not None else self.horizon,
                        f"session-window({e},{r['Session_ID']})",
                        f"{e} belongs to session {r['Session_ID']} ({s['Session_Start']} – {s['Session_End'] or 'end unknown'})")
        # login-first / logout-last inside each session
        for sid, g in self.ev[self.ev["Evidence_ID"].isin(self.vars)].groupby("Session_ID"):
            if not sid:
                continue
            logins = g[g["Event_Type"].isin(["LOGIN_SUCCESS", "LOGIN_UNUSUAL"])]["Evidence_ID"].tolist()
            logouts = g[g["Event_Type"] == "LOGOUT"]["Evidence_ID"].tolist()
            others = g[~g["Event_Type"].isin(["LOGIN_SUCCESS", "LOGIN_UNUSUAL", "LOGOUT", "LOGIN_FAILED"])]["Evidence_ID"]
            for login in logins[:1]:
                for e in others:
                    add("prec", [login, e], name=f"login-first({login}<={e})",
                        expl=f"events of session {sid} cannot happen before its login {login}")
            for logout in logouts[:1]:
                for e in list(others) + logins[:1]:
                    add("prec", [e, logout], name=f"logout-last({e}<={logout})",
                        expl=f"events of session {sid} cannot happen after its logout {logout}")
        for a, b, reason in self.ordering:
            if a in self.vars and b in self.vars:
                add("prec", [a, b], name=f"recorded-ordering({a}<={b})", expl=reason)

    # ------------------------------------------------------------------ solving
    def initial_domains(self, constraints) -> dict[str, list[int]] | None:
        grid = set(range(0, self.horizon + 1, self.step))
        for c in constraints:                       # make recorded endpoints representable
            if c.kind == "unary":
                grid |= {c.lo, c.hi}
        base = sorted(grid)
        doms = {v: base for v in self.vars}
        for c in constraints:
            if c.kind == "unary":
                v = c.vars[0]
                doms[v] = [x for x in doms[v] if c.lo <= x <= c.hi]
                if not doms[v]:
                    return None
        return doms

    @staticmethod
    def propagate(doms, precs) -> dict | None:
        """Forward checking / bounds consistency for t(a) <= t(b) constraints."""
        doms = dict(doms)
        changed = True
        while changed:
            changed = False
            for a, b in precs:
                if not doms[a] or not doms[b]:
                    return None
                lo_a, hi_b = doms[a][0], doms[b][-1]
                nb = [x for x in doms[b] if x >= lo_a]
                na = [x for x in doms[a] if x <= hi_b]
                if len(nb) != len(doms[b]) or len(na) != len(doms[a]):
                    doms[a], doms[b] = na, nb
                    changed = True
                    if not na or not nb:
                        return None
        return doms

    def _search(self, doms, precs, limit, out, stats):
        stats["nodes"] += 1
        unassigned = [v for v in doms if len(doms[v]) > 1]
        if not unassigned:
            out.append({v: d[0] for v, d in doms.items()})
            return
        var = min(unassigned, key=lambda v: len(doms[v]))          # MRV heuristic
        for val in doms[var]:
            if len(out) >= limit:
                return
            nd = dict(doms)
            nd[var] = [val]
            nd = self.propagate(nd, precs)
            if nd is not None:
                self._search(nd, precs, limit, out, stats)
            else:
                stats["backtracks"] += 1

    def solve(self, constraints=None, limit: int = 1) -> tuple[list[dict], dict]:
        constraints = self.constraints if constraints is None else constraints
        stats = {"nodes": 0, "backtracks": 0}
        doms = self.initial_domains(constraints)
        if doms is None:
            return [], stats
        precs = [c.vars for c in constraints if c.kind == "prec"]
        doms = self.propagate(doms, precs)
        if doms is None:
            return [], stats
        out: list[dict] = []
        self._search(doms, precs, limit, out, stats)
        return out, stats

    def satisfiable(self, constraints) -> bool:
        return bool(self.solve(constraints, limit=1)[0])

    def conflict_set(self) -> list[Constraint]:
        """Deletion filter: a minimal set of constraints that is still unsatisfiable."""
        core = list(self.constraints)
        for c in list(core):
            trial = [k for k in core if k is not c]
            if not self.satisfiable(trial):
                core = trial
        return core

    # ------------------------------------------------------------------ analysis
    def analyse(self, solution_limit: int = 500) -> dict:
        t_start = time.perf_counter()
        if not self.vars:
            return {"status": "no-time-information", "variables": 0, "constraints": 0, "rows": [],
                    "explanation": "No evidence record can be placed in time."}
        sols, stats = self.solve(limit=solution_limit)
        res = {"variables": len(self.vars), "constraints": len(self.constraints),
               "nodes_explored": stats["nodes"], "backtracks": stats["backtracks"]}
        if not sols:
            core = self.conflict_set()
            res.update({
                "status": "unsatisfiable", "solutions_found": 0, "rows": self._rows(None),
                "conflict": [{"id": c.cid, "constraint": c.name, "explanation": c.explanation} for c in core],
                "conflicting_evidence": sorted({v for c in core for v in c.vars}),
                "explanation": ("No timeline satisfies all recorded constraints. The minimal conflicting set "
                                "below cannot all be true; at least one recorded time or ordering fact is wrong "
                                "(e.g. clock skew) and must be verified. No timeline is asserted."),
            })
        else:
            doms = self.propagate(self.initial_domains(self.constraints),
                                  [c.vars for c in self.constraints if c.kind == "prec"])
            n = len(sols)
            status = "unique" if n == 1 else "multiple"
            orders = self._pairwise_orders(doms)
            res.update({
                "status": status, "solutions_found": n, "solution_cap": solution_limit,
                "rows": self._rows(doms), "earliest_timeline": {v: self.label(d[0]) for v, d in doms.items()},
                "latest_timeline": {v: self.label(d[-1]) for v, d in doms.items()},
                "uncertain_orderings": orders,
                "explanation": ("Exactly one timeline satisfies all constraints." if n == 1 else
                                f"{'At least ' if n >= solution_limit else ''}{n} timelines satisfy all constraints. "
                                "Events with uncertain times are shown as feasible intervals; no single timeline "
                                "is claimed to be established."),
            })
        res["runtime_ms"] = round((time.perf_counter() - t_start) * 1000, 1)
        return res

    def _pairwise_orders(self, doms) -> list[dict]:
        """Pairs whose relative order is NOT fixed by the constraints."""
        out = []
        uncertain = [v for v in self.vars if len(doms[v]) > 1]
        for a in uncertain:
            for b in self.vars:
                if a == b or (b in uncertain and b < a):
                    continue
                if doms[a][0] < doms[b][-1] and doms[b][0] < doms[a][-1]:
                    out.append({"a": a, "b": b, "note": f"order of {a} and {b} cannot be determined"})
        return out[:25]

    def _rows(self, doms) -> list[dict]:
        rows = []
        for v in self.vars:
            m = self.meta[v]
            lo, hi = m["recorded"]
            row = {"Evidence_ID": v, "Event_Type": m["type"], "Session": m["session"], "Recorded_Status": m["status"],
                   "Recorded": "unknown" if m["status"] == "unknown" else
                   (self.label(lo) if m["status"] == "confirmed" else f"{self.label(lo)} .. {self.label(hi)}")}
            if doms is not None:
                d = doms[v]
                row["Feasible_From"], row["Feasible_To"] = self.label(d[0]), self.label(d[-1])
                row["Feasible_Status"] = "fixed" if len(d) == 1 else "uncertain interval"
                row["_lo"], row["_hi"] = d[0], d[-1]
            else:
                row["Feasible_From"] = row["Feasible_To"] = ""
                row["Feasible_Status"] = "inconsistent"
                row["_lo"] = lo if lo is not None else None
                row["_hi"] = hi if hi is not None else None
            rows.append(row)
        rows.sort(key=lambda r: (r["_lo"] if r["_lo"] is not None else 10**9))
        return rows


def reconstruct_timeline(evidence, sessions=None, ordering=None) -> dict:
    csp = TimelineCSP(evidence, sessions, ordering)
    out = csp.analyse()
    out["t0"] = str(csp.t0)
    out["placed_count"] = sum(row.get("_lo") is not None for row in out.get("rows", []))
    out["unplaced"] = [{"Evidence_ID":r["Evidence_ID"],"Reason":"No recorded timestamp or complete session window"} for _,r in evidence.iterrows() if r["Evidence_ID"] not in csp.vars]
    if out["status"]=="unsatisfiable":
        out["unplaced"].extend({"Evidence_ID":r["Evidence_ID"],"Reason":"No feasible assignment; recorded positions (if known) only"} for r in out["rows"])
        out["placed_count"]=0
    out["_csp"] = csp
    return out
