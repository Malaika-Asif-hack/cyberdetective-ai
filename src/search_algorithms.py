"""
search_algorithms.py — Classical search used inside the investigation workflow.

* bfs_related_evidence  — BFS layers: evidence within k hops of an entity
* bfs_shortest_path     — BFS path explaining HOW two entities are connected
* dfs_explore           — DFS over the graph: visit order + evidence chains
* greedy_evidence_priority — greedy heuristic ranking of evidence to examine
                             (also the baseline for the Genetic Algorithm)
* Clue-examination game — OPTIONAL abstract Minimax vs Alpha-Beta comparison
  (Lab 10). The "uncertainty agent" only chooses abstract conditions such as a
  degraded or delayed record; no attacker techniques are modelled.
"""
from __future__ import annotations

import time
from collections import deque

import pandas as pd


# -----------------------------------------------------------------------------
# BFS / DFS on the evidence knowledge graph
# -----------------------------------------------------------------------------
HUB_LABELS = ("Case",)   # the Case node links to everything; traversing it would hide real relationships


def bfs_related_evidence(kg, start: str, max_depth: int = 3, skip_labels=HUB_LABELS) -> list[dict]:
    """Breadth-first search (undirected view, Case hub skipped). Returns evidence nodes by layer."""
    if start not in kg.g:
        raise KeyError(f"node {start!r} not in graph")
    dist, parent, q, found = {start: 0}, {start: None}, deque([start]), []
    while q:
        n = q.popleft()
        if dist[n] == max_depth:
            continue
        for m in sorted(kg.neighbours(n)):
            if kg.g.nodes[m].get("label") in skip_labels:
                continue
            if m not in dist:
                dist[m], parent[m] = dist[n] + 1, n
                q.append(m)
                if kg.g.nodes[m].get("label") == "Evidence":
                    path, p = [], m
                    while p is not None:
                        path.append(p)
                        p = parent[p]
                    found.append({"evidence": m, "hops": dist[m], "path": " → ".join(reversed(path)),
                                  "event_type": kg.g.nodes[m].get("event_type", ""),
                                  "reliability": kg.g.nodes[m].get("reliability", "")})
    return found


def bfs_shortest_path(kg, a: str, b: str, skip_labels=HUB_LABELS) -> list[str] | None:
    """Shortest connection between two entities (unweighted BFS, Case hub skipped)."""
    if a not in kg.g or b not in kg.g:
        return None
    parent, q = {a: None}, deque([a])
    while q:
        n = q.popleft()
        if n == b:
            path = []
            while n is not None:
                path.append(n)
                n = parent[n]
            return path[::-1]
        for m in sorted(kg.neighbours(n)):
            if kg.g.nodes[m].get("label") in skip_labels and m != b:
                continue
            if m not in parent:
                parent[m] = n
                q.append(m)
    return None


def dfs_explore(kg, start: str, skip_labels=("Case",)) -> dict:
    """Iterative depth-first exploration following directed relationships.

    Skipping the Case hub keeps the exploration focused on evidence chains such
    as Account → Session → Event → File.
    """
    if start not in kg.g:
        raise KeyError(f"node {start!r} not in graph")
    visited, order, chains = set(), [], []
    stack = [(start, [start])]
    while stack:
        n, path = stack.pop()
        if n in visited:
            continue
        visited.add(n)
        order.append(n)
        succ = [m for m in sorted(kg.g.successors(n), reverse=True)
                if m not in visited and kg.g.nodes[m].get("label") not in skip_labels]
        if not succ and len(path) > 2:
            chains.append(" → ".join(path))
        for m in succ:
            stack.append((m, path + [m]))
    return {"visit_order": order, "chains": chains[:20]}


# -----------------------------------------------------------------------------
# greedy evidence prioritisation
# -----------------------------------------------------------------------------
EVENT_WEIGHT = {"DATA_TRANSFER_OUT": 1.0, "AV_ALERT": 0.9, "NETWORK_BEACON": 0.85, "PROCESS_ANOMALY": 0.85,
                "FILE_COPY": 0.8, "PERMISSION_CHANGE": 0.75, "LOGIN_UNUSUAL": 0.75, "LOGIN_FAILED": 0.7,
                "USB_CONNECT": 0.7, "FILE_DELETE": 0.7, "MAINTENANCE_TICKET": 0.65, "FILE_READ": 0.5,
                "LOGIN_SUCCESS": 0.2, "LOGOUT": 0.1}


def greedy_evidence_priority(evidence: pd.DataFrame, hypotheses: list[dict] | None = None,
                             contradictions: list[dict] | None = None) -> pd.DataFrame:
    """Greedy heuristic h(e) = type weight × reliability (+ hypothesis / contradiction bonus)."""
    support = {e for h in (hypotheses or [])[:2] for e in h["supporting_evidence"]}
    contra = {e for c in (contradictions or []) for e in c["evidence_ids"]}
    rows = []
    for _, r in evidence.iterrows():
        h = EVENT_WEIGHT.get(r["Event_Type"], 0.3) * float(r["Evidence_Reliability"])
        bonus = (0.3 if r["Evidence_ID"] in support else 0) + (0.25 if r["Evidence_ID"] in contra else 0)
        rows.append({"Evidence_ID": r["Evidence_ID"], "Event_Type": r["Event_Type"],
                     "Reliability": r["Evidence_Reliability"], "Heuristic": round(h + bonus, 3),
                     "Why": ("supports top hypothesis; " if r["Evidence_ID"] in support else "") +
                            ("involved in a contradiction" if r["Evidence_ID"] in contra else "")})
    df = pd.DataFrame(rows).sort_values("Heuristic", ascending=False).reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df


# -----------------------------------------------------------------------------
# OPTIONAL: abstract clue-examination game (Minimax vs Alpha-Beta)
# -----------------------------------------------------------------------------
CONDITIONS = {"clear record": 1.0, "delayed record": 0.75, "degraded record": 0.5}


class ClueGame:
    """Turn-based abstract game.

    MAX (investigator) picks one remaining clue to examine. MIN (abstract
    uncertainty agent) then picks a condition that scales the information value
    of that clue; MIN may impose an adverse condition at most `adverse_budget`
    times. Utility = total information gained.
    """

    def __init__(self, clue_values: dict[str, float], depth: int = 3, adverse_budget: int = 2):
        self.clues, self.depth, self.budget = clue_values, depth, adverse_budget
        self.nodes = 0

    def _max(self, remaining, depth, budget, alpha=None, beta=None, prune=False):
        self.nodes += 1
        if depth == 0 or not remaining:
            return 0.0, None
        best, best_move = float("-inf"), None
        for c in sorted(remaining):
            v = self._min(c, remaining - {c}, depth, budget, alpha, beta, prune)
            if v > best:
                best, best_move = v, c
            if prune:
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
        return best, best_move

    def _min(self, clue, remaining, depth, budget, alpha, beta, prune):
        self.nodes += 1
        best = float("inf")
        for cond, mult in CONDITIONS.items():
            if mult < 1.0 and budget == 0:
                continue
            nb = budget - (mult < 1.0)
            gain = self.clues[clue] * mult
            # the child only returns the REMAINING value, so its alpha-beta window is shifted by `gain`
            child_a = alpha - gain if prune else None
            child_b = beta - gain if prune else None
            v = gain + self._max(remaining, depth - 1, nb, child_a, child_b, prune)[0]
            best = min(best, v)
            if prune:
                beta = min(beta, best)
                if alpha >= beta:
                    break
        return best

    def minimax(self) -> dict:
        self.nodes = 0
        t = time.perf_counter()
        v, move = self._max(frozenset(self.clues), self.depth, self.budget)
        return {"algorithm": "Minimax", "value": round(v, 3), "decision": move, "nodes": self.nodes,
                "time_ms": round((time.perf_counter() - t) * 1000, 2), "depth": self.depth}

    def alphabeta(self) -> dict:
        self.nodes = 0
        t = time.perf_counter()
        v, move = self._max(frozenset(self.clues), self.depth, self.budget, float("-inf"), float("inf"), True)
        return {"algorithm": "Alpha-Beta", "value": round(v, 3), "decision": move, "nodes": self.nodes,
                "time_ms": round((time.perf_counter() - t) * 1000, 2), "depth": self.depth}


def clue_game_from_priority(priority: pd.DataFrame, n_clues: int = 6, depth: int = 3) -> dict:
    top = priority.head(n_clues)
    clues = {r["Evidence_ID"]: round(10 * r["Heuristic"], 2) for _, r in top.iterrows()}
    game = ClueGame(clues, depth=depth)
    mm, ab = game.minimax(), game.alphabeta()
    return {"clues": clues, "minimax": mm, "alphabeta": ab,
            "same_decision": mm["decision"] == ab["decision"] and abs(mm["value"] - ab["value"]) < 1e-9,
            "node_reduction_pct": round(100 * (1 - ab["nodes"] / max(1, mm["nodes"])), 1)}
