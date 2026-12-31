"""
genetic_optimizer.py — Genetic Algorithm for investigation planning (Lab 09).

Problem: choose the ORDER and the ANALYST for each defensive investigation task
so that the most valuable information is obtained early, within the available
time budget, respecting task dependencies and analyst skills.

Chromosome   : (permutation of task indices, analyst index per task)
Decoder      : serial schedule-generation scheme — repeatedly takes the first task
               in chromosome order whose prerequisites are scheduled (dependency
               repair), starts it when both its analyst and prerequisites are free.
Fitness      : sum over tasks completed within the budget of
                   value_i * (1 - 0.4 * finish_i / budget)       (earlier info is better)
               - 0.5 * cost of completed tasks
               - 4   * skill mismatches (analyst lacks the required skill -> also 1.6x slower)
Operators    : tournament selection (k=3), order crossover (OX) on the permutation +
               uniform crossover on assignments, swap / reassignment mutation, elitism.
Termination  : max generations OR no improvement for `patience` generations.
Baselines    : greedy (value/effort ratio, earliest qualified analyst) and random plans.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass

from . import config
from .investigation_tasks import Task

ANALYST_POOL = [
    ("AN-1 Log analyst", {"log_analysis", "governance"}),
    ("AN-2 Endpoint analyst", {"disk_forensics", "malware_analysis"}),
    ("AN-3 Network analyst", {"network_analysis", "log_analysis"}),
    ("AN-4 Senior investigator", {"governance", "disk_forensics", "network_analysis"}),
    ("AN-5 Malware specialist", {"malware_analysis", "log_analysis"}),
]
MISMATCH_SLOWDOWN = 1.6


def make_analysts(n: int) -> list[tuple[str, set]]:
    n = max(1, min(n, len(ANALYST_POOL)))
    if n == 1:
        return [("AN-1 Generalist", set(config.ANALYST_SKILLS))]
    return ANALYST_POOL[:n]


@dataclass
class Plan:
    order: list[int]
    assign: list[int]
    fitness: float = float("-inf")
    schedule: list[dict] | None = None


class InvestigationPlanner:
    def __init__(self, tasks: list[Task], analysts: list[tuple[str, set]], budget: float,
                 cost_weight: float = 0.5, mismatch_penalty: float = 4.0, seed: int = config.RANDOM_SEED):
        if not tasks:
            raise ValueError("no tasks to plan")
        self.tasks, self.analysts, self.budget = tasks, analysts, float(budget)
        self.idx = {t.task_id: i for i, t in enumerate(tasks)}
        self.deps = [[self.idx[d] for d in t.depends_on if d in self.idx] for t in tasks]
        self.cost_weight, self.mismatch_penalty = cost_weight, mismatch_penalty
        self.rng = random.Random(seed)
        self.evaluations = 0

    # ---------------------------------------------------------------- decoder
    def decode(self, order: list[int], assign: list[int]) -> tuple[float, list[dict]]:
        self.evaluations += 1
        n = len(self.tasks)
        done_at: dict[int, float] = {}
        free = [0.0] * len(self.analysts)
        remaining = list(order)
        sched, fitness, mismatches = [], 0.0, 0
        while remaining:
            pick = next((t for t in remaining if all(d in done_at for d in self.deps[t])), None)
            if pick is None:       # cyclic dependency (should not happen) -> stop
                break
            remaining.remove(pick)
            task, a = self.tasks[pick], assign[pick]
            name, skills = self.analysts[a]
            dur = task.effort * (1.0 if task.skill in skills else MISMATCH_SLOWDOWN)
            mismatch = task.skill not in skills
            mismatches += mismatch
            start = max(free[a], max((done_at[d] for d in self.deps[pick]), default=0.0))
            end = start + dur
            free[a] = end
            done_at[pick] = end
            deps_ok = all(done_at[d] <= self.budget for d in self.deps[pick])
            completed = end <= self.budget and deps_ok
            if completed:
                fitness += task.value * (1 - 0.4 * end / self.budget) - self.cost_weight * task.cost
            sched.append({"Seq": len(sched) + 1, "Task_ID": task.task_id, "Task": task.name, "Analyst": name,
                          "Skill_Match": "yes" if not mismatch else "NO (slower)", "Start_Min": round(start, 1),
                          "End_Min": round(end, 1), "Within_Budget": "yes" if completed else "no",
                          "Value": round(task.value, 2), "Cost": task.cost})
        fitness -= self.mismatch_penalty * mismatches
        assert len(sched) == n or not remaining
        return round(fitness, 3), sched

    def evaluate(self, p: Plan) -> Plan:
        p.fitness, p.schedule = self.decode(p.order, p.assign)
        return p

    # ---------------------------------------------------------------- operators
    def random_plan(self) -> Plan:
        order = list(range(len(self.tasks)))
        self.rng.shuffle(order)
        assign = [self.rng.randrange(len(self.analysts)) for _ in self.tasks]
        return self.evaluate(Plan(order, assign))

    def tournament(self, pop: list[Plan], k: int = 3) -> Plan:
        return max(self.rng.sample(pop, min(k, len(pop))), key=lambda p: p.fitness)

    def order_crossover(self, a: list[int], b: list[int]) -> list[int]:
        n = len(a)
        if n < 2:
            return a[:]
        i, j = sorted(self.rng.sample(range(n), 2))
        child = [None] * n
        child[i:j + 1] = a[i:j + 1]
        fill = [g for g in b if g not in child]
        k = 0
        for pos in range(n):
            if child[pos] is None:
                child[pos] = fill[k]
                k += 1
        return child

    def crossover(self, p1: Plan, p2: Plan, rate: float) -> Plan:
        if self.rng.random() > rate:
            return Plan(p1.order[:], p1.assign[:])
        order = self.order_crossover(p1.order, p2.order)
        assign = [p1.assign[i] if self.rng.random() < 0.5 else p2.assign[i] for i in range(len(self.tasks))]
        return Plan(order, assign)

    def mutate(self, p: Plan, swap_rate: float, reassign_rate: float) -> Plan:
        if self.rng.random() < swap_rate and len(p.order) > 1:
            i, j = self.rng.sample(range(len(p.order)), 2)
            p.order[i], p.order[j] = p.order[j], p.order[i]
        for i in range(len(p.assign)):
            if self.rng.random() < reassign_rate:
                p.assign[i] = self.rng.randrange(len(self.analysts))
        return p

    # ---------------------------------------------------------------- GA loop
    def run(self, pop_size: int = 60, generations: int = 150, crossover_rate: float = 0.9,
            swap_rate: float = 0.3, reassign_rate: float = 0.08, elitism: int = 2, patience: int = 40) -> dict:
        t0 = time.perf_counter()
        pop = [self.random_plan() for _ in range(pop_size)]
        initial_best = max(pop, key=lambda p: p.fitness)
        history, best, stale = [], initial_best, 0
        gen = 0
        for gen in range(1, generations + 1):
            pop.sort(key=lambda p: -p.fitness)
            new = [Plan(p.order[:], p.assign[:], p.fitness, p.schedule) for p in pop[:elitism]]
            while len(new) < pop_size:
                child = self.crossover(self.tournament(pop), self.tournament(pop), crossover_rate)
                new.append(self.evaluate(self.mutate(child, swap_rate, reassign_rate)))
            pop = new
            gen_best = max(pop, key=lambda p: p.fitness)
            mean = sum(p.fitness for p in pop) / len(pop)
            history.append({"generation": gen, "best": gen_best.fitness, "mean": round(mean, 3)})
            if gen_best.fitness > best.fitness + 1e-9:
                best, stale = gen_best, 0
            else:
                stale += 1
            if stale >= patience:
                break
        return {"best": best, "initial_best": initial_best, "history": history, "generations_run": gen,
                "evaluations": self.evaluations, "runtime_s": round(time.perf_counter() - t0, 2),
                "terminated_by": "patience" if stale >= patience else "max_generations"}

    # ---------------------------------------------------------------- baselines
    def greedy_plan(self) -> Plan:
        """Highest value/effort first; earliest-free qualified analyst."""
        order = sorted(range(len(self.tasks)), key=lambda i: -self.tasks[i].value / max(1, self.tasks[i].effort))
        free = [0.0] * len(self.analysts)
        assign = [0] * len(self.tasks)
        for i in order:
            qualified = [a for a, (_, s) in enumerate(self.analysts) if self.tasks[i].skill in s] \
                or list(range(len(self.analysts)))
            a = min(qualified, key=lambda k: free[k])
            assign[i] = a
            free[a] += self.tasks[i].effort
        return self.evaluate(Plan(order, assign))

    def random_baseline(self, n: int = 50) -> dict:
        vals = [self.random_plan().fitness for _ in range(n)]
        return {"mean": round(sum(vals) / n, 3), "best": max(vals), "worst": min(vals)}

    # ---------------------------------------------------------------- checks
    def verify(self, plan: Plan) -> dict:
        """Independent feasibility check of a decoded schedule."""
        sched = {r["Task_ID"]: r for r in plan.schedule}
        dep_ok = all(sched[self.tasks[d].task_id]["End_Min"] <= sched[t.task_id]["Start_Min"] + 1e-6
                     for i, t in enumerate(self.tasks) for d in self.deps[i])
        overlap_ok = True
        by_an: dict[str, list] = {}
        for r in plan.schedule:
            by_an.setdefault(r["Analyst"], []).append((r["Start_Min"], r["End_Min"]))
        for spans in by_an.values():
            spans.sort()
            overlap_ok &= all(spans[i][1] <= spans[i + 1][0] + 1e-6 for i in range(len(spans) - 1))
        return {"dependencies_respected": dep_ok, "no_analyst_overlap": overlap_ok,
                "tasks_within_budget": sum(r["Within_Budget"] == "yes" for r in plan.schedule),
                "total_tasks": len(plan.schedule)}


def optimise_case(tasks: list[Task], n_analysts: int, budget: float, seed: int = config.RANDOM_SEED,
                  **ga_kwargs) -> dict:
    planner = InvestigationPlanner(tasks, make_analysts(n_analysts), budget, seed=seed)
    ga = planner.run(**ga_kwargs)
    greedy = planner.greedy_plan()
    rnd = planner.random_baseline()
    best = ga["best"]
    return {
        "planner": planner, "ga": ga, "best_plan": best.schedule, "best_fitness": best.fitness,
        "initial_plan": ga["initial_best"].schedule, "initial_fitness": ga["initial_best"].fitness,
        "greedy_plan": greedy.schedule, "greedy_fitness": greedy.fitness, "random_baseline": rnd,
        "improvement_vs_greedy_pct": round(100 * (best.fitness - greedy.fitness) / max(1e-9, abs(greedy.fitness)), 1),
        "improvement_vs_random_pct": round(100 * (best.fitness - rnd["mean"]) / max(1e-9, abs(rnd["mean"])), 1),
        "feasibility": planner.verify(best), "budget": budget,
        "analysts": [{"Analyst": n, "Skills": ", ".join(sorted(s))} for n, s in planner.analysts],
    }
