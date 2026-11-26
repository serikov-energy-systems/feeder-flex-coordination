"""All experiments: coordination schemes over the year, convergence of the distributed solution, curtailment rules
over a summer and online control on sunny days.

    python -m flexfeeder.run [coordination admm fairness online figures]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from . import coordination as co
from . import fairness, online
from .scenario import World

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES, FIG = ROOT / "results", ROOT / "figures"
SCHEMES = ("none", "central", "central, no reactive power", "envelopes, equal share", "envelopes, largest total",
           "envelopes, transformer only")


def coordination_days() -> list[int]:
    starts = pd.date_range("2025-01-01", "2025-12-01", freq="MS").dayofyear - 1
    return sorted(int(s + k) for s in starts for k in (6, 20))


def prices(w: World, day: int):
    price, cap = w.price(day)
    return price / 1000.0, cap / 1000.0


def solve(w, agents, price, cap, scheme, reserve):
    if scheme == "none":
        return co.uncoordinated(agents, price, cap, reserve)
    if scheme == "central":
        return co.central(w.feeder, agents, price, cap, reserve)
    if scheme == "central, no reactive power":
        return co.central(w.feeder, agents, price, cap, reserve, reactive=False)
    return co.with_envelopes(w.feeder, agents, price, cap, scheme.split(", ")[1], reserve)


def private(solution, cap, scheme) -> dict:
    """Cost to the prosumers of the plans, the same accounting for every scheme."""
    plans = solution["plans"]
    cost = solution["private_cost"] if scheme.startswith("central") else sum(p["cost"] for p in plans)
    return {"private_cost_eur": cost, "reserve_revenue_eur": sum(float(cap @ p["r"]) for p in plans),
            "reserve_kw_mean": sum(float(p["r"].mean()) for p in plans),
            "unmet_ev_kwh": sum(p["unmet"] for p in plans)}


def coordination(w: World) -> None:
    rows = []
    for day in coordination_days():
        agents = w.agents(day)
        price, cap = prices(w, day)
        t = time.time()
        for scheme in SCHEMES:
            for reserve in ((True, False) if scheme in ("none", "central") else (True,)):
                try:
                    s = solve(w, agents, price, cap, scheme, reserve)
                except RuntimeError as err:
                    print(day, scheme, "failed:", err, flush=True)
                    continue
                rows.append({"date": w.date(day), "scheme": scheme, "reserve": reserve, **private(s, cap, scheme),
                             **co.check(w.feeder, agents, s["plans"], s["q"])})
        print(w.date(day), round(time.time() - t), "s", flush=True)
        pd.DataFrame(rows).to_csv(RES / "coordination_daily.csv", index=False, float_format="%.6g")
    d = pd.DataFrame(rows)
    keys = [c for c in d.columns if c.endswith(("overvoltage", "undervoltage", "overload"))]
    agg = {"private_cost_eur": "mean", "reserve_revenue_eur": "mean", "reserve_kw_mean": "mean",
           "unmet_ev_kwh": "mean", **{k: "sum" for k in keys}, "plan_max_vm": "max", "activated_max_vm": "max",
           "plan_max_loading": "max", "activated_max_loading": "max", "plan_min_vm": "min"}
    summary = d.groupby(["scheme", "reserve"], sort=False).agg(agg).reset_index()
    summary["days"] = d.groupby(["scheme", "reserve"], sort=False).size().to_numpy()
    summary.to_csv(RES / "coordination_summary.csv", index=False, float_format="%.5g")
    print(summary.T.to_string())


def admm(w: World, iterations: int = 80) -> None:
    rows, history = [], []
    for day in (20, 110, 171, 293):
        agents = w.agents(day)
        price, cap = prices(w, day)
        central = co.central(w.feeder, agents, price, cap)
        for rho in (0.003,) if day != 171 else (0.001, 0.003, 0.01):
            t = time.time()
            res = co.admm(w.feeder, agents, price, cap, rho=rho, iterations=iterations,
                          reference=central["private_cost"])
            seconds = time.time() - t
            history += [{"date": w.date(day), "rho0": rho, **h} for h in res["history"]]
            check = co.check(w.feeder, agents, res["plans"], res["q"])
            last = res["history"][-1]
            rows.append({"date": w.date(day), "rho": rho, "iterations": iterations, "seconds": seconds,
                         "central_cost_eur": central["private_cost"], "admm_cost_eur": res["private_cost"],
                         "cost_gap_pct": last["cost_gap_pct"], "max_gap_kw": last["max_gap_kw"], **check})
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(RES / "admm_summary.csv", index=False, float_format="%.6g")
            pd.DataFrame(history).to_csv(RES / "admm_history.csv", index=False, float_format="%.6g")


def summer(w: World, first: int, last: int):
    loads, pvs = [], []
    for day in range(first, last):
        load, pv = w.quarter(day)
        loads.append(load.reshape(len(load), 24, 4).mean(axis=2))
        pvs.append(pv.reshape(len(pv), 24, 4).mean(axis=2))
    return np.concatenate(loads, axis=1), np.concatenate(pvs, axis=1)


def fair(w: World) -> None:
    load, pv = summer(w, 121, 244)                        # May to August
    rows, per_owner, last = [], {}, None
    for rule in fairness.RULES:
        t = time.time()
        seeds = range(5) if rule == "raffle" else range(1)
        results = [fairness.season(w.feeder, pv, load, rule, seed=s) for s in seeds]
        m = pd.DataFrame([fairness.metrics(r) for r in results]).mean()
        rows.append({"rule": rule, **m.to_dict(), "seconds": time.time() - t})
        last = results[0]
        per_owner[rule] = 1 - last["curtailed"].sum(axis=1) / last["available"].sum(axis=1)
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RES / "fairness.csv", index=False, float_format="%.5g")
    owners = pd.DataFrame(per_owner)
    owners.insert(0, "bus", last["buses"])
    owners.insert(1, "voltage_sensitivity_own_bus", w.feeder.sensitivities()[0].diagonal()[last["buses"]])
    owners.insert(2, "capacity_kw", last["available"].max(axis=1))
    owners.to_csv(RES / "fairness_by_owner.csv", index=False, float_format="%.5g")


FAST = {"inner": 20, "step_v": 8000.0, "step_f": 0.08}
CONTROLLERS = (("no control", "none", {}), ("optimum with perfect knowledge", "optimum", {}),
               ("open loop on the previous step", "open loop", {}),
               ("feedback, 1 update per step", "feedback", {"inner": 1}),
               ("feedback, 5 updates", "feedback", {"inner": 5}),
               ("feedback, 20 updates", "feedback", {"inner": 20}),
               ("feedback, 20 updates, slow prices", "feedback", {"inner": 20, "step_v": 500.0, "step_f": 0.005}),
               ("feedback, 20 updates, fast prices", "feedback", FAST),
               ("feedback, 20 updates, fast, margin", "feedback", {**FAST, "margin": 0.008, "target": 0.94}))


def control(w: World) -> None:
    rating = np.zeros(w.feeder.n)
    np.add.at(rating, w.pv_bus, w.pv_q.max(axis=0))
    plant = online.Plant(w.feeder, rating)
    energy, jumps = {}, {}
    for d in range(121, 244):
        pv = w.quarter(d)[1].sum(axis=0)
        energy[d] = pv.sum()
        jumps[d] = np.abs(np.diff(pv)).sum() / max(pv.max(), 1.0)
    sunny = sorted(energy, key=lambda d: -energy[d])[:40]
    steady = sorted(sunny, key=lambda d: jumps[d])[:5]           # among the sunny days: steady and changeable
    changeable = sorted(sunny, key=lambda d: -jumps[d])[:5]
    rows = []
    for kind, days in (("steady sunny", steady), ("changeable sunny", changeable)):
        for d in days:
            load, pv = w.quarter(d)
            load, pv = load[:, 20:84], pv[:, 20:84]               # 05:00 to 21:00
            optimum = np.array([plant.optimum(pv[plant.buses, k], load[:, k], 0.003) for k in range(pv.shape[1])]).T
            variation = float(np.abs(np.diff(optimum, axis=1)).sum())
            for name, method, kw in CONTROLLERS:
                r = online.run(plant, pv, load, method, optimum=optimum, **kw)
                rows.append({"days": kind, "date": w.date(d % 365), "controller": name,
                             "path_variation_kw": variation, **r})
            print(kind, w.date(d % 365), flush=True)
            pd.DataFrame(rows).to_csv(RES / "online_daily.csv", index=False, float_format="%.6g")
    t = pd.DataFrame(rows)
    s = t.groupby(["days", "controller"], sort=False).agg(
        cost=("cost", "sum"), optimal_cost=("optimal_cost", "sum"), regret=("regret", "sum"),
        curtailed_kwh=("energy_kwh", "mean"), violation_time=("violation_time", "mean"), max_v=("max_v", "max"),
        max_loading=("max_loading", "max"), path_variation_kw=("path_variation_kw", "mean")).reset_index()
    s["regret_pct"] = 100 * s.regret / s.optimal_cost
    s.to_csv(RES / "online_summary.csv", index=False, float_format="%.5g")
    print(s.to_string(index=False))


def figures(w: World) -> None:
    FIG.mkdir(exist_ok=True)
    h = pd.read_csv(RES / "admm_history.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for (date, rho), g in h.groupby(["date", "rho0"]):
        label = f"{date}, rho {rho}"
        ax[0].semilogy(g.iteration, g.primal_residual_kw, label=label)
        ax[1].plot(g.iteration, g.cost_gap_pct, label=label)
    ax[0].set(xlabel="iteration", ylabel="consensus residual, norm over all schedules (kW)")
    ax[1].set(xlabel="iteration", ylabel="cost gap to central solution (%)", ylim=(-15, 15))
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "admm_convergence.png", dpi=150)

    f = pd.read_csv(RES / "fairness.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(100 * f.curtailed_share, f.worst_delivered, s=60)
    for _, r in f.iterrows():
        if r.rule == "max-min":
            continue                                   # the same point as proportional: one label for both
        label = "proportional and max-min" if r.rule == "proportional" else r.rule
        left = r.rule == "proportional"
        ax.annotate(label, (100 * r.curtailed_share, r.worst_delivered), fontsize=8,
                    xytext=(-5, 6) if left else (5, 3), ha="right" if left else "left", textcoords="offset points")
    ax.set(xlabel="curtailed share of all available PV, May to August (%)",
           ylabel="delivered share of the worst-off owner")
    ax.margins(0.2)
    fig.tight_layout()
    fig.savefig(FIG / "fairness.png", dpi=150)

    o = pd.read_csv(RES / "online_summary.csv")
    order = [c[0] for c in CONTROLLERS if c[1] != "none"]
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    for kind, marker in (("steady sunny", "o"), ("changeable sunny", "s")):
        g = o[o.days == kind].set_index("controller").loc[order]
        ax.scatter(100 * g.violation_time, g.regret_pct, marker=marker, label=kind, s=40)
        if kind == "changeable sunny":
            for k, (_, r) in enumerate(g.iterrows(), start=1):
                ax.annotate(str(k), (100 * r.violation_time, r.regret_pct), fontsize=8, xytext=(4, -9 if k % 2 else 4),
                            textcoords="offset points")
    key = [f"{k}  {name}" for k, name in enumerate(order, start=1)]
    ax.text(1.02, 0.5, chr(10).join(key), transform=ax.transAxes, fontsize=8, va="center")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set(xlabel="time in violation (%)", ylabel="cost against the optimum of each step (%)")
    ax.legend(frameon=False)
    ax.margins(0.1)
    fig.tight_layout()
    fig.savefig(FIG / "online.png", dpi=150)


PARTS = {"coordination": coordination, "admm": admm, "fairness": fair, "online": control, "figures": figures}

if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    world = World()
    for part in sys.argv[1:] or PARTS:
        print("###", part, flush=True)
        PARTS[part](world)
