"""Online feedback optimisation of PV curtailment with voltage and loading measurements.

Every quarter hour the available PV and the load change. The cheapest curtailment (sum_i c_i^2 / (2 capacity_i), which
spreads it in proportion to size) that keeps the feeder within limits changes with them.

  feedback     dual ascent on measurements of the exact power flow: each limit has a price that rises while the
               measurement is above it; inverters answer the prices with c_i = capacity_i x (sensitivity' price)_i.
               No load forecast and no load measurement is needed.
  open loop    the optimum of the linear model for the PV and load of the previous step, applied as a share of PV
  optimum      the optimum with perfect knowledge of the step (linear model corrected to the exact power flow)

Reported: dynamic regret (extra cost against the optimum of each step), time in violation and the largest voltage.
There is no proof of convergence or of safety here: these are measurements on one feeder.
"""

from __future__ import annotations

import numpy as np

from . import network
from .lp import InteriorQP, Problem

V_LIMIT = network.V_MAX


class Plant:
    def __init__(self, feeder: network.Feeder, pv_rating: np.ndarray):
        self.feeder = feeder
        self.buses = np.flatnonzero(pv_rating > 0)
        self.rating = pv_rating[self.buses]
        r, _ = feeder.sensitivities()
        self.s_v = r[:, self.buses] / 1000.0
        self.s_f = feeder.path_matrix()[:, self.buses]
        self.r_all = r / 1000.0
        self.f_all = feeder.path_matrix()
        self.f_limit = 1000.0 * feeder.rating

    def measure(self, available: np.ndarray, load: np.ndarray, curtail: np.ndarray):
        injection = -load.copy()
        injection[self.buses] += available - curtail
        flow = self.feeder.power_flow(injection / 1000.0)
        # branch_p of the power flow points from the slack to the feeder: exports are negative there
        return flow["vm"][:, 0], 1000.0 * flow["branch_mva"][:, 0], -1000.0 * flow["branch_p"][:, 0], injection

    def linear_optimum(self, available, load, margin, offset_v=None, offset_f=None) -> np.ndarray:
        injection = -load.copy()
        injection[self.buses] += available
        excess_v = self.r_all @ injection + network.V_SLACK - (V_LIMIT - margin)
        excess_f = self.f_all @ injection - 0.995 * self.f_limit
        if offset_v is not None:
            excess_v += offset_v
            excess_f += offset_f
        a = np.vstack([self.s_v, self.s_f])
        b = np.r_[excess_v, excess_f]
        keep = b > 0
        if not keep.any():
            return np.zeros(len(self.buses))
        a, b = a[keep], b[keep]
        scale = np.abs(a).max(axis=1)
        a, b = a / scale[:, None], b / scale
        m = Problem()
        c = m.variables(len(self.buses), 0.0, available)
        slack = m.variables(len(b), 0.0, np.inf, 1e5)
        m.constraints([(np.tile(c, (len(b), 1)), a), (slack, 1.0)], lo=b)
        diag = np.zeros(m.nx)
        diag[c] = 1.0 / self.rating
        x = InteriorQP(m, diag).solve(m.matrices()[5])
        return np.clip(x[c], 0.0, available)

    def optimum(self, available, load, margin: float = 0.0, rounds: int = 3) -> np.ndarray:
        c = self.linear_optimum(available, load, margin)
        for _ in range(rounds):
            vm, _, flow_p, injection = self.measure(available, load, c)
            offset_v = vm - (self.r_all @ injection + network.V_SLACK)
            offset_f = flow_p - self.f_all @ injection      # flow_p and the linear flow both point to the slack
            c = self.linear_optimum(available, load, margin, offset_v, offset_f)
        return c


def cost(curtail: np.ndarray, rating: np.ndarray) -> float:
    return float(np.sum(curtail ** 2 / (2.0 * rating)))


def run(plant: Plant, pv: np.ndarray, load: np.ndarray, method: str, step_v: float = 2000.0, step_f: float = 0.02,
        inner: int = 1, margin: float = 0.003, optimum: np.ndarray | None = None, target: float = 0.98) -> dict:
    """pv, load: (bus, steps) in kW. inner: controller updates per quarter hour (feedback only). margin and target:
    voltage margin (p.u.) and loading target that the feedback controller steers to."""
    steps = pv.shape[1]
    available = pv[plant.buses]
    price_v, price_f = np.zeros(plant.feeder.n), np.zeros(plant.feeder.n)
    curtail = np.zeros(len(plant.buses))
    previous = None
    totals = {"cost": 0.0, "energy_kwh": 0.0, "violation_time": 0.0, "max_v": 0.0, "max_loading": 0.0, "regret": 0.0}
    for t in range(steps):
        updates = inner if method == "feedback" else 1
        for k in range(updates):
            if method == "feedback":
                curtail = np.clip(plant.rating * (plant.s_v.T @ price_v + plant.s_f.T @ price_f), 0.0, available[:, t])
            elif method == "open loop":
                if previous is None:
                    curtail = np.zeros(len(plant.buses))
                else:
                    plan = plant.linear_optimum(available[:, previous], load[:, previous], margin)
                    share = np.divide(plan, available[:, previous], out=np.zeros_like(plan),
                                      where=available[:, previous] > 1e-9)
                    curtail = share * available[:, t]
            elif method == "optimum":
                curtail = optimum[:, t]
            elif method == "none":
                curtail = np.zeros(len(plant.buses))
            else:
                raise ValueError(method)
            vm, apparent, flow_p, _ = plant.measure(available[:, t], load[:, t], curtail)
            if method == "feedback":
                price_v = np.maximum(price_v + step_v * (vm - (V_LIMIT - margin)), 0.0)
                over = np.where(flow_p > 0, apparent - target * plant.f_limit, -plant.f_limit)   # exports only
                price_f = np.maximum(price_f + step_f * over / plant.f_limit, 0.0)
            weight = 1.0 / updates
            totals["cost"] += weight * cost(curtail, plant.rating)
            totals["energy_kwh"] += weight * float(curtail.sum()) * 0.25
            loading = float((np.where(flow_p > 0, apparent, 0.0) / plant.f_limit).max())
            totals["violation_time"] += weight * float(vm.max() > V_LIMIT + 5e-4 or loading > 1.005)
            totals["max_v"] = max(totals["max_v"], float(vm.max()))
            totals["max_loading"] = max(totals["max_loading"], loading)
        previous = t
    if optimum is not None:
        best = sum(cost(optimum[:, t], plant.rating) for t in range(steps))
        totals["regret"] = totals["cost"] - best
        totals["optimal_cost"] = best
    totals["violation_time"] /= steps
    return totals
