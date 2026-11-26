"""Who gets curtailed? Allocation rules for rooftop PV when the feeder cannot take all of it.

Hour by hour, the exports of all PV owners must keep voltages and branch flows within limits (linear model, inverters
at unity power factor). Each rule allocates the curtailment c_i of the available PV a_i:

  efficient          least total curtailment
  proportional       everyone loses the same share
  max-min            the smallest delivered share is as large as possible, then the next smallest (progressive filling)
  proportional fair  maximises sum_i capacity_i x log(delivered share)
  raffle             random order; each owner exports everything if the limits still hold, otherwise nothing
  efficient with memory   least weighted curtailment, with weights that grow with what an owner has lost so far
"""

from __future__ import annotations

import numpy as np

from . import network
from .lp import Problem

RULES = ("efficient", "proportional", "max-min", "proportional fair", "raffle", "efficient with memory")
MARGIN = 0.003
CUT_POINTS = np.r_[0.01, 0.03, 0.06, np.linspace(0.1, 1.0, 19)]


class Limits:
    """A c >= b for the curtailment vector of one hour, from voltages (upper) and branch flows (export)."""

    def __init__(self, feeder: network.Feeder, buses: np.ndarray):
        r, _ = feeder.sensitivities()
        path = feeder.path_matrix()
        self.matrix = np.vstack([r[:, buses] / 1000.0, path[:, buses]])          # p.u. per kW, kW per kW
        self.base_matrix = np.vstack([r / 1000.0, path])
        self.limit = np.r_[np.full(feeder.n, network.V_MAX - MARGIN - network.V_SLACK), 980.0 * feeder.rating]

    def rows(self, available: np.ndarray, load: np.ndarray, buses: np.ndarray):
        """Only the rows that full export would violate: matrix @ c >= excess."""
        injection = -load.copy()
        injection[buses] += available
        excess = self.base_matrix @ injection - self.limit
        keep = excess > 1e-9
        return self.matrix[keep], excess[keep]


def _lp(a, b, available, weights):
    m = Problem()
    c = m.variables(len(available), 0.0, available, weights)
    m.constraints([(np.tile(c, (len(b), 1)), a)], lo=b)
    x, _, _ = m.solve()
    return x[c]


def proportional(a, b, available):
    share = float(np.max(b / (a @ available)))
    return min(max(share, 0.0), 1.0) * available


def max_min(a, b, available, tol=1e-6):
    """Progressive filling of the delivered share s_i = 1 - c_i / a_i."""
    n = len(available)
    share = np.zeros(n)
    free = available > 1e-9
    share[~free] = 1.0
    while free.any():
        m = Problem()
        level = m.variables(1, 0.0, 1.0, -1.0)
        c = m.variables(n, 0.0, available, 0.0)
        rows = m.constraints([(np.tile(c, (len(b), 1)), a)], lo=b)
        index = np.flatnonzero(free)
        # delivered share of every free owner at least the common level
        m.constraints([(c[index], 1.0 / available[index]), (np.full(len(index), level[0]), 1.0)], up=1.0)
        fixed = np.flatnonzero(~free)
        if len(fixed):
            m.constraints([(c[fixed], 1.0)], up=available[fixed] * (1.0 - share[fixed]) + 1e-9)
        x, _, duals = m.solve()
        t = float(x[level][0])
        if t >= 1.0 - tol:
            share[free] = 1.0
            break
        # owners that cannot go above the level: they load a binding limit
        binding = np.abs(duals[rows]) > 1e-9
        stuck = free & (a[binding].max(axis=0) > 1e-9) if binding.any() else free
        if not stuck.any():
            stuck = free
        share[stuck] = t
        free = free & ~stuck
    return available * (1.0 - share)


def proportional_fair(a, b, available, capacity):
    n = len(available)
    on = np.flatnonzero(available > 1e-6)
    m = Problem()
    c = m.variables(n, 0.0, available, 0.0)
    value = m.variables(len(on), -np.inf, 0.0, -capacity[on])             # value <= log(share), by tangents
    m.constraints([(np.tile(c, (len(b), 1)), a)], lo=b)
    for point in CUT_POINTS:
        # value <= log(point) + (1 - c/a - point) / point
        m.constraints([(value, 1.0), (c[on], 1.0 / (available[on] * point))], up=np.log(point) + 1.0 / point - 1.0)
    x, _, _ = m.solve()
    return x[c]


def raffle(a, b, available, rng):
    need = b.copy()
    out = available.copy()                           # start with everything curtailed
    achieved = a @ out
    for i in rng.permutation(len(available)):
        if available[i] <= 0:
            out[i] = 0.0
            continue
        trial = achieved - a[:, i] * available[i]
        if np.all(trial >= need - 1e-9):
            out[i] = 0.0
            achieved = trial
    return out


def season(feeder: network.Feeder, hours_pv: np.ndarray, hours_load: np.ndarray, rule: str, seed: int = 0,
           memory_weight: float = 20.0) -> dict:
    """hours_pv, hours_load: (bus, hour) in kW. Returns curtailment per owner and hour."""
    buses = np.flatnonzero(hours_pv.max(axis=1) > 0)
    capacity = hours_pv[buses].max(axis=1)
    limits = Limits(feeder, buses)
    rng = np.random.default_rng(seed)
    curtailed = np.zeros((len(buses), hours_pv.shape[1]))
    lost, offered = np.zeros(len(buses)), np.zeros(len(buses))
    binding = 0
    for t in range(hours_pv.shape[1]):
        available = hours_pv[buses, t]
        a, b = limits.rows(available, hours_load[:, t], buses)
        offered += available
        if len(b) == 0:
            continue
        binding += 1
        if rule == "efficient":
            c = _lp(a, b, available, 1.0)
        elif rule == "proportional":
            c = proportional(a, b, available)
        elif rule == "max-min":
            c = max_min(a, b, available)
        elif rule == "proportional fair":
            c = proportional_fair(a, b, available, capacity)
        elif rule == "raffle":
            c = raffle(a, b, available, rng)
        elif rule == "efficient with memory":
            share = lost / np.maximum(offered, 1e-9)
            c = _lp(a, b, available, 1.0 + memory_weight * share)
        else:
            raise ValueError(rule)
        curtailed[:, t] = c
        lost += c
    return {"buses": buses, "curtailed": curtailed, "available": hours_pv[buses], "binding_hours": binding}


def jain(x: np.ndarray) -> float:
    return float(x.sum() ** 2 / (len(x) * np.sum(x ** 2)))


def metrics(result: dict) -> dict:
    delivered = 1.0 - result["curtailed"].sum(axis=1) / result["available"].sum(axis=1)
    return {"curtailed_share": float(result["curtailed"].sum() / result["available"].sum()),
            "jain_delivered": jain(delivered), "worst_delivered": float(delivered.min()),
            "p10_delivered": float(np.quantile(delivered, 0.1)), "binding_hours": result["binding_hours"]}
