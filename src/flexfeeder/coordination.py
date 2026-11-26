"""Value stacking of flexible prosumers under feeder limits: four ways to coordinate them.

Every prosumer buys and sells energy at the day-ahead price, may charge its vehicle and shift its heat pump, and may
sell upward reserve capacity with its battery at the aFRR capacity price. The feeder limits must hold both for the
plan and when all sold reserve is activated at once.

  none        everyone optimises alone
  central     one linear programme with all private data and the grid (the benchmark)
  admm        prosumers and grid operator exchange only schedules (alternating direction method of multipliers)
  envelopes   the operator publishes export and import limits per connection from grid data alone; prosumers then
              optimise alone within them (equal share of connection capacity, or from the transformer rating only)

Units: kW, kWh, EUR; hourly steps; one day.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import network
from .lp import QP, InteriorQP, Problem
from .scenario import Agent

T = 24
WEAR = 0.02                 # EUR per kWh discharged
UNMET = 1.0                 # EUR per kWh of vehicle energy not delivered
BREAK = 10.0                # EUR per kWh or kW of a grid or envelope limit that cannot be met
Q_SHARE = 0.44              # reactive power range of a PV inverter relative to its rating
Q_COST = 0.002              # EUR per kvarh: reactive power is used only where it helps
OCT = float(np.tan(np.pi / 8))   # octagon around the apparent power limit
PLANNING_MARGIN = 0.005     # voltage margin of the linear model against the exact power flow (p.u.)
LOADING_LIMIT = 0.955       # share of a rating used in planning: the linear model leaves out the losses
RESERVE_HOURS = 1.0         # a battery must be able to deliver its sold reserve this long


@dataclass
class Variables:
    p: np.ndarray           # net injection (T,)
    r: np.ndarray | None    # upward reserve (T,)
    unmet: np.ndarray | None


def add_agent(m: Problem, a: Agent, price: np.ndarray, cap_price: np.ndarray, efficiency: float = 0.92,
              reserve: bool = True) -> Variables:
    """price and cap_price in EUR/kWh and EUR/kW/h. The net injection carries the energy cost of the prosumer."""
    p = m.variables(T, -np.inf, np.inf, -price)
    terms = [(p, 1.0)]
    rhs = -a.load
    unmet = r = None
    if a.pv_rating > 0:
        curtail = m.variables(T, 0.0, a.pv, 0.0)
        terms.append((curtail, 1.0))
        rhs = rhs + a.pv
    if a.battery_kw > 0:
        c = m.variables(T, 0.0, a.battery_kw)
        d = m.variables(T, 0.0, a.battery_kw, WEAR)
        e = m.variables(T, 0.0, a.battery_kwh)
        previous = np.roll(e, 1)                                          # cyclic day
        m.constraints([(e, 1.0), (previous, -1.0), (c, -efficiency), (d, 1.0 / efficiency)], 0.0, 0.0)
        terms += [(c, 1.0), (d, -1.0)]
        if reserve:
            r = m.variables(T, 0.0, 2 * a.battery_kw, -cap_price)
            m.constraints([(r, 1.0), (d, 1.0), (c, -1.0)], up=a.battery_kw)          # power headroom
            m.constraints([(r, RESERVE_HOURS / efficiency), (previous, -1.0)], up=0.0)   # energy held
    if a.ev_kwh > 0:
        x = m.variables(T, 0.0, np.where(a.ev_window, a.ev_kw, 0.0))
        unmet = m.variables(1, 0.0, a.ev_kwh, UNMET)
        m.constraints([(x[None, :], np.ones((1, T))), (unmet, 1.0)], a.ev_kwh, a.ev_kwh)
        terms.append((x, 1.0))
    if a.hp_max > 0:
        h = m.variables(T, 0.0, a.hp_max)
        ahead = m.variables(T, -a.hp_buffer, a.hp_buffer)
        previous = np.roll(ahead, 1)
        m.constraints([(ahead, 1.0), (previous, -1.0), (h, -1.0)], -a.hp, -a.hp)      # cyclic day
        terms.append((h, 1.0))
    m.constraints(terms, rhs, rhs)
    return Variables(p, r, unmet)


def add_grid(m: Problem, feeder: network.Feeder, agents: list[Agent], p: list, r: list, margin: float = PLANNING_MARGIN,
             transformer_only: bool = False, voltage_cost: float = BREAK, hours: int = T, reactive: bool = True):
    """LinDistFlow for the plan and for full activation of the reserve. p, r: per agent variable rows (or None).
    Voltages are in thousandths of a per unit (a well scaled problem for the solvers). Returns the reactive power
    variables per bus (zero range without PV)."""
    n = feeder.n
    q_limit = np.zeros(n)
    for a in agents:
        q_limit[a.bus] = Q_SHARE * a.pv_rating * reactive
    q_up = m.variables((n, hours), 0.0, q_limit[:, None], Q_COST)
    q_down = m.variables((n, hours), 0.0, q_limit[:, None], Q_COST)
    at = {a.bus: i for i, a in enumerate(agents)}
    children = [np.flatnonzero(feeder.parent == b) for b in range(n)]
    for activated in (False, True):
        flow = m.variables((n, hours), -np.inf, np.inf)                   # kW towards the slack
        reactive_flow = m.variables((n, hours), -np.inf, np.inf)
        over = m.variables((n, hours), 0.0, np.inf, BREAK)
        for b in range(n):
            terms_p, terms_q = [(flow[b], 1.0)], [(reactive_flow[b], 1.0)]
            for k in children[b]:
                terms_p.append((flow[k], -1.0))
                terms_q.append((reactive_flow[k], -1.0))
            if b in at:
                i = at[b]
                terms_p.append((p[i], -1.0))
                if activated and r[i] is not None:
                    terms_p.append((r[i], -1.0))
                terms_q += [(q_up[b], -1.0), (q_down[b], 1.0)]
            m.constraints(terms_p, 0.0, 0.0)
            m.constraints(terms_q, 0.0, 0.0)
            limit = 1000.0 * LOADING_LIMIT * feeder.rating[b]             # kW
            if not transformer_only or feeder.parent[b] < 0:
                for cp, cq in ((1.0, OCT), (1.0, -OCT), (OCT, 1.0), (OCT, -1.0)):
                    m.constraints([(flow[b], cp), (reactive_flow[b], cq), (over[b], -1.0)], up=limit)
                    m.constraints([(flow[b], cp), (reactive_flow[b], cq), (over[b], 1.0)], lo=-limit)
        if transformer_only:
            continue
        v = m.variables((n, hours), -np.inf, np.inf)
        low = m.variables((n, hours), 0.0, np.inf, voltage_cost)          # per 0.001 p.u. of violation
        high = m.variables((n, hours), 0.0, np.inf, voltage_cost)
        for b in feeder.order:
            terms = [(v[b], 1.0), (flow[b], -feeder.r[b]), (reactive_flow[b], -feeder.x[b])]
            base = 1000.0 * network.V_SLACK
            if feeder.parent[b] >= 0:
                terms.append((v[feeder.parent[b]], -1.0))
                base = 0.0
            m.constraints(terms, base, base)
        for b in range(n):
            m.constraints([(v[b], 1.0), (high[b], -1.0)], up=1000.0 * (network.V_MAX - margin))
            m.constraints([(v[b], 1.0), (low[b], 1.0)], lo=1000.0 * (network.V_MIN + margin))
    return q_up, q_down


def solve_agent(a: Agent, price, cap_price, reserve=True, export=None, import_=None) -> dict:
    """One prosumer alone, optionally within an export and import envelope on plan and activation."""
    m = Problem()
    v = add_agent(m, a, price, cap_price, reserve=reserve)
    if export is not None:
        extra = m.variables(T, 0.0, np.inf, BREAK)
        terms = [(v.p, 1.0), (extra, -1.0)]
        if v.r is not None:
            terms.append((v.r, 1.0))
        m.constraints(terms, up=export)
    if import_ is not None:
        extra = m.variables(T, 0.0, np.inf, BREAK)
        m.constraints([(v.p, 1.0), (extra, 1.0)], lo=-import_)
    x, cost, _ = m.solve()
    return {"p": x[v.p], "r": x[v.r] if v.r is not None else np.zeros(T),
            "unmet": float(x[v.unmet][0]) if v.unmet is not None else 0.0, "x": x, "vars": v}


def private_cost(agents, plans, price, cap_price) -> dict:
    """What the prosumers pay: energy at the day-ahead price less reserve revenue, wear and unmet energy."""
    energy = -sum(float(price @ s["p"]) for s in plans)
    reserve = sum(float(cap_price @ s["r"]) for s in plans)
    return {"energy_cost_eur": energy, "reserve_revenue_eur": reserve,
            "unmet_ev_kwh": sum(s["unmet"] for s in plans),
            "total_cost_eur": sum(s["cost"] for s in plans) if "cost" in plans[0] else energy - reserve}


def uncoordinated(agents, price, cap_price, reserve=True) -> dict:
    plans = []
    for a in agents:
        s = solve_agent(a, price, cap_price, reserve)
        s["cost"] = own_cost(a, s, price, cap_price)
        plans.append(s)
    return {"plans": plans, "q": np.zeros((len(agents), T))}


def own_cost(a: Agent, s: dict, price, cap_price) -> float:
    """Cost of a plan to its owner including wear, without envelope penalties."""
    m = Problem()
    v = add_agent(m, a, price, cap_price, reserve=s["vars"].r is not None)
    cost = m.matrices()[5]
    return float(cost @ s["x"][: m.nx])


def central(feeder, agents, price, cap_price, reserve=True, margin=PLANNING_MARGIN, reactive=True) -> dict:
    m = Problem()
    variables = [add_agent(m, a, price, cap_price, reserve=reserve) for a in agents]
    private_columns = m.nx
    q_up, q_down = add_grid(m, feeder, agents, [v.p for v in variables], [v.r for v in variables], margin=margin,
                            reactive=reactive)
    x, objective, _ = m.solve()
    cost = np.concatenate(m.cost)
    plans = [{"p": x[v.p], "r": x[v.r] if v.r is not None else np.zeros(T),
              "unmet": float(x[v.unmet][0]) if v.unmet is not None else 0.0} for v in variables]
    return {"plans": plans, "q": np.array([x[q_up[a.bus]] - x[q_down[a.bus]] for a in agents]),
            "private_cost": float(cost[:private_columns] @ x[:private_columns]), "objective": objective}


def admm(feeder, agents, price, cap_price, rho: float = 0.003, iterations: int = 150, reserve=True,
         reference: float | None = None, margin=PLANNING_MARGIN, relax: float = 1.6, adapt: bool = False) -> dict:
    """Consensus between the prosumers' schedules (p, r) and the operator's grid-feasible copy.

    Prosumers solve their own quadratic programmes, the operator projects the proposed schedules onto the grid limits
    (it sees no private data and no prices). relax: over-relaxation; adapt: balance the two residuals by changing rho
    (every 10 iterations during the first half). Returns the final plans and the history of residuals and cost."""
    n = len(agents)
    batteries = [i for i, a in enumerate(agents) if a.battery_kw > 0 and reserve]

    def build(rho):
        agent_side = []
        for a in agents:
            m = Problem()
            v = add_agent(m, a, price, cap_price, reserve=reserve)
            diag = np.zeros(m.nx)
            diag[v.p] = rho
            if v.r is not None:
                diag[v.r] = rho
            agent_side.append((QP(m, diag + 1e-7, eps=1e-5), m.matrices()[5], v))
        grid = []                       # closest grid-feasible schedules, one small problem per hour
        for _ in range(T):
            g = Problem()
            zp = g.variables((n, 1), -np.inf, np.inf)
            zr = {i: g.variables(1, 0.0, 2 * agents[i].battery_kw) for i in batteries}
            q = add_grid(g, feeder, agents, [zp[i] for i in range(n)], [zr.get(i) for i in range(n)], margin=margin,
                         hours=1)
            diag = np.zeros(g.nx)           # no penalty on flows and voltages: it would bias the solution
            diag[zp.ravel()] = rho
            for index_r in zr.values():
                diag[index_r] = rho
            column_r = np.array([zr[i][0] for i in batteries], dtype=int)
            grid.append((InteriorQP(g, diag), g.matrices()[5], zp.ravel(), column_r, q))
        return agent_side, grid

    agent_side, grid = build(rho)
    z_p, z_r = np.zeros((n, T)), np.zeros((n, T))
    u_p, u_r = np.zeros((n, T)), np.zeros((n, T))
    history, x = [], [None] * n
    reactive = np.zeros((n, T))
    for k in range(iterations):
        p_all, r_all, cost = np.zeros((n, T)), np.zeros((n, T)), 0.0
        for i, (qp, cost0, v) in enumerate(agent_side):
            linear = cost0.copy()
            linear[v.p] += -rho * (z_p[i] - u_p[i])
            if v.r is not None:
                linear[v.r] += -rho * (z_r[i] - u_r[i])
            x[i] = qp.solve(linear)
            p_all[i] = x[i][v.p]
            cost += float(cost0 @ x[i])
            if v.r is not None:
                r_all[i] = x[i][v.r]
        hat_p = relax * p_all + (1 - relax) * z_p
        hat_r = relax * r_all + (1 - relax) * z_r
        new_p, new_r = np.zeros((n, T)), np.zeros((n, T))
        for t, (qp, cost_g, column_p, column_r, q) in enumerate(grid):
            linear = cost_g.copy()
            linear[column_p] += -rho * (hat_p[:, t] + u_p[:, t])
            linear[column_r] += -rho * (hat_r[batteries, t] + u_r[batteries, t])
            sol = qp.solve(linear)
            new_p[:, t] = sol[column_p]
            new_r[batteries, t] = sol[column_r]
            reactive[:, t] = [sol[q[0][a.bus, 0]] - sol[q[1][a.bus, 0]] for a in agents]
        primal = float(np.sqrt(np.sum((p_all - new_p) ** 2) + np.sum((r_all - new_r) ** 2)))
        dual = float(rho * np.sqrt(np.sum((new_p - z_p) ** 2) + np.sum((new_r - z_r) ** 2)))
        z_p, z_r = new_p, new_r
        u_p += hat_p - z_p
        u_r += hat_r - z_r
        row = {"iteration": k + 1, "rho": rho, "primal_residual_kw": primal, "dual_residual": dual,
               "private_cost": cost, "max_gap_kw": float(np.abs(p_all - z_p).max())}
        if reference is not None:
            row["cost_gap_pct"] = 100 * (cost - reference) / abs(reference)
        history.append(row)
        if adapt and (k + 1) % 10 == 0 and k < iterations // 2:
            # residuals relative to the size of the schedules and of the prices
            scale_p = primal / max(np.linalg.norm(p_all), 1e-9)
            scale_d = dual / max(rho * np.linalg.norm(np.r_[u_p, u_r]), 1e-9)
            factor = 2.0 if scale_p > 5 * scale_d else 0.5 if scale_d > 5 * scale_p else 1.0
            if factor != 1.0:
                rho *= factor
                u_p /= factor
                u_r /= factor
                agent_side, grid = build(rho)
    plans = [{"p": p_all[i], "r": r_all[i],
              "unmet": float(x[i][agent_side[i][2].unmet][0]) if agent_side[i][2].unmet is not None else 0.0,
              "cost": float(agent_side[i][1] @ x[i])} for i in range(n)]
    return {"plans": plans, "q": reactive, "history": history, "private_cost": history[-1]["private_cost"]}


def envelopes(feeder, agents, kind: str = "equal share", margin=PLANNING_MARGIN) -> tuple[np.ndarray, np.ndarray]:
    """Export and import limits (agents x T) from grid data and connection capacities only.

    The operator takes the worst cases (all connections at their export limit; all at their import limit) and chooses
    the largest common share of the connection capacities that keeps the linear model within limits
    ("equal share"), the largest total limit ("largest total"), or looks only at the transformer ("transformer only")."""
    cap = {"export": np.array([a.export_capacity() for a in agents]),
           "import": np.array([a.import_capacity() for a in agents])}
    out = {}
    for side, sign in (("export", 1.0), ("import", -1.0)):
        m = Problem()
        if kind == "largest total":
            limit = [m.variables(T, 0.0, c, -1.0) for c in cap[side]]
        else:
            share = m.variables(T, 0.0, 1.0, -1000.0)
            limit = [m.variables(T, 0.0, c) for c in cap[side]]
            for i, c in enumerate(cap[side]):
                m.constraints([(limit[i], 1.0), (share, -c)], 0.0, 0.0)
        injection = [m.variables(T, -np.inf, np.inf) for _ in agents]
        for i in range(len(agents)):
            m.constraints([(injection[i], 1.0), (limit[i], -sign)], 0.0, 0.0)
        # the envelope scheme has no live reactive power control: limits must hold with inverters at unity
        add_grid(m, feeder, agents, injection, [None] * len(agents), margin=margin,
                 transformer_only=kind == "transformer only", reactive=False)
        x, _, _ = m.solve()
        out[side] = np.array([x[limit[i]] for i in range(len(agents))])
    return out["export"], out["import"]


def with_envelopes(feeder, agents, price, cap_price, kind: str, reserve=True) -> dict:
    export, import_ = envelopes(feeder, agents, kind)
    plans = []
    for i, a in enumerate(agents):
        # the inflexible demand is always served: the import limit cannot fall below it
        floor = np.maximum(import_[i], a.load)
        s = solve_agent(a, price, cap_price, reserve, export=export[i], import_=floor)
        s["cost"] = own_cost(a, s, price, cap_price)
        plans.append(s)
    return {"plans": plans, "q": np.zeros((len(agents), T))}


def check(feeder, agents, plans, q) -> dict:
    """Exact power flow of the plan and of the plan with all sold reserve activated."""
    out = {}
    for label, activate in (("plan", False), ("activated", True)):
        p = np.zeros((feeder.n, T))
        reactive = np.zeros((feeder.n, T))
        for i, a in enumerate(agents):
            p[a.bus] = plans[i]["p"] + (plans[i]["r"] if activate else 0.0)
            reactive[a.bus] = q[i]
        flow = feeder.power_flow(p / 1000.0, reactive / 1000.0)
        for key, value in network.violations(feeder, flow["vm"], flow["branch_mva"]).items():
            out[f"{label}_{key}"] = value
    return out
