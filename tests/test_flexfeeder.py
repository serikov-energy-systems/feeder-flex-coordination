"""Tests on a small synthetic feeder and synthetic prosumers (no data download)."""

import numpy as np
import pytest

from flexfeeder import coordination as co
from flexfeeder import fairness, network, online
from flexfeeder.lp import InteriorQP, Problem, QP
from flexfeeder.scenario import Agent

T = 24


def feeder(n=6, rating=0.4):
    """A transformer and a line of buses, on 1 MVA."""
    parent = np.r_[-1, np.arange(n - 1)]
    r = np.r_[0.03, np.full(n - 1, 0.12)]
    x = np.r_[0.14, np.full(n - 1, 0.04)]
    return network.Feeder(parent, r, x, np.r_[rating, np.full(n - 1, 0.25)], np.arange(n))


def agents(n=6, pv=60.0, ev=True):
    hours = np.arange(T)
    out = []
    for b in range(1, n):
        sun = pv * np.clip(np.sin((hours - 6) / 12 * np.pi), 0, None)
        window = (hours >= 18) | (hours < 7)
        out.append(Agent(b, 3.0 + 2.0 * (hours >= 17), sun, pv, pv / 2, pv, 12.0 if ev else 0.0, window, 11.0,
                         np.full(T, 1.5), 4.0, 3.0))
    return out


PRICE = (80 + 60 * np.sin((np.arange(T) - 10) / 24 * 2 * np.pi)) / 1000
CAP = np.full(T, 0.015)


def test_power_flow_two_bus_closed_form():
    f = network.Feeder(np.array([-1]), np.array([0.5]), np.array([0.0]), np.array([1.0]), np.array([0]))
    p = -0.05                                      # 50 kW load, resistive line: V (V0 - V) = r P
    v = f.power_flow(np.array([p]))["vm"][0, 0]
    v0 = network.V_SLACK
    assert v == pytest.approx((v0 + np.sqrt(v0 ** 2 + 4 * 0.5 * p)) / 2, abs=1e-9)


def test_linear_model_is_close_to_the_power_flow():
    f = feeder()
    p = np.array([0.0, 0.02, -0.015, 0.01, 0.02, -0.01])
    assert np.max(np.abs(f.voltages(p) - f.power_flow(p)["vm"][:, 0])) < 2e-3


def test_solvers_agree_on_a_quadratic_programme():
    m = Problem()
    x = m.variables(3, 0.0, 10.0, -np.array([1.0, 2.0, 3.0]))
    m.constraints([(x[None, :], np.ones((1, 3)))], up=4.0)
    a = QP(m, np.ones(3), eps=1e-9).solve()
    b = InteriorQP(m, np.ones(3)).solve(m.matrices()[5])
    assert np.allclose(a, b, atol=1e-5)
    assert b.sum() == pytest.approx(4.0, abs=1e-6)


def test_agent_plan_respects_its_devices():
    a = agents()[0]
    s = co.solve_agent(a, PRICE, CAP)
    assert s["unmet"] == pytest.approx(0.0, abs=1e-6)
    assert np.all(s["r"] <= 2 * a.battery_kw + 1e-6)
    assert np.all(s["p"] <= a.pv + a.battery_kw + 1e-6)


def test_central_solution_keeps_the_limits_and_costs_more_than_no_grid():
    f, ag = feeder(), agents()
    free = co.uncoordinated(ag, PRICE, CAP)
    best = co.central(f, ag, PRICE, CAP)
    check = co.check(f, ag, best["plans"], best["q"])
    assert co.check(f, ag, free["plans"], free["q"])["activated_max_loading"] > 1.02
    assert check["plan_max_loading"] <= 1.01 and check["activated_max_loading"] <= 1.01
    assert check["activated_max_vm"] <= network.V_MAX + 1e-3
    assert best["private_cost"] >= sum(s["cost"] for s in free["plans"]) - 1e-6


def test_distributed_solution_converges_to_the_central_one():
    f, ag = feeder(), agents()
    best = co.central(f, ag, PRICE, CAP)
    res = co.admm(f, ag, PRICE, CAP, rho=0.003, iterations=120, reference=best["private_cost"])
    assert abs(res["history"][-1]["cost_gap_pct"]) < 1.0
    assert res["history"][-1]["max_gap_kw"] < 0.3


def test_envelopes_are_safe_when_everybody_uses_them_fully():
    f, ag = feeder(), agents()
    export, import_ = co.envelopes(f, ag, "equal share")
    for limit, sign in ((export, 1.0), (import_, -1.0)):
        p = np.zeros((f.n, T))
        for i, a in enumerate(ag):
            p[a.bus] = sign * limit[i]
        flow = f.power_flow(p / 1000.0)
        assert flow["vm"].max() <= network.V_MAX + 2e-3 and flow["vm"].min() >= network.V_MIN - 2e-3
        assert (flow["branch_p"] * sign * -1 / f.rating[:, None]).max() <= 1.01


def test_fairness_rules_keep_the_limits_and_rank_as_expected():
    f = feeder()
    pv = np.zeros((f.n, 8))
    pv[1:] = np.linspace(40, 90, 8)[None, :] * np.linspace(0.6, 1.4, f.n - 1)[:, None]
    load = np.full((f.n, 8), 2.0)
    worst, total = {}, {}
    for rule in fairness.RULES:
        r = fairness.season(f, pv, load, rule)
        injection = -load.copy()
        injection[r["buses"]] += r["available"] - r["curtailed"]
        assert f.voltages(injection / 1000.0).max() <= network.V_MAX - fairness.MARGIN + 1e-6, rule
        assert (f.path_matrix() @ injection <= 980 * f.rating[:, None] + 1e-5).all(), rule
        m = fairness.metrics(r)
        worst[rule], total[rule] = m["worst_delivered"], m["curtailed_share"]
    assert min(total.values()) == pytest.approx(total["efficient"], abs=1e-6)
    assert worst["max-min"] >= worst["proportional"] - 1e-6
    assert worst["max-min"] >= worst["efficient"] - 1e-6


def test_online_optimum_is_feasible_and_feedback_reduces_violations():
    f = feeder()
    rating = np.r_[0.0, np.full(f.n - 1, 120.0)]
    plant = online.Plant(f, rating)
    pv = rating[:, None] * np.linspace(0.5, 0.9, 12)[None, :]
    load = np.full((f.n, 12), 2.0)
    best = np.array([plant.optimum(pv[plant.buses, k], load[:, k], 0.003) for k in range(12)]).T
    perfect = online.run(plant, pv, load, "optimum", optimum=best)
    nothing = online.run(plant, pv, load, "none", optimum=best)
    feedback = online.run(plant, pv, load, "feedback", optimum=best, inner=30, step_v=8000.0, step_f=0.08)
    assert perfect["violation_time"] == 0.0 and nothing["violation_time"] > 0.9
    assert feedback["violation_time"] < 0.5 * nothing["violation_time"]
