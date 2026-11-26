"""A radial low-voltage feeder: linear model for optimisation (LinDistFlow) and an exact power flow to check it.

Buses 0..n-1 exclude the slack. Branch i feeds bus i from parent[i] (-1 is the slack). Everything in per unit on a
base of 1 MVA. The first branch is the distribution transformer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

V_MIN, V_MAX = 0.95, 1.05
V_SLACK = 1.02


@dataclass(frozen=True)
class Feeder:
    parent: np.ndarray
    r: np.ndarray              # branch resistance (p.u.)
    x: np.ndarray
    rating: np.ndarray         # branch apparent power limit (MVA)
    order: np.ndarray          # buses in breadth-first order (parents before children)

    @property
    def n(self) -> int:
        return len(self.parent)

    def path_matrix(self) -> np.ndarray:
        """A[b, j] = 1 if branch b lies between the slack and bus j."""
        a = np.zeros((self.n, self.n))
        for j in range(self.n):
            b = j
            while b >= 0:
                a[b, j] = 1.0
                b = self.parent[b]
        return a

    def sensitivities(self) -> tuple[np.ndarray, np.ndarray]:
        """Voltage magnitude sensitivities R, X (bus x bus): v = v_slack + R p + X q for injections p, q (MW)."""
        a = self.path_matrix()
        return a.T @ np.diag(self.r) @ a, a.T @ np.diag(self.x) @ a

    def voltages(self, p: np.ndarray, q: np.ndarray | None = None) -> np.ndarray:
        """Linear voltages for injections (n,) or (n, t)."""
        r, x = self.sensitivities()
        q = np.zeros_like(p) if q is None else q
        return V_SLACK + r @ p + x @ q

    def power_flow(self, p: np.ndarray, q: np.ndarray | None = None, tol: float = 1e-10,
                   max_iter: int = 100) -> dict:
        """Exact AC power flow of the radial feeder by backward and forward sweeps. p, q: injections (n,) or (n, t)."""
        p = np.atleast_2d(np.asarray(p, float).T).T
        q = np.zeros_like(p) if q is None else np.atleast_2d(np.asarray(q, float).T).T
        s = p + 1j * q
        z = (self.r + 1j * self.x)[:, None]
        v = np.full(s.shape, V_SLACK, complex)
        for _ in range(max_iter):
            current = -np.conj(s / v)                          # drawn by each bus
            for b in self.order[::-1]:                         # backward: add the children to the parent branch
                if self.parent[b] >= 0:
                    current[self.parent[b]] += current[b]
            new = np.empty_like(v)
            for b in self.order:                               # forward: voltage drop along each branch
                upstream = V_SLACK if self.parent[b] < 0 else new[self.parent[b]]
                new[b] = upstream - z[b] * current[b]
            change = np.max(np.abs(new - v))
            v = new
            if change < tol:
                break
        else:
            raise RuntimeError("power flow did not converge")
        start = np.array([np.full(s.shape[1], V_SLACK, complex) if self.parent[b] < 0 else v[self.parent[b]]
                          for b in range(self.n)])
        flow = start * np.conj(current)                        # power entering each branch, slack side
        return {"vm": np.abs(v), "branch_mva": np.abs(flow), "branch_p": flow.real}


def violations(feeder: Feeder, vm: np.ndarray, branch_mva: np.ndarray) -> dict:
    """Hours (or steps) and size of voltage and loading violations of a power flow result."""
    over_v = np.maximum(vm - V_MAX, 0).max(axis=0)
    under_v = np.maximum(V_MIN - vm, 0).max(axis=0)
    load = (branch_mva / feeder.rating[:, None]).max(axis=0)
    return {"steps_overvoltage": int((over_v > 1e-4).sum()), "steps_undervoltage": int((under_v > 1e-4).sum()),
            "steps_overload": int((load > 1.005).sum()), "max_vm": float(vm.max()), "min_vm": float(vm.min()),
            "max_loading": float(load.max())}


def from_simbench(code: str = "1-LV-rural3--2-no_sw") -> tuple[Feeder, dict]:
    """The feeder and a map of the SimBench bus numbers to feeder buses, with the net itself."""
    import networkx as nx
    import simbench as sb

    net = sb.get_simbench_net(code)
    open_lines = set(net.switch[(net.switch.et == "l") & (~net.switch.closed)].element)
    graph = nx.Graph()
    trafo = net.trafo.iloc[0]
    slack, low = int(trafo.hv_bus), int(trafo.lv_bus)
    v_kv = float(trafo.vn_lv_kv)
    base = v_kv ** 2 / 1.0                                     # ohm, on 1 MVA
    zk = trafo.vk_percent / 100 / trafo.sn_mva                 # per unit on 1 MVA
    rk = trafo.vkr_percent / 100 / trafo.sn_mva
    graph.add_edge(slack, low, r=rk, x=float(np.sqrt(zk ** 2 - rk ** 2)), rating=float(trafo.sn_mva))
    for idx, line in net.line.iterrows():
        if idx in open_lines:
            continue
        graph.add_edge(int(line.from_bus), int(line.to_bus), r=line.r_ohm_per_km * line.length_km / line.parallel / base,
                       x=line.x_ohm_per_km * line.length_km / line.parallel / base,
                       rating=float(np.sqrt(3) * v_kv * line.max_i_ka * line.parallel))
    graph = graph.subgraph(nx.node_connected_component(graph, slack))
    if not nx.is_tree(graph):
        raise ValueError("the feeder is not radial")
    order = list(nx.bfs_tree(graph, slack))[1:]
    pred = dict(nx.bfs_predecessors(graph, slack))
    pos = {b: i for i, b in enumerate(order)}
    parent = np.array([pos.get(pred[b], -1) for b in order])
    data = [graph[pred[b]][b] for b in order]
    feeder = Feeder(parent, np.array([d["r"] for d in data]), np.array([d["x"] for d in data]),
                    np.array([d["rating"] for d in data]), np.arange(len(order)))
    return feeder, {"position": pos, "net": net}
