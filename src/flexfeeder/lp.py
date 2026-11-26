"""A small sparse builder for linear and diagonal quadratic programmes, solved with HiGHS, OSQP or Clarabel."""

from __future__ import annotations

import clarabel
import highspy
import numpy as np
import osqp
from scipy import sparse

INF = float("inf")


class Problem:
    """min c'x + 1/2 sum_i h_i x_i^2  s.t.  lo <= A x <= up,  lb <= x <= ub."""

    def __init__(self):
        self.lb, self.ub, self.cost = [], [], []
        self.rows, self.cols, self.vals, self.lo, self.up = [], [], [], [], []
        self.nx = self.nc = 0

    def variables(self, shape, lb=0.0, ub=INF, cost=0.0) -> np.ndarray:
        shape = (shape,) if np.isscalar(shape) else tuple(shape)
        size = int(np.prod(shape))
        index = np.arange(self.nx, self.nx + size).reshape(shape)
        self.nx += size
        for store, value in ((self.lb, lb), (self.ub, ub), (self.cost, cost)):
            store.append(np.broadcast_to(np.asarray(value, float), shape).ravel())
        return index

    def constraints(self, terms, lo=-INF, up=INF) -> np.ndarray:
        """One block of rows: terms = [(variable indices (m,) or (m, k), coefficients), ...]; returns row numbers."""
        first = np.atleast_1d(terms[0][0])
        m = first.shape[0]
        rows = np.arange(self.nc, self.nc + m)
        self.nc += m
        for index, coef in terms:
            index = np.atleast_1d(index)
            index = index.reshape(m, -1)
            coef = np.broadcast_to(np.asarray(coef, float).reshape(-1, 1) if np.ndim(coef) == 1 else coef,
                                   index.shape)
            self.rows.append(np.repeat(rows, index.shape[1]))
            self.cols.append(index.ravel())
            self.vals.append(coef.ravel())
        self.lo.append(np.broadcast_to(np.asarray(lo, float), (m,)))
        self.up.append(np.broadcast_to(np.asarray(up, float), (m,)))
        return rows

    def matrices(self):
        a = sparse.csc_matrix((np.concatenate(self.vals), (np.concatenate(self.rows), np.concatenate(self.cols))),
                              shape=(self.nc, self.nx))
        a.eliminate_zeros()
        return (a, np.concatenate(self.lo), np.concatenate(self.up), np.concatenate(self.lb),
                np.concatenate(self.ub), np.concatenate(self.cost))

    def solve(self) -> tuple[np.ndarray, float, np.ndarray]:
        """Linear programme: (solution, objective, row duals)."""
        a, lo, up, lb, ub, cost = self.matrices()
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        model = highspy.HighsLp()
        model.num_col_, model.num_row_ = self.nx, self.nc
        model.col_cost_, model.col_lower_, model.col_upper_ = cost, lb, ub
        model.row_lower_, model.row_upper_ = lo, up
        model.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        model.a_matrix_.start_, model.a_matrix_.index_, model.a_matrix_.value_ = a.indptr, a.indices, a.data
        h.passModel(model)
        h.run()
        if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise RuntimeError(f"not optimal: {h.modelStatusToString(h.getModelStatus())}")
        sol = h.getSolution()
        return np.array(sol.col_value), h.getObjectiveValue(), np.array(sol.row_dual)


class QP:
    """The same problem with a diagonal quadratic term, set up once in OSQP and re-solved with new linear costs."""

    def __init__(self, problem: Problem, diagonal: np.ndarray, eps: float = 1e-6, max_iter: int = 20000):
        a, lo, up, lb, ub, cost = problem.matrices()
        full = sparse.vstack([a, sparse.identity(problem.nx, format="csc")], format="csc")
        self.cost = cost
        self.solver = osqp.OSQP()
        self.solver.setup(P=sparse.diags(diagonal, format="csc"), q=cost, A=full, l=np.r_[lo, lb], u=np.r_[up, ub],
                          verbose=False, eps_abs=eps, eps_rel=eps, max_iter=max_iter, polishing=True)
        self.lo, self.up, self.n_x = np.r_[lo, lb], np.r_[up, ub], problem.nx

    def solve(self, linear: np.ndarray | None = None, lower: np.ndarray | None = None,
              upper: np.ndarray | None = None) -> np.ndarray:
        if linear is not None:
            self.solver.update(q=linear)
        if lower is not None or upper is not None:
            self.solver.update(l=self.lo if lower is None else lower, u=self.up if upper is None else upper)
        res = self.solver.solve()
        if res.info.status not in ("solved", "solved inaccurate", "maximum iterations reached"):
            raise RuntimeError(res.info.status)
        return res.x


class InteriorQP:
    """The same problem solved by an interior point method (Clarabel): slower to repeat than a warm-started OSQP on
    small problems, but quick and accurate on badly conditioned ones such as the grid projection."""

    def __init__(self, problem: Problem, diagonal: np.ndarray):
        a, lo, up, lb, ub, cost = problem.matrices()
        full = sparse.vstack([a, sparse.identity(problem.nx, format="csr")], format="csr")
        lo, up = np.r_[lo, lb], np.r_[up, ub]
        equal = np.flatnonzero(lo == up)
        upper = np.flatnonzero((lo != up) & np.isfinite(up))
        lower = np.flatnonzero((lo != up) & np.isfinite(lo))
        self.a = sparse.vstack([full[equal], full[upper], -full[lower]], format="csc")
        self.b = np.r_[up[equal], up[upper], -lo[lower]]
        self.cones = [clarabel.ZeroConeT(len(equal)), clarabel.NonnegativeConeT(len(upper) + len(lower))]
        self.p = sparse.diags(diagonal, format="csc")
        self.cost = cost
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        self.solver = clarabel.DefaultSolver(self.p, cost, self.a, self.b, self.cones, settings)

    def solve(self, linear: np.ndarray) -> np.ndarray:
        self.solver.update(q=linear)
        res = self.solver.solve()
        if str(res.status) not in ("Solved", "AlmostSolved"):
            raise RuntimeError(str(res.status))
        return np.array(res.x)
