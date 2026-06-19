"""
As-Rigid-As-Possible surface deformation (Sorkine & Alexa, SGP 2007).

The whole method is an alternating minimisation of one energy
(paper eq. 7):

    E(S') = sum_i  sum_{j in N(i)}  w_ij || (p'_i - p'_j) - R_i (p_i - p_j) ||^2

over two sets of unknowns:
    * the deformed vertex positions  p'   (the shape we want)
    * a rotation matrix R_i per vertex (the "as rigid as possible" part)

It alternates two steps until the energy stops dropping:

  LOCAL STEP  (eq. 5-6): positions fixed -> solve each R_i independently.
      Build the 3x3 covariance  S_i = sum_j w_ij e_ij e'_ij^T,
      take its SVD  S_i = U S V^T,  set  R_i = V U^T
      (flip a sign so det R_i = +1, i.e. a rotation, not a reflection).

  GLOBAL STEP (eq. 8-9): rotations fixed -> solve one sparse linear system
      L p' = b,   b_i = sum_j (w_ij / 2)(R_i + R_j)(p_i - p_j),
      subject to the handle/anchor constraints p'_k = c_k.

L is constant, so it is factored ONCE up front; each iteration is just a
cheap back-substitution. The energy never increases, which is exactly why
the iteration is guaranteed to converge (paper, Section 5).
"""

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .mesh import Mesh
from .cotangent import cotangent_weights, laplacian


class ARAP:
    def __init__(self, mesh: Mesh, constraints: dict[int, np.ndarray],
                 weights: str = "cotangent"):
        """
        mesh        : the rest shape S (connectivity + rest positions)
        constraints : {vertex_index: target_position} for anchors + handles.
                      Anchors keep their original position; handles get moved.
        weights     : "cotangent" (paper default, mesh-independent) or
                      "uniform" (w_ij = 1, shown in Fig. 2 to bias results).
        """
        self.mesh = mesh
        self.n = mesh.n
        self.V0 = mesh.V.copy()                      # rest positions p
        self.neighbors = mesh.neighbors()

        # --- precompute edge weights and Laplacian (done once) ---
        if weights == "uniform":
            import scipy.sparse as _sp
            rows, cols, vals = [], [], []
            for i in range(self.n):
                for j in self.neighbors[i]:
                    rows.append(i); cols.append(j); vals.append(1.0)
            self.W = _sp.coo_matrix((vals, (rows, cols)),
                                    shape=(self.n, self.n)).tocsr()
        else:
            self.W = cotangent_weights(mesh)         # sparse w_ij
        self.L = laplacian(self.W).tolil()

        self.constraints = {int(k): np.asarray(v, float) for k, v in constraints.items()}
        self.fixed = np.array(sorted(self.constraints), dtype=int)
        self.free = np.array([i for i in range(self.n) if i not in self.constraints], dtype=int)

        # --- split L into free/free and free/fixed blocks, factor once ---
        L = self.L.tocsr()
        self.L_ff = L[self.free][:, self.free].tocsc()
        self.L_fc = L[self.free][:, self.fixed].tocsc()
        self.solve_ff = spla.factorized(self.L_ff)   # reused every iteration

        # constraint target matrix (n_fixed, 3)
        self.C = np.array([self.constraints[k] for k in self.fixed]) if len(self.fixed) else np.zeros((0, 3))

        # cache rest edge vectors per vertex: e_ij = p_i - p_j
        self._rest_edges = []
        self._w_rows = []
        for i in range(self.n):
            nb = self.neighbors[i]
            E = self.V0[i] - self.V0[nb]             # (|N(i)|, 3)
            w = np.array([self.W[i, j] for j in nb])
            self._rest_edges.append(E)
            self._w_rows.append(w)

    # ---------------------------------------------------------------- local
    def estimate_rotations(self, P: np.ndarray) -> list[np.ndarray]:
        """LOCAL STEP: best-fit rotation R_i for the current positions P."""
        R = []
        for i in range(self.n):
            nb = self.neighbors[i]
            e = self._rest_edges[i]                  # rest edges  (k,3)
            ep = P[i] - P[nb]                        # deformed edges (k,3)
            w = self._w_rows[i]
            # S_i = sum_j w_ij e_ij e'_ij^T  ->  (e^T diag(w) ep)
            S = e.T @ (w[:, None] * ep)              # 3x3 covariance
            U, _, Vt = np.linalg.svd(S)
            Ri = Vt.T @ U.T
            if np.linalg.det(Ri) < 0:                # forbid reflections
                U[:, -1] *= -1
                Ri = Vt.T @ U.T
            R.append(Ri)
        return R

    # --------------------------------------------------------------- global
    def solve_positions(self, R: list[np.ndarray]) -> np.ndarray:
        """GLOBAL STEP: solve L p' = b for fixed rotations R."""
        b = np.zeros((self.n, 3))
        for i in range(self.n):
            nb = self.neighbors[i]
            w = self._w_rows[i]
            e = self._rest_edges[i]                  # (k,3)  e_ij = p_i - p_j
            Ri = R[i]
            acc = np.zeros(3)
            for idx, j in enumerate(nb):
                Rij = Ri + R[j]
                acc += 0.5 * w[idx] * (Rij @ e[idx])
            b[i] = acc

        rhs = b[self.free] - self.L_fc @ self.C      # move knowns to RHS
        P = self.V0.copy()
        Pf = np.column_stack([self.solve_ff(rhs[:, d]) for d in range(3)])
        P[self.free] = Pf
        P[self.fixed] = self.C
        return P

    # --------------------------------------------------------------- energy
    def energy(self, P: np.ndarray, R: list[np.ndarray]) -> float:
        """ARAP energy (paper eq. 7) for the current positions and rotations."""
        total = 0.0
        for i in range(self.n):
            nb = self.neighbors[i]
            e = self._rest_edges[i]
            ep = P[i] - P[nb]
            w = self._w_rows[i]
            d = ep - (R[i] @ e.T).T          # (p'_i-p'_j) - R_i(p_i-p_j)
            total += float(np.sum(w * np.sum(d * d, axis=1)))
        return total

    # ----------------------------------------------------------------- main
    def deform(self, iterations: int = 10, init: np.ndarray | None = None,
               record: bool = False):
        """
        Run the alternating minimisation.

        init    : initial guess p'_0. If None we start from the rest shape
                  with the constraints applied (a perfectly reasonable guess
                  for moderate edits; see README "initial guess" discussion).
        record  : if True, also return the per-iteration energy history so
                  you can plot convergence.
        """
        if init is None:
            P = self.V0.copy()
            P[self.fixed] = self.C
        else:
            P = init.copy()
            P[self.fixed] = self.C

        history = []
        for _ in range(iterations):
            R = self.estimate_rotations(P)
            if record:
                history.append(self.energy(P, R))
            P = self.solve_positions(R)

        R = self.estimate_rotations(P)
        if record:
            history.append(self.energy(P, R))
            return P, history
        return P
