"""
Cotangent edge weights and the discrete Laplace-Beltrami operator.

Paper, Section 2.2:  w_ij = 1/2 (cot a_ij + cot b_ij)

where a_ij and b_ij are the two angles *opposite* the edge (i, j) in the
two triangles that share it (a boundary edge has only one such angle).

These weights are the reason ARAP results are (mostly) independent of how
the surface happens to be triangulated. Figure 2 in the paper shows that
plain uniform weights (w_ij = 1) bias the deformation toward the meshing;
cotangent weights cancel that bias out.

The Laplacian L assembled here is the *cotangent* Laplacian:
    L[i, i] =  sum_j w_ij
    L[i, j] = -w_ij           (j a neighbour of i)
It is symmetric positive semi-definite, which is what lets us pre-factor it
once and reuse the factorisation across all ARAP iterations (Section 3).
"""

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from .mesh import Mesh


def _cot(a: np.ndarray, b: np.ndarray) -> float:
    """Cotangent of the angle between vectors a and b."""
    cross = np.linalg.norm(np.cross(a, b))
    if cross < 1e-12:
        cross = 1e-12
    return float(np.dot(a, b) / cross)


def cotangent_weights(mesh: Mesh) -> sp.csr_matrix:
    """Return a sparse, symmetric (n, n) matrix W with W[i, j] = w_ij."""
    n = mesh.n
    rows, cols, vals = [], [], []
    for tri in mesh.F:
        for k in range(3):
            i = tri[k]
            j = tri[(k + 1) % 3]
            o = tri[(k + 2) % 3]          # the vertex opposite edge (i, j)
            # angle at the opposite vertex o
            cot = _cot(mesh.V[i] - mesh.V[o], mesh.V[j] - mesh.V[o])
            w = 0.5 * cot
            rows += [i, j]
            cols += [j, i]
            vals += [w, w]                # symmetric contribution
    W = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    return W


def laplacian(W: sp.csr_matrix) -> sp.csr_matrix:
    """Cotangent Laplacian L = diag(row-sums of W) - W."""
    deg = np.asarray(W.sum(axis=1)).ravel()
    L = sp.diags(deg) - W
    return L.tocsr()
