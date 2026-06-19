"""
Example 7 - LIMITATION: cost grows with mesh resolution.

Section 5 of the paper ties the iteration count to the condition number of the
anchored Laplacian, which grows with the mesh size; that is why production
ARAP runs on a coarse cage / multiresolution proxy.

We bend the same bar at several resolutions and measure two things:

  left  : wall-clock TIME PER ITERATION    -> grows steeply with vertex count
  right : condition number of L_ff          -> grows ~linearly (paper's claim)

HONESTY NOTE (worth understanding): this reference code uses a *direct* sparse
solve for the global step, so each global step is exact and the number of
local/global iterations to converge stays roughly constant (~17-19) across all
these sizes -- printed below. So here the practical "use a coarse proxy"
pressure comes from the per-iteration cost. The condition-number growth the
paper highlights is what slows convergence specifically when an *iterative*
linear solver is used instead. Either way, bigger mesh = more expensive.
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from arap import shapes, ARAP
import _viz as viz


def run():
    resolutions = [(21, 7), (41, 11), (61, 15), (81, 21), (101, 25)]
    nverts, tper, conds, iters_conv = [], [], [], []

    for nx, ny in resolutions:
        mesh = shapes.make_bar(4, 1.0, nx, ny)
        left, right = shapes.left_right_indices(mesh, axis=0, frac=0.05)
        cons = {int(i): mesh.V[i].copy() for i in left}
        for i in right:
            t = mesh.V[i].copy(); t[2] += 2.0; cons[int(i)] = t
        s = ARAP(mesh, cons)

        # iterations until per-step relative energy change < 1e-4
        P = mesh.V.copy(); P[s.fixed] = s.C
        prev, it = None, 60
        for k in range(200):
            R = s.estimate_rotations(P); E = s.energy(P, R); P = s.solve_positions(R)
            if prev is not None and abs(prev - E) / max(prev, 1e-12) < 1e-4:
                it = k; break
            prev = E
        iters_conv.append(it)

        # time per iteration (local + global)
        t0 = time.time()
        for _ in range(5):
            R = s.estimate_rotations(P); P = s.solve_positions(R)
        tper.append((time.time() - t0) / 5 * 1000)  # ms

        nverts.append(mesh.n)
        A = s.L_ff.tocsc().astype(float)
        smax = spla.eigsh(A, k=1, which="LM", return_eigenvectors=False)[0]
        smin = spla.eigsh(A, k=1, which="SM", return_eigenvectors=False)[0]
        conds.append(smax / max(smin, 1e-12))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    ax1.plot(nverts, tper, "-o", color=viz.C_ARAP)
    ax1.set_xlabel("number of vertices")
    ax1.set_ylabel("time per iteration (ms)")
    ax1.set_title("Per-iteration cost grows with mesh size")
    ax1.grid(True, ls=":", alpha=0.5)

    ax2.loglog(nverts, conds, "-s", color=viz.C_ACCENT)
    ax2.set_xlabel("number of vertices")
    ax2.set_ylabel("cond(anchored Laplacian)")
    ax2.set_title("Condition number grows ~linearly (paper, Section 5)")
    ax2.grid(True, which="both", ls=":", alpha=0.5)
    fig.suptitle("Why production ARAP uses a coarse proxy / multiresolution", fontsize=13)
    viz.savefig(fig, "07_mesh_refinement.png")

    for v, tp, c, it in zip(nverts, tper, conds, iters_conv):
        print(f"  n={v:5d}  time/iter={tp:6.1f}ms  cond~{c:7.1f}  iters_to_converge={it}")


if __name__ == "__main__":
    run()
