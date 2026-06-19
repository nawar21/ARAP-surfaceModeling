"""
Example 3 — WHY THE ROTATIONS MATTER: naive Laplacian editing vs ARAP.

The global step alone, run ONCE with every R_i forced to the identity, is
exactly "naive Laplacian editing": minimise ||L p' - delta||^2 with the
handle constraints. That is also ARAP's default initial guess.

Because it cannot rotate the local frames, naive editing shears/squashes the
geometry under a translated handle (paper Fig. 3, Fig. 5: the Poisson/linear
comparison). ARAP's iterations fix this by re-estimating rotations.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from arap import shapes, ARAP
import _viz as viz


def run():
    mesh = shapes.make_bumpy_bar(length=4, width=1.0, nx=61, ny=15)
    left, right = shapes.left_right_indices(mesh, axis=0, frac=0.05)
    cons = {int(i): mesh.V[i].copy() for i in left}
    for i in right:
        t = mesh.V[i].copy(); t[2] += 3.5; t[0] -= 1.5; cons[int(i)] = t

    solver = ARAP(mesh, cons)
    # naive = exactly ONE global solve with identity rotations (no local step)
    R_id = [np.eye(3) for _ in range(mesh.n)]
    naive = mesh.copy_with(solver.solve_positions(R_id))
    # full ARAP
    arap = mesh.copy_with(solver.deform(iterations=20))

    fig = plt.figure(figsize=(13, 4.3))
    for k, (m, c, t) in enumerate([
        (mesh, viz.C_REST, "Rest shape"),
        (naive, viz.C_NAIVE, "Naive Laplacian (1 solve, no rotation)\n-> shears, detail flattens"),
        (arap, viz.C_ARAP, "ARAP (20 iters)\n-> rigid local rotations, detail kept")]):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        viz.draw_mesh(ax, m, color=c, title=t, view=(14, -88))
    fig.suptitle("Same translated handle: local rotations are what save the shape",
                 fontsize=13)
    viz.savefig(fig, "03_naive_vs_arap.png")

    print(f"  naive edge-error: {viz.relative_rms_edge_error(mesh, naive):.4f}")
    print(f"  ARAP  edge-error: {viz.relative_rms_edge_error(mesh, arap):.4f}")


if __name__ == "__main__":
    run()
