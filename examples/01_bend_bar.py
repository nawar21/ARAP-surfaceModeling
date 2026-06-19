"""
Example 1 — IT WORKS: bend a bar by *only translating* the handle.

This is the paper's headline result (Figures 1, 4, 7): the user never tells
the method to rotate anything. They drag one end. ARAP's local step discovers
the right per-vertex rotations on its own, so the bar bends like a physical
beam instead of shearing.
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

    cons = {int(i): mesh.V[i].copy() for i in left}     # anchor left end
    for i in right:                                     # translate right end up+over
        t = mesh.V[i].copy(); t[2] += 2.2; t[0] -= 0.6
        cons[int(i)] = t

    solver = ARAP(mesh, cons)
    P = solver.deform(iterations=15)
    out = mesh.copy_with(P)

    fig = plt.figure(figsize=(11, 4.5))
    ax1 = fig.add_subplot(121, projection="3d")
    viz.draw_mesh(ax1, mesh, color=viz.C_REST, title="Rest shape  S", view=(16, -88))
    viz.mark_constraints(ax1, mesh, left, "#2ca02c")
    viz.mark_constraints(ax1, mesh, right, viz.C_ACCENT)

    ax2 = fig.add_subplot(122, projection="3d")
    viz.draw_mesh(ax2, out, color=viz.C_ARAP,
                  title="ARAP result  S'  (handle only TRANSLATED)", view=(16, -88))
    viz.mark_constraints(ax2, out, np.array(list(right)), viz.C_ACCENT)
    fig.suptitle("Bending a bar — local rotations recovered automatically",
                 fontsize=13)
    viz.savefig(fig, "01_bend_bar.png")

    err = viz.relative_rms_edge_error(mesh, out)
    print(f"  relative RMS edge-length error: {err:.4f}  (low => near-isometric bend)")


if __name__ == "__main__":
    run()
