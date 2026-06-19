"""
Example 6 - LIMITATION: local minima / the result depends on the initial guess.

The ARAP energy is non-linear and non-convex, so the iteration only finds a
*local* minimum, and which one it finds depends on where you start and on the
path you take to get there (paper Section 4 "initial guess", Section 5).

We fold a bar in half: anchor the left end and translate the right-end handle
back over the anchor (a pure translation that forces a ~180-degree bend). We
solve the SAME final constraint two ways:

  * one-shot   : a single solve from the default (naive Laplacian) guess.
  * incremental: the same fold reached in 24 small warm-started steps (the
                 "previous frame" strategy the paper uses for interaction).

They settle into DIFFERENT shapes with SIMILAR energy. Neither is "the"
answer -- there are many locally rigid configurations that satisfy the
constraint, and the solver returns whichever basin you landed in. That is the
practical catch: for big edits the outcome is path-dependent, so production
tools feed ARAP small continuous edits (interaction) or a good warm start
rather than one giant jump. Note too that a lower energy does NOT mean the
shape you intended -- here the energies are close but the shapes differ.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from arap import shapes, ARAP
import _viz as viz


def run():
    mesh = shapes.make_bar(length=4, width=1.0, nx=61, ny=11)
    left, right = shapes.left_right_indices(mesh, axis=0, frac=0.05)
    anchors = {int(i): mesh.V[i].copy() for i in left}

    def targets(frac):
        cons = dict(anchors)
        for i in right:
            rest = mesh.V[i].copy()
            folded = rest.copy(); folded[0] = 0.0; folded[2] = 1.2
            cons[int(i)] = rest + frac * (folded - rest)
        return cons

    cons = targets(1.0)
    one = mesh.copy_with(ARAP(mesh, cons).deform(iterations=120))

    P = mesh.V.copy()
    for k in range(1, 25):
        P = ARAP(mesh, targets(k / 24)).deform(iterations=6, init=P)
    inc = mesh.copy_with(P)

    s = ARAP(mesh, cons)
    E_one = s.energy(one.V, s.estimate_rotations(one.V))
    E_inc = s.energy(inc.V, s.estimate_rotations(inc.V))

    fig = plt.figure(figsize=(12.5, 4.8))
    ax1 = fig.add_subplot(121, projection="3d")
    viz.draw_mesh(ax1, one, color="#6a51a3", view=(6, -90),
                  title=f"One-shot solve\n(a local minimum, E={E_one:.2f})")
    ax2 = fig.add_subplot(122, projection="3d")
    viz.draw_mesh(ax2, inc, color=viz.C_ARAP, view=(6, -90),
                  title=f"Incremental path\n(a DIFFERENT local minimum, E={E_inc:.2f})")
    fig.suptitle("Same fold constraint, different starting path -> different local minima (similar energy)",
                 fontsize=12.5)
    viz.savefig(fig, "06_local_minima.png")

    print(f"  one-shot   : maxZ={one.V[:,2].max():.2f}  E={E_one:.3f}")
    print(f"  incremental: maxZ={inc.V[:,2].max():.2f}  E={E_inc:.3f}")
    print("  -> different shapes at similar energy: outcome is path/initialisation dependent")


if __name__ == "__main__":
    run()
