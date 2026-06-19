"""
Example 4 — WHEN IT WORKS vs WHEN IT CAN'T: edge-length preservation.

ARAP penalises non-rigid motion, so when the constraints *allow* a near-rigid
(isometric) answer, edge lengths are preserved almost perfectly -- this is the
paper's Table 1 ("relative RMS edge error" is tiny for bends/twists).

But ARAP cannot break the laws of geometry. If you constrain the shape in a
way that REQUIRES stretching (e.g. pin both ends and pull the middle far out,
or scale a handle outward), the surface must stretch; the residual energy and
edge error stay high. That is a limitation to understand, not a bug.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from arap import shapes, ARAP
import _viz as viz


def bend(mesh, lift):
    left, right = shapes.left_right_indices(mesh, axis=0, frac=0.05)
    cons = {int(i): mesh.V[i].copy() for i in left}
    for i in right:
        t = mesh.V[i].copy(); t[2] += lift; cons[int(i)] = t
    return ARAP(mesh, cons).deform(iterations=25)


def stretch(mesh, factor):
    """Pin the left end, pull the right end straight out along +X by `factor`
    of the bar length. This DEMANDS stretching -> ARAP cannot stay isometric."""
    left, right = shapes.left_right_indices(mesh, axis=0, frac=0.05)
    L = mesh.V[:, 0].max()
    cons = {int(i): mesh.V[i].copy() for i in left}
    for i in right:
        t = mesh.V[i].copy(); t[0] += factor * L; cons[int(i)] = t
    return ARAP(mesh, cons).deform(iterations=25)


def run():
    mesh = shapes.make_bar(length=4, width=1.0, nx=51, ny=13)
    cases = [
        ("bend\nlift 1.0", bend(mesh, 1.0)),
        ("bend\nlift 2.5", bend(mesh, 2.5)),
        ("stretch\n+30%", stretch(mesh, 0.30)),
        ("stretch\n+80%", stretch(mesh, 0.80)),
    ]
    errs = [viz.relative_rms_edge_error(mesh, mesh.copy_with(P)) for _, P in cases]

    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = [viz.C_ARAP, viz.C_ARAP, viz.C_NAIVE, viz.C_NAIVE]
    bars = ax.bar([c[0] for c in cases], errs, color=colors)
    for b, e in zip(bars, errs):
        ax.text(b.get_x() + b.get_width() / 2, e, f"{e:.3f}",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("relative RMS edge-length error")
    ax.set_title("Bends stay near-isometric (low error);\nforced stretches cannot (high error)")
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    viz.savefig(fig, "04_edge_length_error.png")
    for (name, _), e in zip(cases, errs):
        print(f"  {name.replace(chr(10),' '):18s} -> {e:.4f}")


if __name__ == "__main__":
    run()
