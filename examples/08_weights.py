"""
Example 8 — implementation detail that matters: cotangent vs uniform weights.

Paper Fig. 2 / Section 2.2: with uniform weights (w_ij = 1) the deformation
is biased by how the surface happens to be triangulated. Cotangent weights
cancel that bias, giving a mesh-independent result. We bend a bar whose
triangulation is intentionally lopsided (denser on one side) and compare.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from arap import shapes, ARAP, Mesh
import _viz as viz


def irregular_bar(length=4.0, width=1.0, nx=61, ny=13):
    """Bar grid with x-samples bunched toward the left end (graded mesh)."""
    t = np.linspace(0, 1, nx) ** 1.7          # nonuniform spacing
    xs = length * t
    ys = np.linspace(-width / 2, width / 2, ny)
    V = np.array([[x, y, 0.0] for x in xs for y in ys])
    F = []
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            a = ix * ny + iy; b = (ix + 1) * ny + iy
            c = (ix + 1) * ny + (iy + 1); d = ix * ny + (iy + 1)
            F += [[a, b, c], [a, c, d]]
    return Mesh(V, np.array(F))


def run():
    mesh = irregular_bar()
    left, right = shapes.left_right_indices(mesh, axis=0, frac=0.05)
    cons = {int(i): mesh.V[i].copy() for i in left}
    for i in right:
        t = mesh.V[i].copy(); t[2] += 2.2; cons[int(i)] = t

    uni = mesh.copy_with(ARAP(mesh, cons, weights="uniform").deform(iterations=25))
    cot = mesh.copy_with(ARAP(mesh, cons, weights="cotangent").deform(iterations=25))

    fig = plt.figure(figsize=(13, 4.3))
    for k, (m, c, title) in enumerate([
        (mesh, viz.C_REST, "Rest (graded mesh:\ndenser on the left)"),
        (uni, viz.C_NAIVE, "Uniform weights w=1\n-> meshing bias"),
        (cot, viz.C_ARAP, "Cotangent weights\n-> mesh-independent")]):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        viz.draw_mesh(ax, m, color=c, title=title, edge="#33415560", lw=0.3)
    fig.suptitle("Edge weights decide whether the mesh shows through the result",
                 fontsize=13)
    viz.savefig(fig, "08_weights.png")


if __name__ == "__main__":
    run()
