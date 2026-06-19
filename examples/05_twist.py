"""
Example 5 — twist (paper Fig. 6).

Anchor one end of a tube, rotate the other end about the tube axis. ARAP
distributes the twist smoothly along the length because each local cell only
wants to rotate rigidly relative to its neighbours.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from arap import shapes, ARAP
import _viz as viz


def run():
    mesh = shapes.make_cylinder(length=4, radius=0.5, n_along=41, n_around=24)
    left, right = shapes.left_right_indices(mesh, axis=0, frac=0.04)

    angle = np.deg2rad(120)
    c, s = np.cos(angle), np.sin(angle)
    Rz = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])  # rotate about X axis

    cons = {int(i): mesh.V[i].copy() for i in left}
    for i in right:
        cons[int(i)] = Rz @ mesh.V[i]

    out = mesh.copy_with(ARAP(mesh, cons).deform(iterations=25))

    fig = plt.figure(figsize=(11, 4.5))
    ax1 = fig.add_subplot(121, projection="3d")
    viz.draw_mesh(ax1, mesh, color=viz.C_REST, title="Rest tube", view=(15, -75))
    ax2 = fig.add_subplot(122, projection="3d")
    viz.draw_mesh(ax2, out, color=viz.C_ARAP, title="ARAP twist (120 deg)", view=(15, -75))
    fig.suptitle("Twisting a cylinder — smooth distribution of rotation", fontsize=13)
    viz.savefig(fig, "05_twist.png")
    print(f"  edge error: {viz.relative_rms_edge_error(mesh, out):.4f}")


if __name__ == "__main__":
    run()
