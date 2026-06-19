"""Shared rendering helpers for the example scripts (matplotlib 3D)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

FIGDIR = os.path.join(os.path.dirname(__file__), "..", "docs", "figures")
os.makedirs(FIGDIR, exist_ok=True)

# colour-blind-friendly palette
C_REST = "#9aa7b8"
C_ARAP = "#1f77b4"
C_NAIVE = "#d62728"
C_ACCENT = "#ff7f0e"


def _set_equal(ax, V):
    lo = V.min(0); hi = V.max(0)
    c = (lo + hi) / 2; r = (hi - lo).max() / 2 * 1.05
    ax.set_xlim(c[0]-r, c[0]+r); ax.set_ylim(c[1]-r, c[1]+r); ax.set_zlim(c[2]-r, c[2]+r)
    ax.set_box_aspect((1, 1, 1))


def draw_mesh(ax, mesh, color=C_ARAP, alpha=0.9, edge="#33415540", lw=0.2,
              scalar=None, cmap="viridis", title=None, view=(20, -75)):
    """Render a mesh as a shaded triangle surface on a 3D axis."""
    V, F = mesh.V, mesh.F
    tris = V[F]
    if scalar is not None:
        s = scalar[F].mean(1)
        s = (s - s.min()) / (s.ptp() + 1e-12)
        facecolors = plt.get_cmap(cmap)(s)
    else:
        # simple lambert shading from face normals
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
        light = np.array([0.3, 0.4, 0.85]); light /= np.linalg.norm(light)
        shade = np.clip(0.45 + 0.55 * np.abs(n @ light), 0, 1)
        base = np.array(matplotlib.colors.to_rgb(color))
        facecolors = np.clip(base[None, :] * shade[:, None], 0, 1)
        facecolors = np.column_stack([facecolors, np.full(len(F), alpha)])
    pc = Poly3DCollection(tris, facecolors=facecolors, edgecolors=edge, linewidths=lw)
    ax.add_collection3d(pc)
    _set_equal(ax, V)
    ax.view_init(*view)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=12, pad=0)


def mark_constraints(ax, mesh, idxs, color, s=14):
    P = mesh.V[idxs]
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=color, s=s, depthshade=False,
               edgecolors="k", linewidths=0.3, zorder=10)


def relative_rms_edge_error(rest, deformed):
    """Table 1 metric: RMS of relative edge-length change over all edges."""
    edges = set()
    for a, b, c in rest.F:
        for u, v in ((a, b), (b, c), (c, a)):
            edges.add((min(u, v), max(u, v)))
    edges = np.array(list(edges))
    l0 = np.linalg.norm(rest.V[edges[:, 0]] - rest.V[edges[:, 1]], axis=1)
    l1 = np.linalg.norm(deformed.V[edges[:, 0]] - deformed.V[edges[:, 1]], axis=1)
    rel = (l1 - l0) / l0
    return float(np.sqrt(np.mean(rel ** 2)))


def savefig(fig, name):
    path = os.path.join(FIGDIR, name)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  wrote", os.path.relpath(path))
    return path
