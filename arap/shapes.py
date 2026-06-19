"""
Procedural triangle meshes so the demos run with zero external assets.

  make_bar      : a long flat strip (the classic "bend a bar" example)
  make_bumpy_bar: a bar with a raised bump, to show DETAIL PRESERVATION
  make_cylinder : a tube (the classic "twist" example)
"""

from __future__ import annotations
import numpy as np
from .mesh import Mesh


def make_bar(length=4.0, width=1.0, nx=41, ny=11) -> Mesh:
    """Flat rectangular strip in the XY plane, length along +X."""
    xs = np.linspace(0, length, nx)
    ys = np.linspace(-width / 2, width / 2, ny)
    V = np.array([[x, y, 0.0] for x in xs for y in ys])
    F = []
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            a = ix * ny + iy
            b = (ix + 1) * ny + iy
            c = (ix + 1) * ny + (iy + 1)
            d = ix * ny + (iy + 1)
            F += [[a, b, c], [a, c, d]]
    return Mesh(V, np.array(F))


def make_bumpy_bar(length=4.0, width=1.0, nx=61, ny=15,
                   bump_height=0.35, bump_sigma=0.4) -> Mesh:
    """Bar with a Gaussian bump near the middle: high-frequency detail that
    a good deformation method should carry along rigidly while bending."""
    m = make_bar(length, width, nx, ny)
    cx = length / 2.0
    r2 = (m.V[:, 0] - cx) ** 2 + (m.V[:, 1] ** 2)
    m.V[:, 2] = bump_height * np.exp(-r2 / (2 * bump_sigma ** 2))
    return m


def make_cylinder(length=4.0, radius=0.5, n_along=41, n_around=24) -> Mesh:
    """Open tube whose axis is +X (for twist / bend-with-rotation demos)."""
    xs = np.linspace(0, length, n_along)
    thetas = np.linspace(0, 2 * np.pi, n_around, endpoint=False)
    V = []
    for x in xs:
        for t in thetas:
            V.append([x, radius * np.cos(t), radius * np.sin(t)])
    V = np.array(V)
    F = []
    for ix in range(n_along - 1):
        for it in range(n_around):
            it2 = (it + 1) % n_around
            a = ix * n_around + it
            b = (ix + 1) * n_around + it
            c = (ix + 1) * n_around + it2
            d = ix * n_around + it2
            F += [[a, b, c], [a, c, d]]
    return Mesh(V, np.array(F))


def left_right_indices(mesh: Mesh, axis=0, frac=0.06):
    """Helper: indices of vertices near the min (left) and max (max) ends
    along `axis`. Handy for anchoring one end and grabbing the other."""
    coord = mesh.V[:, axis]
    lo, hi = coord.min(), coord.max()
    span = hi - lo
    left = np.where(coord <= lo + frac * span)[0]
    right = np.where(coord >= hi - frac * span)[0]
    return left, right
