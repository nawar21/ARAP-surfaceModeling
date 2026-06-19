"""
Minimal triangle-mesh container.

A mesh is just:
  - V : (n, 3) float array of vertex positions
  - F : (m, 3) int array of triangle vertex indices

Everything ARAP needs on top of that (one-ring neighbours, edge weights)
is derived from these two arrays. We keep this class deliberately small so
the interesting code lives in cotangent.py and deform.py.
"""

from __future__ import annotations
import numpy as np


class Mesh:
    def __init__(self, V: np.ndarray, F: np.ndarray):
        self.V = np.asarray(V, dtype=np.float64)
        self.F = np.asarray(F, dtype=np.int64)
        assert self.V.ndim == 2 and self.V.shape[1] == 3, "V must be (n,3)"
        assert self.F.ndim == 2 and self.F.shape[1] == 3, "F must be (m,3)"
        self._neighbors = None

    @property
    def n(self) -> int:
        return self.V.shape[0]

    @property
    def m(self) -> int:
        return self.F.shape[0]

    def neighbors(self) -> list[list[int]]:
        """One-ring neighbours N(i) for every vertex i (cached)."""
        if self._neighbors is None:
            nb = [set() for _ in range(self.n)]
            for a, b, c in self.F:
                nb[a].update((b, c))
                nb[b].update((a, c))
                nb[c].update((a, b))
            self._neighbors = [sorted(s) for s in nb]
        return self._neighbors

    def copy_with(self, V: np.ndarray) -> "Mesh":
        """Same connectivity, new geometry (used for the deformed mesh S')."""
        return Mesh(V.copy(), self.F.copy())

    def save_obj(self, path: str) -> None:
        """Write a Wavefront .obj so results can be opened in MeshLab/Blender."""
        with open(path, "w") as f:
            for x, y, z in self.V:
                f.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
            for a, b, c in self.F + 1:  # OBJ is 1-indexed
                f.write(f"f {a} {b} {c}\n")

    @staticmethod
    def load_obj(path: str) -> "Mesh":
        verts, faces = [], []
        with open(path) as f:
            for line in f:
                if line.startswith("v "):
                    verts.append([float(x) for x in line.split()[1:4]])
                elif line.startswith("f "):
                    # handle 'f a/b/c ...' by taking the vertex index only
                    idx = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:4]]
                    faces.append(idx)
        return Mesh(np.array(verts), np.array(faces))
