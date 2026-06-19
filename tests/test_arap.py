"""
Sanity checks for the ARAP implementation. Run with:  python tests/test_arap.py
(kept dependency-free so it works without pytest installed)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from arap import shapes, ARAP


def test_rigid_motion_is_free():
    """A pure rigid motion of the WHOLE mesh must cost ~0 energy: the local
    rotations should absorb it exactly."""
    mesh = shapes.make_bar(nx=21, ny=7)
    theta = 0.7
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    t = np.array([2.0, -1.0, 0.5])
    moved = mesh.V @ R.T + t
    # constrain every vertex to its rigidly-moved location
    cons = {int(i): moved[i] for i in range(mesh.n)}
    solver = ARAP(mesh, cons)
    Rs = solver.estimate_rotations(moved)
    E = solver.energy(moved, Rs)
    assert E < 1e-9, f"rigid motion should be free, got E={E}"
    print("ok: rigid motion costs ~0 energy")


def test_energy_monotonic():
    """The alternating minimization must never increase the energy."""
    mesh = shapes.make_bar(nx=41, ny=11)
    left, right = shapes.left_right_indices(mesh, axis=0)
    cons = {int(i): mesh.V[i].copy() for i in left}
    for i in right:
        tt = mesh.V[i].copy(); tt[2] += 2.0; cons[int(i)] = tt
    _, hist = ARAP(mesh, cons).deform(iterations=15, record=True)
    assert all(hist[k + 1] <= hist[k] + 1e-9 for k in range(len(hist) - 1)), hist
    assert hist[-1] < hist[0]
    print(f"ok: energy monotonically decreases ({hist[0]:.3f} -> {hist[-1]:.3f})")


def test_constraints_satisfied():
    """Constrained vertices must end up exactly at their targets."""
    mesh = shapes.make_bar(nx=31, ny=9)
    left, right = shapes.left_right_indices(mesh, axis=0)
    cons = {int(i): mesh.V[i].copy() for i in left}
    for i in right:
        tt = mesh.V[i].copy(); tt[2] += 1.0; cons[int(i)] = tt
    P = ARAP(mesh, cons).deform(iterations=10)
    for i, target in cons.items():
        assert np.allclose(P[i], target, atol=1e-8), (i, P[i], target)
    print("ok: all constraints satisfied exactly")


def test_rotations_are_rotations():
    """Every R_i must be a proper rotation: orthonormal with det = +1."""
    mesh = shapes.make_cylinder(n_along=15, n_around=16)
    left, right = shapes.left_right_indices(mesh, axis=0)
    cons = {int(i): mesh.V[i].copy() for i in left}
    for i in right:
        cons[int(i)] = mesh.V[i] + np.array([0, 0.5, 0.3])
    solver = ARAP(mesh, cons)
    P = solver.deform(iterations=5)
    for R in solver.estimate_rotations(P):
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-8)
        assert abs(np.linalg.det(R) - 1.0) < 1e-8
    print("ok: all R_i are proper rotations (orthonormal, det=+1)")


if __name__ == "__main__":
    test_rigid_motion_is_free()
    test_energy_monotonic()
    test_constraints_satisfied()
    test_rotations_are_rotations()
    print("\nAll tests passed.")
