# As-Rigid-As-Possible Surface Modeling — a readable reference implementation

A small, from-scratch Python implementation of

> **As-Rigid-As-Possible Surface Modeling** — Olga Sorkine & Marc Alexa, *Eurographics Symposium on Geometry Processing (SGP) 2007.*
> [paper PDF](https://igl.ethz.ch/projects/ARAP/arap_web.pdf)

The goal of this repo is **understanding**, not performance. The whole method is ~250 lines of NumPy/SciPy, every figure below is produced by a script in `examples/`, and the README walks through the math, the algorithm, and — importantly — **when it works and when it doesn't.**

![bend a bar](docs/figures/01_bend_bar.png)

*The headline result: anchor one end (green), grab the other (orange), and just **translate** it. You never tell the method to rotate anything — it figures out the local rotations on its own, so the bar bends like a physical beam instead of shearing.*

---

## TL;DR for a coder

ARAP deforms a triangle mesh by minimizing one energy:

$$E(S') = \sum_{i} \sum_{j \in N(i)} w_{ij} \,\bigl\lVert (p'_i - p'_j) - R_i (p_i - p_j) \bigr\rVert^2$$

- $p_i$ = rest vertex positions, $p'_i$ = deformed positions (what we solve for).
- $N(i)$ = the one-ring neighbours of vertex $i$ (its "cell").
- $R_i$ = a **rotation** matrix per vertex (the "as-rigid-as-possible" part).
- $w_{ij}$ = cotangent edge weights (make the result independent of the triangulation).

It has **two kinds of unknowns** ($p'$ and $R_i$), so it minimizes by **alternating**:

1. **Local step** — freeze positions, solve each $R_i$ independently with a tiny $3\times3$ SVD.
2. **Global step** — freeze rotations, solve one sparse linear system $L p' = b$ for all positions.

Repeat until the energy stops dropping. The energy can **never increase**, so it always converges. The matrix $L$ never changes, so you factor it **once** and every iteration is a cheap back-substitution. That combination — guaranteed convergence + one fixed factorization + a 3×3 SVD per vertex — is the whole reason the paper is famous: it's easy to implement and it just works.

---

## The idea in one paragraph

Shape is what stays the same when you only rotate/translate an object. So "preserve shape locally" = "make each little patch of surface transform as close to a pure rotation as possible." ARAP covers the surface with overlapping cells (one per vertex, spanning its one-ring), and for each cell it asks: *what single rotation $R_i$ best explains how this cell moved?* Whatever the cell's motion can't be explained by that rotation is the penalty. Sum that penalty over all cells and you get the energy above. Minimizing it spreads the unavoidable stretching out smoothly while keeping everything as rigid as the constraints allow.

---

## The math, mapped to the code

### Local step — best-fit rotation (`arap/deform.py: estimate_rotations`)

For a fixed set of deformed positions, each $R_i$ is independent. Writing the rest edge $e_{ij} = p_i - p_j$ and the deformed edge $e'_{ij} = p'_i - p'_j$, the best rotation maximizes $\mathrm{Tr}(R_i S_i)$ where

$$S_i = \sum_{j \in N(i)} w_{ij}\, e_{ij}\, e'^{\,T}_{ij} \quad (3\times3 \text{ covariance}).$$

Take the SVD $S_i = U \Sigma V^T$ and set

$$R_i = V U^T,$$

flipping the sign of the column of $U$ tied to the smallest singular value if $\det(R_i) < 0$ (otherwise you'd get a reflection, not a rotation). This is the classic [orthogonal Procrustes / Kabsch](https://en.wikipedia.org/wiki/Kabsch_algorithm) solution.

```python
S = e.T @ (w[:, None] * ep)        # 3x3 covariance  (eq. 5)
U, _, Vt = np.linalg.svd(S)
Ri = Vt.T @ U.T                    # R = V Uᵀ        (eq. 6)
if np.linalg.det(Ri) < 0:          # forbid reflections
    U[:, -1] *= -1
    Ri = Vt.T @ U.T
```

### Global step — sparse linear solve (`arap/deform.py: solve_positions`)

Freeze the rotations and set $\partial E / \partial p'_i = 0$. Using $w_{ij} = w_{ji}$ this gives, per vertex,

$$\sum_{j \in N(i)} w_{ij}\,(p'_i - p'_j) = \sum_{j \in N(i)} \frac{w_{ij}}{2}\,(R_i + R_j)(p_i - p_j).$$

The left-hand side is exactly the **cotangent Laplacian** applied to $p'$, so the whole thing is

$$L\,p' = b.$$

$L$ is symmetric positive (semi-)definite and **constant**, so we factor it once (sparse Cholesky / LU) and reuse it. Handle/anchor constraints $p'_k = c_k$ are folded in by moving the known columns to the right-hand side and solving only for the free vertices.

### Cotangent weights (`arap/cotangent.py`)

$$w_{ij} = \tfrac{1}{2}\left(\cot\alpha_{ij} + \cot\beta_{ij}\right)$$

where $\alpha_{ij}, \beta_{ij}$ are the two angles opposite edge $(i,j)$. These cancel out the bias from how the surface happens to be triangulated (see the weighting figure below).

### The full loop (`arap/deform.py: deform`)

```
precompute cotangent weights  ->  assemble L  ->  factor L_ff once
p' = initial guess (constraints applied)
repeat:
    R_i  = estimate_rotations(p')      # local  : N tiny SVDs
    p'   = solve_positions(R_i)        # global : 3 back-substitutions
until energy converges
```

---

## Repo layout

```
arap/
  mesh.py        # tiny triangle-mesh container + OBJ load/save
  cotangent.py   # cotangent edge weights and the Laplacian L
  deform.py      # the ARAP solver: local step, global step, energy, loop
  shapes.py      # procedural meshes (bar, bumpy bar, cylinder) — no assets needed
examples/
  01_bend_bar.py          08_weights.py
  02_convergence.py       run_all.py        # regenerate every figure
  ...                     _viz.py           # matplotlib 3D helpers
docs/figures/    # all images below, regenerated by examples/run_all.py
tests/           # a couple of sanity checks
```

## Install & run

```bash
pip install -r requirements.txt          # numpy, scipy, matplotlib
python examples/run_all.py               # regenerates docs/figures/*.png
python examples/01_bend_bar.py           # or run any single demo
```

Minimal API:

```python
from arap import Mesh, ARAP, shapes

mesh = shapes.make_bar(length=4, width=1, nx=41, ny=11)
left, right = shapes.left_right_indices(mesh, axis=0)

constraints = {int(i): mesh.V[i].copy() for i in left}   # anchor the left end
for i in right:                                          # translate the right end up
    target = mesh.V[i].copy(); target[2] += 1.5
    constraints[int(i)] = target

solver = ARAP(mesh, constraints)
deformed_V = solver.deform(iterations=10)
mesh.copy_with(deformed_V).save_obj("bent.obj")          # open in MeshLab/Blender
```

---

## When it works ✅

**Bending and twisting with only a translated/rotated handle.** The local step recovers rotations automatically, so details ride along rigidly.

![twist](docs/figures/05_twist.png)

**It converges — always, and fast for small edits.** Each local+global step provably cannot increase the energy. Small edits snap to a minimum in 2–3 iterations (great for interactive dragging); bigger edits take more iterations and settle at a higher residual energy (the constraints force some unavoidable stretch).

![convergence](docs/figures/02_convergence.png)

**Near-isometric edits preserve edge lengths.** When the constraints *allow* a near-rigid answer, edge lengths barely change — this reproduces Table 1 of the paper. (The two red bars below are the failure case; see the next section.)

![edge length error](docs/figures/04_edge_length_error.png)

**The local rotations are the whole point.** The global step run *once* with every $R_i = I$ is exactly "naive Laplacian editing" (and is ARAP's default initial guess). Without rotations it shears and stretches the geometry to reach a translated handle. The ARAP iterations fix this:

![naive vs arap](docs/figures/03_naive_vs_arap.png)

**Cotangent weights make it mesh-independent.** With uniform weights $w_{ij}=1$ the triangulation bleaks into the result; cotangent weights cancel that bias (paper Fig. 2). The effect is subtle on near-regular grids and pronounced on irregular/badly-shaped triangles.

![weights](docs/figures/08_weights.png)

---

## When it doesn't ⚠️

**1. It cannot escape geometry — forced stretching stays stretched.** ARAP penalizes non-rigid motion, but if your constraints *require* the surface to stretch (pin one end, drag the other straight out; or scale a handle outward), the surface must stretch and the edge-length error stays high (the red bars above). ARAP is about *as-rigid-as-possible*, not *rigid* — it can't preserve a shape the constraints forbid.

**2. The energy is non-convex → the result depends on the initial guess.** For large one-shot edits the solver can settle into a different local minimum than the one you intended. Below, the *same* fold constraint reached two ways (a single solve vs. 24 small warm-started steps) gives two different shapes at *similar* energy. Lesson: a low energy does **not** mean "the shape you wanted," and big scripted edits are path-dependent. This is exactly why interactive tools feed ARAP small continuous edits (the "previous frame" warm start the paper recommends).

![local minima](docs/figures/06_local_minima.png)

**3. Cost grows with mesh resolution.** Each iteration touches every vertex (a 3×3 SVD each) and solves a system that grows with the mesh; the anchored Laplacian's condition number also grows (paper, Section 5). So denser meshes cost more per iteration. This is why production systems run ARAP on a coarse cage / multiresolution proxy and let it drive the dense surface.

![mesh refinement](docs/figures/07_mesh_refinement.png)

> **Honesty note about figure 7:** the paper ties *iteration count* to the Laplacian's condition number, which matters when you solve the global step with an **iterative** linear solver. This reference code uses a **direct** sparse solve, so each global step is exact and the iteration count here stays roughly constant (~17–19) across these sizes — the cost that grows is *per iteration*. The condition-number plot is shown because it's the quantity the paper points at; the time-per-iteration plot is what actually bites in this implementation. Both push you toward a coarse proxy on large meshes.

**4. It models the surface, not the volume.** Nothing stops the surface from self-intersecting or losing volume under extreme bends — ARAP has no volume or collision term. The paper notes the energy extends trivially to volumetric (tetrahedral) cells if volume preservation matters; this repo implements the surface version only.

**5. Plain ARAP isn't real-time on big meshes.** The paper reports interactive rates only for regions up to ~10K vertices with 2–3 iterations per frame, on top of multiresolution. This pure-Python reference is for learning, not interaction.

---

## How this maps to the paper

| Paper | Here |
|---|---|
| Eq. (3) per-cell rigidity energy | `ARAP.estimate_rotations` (the per-cell fit) |
| Eq. (5)–(6) covariance + SVD → $R_i = V U^T$ | `estimate_rotations` |
| Eq. (7) total ARAP energy | `ARAP.energy` |
| Eq. (8)–(9) $Lp' = b$ global solve | `ARAP.solve_positions` |
| Section 2.2 cotangent weights | `arap/cotangent.py` |
| Section 3 alternating minimization | `ARAP.deform` |
| Section 4 "initial guess" / previous-frame | example 06 (incremental warm start) |
| Section 4 Table 1 edge-length error | example 04 (`relative_rms_edge_error`) |
| Fig. 2 weighting bias | example 08 |
| Fig. 3 naive-Laplacian start + iterations | example 03 |
| Fig. 6 twist | example 05 |
| Section 5 condition number vs mesh size | example 07 |

## Extending it

- **Volumetric ARAP:** the rigidity is measured purely from edges, so swapping the one-ring neighbour structure for the edges of a tetrahedral grid gives volume-preserving deformation with no change to the energy (paper, Conclusions).
- **Faster:** warm-start the per-vertex SVD from the previous frame; run on a coarse proxy; or swap the direct solve for a preconditioned iterative solver.

## References

- O. Sorkine, M. Alexa. *As-Rigid-As-Possible Surface Modeling.* SGP 2007. [PDF](https://igl.ethz.ch/projects/ARAP/arap_web.pdf)
- B. Horn. *Closed-form solution of absolute orientation using unit quaternions.* (the shape-matching / Procrustes step)
- M. Botsch, O. Sorkine. *On Linear Variational Surface Deformation Methods.* IEEE TVCG 2008. (context: linear vs non-linear methods)

## License

MIT — see [LICENSE](LICENSE). This is an independent educational reimplementation; all credit for the method goes to the original authors.
