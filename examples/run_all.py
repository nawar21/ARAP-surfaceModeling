"""Run every example and regenerate all figures in docs/figures/."""
import importlib, sys, os, time
sys.path.insert(0, os.path.dirname(__file__))

MODS = [
    "01_bend_bar", "02_convergence", "03_naive_vs_arap",
    "04_edge_length_error", "05_twist", "06_local_minima",
    "07_mesh_refinement", "08_weights",
]

if __name__ == "__main__":
    for name in MODS:
        print(f"[{name}]")
        t = time.time()
        importlib.import_module(name).run()
        print(f"  done in {time.time()-t:.1f}s")
