"""Build Z / ZZ feature maps (2 qubits) and measure their cost."""
import warnings; warnings.filterwarnings("ignore")
from qiskit import transpile
from qiskit.circuit.library import ZFeatureMap, ZZFeatureMap

BASIS = ["rx", "ry", "rz", "cx"]  # assumed SpinQ-friendly set; verify on your device

def make_maps(n=2, reps_list=(1, 2, 3)):
    maps = {}
    for r in reps_list:
        maps[f"Z_r{r}"] = ZFeatureMap(n, reps=r)
        maps[f"ZZ_r{r}_linear"] = ZZFeatureMap(n, reps=r, entanglement="linear")
    return maps

def stats(qc, bound=None, opt=0):
    """Depth / gate counts after decomposing to the basis gate set."""
    qc = qc if bound is None else qc.assign_parameters(bound)
    t = transpile(qc, basis_gates=BASIS, optimization_level=opt)
    ops = t.count_ops()
    return dict(depth=t.depth(), size=t.size(),
                cx=ops.get("cx", 0), total_1q=t.size() - ops.get("cx", 0))

if __name__ == "__main__":
    print(f"{'map':<16}{'opt':>4}{'depth':>6}{'gates':>7}{'CX':>4}{'1q':>5}")
    for name, fm in make_maps().items():
        for opt in (0, 3):
            s = stats(fm, [0.7, 1.9], opt)
            print(f"{name:<16}{opt:>4}{s['depth']:>6}{s['size']:>7}{s['cx']:>4}{s['total_1q']:>5}")
