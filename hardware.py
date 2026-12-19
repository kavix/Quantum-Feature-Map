"""Compute-uncompute kernel circuits for SpinQ + a noisy-simulator preview.
K(x1,x2) = P(|00>) after  U(x1) then U(x2)^dagger."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, json
from qiskit import QuantumCircuit, transpile, qasm2
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from feature_maps import make_maps, BASIS
from kernels import kernel
from data import load

SHOTS = 1024
def kernel_circuit(fm, x1, x2):
    qc = QuantumCircuit(2, 2)
    qc.compose(fm.assign_parameters(x1), inplace=True)
    qc.compose(fm.assign_parameters(x2).inverse(), inplace=True)
    qc.measure([0, 1], [0, 1])
    return transpile(qc, basis_gates=BASIS, optimization_level=0)

def noise_model(p1=0.002, p2=0.03):  # rough guess; replace with SpinQ's published fidelities
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["rx", "ry", "rz"])
    nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    return nm

if __name__ == "__main__":
    X, y = load("iris"); maps = make_maps()
    # 4 pairs: identical, same class, same class (far), different class
    i0 = 0; same = [i for i in range(len(y)) if y[i] == y[i0]][1:3]; diff = [i for i in range(len(y)) if y[i] != y[i0]][0]
    pairs = [(i0, i0), (i0, same[0]), (i0, same[1]), (i0, diff)]
    sim = AerSimulator(noise_model=noise_model())
    out = []
    for mname in ["Z_r1", "ZZ_r1_linear", "ZZ_r2_linear"]:
        fm = maps[mname]
        for k, (a, b) in enumerate(pairs):
            qc = kernel_circuit(fm, X[a], X[b])
            tag = f"{mname}_pair{k}"
            qasm2.dump(qc, open(f"qasm/{tag}.qasm", "w"))
            ideal = float(kernel(fm, X[[a]], X[[b]])[0, 0])
            cnt = sim.run(qc, shots=SHOTS).result().get_counts()
            noisy = cnt.get("00", 0) / SHOTS
            out.append(dict(map=mname, pair=k, depth=qc.depth(), cx=qc.count_ops().get("cx", 0),
                            ideal=round(ideal, 3), noisy_sim=round(noisy, 3), err=round(abs(ideal-noisy), 3)))
    json.dump(out, open("hardware_preview.json", "w"), indent=1)
    print(f"{'map':<14}{'pair':>5}{'depth':>6}{'cx':>4}{'ideal':>8}{'noisy':>8}{'|err|':>7}")
    for r in out: print(f"{r['map']:<14}{r['pair']:>5}{r['depth']:>6}{r['cx']:>4}{r['ideal']:>8}{r['noisy_sim']:>8}{r['err']:>7}")
