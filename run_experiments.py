import json, warnings; warnings.filterwarnings("ignore")
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qiskit import transpile
from feature_maps import make_maps, stats, BASIS
from kernels import kernel, alignment, accuracy, rbf_accuracy
from data import load, DATASETS

maps = make_maps()
res = {"depth": {}, "acc": {}, "align": {}}

# A. circuit cost
for n, fm in maps.items():
    res["depth"][n] = {o: stats(fm, [0.7, 1.9], o) for o in (0, 3)}

# B/C. kernels, alignment, accuracy
fig, ax = plt.subplots(len(DATASETS), len(maps), figsize=(2.3*len(maps), 2.3*len(DATASETS)))
for i, d in enumerate(DATASETS):
    X, y = load(d); order = np.argsort(y); Xo, yo = X[order], y[order]
    res["acc"][d] = {"RBF": rbf_accuracy(X, y)}; res["align"][d] = {}
    for j, (n, fm) in enumerate(maps.items()):
        K = kernel(fm, Xo)
        res["acc"][d][n] = accuracy(fm, X, y); res["align"][d][n] = alignment(K, yo)
        ax[i, j].imshow(K, vmin=0, vmax=1, cmap="viridis"); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        if i == 0: ax[i, j].set_title(n, fontsize=8)
        if j == 0: ax[i, j].set_ylabel(d, fontsize=8)
plt.tight_layout(); plt.savefig("figures/kernels.png", dpi=200); plt.close()

# circuit drawings
maps["Z_r1"].decompose().draw("mpl", filename="figures/z_r1.png", scale=0.9)
maps["ZZ_r1_linear"].decompose().draw("mpl", filename="figures/zz_r1.png", scale=0.9)
# depth chart
names = list(maps); w = 0.38; xs = np.arange(len(names))
plt.figure(figsize=(6, 3))
plt.bar(xs-w/2, [res["depth"][n][0]["depth"] for n in names], w, label="as written")
plt.bar(xs+w/2, [res["depth"][n][3]["depth"] for n in names], w, label="optimised")
plt.xticks(xs, names, rotation=30, fontsize=7); plt.ylabel("circuit depth"); plt.legend(); plt.tight_layout()
plt.savefig("figures/depth.png", dpi=200); plt.close()

json.dump(res, open("results.json", "w"), indent=1, default=lambda o: float(o))
print(f"{'dataset':<14}" + "".join(f"{k:>14}" for k in ["RBF", *maps]))
for d in DATASETS:
    print(f"{d:<14}" + "".join(f"{res['acc'][d][k][0]:>8.2f}±{res['acc'][d][k][1]:.2f}" for k in ["RBF", *maps]))
print("\nkernel-target alignment")
for d in DATASETS:
    print(f"{d:<14}" + "".join(f"{res['align'][d][k]:>14.3f}" for k in maps))
