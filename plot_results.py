# Draws times.png and speed_ratio.png from a results CSV (columns log2_size, gf2x, and optionally
# optimized_avx2 and optimized_avx512; an empty field means not run).
# python3 plot_results.py 2026-12-results_in_place_128GB_4600.csv . "AMD 9800X3D, 128GB DDR5-4600"
import csv, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, outdir = sys.argv[1], sys.argv[2]
machine = sys.argv[3] if len(sys.argv) > 3 else "AMD 9800X3D, 128GB DDR5-4600"
rows = list(csv.DictReader(open(src)))
col = lambda k: [(int(r["log2_size"]), float(r[k])) for r in rows if r.get(k)]
xy = lambda pts: ([p[0] for p in pts], [p[1] for p in pts])
has = lambda k: len(col(k)) > 0
sizes = [int(r["log2_size"]) for r in rows]
g = dict(col("gf2x"))

plt.figure(figsize=(10, 7))
plt.semilogy(*xy(col("gf2x")), ":x", color="#004488", lw=3, ms=8, label="gf2x time (avg)")
if has("optimized_avx2"):
    plt.semilogy(*xy(col("optimized_avx2")), "-.x", color="#ee9933", lw=2, ms=6, label="Mateer-Gao time, optimized, AVX2 (in-place)")
plt.semilogy(*xy(col("optimized_avx512")), "-x", color="#ff3300", lw=3, ms=8, label="Mateer-Gao time, optimized, AVX-512 (in-place)")
plt.title(f"gf2x vs Mateer-Gao execution times\n({machine})", fontsize=20)
plt.xlabel("log2 of output polynomial degree", fontsize=18)
plt.ylabel("Runtime in seconds, log scale", fontsize=18)
plt.xlim(min(sizes), max(sizes)); plt.grid(True); plt.legend(loc="lower right", fontsize=13)
plt.tight_layout(); plt.savefig(f"{outdir}/times.png", dpi=150); plt.close()

ratio = lambda k: [(s, g[s] / t) for s, t in col(k) if s in g]
plt.figure(figsize=(10, 6.7))
plt.semilogy(*xy(ratio("optimized_avx512")), ":x", color="#ff3300", lw=3, ms=8, label="optimized, AVX-512")
if has("optimized_avx2"):
    plt.semilogy(*xy(ratio("optimized_avx2")), "-.x", color="#ee9933", lw=2, ms=6, label="optimized, AVX2")
plt.axhline(1, color="black", lw=1)
plt.yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"]); plt.ylim(0.45, 13)
plt.title(f"Mateer-Gao over gf2x speed ratio\n({machine})", fontsize=18)
plt.xlabel("log2 of output polynomial degree", fontsize=18)
plt.ylabel("speed ratio (gf2x time / Mateer-Gao time), log scale", fontsize=15)
plt.xlim(min(sizes), max(g)); plt.grid(True); plt.legend(loc="lower right", fontsize=15)
plt.tight_layout(); plt.savefig(f"{outdir}/speed_ratio.png", dpi=150); plt.close()
print("ok")
