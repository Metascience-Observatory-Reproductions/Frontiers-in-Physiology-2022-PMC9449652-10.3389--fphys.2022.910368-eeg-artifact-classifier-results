"""Consistency checks for Table 4 (Zangeneh Soroush et al., Front. Physiol. 13:910368, 2022).
Run: python checks.py.  Uses replay.py's MATLAB randn rebuild (NumPy only); numbered as in README.md."""
import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

import replay as rp

HERE = Path(__file__).resolve().parent
DS = rp.DATASETS
rows = rp.read_table()
z = rp.matlab_randn(6000)                     # seed 5489 = rng('default')
Z = z[:192].reshape(4, 48)
MEAN = np.array([[float(r[d][0]) for d in DS] for r in rows])          # 48 x 4
SD = np.array([[float(r[d][1]) for d in DS] for r in rows])
GEN = 95 + Z.T                                                        # 48 x 4
DIFF = MEAN - GEN
EXACT = np.abs(DIFF) <= rp.HALF_STEP
WHOLE = ~EXACT & (np.abs(DIFF - np.round(DIFF)) <= rp.HALF_STEP)
OTHER = ~EXACT & ~WHOLE
K = np.where(WHOLE, np.round(DIFF), 0).astype(int)                    # whole-number offset per cell
length = np.array([int(r["Length (s)"]) for r in rows])
clf = np.array([r["Classifier"] for r in rows])
metric = np.array([r["Metric"] for r in rows])


def label(i):
    return f"{rows[i]['Length (s)']} s {rows[i]['Classifier']} {rows[i]['Metric']}"


print("0. Transcription")
xml = HERE / "sources" / "10.3389--fphys.2022.910368.xml"
if xml.exists():
    t = ET.parse(xml)
    tw = [x for x in t.iter("table-wrap") if "".join(x.find("label").itertext()).strip() == "TABLE 4"][0]
    cells, L, C = [], None, None
    for tr in list(tw.iter("tr"))[1:]:
        c = [" ".join("".join(x.itertext()).split()) for x in tr]
        if len(c) == 7:
            L, C, c = c[0], c[1], c[2:]
        elif len(c) == 6:
            C, c = c[0], c[1:]
        cells.append((L, C, c[0], [re.sub(r"\s+", " ", v) for v in c[1:]]))
    ok = all(a[:3] == (b["Length (s)"], b["Classifier"], b["Metric"]) and a[3] == [f"{b[d][0]} ± {b[d][1]}" for d in DS]
             for a, b in zip(cells, rows)) and len(cells) == len(rows) == 48
    print(f"   CSV equals Table 4 in the article XML (48 rows x 4 datasets): {ok}")
else:
    print("   sources/ has no article XML; skipped")

print("\n1. The 24 cells flagged by the screen (SCEEG, stream positions 16-27 and 32-43)")
flag = list(range(16, 28)) + list(range(32, 44))
print(f"   all 24 equal round(95 + z, 2): {bool(EXACT[flag, 0].all())}; they are 30 s MLP Acc ... 30 s Bayes Per and 60 s MLP Acc ... 60 s Bayes Per")

print("\n2. Every mean cell against 95 + z (z = MATLAB randn, rng('default'), column j = draws 48j .. 48j+47)")
for j, d in enumerate(DS):
    print(f"   {d}: exact {EXACT[:, j].sum()}, whole-number offset {WHOLE[:, j].sum()}, other {OTHER[:, j].sum()} of 48")
n_match = int((EXACT | WHOLE).sum())
p = 0.01                                       # chance a random 2-decimal value shares the generated decimals
logp = sum(math.lgamma(193) - math.lgamma(k + 1) - math.lgamma(193 - k) + k * math.log(p) + (192 - k) * math.log(1 - p)
           for k in range(n_match, 193)) / math.log(10)
print(f"   {n_match} of 192 cells share the generated two decimals (118 exactly, 73 after adding or subtracting a whole number);"
      f" chance expectation 1.9 cells, log10 P(>= {n_match}) = {logp:.0f}")

print("\n3. Which cells differ by a whole number")
for L in (10, 30, 60):
    m = length == L
    print(f"   {L:>2} s: exact {EXACT[m].sum():>2}, whole-number offset {WHOLE[m].sum():>2}, other {OTHER[m].sum()} of {m.sum() * 4}")
for c in ("MLP", "KNN (K = 20)", "Bayes", "Ensemble"):
    m = clf == c
    print(f"   {c:<13}: exact {EXACT[m].sum():>2}, whole-number offset {WHOLE[m].sum():>2}, other {OTHER[m].sum()} of {m.sum() * 4}")
print("   offsets (published - generated, whole numbers):", dict(sorted(Counter(K[WHOLE].tolist()).items())))
neg = [(DS[j], label(i), int(K[i, j])) for i in range(48) for j in range(4) if WHOLE[i, j] and K[i, j] < 0]
print("   negative offsets:", neg)
ens = clf == "Ensemble"
print(f"   Ensemble rows: {int((WHOLE & ens[:, None]).sum())} of 48 cells carry a positive offset ({int((EXACT & ens[:, None]).sum())} exact, "
      f"{int((OTHER & ens[:, None]).sum())} other); the three single classifiers: {int((WHOLE & ~ens[:, None]).sum())} of 144 carry an offset")

print("   Ensemble cells that are exact:", [(DS[j], label(i)) for i in np.where(ens)[0] for j in range(4) if EXACT[i, j]])
print("\n4. Ensemble versus the best single classifier (same length, metric, dataset)")
gen_better = pub_better = 0
for L in (10, 30, 60):
    for m in ("Acc", "Sen", "Spc", "Per"):
        e = np.where((length == L) & ens & (metric == m))[0][0]
        s = np.where((length == L) & ~ens & (metric == m))[0]
        gen_better += int((GEN[e] > GEN[s].max(0)).sum())
        pub_better += int((MEAN[e] > MEAN[s].max(0)).sum())
print(f"   ensemble above all three single classifiers in 48 groups: generated {gen_better}, published {pub_better}")

print("\n5. Paper's own summaries")
for m in ("Acc", "Sen", "Spc", "Per"):
    sel = ens & (metric == m)
    print(f"   Ensemble {m}: mean of the 12 published means = {MEAN[sel].mean():.2f}; generated 95 + z = {GEN[sel].mean():.2f}")
print(f"   Abstract: \"98% average accuracy and 97% average sensitivity in artifactual EEG component detection\"; "
      f"Table 4 Ensemble Acc 10/30/60 s averaged over datasets: {[round(float(MEAN[ens & (metric == 'Acc') & (length == L)].mean()), 2) for L in (10, 30, 60)]}")
print(f"   all 192 published means: min {MEAN.min()}, max {MEAN.max()}; single-classifier cells (144): mean {MEAN[~ens].mean():.2f}, "
      f"SD {MEAN[~ens].std(ddof=1):.2f}; generated 95 + z over the same cells: mean {GEN[~ens].mean():.2f}, SD {GEN[~ens].std(ddof=1):.2f}")

print("\n6. Cell that does not reproduce")
for i, j in zip(*np.where(OTHER)):
    g = GEN[i, j]
    print(f"   {DS[j]} {label(i)}: printed {MEAN[i, j]}, generated {g!r} (round {round(g, 2)}); printed minus generated = {DIFF[i, j]:.4f}")
print("   printed value with trailing zero dropped:",
      [(DS[j], label(i), rows[i][DS[j]][0]) for i in range(48) for j in range(4) if len(rows[i][DS[j]][0].split('.')[1]) == 1])

print("\n7. The SD half of each cell (the number after the plus-minus sign)")
print(f"   192 SDs: min {SD.min()}, max {SD.max()}, mean {SD.mean():.3f}, SD {SD.std(ddof=1):.3f}")
for j, d in enumerate(DS):
    zz = Z[j]
    r_here = np.corrcoef(zz, SD[:, j])[0, 1]
    print(f"   {d} SD vs the same draws z[{48 * j}:{48 * j + 48}]: r = {r_here:+.2f}; vs the following draws z[{192 + 48 * j}:{240 + 48 * j}]: "
          f"r = {np.corrcoef(z[192 + 48 * j:240 + 48 * j], SD[:, j])[0, 1]:+.2f}")


def window_scan(v, lo, hi):
    best = (0, -1)
    for st in range(lo, hi - len(v)):
        r = abs(np.corrcoef(z[st:st + len(v)], v)[0, 1])
        best = max(best, (r, st))
    return best


print("   best correlation of each SD column with any 48-draw window of the first 6,000 draws:")
for j, d in enumerate(DS):
    r, st = window_scan(SD[:, j], 0, 6000)
    print(f"     {d}: |r| = {r:.2f} at draws {st}-{st + 47}")
# no round (a, b) reproduces the SDs: exact matches at 2 decimals, best over a grid of a, b and every window start
best = (0, None)
for j in range(4):
    for st in (192 + 48 * j,):
        for a in np.arange(2.0, 4.01, 0.05):
            for b in np.arange(0.05, 1.5, 0.05):
                n = int((np.abs(np.round(a + b * z[st:st + 48], 2) - SD[:, j]) < 0.006).sum())
                best = max(best, (n, (DS[j], st, round(float(a), 2), round(float(b), 2))), key=lambda x: x[0])
print(f"   most SD cells equal to round(a + b*z, 2) for a, b on a 0.05 grid over draws 192+48j: {best[0]} of 48 {best[1]} (not a reproduction)")

print("\n8. Same scan for the mean columns of Tables 3, 5, 6, 8 and 9 (cells sharing the generated decimals; chance is about 1 in 100 per cell)")
tabs = {}
tree = ET.parse(xml) if xml.exists() else None
if tree is not None:
    for tw in tree.iter("table-wrap"):
        lab = "".join(tw.find("label").itertext()).strip()
        if lab in ("TABLE 3", "TABLE 5", "TABLE 6", "TABLE 8", "TABLE 9"):
            rr = [[" ".join("".join(c.itertext()).split()) for c in tr] for tr in tw.iter("tr")][1:]
            cells = [[x for x in r if "±" in x] for r in rr]
            for j in range(max(len(c) for c in cells)):
                tabs[f"{lab} col {j + 1}"] = [float(c[j].split("±")[0].replace(",", "")) for c in cells if j < len(c)]
    worst = []
    for name, v in tabs.items():
        v = np.array(v)
        best = (0, -1)
        for st in range(0, 6000 - len(v)):
            g = np.round(z[st:st + len(v)], 2)
            n = int((np.round((v - g) * 100).astype(int) % 100 == 0).sum())
            best = max(best, (n, st))
        worst.append((best[0] / len(v), name, len(v), best))
    worst.sort(reverse=True)
    print(f"   {len(tabs)} columns scanned; highest share of cells sharing the generated decimals in any window: "
          + "; ".join(f"{n} {b[0]} of {k}" for _, n, k, b in worst[:4]))
else:
    print("   skipped (needs sources/ XML)")
