"""Regenerate the mean values of Table 4 of Zangeneh Soroush et al., "EEG artifact removal using
sub-space decomposition, nonlinear dynamics, stationary wavelet transform and machine learning
algorithms", Front. Physiol. 13:910368 (2022), https://doi.org/10.3389/fphys.2022.910368
from MATLAB's default random stream (NumPy only; no other package is needed).

    rng('default'); z = randn(48, 4); acc = 95 + z;

Column j of z (0-based) is the stream window 48*j .. 48*j + 47; its 48 rows are Table 4's rows from
top to bottom ("10 s MLP Acc" ... "60 s Ensemble Per"); the four columns are SCEEG, SSCEEG1,
SSCEEG2 and RCEEG.  A cell is *reproduced* when the printed mean equals round(95 + z, 2).

Writes compare.csv (published, generated, diff for every mean cell) and exits non-zero unless
every cell that is reported as reproduced equals the published value and the counts below hold.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "PMC9449652-table4.csv"
DATASETS = ["SCEEG", "SSCEEG1", "SSCEEG2", "RCEEG"]
N_ROWS = 48
HALF_STEP = 0.005 + 1e-9          # means are printed to two decimals
MU = 95.0                          # draw map: value = 95 + 1 * z
# counts the script must find (so a changed table or stream cannot pass unnoticed)
EXPECT_EXACT = {"SCEEG": 30, "SSCEEG1": 32, "SSCEEG2": 29, "RCEEG": 27}
EXPECT_WHOLE = {"SCEEG": 17, "SSCEEG1": 16, "SSCEEG2": 19, "RCEEG": 21}
EXPECT_OTHER = {"SCEEG": 1, "SSCEEG1": 0, "SSCEEG2": 0, "RCEEG": 0}

# ---------------------------------------------------------------- MATLAB randn (ziggurat on MT19937)
R_TAIL = 3.6541528853610088        # start of the tail (Marsaglia & Tsang, 256 layers)


def _ziggurat_tables():
    M = 2.0 ** 52
    v = R_TAIL * math.exp(-R_TAIL ** 2 / 2) + math.sqrt(math.pi / 2) * math.erfc(R_TAIL / math.sqrt(2))
    w, k, f = [0.0] * 256, [0.0] * 256, [0.0] * 256
    x1 = R_TAIL
    w[255], f[255] = x1 / M, math.exp(-0.5 * x1 * x1)
    k[0], w[0], f[0] = int(x1 * f[255] / v * M), v / f[255] / M, 1.0
    for i in range(254, 0, -1):
        x = math.sqrt(-2 * math.log(v / x1 + f[i + 1]))
        k[i + 1], w[i], f[i] = int(x / x1 * M), x / M, math.exp(-0.5 * x * x)
        x1 = x
    k[1] = 0.0
    return w, k, f


def matlab_randn(n, seed=5489):
    """n draws of MATLAB's randn after rng('default') (Mersenne Twister, seed 5489).  Per draw: two
    32-bit words a, b; layer = (b >> 24) + 1 mod 256; mantissa = ((a >> 3) << 24 | b & 0xFFFFFF)
    - 2**52; accepted when below the layer's bound, else a wedge test with one 53-bit uniform (two
    words) or, in the base layer, the tail algorithm (two uniforms per try)."""
    w, k, f = _ziggurat_tables()
    words = np.random.RandomState(seed).randint(0, 2 ** 32, size=int(n * 2.4) + 400, dtype=np.uint32)
    words = [int(x) for x in words]
    pos = 0

    def nxt():
        nonlocal pos
        pos += 1
        return words[pos - 1]

    def u53():
        a, b = nxt() >> 5, nxt() >> 6
        return (a * 67108864.0 + b) / 9007199254740992.0

    out = np.empty(n)
    for j in range(n):
        while True:
            a, b = nxt(), nxt()
            layer = ((b >> 24) + 1) & 255
            q = (((a >> 3) << 24) | (b & 0xFFFFFF)) - 2 ** 52
            x = q * w[layer]
            if abs(q) < k[layer]:
                break
            if layer == 0:                                   # tail
                while True:
                    xx, yy = -math.log(u53()) / R_TAIL, -math.log(u53())
                    if yy + yy >= xx * xx:
                        break
                x = (R_TAIL + xx) if q > 0 else -(R_TAIL + xx)
                break
            if f[layer] + u53() * (f[layer - 1] - f[layer]) < math.exp(-0.5 * x * x):
                break
        out[j] = x
    return out


def read_table():
    """Table 4 as printed: list of dicts with the three label columns and (mean, sd) text per dataset."""
    rows = []
    with open(DATA, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for d in DATASETS:
                mean, sd = (s.strip() for s in r[d].split("±"))
                r[d] = (mean, sd)
            rows.append(r)
    return rows


def sci(d):
    return "0" if d == 0 else f"{d:.2e}"


def main():
    rows = read_table()
    assert len(rows) == N_ROWS
    z = matlab_randn(N_ROWS * len(DATASETS)).reshape(len(DATASETS), N_ROWS)   # z[j] = column j
    print("first draws:", " ".join(f"{x:.4f}" for x in z[0, :4]), " (MATLAB: 0.5377 1.8339 -2.2588 0.8622)")
    out = []
    tally = {d: {"exact": 0, "whole": 0, "other": 0} for d in DATASETS}
    bad = 0
    for i, r in enumerate(rows):
        rec = {"row": i + 1, "Length (s)": r["Length (s)"], "Classifier": r["Classifier"], "Metric": r["Metric"]}
        for j, d in enumerate(DATASETS):
            pub = float(r[d][0])
            gen = MU + 1.0 * float(z[j, i])
            diff = pub - gen
            if abs(diff) <= HALF_STEP:
                tally[d]["exact"] += 1
            elif abs(diff - round(diff)) <= HALF_STEP:
                tally[d]["whole"] += 1          # same two decimals, whole number added or removed
            else:
                tally[d]["other"] += 1
            rec[f"{d}_published"] = r[d][0]
            rec[f"{d}_generated"] = repr(gen)
            rec[f"{d}_diff"] = sci(diff)
        out.append(rec)
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)

    n_ok = n_claimed = 0
    for d in DATASETS:
        t = tally[d]
        n_ok += t["exact"]
        n_claimed += EXPECT_EXACT[d]
        print(f"{d}: {t['exact']} of {N_ROWS} mean cells equal round(95 + z, 2); {t['whole']} more have the same "
              f"two decimals but differ by a whole number (not counted); {t['other']} not explained")
        if (t["exact"], t["whole"], t["other"]) != (EXPECT_EXACT[d], EXPECT_WHOLE[d], EXPECT_OTHER[d]):
            print(f"  UNEXPECTED counts for {d}: {t}")
            bad += 1
    print(f"\n{n_ok} of {n_claimed} claimed values reproduced (Table 4 mean cells, MATLAB randn, rng('default'), 95 + z).")
    sys.exit(1 if bad or n_ok != n_claimed else 0)


if __name__ == "__main__":
    main()
