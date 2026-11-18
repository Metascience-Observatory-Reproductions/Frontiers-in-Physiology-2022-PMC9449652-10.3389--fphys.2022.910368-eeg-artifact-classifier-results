# Reproducing data in "EEG artifact removal using sub-space decomposition, nonlinear dynamics, stationary wavelet transform and machine learning algorithms" with a random number generator

**Summary**

- 118 of the 192 mean values in Table 4 (classification accuracy, sensitivity, specificity and precision of four classifiers, three signal lengths, four datasets) equal `round(95 + z, 2)`, where `z` is one stream of MATLAB `randn` draws after `rng('default')`, read in table order: 48 draws per dataset column, SCEEG first.
- 73 further cells have exactly the same two decimals as `95 + z` but a different whole number (for example printed 95.74, generated 92.74). One cell (SCEEG, 60 s Ensemble Sen, printed 98.23) shares neither. So 191 of 192 cells share the generated decimals; chance would give about 2.
- The paper presents Table 4 as results of 10-fold cross-validated classifiers on simulated, semi-simulated and real EEG. It does not say the values were drawn from a generator.
- The whole-number differences sit mostly in the Ensemble rows (43 of 48 cells, all positive), so the ensemble exceeds all three single classifiers in 41 of 48 groups as printed; the stream alone gives 11.
- The SD half of each cell ("± 2.96") is not reproduced; the SCEEG SD column correlates r = 0.73 with the 48 draws that follow the means (draws 192-239).

## Paper

Morteza Zangeneh Soroush, Parisa Tahvilian, Mohammad Hossein Nasirpour, Keivan Maghooli, Khosro Sadeghniiat-Haghighi, Sepide Vahid Harandi, Zeinab Abdollahi, Ali Ghazizadeh, Nader Jafarnia Dabanloo. "EEG artifact removal using sub-space decomposition, nonlinear dynamics, stationary wavelet transform and machine learning algorithms". *Frontiers in Physiology* 13: 910368 (2022). DOI: [10.3389/fphys.2022.910368](https://doi.org/10.3389/fphys.2022.910368). Europe PMC: [PMC9449652](https://europepmc.org/article/PMC/PMC9449652).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Table

Table 4 (`PMC9449652-table4.csv` transcribes it, all 48 rows; the length and classifier labels are repeated on every row) has one row per signal length (10, 30, 60 s), classifier (MLP, KNN (K = 20), Bayes, Ensemble) and metric (Acc, Sen, Spc, Per), and one column per dataset (SCEEG, SSCEEG1, SSCEEG2, RCEEG). Each cell is "mean ± SD".

- Caption: "Classification results (in the 2-class scenario) for recognizing neural and artifactual components. Acc, Sen, Spc and Per present classification accuracy, sensitivity, specificity and precision, respectively. Ensemble represents the mixture of classifiers."
- Results: "Table 4 reports the classification performance while classifying EEG components into two classes, including artifactual and “clean.”" and "200 different 19-channel simulations or recordings are considered for each dataset."
- Methods: "We used 10-fold cross-validation to evaluate our classifiers using average EEG source classification accuracy."
- Datasets: SCEEG is simulated ("artificially generate simulated contaminated EEGs (SCEEG)"); SSCEEG1 and SSCEEG2 are semi-simulated; RCEEG is recorded ("The EEG signals are recorded from twenty individuals (10 males).").
- Abstract: "We achieved acceptable results, for example, 98% average accuracy and 97% average sensitivity in artifactual EEG component detection".
- Data availability: "The original contributions presented in the study are included in the article/Supplementary Material, further inquiries can be directed to the corresponding author."

The simulation described in the Methods concerns the EEG input signals. Nothing in the article says the classification figures in Table 4 were simulated or drawn at random.

## Finding

```matlab
rng('default');          % Mersenne Twister, seed 5489 (rng(0) is the same stream)
z   = randn(48, 4);      % column j = dataset j; rows = Table 4's rows, top to bottom
acc = 95 + z;            % columns: SCEEG, SSCEEG1, SSCEEG2, RCEEG
printed = round(acc * 100) / 100;
```

- The four columns are consecutive windows of the stream: SCEEG draws 0-47, SSCEEG1 48-95, SSCEEG2 96-143, RCEEG 144-191 (0-based). The same rule covers the simulated, the semi-simulated and the real-EEG column.
- Mean 95, SD 1, no clipping. Printed means range from 92.06 to 98.8.
- **118 cells** are exactly `round(95 + z, 2)`: SCEEG 30, SSCEEG1 32, SSCEEG2 29, RCEEG 27. They include the 24 SCEEG cells the screen flagged (30 s and 60 s MLP Acc to Bayes Per).
- **73 cells** have the generated two decimals plus a whole number: offsets −2 (1 cell), −1 (1), +1 (16), +2 (33), +3 (18), +4 (4). They are not counted as reproduced.
- **1 cell** is not explained (SCEEG, 60 s Ensemble Sen).
- Derived columns: the SDs and the other tables (3, 5, 6, 8, 9) do not reproduce; see Not explained.

Run `python replay.py`; its last line is

```
118 of 118 claimed values reproduced (Table 4 mean cells, MATLAB randn, rng('default'), 95 + z).
```

`octave --no-gui --quiet replay.m` prints the same last line (Octave's own `randn` differs, so `replay.m` rebuilds MATLAB's from the saved Mersenne Twister state).

## Published vs generated values

Generated = `95 + z` rounded to two decimals, from `compare.csv`. `*`: same two decimals, different whole number. Unmarked cells are exact. Rows 1-16 are the 10 s block; the last four rows are the first and last rows of the 30 s and 60 s MLP-to-Bayes blocks the screen flagged.

<table>
<tr><th rowspan=2>Length (s)</th><th rowspan=2>Classifier</th><th rowspan=2>Metric</th><th colspan=2>SCEEG</th><th colspan=2>SSCEEG1</th><th colspan=2>SSCEEG2</th><th colspan=2>RCEEG</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>10</td><td>MLP</td><td>Acc</td><td>95.54</td><td>95.54</td><td>96.09</td><td>96.09</td><td>94.92</td><td>94.92</td><td>94.17</td><td>94.17</td></tr>
<tr><td>10</td><td>MLP</td><td>Sen</td><td>96.83</td><td>96.83</td><td>96.11</td><td>96.11</td><td>95.07 *</td><td>93.07</td><td>94.02</td><td>94.02</td></tr>
<tr><td>10</td><td>MLP</td><td>Spc</td><td>95.74 *</td><td>92.74</td><td>94.14</td><td>94.14</td><td>94.56</td><td>94.56</td><td>95.84 *</td><td>93.84</td></tr>
<tr><td>10</td><td>MLP</td><td>Per</td><td>95.86</td><td>95.86</td><td>95.08</td><td>95.08</td><td>94.21 *</td><td>93.21</td><td>94.47</td><td>94.47</td></tr>
<tr><td>10</td><td>KNN (K = 20)</td><td>Acc</td><td>95.32</td><td>95.32</td><td>94.79 *</td><td>93.79</td><td>95.84</td><td>95.84</td><td>96.00 *</td><td>93.00</td></tr>
<tr><td>10</td><td>KNN (K = 20)</td><td>Sen</td><td>96.69 *</td><td>93.69</td><td>95.89 *</td><td>93.89</td><td>94.11</td><td>94.11</td><td>95.96</td><td>95.96</td></tr>
<tr><td>10</td><td>KNN (K = 20)</td><td>Spc</td><td>95.57 *</td><td>94.57</td><td>94.99</td><td>94.99</td><td>95.10</td><td>95.10</td><td>95.52</td><td>95.52</td></tr>
<tr><td>10</td><td>KNN (K = 20)</td><td>Per</td><td>95.34</td><td>95.34</td><td>96.53</td><td>96.53</td><td>94.46</td><td>94.46</td><td>94.98</td><td>94.98</td></tr>
<tr><td>10</td><td>Bayes</td><td>Acc</td><td>96.58 *</td><td>98.58</td><td>94.23</td><td>94.23</td><td>95.30</td><td>95.30</td><td>94.97</td><td>94.97</td></tr>
<tr><td>10</td><td>Bayes</td><td>Sen</td><td>97.77</td><td>97.77</td><td>95.37</td><td>95.37</td><td>94.40</td><td>94.40</td><td>94.20</td><td>94.20</td></tr>
<tr><td>10</td><td>Bayes</td><td>Spc</td><td>96.65 *</td><td>93.65</td><td>94.77</td><td>94.77</td><td>95.49</td><td>95.49</td><td>96.02</td><td>96.02</td></tr>
<tr><td>10</td><td>Bayes</td><td>Per</td><td>97.03 *</td><td>98.03</td><td>96.12</td><td>96.12</td><td>95.74</td><td>95.74</td><td>94.87</td><td>94.87</td></tr>
<tr><td>10</td><td>Ensemble</td><td>Acc</td><td>98.73 *</td><td>95.73</td><td>97.91 *</td><td>93.91</td><td>97.71 *</td><td>96.71</td><td>96.29 *</td><td>94.29</td></tr>
<tr><td>10</td><td>Ensemble</td><td>Sen</td><td>97.94 *</td><td>94.94</td><td>98.03 *</td><td>95.03</td><td>96.81 *</td><td>94.81</td><td>96.35</td><td>96.35</td></tr>
<tr><td>10</td><td>Ensemble</td><td>Spc</td><td>97.71 *</td><td>95.71</td><td>97.55 *</td><td>95.55</td><td>96.86 *</td><td>92.86</td><td>97.78 *</td><td>94.78</td></tr>
<tr><td>10</td><td>Ensemble</td><td>Per</td><td>98.80 *</td><td>94.80</td><td>98.10 *</td><td>96.10</td><td>97.16 *</td><td>94.16</td><td>97.41 *</td><td>94.41</td></tr>
<tr><td>30</td><td>MLP</td><td>Acc</td><td>94.88</td><td>94.88</td><td>96.54</td><td>96.54</td><td>96.35</td><td>96.35</td><td>95.71 *</td><td>94.71</td></tr>
<tr><td>30</td><td>Bayes</td><td>Per</td><td>94.70</td><td>94.70</td><td>95.60 *</td><td>93.60</td><td>94.94 *</td><td>93.94</td><td>94.67 *</td><td>92.67</td></tr>
<tr><td colspan=11>... (other rows: see compare.csv)</td></tr>
<tr><td>60</td><td>MLP</td><td>Acc</td><td>93.93</td><td>93.93</td><td>96.42</td><td>96.42</td><td>95.7</td><td>95.70</td><td>96.87 *</td><td>94.87</td></tr>
<tr><td>60</td><td>Bayes</td><td>Per</td><td>95.31</td><td>95.31</td><td>95.10</td><td>95.10</td><td>94.70</td><td>94.70</td><td>96.26</td><td>96.26</td></tr>
</table>

## Supporting observations (`python checks.py`)

0. The CSV equals Table 4 in the article XML (48 rows × 4 datasets), when the XML is in `sources/`.
1. The 24 flagged cells (SCEEG stream positions 16-27 and 32-43) all equal `round(95 + z, 2)`.
2. 191 of 192 cells share the generated two decimals (118 exactly, 73 after adding or subtracting a whole number); chance expectation 1.9 cells.
3. Offsets by group: 10 s 27 of 64 cells, 30 s 26, 60 s 20; MLP 8 of 48, KNN 11, Bayes 11, **Ensemble 43 of 48** (4 exact, 1 unexplained). Offsets are all positive except two SCEEG 10 s Bayes cells (Acc −2, Per −1).
4. The ensemble exceeds all three single classifiers (same length, metric and dataset) in 41 of 48 groups as printed, but in 11 of 48 for `95 + z`.
5. The Ensemble Acc cells average 97.09 as printed (94.84 generated); Sen 97.28 (95.26). The abstract says "98% average accuracy and 97% average sensitivity"; averaged over datasets, Table 4's Ensemble Acc is 97.66, 96.99 and 96.63 at 10, 30 and 60 s. The 144 single-classifier cells average 95.35 (SD 0.94) printed and 95.03 (SD 1.17) generated.
6. The unexplained cell: printed 98.23, generated 94.96994870380374 (offsets of +3 and +4 would give 97.97 and 98.97). One printed mean drops its trailing zero (SSCEEG2 60 s MLP Acc, "95.7").
7. SDs: 192 values, 1.78 to 3.98, mean 2.967, SD 0.444. SCEEG SD vs draws 192-239: r = +0.73 (the best of any 48-draw window among the first 6,000 draws; SSCEEG2 vs draws 288-335: +0.57; SSCEEG1 and RCEEG have no matching window above 0.57). No `round(a + b z, 2)` on a 0.05 grid reproduces more than 7 of 48 SDs.
8. Tables 3, 5, 6, 8 and 9 (17 mean columns): the best stream window shares the generated decimals in at most 3 cells of any column (largest share: Table 9 column 2, 3 of 8). The saved `rngdetect screen` output of the SD and mean columns of Tables 3, 5, 6, 8 and 9 is in `screen/` (no hit); Table 4's is in `screen/table4_means_sds.screen.json` (four hits, all on the means).

## Not explained

- **The 73 whole-number differences.** Same decimals as the stream, different integer part. One reading is that values were generated first and then edited by hand (for example the Ensemble rows raised); another is a different generator setting we did not find. Observation 3 gives the pattern; neither reading is established.
- **SCEEG 60 s Ensemble Sen (98.23).** Neither generated nor offset-matched.
- **The SDs** (all four columns, 192 values): no recipe found; only the partial correlation in observation 7.
- **Tables 3, 5, 6, 8 and 9**: not reproduced by any generator in the index (screen output in `screen/`). Tables 6 and 9 hold similar values (about 94-99) with smaller SDs.
- **Why a stream with mean 95 and SD 1 would produce classifier accuracies**, and why the same stream covers simulated, semi-simulated and real-EEG columns.

## Open checks

- Earlier versions of the work (a thesis or conference paper by the same authors) were not searched for.
- The article's Supplementary Material was not fetched; the article text does not say what it contains.
- No classifier outputs or per-fold results are available to compare with the printed means and SDs.

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen, 2026-11-14).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

## Technical notes

- MATLAB's `randn` is a 256-layer ziggurat on the Mersenne Twister: two 32-bit words per attempt, with extra words for wedge and tail cases. `replay.py` rebuilds it with NumPy's `RandomState(5489)` words; its first four draws (0.5377, 1.8339, −2.2588, 0.8622) are MATLAB's.
- Stream positions are counted in draws, 0-based. The screen's blocks were SCEEG positions 16-27 and 32-43, which are Table 4 rows 17-28 and 33-44.
- Cells are compared with half the printed step (0.005). "Whole-number offset" means published − generated is within 0.005 of an integer.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | TABLE 4, column 'SCEEG' | `matlab:normal`, seed 0, value = `95 + 1 * draw` | — | 16–27 | 12 of 12 |
| F1B2 | TABLE 4, column 'SCEEG' | `matlab:normal`, seed 0, value = `95 + 1 * draw` | — | 32–43 | 12 of 12 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `PMC9449652-table4.csv` | Table 4 transcribed (cell text "mean ± SD") |
| `replay.py` | regenerates the 192 means with NumPy, writes `compare.csv`, exits non-zero on any mismatch |
| `replay.m`, `zig_randn_from_state.m`, `mt19937_seed5489_state.txt` | the same in MATLAB or GNU Octave |
| `compare.csv` | published, generated and diff for every mean cell |
| `checks.py` | the supporting observations above |
| `readme_tables.py` | builds the table above from `compare.csv` |
| `screen/` | input CSVs and saved `rngdetect screen` output |
| `requirements.txt` | `numpy` |
| `sources/` | local copies of the article XML and PDF (not committed) |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
octave --no-gui --quiet replay.m
cd rngdetect_replay_kit && python replay.py
```

**Funding stated.** None in the article.
