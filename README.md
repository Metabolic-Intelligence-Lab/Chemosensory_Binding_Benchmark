# Where it binds and whether it binds

Data, analysis scripts and figures for *"Where it binds and whether it binds: two distinct
prediction tasks in protein–ligand modelling, tested on chemosensory receptors"* (G. Maulucci).

Structure-based binding prediction is reported as a single capability but comprises two tasks of
different difficulty: placing the pose of a molecule already known to be active, and deciding
whether a molecule binds at all. This repository holds everything needed to recompute the
reported results for both.

## Verify the paper's numbers

```bash
python3 scripts/verifica_numeri.py data
```

This recomputes **120 of the values reported in the paper** directly from the tables in `data/`
and prints `OK` or `XX` for each. At the time of submission all 120 agree. The script closes by
reporting how it got there: 75 of the checks demand exact equality, 45 run against a tolerance
that is declared per check, and the 120 checks cover 118 distinct quantities, the two remainders
being quantities already verified elsewhere. Requires `pandas`, `numpy`, `scipy`, `statsmodels`
and `scikit-learn`; no GPU and no structural data needed.

Without the M2OR extract (see *Third-party data* below) five checks are skipped and the script
reports 115.

Two quantities in the paper **cannot** be re-derived from these files, and the paper says so in
the Methods: the 65% pass rate of the negative-control filter, and the corresponding count for
OR1D2. Both depend on a row-level mapping of M2OR that was not preserved. What *is* reproducible
is the independent reconstruction of the negatives from the public snapshot:
`data/negativi_validazione.csv` lists 2,901 candidate pairs, and its `validata` column records
that reconstruction, not the original filter, on the 1,639 pairs the snapshot could match;
`data/negativi_usati_verifica.csv` traces the 440 negatives that enter the published AUROCs, and
of the 297 that an independent reconstruction can check, 297 are confirmed and none contradicted.

## Regenerate the figures

```bash
python3 scripts/figure.py data figures/main figures/supplementary
```

This redraws Figures 1–4, the supplementary figures S1–S9 and the graphical abstract from the
tables in `data/` alone. Each file it writes is byte-for-byte identical to the copy committed
here. Pass figure names to redraw a subset, for example `figure.py data figures/main
figures/supplementary 3 S6`; a fourth path argument writes LZW-compressed TIFFs as well. The
script also has an Italian mode for the working version of the manuscript; those files are not
committed.

S10 is the one exception. It draws six harmonic GFN2-xTB infrared spectra, and `data/` holds only
the derived metrics (cosine, earth-mover distance, intensity fractions), not frequencies or
intensities. The script stops with that explanation instead of drawing a different figure; the
committed PNG is the published one. Regenerating it needs the raw xtb output (`g98.out` or
hessian) for the six species.

## Layout

```
data/       53 tables: the curated panels, per-pose rescoring, AUROC tables,
            enantiomer comparisons, vibrational-spectrum metrics, source metadata
scripts/    the analysis scripts, plus verifica_numeri.py (checks the paper against the data)
            and figure.py (redraws the figures from the data)
figures/    main/ Figure1-4 and the graphical abstract, supplementary/ S1-S10
environment.txt  resolved package versions of the analysis environment
```

### What each script does

| script | what it does |
|---|---|
| `rmsd2.py` | symmetry-corrected RMSD of co-folded poses, CA superposition then `rdMolAlign.CalcRMS` |
| `analisi_pannello.py` | success rate, temporal memorization probe, calibration |
| `analisi_combinata.py` | olfaction + taste jointly; ligand-size effect; Fisher–Freeman–Halton across families |
| `analisi_affinita.py` | per-receptor AUROC of the six criteria on matched partitions |
| `analisi_chai.py` | Chai-1 RMSD and agreement with Boltz-2 |
| `analisi_gnina.py` | regenerates the convolutional rescoring table of `rescoring_gnina.csv` from `rescoring_pose.csv` + `gnina_tutte.csv` |
| `analisi_enantiomeri.py` | enantiomer test on the four co-folding criteria |
| `ligandbased.py` | per-receptor AUROC of the ligand-based model, random and scaffold splits, from the matched pair lists |
| `controlli_spettrali.py` | regenerates the isospectrality line of `controlli_correttezza.csv`; `--check` exits 1 if the file has drifted from the data |
| `figure.py` | redraws every figure except S10 from the tables in `data/` |
| `verifica_numeri.py` | recomputes 120 published values and compares them |

Seven of the eleven run from the files committed here: `analisi_pannello.py`,
`analisi_combinata.py`, `analisi_gnina.py`, `ligandbased.py`, `controlli_spettrali.py`,
`figure.py` and `verifica_numeri.py`. The other four need inputs that are not distributed and
would make the repository tens of gigabytes: `rmsd2.py`, `analisi_chai.py` and
`analisi_enantiomeri.py` read the co-folding output directories (`boltz_results_*`, `.cif` files),
and `analisi_affinita.py` reads the per-molecule docking output. Their results are in `data/` as
tables, and `verifica_numeri.py` checks those tables against the paper.

## Caveats that travel with the numbers

- The paired comparison between co-folding and docking into the correct crystal structure rests
  on **16 complexes**: 5 against 4, McNemar p = 1.0. Co-folding *matches* docking into the true
  structure without receiving it; it does not exceed it. Five of those 16 complexes have one
  method within 0.25 Å of the 2 Å threshold.
- The 55.8% aggregate on the olfactory panel is carried by the 30 TAARs (76.7%), which bind small
  rigid amines. Outside that family no family differs from another (p = 0.83). Vertebrate
  olfactory receptors stand at 31.2% on 16 complexes.
- Chai-1 was run **without ESM embeddings** (the module hung without returning an error), so its
  28.8% is a lower bound and the comparison does not rank the two models.
- The ligand-based baseline is **below chance under a scaffold split**, not at chance: median
  AUROC 0.434 over 20 olfactory receptors and 0.426 over 17 taste receptors, against 0.652 and
  0.525 under a random split. The paired drop is the size of the analogue bias, and it is large:
  +0.193 of median on olfaction (p = 6 x 10⁻⁶). Olfaction and taste are indistinguishable from one
  another under a uniform protocol (Mann-Whitney p = 0.915), so the two sets do not rank. Three
  receptors stay learnable under every split that keeps the matched pair together: MOR139-1
  (0.891), OR5K1 (0.886) and MOR41-1 (0.696).
- The AlphaFold column of `rescoring_gnina.csv` has **12 runs** in its denominator, not 6. gnina
  returned no CNN score for 6 of those 12, all three seeds of two targets, which is the entire gap
  between 14,397 poses and the 14,279 that carry a score. The rate is 0% on either denominator.
- Negative controls for olfaction are validated but inferred; only those for taste are measured.
  The matched negatives are also *more* topologically similar to the actives than the unmatched
  ones (13.9% against 3.3% above Tanimoto 0.4), so the drop in AUROC on matching confounds
  property matching with topological matching.

## Third-party data

`data/m2or_coppie_recettore_odorante.csv`, the extract of 49,050 curated receptor–odorant pairs,
is **not redistributed here**: the M2OR article is CC-BY but the licence of the data itself is not
stated at source. Download the current version from
[m2or.chemsensim.fr](https://m2or.chemsensim.fr) and place it in `data/` to restore the five
skipped checks.

The other tables derive from, and should be cited alongside:
the Protein Data Bank; the AlphaFold Protein Structure Database; M2OR (Lalis et al., *Nucleic
Acids Res.* 2024, 52, D1370); BitterDB (Dagan-Wiener et al., *Nucleic Acids Res.* 2019, 47,
D1179) as distributed with BitterMatch (Margulis et al., *J. Cheminform.* 2022, 14).

## Licence

Code in `scripts/` under the MIT licence (`LICENSE`). Tables in `data/` and figures under
CC-BY-4.0 (`LICENSE-DATA`), excluding third-party material, which keeps its own terms.
