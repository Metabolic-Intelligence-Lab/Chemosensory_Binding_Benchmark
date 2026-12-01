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

This recomputes **118 of the values reported in the paper** directly from the tables in `data/`
and prints `OK` or `XX` for each. At the time of submission all 118 agree. Requires `pandas`,
`numpy`, `scipy`, `statsmodels` and `scikit-learn`; no GPU and no structural data needed.

Without the M2OR extract (see *Third-party data* below) five checks are skipped and the script
reports 113.

Two quantities in the paper **cannot** be re-derived from these files, and the paper says so in
the Methods: the 65% pass rate of the negative-control filter, and the corresponding count for
OR1D2. Both depend on a row-level mapping of M2OR that was not preserved. What *is* reproducible
is the filter's output: `data/negativi_validazione.csv` lists all 2,901 candidate negatives with
their per-pair outcome, `data/negativi_usati_verifica.csv` traces the 440 negatives that enter
the published AUROCs, and of the 297 that an independent reconstruction can check, 297 are
confirmed and none contradicted.

## Layout

```
data/       51 tables: the curated panels, per-pose rescoring, AUROC tables,
            enantiomer comparisons, vibrational-spectrum metrics, source metadata
scripts/    the analysis scripts, plus verifica_numeri.py (checks the paper against the data)
            and controlli_spettrali.py (regenerates the isospectrality control from the data)
figures/    main/ Figure1-4 and supplementary/ S1-S10, as published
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
| `analisi_gnina.py` | prepares the convolutional rescoring (does **not** produce the published table; `verifica_numeri.py` section 10 reconstructs it from `rescoring_pose.csv` + `gnina_tutte.csv`) |
| `analisi_enantiomeri.py` | enantiomer test on the four co-folding criteria |
| `controlli_spettrali.py` | regenerates the isospectrality line of `controlli_correttezza.csv`; `--check` exits 1 if the file has drifted from the data |
| `verifica_numeri.py` | recomputes 118 published values and compares them |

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
- Negative controls for olfaction are validated but inferred; only those for taste are measured.
- The figures are the published PNGs. No script here regenerates them.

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
