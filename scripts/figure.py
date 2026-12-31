"""Tutte le figure del lavoro, disegnate dalle sole tabelle depositate.

Ogni figura e' una funzione che riceve la cartella Data e la lingua e restituisce
una figura matplotlib. Le figure principali escono in inglese e in italiano, le
supplementari in inglese soltanto, come nel deposito.

Uso:
    python figure.py <Data> <Figures> <Supplementary figures> [cartella TIFF] [nomi...]

Senza nomi le disegna tutte. Con i nomi (1 2 3 4 S1 ... S10) solo quelle.

Nessuna figura inventa un numero: tutto viene dalle tabelle di Data/. Dove una
figura ha bisogno di un valore che non e' ricalcolabile dai file depositati, quel
valore e' una costante dichiarata in testa alla funzione, con il motivo.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# tavolozza, la stessa delle figure originali
BLU = "#4C72B0"
BLU_SCURO = "#3B6CA8"
BLU_CHIARO = "#8AB3DF"
ROSSO = "#C44E52"
VERDE = "#55A868"
ARANCIO = "#DD8452"
VIOLA = "#8172B3"
BLU_NOTTE = "#28487B"
ARANCIO_SCURO = "#C8560E"
VERDE_SCURO = "#179E78"
NERO = "#404040"
GRIGIO_BARRA = "#BFBFBF"
GRIGIO = "#8C8C8C"

SEME = 20251201

FAMIGLIE = [
    ("TAAR (GPCR)", "TAAR", "TAAR", BLU),
    ("OR vertebrato/consenso (GPCR)", "vertebrate OR", "OR vertebrato", ROSSO),
    ("TAS1R (dolce/umami)", "TAS1R", "TAS1R", VERDE),
    ("TAS2R (amaro)", "TAS2R", "TAS2R", ARANCIO),
    ("OR insetto (ionotropico, non-GPCR)", "insect OR", "OR insetto", VIOLA),
]


# ----------------------------------------------------------------- utilita'

def load(D, nome):
    return pd.read_csv(os.path.join(D, nome), low_memory=False)


def num(x, lingua, dec=3):
    s = f"{x:.{dec}f}"
    return s.replace(".", ",") if lingua == "it" else s


def intero(x, lingua):
    s = f"{x:,}"
    return s.replace(",", ".") if lingua == "it" else s


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def pulisci(ax, lati=("top", "right")):
    for s in lati:
        ax.spines[s].set_visible(False)


def lettera(fig, x, y, c):
    fig.text(x, y, c, fontsize=19, fontweight="bold", va="center")


def striscia(ax, x, valori, colore, rng, larghezza=0.16, s=52, mediana=True,
             verticale=True):
    """Punti con jitter e una barra sulla mediana."""
    j = rng.uniform(-larghezza, larghezza, size=len(valori))
    if verticale:
        ax.scatter(np.full(len(valori), x) + j, valori, s=s, color=colore,
                   alpha=0.78, linewidths=0, zorder=2)
        if mediana:
            ax.plot([x - 0.26, x + 0.26], [np.median(valori)] * 2, color=colore,
                    lw=3.2, solid_capstyle="butt", zorder=3)
    else:
        ax.scatter(valori, np.full(len(valori), x) + j, s=s, color=colore,
                   alpha=0.78, linewidths=0, zorder=2)
        if mediana:
            ax.plot([np.median(valori)] * 2, [x - 0.26, x + 0.26], color=colore,
                    lw=3.2, solid_capstyle="butt", zorder=3)


def asse_log(ax, asse="y", valori=(0.5, 1, 2, 5, 10, 20)):
    a = ax.yaxis if asse == "y" else ax.xaxis
    (ax.set_yscale if asse == "y" else ax.set_xscale)("log")
    a.set_major_locator(matplotlib.ticker.FixedLocator(valori))
    a.set_major_formatter(matplotlib.ticker.FixedFormatter(
        [str(int(v)) if float(v).is_integer() else str(v) for v in valori]))
    a.set_minor_locator(matplotlib.ticker.NullLocator())


# ------------------------------------------------------------------ figura 1

T1 = {
    "en": dict(
        tit_a="Without receiving any structure, co-folding matches\ndocking into the crystal structure",
        tit_b="But family decides the outcome: true olfactory\nreceptors remain the hard case",
        tit_c="Two independent models fail\non different cases",
        xlab_a="correct pose ranked first (%)",
        ylab_b="ligand RMSD, top-ranked pose (\u00c5)",
        xlab_c="Boltz-2 RMSD (\u00c5)", ylab_c="Chai-1 RMSD (\u00c5)",
        barre=["co-folding from sequence\n(olfactory panel)",
               "co-folding, the same\n16 complexes",
               "docking into\nthe true structure",
               "cross-docking into an\nexperimental homologue",
               "docking into\nthe AlphaFold model"],
        appaiato="paired on the same 16 complexes: {a} vs {b},  McNemar p = {p}",
        tetto=("docking ceiling: the correct pose is\ngenerated in {t}% of complexes\n"
               "but is not ranked first"),
        piede_b="lower = better - {n} complexes",
    ),
    "it": dict(
        tit_a="Senza ricevere alcuna struttura, il co-folding eguaglia\nil docking nella struttura cristallografica",
        tit_b="Ma la famiglia decide l'esito: i recettori olfattivi\nveri restano il caso difficile",
        tit_c="Due modelli indipendenti sbagliano\nsu casi diversi",
        xlab_a="posa corretta al primo posto (%)",
        ylab_b="RMSD del ligando, posa al rango 1 (\u00c5)",
        xlab_c="RMSD Boltz-2 (\u00c5)", ylab_c="RMSD Chai-1 (\u00c5)",
        barre=["co-folding da sequenza\n(pannello olfattivo)",
               "co-folding, gli stessi\n16 complessi",
               "docking nella\nstruttura vera",
               "docking incrociato in un\nomologo sperimentale",
               "docking nel\nmodello AlphaFold"],
        appaiato="appaiato sugli stessi 16 complessi: {a} contro {b},  McNemar p = {p}",
        tetto=("tetto del docking: la posa corretta e'\ngenerata nel {t}% dei complessi\n"
               "ma non e' al primo posto"),
        piede_b="piu' basso = meglio - {n} complessi",
    ),
}


def figura1(D, lingua):
    T = T1[lingua]
    rng = np.random.default_rng(SEME)
    c = load(D, "analisi_combinata_dati.csv")
    p52 = load(D, "pannello_esteso_rmsd_per_complesso.csv")
    # lo stesso filtro di analisi_pannello.py: una struttura e' esclusa per ligando
    # incompleto nel deposito, e la riga resta nel CSV con lo stato che lo dice
    p52 = p52[p52.stato == "ok"].copy()
    m = load(D, "matrice_rmsd.csv")
    ch = load(D, "chai_confronto_confronto.csv")

    rid = m[m.tipo == "ridocking"].copy()
    rid["pdb_id"] = rid.bersaglio.astype(str).str[:4]
    acc = rid.merge(c[["pdb_id", "rmsd_rango1_A"]], on="pdb_id", how="inner",
                    suffixes=("_dock", "_cof"))
    dock_ok = acc.rmsd_rango1_A_dock < 2
    cof_ok = acc.rmsd_rango1_A_cof < 2
    solo_cof = int((cof_ok & ~dock_ok).sum())
    solo_dock = int((~cof_ok & dock_ok).sum())
    p_mcnemar = stats.binomtest(solo_cof, solo_cof + solo_dock, 0.5).pvalue
    tetto = 100 * (acc.rmsd_min_A < 2).mean()

    incr = m[m.tipo == "incrociato"]
    af = m[m.tipo == "alphafold"]
    barre = [
        (int((p52.rmsd_rango1_A < 2).sum()), len(p52), BLU_SCURO),
        (int(cof_ok.sum()), len(acc), BLU_CHIARO),
        (int(dock_ok.sum()), len(acc), NERO),
        (int((incr.rmsd_rango1_A < 2).sum()), len(incr), GRIGIO_BARRA),
        (int((af.rmsd_rango1_A < 2).sum()), len(af), "white"),
    ]

    fig = plt.figure(figsize=(16.0, 5.6), dpi=190)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.52, 1.0, 0.86],
                  left=0.145, right=0.985, top=0.800, bottom=0.145, wspace=0.40)

    # (a)
    ax = fig.add_subplot(gs[0])
    for i, (k, n, col) in enumerate(barre):
        y = len(barre) - 1 - i
        pct = 100 * k / n
        lo, hi = wilson(k, n)
        ax.barh(y, pct, color=col, edgecolor="black" if col == "white" else col,
                height=0.44, zorder=2)
        ax.plot([100 * lo, 100 * hi], [y, y], color="black", lw=1.6, zorder=3)
        ax.text(max(100 * hi, pct) + 2.5, y,
                f"{num(pct, lingua, 1)}%   (n = {n})", color=GRIGIO,
                fontsize=12, va="center")
    ax.axvline(tetto, color=BLU_SCURO, ls=":", lw=2.2, zorder=1)
    ax.text(0.50, 0.575, T["appaiato"].format(a=solo_cof + int((cof_ok & dock_ok).sum()),
                                              b=solo_dock + int((cof_ok & dock_ok).sum()),
                                              p=num(p_mcnemar, lingua, 1)),
            transform=ax.transAxes, color=GRIGIO, fontsize=11.5, ha="center")
    ax.annotate(T["tetto"].format(t=num(tetto, lingua, 1)),
                xy=(tetto, 1.0), xytext=(0.405, 0.325), textcoords="axes fraction",
                color=BLU_SCURO, fontsize=11, ha="left", va="top",
                arrowprops=dict(arrowstyle="-", color=BLU_SCURO, lw=1.2))
    ax.set_yticks(range(len(barre)))
    ax.set_yticklabels(T["barre"][::-1], fontsize=11.5)
    ax.set_ylim(-0.7, len(barre) - 0.3)
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel(T["xlab_a"], fontsize=13)
    ax.set_title(T["tit_a"], fontsize=13.5, loc="left", pad=14)
    pulisci(ax)

    # (b)
    axb = fig.add_subplot(gs[1])
    for i, (chiave, et_en, et_it, col) in enumerate(FAMIGLIE):
        g = c[c.famiglia == chiave]
        striscia(axb, i, g.rmsd_rango1_A.values, col, rng)
        axb.text(i, 1.012, f"{int(g.successo.sum())}/{len(g)}", color=col,
                 fontsize=12.5, ha="center", transform=axb.get_xaxis_transform())
    axb.axhline(2, color=GRIGIO, ls="--", lw=1.6, zorder=1)
    axb.text(-0.45, 2.12, "2 \u00c5", color=GRIGIO, fontsize=11)
    axb.text(-0.45, 0.52, T["piede_b"].format(n=len(c)), color=GRIGIO, fontsize=11)
    axb.set_xticks(range(len(FAMIGLIE)))
    axb.set_xticklabels([f[1] if lingua == "en" else f[2] for f in FAMIGLIE],
                        fontsize=12, rotation=20, ha="right")
    axb.set_xlim(-0.6, len(FAMIGLIE) - 0.4)
    asse_log(axb, "y")
    axb.set_ylim(0.42, 40)
    axb.set_ylabel(T["ylab_b"], fontsize=13)
    axb.set_title(T["tit_b"], fontsize=13.5, loc="left", pad=26)
    pulisci(axb)

    # (c)
    axc = fig.add_subplot(gs[2])
    j = p52.merge(ch, on="pdb_id", how="inner")
    axc.plot([0.4, 30], [0.4, 30], ls=":", color=GRIGIO, lw=1.4, zorder=1)
    axc.axhline(2, color=ROSSO, ls="--", lw=1.4, zorder=1)
    axc.axvline(2, color=ROSSO, ls="--", lw=1.4, zorder=1)
    axc.scatter(j.rmsd_rango1_A, j.rmsd_rango1_A_chai, s=46, color=BLU,
                alpha=0.8, linewidths=0, zorder=2)
    rho = stats.spearmanr(j.rmsd_rango1_A, j.rmsd_rango1_A_chai).statistic
    segno = "+" if rho >= 0 else "\u2212"
    testo_rho = "\u03c1 = " + segno + num(abs(rho), lingua, 2) + f"  \u00b7  n = {len(j)}"
    axc.text(0.98, 0.02, testo_rho, transform=axc.transAxes, color=GRIGIO,
             fontsize=11.5, ha="right")
    asse_log(axc, "x"); asse_log(axc, "y")
    axc.set_xlim(0.4, 30); axc.set_ylim(0.4, 30)
    axc.set_xlabel(T["xlab_c"], fontsize=13)
    axc.set_ylabel(T["ylab_c"], fontsize=13)
    axc.set_title(T["tit_c"], fontsize=13.5, loc="left", pad=14)
    pulisci(axc)

    lettera(fig, 0.085, 0.945, "a")
    lettera(fig, 0.455, 0.945, "b")
    lettera(fig, 0.755, 0.945, "c")
    return fig


# ------------------------------------------------------------------ figura 2

T2 = {
    "en": dict(
        tit_a="Ligand size sets the outcome, under a fixed\nand a size-scaled threshold",
        tit_b="Size is not the whole story:\nreceptor architecture matters",
        tit_c="The raw similarity effect disappears\nonce family is controlled",
        xlab_a="ligand heavy atoms", ylab_a="correct pose ranked first (%)",
        ylab_b="ligand heavy atoms",
        xlab_c="effect of chemical similarity on log RMSD",
        soglie=["2 \u00c5 threshold", "0.79 x Rg threshold"],
        legenda=["correct pose", "failure"],
        rho="\u03c1 = {a} with absolute RMSD\n\u03c1 = {b} with RMSD/Rg  \u00b7  n = {n}",
        piede_b="TAS1R bind small ligands and fail like TAS2R",
        piede_c="post-2025 complexes only (n = {n})\nnegative = more similar means lower error",
        modelli=["raw", "+ ligand size", "+ receptor family", "+ receptor identity"],
        bin_grande="> 25",
    ),
    "it": dict(
        tit_a="La dimensione del ligando decide l'esito, con soglia\nfissa e con soglia proporzionale",
        tit_b="La dimensione non e' tutto:\nconta l'architettura del recettore",
        tit_c="L'effetto grezzo della similarita' sparisce\nappena si controlla la famiglia",
        xlab_a="atomi pesanti del ligando", ylab_a="posa corretta al primo posto (%)",
        ylab_b="atomi pesanti del ligando",
        xlab_c="effetto della similarita' chimica sul log RMSD",
        soglie=["soglia 2 \u00c5", "soglia 0,79 x Rg"],
        legenda=["posa corretta", "fallimento"],
        rho="\u03c1 = {a} con RMSD assoluto\n\u03c1 = {b} con RMSD/Rg  \u00b7  n = {n}",
        piede_b="i TAS1R legano ligandi piccoli e falliscono come i TAS2R",
        piede_c="solo complessi post-2025 (n = {n})\nnegativo = piu' simile vuol dire errore minore",
        modelli=["grezzo", "+ dimensione", "+ famiglia", "+ recettore"],
        bin_grande="> 25",
    ),
}

BIN_ATOMI = [(0, 10, "\u226410"), (11, 15, "11-15"), (16, 20, "16-20"),
             (21, 25, "21-25"), (26, 10 ** 6, None)]

MODELLI_SIM = [
    "logrmsd ~ sim_ligando_max",
    "logrmsd ~ sim_ligando_max + n_atomi_pesanti",
    "logrmsd ~ sim_ligando_max + n_atomi_pesanti + C(fam)",
    "logrmsd ~ sim_ligando_max + n_atomi_pesanti + C(fam) + ident_recettore_max",
]


def figura2(D, lingua):
    import statsmodels.formula.api as smf
    T = T2[lingua]
    rng = np.random.default_rng(SEME)
    sg = load(D, "soglia_normalizzata.csv")
    c = load(D, "analisi_combinata_dati.csv")
    st = load(D, "stratificazione_similarita.csv")

    fig = plt.figure(figsize=(16.6, 5.45), dpi=190)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 1.0, 1.02],
                  left=0.075, right=0.925, top=0.80, bottom=0.145, wspace=0.34)

    # (a) riuscita per classe di atomi pesanti, due criteri
    ax = fig.add_subplot(gs[0])
    etichette, dati = [], []
    for lo, hi, et in BIN_ATOMI:
        g = sg[(sg.n_atomi_pesanti >= lo) & (sg.n_atomi_pesanti <= hi)]
        etichette.append(et if et else T["bin_grande"])
        dati.append(g)
    larghezza = 0.38
    for k, (col, colore) in enumerate([("successo_2A", BLU_SCURO),
                                       ("successo_079Rg", "#BFD0E8")]):
        for i, g in enumerate(dati):
            n = len(g)
            s_ = int(g[col].sum())
            pct = 100 * s_ / n if n else 0
            lo_, hi_ = wilson(s_, n)
            x = i + (k - 0.5) * larghezza
            ax.bar(x, pct, width=larghezza, color=colore, edgecolor=colore, zorder=2)
            ax.plot([x, x], [100 * lo_, 100 * hi_], color="black", lw=1.5, zorder=3)
    for i, g in enumerate(dati):
        ax.text(i, 1.015, f"n = {len(g)}", color=GRIGIO, fontsize=11.5, ha="center",
                transform=ax.get_xaxis_transform())
    r1 = stats.spearmanr(sg.n_atomi_pesanti, sg.rmsd_rango1_A).statistic
    r2 = stats.spearmanr(sg.n_atomi_pesanti, sg.rmsd_su_Rg).statistic
    ax.text(0.97, 0.66, T["rho"].format(a="+" + num(r1, lingua),
                                        b="+" + num(r2, lingua), n=len(sg)),
            transform=ax.transAxes, color=GRIGIO, fontsize=11, ha="right", va="top")
    for k, (colore, et) in enumerate([(BLU_SCURO, T["soglie"][0]),
                                      ("#BFD0E8", T["soglie"][1])]):
        ax.add_patch(plt.Rectangle((0.44, 0.895 - 0.065 * k), 0.035, 0.045,
                                   transform=ax.transAxes, color=colore, clip_on=False))
        ax.text(0.49, 0.917 - 0.065 * k, et, transform=ax.transAxes, fontsize=12,
                va="center")
    ax.set_xticks(range(len(dati)))
    ax.set_xticklabels(etichette, fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_xlabel(T["xlab_a"], fontsize=13)
    ax.set_ylabel(T["ylab_a"], fontsize=13)
    ax.set_title(T["tit_a"], fontsize=13.5, loc="left", pad=26)
    pulisci(ax)

    # (b) atomi pesanti per famiglia, pieni = posa corretta
    axb = fig.add_subplot(gs[1])
    scelte = [("TAS1R (dolce/umami)", "TAS1R\n(class C)" if lingua == "en"
               else "TAS1R\n(classe C)", VERDE),
              ("TAS2R (amaro)", "TAS2R", ARANCIO),
              ("OR vertebrato/consenso (GPCR)",
               "vertebrate OR" if lingua == "en" else "OR vertebrato", ROSSO)]
    for i, (chiave, et, col) in enumerate(scelte):
        g = c[c.famiglia == chiave]
        for ok, riempi in ((1, True), (0, False)):
            h = g[g.successo == ok]
            if not len(h):
                continue
            j = rng.uniform(-0.16, 0.16, size=len(h))
            axb.scatter(np.full(len(h), i) + j, h.n_atomi_pesanti, s=62,
                        facecolors=col if riempi else "none", edgecolors=col,
                        linewidths=1.6, alpha=0.9, zorder=2)
        axb.plot([i - 0.28, i + 0.28], [g.n_atomi_pesanti.median()] * 2, color=col,
                 lw=3.4, solid_capstyle="butt", zorder=3)
        axb.text(i, 1.015, f"{int(g.successo.sum())}/{len(g)}", color=col,
                 fontsize=12.5, ha="center", transform=axb.get_xaxis_transform())
    for k, (riempi, et) in enumerate([(True, T["legenda"][0]), (False, T["legenda"][1])]):
        axb.scatter([0.47], [0.845 - 0.07 * k], s=62, transform=axb.transAxes,
                    facecolors=NERO if riempi else "none", edgecolors=NERO,
                    linewidths=1.6, clip_on=False)
        axb.text(0.52, 0.845 - 0.07 * k, et, transform=axb.transAxes, fontsize=12,
                 va="center")
    axb.text(0.02, 0.035, T["piede_b"], transform=axb.transAxes, color=GRIGIO,
             fontsize=11)
    axb.set_xticks(range(len(scelte)))
    axb.set_xticklabels([e for _, e, _ in scelte], fontsize=12)
    axb.set_xlim(-0.6, len(scelte) - 0.4)
    axb.set_ylim(0, 42)
    axb.set_ylabel(T["ylab_b"], fontsize=13)
    axb.set_title(T["tit_b"], fontsize=13.5, loc="left", pad=26)
    pulisci(axb)

    # (c) effetto della similarita' chimica, grezzo e aggiustato
    axc = fig.add_subplot(gs[2])
    p25 = st[st.post2025 == 1]
    for i, formula in enumerate(MODELLI_SIM):
        m = smf.ols(formula, data=p25).fit()
        coef = m.params["sim_ligando_max"]
        lo_, hi_ = m.conf_int().loc["sim_ligando_max"]
        y = len(MODELLI_SIM) - 1 - i
        axc.plot([lo_, hi_], [y, y], color=ROSSO, lw=2.6, zorder=2)
        axc.scatter([coef], [y], s=150, color=ROSSO, edgecolors="black",
                    linewidths=1.3, zorder=3)
        axc.text(1.005, y, f"p = {num(m.pvalues['sim_ligando_max'], lingua)}",
                 transform=axc.get_yaxis_transform(), color=GRIGIO, fontsize=11.5,
                 va="center")
    axc.axvline(0, color="black", ls="--", lw=1.6, zorder=1)
    axc.text(0.02, 0.035, T["piede_c"].format(n=len(p25)), transform=axc.transAxes,
             color=GRIGIO, fontsize=10.5)
    axc.set_yticks(range(len(MODELLI_SIM)))
    axc.set_yticklabels(T["modelli"][::-1], fontsize=12.5)
    axc.set_ylim(-0.7, len(MODELLI_SIM) - 0.3)
    axc.set_xlim(-3.4, 2.2)
    axc.set_xlabel(T["xlab_c"], fontsize=13)
    axc.set_title(T["tit_c"], fontsize=13.5, loc="left", pad=26)
    pulisci(axc)

    lettera(fig, 0.010, 0.945, "a")
    lettera(fig, 0.345, 0.945, "b")
    lettera(fig, 0.618, 0.945, "c")
    return fig


# ------------------------------------------------------------------ figura 4

T4 = {
    "en": dict(
        tit="When the pose is wrong, co-folders say so; AlphaFold's confidence does not",
        tit_a="Boltz-2", tit_b="Chai-1", tit_c="AlphaFold + docking",
        ylab="ligand RMSD, top-ranked pose (\u00c5)",
        xlab_a="ligand_iptm", xlab_b="aggregate score", xlab_c="pocket pLDDT",
        posa="correct pose (2 \u00c5)",
        piede_c="{n} complexes: pLDDT {lo}-{hi},\nerror {elo}-{ehi} \u00c5",
        tit_d="Choosing between two enantiomers: no criterion beats a coin flip  ({n} pairs)",
        xlab_d="pairs in which the criterion picks the active enantiomer (%)",
        caso="chance",
        criteri={"confidenza complessiva": "overall confidence",
                 "probabilita' di legame": "binding probability",
                 "ligand_iptm": "ligand_iptm",
                 "affinita' predetta": "predicted affinity",
                 "docking": "docking (reference)"},
    ),
    "it": dict(
        tit="Quando la posa e' sbagliata i co-folder lo dicono; la confidenza di AlphaFold no",
        tit_a="Boltz-2", tit_b="Chai-1", tit_c="AlphaFold + docking",
        ylab="RMSD del ligando, posa al rango 1 (\u00c5)",
        xlab_a="ligand_iptm", xlab_b="punteggio aggregato", xlab_c="pLDDT della tasca",
        posa="posa corretta (2 \u00c5)",
        piede_c="{n} complessi: pLDDT {lo}-{hi},\nerrore {elo}-{ehi} \u00c5",
        tit_d="Scegliere fra due enantiomeri: nessun criterio batte il lancio di una moneta  ({n} coppie)",
        xlab_d="coppie in cui il criterio indica l'enantiomero attivo (%)",
        caso="caso",
        criteri={"confidenza complessiva": "confidenza complessiva",
                 "probabilita' di legame": "probabilita' di legame",
                 "ligand_iptm": "ligand_iptm",
                 "affinita' predetta": "affinita' predetta",
                 "docking": "docking (riferimento)"},
    ),
}


def p_potenza(p, lingua):
    if p <= 0:
        return "p < 1 x 10^-300"
    e = int(np.floor(np.log10(p)))
    m = p / 10 ** e
    return f"p = {num(m, lingua, 0)} \u00d7 10$^{{{e}}}$"


def figura4(D, lingua):
    T = T4[lingua]
    c = load(D, "analisi_combinata_dati.csv")
    ch = load(D, "chai_confronto_confronto.csv")
    tre = load(D, "confronto_a_tre.csv")
    crit = load(D, "enantiomeri_cofolding_criteri.csv")
    coppie = load(D, "enantiomeri_cofolding_per_coppia.csv")

    fig = plt.figure(figsize=(12.6, 8.2), dpi=185)
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 0.92],
                  left=0.175, right=0.975, top=0.885, bottom=0.085,
                  hspace=0.52, wspace=0.30)
    fig.text(0.5, 0.965, T["tit"], fontsize=14.5, ha="center")

    # (a) e (b): confidenza contro errore
    for k, (col_x, dati, colore, tit, xlab, chiave_y) in enumerate([
            (("ligand_iptm", c, BLU, T["tit_a"], T["xlab_a"], "rmsd_rango1_A")),
            (("aggregate_score", ch, VERDE, T["tit_b"], T["xlab_b"],
              "rmsd_rango1_A_chai"))]):
        ax = fig.add_subplot(gs[0, k])
        d = dati[[col_x, chiave_y]].dropna()
        ax.axhline(2, color=GRIGIO, ls="--", lw=1.5, zorder=1)
        ax.scatter(d[col_x], d[chiave_y], s=46, color=colore, alpha=0.82,
                   linewidths=0, zorder=2)
        r = stats.spearmanr(d[col_x], d[chiave_y])
        ax.text(0.03, 0.03,
                f"\u03c1 = {num(r.statistic, lingua)}\n{p_potenza(r.pvalue, lingua)}\n"
                f"n = {len(d)}",
                transform=ax.transAxes, color=GRIGIO, fontsize=11, va="bottom")
        asse_log(ax, "y")
        ax.set_ylim(0.4, 35)
        ax.set_xlabel(xlab, fontsize=13)
        if k == 0:
            ax.set_ylabel(T["ylab"], fontsize=13)
        ax.set_title(tit, fontsize=13.5, loc="left", pad=10)
        pulisci(ax)

    # (c) i quattro casi con modello AlphaFold
    axc = fig.add_subplot(gs[0, 2])
    a4 = tre[tre.plddt_tasca_alphafold.notna()]
    axc.axhline(2, color=GRIGIO, ls="--", lw=1.5, zorder=1)
    axc.text(57, 2.25, T["posa"], color=GRIGIO, fontsize=11)
    axc.scatter(a4.plddt_tasca_alphafold, a4.rmsd_alphafold_A, s=140, color=VIOLA,
                edgecolors="black", linewidths=1.2, alpha=0.9, zorder=3)
    scarti = [(-10, 11), (-10, -17), (13, 7), (13, -2)]
    for i, r in enumerate(a4.sort_values("rmsd_alphafold_A", ascending=False)
                          .itertuples()):
        dx, dy = scarti[i % len(scarti)]
        axc.annotate(str(r.pdb_nativo),
                     (r.plddt_tasca_alphafold, r.rmsd_alphafold_A),
                     textcoords="offset points", xytext=(dx, dy),
                     ha="right" if dx < 0 else "left",
                     color=GRIGIO, fontsize=11)
    axc.text(0.03, 0.03, T["piede_c"].format(
        n=len(a4), lo=num(a4.plddt_tasca_alphafold.min(), lingua, 0),
        hi=num(a4.plddt_tasca_alphafold.max(), lingua, 0),
        elo=num(a4.rmsd_alphafold_A.min(), lingua, 1),
        ehi=num(a4.rmsd_alphafold_A.max(), lingua, 1)),
        transform=axc.transAxes, color=GRIGIO, fontsize=11, va="bottom")
    asse_log(axc, "y")
    axc.set_ylim(0.4, 35)
    axc.set_xlim(55, 102)
    axc.set_xticks([60, 70, 80, 90, 100])
    axc.set_xlabel(T["xlab_c"], fontsize=13)
    axc.set_title(T["tit_c"], fontsize=13.5, loc="left", pad=10)
    pulisci(axc)

    # (d) il test enantiomerico
    axd = fig.add_subplot(gs[1, :])
    righe = [(T["criteri"][r.criterio], int(r.corrette), int(r.n), BLU)
             for r in crit.itertuples()]
    righe.append((T["criteri"]["docking"], int(coppie.docking_corretto.sum()),
                  len(coppie), GRIGIO))
    righe.sort(key=lambda x: -x[1] / x[2])
    for i, (et, k, n, col) in enumerate(righe):
        y = len(righe) - 1 - i
        pct = 100 * k / n
        lo_, hi_ = wilson(k, n)
        axd.barh(y, pct, color=col, edgecolor=col, height=0.58, alpha=0.9, zorder=2)
        axd.plot([100 * lo_, 100 * hi_], [y, y], color="black", lw=1.6, zorder=3)
        axd.text(100 * hi_ + 1.2, y, f"{num(pct, lingua, 1)}%", color=GRIGIO,
                 fontsize=12, va="center")
    axd.axvline(50, color="black", ls="--", lw=1.6, zorder=1)
    axd.text(50.6, -0.62, T["caso"], color=GRIGIO, fontsize=11, va="center")
    axd.set_yticks(range(len(righe)))
    axd.set_yticklabels([r[0] for r in righe][::-1], fontsize=12)
    axd.set_ylim(-0.75, len(righe) - 0.3)
    axd.set_xlim(0, 80)
    axd.set_xlabel(T["xlab_d"], fontsize=13)
    axd.set_title(T["tit_d"].format(n=len(coppie)), fontsize=13.5, loc="left", pad=10)
    pulisci(axd)

    lettera(fig, 0.122, 0.905, "a")
    lettera(fig, 0.425, 0.905, "b")
    lettera(fig, 0.700, 0.905, "c")
    lettera(fig, 0.016, 0.455, "d")
    return fig


# ------------------------------------------------------------------ figura 3

# il tasso di superamento del filtro sui negativi olfattivi. Si ricalcola con
# filtro_negativi.py, che pero' ha bisogno dell'estratto M2OR, non ridistribuito:
# qui resta una costante perche' la figura deve potersi disegnare senza quel file.
QUOTA_VERIFICATI = 74.5
COPPIE_NON_RESPONSIVE = 2901
NON_AGONISTI_GUSTO = 4359

CRITERI = [
    ("AUROC_ligand_iptm", "ligand_iptm", "ligand_iptm"),
    ("AUROC_confidence_score", "Boltz-2 confidence", "confidenza Boltz-2"),
    ("AUROC_affinity_probability_binary", "binding probability", "probabilit\u00e0 di legame"),
    ("AUROC_docking", "docking (smina)", "docking (smina)"),
    ("AUROC_affinity_pred_value", "predicted affinity", "valore di affinit\u00e0"),
    ("AUROC_ligandbased_scaffold", "ligand-based (scaffold)", "ligand-based (scaffold)"),
]

TESTI = {
    "en": dict(
        tit_a="Olfaction: {n} of six criteria beat chance, at a median AUROC of {m}",
        sub_a="{nr} olfactory receptors, {nc} matched pairs",
        xlab_a="per-receptor AUROC (agonist vs matched non-responder)",
        tit_b="Bitter taste, measured negatives:\nbelow chance",
        sub_b="{nr} bitter receptors, {nc} matched pairs",
        xlab_b="per-receptor AUROC",
        tit_c="Where the negatives come from",
        xlab_c="share of negatives (%)",
        mediana="median", caso="chance",
        y_b=["scaffold split", "random split"],
        y_c=["olfaction\n(M2OR)", "bitter taste\n(BitterDB)"],
        barre=["verified\nin assay", "inferred", "measured non-agonists"],
        piede=("available negatives: {a} non-responsive pairs (olfaction), "
               "{b} non-agonists (taste).\nScaffold split: median {o} vs {g}, "
               "Mann-Whitney p = {p}"),
    ),
    "it": dict(
        tit_a="Olfatto: {n} criteri su sei superano il caso, con AUROC mediana {m}",
        sub_a="{nr} recettori olfattivi, {nc} coppie appaiate",
        xlab_a="AUROC per recettore (attivo contro non responsivo appaiato)",
        tit_b="Gusto amaro, negativi misurati:\nal di sotto del caso",
        sub_b="{nr} recettori amari, {nc} coppie appaiate",
        xlab_b="AUROC per recettore",
        tit_c="Da dove vengono i negativi",
        xlab_c="quota dei negativi (%)",
        mediana="mediana", caso="caso",
        y_b=["split per scaffold", "split casuale"],
        y_c=["olfatto\n(M2OR)", "gusto amaro\n(BitterDB)"],
        barre=["verificati\nnel saggio", "inferiti", "non-agonisti misurati"],
        piede=("negativi disponibili: {a} coppie non responsive (olfatto), "
               "{b} non-agonisti (gusto).\nSplit per scaffold: mediana {o} contro {g}, "
               "Mann-Whitney p = {p}"),
    ),
}


def p_wilcoxon(v):
    return float(stats.wilcoxon(np.asarray(v) - 0.5).pvalue)


def striscia3(ax, y, valori, colore, rng):
    """Punti con jitter verticale e un rombo sulla mediana."""
    j = rng.uniform(-0.13, 0.13, size=len(valori))
    ax.scatter(valori, np.full(len(valori), y) + j, s=52, color=colore,
               alpha=0.75, linewidths=0, zorder=2)
    ax.scatter([np.median(valori)], [y], marker="D", s=260, color=colore,
               edgecolors="black", linewidths=1.4, zorder=3)


def figura3(D, lingua):
    A = load(D, "affinita_tutti.csv")
    G = load(D, "discriminazione_gusto.csv")
    T = TESTI[lingua]
    rng = np.random.default_rng(SEME)

    fig = plt.figure(figsize=(11.5, 7.95), dpi=200)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.12, 1.0],
                  width_ratios=[1.0, 1.0], hspace=0.78, wspace=0.42,
                  left=0.205, right=0.985, top=0.895, bottom=0.175)

    # ---- pannello a -------------------------------------------------------
    ax = fig.add_subplot(gs[0, :])
    righe = []
    for col, et_en, et_it in CRITERI:
        v = A[col].dropna().values
        righe.append((et_en if lingua == "en" else et_it, v,
                      float(np.median(v)), p_wilcoxon(v)))
    n_sopra = sum(1 for _, _, _, p in righe if p < 0.05)
    mediana_top = max(m for _, _, m, _ in righe)

    for i, (et, v, med, p) in enumerate(righe):
        y = len(righe) - 1 - i
        striscia3(ax, y, v, BLU, rng)
        ax.text(1.005, y + 0.42,
                f"{T['mediana']} {num(med, lingua)}   p = {num(p, lingua)}",
                transform=ax.get_yaxis_transform(), color=GRIGIO, fontsize=11,
                ha="right", va="center")
    ax.axvline(0.5, color=GRIGIO, ls="--", lw=1.6, zorder=1)
    ax.text(0.502, -0.62, T["caso"], color=GRIGIO, fontsize=11, va="center")
    ax.set_yticks(range(len(righe)))
    ax.set_yticklabels([et for et, _, _, _ in righe][::-1], fontsize=12.5)
    ax.set_ylim(-0.75, len(righe) - 0.25)
    ax.set_xlim(0.2, 0.95)
    ax.set_xlabel(T["xlab_a"], fontsize=13.5)
    ax.tick_params(axis="x", labelsize=12)
    parole = {2: "two", 3: "three", 4: "four", 1: "one", 0: "no"} if lingua == "en" else \
             {2: "due", 3: "tre", 4: "quattro", 1: "un", 0: "nessun"}
    ax.set_title(T["tit_a"].format(n=parole.get(n_sopra, n_sopra),
                                   m=num(mediana_top, lingua, 2)),
                 fontsize=14.5, loc="left", pad=26)
    ax.text(1.0, 1.035, T["sub_a"].format(nr=len(A), nc=440),
            transform=ax.transAxes, color=GRIGIO, fontsize=11.5, ha="right",
            va="bottom")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.012, 0.945, "a", fontsize=19, fontweight="bold", va="center")

    # ---- pannello b -------------------------------------------------------
    axb = fig.add_subplot(gs[1, 0])
    serie = [("AUROC_scaffold", 1), ("AUROC_casuale", 0)]
    for col, y in serie:
        v = G[col].dropna().values
        striscia3(axb, y, v, ARANCIO, rng)
        axb.text(0.985, y + 0.30,
                 f"{T['mediana']} {num(float(np.median(v)), lingua)}   "
                 f"p = {num(p_wilcoxon(v), lingua)}",
                 transform=axb.get_yaxis_transform(), color=GRIGIO, fontsize=11,
                 ha="right", va="center")
    axb.axvline(0.5, color=GRIGIO, ls="--", lw=1.6, zorder=1)
    axb.text(0.505, -0.55, T["caso"], color=GRIGIO, fontsize=11, va="center")
    axb.text(0.02, 0.975, T["sub_b"].format(nr=len(G), nc=int(G.n_coppie.sum())),
             transform=axb.transAxes, color=GRIGIO, fontsize=11.5, va="top")
    axb.set_yticks([0, 1])
    axb.set_yticklabels([T["y_b"][1], T["y_b"][0]], fontsize=12.5)
    axb.set_ylim(-0.7, 1.85)
    axb.set_xlim(0.2, 0.95)
    axb.set_xlabel(T["xlab_b"], fontsize=13.5)
    axb.tick_params(axis="x", labelsize=12)
    axb.set_title(T["tit_b"], fontsize=14, loc="left", pad=10)
    for s in ("top", "right"):
        axb.spines[s].set_visible(False)
    fig.text(0.012, 0.455, "b", fontsize=19, fontweight="bold", va="center")

    # ---- pannello c -------------------------------------------------------
    axc = fig.add_subplot(gs[1, 1])
    axc.barh(1, QUOTA_VERIFICATI, color=BLU, edgecolor=BLU, height=0.42)
    axc.barh(1, 100 - QUOTA_VERIFICATI, left=QUOTA_VERIFICATI, color="white",
             edgecolor=BLU, hatch="///", height=0.42)
    axc.barh(0, 100, color=ARANCIO, edgecolor=ARANCIO, height=0.42)
    axc.text(QUOTA_VERIFICATI / 2, 1, T["barre"][0], color="white", fontsize=11.5,
             ha="center", va="center")
    axc.text(QUOTA_VERIFICATI + (100 - QUOTA_VERIFICATI) / 2, 1, T["barre"][1],
             color="#2F4F7F", fontsize=11.5, ha="center", va="center")
    axc.text(50, 0, T["barre"][2], color="white", fontsize=11.5,
             ha="center", va="center")
    axc.set_yticks([0, 1])
    axc.set_yticklabels([T["y_c"][1], T["y_c"][0]], fontsize=12)
    axc.set_ylim(-0.7, 1.85)
    axc.set_xlim(0, 100)
    axc.set_xticks([0, 50, 100])
    axc.set_xlabel(T["xlab_c"], fontsize=13.5)
    axc.tick_params(axis="x", labelsize=12)
    axc.set_title(T["tit_c"], fontsize=14, loc="left", pad=12)
    for s in ("top", "right"):
        axc.spines[s].set_visible(False)
    fig.text(0.565, 0.455, "c", fontsize=19, fontweight="bold", va="center")

    mw = stats.mannwhitneyu(A.AUROC_ligandbased_scaffold.dropna(),
                            G.AUROC_scaffold.dropna()).pvalue
    fig.text(0.985, 0.012,
             T["piede"].format(a=intero(COPPIE_NON_RESPONSIVE, lingua),
                               b=intero(NON_AGONISTI_GUSTO, lingua),
                               o=num(A.AUROC_ligandbased_scaffold.median(), lingua),
                               g=num(G.AUROC_scaffold.median(), lingua),
                               p=num(float(mw), lingua)),
             color=GRIGIO, fontsize=11, ha="right", va="bottom", linespacing=1.5)
    return fig


# ----------------------------------------------------------- figure supplementari
#
# Le supplementari del deposito sono in italiano soltanto, e qui restano tali.

# Etichette brevi dei recettori. I nomi per esteso stanno in
# strutture_sperimentali.csv; queste sono le abbreviazioni usate nelle figure, che
# sono una scelta di presentazione e non un dato.
ETICHETTA_RECETTORE = {
    "9W45": "mOr1d2", "8UYQ": "consOR4", "8F76": "OR51E2", "8HTI": "consOR52c",
    "9WG4": "OR52cs", "8UXY": "consOR1", "9LKB": "mOr5v1", "9LKD": "mOr5v1",
    "8UY0": "consOR2", "9LE2": "bmOR6A2", "9LE0": "bmOR6A2", "9LE1": "bmOR6A2",
    "9LDZ": "consOR6", "9LDX": "consOR6", "9LDV": "consOR6", "9LDW": "consOR6",
}
# ordine di presentazione della matrice pubblicata, raggruppato per recettore
ORDINE_MATRICE = ["9W45", "8UYQ", "8F76", "8HTI", "9WG4", "8UXY", "9LKB", "9LKD",
                  "8UY0", "9LE2", "9LE0", "9LE1", "9LDZ", "9LDX", "9LDV", "9LDW"]


def figuraS1(D, lingua="it"):
    m = load(D, "matrice_rmsd.csv")
    m = m[m.tipo != "alphafold"].copy()
    ordine = [p for p in ORDINE_MATRICE if p in set(m.bersaglio)]
    M = m.pivot_table(index="ligando_da", columns="bersaglio",
                      values="rmsd_rango1_A").reindex(index=ordine, columns=ordine)
    lig = m.drop_duplicates("ligando_da").set_index("ligando_da").ligando

    fuori = m[m.tipo == "incrociato"]
    n_ok = int((fuori.rmsd_rango1_A < 2).sum())

    fig = plt.figure(figsize=(14.6, 12.4), dpi=170)
    ax = fig.add_axes([0.135, 0.115, 0.70, 0.80])
    im = ax.imshow(M.values, cmap="viridis_r", vmin=0, vmax=12)
    for i in range(len(ordine)):
        for j in range(len(ordine)):
            v = M.values[i, j]
            if not np.isfinite(v):
                continue
            ax.text(j, i, f"{v:.1f}".replace(".", ","),
                    ha="center", va="center", fontsize=10.5,
                    color="black" if v < 6.5 else "white",
                    fontweight="bold" if v < 2 else "normal")
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                                   edgecolor="red", lw=2.0))
    ax.set_xticks(range(len(ordine)))
    ax.set_xticklabels([f"{p}\n{ETICHETTA_RECETTORE.get(p, p)}" for p in ordine],
                       fontsize=10, rotation=90)
    ax.set_yticks(range(len(ordine)))
    ax.set_yticklabels([f"{ETICHETTA_RECETTORE.get(p, p)} \u00b7 {lig.get(p, '')}"
                        for p in ordine], fontsize=10.5)
    ax.set_xlabel("Struttura bersaglio in cui si esegue il docking "
                  "(tasca che definisce la scatola)", fontsize=13)
    ax.set_ylabel("Odorante docciato, con il recettore da cui proviene la posa "
                  "sperimentale", fontsize=13)
    ax.set_title("Una struttura sperimentale di un altro recettore raramente "
                 "riproduce la posa:\nsolo " + str(n_ok) + " caselle fuori diagonale su "
                 + str(len(fuori)) + " scendono sotto 2 \u00c5",
                 fontsize=14, loc="left", pad=14)
    ax.set_xticks(np.arange(-0.5, len(ordine)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ordine)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)

    cax = fig.add_axes([0.875, 0.30, 0.022, 0.45])
    cb = fig.colorbar(im, cax=cax, extend="max")
    cb.set_label("RMSD della posa al rango 1 dalla posa cristallografica "
                 "(\u00c5)\nsoglia di successo: 2 \u00c5", fontsize=12)
    fig.text(0.995, 0.075, "bordo rosso = ridocking (diagonale)\n"
                           "grassetto = RMSD < 2 \u00c5",
             color=GRIGIO, fontsize=11, ha="right")
    return fig


def modelli_rappresentativi(D):
    """I 1.643 modelli su cui si misura la qualita': modello presente, segmenti
    individuati, voce rappresentativa del recettore e sequenza non frammentaria."""
    Q = load(D, "qualita_alphafold.csv")
    return Q[(Q.af_status == "ok") & (Q.segmenti_validi == True)
             & (Q.is_representative == True) & (Q.is_fragment != True)].copy()


def figuraS4(D, lingua="it"):
    Q = modelli_rappresentativi(D)
    regioni = [("globale", "global_plddt", BLU_SCURO), ("TM", "plddt_TM", BLU_SCURO),
               ("ECL1", "plddt_ECL1", BLU_CHIARO), ("ECL2", "plddt_ECL2", BLU_CHIARO),
               ("ECL3", "plddt_ECL3", ARANCIO)]
    sotto = 100 * (Q.plddt_ECL3 < 70).mean()

    fig = plt.figure(figsize=(13.0, 6.5), dpi=175)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.0],
                  left=0.085, right=0.975, top=0.845, bottom=0.135, wspace=0.26)

    ax = fig.add_subplot(gs[0, 0])
    dati = [Q[c].dropna().values for _, c, _ in regioni]
    bp = ax.boxplot(dati, widths=0.52, showfliers=False, patch_artist=True,
                    medianprops=dict(color="black", lw=2.0),
                    whiskerprops=dict(color="black", lw=1.3),
                    capprops=dict(color="black", lw=1.3))
    for patch, (_, _, col) in zip(bp["boxes"], regioni):
        patch.set_facecolor(col)
        patch.set_edgecolor(col)
    ax.axhline(70, color=GRIGIO, ls=":", lw=1.8)
    ax.text(0.55, 71, "soglia di affidabilita\u0300", color=GRIGIO, fontsize=12)
    ax.set_xticklabels([r[0] for r in regioni], fontsize=12)
    ax.set_ylim(40, 100)
    ax.set_ylabel("pLDDT", fontsize=13)
    ax.set_title("L'ansa extracellulare 3 e\u0300 la regione debole\ndei modelli ("
                 + num(sotto, "it", 0) + "% sotto soglia)", fontsize=14, loc="left", pad=12)
    pulisci(ax)

    axb = fig.add_subplot(gs[0, 1])
    d = Q[Q.plddt_TM.notna() & Q.plddt_ECL3.notna()]
    specie = [("Mus musculus", "topo", "#D9D9D9", 26, 0.75),
              ("Homo sapiens", "uomo", BLU, 30, 0.72)]
    for sp, et, col, dim, al in specie:
        q = d[d.species == sp]
        axb.scatter(q.plddt_TM, q.plddt_ECL3, s=dim, color=col, alpha=al,
                    linewidths=0, label=f"{et} (n={len(q)})")
    axb.axhline(70, color=GRIGIO, ls=":", lw=1.8)
    axb.set_xlabel("pLDDT transmembrana", fontsize=13)
    axb.set_ylabel("pLDDT ECL3", fontsize=13)
    axb.set_title("Eliche affidabili, anse no", fontsize=14, loc="center", pad=12)
    leg = axb.legend(fontsize=12, loc="lower right", frameon=False,
                     handletextpad=0.6, labelspacing=0.7)
    for h in leg.legend_handles:
        h.set_sizes([70])
    pulisci(axb)

    lettera(fig, 0.012, 0.955, "a")
    lettera(fig, 0.520, 0.955, "b")
    return fig


def figuraS2(D, lingua="it"):
    T = load(D, "confronto_a_tre.csv").sort_values("rmsd_struttura_propria_A",
                                                   ascending=False).reset_index(drop=True)
    af = T[T.rmsd_alphafold_A.notna()]
    peggiore = int((af.rmsd_alphafold_A > af[["rmsd_struttura_propria_A",
                                              "rmsd_miglior_omologo_A"]].max(axis=1)).sum())
    entro = int((af.rmsd_alphafold_A < 2).sum())

    fig = plt.figure(figsize=(14.6, 10.2), dpi=170)
    ax = fig.add_axes([0.305, 0.235, 0.565, 0.655])
    for i, r in T.iterrows():
        v = [x for x in (r.rmsd_struttura_propria_A, r.rmsd_miglior_omologo_A,
                         r.rmsd_alphafold_A) if np.isfinite(x)]
        ax.plot([min(v), max(v)], [i, i], color="#CCCCCC", lw=2.0, zorder=1)
        ax.scatter(r.rmsd_miglior_omologo_A, i, s=130, marker="s",
                   facecolors="none", edgecolors=VERDE_SCURO, linewidths=2.0, zorder=3)
        ax.scatter(r.rmsd_struttura_propria_A, i, s=150, color=BLU_NOTTE, zorder=4)
        if np.isfinite(r.rmsd_alphafold_A):
            ax.scatter(r.rmsd_alphafold_A, i, s=165, marker="^", color=ARANCIO, zorder=5)
        else:
            ax.text(1.012, i, "n.d.", transform=ax.get_yaxis_transform(),
                    color=ARANCIO, fontsize=12, va="center")
    ax.axvline(2, color="red", ls="--", lw=2.0, zorder=2)
    ax.text(2.12, -0.95, "successo < 2 \u00c5", color="red", fontsize=13, va="center")
    ax.set_yticks(range(len(T)))
    ax.set_yticklabels([f"{r.recettore} \u00b7 {r.ligando}  ({r.pdb_nativo})"
                        for r in T.itertuples()], fontsize=11.5)
    ax.set_ylim(-1.4, len(T) - 0.4)
    ax.set_xlim(0, 15.2)
    ax.set_xlabel("RMSD della posa al rango 1 dalla posa cristallografica "
                  "(\u00c5)   \u2014   piu\u0300 basso = meglio", fontsize=15)
    ax.set_title(f"Nessuno dei {len(af)} modelli AlphaFold riproduce la posa entro 2 \u00c5,\n"
                 f"e in {peggiore} casi su {len(af)} e\u0300 il peggiore dei tre",
                 fontsize=15, loc="left", pad=16)
    assert entro == 0, "un modello AlphaFold scende sotto 2 A: il titolo non vale piu'"
    pulisci(ax)
    ax.spines["left"].set_visible(True)

    fig.text(0.885, 0.925, "recettore consenso sintetico:\nnessun modello AF",
             color=ARANCIO, fontsize=12.5, ha="center", va="top")
    voci = [plt.Line2D([], [], ls="", marker="o", ms=12, color=BLU_NOTTE,
                       label="la sua propria struttura sperimentale (ridocking)"),
            plt.Line2D([], [], ls="", marker="s", ms=12, markerfacecolor="none",
                       markeredgecolor=VERDE_SCURO, markeredgewidth=2.0,
                       label="la migliore struttura sperimentale di un altro recettore"),
            plt.Line2D([], [], ls="", marker="^", ms=13, color=ARANCIO,
                       label="il modello AlphaFold del recettore stesso")]
    fig.legend(handles=voci, loc="lower center", bbox_to_anchor=(0.52, 0.005),
               frameon=False, fontsize=13.5, labelspacing=0.75, handletextpad=0.8)
    return fig


# Le sette funzioni di punteggio: nome, colonna, verso (1 = piu' basso e' meglio).
FUNZIONI_RESCORING = [("Vina", "vina", 1), ("Vinardo", "vinardo", 1),
                      ("AutoDock4", "ad4_scoring", 1), ("dkoes", "dkoes_scoring", 1),
                      ("dkoes\nrapido", "dkoes_fast", 1),
                      ("gnina\nCNNscore", "cnn_score", -1),
                      ("gnina\nCNNaffinity", "cnn_affinity", -1)]


def pose_con_cnn(D):
    """Unisce i punteggi empirici e quelli della rete neurale posa per posa.
    La chiave e' <ligando>__<bersaglio>_s<seme> piu' il numero della posa; in
    gnina_tutte.csv manca l'estensione .sdf che rescoring_pose.csv porta."""
    P = load(D, "rescoring_pose.csv")
    G = load(D, "gnina_tutte.csv")
    sentinelle = ("RESCORING_COMPLETO", "COMPLETO")
    P = P[~P.file.isin(sentinelle)].copy()
    G = G[~G.file.isin(sentinelle)].copy()
    P["base"] = P.file.str.replace(r"\.sdf$", "", regex=True)
    M = P.merge(G[["file", "posa", "cnn_score", "cnn_affinity"]]
                .rename(columns={"file": "base"}), on=["base", "posa"], how="left")
    M["job"] = M.ligando + "|" + M.bersaglio + "|" + M.seme.astype(str)
    return M


def successi_per_funzione(sotto):
    """Per ogni funzione sceglie la posa col punteggio migliore in ogni job e
    dice se sta sotto 2 A. Restituisce una serie booleana indicizzata sul job."""
    fuori = {}
    for nome, col, verso in FUNZIONI_RESCORING:
        idx = (sotto[col] * verso).groupby(sotto.job).idxmin()
        fuori[nome] = sotto.loc[idx].set_index("job").rmsd_A.lt(2)
    return fuori


def figuraS5(D, lingua="it"):
    M = pose_con_cnn(D)
    sperimentali = set(M.ligando)
    rid = M[M.ligando == M.bersaglio]
    inc = M[M.bersaglio.isin(sperimentali) & (M.ligando != M.bersaglio)]
    s_rid, s_inc = successi_per_funzione(rid), successi_per_funzione(inc)
    tetto = 100 * rid.groupby("job").rmsd_A.min().lt(2).mean()
    a, b = s_inc["gnina\nCNNscore"].align(s_inc["Vina"])
    nb, nc = int((a & ~b).sum()), int((~a & b).sum())
    pmc = stats.binomtest(nb, nb + nc, 0.5).pvalue
    volte = s_inc["gnina\nCNNscore"].sum() / max(1, s_inc["Vina"].sum())

    fig = plt.figure(figsize=(15.4, 5.8), dpi=175)
    gs = GridSpec(1, 2, figure=fig, left=0.065, right=0.985, top=0.80,
                  bottom=0.145, wspace=0.20)

    for k, (succ, tit) in enumerate([
            (s_rid, "Ridocking: la rete neurale e\u0300 la migliore,\n"
                    "ma il divario col tetto resta"),
            (s_inc, f"Docking incrociato: {volte:.0f} volte meglio di Vina")]):
        ax = fig.add_subplot(gs[0, k])
        nomi = [n for n, _, _ in FUNZIONI_RESCORING]
        pct = [100 * succ[n].mean() for n in nomi]
        col = [ROSSO if n.startswith("gnina") else GRIGIO for n in nomi]
        ax.bar(range(len(nomi)), pct, color=col, width=0.62)
        for i, v in enumerate(pct):
            ax.text(i, v + max(pct) * 0.022, f"{v:.1f}", ha="center", fontsize=12.5)
        if k == 0:
            ax.axhline(tetto, color=BLU, ls="--", lw=2.4)
            ax.text(len(nomi) - 0.55, tetto + 1.4,
                    f"tetto: {num(tetto, 'it', 1)}%", color=BLU, fontsize=12.5, ha="right")
            ax.set_ylim(0, tetto * 1.16)
        else:
            ax.text(0.5, 0.95, f"McNemar {p_potenza(pmc, 'it')}", transform=ax.transAxes,
                    color=GRIGIO, fontsize=13, ha="center", va="top")
            ax.set_ylim(0, max(pct) * 1.32)
        ax.set_xticks(range(len(nomi)))
        ax.set_xticklabels(nomi, fontsize=11)
        ax.set_ylabel("posa corretta al rango 1 (%)", fontsize=13)
        ax.set_title(tit, fontsize=14, loc="left", pad=12)
        pulisci(ax)

    lettera(fig, 0.010, 0.945, "a")
    lettera(fig, 0.525, 0.945, "b")
    return fig


def figuraS6(D, lingua="it"):
    B = load(D, "benchmark30_docking.csv").sort_values("AUROC_appaiato")
    C = load(D, "confronto_docking_vs_ligandbased.csv")
    sig = int(B.significativo_FDR_5pct.sum())

    fig = plt.figure(figsize=(14.4, 7.4), dpi=175)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.0], left=0.075,
                  right=0.985, top=0.835, bottom=0.215, wspace=0.26)

    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(B))
    for i, r in enumerate(B.itertuples()):
        ax.plot([i, i], [r.AUROC_non_appaiato, r.AUROC_appaiato],
                color="#DDDDDD", lw=2.2, zorder=1)
    ax.scatter(x, B.AUROC_non_appaiato, s=85, color="#BBC3CE", zorder=2,
               label="controlli non appaiati")
    ax.scatter(x, B.AUROC_appaiato, s=85, color=BLU_NOTTE, zorder=3,
               label="appaiati e validati")
    ax.axhline(0.5, color=GRIGIO, ls=":", lw=1.8)
    ax.set_xticks(x)
    ax.set_xticklabels(B.recettore, rotation=60, ha="right", fontsize=9.5)
    ax.set_ylim(0.28, 0.9)
    ax.set_ylabel("AUROC del docking", fontsize=13)
    # i due valori hanno denominatori diversi: appaiare i controlli richiede negativi
    # validati, che esistono per 20 recettori dei 30. Il titolo lo dice invece di tacerlo.
    n_app = int(B.AUROC_appaiato.notna().sum())
    ax.set_title(f"{len(B)} recettori, nessuno significativo dopo correzione FDR\n"
                 f"(mediana {num(B.AUROC_non_appaiato.median(), 'it')} su {len(B)} non "
                 f"appaiati, {num(B.AUROC_appaiato.median(), 'it')} su {n_app} appaiati)",
                 fontsize=13.5, loc="left", pad=12)
    assert sig == 0, "un recettore supera la correzione FDR: il titolo non vale piu'"
    ax.legend(fontsize=12, frameon=False, loc="upper left", handletextpad=0.4)
    pulisci(ax)

    axb = fig.add_subplot(gs[0, 1])
    w = stats.wilcoxon(C.AUROC_docking, C.AUROC_ligand_scaffold, method="exact")
    axb.plot([0.1, 0.95], [0.1, 0.95], color=GRIGIO, ls="--", lw=1.8, zorder=1)
    axb.axhline(0.5, color=GRIGIO, ls=":", lw=1.4, zorder=1)
    axb.axvline(0.5, color=GRIGIO, ls=":", lw=1.4, zorder=1)
    axb.scatter(C.AUROC_docking, C.AUROC_ligand_scaffold, s=95, color=BLU_NOTTE, zorder=3)
    scarti = [(11, 3), (-11, -5), (12, -4)]
    for k, r in enumerate(C.nlargest(3, "AUROC_ligand_scaffold").itertuples()):
        dx, dy = scarti[k]
        axb.annotate(r.recettore, (r.AUROC_docking, r.AUROC_ligand_scaffold),
                     textcoords="offset points", xytext=(dx, dy), color=ARANCIO,
                     ha="right" if dx < 0 else "left", fontsize=12)
    axb.text(0.115, 0.935, "ligand-based meglio", color=GRIGIO, fontsize=12)
    axb.set_xlim(0.1, 0.95)
    axb.set_ylim(0.1, 0.98)
    axb.set_xlabel("AUROC docking su AlphaFold", fontsize=14)
    axb.set_ylabel("AUROC ligand-based\n(split per scaffold)", fontsize=14)
    axb.set_title("Nessuno dei due metodi domina\n(mediane "
                  + num(C.AUROC_docking.median(), "it") + " e "
                  + num(C.AUROC_ligand_scaffold.median(), "it") + "; p = "
                  + num(w.pvalue, "it") + ")", fontsize=14, loc="center", pad=12)
    pulisci(axb)

    lettera(fig, 0.010, 0.955, "a")
    lettera(fig, 0.545, 0.955, "b")
    return fig


PERIODI = [("pre2025", "pre-2025", ARANCIO), ("post2025", "2025-2026", BLU_NOTTE)]


def figuraS7(D, lingua="it"):
    P = load(D, "pannello_esteso_rmsd_per_complesso.csv")
    P = P[(P.stato == "ok") & (P.nel_pilota == True)].copy()
    M = load(D, "matrice_rmsd.csv")
    k = int((P.rmsd_rango1_A < 2).sum())

    def tasso(tipo):
        s = M[M.tipo == tipo].drop_duplicates(["ligando_da", "bersaglio"])
        return 100 * (s.rmsd_rango1_A < 2).mean(), len(s)

    rid, n_rid = tasso("ridocking")
    inc, n_inc = tasso("incrociato")
    alf, n_alf = tasso("alphafold")

    fig = plt.figure(figsize=(13.8, 11.0), dpi=170)
    gs = GridSpec(2, 2, figure=fig, left=0.095, right=0.975, top=0.925,
                  bottom=0.075, hspace=0.42, wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    barre = [("Boltz-2\nco-folding", 100 * k / len(P), len(P), VERDE),
             ("docking nella\nstruttura vera", rid, n_rid, BLU_NOTTE),
             ("docking\nincrociato", inc, n_inc, GRIGIO_BARRA),
             ("docking su\nAlphaFold", alf, n_alf, ARANCIO)]
    ax.bar(range(4), [b[1] for b in barre], color=[b[3] for b in barre], width=0.6)
    for i, b in enumerate(barre):
        ax.text(i, b[1] + 0.8, num(b[1], "it", 1), ha="center", fontsize=13)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{b[0]}\n(n={b[2]})" for b in barre], fontsize=11.5)
    ax.set_ylim(0, max(b[1] for b in barre) * 1.22)
    ax.set_ylabel("pose corrette al primo posto (%)", fontsize=13)
    ax.set_title("Il co-folding eguaglia il docking\nnella struttura sperimentale vera",
                 fontsize=14, loc="left", pad=12)
    pulisci(ax)

    axb = fig.add_subplot(gs[0, 1])
    o = P.sort_values("rmsd_rango1_A")
    colori = {c: col for c, _, col in PERIODI}
    axb.barh(range(len(o)), o.rmsd_rango1_A,
             color=[colori.get(x, GRIGIO) for x in o.periodo], height=0.66)
    axb.axvline(2, color=GRIGIO, ls="--", lw=1.8)
    axb.text(2.4, len(o) - 0.4, "soglia 2 \u00c5", color=GRIGIO, fontsize=11.5)
    axb.set_yticks(range(len(o)))
    axb.set_yticklabels(o.pdb_id, fontsize=11)
    axb.set_ylim(-0.7, len(o) - 0.1)
    axb.set_xlabel("RMSD al rango 1 (\u00c5)", fontsize=14)
    axb.set_title(f"{intero(k, 'it').capitalize()} complessi su "
                  f"{intero(len(P), 'it')}\nsotto 2 \u00c5", fontsize=14, loc="left", pad=12)
    axb.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=col, label=et)
                        for _, et, col in PERIODI],
               fontsize=12, frameon=False, loc="center right")
    pulisci(axb)

    axc = fig.add_subplot(gs[1, 0])
    for key, et, col in PERIODI:
        q = P[P.periodo == key]
        axc.scatter(q.confidence_score, q.rmsd_rango1_A, s=95, color=col,
                    alpha=0.9, linewidths=0, label=et)
    axc.axhline(2, color=GRIGIO, ls="--", lw=1.8)
    r = stats.spearmanr(P.confidence_score, P.rmsd_rango1_A)
    segno = "\u2212" if r.statistic < 0 else ""
    axc.text(0.47, 0.60, f"\u03c1 = {segno}{num(abs(r.statistic), 'it')}\n"
                         f"p = {num(r.pvalue, 'it', 4)}",
             transform=axc.transAxes, fontsize=13)
    axc.set_xlabel("confidenza del modello", fontsize=14)
    axc.set_ylabel("RMSD al rango 1 (\u00c5)", fontsize=14)
    axc.set_title("La confidenza segnala il fallimento\n(il pLDDT di AlphaFold no)",
                  fontsize=14, loc="left", pad=12)
    axc.legend(fontsize=12, frameon=False, loc="upper right")
    pulisci(axc)

    axd = fig.add_subplot(gs[1, 1])
    gruppi = [P[P.periodo == key].rmsd_rango1_A.values for key, _, _ in PERIODI]
    bp = axd.boxplot(gruppi, widths=0.5, showfliers=False, patch_artist=True,
                     medianprops=dict(color="black", lw=2.0))
    for patch, (_, _, col) in zip(bp["boxes"], PERIODI):
        patch.set_facecolor(col)
        patch.set_edgecolor(col)
    rng = np.random.default_rng(SEME)
    for i, g in enumerate(gruppi):
        axd.scatter(1 + i + rng.uniform(-0.1, 0.1, len(g)), g, s=55,
                    color="#555555", alpha=0.65, linewidths=0, zorder=3)
    axd.axhline(2, color=GRIGIO, ls="--", lw=1.8)
    u = stats.mannwhitneyu(gruppi[0], gruppi[1])
    axd.set_xticklabels([f"{et}\n(n={len(g)})" for (_, et, _), g in zip(PERIODI, gruppi)],
                        fontsize=12)
    axd.set_ylabel("RMSD al rango 1 (\u00c5)", fontsize=14)
    axd.set_title("Divario coerente con memorizzazione,\nma non significativo (p = "
                  + num(u.pvalue, "it", 3) + ")", fontsize=14, loc="left", pad=12)
    pulisci(axd)

    lettera(fig, 0.012, 0.965, "a")
    lettera(fig, 0.508, 0.965, "b")
    lettera(fig, 0.012, 0.490, "c")
    lettera(fig, 0.508, 0.490, "d")
    return fig


def figuraS8(D, lingua="it"):
    C = load(D, "chai_confronto_confronto.csv")
    ok_b, ok_c = C.rmsd_rango1_A_boltz < 2, C.rmsd_rango1_A_chai < 2
    nb, nc = int((ok_b & ~ok_c).sum()), int((~ok_b & ok_c).sum())
    pmc = stats.binomtest(nb, nb + nc, 0.5).pvalue

    fig = plt.figure(figsize=(16.4, 5.4), dpi=175)
    gs = GridSpec(1, 3, figure=fig, left=0.055, right=0.985, top=0.855,
                  bottom=0.165, wspace=0.26)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot([0.4, 30], [0.4, 30], color=GRIGIO, ls=":", lw=1.6, zorder=1)
    ax.axhline(2, color="red", ls="--", lw=1.6, zorder=1)
    ax.axvline(2, color="red", ls="--", lw=1.6, zorder=1)
    ax.scatter(C.rmsd_rango1_A_boltz, C.rmsd_rango1_A_chai, s=70, color=BLU,
               alpha=0.85, linewidths=0, zorder=3)
    r = stats.spearmanr(C.rmsd_rango1_A_boltz, C.rmsd_rango1_A_chai)
    ax.text(0.03, 0.955, f"\u03c1 = +{num(r.statistic, lingua)}",
            transform=ax.transAxes, fontsize=13, va="top")
    asse_log(ax, "x")
    asse_log(ax, "y")
    ax.set_xlim(0.4, 30)
    ax.set_ylim(0.4, 30)
    ax.set_xlabel("RMSD Boltz-2 (\u00c5)", fontsize=13)
    ax.set_ylabel("RMSD Chai-1 (\u00c5)", fontsize=13)
    ax.set_title("I due modelli sbagliano su casi diversi", fontsize=14, loc="left", pad=10)
    pulisci(ax)

    axb = fig.add_subplot(gs[0, 1])
    for i, (et, ok, col) in enumerate([("Boltz-2", ok_b, BLU),
                                       ("Chai-1\n(senza ESM)", ok_c, ARANCIO)]):
        k, n = int(ok.sum()), len(ok)
        lo_, hi_ = wilson(k, n)
        axb.bar(i, 100 * k / n, color=col, width=0.56)
        axb.plot([i, i], [100 * lo_, 100 * hi_], color="#444444", lw=2.0)
        axb.text(i, 100 * hi_ + 1.4, f"{num(100 * k / n, lingua, 1)}%",
                 ha="center", fontsize=13)
    axb.text(0.62, 0.95, f"McNemar p = {num(pmc, lingua, 3)}", transform=axb.transAxes,
             color=GRIGIO, fontsize=13, ha="center", va="top")
    axb.set_xticks([0, 1])
    axb.set_xticklabels(["Boltz-2", "Chai-1\n(senza ESM)"], fontsize=12)
    axb.set_ylim(0, 80)
    axb.set_ylabel("posa corretta al rango 1 (%)", fontsize=13)
    axb.set_title(f"Stessi {len(C)} complessi, stessi parametri",
                  fontsize=14, loc="left", pad=10)
    pulisci(axb)

    axc = fig.add_subplot(gs[0, 2])
    serie = [("Chai-1", "aggregate_score", "rmsd_rango1_A_chai", ARANCIO),
             ("Boltz-2", "confidence_score", "rmsd_rango1_A_boltz", "#93A9D0")]
    righe = []
    for et, cx, cy, col in serie:
        axc.scatter(C[cx], C[cy], s=70, color=col, alpha=0.9, linewidths=0, label=et)
        rho = stats.spearmanr(C[cx], C[cy]).statistic
        righe.append(f"{et}  \u03c1 = \u2212{num(abs(rho), lingua)}")
    axc.axhline(2, color=GRIGIO, ls="--", lw=1.6)
    axc.text(0.03, 0.045, "\n".join(righe), transform=axc.transAxes, fontsize=12)
    asse_log(axc, "y")
    axc.set_xlabel("confidenza dichiarata dal modello", fontsize=13)
    axc.set_ylabel("RMSD (\u00c5)", fontsize=13)
    axc.set_title("Entrambi sanno quando sbagliano", fontsize=14, loc="left", pad=10)
    axc.legend(fontsize=12, frameon=False, loc="upper right")
    pulisci(axc)

    lettera(fig, 0.008, 0.945, "a")
    lettera(fig, 0.345, 0.945, "b")
    lettera(fig, 0.672, 0.945, "c")
    return fig


MODELLI_SIMILARITA = [
    ("grezzo", "y ~ sim_ligando_max"),
    ("+ dimensione\nligando", "y ~ sim_ligando_max + n_atomi_pesanti"),
    ("+ famiglia", "y ~ sim_ligando_max + n_atomi_pesanti + C(fam)"),
    ("+ identita\u0300\nrecettore",
     "y ~ sim_ligando_max + n_atomi_pesanti + C(fam) + ident_recettore_max"),
]


def figuraS9(D, lingua="it"):
    import statsmodels.formula.api as smf
    S = load(D, "stratificazione_similarita.csv")
    S = S[S.stato == "ok"].copy()
    P = S[S.post2025 == True].copy()
    P["y"] = np.log(P.rmsd_rango1_A)

    fig = plt.figure(figsize=(14.8, 5.8), dpi=175)
    gs = GridSpec(1, 2, figure=fig, left=0.075, right=0.985, top=0.855,
                  bottom=0.165, wspace=0.30)

    ax = fig.add_subplot(gs[0, 0])
    for _, _, fam, col in FAMIGLIE:
        q = S[S.fam == fam]
        if len(q):
            ax.scatter(q.sim_ligando_max, q.rmsd_rango1_A, s=72, color=col,
                       alpha=0.88, linewidths=0, label=fam)
    ax.axhline(2, color=GRIGIO, ls="--", lw=1.7)
    asse_log(ax, "y")
    ax.set_xlabel("similarita\u0300 col ligando piu\u0300 simile depositato prima del 2025",
                  fontsize=13)
    ax.set_ylabel("RMSD al rango 1 (\u00c5)", fontsize=13)
    ax.set_title("La somiglianza col pre-2025 non predice il successo",
                 fontsize=14, loc="left", pad=10)
    ax.legend(fontsize=11.5, frameon=False, loc="upper left")
    pulisci(ax)

    axb = fig.add_subplot(gs[0, 1])
    righe = []
    for et, formula in MODELLI_SIMILARITA:
        m = smf.ols(formula, data=P).fit()
        righe.append((et, m.params["sim_ligando_max"], m.pvalues["sim_ligando_max"]))
    for i, (et, beta, pv) in enumerate(righe):
        y = len(righe) - 1 - i
        axb.barh(y, beta, color=ROSSO if pv < 0.05 else GRIGIO, height=0.56)
        axb.text(beta + 0.07, y, f"p = {num(pv, lingua, 3)}", color="black",
                 fontsize=12, va="center")
    axb.axvline(0, color="#333333", ls="--", lw=1.8)
    axb.set_yticks(range(len(righe)))
    axb.set_yticklabels([r[0] for r in righe][::-1], fontsize=12)
    axb.set_ylim(-0.75, len(righe) - 0.25)
    axb.set_xlim(min(r[1] for r in righe) * 1.33, 0.30)
    axb.set_xlabel("effetto della similarita\u0300 sull'errore (log RMSD)", fontsize=13)
    axb.set_title("Il segnale sparisce controllando la famiglia",
                  fontsize=14, loc="left", pad=10)
    axb.text(0.03, 0.055, f"solo complessi post-2025 (n = {len(P)})\n"
                          "negativo = piu\u0300 simile \u2192 errore minore",
             transform=axb.transAxes, color=GRIGIO, fontsize=11.5)
    pulisci(axb)
    axb.spines["left"].set_visible(True)

    lettera(fig, 0.008, 0.945, "a")
    lettera(fig, 0.520, 0.945, "b")
    return fig


# S3. Il pannello pubblicato ne aveva cinque: il terzo confrontava, per otto
# recettori umani, l'AUROC del docking sui modelli AlphaFold con quella del solo
# peso molecolare e del solo logP. Nessun file distribuito contiene quei punteggi
# per molecola, e i suoi otto recettori sono gli otto con piu' negativi in
# negativi_validazione.csv, che non porta punteggi. Quel pannello dipende dallo
# stesso insieme di negativi non distribuito del tasso di validazione del 65%, e
# qui non viene inventato: restano i quattro pannelli che i dati reggono.

def auroc_contro_descrittori(D):
    """AUROC per recettore del punteggio di docking contro i soli descrittori.

    Il pannello che questa funzione alimenta era stato ritirato perche' si riteneva che i
    punteggi per molecola non fossero depositati. Lo sono: `docking_benchmark30.csv` porta
    i 2.282 punteggi per molecola dei 30 recettori del benchmark con controlli non appaiati,
    e massa e logP si ricavano dagli SMILES di `odoranti_molecole_descrittori.csv`.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, Descriptors
    from sklearn.metrics import roc_auc_score
    RDLogger.DisableLog("rdApp.*")

    B = load(D, "docking_benchmark30.csv").dropna(subset=["score"])
    O = load(D, "odoranti_molecole_descrittori.csv").set_index("mol_key")
    smiles = O.isomeric_smiles.to_dict()

    def descrittori(chiave):
        s = smiles.get(chiave)
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            return np.nan, np.nan
        return Descriptors.MolWt(m), Crippen.MolLogP(m)

    calcolati = {k: descrittori(k) for k in B.molecule_key.unique()}
    B = B.assign(
        y=(B.status == "active").astype(int),
        mw=[calcolati[k][0] for k in B.molecule_key],
        clogp=[calcolati[k][1] for k in B.molecule_key],
    )

    righe = []
    for rec, g in B.groupby("receptor"):
        if g.y.nunique() < 2:
            continue
        riga = {"recettore": rec, "n": len(g),
                "docking": roc_auc_score(g.y, -g.score)}
        for c in ("mw", "clogp"):
            h = g.dropna(subset=[c])
            riga[c] = roc_auc_score(h.y, h[c]) if h.y.nunique() == 2 else np.nan
        righe.append(riga)
    return pd.DataFrame(righe).dropna()


def figuraS3(D, lingua="it"):
    V = load(D, "validazione_docking_OR51E2.csv")
    V = V[V.sistema.str.contains("OR51E2")]
    T = load(D, "tasca_OR51E2_AF_vs_cryoEM.csv").sort_values("RMSD_tutti_atomi_A")
    E = load(D, "enantiomeri_docking_vs_esperimento.csv")

    fig = plt.figure(figsize=(13.2, 16.6), dpi=170)
    gs = GridSpec(3, 2, figure=fig, left=0.095, right=0.975, top=0.946,
                  bottom=0.052, hspace=0.30, wspace=0.34,
                  height_ratios=[1.0, 1.0, 1.72])

    # (a) la posa si riproduce solo nella struttura sperimentale
    ax = fig.add_subplot(gs[0, 0])
    gruppi = [("cryo-EM\nrigido", "sperimentale", "no", BLU_NOTTE),
              ("AlphaFold\nrigido", "AlphaFold", "no", GRIGIO_BARRA),
              ("AlphaFold\nflessibile", "AlphaFold", "si (4 A)", GRIGIO_BARRA)]
    val = []
    for et, rec, fless, col in gruppi:
        q = V[(V.recettore == rec) & (V.catene_laterali_flessibili == fless)]
        val.append((et, q.RMSD_pose1_A.min(), col))
    ax.bar(range(len(val)), [v[1] for v in val], color=[v[2] for v in val], width=0.55)
    for i, v in enumerate(val):
        ax.text(i, v[1] + 0.12, num(v[1], lingua, 2), ha="center", fontsize=13)
    ax.axhline(2, color=ARANCIO, ls="--", lw=2.0)
    ax.text(-0.42, 2.18, "soglia 2 \u00c5", color=ARANCIO, fontsize=12)
    ax.set_xticks(range(len(val)))
    ax.set_xticklabels([v[0] for v in val], fontsize=12)
    ax.set_ylim(0, max(v[1] for v in val) * 1.32)
    ax.set_ylabel("RMSD posa migliore (\u00c5)", fontsize=13)
    ax.set_title("Posa riprodotta solo sulla\nstruttura sperimentale",
                 fontsize=14, loc="left", pad=12)
    pulisci(ax)

    # (b) quali residui della tasca il modello sbaglia
    axb = fig.add_subplot(gs[0, 1])
    col = [ARANCIO_SCURO if v > 3 else "#9BAAC4" for v in T.RMSD_tutti_atomi_A]
    axb.barh(range(len(T)), T.RMSD_tutti_atomi_A, color=col, height=0.66)
    axb.set_yticks(range(len(T)))
    axb.set_yticklabels(T.residuo, fontsize=11.5)
    axb.set_ylim(-0.6, len(T) - 0.4)
    axb.set_xlabel("scostamento dalla\nstruttura attiva (\u00c5)", fontsize=13)
    peggio = T.iloc[-1]
    axb.set_title(f"{peggio.residuo.capitalize()} fuori posizione\nnel modello AlphaFold",
                  fontsize=14, loc="left", pad=12)
    pulisci(axb)

    # (c) delta punteggio contro delta potenza, sulle coppie con entrambi attivi
    axc = fig.add_subplot(gs[1, 0])
    d = E[E.delta_pEC50.notna() & E.delta_score.notna()]
    axc.axhline(0, color=GRIGIO, lw=1.3)
    axc.axvline(0, color=GRIGIO, lw=1.3)
    axc.scatter(d.delta_pEC50, d.delta_score, s=85, color=BLU_NOTTE,
                alpha=0.9, linewidths=0, zorder=3)
    r = stats.spearmanr(d.delta_pEC50, d.delta_score)
    axc.text(0.04, 0.955, f"\u03c1 = {num(r.statistic, lingua, 3)}    "
                          f"p = {num(r.pvalue, lingua)}\nn = {len(d)}",
             transform=axc.transAxes, fontsize=12.5, va="top")
    axc.set_xlabel("\u0394 pEC50 misurata (A \u2212 B)", fontsize=13)
    axc.set_ylabel("\u0394 punteggio docking\n(A \u2212 B, kcal/mol)", fontsize=13)
    axc.set_title("\u0394 punteggio e \u0394 potenza\nnon sono legati",
                  fontsize=14, loc="left", pad=12)
    pulisci(axc)

    # (d) la chiralita' non viene letta, in nessuno dei sottoinsiemi
    axd = fig.add_subplot(gs[1, 1])
    barre = [(t, E[E.tipo == t]) for t in E.tipo.unique()]
    barre.append(("com-\nplessivo", E))
    for i, (et, q) in enumerate(barre):
        pct = 100 * q.corretto.mean()
        col = BLU_NOTTE if et.startswith("com") else GRIGIO_BARRA
        axd.bar(i, pct, color=col, width=0.56)
        axd.text(i, pct + 2.0, f"{pct:.0f}%", ha="center", fontsize=13)
        axd.text(i, 3.0, f"n={len(q)}", ha="center", fontsize=12,
                 color="white" if col == BLU_NOTTE else GRIGIO)
    axd.axhline(50, color=GRIGIO, ls=":", lw=1.8)
    axd.text(-0.45, 52, "caso", color=GRIGIO, fontsize=12)
    axd.set_xticks(range(len(barre)))
    axd.set_xticklabels([b[0].replace(" ", "\n") for b in barre], fontsize=12)
    axd.set_ylim(0, 100)
    axd.set_ylabel("enantiomero attivo\npredetto (%)", fontsize=13)
    axd.set_title("L'enantiomero attivo non\nviene riconosciuto",
                  fontsize=14, loc="left", pad=12)
    pulisci(axd)

    # (e) il punteggio di docking contro i soli descrittori, recettore per recettore
    axe = fig.add_subplot(gs[2, :])
    R = auroc_contro_descrittori(D)
    R = R.sort_values("docking").reset_index(drop=True)
    y = range(len(R))
    serie = [("docking", BLU, "o", "punteggio di docking"),
             ("mw", ARANCIO_SCURO, "s", "sola massa molecolare"),
             ("clogp", VERDE_SCURO, "^", "solo logP (Crippen)")]
    axe.axvline(0.5, color=GRIGIO, ls=":", lw=1.8, zorder=1)
    axe.text(0.504, len(R) - 0.5, "caso", color=GRIGIO, fontsize=11.5, va="top")
    for i in y:
        v = [R.loc[i, c] for c, _, _, _ in serie]
        axe.plot([min(v), max(v)], [i, i], color=GRIGIO_BARRA, lw=1.6,
                 zorder=2, solid_capstyle="round")
    for col, colore, marcatore, etichetta in serie:
        axe.scatter(R[col], list(y), s=58, color=colore, marker=marcatore,
                    linewidths=0.9, edgecolors="white", zorder=3, label=etichetta)
    axe.set_yticks(list(y))
    axe.set_yticklabels(R.recettore, fontsize=10.5)
    axe.set_ylim(-0.7, len(R) - 0.3)
    basso = min(R[c].min() for c, _, _, _ in serie)
    alto = max(R[c].max() for c, _, _, _ in serie)
    axe.set_xlim(basso - 0.025, alto + 0.025)
    axe.set_xlabel("AUROC per recettore", fontsize=13)
    mediane = {c: R[c].median() for c, _, _, _ in serie}
    pmw = stats.wilcoxon(R.docking, R.mw).pvalue
    plp = stats.wilcoxon(R.docking, R.clogp).pvalue
    axe.set_title(
        f"Il docking non distingue meglio della sola massa, su {len(R)} recettori\n"
        f"mediane: docking {num(mediane['docking'], lingua, 3)}, "
        f"massa {num(mediane['mw'], lingua, 3)}, logP {num(mediane['clogp'], lingua, 3)}  |  "
        f"Wilcoxon appaiato docking contro massa p = {num(pmw, lingua, 2)}, "
        f"contro logP p = {num(plp, lingua, 2)}",
        fontsize=13.5, loc="left", pad=12)
    axe.legend(loc="lower right", fontsize=11.5, frameon=False, handletextpad=0.35)
    pulisci(axe)

    lettera(fig, 0.012, 0.967, "a")
    lettera(fig, 0.520, 0.967, "b")
    lettera(fig, 0.012, 0.686, "c")
    lettera(fig, 0.520, 0.686, "d")
    lettera(fig, 0.012, 0.404, "e")
    return fig


class NonRigenerabile(Exception):
    """La figura non si puo' ridisegnare dai file distribuiti."""


HWHM = 10.0                       # semilarghezza delle lorentziane, cm-1
GRIGLIA = np.arange(0.0, 4000.0001, 1.0)

COPPIE_S10 = [
    ("r_carvone", "plus_carvone", "ENANTIOMERS",
     {"it": ("Enantiomeri: spettri coincidenti",
             "(R)-carvone", "(S)-carvone (immagine speculare)"),
      "en": ("Enantiomers: coincident spectra",
             "(R)-carvone", "(S)-carvone (mirror image)")}, []),
    ("l_muscone", "muscone_d30", "DEUTERATED_ISOTOPOLOGUES",
     {"it": ("Isotopologhi: le bande C-H traslano a ~2200 cm$^{-1}$",
             "muscone", "muscone-d30"),
      "en": ("Isotopologues: the C-H bands move to ~2200 cm$^{-1}$",
             "muscone", "muscone-d30")},
     [(2000, 2350, {"it": "finestra C-D", "en": "C-D window"})]),
    ("citralva", "citral", "ISOSTERES",
     {"it": ("Isosteri nitrile/aldeide: bande C$\\equiv$N e C=O distinte",
             "citralva (nitrile)", "citrale (aldeide)"),
      "en": ("Nitrile/aldehyde isosteres: distinct C$\\equiv$N and C=O bands",
             "citralva (nitrile)", "citral (aldehyde)")},
     [(1630, 1800, {"it": "C=O", "en": "C=O"}),
      (2150, 2350, {"it": "C$\\equiv$N", "en": "C$\\equiv$N"})]),
]


def spettro_allargato(S, specie):
    """Spettro IR allargato con lorentziane di semilarghezza HWHM, sulla griglia 0-4000."""
    g = S[S.specie == specie]
    if g.empty:
        raise NonRigenerabile(
            f"la specie {specie} non e' in spettri_sei_specie.csv. Il file si rigenera con "
            "Scripts/spettri_xtb.py, che ha bisogno dell'eseguibile xtb.")
    y = np.zeros_like(GRIGLIA)
    for f, i in zip(g.frequenza_cm1.values, g.intensita_km_mol.values):
        y += i * HWHM ** 2 / ((GRIGLIA - f) ** 2 + HWHM ** 2)
    return y


def distanza_coseno(S, a, b):
    """1 - coseno fra i due spettri allargati, sull'intervallo 0-4000 cm-1."""
    x, y = spettro_allargato(S, a), spettro_allargato(S, b)
    # normalizzate prima del prodotto: il coseno non cambia e si evita che le intensita'
    # in km/mol, moltiplicate per la lorentziana, saturino il prodotto scalare
    x, y = x / x.max(), y / y.max()
    # np.sum invece di @: su alcune BLAS il prodotto scalare alza bandiere di
    # virgola mobile spurie su array lunghi, pur restituendo il valore giusto
    num = float(np.sum(x * y))
    return 1.0 - num / float(np.sqrt(np.sum(x * x)) * np.sqrt(np.sum(y * y)))


def figuraS10(D, lingua="it"):
    S = load(D, "spettri_sei_specie.csv")

    T = {"it": {"sopra": "GFN2-xTB armonico, lorentziane HWHM 10 cm$^{-1}$; "
                         "un conformero per specie",
                "y": "intensit\u00e0 IR normalizzata (membro B ribaltato in basso)",
                "x": "numero d'onda (cm$^{-1}$)"},
         "en": {"sopra": "harmonic GFN2-xTB, Lorentzians HWHM 10 cm$^{-1}$; "
                         "one conformer per species",
                "y": "normalised IR intensity (member B flipped downwards)",
                "x": "wavenumber (cm$^{-1}$)"}}[lingua]

    fig = plt.figure(figsize=(12.6, 13.0), dpi=170)
    gs = GridSpec(3, 1, figure=fig, left=0.155, right=0.985, top=0.925,
                  bottom=0.062, hspace=0.33)
    fig.text(0.017, 0.972, T["sopra"], fontsize=13, color=GRIGIO)

    for k, (a, b, _fam, testi, bande) in enumerate(COPPIE_S10):
        ax = fig.add_subplot(gs[k, 0])
        titolo, eta, etb = testi[lingua]
        for x0, x1, nome in bande:
            ax.axvspan(x0, x1, color="#F0F0F0", zorder=0)
            ax.text((x0 + x1) / 2, 1.22, nome[lingua], ha="center", va="top",
                    fontsize=11.5, color=GRIGIO)
        ya = spettro_allargato(S, a)
        yb = spettro_allargato(S, b)
        ax.axhline(0, color=GRIGIO, lw=1.0, zorder=1)
        ax.plot(GRIGLIA, ya / ya.max(), color=BLU_NOTTE, lw=1.7, zorder=3)
        ax.plot(GRIGLIA, -yb / yb.max(), color=ARANCIO_SCURO, lw=1.7, zorder=3)
        ax.text(0.995, 0.90, eta, transform=ax.transAxes, ha="right",
                color=BLU_NOTTE, fontsize=13.5)
        ax.text(0.995, 0.08, etb, transform=ax.transAxes, ha="right",
                color=ARANCIO_SCURO, fontsize=13.5)
        d = distanza_coseno(S, a, b)
        valore = f"{d:.0e}".replace("e-", r" \times 10^{-") + "}"
        etichetta = ("$1-\\cos$ = $" + valore + "$") if d < 1e-3 else \
                    ("1-cos = " + num(d, lingua, 2))
        ax.set_title(f"{titolo} ({etichetta})", fontsize=14.5, loc="left", pad=12)
        ax.set_xlim(0, 4000)
        ax.set_ylim(-1.33, 1.33)
        ax.set_yticks([-1, 0, 1])
        ax.set_yticklabels(["1", "0", "1"], fontsize=12)
        ax.tick_params(axis="x", labelsize=12)
        if k < 2:
            ax.set_xticklabels([])
        pulisci(ax)
        lettera(fig, 0.012, 0.945 - 0.305 * k, "abc"[k])

    fig.axes[-1].set_xlabel(T["x"], fontsize=13.5)
    fig.text(0.072, 0.50, T["y"], rotation=90, va="center", fontsize=13.5)
    return fig


FIGURE = {}
BILINGUE = set()


def grafico_sommario(D, lingua="en"):
    """Abstract grafico, 920 x 300 pixel come chiede la rivista. Ripete le
    cinque barre del pannello (a) della Figura 1, dagli stessi file."""
    c = load(D, "analisi_combinata_dati.csv")
    p52 = load(D, "pannello_esteso_rmsd_per_complesso.csv")
    p52 = p52[p52.stato == "ok"].copy()
    m = load(D, "matrice_rmsd.csv")
    rid = m[m.tipo == "ridocking"].copy()
    rid["pdb_id"] = rid.bersaglio.astype(str).str[:4]
    acc = rid.merge(c[["pdb_id", "rmsd_rango1_A"]], on="pdb_id", how="inner",
                    suffixes=("_dock", "_cof"))
    dock_ok, cof_ok = acc.rmsd_rango1_A_dock < 2, acc.rmsd_rango1_A_cof < 2
    tetto = 100 * (acc.rmsd_min_A < 2).mean()
    incr, af = m[m.tipo == "incrociato"], m[m.tipo == "alphafold"]
    barre = [
        ("co-folding from sequence", int((p52.rmsd_rango1_A < 2).sum()), len(p52), BLU_SCURO),
        ("co-folding, the same 16", int(cof_ok.sum()), len(acc), BLU_CHIARO),
        ("docking into the true structure", int(dock_ok.sum()), len(acc), NERO),
        ("cross-docking into a homologue", int((incr.rmsd_rango1_A < 2).sum()), len(incr),
         GRIGIO_BARRA),
        ("docking into the AlphaFold model", int((af.rmsd_rango1_A < 2).sum()), len(af), "white"),
    ]

    fig = plt.figure(figsize=(9.205, 3.0), dpi=100)   # 920 x 300 pixel esatti
    ax = fig.add_axes([0.255, 0.165, 0.735, 0.655])
    for i, (et, k, n, col) in enumerate(barre):
        y = len(barre) - 1 - i
        pct = 100 * k / n
        lo, hi = wilson(k, n)
        ax.barh(y, pct, color=col, edgecolor="black" if col == "white" else col,
                height=0.46, zorder=2)
        ax.plot([100 * lo, 100 * hi], [y, y], color="black", lw=1.1, zorder=3)
        # etichette incolonnate a destra del tetto, cosi' non lo attraversano
        ax.text(104, y, f"{pct:.1f}%  (n = {n})",
                color=GRIGIO, fontsize=8.5, va="center")
    ax.axvline(tetto, color=BLU_SCURO, ls=":", lw=1.6, zorder=1)
    ax.text(tetto - 1.5, -0.62, f"docking ceiling {tetto:.1f}%", color=BLU_SCURO,
            fontsize=8, ha="right", va="center")
    ax.set_yticks(range(len(barre)))
    ax.set_yticklabels([b[0] for b in barre][::-1], fontsize=8.5)
    ax.set_ylim(-0.9, len(barre) - 0.4)
    ax.set_xlim(0, 136)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlabel("correct pose ranked first (%)", fontsize=9.5, labelpad=2)
    ax.set_title("Without receiving any structure, co-folding matches docking "
                 "into the crystal structure", fontsize=10.5, loc="left", pad=8)
    pulisci(ax)
    return fig


def registra(nome, funzione, bilingue=True):
    FIGURE[nome] = funzione
    if bilingue:
        BILINGUE.add(nome)


registra("1", figura1)
registra("2", figura2)
registra("3", figura3)
registra("4", figura4)
registra("S1", figuraS1, bilingue=False)
registra("S2", figuraS2, bilingue=False)
registra("S3", figuraS3, bilingue=False)
registra("S4", figuraS4, bilingue=False)
registra("S5", figuraS5, bilingue=False)
registra("S6", figuraS6, bilingue=False)
registra("S7", figuraS7, bilingue=False)
registra("S8", figuraS8, bilingue=False)
registra("S9", figuraS9, bilingue=False)
registra("S10", figuraS10, bilingue=False)
registra("GA", grafico_sommario, bilingue=False)


def nome_file(nome, lingua):
    if nome.startswith("S"):
        return None
    return (f"Figure{nome}.png" if lingua == "en" else f"Figura_IT{nome}.png")


def main():
    D, figdir, suppdir = sys.argv[1], sys.argv[2], sys.argv[3]
    tiffdir = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] not in FIGURE else None
    scelti = [a for a in sys.argv[4:] if a in FIGURE]
    nomi = scelti or list(FIGURE)
    for n in nomi:
        if n not in FIGURE:
            print("figura sconosciuta:", n)
            continue
        lingue = ("en", "it") if n in BILINGUE else ("en",)
        for lingua in lingue:
            try:
                fig = FIGURE[n](D, lingua)
            except NonRigenerabile as e:
                print(f"saltata {n}: {e}")
                break
            if n == "GA":
                dest = os.path.join(figdir, "TOC_graphic.png")
            elif n.startswith("S"):
                dest = os.path.join(suppdir, FILE_SUPP[n] + ".png")
            else:
                dest = os.path.join(figdir, nome_file(n, lingua))
            fig.savefig(dest, format="png")
            print("scritto", dest, os.path.getsize(dest) // 1024, "KiB")
            if tiffdir and lingua == "en" and n != "GA":
                base = (FILE_SUPP[n] if n.startswith("S") else f"Figure{n}")
                t = os.path.join(tiffdir, base + ".tiff")
                fig.savefig(t, format="tiff", pil_kwargs={"compression": "tiff_lzw"})
                print("scritto", t)
            plt.close(fig)


FILE_SUPP = {
    "S1": "S1_matrice_docking_incrociato",
    "S2": "S2_confronto_a_tre",
    "S3": "S3_docking_modelli_alphafold",
    "S4": "S4_qualita_alphafold",
    "S5": "S5_rescoring_sette_funzioni",
    "S6": "S6_benchmark_30_recettori",
    "S7": "S7_pannello_pilota",
    "S8": "S8_boltz_vs_chai",
    "S9": "S9_stratificazione_similarita",
    "S10": "S10_spettri_casi_cardine",
}

if __name__ == "__main__":
    main()
