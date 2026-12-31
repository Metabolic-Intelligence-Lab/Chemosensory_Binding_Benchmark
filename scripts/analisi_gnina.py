"""Rescoring con rete neurale convoluzionale (gnina) sulle pose gia' generate.
Confronta CNNscore e CNNaffinity con le cinque funzioni empiriche sul tasso di
successo, e rigenera la tabella del corollario 1 depositata come
`rescoring_gnina.csv`.

Uso: python analisi_gnina.py <gnina_tutte.csv> <rescoring_pose.csv> <prefisso>
Scrive <prefisso>.txt, <prefisso>_pose.csv e <prefisso>_tabella.csv."""
import sys
import numpy as np, pandas as pd
from scipy import stats

SENTINELLE = ("RESCORING_COMPLETO", "COMPLETO")

# nome in tabella -> (colonna del punteggio, verso: +1 se il minimo e' il migliore)
FUNZIONI = [("Vina", "vina", 1), ("Vinardo", "vinardo", 1),
            ("AutoDock4", "ad4_scoring", 1), ("dkoes", "dkoes_scoring", 1),
            ("dkoes rapido", "dkoes_fast", 1),
            ("gnina CNNscore", "cnn_score", -1),
            ("gnina CNNaffinity", "cnn_affinity", -1)]

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k/n; d = 1 + z**2/n
    c = (p + z**2/(2*n))/d
    h = z*np.sqrt(p*(1-p)/n + z**2/(4*n**2))/d
    return (max(0, c-h), min(1, c+h))

def al_rango1(sub, col, verso):
    """Per ogni esecuzione prende la posa col punteggio migliore secondo `col` e
    dice se sta sotto 2 A. Le esecuzioni dove quel punteggio manca escono dal
    denominatore di quella funzione soltanto, non da quello delle altre: gnina
    non ha prodotto punteggi per sei delle dodici esecuzioni AlphaFold, mentre
    le cinque funzioni empiriche le coprono tutte e dodici."""
    v = sub.dropna(subset=[col])
    if v.empty: return pd.Series(dtype=bool)
    idx = (verso * v[col]).groupby(v.esecuzione).idxmin()
    return v.loc[idx].set_index("esecuzione").rmsd_A.lt(2)

def main(gnina_csv, pose_csv, dest):
    g = pd.read_csv(gnina_csv)
    # riga sentinella di fine rescoring, scritta come "COMPLETO" nel deposito
    g = g[~g.file.isin(SENTINELLE)].copy()
    # file = <ligando_da>__<bersaglio>_s<seme>
    g["ligando_da"] = g.file.str.split("__").str[0]
    resto = g.file.str.split("__").str[1]
    g["seme"] = resto.str.extract(r"_s(\d+)$")[0]
    g["bersaglio"] = resto.str.replace(r"_s\d+$", "", regex=True)
    for c in ("cnn_score", "cnn_affinity", "vina_score"):
        g[c] = pd.to_numeric(g[c], errors="coerce")
    P = pd.read_csv(pose_csv)
    P = P[~P.file.isin(SENTINELLE)].copy()
    out = [f"RESCORING CON RETE NEURALE (gnina 1.3.3, CNN rescore) su {len(g)} pose", ""]
    out.append(f"  punteggi validi: CNNscore {g.cnn_score.notna().sum()}, "
               f"CNNaffinity {g.cnn_affinity.notna().sum()}, Vina {g.vina_score.notna().sum()}")
    out.append("")
    # per ogni coppia (ligando, bersaglio) sceglie la posa col punteggio migliore fra tutti i semi
    # e verifica se e' sotto 2 A, usando gli RMSD gia' calcolati
    P["chiave"] = P.ligando.astype(str) + "__" + P.bersaglio.astype(str)
    g["chiave"] = g.ligando_da + "__" + g.bersaglio
    com = set(P.chiave) & set(g.chiave)
    out.append(f"  coppie in comune col pannello di docking: {len(com)}")
    out.append("")
    out.append("  NOTA: gnina e' stato eseguito in modalita' --score_only sulle pose esistenti,")
    out.append("  quindi valuta lo stesso insieme di pose delle funzioni empiriche.")
    out.append("")

    # tabella del corollario 1. L'unione e' a sinistra sulle pose, cosi' le
    # esecuzioni che gnina non ha coperto restano nel denominatore delle
    # funzioni empiriche, che invece le hanno tutte.
    P["base"] = P.file.str.replace(r"\.sdf$", "", regex=True)
    M = P.merge(g[["file", "posa", "cnn_score", "cnn_affinity"]]
                .rename(columns={"file": "base"}), on=["base", "posa"], how="left")
    M["esecuzione"] = M.ligando.astype(str) + "__" + M.bersaglio.astype(str) \
                      + "_s" + M.seme.astype(str)
    # un bersaglio e' sperimentale se compare anche come ligando; gli altri sono
    # i modelli AlphaFold, il cui nome nel deposito comincia per AF_
    sperimentali = set(M.ligando)
    tipo = np.where(M.bersaglio == M.ligando, "ridocking",
                    np.where(M.bersaglio.isin(sperimentali), "incrociato", "alphafold"))
    M["tipo"] = tipo
    out.append(f"  pose con CNNscore mancante: {int(M.cnn_score.isna().sum())} su {len(M)}")
    senza = M.groupby("esecuzione").cnn_score.apply(lambda s: s.isna().all())
    if senza.any():
        out.append("  esecuzioni senza alcun punteggio CNN: "
                   + ", ".join(sorted(senza[senza].index)))
    out.append("")

    righe = []
    regimi = [("ridocking", "ridocking"), ("incrociato", "incrociato"),
              ("alphafold", "AlphaFold")]
    for nome, col, verso in FUNZIONI + [("tetto raggiungibile", None, 0)]:
        riga = {"funzione": nome}
        for chiave, etichetta in regimi:
            sub = M[M.tipo == chiave]
            if col is None:
                s = sub.groupby("esecuzione").rmsd_A.min().lt(2)
            else:
                s = al_rango1(sub, col, verso)
            k, n = int(s.sum()), len(s)
            riga[etichetta] = f"{k}/{n}"
            riga[etichetta + "_pct"] = round(100 * k / n, 1) if n else np.nan
        righe.append(riga)
    T = pd.DataFrame(righe)[["funzione", "ridocking", "ridocking_pct",
                             "incrociato", "incrociato_pct", "AlphaFold", "AlphaFold_pct"]]
    T.to_csv(dest + "_tabella.csv", index=False)
    out.append("  tabella del corollario 1 (posa al rango 1 sotto 2 A):")
    out.append(T.to_string(index=False))
    out.append("")

    # McNemar, CNNscore contro Vina, sulle esecuzioni che hanno entrambi
    for chiave, etichetta in regimi:
        sub = M[M.tipo == chiave]
        a, b = al_rango1(sub, "cnn_score", -1), al_rango1(sub, "vina", 1)
        a, b = a.align(b, join="inner")
        b01, b10 = int((a & ~b).sum()), int((~a & b).sum())
        if b01 + b10 == 0:
            out.append(f"  McNemar {etichetta}: nessuna coppia discordante")
            continue
        p = stats.binomtest(min(b01, b10), b01 + b10, 0.5).pvalue
        out.append(f"  McNemar {etichetta}: b = {b01}, c = {b10}, p = {p:.1e}")
    ic = wilson(int(al_rango1(M[M.tipo == "incrociato"], "cnn_score", -1).sum()), 720)
    out.append(f"  IC95 Wilson, CNNscore nel docking incrociato: "
               f"{100*ic[0]:.1f}%-{100*ic[1]:.1f}%")
    out.append("")

    g.to_csv(dest + "_pose.csv", index=False)
    txt = "\n".join(out); open(dest + ".txt", "w").write(txt); print(txt)

if __name__ == "__main__":
    main(*sys.argv[1:])
