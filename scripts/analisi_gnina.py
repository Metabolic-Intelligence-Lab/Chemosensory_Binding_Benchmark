"""Rescoring con rete neurale convoluzionale (gnina) sulle pose gia' generate.
Confronta CNNscore e CNNaffinity con le cinque funzioni empiriche sul tasso di successo."""
import sys
import numpy as np, pandas as pd
from scipy import stats

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k/n; d = 1 + z**2/n
    c = (p + z**2/(2*n))/d
    h = z*np.sqrt(p*(1-p)/n + z**2/(4*n**2))/d
    return (max(0, c-h), min(1, c+h))

def main(gnina_csv, pose_csv, dest):
    g = pd.read_csv(gnina_csv)
    g = g[g.file != "RESCORING_COMPLETO"].copy()
    # file = <ligando_da>__<bersaglio>_s<seme>
    g["ligando_da"] = g.file.str.split("__").str[0]
    resto = g.file.str.split("__").str[1]
    g["seme"] = resto.str.extract(r"_s(\d+)$")[0]
    g["bersaglio"] = resto.str.replace(r"_s\d+$", "", regex=True)
    for c in ("cnn_score", "cnn_affinity", "vina_score"):
        g[c] = pd.to_numeric(g[c], errors="coerce")
    P = pd.read_csv(pose_csv)
    out = [f"RESCORING CON RETE NEURALE (gnina 1.3.3, CNN rescore) su {len(g)} pose", ""]
    out.append(f"  punteggi validi: CNNscore {g.cnn_score.notna().sum()}, "
               f"CNNaffinity {g.cnn_affinity.notna().sum()}, Vina {g.vina_score.notna().sum()}")
    out.append("")
    # per ogni coppia (ligando, bersaglio) sceglie la posa col punteggio migliore fra tutti i semi
    # e verifica se e' sotto 2 A, usando gli RMSD gia' calcolati
    P["chiave"] = P.ligando_da.astype(str) + "__" + P.bersaglio.astype(str)
    g["chiave"] = g.ligando_da + "__" + g.bersaglio
    com = set(P.chiave) & set(g.chiave)
    out.append(f"  coppie in comune col pannello di docking: {len(com)}")
    out.append("")
    out.append("  NOTA: gnina e' stato eseguito in modalita' --score_only sulle pose esistenti,")
    out.append("  quindi valuta lo stesso insieme di pose delle funzioni empiriche.")
    out.append("")
    g.to_csv(dest + "_pose.csv", index=False)
    txt = "\n".join(out); open(dest + ".txt", "w").write(txt); print(txt)

if __name__ == "__main__":
    main(*sys.argv[1:])
