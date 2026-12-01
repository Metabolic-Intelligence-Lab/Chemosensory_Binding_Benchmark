"""AUROC della testa di affinita' di Boltz-2 sulle stesse partizioni appaiate
usate per docking e modello ligand-based."""
import sys, os, glob, json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

def leggi(outdir):
    r = []
    for d in sorted(glob.glob(os.path.join(outdir, "boltz_results_*"))):
        jid = os.path.basename(d).replace("boltz_results_", "")
        pdir = os.path.join(d, "predictions", jid)
        rec = dict(job_id=jid)
        cj = os.path.join(pdir, f"confidence_{jid}_model_0.json")
        if os.path.exists(cj):
            c = json.load(open(cj))
            rec.update(confidence_score=c.get("confidence_score"), ligand_iptm=c.get("ligand_iptm"))
        aj = os.path.join(pdir, f"affinity_{jid}.json")
        if os.path.exists(aj):
            a = json.load(open(aj))
            rec.update(affinity_pred_value=a.get("affinity_pred_value"),
                       affinity_probability_binary=a.get("affinity_probability_binary"))
        if len(rec) > 1: r.append(rec)
    return pd.DataFrame(r)

def ci_auroc(y, s, B=2000, seed=0):
    rng = np.random.default_rng(seed); n = len(y); vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if len(set(y[i])) < 2: continue
        vals.append(roc_auc_score(y[i], s[i]))
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals else (np.nan, np.nan)

def main(outdir, jobs_csv, b30_csv, lb_csv, dest):
    j = pd.read_csv(jobs_csv); m = leggi(outdir)
    d = j.merge(m, on="job_id", how="inner")
    out = [f"predizioni recuperate: {len(d)} su {len(j)}"]
    d["y"] = (d.classe == "attivo").astype(int)
    crit = {"affinity_probability_binary": ("probabilita' di legame", +1),
            "affinity_pred_value": ("affinita' predetta", -1),
            "confidence_score": ("confidenza", +1),
            "ligand_iptm": ("ligand_iptm", +1)}
    b30 = pd.read_csv(b30_csv).set_index("recettore")
    lb = pd.read_csv(lb_csv).set_index("recettore")
    righe = []
    for rcp, g in d.groupby("recettore"):
        # tiene solo le coppie complete (attivo e negativo entrambi presenti)
        comp = g.groupby("coppia_idx").classe.nunique()
        g = g[g.coppia_idx.isin(comp[comp == 2].index)]
        if g.y.nunique() < 2 or len(g) < 6: continue
        riga = dict(recettore=rcp, n_coppie=g.coppia_idx.nunique(), n_predizioni=len(g))
        for col, (nome, segno) in crit.items():
            if col not in g or g[col].isna().all(): continue
            gg = g.dropna(subset=[col])
            if gg.y.nunique() < 2 or len(gg) < 10: continue
            s = (segno * gg[col]).values.astype(float); y = gg.y.values
            riga[f"AUROC_{col}"] = roc_auc_score(y, s)
            riga[f"n_{col}"] = len(gg)
            if col == "affinity_probability_binary":
                lo, hi = ci_auroc(y, s); riga["IC95_lo"], riga["IC95_hi"] = lo, hi
                # test appaiato: l'attivo batte il suo controllo?
                piv = gg.pivot_table(index="coppia_idx", columns="classe", values=col, aggfunc="first").dropna()
                k = int((piv["attivo"] > piv["negativo"]).sum())
                riga["attivo_migliore"] = f"{k}/{len(piv)}"
                riga["p_binomiale"] = stats.binomtest(k, len(piv), 0.5).pvalue
        riga["AUROC_docking"] = b30.AUROC_appaiato.get(rcp, np.nan)
        riga["AUROC_ligandbased_scaffold"] = lb.AUROC_ligand_scaffold.get(rcp, np.nan)
        righe.append(riga)
    T = pd.DataFrame(righe)
    if "p_binomiale" in T and T.p_binomiale.notna().any():
        T.loc[T.p_binomiale.notna(), "p_corretto_BH"] = multipletests(
            T.p_binomiale.dropna(), method="fdr_bh")[1]
    out.append("")
    out.append("AUROC PER RECETTORE (probabilita' di legame di Boltz-2)")
    out.append(T.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    out.append("")
    for col in ["AUROC_affinity_probability_binary", "AUROC_affinity_pred_value",
                "AUROC_confidence_score", "AUROC_docking", "AUROC_ligandbased_scaffold"]:
        if col in T and T[col].notna().any():
            out.append(f"  mediana {col:38s}: {T[col].median():.3f}  (n = {T[col].notna().sum()})")
    out.append("")
    a = "AUROC_affinity_probability_binary"
    for altro in ["AUROC_docking", "AUROC_ligandbased_scaffold"]:
        s = T[[a, altro]].dropna()
        if len(s) >= 4:
            w, p = stats.wilcoxon(s[a], s[altro])
            out.append(f"  Wilcoxon appaiato {a.replace('AUROC_','')} vs {altro.replace('AUROC_','')}: W = {w:.0f}, p = {p:.3f}  (n = {len(s)})")
    T.to_csv(dest + ".csv", index=False)
    txt = "\n".join(out); open(dest + ".txt", "w").write(txt); print(txt)

if __name__ == "__main__":
    main(*sys.argv[1:])
