"""Test enantiomerico sul co-folding: il modello individua l'enantiomero attivo?
Criteri di decisione: confidenza complessiva, ligand_iptm, affinita' predetta."""
import sys, os, glob, json, re
import numpy as np, pandas as pd
from scipy import stats

def leggi(outdir):
    r = []
    for d in sorted(glob.glob(os.path.join(outdir, "boltz_results_*"))):
        jid = os.path.basename(d).replace("boltz_results_", "")
        pdir = os.path.join(d, "predictions", jid)
        cj = os.path.join(pdir, f"confidence_{jid}_model_0.json")
        if not os.path.exists(cj): continue
        c = json.load(open(cj))
        rec = dict(job_id=jid, confidence_score=c.get("confidence_score"),
                   ligand_iptm=c.get("ligand_iptm"), iptm=c.get("iptm"),
                   complex_plddt=c.get("complex_plddt"))
        for af in glob.glob(os.path.join(pdir, f"affinity_{jid}.json")):
            a = json.load(open(af))
            rec["affinity_pred_value"] = a.get("affinity_pred_value")
            rec["affinity_probability_binary"] = a.get("affinity_probability_binary")
        r.append(rec)
    return pd.DataFrame(r)

def main(outdir, jobs_csv, dest):
    j = pd.read_csv(jobs_csv)
    m = leggi(outdir)
    d = j.merge(m, on="job_id", how="inner")
    out = [f"predizioni recuperate: {len(d)} su {len(j)}"]
    piv = d.pivot_table(index=["coppia", "recettore", "uniprot"], columns="enantiomero",
                        values=["confidence_score", "ligand_iptm", "affinity_pred_value",
                                "affinity_probability_binary"], aggfunc="first")
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index()
    meta = d.drop_duplicates(subset=["coppia", "recettore"])[
        ["coppia", "recettore", "enantiomero_piu_attivo", "delta_pEC50", "tipo",
         "docking_predetto", "docking_corretto"]]
    t = piv.merge(meta, on=["coppia", "recettore"], how="left")
    t = t.dropna(subset=["confidence_score_A", "confidence_score_B"])
    out.append(f"coppie complete: {len(t)}")
    crit = {"confidence_score": "confidenza complessiva",
            "ligand_iptm": "ligand_iptm",
            "affinity_probability_binary": "probabilita' di legame",
            "affinity_pred_value": "affinita' predetta"}
    righe = []
    for k, nome in crit.items():
        ca, cb = f"{k}_A", f"{k}_B"
        if ca not in t or t[ca].isna().all(): continue
        s = t.dropna(subset=[ca, cb]).copy()
        # affinity_pred_value: piu' basso = piu' affine (log IC50); gli altri: piu' alto = meglio
        segno = -1 if k == "affinity_pred_value" else 1
        s["predetto"] = np.where(segno * (s[ca] - s[cb]) > 0, "A", "B")
        s["corretto"] = s.predetto == s.enantiomero_piu_attivo
        k_ok, n = int(s.corretto.sum()), len(s)
        p = stats.binomtest(k_ok, n, 0.5).pvalue
        out.append(f"{nome:28s}: {k_ok}/{n} = {100*k_ok/n:.1f}%  p = {p:.3f}")
        righe.append(dict(criterio=nome, corrette=k_ok, n=n, accuratezza=k_ok/n, p_binomiale=p))
        # correlazione con il delta pEC50 dove disponibile
        q = s.dropna(subset=["delta_pEC50"])
        if len(q) > 5:
            dscore = segno * (q[ca] - q[cb])
            # il segno atteso: positivo quando A e' piu' attivo
            dexp = np.where(q.enantiomero_piu_attivo == "A", q.delta_pEC50.abs(), -q.delta_pEC50.abs())
            rho, pp = stats.spearmanr(dscore, dexp)
            out.append(f"{'':28s}  Spearman con delta pEC50: rho = {rho:+.3f}, p = {pp:.3f} (n = {len(q)})")
    # confronto col docking
    dk = t.dropna(subset=["docking_corretto"])
    if len(dk):
        kd = int(dk.docking_corretto.astype(bool).sum())
        out.append("")
        out.append(f"docking (riferimento)       : {kd}/{len(dk)} = {100*kd/len(dk):.1f}%  p = {stats.binomtest(kd, len(dk), 0.5).pvalue:.3f}")
        best = max(righe, key=lambda r: r["accuratezza"]) if righe else None
        if best:
            s = t.dropna(subset=["docking_corretto"])
            tab = pd.crosstab(s.docking_corretto.astype(bool),
                              [x for x in (t.loc[s.index].get("corretto", pd.Series([np.nan]*len(s))))]
                              if "corretto" in t else s.docking_corretto)
            out.append(f"criterio migliore del co-folding: {best['criterio']} ({100*best['accuratezza']:.1f}%)")
    t.to_csv(dest + "_per_coppia.csv", index=False)
    pd.DataFrame(righe).to_csv(dest + "_criteri.csv", index=False)
    txt = "\n".join(out); open(dest + ".txt", "w").write(txt); print(txt)

if __name__ == "__main__":
    main(*sys.argv[1:])
