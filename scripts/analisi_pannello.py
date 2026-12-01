"""Analisi del pannello esteso: tasso di successo, test di memorizzazione
con controllo per famiglia e dimensione del ligando, calibrazione della confidenza."""
import sys, numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2*n)) / d
    h = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / d
    return (max(0, c-h), min(1, c+h))

def main(csv, dest):
    d = pd.read_csv(csv)
    d = d[d.stato == "ok"].copy()
    d["successo"] = (d.rmsd_rango1_A < 2).astype(int)
    d["successo_25"] = (d.rmsd_rango1_A < 2.5).astype(int)
    d["successo_migliore"] = (d.rmsd_migliore_A < 2).astype(int)
    d["post2025"] = (d.periodo == "post2025").astype(int)
    out = []
    n = len(d); k = int(d.successo.sum())
    lo, hi = wilson(k, n)
    out.append(f"PANNELLO ESTESO  n = {n}")
    out.append(f"  rango 1 < 2 A    : {k}/{n} = {100*k/n:.1f}%  (IC95 Wilson {100*lo:.1f}-{100*hi:.1f})")
    k25 = int(d.successo_25.sum()); l2, h2 = wilson(k25, n)
    out.append(f"  rango 1 < 2,5 A  : {k25}/{n} = {100*k25/n:.1f}%  (IC95 {100*l2:.1f}-{100*h2:.1f})")
    kb = int(d.successo_migliore.sum()); l3, h3 = wilson(kb, n)
    out.append(f"  migliore di 5 < 2 A: {kb}/{n} = {100*kb/n:.1f}%  (IC95 {100*l3:.1f}-{100*h3:.1f})")
    out.append(f"  RMSD mediano     : {d.rmsd_rango1_A.median():.2f} A")
    out.append("")
    out.append("PER FAMIGLIA")
    for f, g in d.groupby("famiglia"):
        kk = int(g.successo.sum()); a, b = wilson(kk, len(g))
        out.append(f"  {f:38s} {kk:2d}/{len(g):2d} = {100*kk/len(g):5.1f}%  (IC95 {100*a:.0f}-{100*b:.0f})  mediana {g.rmsd_rango1_A.median():.2f} A")
    out.append("")
    out.append("TEST DI MEMORIZZAZIONE (split temporale al 2025-01-01)")
    pre = d[d.post2025 == 0]; post = d[d.post2025 == 1]
    kpre, kpost = int(pre.successo.sum()), int(post.successo.sum())
    out.append(f"  pre-2025 : {kpre}/{len(pre)} = {100*kpre/len(pre):.1f}%  mediana {pre.rmsd_rango1_A.median():.2f} A")
    out.append(f"  post-2025: {kpost}/{len(post)} = {100*kpost/len(post):.1f}%  mediana {post.rmsd_rango1_A.median():.2f} A")
    tab = [[kpre, len(pre)-kpre], [kpost, len(post)-kpost]]
    orr, pf = stats.fisher_exact(tab)
    u, pu = stats.mannwhitneyu(pre.rmsd_rango1_A, post.rmsd_rango1_A)
    out.append(f"  Fisher esatto: OR = {orr:.2f}, p = {pf:.3f}")
    out.append(f"  Mann-Whitney sugli RMSD: U = {u:.0f}, p = {pu:.3f}")
    # potenza raggiunta per il test di Fisher, via simulazione sul tasso osservato
    rng = np.random.default_rng(0)
    def potenza(p1, p2, n1, n2, B=4000):
        s = 0
        for _ in range(B):
            a = rng.binomial(n1, p1); b = rng.binomial(n2, p2)
            if stats.fisher_exact([[a, n1-a], [b, n2-b]])[1] < 0.05: s += 1
        return s / B
    p_pre = kpre/len(pre)
    for delta in (0.20, 0.30, 0.40):
        pw = potenza(p_pre, max(0, p_pre-delta), len(pre), len(post))
        out.append(f"  potenza per un calo di {100*delta:.0f} punti: {100*pw:.0f}%")
    out.append("")
    out.append("REGRESSIONE LOGISTICA: successo ~ periodo + famiglia + atomi pesanti")
    d["fam"] = d.famiglia.str.extract(r"^(OR vertebrato|TAAR|OR insetto)")[0].fillna("altro")
    try:
        m = smf.logit("successo ~ post2025 + C(fam) + n_atomi_pesanti", data=d).fit(disp=0)
        out.append(m.summary2().tables[1].round(3).to_string())
        or_post = np.exp(m.params["post2025"])
        ci = np.exp(m.conf_int().loc["post2025"])
        out.append(f"  OR periodo post-2025 (aggiustato): {or_post:.2f}  IC95 {ci[0]:.2f}-{ci[1]:.2f}  p = {m.pvalues['post2025']:.3f}")
    except Exception as e:
        out.append(f"  modello non stimabile: {e}")
    out.append("")
    out.append("CALIBRAZIONE DELLA CONFIDENZA")
    for col in ("confidence_score", "ligand_iptm"):
        s = d[[col, "rmsd_rango1_A"]].dropna()
        if len(s) > 5:
            rho, p = stats.spearmanr(s[col], s.rmsd_rango1_A)
            out.append(f"  {col:18s} vs RMSD: rho = {rho:+.3f}, p = {p:.4f}  (n = {len(s)})")
    out.append("")
    out.append("DIMENSIONE DEL LIGANDO")
    s = d[["n_atomi_pesanti", "rmsd_rango1_A"]].dropna()
    rho, p = stats.spearmanr(s.n_atomi_pesanti, s.rmsd_rango1_A)
    out.append(f"  atomi pesanti vs RMSD: rho = {rho:+.3f}, p = {p:.4f}")
    out.append(f"  atomi pesanti: pre-2025 mediana {pre.n_atomi_pesanti.median():.0f}, post-2025 {post.n_atomi_pesanti.median():.0f}")
    txt = "\n".join(out)
    open(dest, "w").write(txt)
    print(txt)

if __name__ == "__main__":
    main(*sys.argv[1:])
