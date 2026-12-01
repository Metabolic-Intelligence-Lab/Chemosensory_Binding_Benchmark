"""Analisi congiunta olfatto + gusto: effetto della dimensione del ligando
su un intervallo doppio, e test di memorizzazione con la numerosita' combinata."""
import sys, numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k/n; d = 1 + z**2/n
    c = (p + z**2/(2*n))/d
    h = z*np.sqrt(p*(1-p)/n + z**2/(4*n**2))/d
    return (max(0, c-h), min(1, c+h))

def fisher_rxc(tab, B=2_000_000, seed=20251201, blocco=250_000):
    """Test esatto di Fisher-Freeman-Halton su tabella r x 2, per permutazione.
    Ordinamento per probabilita' ipergeometrica, come nel caso 2 x 2. La stima
    Monte Carlo e' deterministica a seme fissato; restituisce (p, n_estremi, B)."""
    from scipy.special import gammaln
    tab = np.asarray(tab, dtype=np.int64)
    rs, cs = tab.sum(1), tab.sum(0)
    def logp(succ):                      # parte variabile di log P(tabella)
        return -(gammaln(succ + 1) + gammaln(rs - succ + 1)).sum(-1)
    oss = logp(tab[:, 1])
    rng = np.random.default_rng(seed)
    estremi = 0
    fatti = 0
    while fatti < B:
        m = min(blocco, B - fatti)
        succ = rng.multivariate_hypergeometric(rs, cs[1], size=m)
        estremi += int((logp(succ) <= oss + 1e-12).sum())
        fatti += m
    return (estremi + 1) / (B + 1), estremi, B

def main(olf_csv, gus_csv, dest):
    o = pd.read_csv(olf_csv); o = o[o.stato == "ok"].copy(); o["dominio"] = "olfatto"
    g = pd.read_csv(gus_csv); g = g[g.stato == "ok"].copy(); g["dominio"] = "gusto"
    d = pd.concat([o, g], ignore_index=True)
    d["successo"] = (d.rmsd_rango1_A < 2).astype(int)
    d["post2025"] = (d.periodo == "post2025").astype(int)
    d["fam"] = d.famiglia.str.extract(r"^(OR vertebrato|TAAR|OR insetto|TAS2R|TAS1R)")[0]
    out = []
    n, k = len(d), int(d.successo.sum()); lo, hi = wilson(k, n)
    out.append(f"PANNELLO COMBINATO  n = {n}  ({len(o)} olfatto + {len(g)} gusto)")
    out.append(f"  rango 1 < 2 A: {k}/{n} = {100*k/n:.1f}%  (IC95 {100*lo:.1f}-{100*hi:.1f})")
    out.append("")
    out.append("PER FAMIGLIA")
    for f, gg in d.groupby("fam"):
        kk = int(gg.successo.sum()); a, b = wilson(kk, len(gg))
        out.append(f"  {str(f):22s} {kk:2d}/{len(gg):2d} = {100*kk/len(gg):5.1f}%  (IC95 {100*a:3.0f}-{100*b:3.0f})"
                   f"  RMSD mediano {gg.rmsd_rango1_A.median():5.2f} A  atomi {gg.n_atomi_pesanti.median():.0f}")
    tab = pd.crosstab(d.fam, d.successo)
    pf, ne, B = fisher_rxc(tab.values)
    out.append(f"  differenza fra le {len(tab)} famiglie: Fisher-Freeman-Halton p = {pf:.1e}"
               f"  ({ne} tabelle su {B:,} almeno estreme)".replace(",", "."))
    senza = d[d.fam != "TAAR"]
    tab2 = pd.crosstab(senza.fam, senza.successo)
    pf2, ne2, B2 = fisher_rxc(tab2.values)
    out.append(f"  escludendo i TAAR, fra le restanti {len(tab2)} famiglie: p = {pf2:.2f}"
               f"  (n = {len(senza)}) -> l'effetto di famiglia e' interamente TAAR contro il resto")
    out.append("")
    out.append("DIMENSIONE DEL LIGANDO SU INTERVALLO ESTESO")
    s = d[["n_atomi_pesanti", "rmsd_rango1_A", "successo"]].dropna()
    rho, p = stats.spearmanr(s.n_atomi_pesanti, s.rmsd_rango1_A)
    out.append(f"  atomi pesanti {int(s.n_atomi_pesanti.min())}-{int(s.n_atomi_pesanti.max())}"
               f" (olfatto {int(o.n_atomi_pesanti.min())}-{int(o.n_atomi_pesanti.max())},"
               f" gusto {int(g.n_atomi_pesanti.min())}-{int(g.n_atomi_pesanti.max())})")
    out.append(f"  Spearman con RMSD: rho = {rho:+.3f}, p = {p:.2e}  (n = {len(s)})")
    out.append("  tasso di successo per fascia di dimensione:")
    bins = [0, 10, 15, 20, 25, 100]; lab = ["<=10", "11-15", "16-20", "21-25", ">25"]
    s2 = s.copy(); s2["fascia"] = pd.cut(s2.n_atomi_pesanti, bins=bins, labels=lab)
    for f, gg in s2.groupby("fascia", observed=True):
        kk = int(gg.successo.sum()); a, b = wilson(kk, len(gg))
        out.append(f"    {str(f):6s} {kk:2d}/{len(gg):2d} = {100*kk/len(gg):5.1f}%  (IC95 {100*a:3.0f}-{100*b:3.0f})")
    out.append("")
    out.append("MEMORIZZAZIONE, NUMEROSITA' COMBINATA")
    pre, post = d[d.post2025 == 0], d[d.post2025 == 1]
    kp, ko = int(pre.successo.sum()), int(post.successo.sum())
    out.append(f"  pre-2025 : {kp}/{len(pre)} = {100*kp/len(pre):.1f}%")
    out.append(f"  2025-2026: {ko}/{len(post)} = {100*ko/len(post):.1f}%")
    orr, pf = stats.fisher_exact([[kp, len(pre)-kp], [ko, len(post)-ko]])
    out.append(f"  Fisher: OR = {orr:.2f}, p = {pf:.3f}")
    try:
        m = smf.logit("successo ~ post2025 + C(fam) + n_atomi_pesanti", data=d).fit(disp=0)
        orp = np.exp(m.params["post2025"]); ci = np.exp(m.conf_int().loc["post2025"])
        out.append(f"  OR periodo aggiustato per famiglia e dimensione: {orp:.2f}"
                   f"  IC95 {ci[0]:.2f}-{ci[1]:.2f}  p = {m.pvalues['post2025']:.3f}")
        out.append(f"  coefficiente atomi pesanti: {m.params['n_atomi_pesanti']:+.3f}  p = {m.pvalues['n_atomi_pesanti']:.4f}")
    except Exception as e:
        out.append(f"  logistica non stimabile: {e}")
    rng = np.random.default_rng(0)
    def potenza(p1, p2, n1, n2, B=4000):
        s_ = 0
        for _ in range(B):
            a = rng.binomial(n1, p1); b = rng.binomial(n2, p2)
            if stats.fisher_exact([[a, n1-a], [b, n2-b]])[1] < 0.05: s_ += 1
        return s_/B
    p_pre = kp/len(pre)
    for dd in (0.15, 0.20, 0.30):
        out.append(f"  potenza per un calo di {100*dd:.0f} punti: {100*potenza(p_pre, max(0, p_pre-dd), len(pre), len(post)):.0f}%")
    out.append("")
    out.append("CALIBRAZIONE DELLA CONFIDENZA")
    for col in ("confidence_score", "ligand_iptm"):
        s3 = d[[col, "rmsd_rango1_A"]].dropna()
        if len(s3) > 5:
            rho, p = stats.spearmanr(s3[col], s3.rmsd_rango1_A)
            out.append(f"  {col:18s} rho = {rho:+.3f}, p = {p:.2e}  (n = {len(s3)})")
    d.to_csv(dest + "_dati.csv", index=False)
    txt = "\n".join(out); open(dest + ".txt", "w").write(txt); print(txt)

if __name__ == "__main__":
    main(*sys.argv[1:])
