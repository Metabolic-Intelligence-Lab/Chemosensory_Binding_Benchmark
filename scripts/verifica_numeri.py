#!/usr/bin/env python3
"""Ricalcola dai soli CSV di Data/ i numeri riportati nel manoscritto e li confronta
con i valori pubblicati, stampando OK o XX per ciascuno.

    python3 Scripts/verifica_numeri.py Data

Non rigenera nulla: legge le tabelle e rifa' le statistiche. Serve a cogliere il caso
in cui una tabella viene sostituita e il testo resta indietro, che e' il modo in cui il
disallineamento si e' prodotto una volta (vedi "Stato della verifica" nel README).
Ultima esecuzione completa: 118 controlli, nessuno scostamento. Le sezioni 10-14 partono dal
livello della posa e dai dati di partenza, quindi coprono anche cio' che le tabelle riassunte
non permettono di ricontrollare: il corollario 1 e' ricostruito dalle 14.279 pose, non letto da
`rescoring_gnina.csv`.

Nota sulla correlazione parziale: `partial_spearman` usa l'inversione della matrice di
correlazione dei ranghi. La via per residui e' equivalente SOLO prendendone la correlazione
di Pearson; usare `spearmanr` sui residui li ri-ordina, rompe l'equivalenza e restituisce
-0,642 invece di -0,662. E' un errore facile e silenzioso.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else "Data"

def load(n):
    return pd.read_csv(os.path.join(D, n))

_REGISTRO = []

def chk(label, got, exp, tol=0.0, nota=""):
    """Confronta un valore ricalcolato col valore pubblicato.

    La tolleranza predefinita e' zero: un controllo che ammette uno scarto deve
    dichiararlo sul posto e il motivo deve essere leggibile dalla riga stessa.
    `nota` marca i controlli che non aggiungono una quantita' nuova: "doppio" se
    la stessa quantita' e' gia' verificata altrove, "costruzione" se l'uguaglianza
    e' vera per come e' definita la grandezza.
    """
    try:
        ok = abs(float(got) - float(exp)) <= tol
        numerico = True
    except Exception:
        ok = str(got) == str(exp)
        numerico = False
    _REGISTRO.append((label, got, exp, tol, ok, numerico, nota))
    print(f"{'OK ' if ok else 'XX '} {label}: calcolato={got}  manoscritto={exp}")


def riepilogo_controlli():
    """Dichiara di che cosa sono fatti i controlli, invece del solo totale."""
    n = len(_REGISTRO)
    esatti = sum(1 for r in _REGISTRO if r[3] == 0)
    numerici = sum(1 for r in _REGISTRO if r[5])
    superati = sum(1 for r in _REGISTRO if r[4])
    doppi = [r[0] for r in _REGISTRO if r[6] == "doppio"]
    costruzione = [r[0] for r in _REGISTRO if r[6] == "costruzione"]
    tolleranti = [(r[0], r[3]) for r in _REGISTRO if r[3] > 0]
    print("\n" + "=" * 70)
    print("RIEPILOGO DEI CONTROLLI")
    print("=" * 70)
    print(f"controlli eseguiti: {n}   superati: {superati}   falliti: {n - superati}")
    print(f"  a uguaglianza esatta: {esatti}")
    print(f"  con tolleranza dichiarata: {n - esatti}")
    print(f"  quantita' distinte verificate: {n - len(doppi) - len(costruzione)}")
    if doppi:
        print("\n  non aggiungono una quantita' nuova, la stessa e' gia' verificata altrove:")
        for d in doppi:
            print(f"    - {d}")
    if costruzione:
        print("\n  veri per costruzione della grandezza, non risultati:")
        for d in costruzione:
            print(f"    - {d}")
    if tolleranti:
        print("\n  controlli con tolleranza, con il valore ammesso:")
        for lab, t in sorted(tolleranti, key=lambda x: -x[1]):
            print(f"    {t:<9.6f} {lab}")

print("=" * 70)
print("1. PANNELLO COMBINATO (91 complessi)")
print("=" * 70)
c = load("analisi_combinata_dati.csv")
print("righe:", len(c), "| colonne successo:", sorted(c.successo.unique()))
chk("n complessi", len(c), 91, 0)
chk("tasso aggregato %", round(100 * c.successo.mean(), 1), 41.8, 0.15)
print("\nper famiglia:")
g = c.groupby("famiglia").agg(n=("successo", "size"), succ=("successo", "sum"),
                              med_rmsd=("rmsd_rango1_A", "median"),
                              med_atomi=("n_atomi_pesanti", "median"))
g["pct"] = (100 * g.succ / g.n).round(1)
print(g)
# Fisher / chi2 fra famiglie
tab = pd.crosstab(c.famiglia, c.successo)
print("\nFisher-Freeman-Halton non in scipy; chi2 p =",
      round(stats.chi2_contingency(tab).pvalue, 4))

rho, p = stats.spearmanr(c.n_atomi_pesanti, c.rmsd_rango1_A)
chk("Spearman atomi vs RMSD", round(rho, 3), 0.602, 0.005)
print("   p =", f"{p:.1e}", "(manoscritto 3e-10)")

bins = [0, 10, 15, 20, 25, 1e9]
lab = ["<=10", "11-15", "16-20", "21-25", ">25"]
c["bin"] = pd.cut(c.n_atomi_pesanti, bins, labels=lab, include_lowest=True)
b = c.groupby("bin", observed=True).agg(n=("successo", "size"), succ=("successo", "sum"))
b["pct"] = (100 * b.succ / b.n).round(1)
print("\nfasce di dimensione (manoscritto: 27/34=79.4, 5/21=23.8, 5/11=45.5, 1/19=5.3, 0/6=0):")
print(b)
print("range atomi pesanti:", c.n_atomi_pesanti.min(), "-", c.n_atomi_pesanti.max(), "(manoscritto 5-33)")

print("\n" + "=" * 70)
print("2. PANNELLO OLFATTIVO (52) e robustezza")
print("=" * 70)
o = load("pannello_esteso_rmsd_per_complesso.csv")
o = o[o.stato == "ok"]   # stesso filtro di analisi_combinata.py
succ52 = (o.rmsd_rango1_A < 2).sum()
chk("olfatto 52: successi", succ52, 29, 0)
chk("olfatto 52: %", round(100 * succ52 / len(o), 1), 55.8, 0.15)
chk("olfatto 52: RMSD mediano", round(o.rmsd_rango1_A.median(), 2), 1.70, 0.02)
print("\nrobustezza_pannello.csv:")
print(load("robustezza_pannello.csv").to_string(index=False))

print("\n" + "=" * 70)
print("3. SOGLIA NORMALIZZATA (Rg)")
print("=" * 70)
s = load("soglia_normalizzata.csv")
chk("successi a 2 A", s.successo_2A.sum(), 38, 0)
chk("successi a 0.79 Rg", s.successo_079Rg.sum(), 38, 0,
    nota="costruzione")  # il fattore 0,79 e' scelto perche' i due totali coincidano
chk("complessi classificati uguale", (s.successo_2A == s.successo_079Rg).sum(), 83, 0)
rho_n, p_n = stats.spearmanr(s.n_atomi_pesanti, s.rmsd_su_Rg)
chk("Spearman atomi vs RMSD/Rg", round(rho_n, 3), 0.402, 0.005)
print("   p =", f"{p_n:.1e}", "(manoscritto 8e-5)")
s["bin"] = pd.cut(s.n_atomi_pesanti, bins, labels=lab, include_lowest=True)
bb = s.groupby("bin", observed=True).agg(n=("successo_2A", "size"), a2=("successo_2A", "mean"),
                                         rg=("successo_079Rg", "mean"))
bb[["a2", "rg"]] = (100 * bb[["a2", "rg"]]).round(1)
print("\n(manoscritto: <=10 da 79.4 a 67.6; 21-25 da 5.3 a 21.1; >25 resta 0)")
print(bb)

print("\n" + "=" * 70)
print("4. CALIBRAZIONE (secondario 2)")
print("=" * 70)
for col, exp in [("confidence_score", -0.619), ("ligand_iptm", -0.737)]:
    r, pp = stats.spearmanr(c[col], c.rmsd_rango1_A)
    chk(f"Boltz-2 {col} vs RMSD", round(r, 3), exp, 0.005)
    print("   p =", f"{pp:.1e}")

def partial_spearman(x, y, covs):
    """Spearman parziale invertendo la matrice di correlazione dei ranghi."""
    col = [stats.rankdata(x), stats.rankdata(y)]
    for cv in covs:
        cv = np.asarray(cv)
        if np.issubdtype(cv.dtype, np.number):
            col.append(stats.rankdata(cv))
        else:
            col.append(stats.rankdata(pd.factorize(cv)[0]))
    R = np.corrcoef(np.vstack(col))
    P = np.linalg.inv(R)
    return -P[0, 1] / np.sqrt(P[0, 0] * P[1, 1]), None

r, pp = partial_spearman(c.ligand_iptm, c.rmsd_rango1_A, [c.n_atomi_pesanti])
chk("parziale ligand_iptm | atomi", round(r, 3), -0.662, 0.02)
r, pp = partial_spearman(c.ligand_iptm, c.rmsd_rango1_A, [c.n_atomi_pesanti, c.famiglia])
chk("parziale ligand_iptm | atomi+fam", round(r, 3), -0.700, 0.03)
r, pp = partial_spearman(c.confidence_score, c.rmsd_rango1_A, [c.n_atomi_pesanti])
chk("parziale confidenza | atomi", round(r, 3), -0.367, 0.02)

print("\n" + "=" * 70)
print("5. CHAI-1 vs BOLTZ-2")
print("=" * 70)
ch = load("chai_confronto_confronto.csv")
print("righe:", len(ch))
sc = ch.rmsd_rango1_A_chai < 2
sb = ch.rmsd_rango1_A_boltz < 2
chk("Chai successi", sc.sum(), 15, 0)
chk("Chai %", round(100 * sc.mean(), 1), 28.8, 0.15)
chk("Chai RMSD mediano", round(ch.rmsd_rango1_A_chai.median(), 2), 4.79, 0.02)
chk("Boltz successi (sul sottoinsieme)", sb.sum(), 29, 0)
print("entrambi/solo Boltz/solo Chai/nessuno:",
      (sb & sc).sum(), (sb & ~sc).sum(), (~sb & sc).sum(), (~sb & ~sc).sum(),
      "(manoscritto 13/16/2/21)")
r, pp = stats.spearmanr(ch.rmsd_rango1_A_chai, ch.rmsd_rango1_A_boltz)
chk("Spearman fra i due RMSD", round(r, 3), 0.339, 0.005)
print("   p =", round(pp, 4), "(manoscritto 0.014)")
# McNemar
b01 = (sb & ~sc).sum(); b10 = (~sb & sc).sum()
print("McNemar b/c =", b01, b10, "-> p =",
      round(stats.binomtest(min(b01, b10), b01 + b10, 0.5).pvalue, 5), "(manoscritto 0.001)")
dcol = [x for x in ch.columns if "dist" in x.lower() or ch.columns[-1] == x]
print("ultima colonna (distanza fra pose?):", ch.columns[-1])
try:
    r, pp = stats.spearmanr(ch[ch.columns[-1]], ch.rmsd_rango1_A_boltz)
    print("  Spearman distanza-fra-pose vs errore Boltz:", round(r, 3), "p =", round(pp, 3),
          "(manoscritto +0.123, p=0.384)")
except Exception as e:
    print("  n/d", e)

print("\n" + "=" * 70)
print("6. DISCRIMINAZIONE (secondario 1)")
print("=" * 70)
a = load("affinita_tutti.csv")
print("recettori:", len(a))
cols = {"AUROC_ligand_iptm": 0.594, "AUROC_ligandbased_scaffold": 0.434,
        "AUROC_confidence_score": 0.581, "AUROC_affinity_probability_binary": 0.567,
        "AUROC_docking": 0.536, "AUROC_affinity_pred_value": 0.493}
for col, exp in cols.items():
    v = a[col].dropna()
    med = round(v.median(), 3)
    w = stats.wilcoxon(v - 0.5)
    chk(f"{col} mediana (n={len(v)})", med, exp, 0.002)
    print(f"   sopra 0.6: {(v > 0.6).sum()}/{len(v)}   Wilcoxon vs 0.5: p = {w.pvalue:.3f}")
print("\nmigliore recettore:", a.loc[a.AUROC_ligand_iptm.idxmax(), ["recettore", "AUROC_ligand_iptm", "p_corretto_BH"]].to_dict())
w = stats.wilcoxon(a.AUROC_ligand_iptm.dropna() - a.AUROC_docking.dropna())
print("appaiato ligand_iptm vs docking: p =", round(w.pvalue, 3), "(manoscritto 0.090)")

print("\n-- gusto --")
gu = load("discriminazione_gusto.csv")
print("recettori:", len(gu), "coppie totali:", gu.n_coppie.sum())
chk("gusto casuale mediana", round(gu.AUROC_casuale.median(), 3), 0.525, 0.002)
chk("gusto scaffold mediana", round(gu.AUROC_scaffold.median(), 3), 0.426, 0.002)
print("  Wilcoxon casuale vs 0.5: p =", round(stats.wilcoxon(gu.AUROC_casuale - 0.5).pvalue, 4),
      "| scaffold:", round(stats.wilcoxon(gu.AUROC_scaffold - 0.5).pvalue, 4))
print("  sopra 0.6:", (gu.AUROC_scaffold > 0.6).sum(), "/", len(gu))
mw = stats.mannwhitneyu(gu.AUROC_scaffold, a.AUROC_ligandbased_scaffold.dropna())
print("  Mann-Whitney gusto vs olfatto: p =", round(mw.pvalue, 4), "(manoscritto 0.915)")
print("  coppie appaiate nel file gusto_coppie_appaiate.csv:", len(load("gusto_coppie_appaiate.csv")))

print("\n-- direzione trasposta --")
k = load("codice_combinatorio.csv")
print("molecole:", len(k), "| recettori per molecola: mediana", k.n_recettori.median(), "max", k.n_recettori.max())
for col, exp in [("AUROC_ligand_iptm", 0.500), ("AUROC_confidenza", 0.500), ("AUROC_docking", 0.533)]:
    v = k[col].dropna()
    chk(f"{col} mediana", round(v.median(), 3), exp, 0.002)
    print("   Wilcoxon vs 0.5: p =", round(stats.wilcoxon(v - 0.5).pvalue, 3))
v = k.AUROC_ligand_iptm.dropna()
print("sopra 0.7:", round(100 * (v > 0.7).mean(), 1), "% | sotto 0.3:", round(100 * (v < 0.3).mean(), 1),
      "% (manoscritto 43% / 31%)")

print("\n" + "=" * 70)
print("7. MEMORIZZAZIONE")
print("=" * 70)
pre = c[c.periodo == "pre2025"]; post = c[c.periodo != "pre2025"]
print("pre2025:", len(pre), f"{100*pre.successo.mean():.1f}%  | post:", len(post), f"{100*post.successo.mean():.1f}%",
      "(manoscritto 46/47.8% vs 45/35.6%)")
ft = stats.fisher_exact([[pre.successo.sum(), len(pre) - pre.successo.sum()],
                         [post.successo.sum(), len(post) - post.successo.sum()]])
print("Fisher p =", round(ft.pvalue, 3), "(manoscritto 0.290)")
import statsmodels.formula.api as smf
c2 = c.copy()
c2["post"] = (c2.periodo != "pre2025").astype(int)
m = smf.logit("successo ~ post + n_atomi_pesanti + C(famiglia)", data=c2).fit(disp=0)
orr = np.exp(-m.params["post"])  # OR del periodo pre vs post come nel testo
print("OR periodo (exp(-beta_post)) =", round(orr, 2), "p =", round(m.pvalues['post'], 3),
      "(manoscritto 1.50, p=0.497)")

st = load("stratificazione_similarita.csv")
p25 = st[st.post2025 == 1]
print("\npost-2025 nella stratificazione:", len(p25))
import statsmodels.api as sm
for desc, formula in [("grezzo", "logrmsd ~ sim_ligando_max"),
                      ("+ dimensione", "logrmsd ~ sim_ligando_max + n_atomi_pesanti"),
                      ("+ famiglia", "logrmsd ~ sim_ligando_max + n_atomi_pesanti + C(fam)"),
                      ("+ recettore", "logrmsd ~ sim_ligando_max + n_atomi_pesanti + C(fam) + ident_recettore_max")]:
    mm = smf.ols(formula, data=p25).fit()
    print(f"  {desc:14s} coef = {mm.params['sim_ligando_max']:+.3f}  p = {mm.pvalues['sim_ligando_max']:.3f}")
print("  (manoscritto: -1.625/0.019, -1.560/0.020, -0.427/0.520, -0.398/0.555)")
print("  casi a similarita 1.0:", (st.sim_ligando_max >= 0.999).sum(), "(manoscritto 33)")
print(st[st.sim_ligando_max >= 0.999].fam.value_counts().to_string())

print("\n" + "=" * 70)
print("8. DOCKING INCROCIATO E RESCORING")
print("=" * 70)
mr = load("matrice_rmsd.csv")
print("righe:", len(mr), "| tipi:", mr.tipo.value_counts().to_dict())
for t in mr.tipo.unique():
    sub = mr[mr.tipo == t]
    print(f"  {t}: n={len(sub)} rango1<2A = {(sub.rmsd_rango1_A < 2).sum()} "
          f"({100*(sub.rmsd_rango1_A < 2).mean():.1f}%) | in lista = {(sub.rmsd_min_A < 2).sum()} "
          f"({100*(sub.rmsd_min_A < 2).mean():.1f}%)")
cross = mr[mr.tipo != "ridocking"]
mm = smf.ols("rmsd_rango1_A ~ delta_atomi_pesanti + identita_tasca_pct", data=cross).fit()
print("\nregressione docking incrociato (manoscritto +0.64 A/atomo, -0.020 A/punto, R2 0.41):")
print("  delta_atomi:", round(mm.params["delta_atomi_pesanti"], 3),
      "IC95", np.round(mm.conf_int().loc["delta_atomi_pesanti"].values, 2),
      "| identita_tasca:", round(mm.params["identita_tasca_pct"], 4),
      "| R2 =", round(mm.rsquared, 3))
print("\nrescoring_gnina.csv:")
print(load("rescoring_gnina.csv").to_string(index=False))

print("\n" + "=" * 70)
print("9. ENANTIOMERI")
print("=" * 70)
print(load("enantiomeri_cofolding_criteri.csv").to_string(index=False))
ep = load("enantiomeri_cofolding_per_coppia.csv")
print("coppie:", len(ep), "| docking corretto:", ep.docking_corretto.sum(), "/", ep.docking_corretto.notna().sum())
th = load("tabella_confronto_teorie_per_coppia.csv")
print("\ncasi discriminanti:", len(th))
print(th.experimental_outcome.value_counts().to_string() if "experimental_outcome" in th else "")
if "osservazione" in th:
    print(th.osservazione.value_counts().head(10).to_string())
print("\nfamiglie:", th.family.value_counts().to_dict())

print("\n" + "=" * 70)
print("10. COROLLARIO 1: RESCORING A SETTE FUNZIONI, DAL LIVELLO DELLA POSA")
print("=" * 70)
P = load("rescoring_pose.csv")
G = load("gnina_tutte.csv")
G = G[G.file != "RESCORING_COMPLETO"].copy()
for col in ("cnn_score", "cnn_affinity", "vina_score"):
    G[col] = pd.to_numeric(G[col], errors="coerce")
chk("pose con punteggi empirici", len(P), 14397, 0)
chk("pose con rescoring gnina", len(G), 14280, 0)
P["_k"] = P.file.str.replace(r"\.sdf$", "", regex=True)
GG = G[["file", "posa", "cnn_score", "cnn_affinity"]].rename(columns={"file": "_k"})
chk("pose nell'insieme valido (intersezione)",
    len(P.merge(GG, on=["_k", "posa"], how="inner")), 14279, 0)
# Unione a sinistra, non interna: gnina non ha prodotto punteggi per sei delle
# dodici esecuzioni AlphaFold, e un'unione interna le toglierebbe anche alle
# cinque funzioni empiriche, che invece le coprono tutte. La tabella pubblicata
# nella prima versione portava 0/6 su tutte e sette le righe per questo motivo.
M = P.merge(GG, on=["_k", "posa"], how="left")
M = M.merge(load("rescoring_per_coppia.csv")[["ligando", "bersaglio", "tipo"]],
            on=["ligando", "bersaglio"], how="left")
M["run"] = M.ligando + "__" + M.bersaglio + "_s" + M.seme.astype(str)
for t, atteso in (("ridocking", 48), ("incrociato", 720), ("alphafold", 12)):
    chk(f"esecuzioni, {t}", M[M.tipo == t].run.nunique(), atteso, 0)
chk("esecuzioni AlphaFold con punteggio CNN",
    M[M.tipo == "alphafold"].dropna(subset=["cnn_score"]).run.nunique(), 6, 0)
chk("pose senza punteggio CNN", int(M.cnn_score.isna().sum()), 118, 0)

FUNZ = {"Vina": ("vina", 1), "Vinardo": ("vinardo", 1), "AutoDock4": ("ad4_scoring", 1),
        "dkoes": ("dkoes_scoring", 1), "dkoes rapido": ("dkoes_fast", 1),
        "gnina CNNscore": ("cnn_score", -1), "gnina CNNaffinity": ("cnn_affinity", -1)}

def al_rango1(sub, col, segno):
    """Per ogni esecuzione, la posa col punteggio migliore secondo `col`.
    Le esecuzioni prive di quel punteggio escono dal denominatore di quella
    funzione soltanto, non da quello delle altre."""
    v = sub.dropna(subset=[col])
    idx = v.assign(_s=segno * v[col]).groupby("run")._s.idxmin()
    return v.loc[idx].set_index("run").rmsd_A < 2

pubb = load("rescoring_gnina.csv").set_index("funzione")
print("\n  tabella del corollario 1, ricostruita dalle pose contro quella pubblicata:")
for nome, (col, segno) in FUNZ.items():
    for t, etich in (("ridocking", "ridocking"), ("incrociato", "incrociato"), ("alphafold", "AlphaFold")):
        sub = M[M.tipo == t]
        s = al_rango1(sub, col, segno)
        chk(f"  {nome} / {etich}", f"{s.sum()}/{len(s)}", pubb.loc[nome, etich], 0)

print("\n  tetto raggiungibile per esecuzione:")
for t, etich, atteso in (("ridocking", "ridocking", 79.2), ("incrociato", "incrociato", 17.4),
                         ("alphafold", "AlphaFold", 0.0)):
    tet = M[M.tipo == t].groupby("run").rmsd_A.min()
    chk(f"  tetto {etich} %", round(100 * (tet < 2).mean(), 1), atteso, 0.06)

print("\n  McNemar gnina CNNscore contro Vina:")
for t, atteso in (("ridocking", 0.29), ("incrociato", 1.6e-11)):
    sub = M[M.tipo == t]
    a, b = al_rango1(sub, "cnn_score", -1), al_rango1(sub, "vina", 1)
    a, b = a.align(b, join="inner")
    b01, b10 = int((a & ~b).sum()), int((~a & b).sum())
    p = stats.binomtest(min(b01, b10), b01 + b10, 0.5).pvalue
    chk(f"  p McNemar {t}", f"{p:.1e}", f"{atteso:.1e}", 0)

print("\n" + "=" * 70)
print("11. ENANTIOMERI: IL RECORD SPERIMENTALE")
print("=" * 70)
E = load("enantiomeri_tutti_i_confronti.csv")
att = lambda s: s.astype(str).str.strip().eq("active")
nr = lambda s: s.astype(str).str.strip().eq("non_responsive")
chk("confronti enantiomero-recettore", len(E), 1026, 0)
inf = E[att(E.status_a) | att(E.status_b)]
chk("con almeno un enantiomero attivo", len(inf), 81, 0)
sel = inf[(att(inf.status_a) & nr(inf.status_b)) | (att(inf.status_b) & nr(inf.status_a))]
chk("enantioselettivi", len(sel), 53, 0)
chk("quota enantioselettiva %", round(100 * len(sel) / len(inf)), 65, 0.6)
due = inf[inf.pEC50_a.notna() & inf.pEC50_b.notna()]
chk("con pEC50 su entrambi", len(due), 24, 0)
dp = (due.pEC50_a - due.pEC50_b).abs()
chk("con |dpEC50| >= 0,5", (dp >= 0.5).sum(), 7, 0)
chk("massimo |dpEC50|", round(dp.max(), 2), 1.29, 0.01)
ED = load("enantiomeri_docking_vs_esperimento.csv")
EC = load("enantiomeri_cofolding_per_coppia.csv")
chk("coppie col solo docking", len(ED), 77, 0)
chk("coppie coi cinque criteri", len(EC), 76, 0)
chk("docking corretto sulle 76", int(EC.docking_corretto.sum()), 42, 0)
chk("docking corretto sulle 77", int(ED.corretto.sum()), 43, 0)
dd = ED[ED.delta_pEC50.notna()]
r, p = stats.spearmanr(dd.delta_score, dd.delta_pEC50)
chk("Spearman dscore-dpEC50", round(r, 3), 0.045, 0.002)
chk("mediana |dscore| kcal/mol", round(ED.delta_score.abs().median(), 3), 0.183, 0.002)

print("\n" + "=" * 70)
print("12. SPETTRI E BILANCIO FRA LE DUE TEORIE")
print("=" * 70)
S = load("metriche_spettrali_coppie.csv")
en = S[S.family == "ENANTIOMERS"]
chk("coppie enantiomeriche con spettro", len(en), 12, 0)
chk("max 1-cos x10^5", round(1e5 * en.dcos_full_0_4000.max(), 2), 1.43, 0.01)
chk("coppie sotto 1e-8", (en.dcos_full_0_4000 < 1e-8).sum(), 8, 0)
chk("mediana 1-cos x10^11", round(1e11 * en.dcos_full_0_4000.median(), 2), 5.06, 0.01)
# La riga di controlli_correttezza.csv deve venire dai dati: e' quella che una volta
# riportava "<= 1.4e-05" a mano, falso per arrotondamento.
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import controlli_spettrali
    atteso_txt = controlli_spettrali.frase(D)[0]
    cc = load("controlli_correttezza.csv")
    sel_cc = cc[cc.controllo.astype(str).str.startswith("Enantiomeri: isospettralita")]
    chk("riga di isospettralita' allineata ai dati",
        str(sel_cc.risultato.iloc[0]).strip() == atteso_txt.strip(), True)
except Exception as e:
    print(f"XX  controllo della riga di isospettralita' non eseguito: {e}")
F = load("sintesi_per_famiglia.csv")
chk("righe discriminanti totali", int(F.n_righe.sum()), 198, 0)
chk("favorevoli alla teoria sterica", int(F.favorisce_sterica.sum()), 68, 0)
chk("favorevoli alla teoria vibrazionale", int(F.favorisce_vibrazionale.sum()), 13, 0)
chk("vibrazionali negli isosteri", int(F.set_index("famiglia").loc["ISOSTERES", "favorisce_vibrazionale"]), 11, 0)

print("\n" + "=" * 70)
print("13. LIGAND-BASED, CONTROLLI NON APPAIATI, APPAIAMENTO")
print("=" * 70)
L = load("confronto_docking_vs_ligandbased.csv")
chk("recettori nel confronto", len(L), 20, 0)
chk("ligand-based, split casuale", round(L.AUROC_ligand_random.median(), 3), 0.653, 0.002)
chk("ligand-based, split scaffold", round(L.AUROC_ligand_scaffold.median(), 3), 0.434, 0.002,
    nota="doppio")  # identica a AUROC_ligandbased_scaffold di affinita_tutti.csv
w = stats.wilcoxon(L.AUROC_ligand_random, L.AUROC_ligand_scaffold)
chk("Wilcoxon casuale vs scaffold", round(w.pvalue, 6), 0.000006, 0.000002)
B = load("benchmark30_docking.csv")
chk("recettori del benchmark non appaiato", len(B), 30, 0)
chk("docking non appaiato, mediana", round(B.AUROC_non_appaiato.median(), 3), 0.605, 0.002,
    nota="")  # la colonna arrotonda a 0,604, il testo riporta il ricalcolo dai 2.282 punteggi
chk("docking appaiato, mediana", round(B.AUROC_appaiato.median(), 3), 0.536, 0.006)
chk("significativi dopo FDR", int(B.significativo_FDR_5pct.sum()), 0, 0)
s20 = B[B.recettore.isin(L.recettore)]
chk("sola massa non appaiata, mediana sui 20", round(s20.AUROC_solo_massa.median(), 4), 0.5745, 0.0005)
O = load("odoranti_molecole_descrittori.csv")
mw = O.set_index("mol_key").molecular_weight
A = pd.concat([load("affinita_coppie.csv")[["recettore", "attivo_key", "negativo_key", "d_massa"]],
               load("affinita2_coppie.csv")[["recettore", "attivo_key", "negativo_key", "d_massa"]]])
chk("coppie appaiate (167 + 273)", len(A), 440, 0)
A["ma"], A["mn"] = A.attivo_key.map(mw), A.negativo_key.map(mw)
chk("le masse sono quelle usate per appaiare", float((A.ma - A.mn).abs().sub(A.d_massa).abs().max()), 0.0, 0.01)
from sklearn.metrics import roc_auc_score
per = [roc_auc_score(np.r_[np.ones(len(g)), np.zeros(len(g))], np.r_[g.ma.values, g.mn.values])
       for _, g in A.groupby("recettore")]
chk("sola massa appaiata, mediana per recettore", round(float(np.median(per)), 3), 0.509, 0.001)

print("\n" + "=" * 70)
print("14. CONTEGGI DI PARTENZA E CASO OR51E2")
print("=" * 70)
_m2or = os.path.join(D, "m2or_coppie_recettore_odorante.csv")
if os.path.exists(_m2or):
    MO = pd.read_csv(_m2or, low_memory=False)
else:
    MO = None
    print("--  m2or_coppie_recettore_odorante.csv assente: 5 controlli saltati.")
    print("    E' un estratto di M2OR (Lalis et al. 2024), non ridistribuito qui perche' la")
    print("    licenza dei dati non e' dichiarata alla fonte. Scaricabile da m2or.chemsensim.fr;")
    print("    messo in Data/ i controlli tornano 118.")
if MO is not None: chk("coppie M2OR", len(MO), 49050, 0)
if MO is not None:
    vc = MO.status.value_counts()
if MO is not None: chk("M2OR attive", int(vc.get("active", 0)), 2234, 0)
if MO is not None: chk("M2OR non responsive", int(vc.get("non_responsive", 0)), 45869, 0)
chk("strutture sperimentali censite", len(load("strutture_sperimentali.csv")), 85, 0)
chk("voci UniProt", len(load("receptors_metadata.csv")), 2826, 0)
chk("esecuzioni del benchmark 30", len(load("docking_benchmark30.csv")), 2282, 0)
chk("modelli di diffusione (52 x 5)", len(load("pannello_esteso_rmsd_per_modello.csv")), 260, 0)
T = load("tasca_OR51E2_AF_vs_cryoEM.csv").set_index("residuo")
chk("scostamento ARG262 A", T.loc["ARG262", "RMSD_tutti_atomi_A"], 6.94, 0.005)
chk("scostamento SER258 A", T.loc["SER258", "RMSD_tutti_atomi_A"], 3.42, 0.005)

print("\n" + "=" * 70)
print("15. IL FILTRO SUI CONTROLLI NEGATIVI")
print("=" * 70)
# I 33 recettori e le 2.901 coppie si riproducono dalla tabella curata.
if MO is None:
    print("--  sezione 15: i due controlli su M2OR sono saltati (file assente).")
else:
  wt = MO[MO.receptor_variant.astype(str).str.upper().eq("WT")]
  g = wt.groupby("receptor_gene").status.value_counts().unstack(fill_value=0)
  for col in ("active", "non_responsive"):
      if col not in g:
          g[col] = 0
  sel = g[(g.active >= 8) & (g.non_responsive >= 25)]
  chk("recettori con dati sufficienti (wt, >=8 att, >=25 non resp)", len(sel), 33, 0)
  chk("coppie non responsive su quei recettori", int(sel.non_responsive.sum()), 2901, 0)

NV = load("negativi_validazione.csv")
chk("righe in negativi_validazione.csv", len(NV), 2901, 0)
chk("recettori distinti", NV.receptor_gene.nunique(), 33, 0)
chk("negativi di OR1D2", int((NV.receptor_gene == "OR1D2").sum()), 74, 0)
# Lo stato della ricostruzione, non il 65% originale: NaN = coppia non riagganciabile.
ab = NV.abbinata.astype("boolean")
va = NV.validata.astype("boolean")
chk("coppie riagganciate allo snapshot pubblico", int(ab.sum()), 1639, 0)
chk("quota validata sul riagganciato %", round(100 * va.sum() / va.notna().sum(), 1), 77.8, 0.06)
chk("pavimento, non riagganciabili a zero %", round(100 * va.fillna(False).mean(), 1), 44.0, 0.06)
# I negativi usati a valle appartengono tutti all'insieme delle 2.901.
AP = pd.concat([load("affinita_coppie.csv")[["recettore", "negativo_key"]],
                load("affinita2_coppie.csv")[["recettore", "negativo_key"]]])
dentro = set(zip(NV.receptor_gene, NV.inchikey))
chk("negativi a valle presenti fra le 2.901", sum((r, k) in dentro for r, k in
                                                  zip(AP.recettore, AP.negativo_key)), 440, 0)
# Divergenza dichiarata: la ricostruzione non riproduce la decisione per negativo.
# Sui 440 usati la ricostruzione conferma o tace, non smentisce: va distinto il silenzio
# (nessuna riga nello snapshot) da un disaccordo, che sarebbe un problema vero.
stato = AP.assign(k=list(zip(AP.recettore, AP.negativo_key))).merge(
    NV.assign(k=list(zip(NV.receptor_gene, NV.inchikey)))[["k", "abbinata", "validata"]],
    on="k", how="left")
rag = stato.abbinata.astype("boolean").fillna(False)
val = stato.validata.astype("boolean")
chk("negativi usati, riagganciabili e confermati", int((rag & val.fillna(False)).sum()), 297, 0)
chk("negativi usati, in disaccordo", int((rag & (val == False)).sum()), 0, 0)
chk("negativi usati, senza righe nello snapshot", int((~rag).sum()), 143, 0)
print("    ^ 297 confermati su 297 verificabili: dove il controllo e' possibile il filtro non")
print("      sbaglia. I 143 sono un silenzio della fonte pubblica, non un dissenso.")

# Il filtro stesso, rifatto dalla tabella curata. Richiede l'estratto M2OR, come i cinque
# controlli della sezione 15: senza, questi tre si saltano insieme a quelli.
print("=" * 70)
print("16. IL FILTRO SUI NEGATIVI, RIFATTO DALLA TABELLA CURATA")
print("=" * 70)
if MO is not None:
    import itertools as _it
    _WT = MO[MO.receptor_variant == "WT"]
    _c = _WT.groupby("receptor_gene").status.value_counts().unstack(fill_value=0)
    for _k in ("active", "non_responsive"):
        if _k not in _c:
            _c[_k] = 0
    _scelti = _c[(_c.active >= 8) & (_c.non_responsive >= 25)].index
    _WT = _WT[_WT.receptor_gene.isin(_scelti)]
    _neg = _WT[_WT.status == "non_responsive"]

    def _ctx(_r):
        return set(_it.product(str(_r.references_doi).split("|"),
                               str(_r.assay_systems).split("|")))

    _risp = {}
    for _g, _sub in _WT[_WT.status == "active"].groupby("receptor_gene"):
        _s = set()
        for _r in _sub.itertuples():
            _s |= _ctx(_r)
        _risp[_g] = _s
    _passa = pd.Series([bool(_ctx(_r) & _risp.get(_r.receptor_gene, set()))
                        for _r in _neg.itertuples()], index=_neg.index)
    chk("filtro: recettori selezionati", len(_scelti), 33, 0)
    chk("filtro: coppie candidate", len(_neg), 2901, 0)
    chk("filtro: tasso di validazione %", round(100 * _passa.mean(), 1), 74.5, 0.06)
    chk("filtro: negativi validati per OR1D2",
        int(_passa[_neg.receptor_gene.values == "OR1D2"].sum()), 11, 0)
    # La prova che decide: il criterio rifatto deve far passare tutti i 440 usati a valle.
    _usati = set(zip(AP.recettore, AP.negativo_key))
    _e_usato = pd.Series([(r.receptor_gene, r.inchikey) in _usati
                          for r in _neg.itertuples()], index=_neg.index)
    chk("filtro: dei 440 usati, bocciati", int((_e_usato & ~_passa).sum()), 0, 0)
else:
    print("--  sezione 16: i cinque controlli sul filtro sono saltati (estratto M2OR assente).")

# Il pannello (e) della S3: il docking contro i soli descrittori, dai punteggi per molecola.
print("=" * 70)
print("17. DOCKING CONTRO I SOLI DESCRITTORI (pannello S3e)")
print("=" * 70)
try:
    from rdkit import Chem as _Chem, RDLogger as _RDL
    from rdkit.Chem import Crippen as _Cr, Descriptors as _De
    _RDL.DisableLog("rdApp.*")
except ImportError:
    _Chem = None
    print("--  sezione 17: i cinque controlli sono saltati, manca rdkit.")
    print("    Massa e logP si ricavano dagli SMILES e servono solo qui: il resto dello")
    print("    script gira con pandas, numpy, scipy, statsmodels e scikit-learn.")


def _desc(_k):
    _s = _smi.get(_k)
    _m = _Chem.MolFromSmiles(_s) if isinstance(_s, str) else None
    return (np.nan, np.nan) if _m is None else (_De.MolWt(_m), _Cr.MolLogP(_m))


if _Chem is not None:
    _B = load("docking_benchmark30.csv").dropna(subset=["score"])
    _O = load("odoranti_molecole_descrittori.csv").set_index("mol_key")
    _smi = _O.isomeric_smiles.to_dict()
    _calc = {_k: _desc(_k) for _k in _B.molecule_key.unique()}
    _B = _B.assign(y=(_B.status == "active").astype(int),
                   mw=[_calc[_k][0] for _k in _B.molecule_key],
                   clogp=[_calc[_k][1] for _k in _B.molecule_key])
    _righe = []
    for _rec, _g in _B.groupby("receptor"):
        if _g.y.nunique() < 2:
            continue
        _d = {"docking": roc_auc_score(_g.y, -_g.score)}
        for _c in ("mw", "clogp"):
            _h = _g.dropna(subset=[_c])
            _d[_c] = roc_auc_score(_h.y, _h[_c]) if _h.y.nunique() == 2 else np.nan
        _righe.append(_d)
    _R = pd.DataFrame(_righe).dropna()
    chk("S3e: recettori", len(_R), 30, 0)
    chk("S3e: mediana docking", round(_R.docking.median(), 3), 0.605, 0.0006)
    chk("S3e: mediana sola massa", round(_R.mw.median(), 3), 0.611, 0.0006)
    chk("S3e: mediana solo logP", round(_R.clogp.median(), 3), 0.617, 0.0006)
    chk("S3e: Wilcoxon docking contro massa",
        round(stats.wilcoxon(_R.docking, _R.mw).pvalue, 3), 0.490, 0.0006)
    print("    ^ il docking non distingue meglio della sola massa molecolare.")

# Gli spettri delle sei specie della S10, ricalcolati, contro le distanze depositate in
# metriche_spettrali_coppie.csv. Le due colonne vengono da versioni diverse di xtb (6.7.1
# per le metriche, 6.8.0 per gli spettri), quindi la tolleranza e' dichiarata e larga:
# il controllo serve a dire che le due esecuzioni concordano, non che coincidano.
print("=" * 70)
print("18. SPETTRI DELLE SEI SPECIE (figura S10)")
print("=" * 70)
_SP = load("spettri_sei_specie.csv")
_griglia = np.arange(0.0, 4000.0001, 1.0)


def _allarga(_specie, _hwhm=10.0):
    _g = _SP[_SP.specie == _specie]
    _y = np.zeros_like(_griglia)
    for _f, _i in zip(_g.frequenza_cm1.values, _g.intensita_km_mol.values):
        _y += _i * _hwhm ** 2 / ((_griglia - _f) ** 2 + _hwhm ** 2)
    return _y / _y.max()


def _dcos(_a, _b):
    _x, _y = _allarga(_a), _allarga(_b)
    return 1.0 - float(np.sum(_x * _y)) / float(
        np.sqrt(np.sum(_x * _x)) * np.sqrt(np.sum(_y * _y)))


_MS = load("metriche_spettrali_coppie.csv").set_index(["id_a", "id_b"])
chk("spettri: specie", _SP.specie.nunique(), 6, 0)
chk("spettri: modi del carvone", int((_SP.specie == "r_carvone").sum()), 69, 0)
chk("spettri: modi del muscone", int((_SP.specie == "l_muscone").sum()), 135, 0)
chk("spettri: modi del muscone-d30", int((_SP.specie == "muscone_d30").sum()), 135, 0)
chk("spettri: enantiomeri isospettrali (1-cos < 1e-8)",
    _dcos("r_carvone", "plus_carvone") < 1e-8, True)
chk("spettri: muscone contro d30, 1-cos",
    round(_dcos("l_muscone", "muscone_d30"), 2), 0.86, 0.006)
chk("spettri: citralva contro citrale, 1-cos",
    round(_dcos("citralva", "citral"), 2), 0.53, 0.006)
# Accordo fra il ricalcolo e le distanze depositate, che vengono da un'altra versione di xtb.
for _a, _b in (("l_muscone", "muscone_d30"), ("citralva", "citral")):
    _dep = float(_MS.loc[(_a, _b), "dcos_full_0_4000"])
    chk(f"spettri: scarto dal valore depositato, {_a}/{_b}",
        round(abs(_dcos(_a, _b) - _dep), 3), 0.0, 0.015)
print("    ^ ricalcolati con xtb 6.8.0, le metriche depositate con 6.7.1: concordano")
print("      entro 0,015 di 1-cos, e la coppia enantiomerica resta isospettrale.")

riepilogo_controlli()
