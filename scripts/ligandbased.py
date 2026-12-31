"""Modello ligand-based per recettore, dalle coppie appaiate distribuite.

Produce i numeri ligand-based del manoscritto a partire dai soli file depositati:
  Data/affinita_coppie.csv + Data/affinita2_coppie.csv   olfatto
  Data/gusto_coppie_appaiate.csv                         gusto

Protocollo. Per ciascun recettore, gli attivi e i negativi vengono dalle coppie
appaiate per massa e logP. Le molecole sono descritte da fingerprint di Morgan
(raggio 2, 2048 bit) e classificate da una random forest a 200 alberi. Due
partizioni:

  casuale   KFold(5, shuffle), le coppie suddivise come unita'
  scaffold  leave-one-scaffold-out, gruppo = scaffold di Murcko dell'attivo,
            con la coppia tenuta unita nello stesso gruppo

La coppia resta unita in entrambe. Questo e' il punto che decide il valore dello
split per scaffold: se le due molecole di una coppia finiscono in fold diversi,
il modello vede l'analogo in addestramento e l'AUROC sale per costruzione. Se
invece i gruppi sono definiti sullo scaffold di ciascuna molecola presa a se',
quasi tutti i gruppi risultano puri di una classe, perche' le coppie sono
appaiate per proprieta' fisico-chimiche e non per topologia, e l'AUROC scende
sotto 0,5 per artefatto di partizione. Tenere unita la coppia e usare lo
scaffold dell'attivo come gruppo evita entrambi i difetti: ogni gruppo contiene
esattamente lo stesso numero di attivi e di negativi, e nessun analogo
dell'insieme di prova compare in addestramento.

Il leave-one-scaffold-out e' preferito a GroupKFold(5) perche' non richiede un
minimo di cinque gruppi, quindi la stima e' calcolabile su tutti i recettori del
pannello invece che sul sottoinsieme che supera quella soglia.

Le predizioni sono accumulate out-of-fold e l'AUROC e' calcolata una volta
sull'insieme completo, non mediata sui fold. Il valore riportato e' la media su
cinque semi della foresta; la partizione per scaffold e' deterministica, quella
casuale cambia con il seme.

Uso: python ligandbased.py <cartella Data> <cartella destinazione>

Scrive nella destinazione:
  ligandbased_per_recettore.csv          dettaglio per recettore, i due insiemi
  confronto_docking_vs_ligandbased.csv   i 20 recettori olfattivi
  discriminazione_gusto.csv              i recettori del gusto
e, se la destinazione contiene affinita_tutti.csv, ne aggiorna la colonna
AUROC_ligandbased_scaffold.

La colonna AUROC_docking non viene ricalcolata qui: viene letta da
affinita_tutti.csv, dove la produce analisi_affinita.py.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog('rdApp.*')

N_ALBERI = 200
N_SEMI = 5
N_FOLD = 5
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    return np.array(GEN.GetFingerprint(m), dtype=np.uint8)


def scaffold(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return ''
    return MurckoScaffold.MurckoScaffoldSmiles(mol=m)


def carica_olfatto(D):
    a1 = pd.read_csv(os.path.join(D, "affinita_coppie.csv"))
    a2 = pd.read_csv(os.path.join(D, "affinita2_coppie.csv"))
    c = ['recettore', 'attivo_smiles', 'negativo_smiles']
    return pd.concat([a1[c], a2[c]], ignore_index=True).rename(
        columns={'attivo_smiles': 'smi_att', 'negativo_smiles': 'smi_neg'})


def carica_gusto(D):
    g = pd.read_csv(os.path.join(D, "gusto_coppie_appaiate.csv"))
    return g[['recettore', 'attivo_smiles', 'negativo_smiles']].rename(
        columns={'attivo_smiles': 'smi_att', 'negativo_smiles': 'smi_neg'})


def tabella(g):
    """Da coppie a tabella molecola per molecola, con indice di coppia."""
    righe = []
    for i, (_, r) in enumerate(g.iterrows()):
        righe.append(dict(coppia=i, smi=r.smi_att, y=1))
        righe.append(dict(coppia=i, smi=r.smi_neg, y=0))
    T = pd.DataFrame(righe)
    T['X'] = T.smi.map(fp)
    scartate = int(T.X.isna().sum())
    T = T[T.X.notna()].copy()
    T['scaf'] = T.smi.map(scaffold)
    sc_att = T[T.y == 1].set_index('coppia').scaf
    T['scaf_att'] = T.coppia.map(sc_att)
    return T, scartate


def oof(T, splits, seme):
    """AUROC sulle predizioni out-of-fold accumulate; None se non valutabile."""
    X = np.vstack(T.X.values)
    y = T.y.values
    pred = np.full(len(y), np.nan)
    for tr, te in splits:
        if len(np.unique(y[tr])) < 2:
            return None
        rf = RandomForestClassifier(n_estimators=N_ALBERI, random_state=seme, n_jobs=-1)
        rf.fit(X[tr], y[tr])
        pred[te] = rf.predict_proba(X[te])[:, 1]
    if np.isnan(pred).any() or len(np.unique(y)) < 2:
        return None
    return roc_auc_score(y, pred)


def partizioni(T, protocollo, seme):
    idx = np.arange(len(T))
    if protocollo == 'casuale':
        coppie = T.coppia.unique()
        if len(coppie) < N_FOLD:
            return
        kf = KFold(n_splits=N_FOLD, shuffle=True, random_state=seme)
        for tr_c, te_c in kf.split(coppie):
            yield (idx[T.coppia.isin(coppie[tr_c]).values],
                   idx[T.coppia.isin(coppie[te_c]).values])
        return
    if protocollo == 'scaffold':
        gruppi = T.scaf_att.values
        if len(set(gruppi)) < 3:
            return
        yield from LeaveOneGroupOut().split(idx, T.y.values, gruppi)
        return
    raise ValueError(protocollo)


PROTOCOLLI = ['casuale', 'scaffold']


def esegui(coppie, etichetta):
    righe = []
    for rcp, g in sorted(coppie.groupby('recettore'), key=lambda kv: kv[0]):
        T, scartate = tabella(g)
        riga = dict(insieme=etichetta, recettore=rcp, n_coppie=len(g),
                    n_molecole=len(T), n_scaffold=T.scaf.nunique(),
                    n_scaffold_attivi=T.scaf_att.nunique(), smiles_illeggibili=scartate)
        for p in PROTOCOLLI:
            vals = []
            for s in range(N_SEMI):
                sp = list(partizioni(T, p, s))
                if not sp:
                    break
                v = oof(T, sp, s)
                if v is None:
                    break
                vals.append(v)
            riga[f'AUROC_{p}'] = float(np.mean(vals)) if vals else np.nan
            riga[f'sd_{p}'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
        righe.append(riga)
        print(f"  {etichetta:8s} {rcp:10s} " + "  ".join(
            f"{p}={riga[f'AUROC_{p}']:.3f}" if not np.isnan(riga[f'AUROC_{p}']) else f"{p}=na"
            for p in PROTOCOLLI), flush=True)
    return pd.DataFrame(righe)


def riassunto(R):
    """Le statistiche che compaiono nel testo del manoscritto."""
    out = []
    for ins in ('olfatto', 'gusto'):
        S = R[R.insieme == ins]
        ca = S.AUROC_casuale.dropna()
        sc = S.AUROC_scaffold.dropna()
        out.append(f"{ins}: {len(S)} recettori, {int(S.n_coppie.sum())} coppie, "
                   f"{int(S.n_molecole.sum())} molecole")
        for nome, v in (('casuale', ca), ('scaffold', sc)):
            if len(v) == 0:
                out.append(f"  {nome:8s} non calcolabile")
                continue
            p = stats.wilcoxon(v - 0.5).pvalue if len(v) > 1 else float('nan')
            out.append(f"  {nome:8s} mediana {v.median():.3f}  n = {len(v)}  "
                       f"sopra 0,6 {int((v > 0.6).sum())}/{len(v)}  "
                       f"Wilcoxon contro 0,5 p = {p:.3f}")
        J = S.dropna(subset=['AUROC_casuale', 'AUROC_scaffold'])
        if len(J) > 1:
            d = J.AUROC_casuale - J.AUROC_scaffold
            out.append(f"  appaiato casuale meno scaffold: mediana {np.median(d):+.3f}  "
                       f"p = {stats.wilcoxon(J.AUROC_casuale, J.AUROC_scaffold).pvalue:.4f}  "
                       f"n = {len(J)}")
        top = S.nlargest(3, 'AUROC_scaffold')
        out.append("  primi tre sotto split per scaffold: " + ", ".join(
            f"{r.recettore} {r.AUROC_scaffold:.3f}" for r in top.itertuples()))
    o = R[R.insieme == 'olfatto'].AUROC_scaffold.dropna()
    t = R[R.insieme == 'gusto'].AUROC_scaffold.dropna()
    if len(o) and len(t):
        out.append(f"\nMann-Whitney olfatto contro gusto, split per scaffold: "
                   f"p = {stats.mannwhitneyu(o, t).pvalue:.3f}")
    return "\n".join(out)


def main(D, dest):
    print("OLFATTO", flush=True)
    o = esegui(carica_olfatto(D), 'olfatto')
    print("GUSTO", flush=True)
    t = esegui(carica_gusto(D), 'gusto')
    R = pd.concat([o, t], ignore_index=True)

    p_det = os.path.join(dest, "ligandbased_per_recettore.csv")
    R.to_csv(p_det, index=False)
    print("\nscritto", p_det)

    # la colonna di docking viene da analisi_affinita.py, non si ricalcola qui
    p_aff = os.path.join(dest, "affinita_tutti.csv")
    dock = None
    if os.path.exists(p_aff):
        A = pd.read_csv(p_aff)
        dock = A.set_index('recettore').AUROC_docking

    C = o[['recettore', 'n_molecole', 'n_scaffold']].copy()
    C['AUROC_docking'] = C.recettore.map(dock) if dock is not None else np.nan
    C['AUROC_ligand_random'] = o.AUROC_casuale.round(3).values
    C['AUROC_ligand_scaffold'] = o.AUROC_scaffold.round(3).values
    C = C.sort_values('AUROC_ligand_scaffold', ascending=False)
    p_c = os.path.join(dest, "confronto_docking_vs_ligandbased.csv")
    C.to_csv(p_c, index=False)
    print("scritto", p_c)

    G = t[['recettore', 'n_coppie', 'n_molecole', 'n_scaffold']].copy()
    G['AUROC_casuale'] = t.AUROC_casuale.values
    G['AUROC_scaffold'] = t.AUROC_scaffold.values
    p_g = os.path.join(dest, "discriminazione_gusto.csv")
    G.to_csv(p_g, index=False)
    print("scritto", p_g)

    if os.path.exists(p_aff):
        A = pd.read_csv(p_aff)
        A['AUROC_ligandbased_scaffold'] = A.recettore.map(
            o.set_index('recettore').AUROC_scaffold).round(3)
        A.to_csv(p_aff, index=False)
        print("aggiornata la colonna AUROC_ligandbased_scaffold in", p_aff)

    txt = riassunto(R)
    print("\n" + txt)
    p_t = os.path.join(dest, "ligandbased_riassunto.txt")
    open(p_t, "w").write(txt + "\n")
    print("\nscritto", p_t)


if __name__ == "__main__":
    main(*sys.argv[1:])
