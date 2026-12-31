"""Il filtro sui controlli negativi, rifatto dalla tabella curata.

Il criterio dei Metodi: un negativo e' accettato solo se, nello stesso studio e nello stesso
sistema di saggio, quel recettore ha risposto ad almeno un'altra molecola. Qui il criterio e'
applicato ai 2.901 negativi dei 33 recettori con dati sufficienti, e il risultato e' il tasso
di validazione.

La tabella curata `m2or_coppie_recettore_odorante.csv` non e' ridistribuita nel deposito, per
la licenza non dichiarata alla fonte: va scaricata da m2or.chemsensim.fr e messa in Data/.
Senza di essa lo script si ferma dicendolo.

Un limite del dato, che va dichiarato con il numero: la tabella ha una riga per coppia
recettore-molecola, e 2.127 righe su 49.050 aggregano piu' di uno studio. Per quelle righe non
si sa quale studio abbia dato quale esito, e il criterio si applica all'unione degli studi
della riga. Lo script riporta anche la lettura restrittiva, che chiede che *tutti* gli studi
della riga abbiano una risposta per quel recettore, cosi' le due letture fanno da estremi.

Uso: python filtro_negativi.py <Data> [prefisso_output]
"""
import itertools
import os
import sys

import pandas as pd

D = sys.argv[1]
PREFISSO = sys.argv[2] if len(sys.argv) > 2 else None

SORGENTE = os.path.join(D, "m2or_coppie_recettore_odorante.csv")
if not os.path.exists(SORGENTE):
    sys.exit(
        "manca " + SORGENTE + "\n"
        "La tabella curata non e' ridistribuita: scaricare M2OR da m2or.chemsensim.fr.\n"
        "Il deposito contiene l'esito di questo filtro in negativi_validazione.csv e\n"
        "negativi_usati_verifica.csv, ma non la tabella da cui si ricalcola."
    )

M = pd.read_csv(SORGENTE, low_memory=False)

# 1. I 33 recettori con dati sufficienti: wild-type, almeno 8 attivi e almeno 25 non
#    responsivi. Il raggruppamento e' per nome di gene e non per UniProt: un UniProt puo'
#    portare due nomi di gene (per esempio MOR189-1 e Olfr1079) e conta come due recettori
#    nella tabella curata, che ha una riga per (gene, variante, InChIKey).
WT = M[M.receptor_variant == "WT"]
conteggi = WT.groupby("receptor_gene").status.value_counts().unstack(fill_value=0)
for c in ("active", "non_responsive"):
    if c not in conteggi:
        conteggi[c] = 0
scelti = conteggi[(conteggi.active >= 8) & (conteggi.non_responsive >= 25)].index
WT = WT[WT.receptor_gene.isin(scelti)]
negativi = WT[WT.status == "non_responsive"].copy()
attivi = WT[WT.status == "active"]

print(f"recettori con dati sufficienti: {len(scelti)}")
print(f"coppie non responsive:          {len(negativi)}")


def contesti(riga, chiavi):
    """Tutte le combinazioni (studio, sistema di saggio) che la riga porta."""
    return set(itertools.product(*[str(getattr(riga, k)).split("|") for k in chiavi]))


CHIAVI = ["references_doi", "assay_systems"]
risposte = {}
for gene, sub in attivi.groupby("receptor_gene"):
    s = set()
    for r in sub.itertuples():
        s |= contesti(r, CHIAVI)
    risposte[gene] = s

passa, passa_stretto = [], []
for r in negativi.itertuples():
    c = contesti(r, CHIAVI)
    a = risposte.get(r.receptor_gene, set())
    passa.append(bool(c & a))
    passa_stretto.append(len(c) > 0 and c <= a)

negativi["validato"] = passa
negativi["validato_stretto"] = passa_stretto

n = len(negativi)
print()
print("tasso di validazione")
print(f"  lettura dei Metodi (almeno uno studio della riga):  "
      f"{sum(passa):5d}/{n} = {100 * sum(passa) / n:.1f}%")
print(f"  lettura restrittiva (tutti gli studi della riga):   "
      f"{sum(passa_stretto):5d}/{n} = {100 * sum(passa_stretto) / n:.1f}%")

# 2. Controllo di coerenza: i negativi che entrano davvero nelle AUROC pubblicate devono
#    passare il filtro. Se uno di loro viene bocciato, il filtro ricostruito non e' quello
#    usato, e il numero non vale.
usati_file = os.path.join(D, "negativi_usati_verifica.csv")
if os.path.exists(usati_file):
    U = pd.read_csv(usati_file)
    usati = set(zip(U.receptor_gene, U.inchikey))
    negativi["usato"] = [(r.receptor_gene, r.inchikey) in usati for r in negativi.itertuples()]
    trovati = int(negativi.usato.sum())
    bocciati = int((negativi.usato & ~negativi.validato).sum())
    print()
    print(f"negativi usati nelle AUROC ritrovati fra i {n}: {trovati}/{len(U)}")
    print(f"  di questi, bocciati dal filtro ricostruito:    {bocciati}")
    if bocciati:
        print("  ATTENZIONE: il filtro ricostruito non e' quello usato a monte.")

# 3. Per recettore, per poter citare un caso singolo.
per_rec = negativi.groupby("receptor_gene").agg(
    n_negativi=("validato", "size"), n_validati=("validato", "sum")).reset_index()
per_rec["tasso"] = (per_rec.n_validati / per_rec.n_negativi).round(3)
print()
print("per recettore:")
print(per_rec.to_string(index=False))

if PREFISSO:
    negativi[["receptor_gene", "receptor_uniprot", "inchikey", "validato",
              "validato_stretto"]].to_csv(PREFISSO + "_per_coppia.csv", index=False)
    per_rec.to_csv(PREFISSO + "_per_recettore.csv", index=False)
    print(f"\nscritti {PREFISSO}_per_coppia.csv e {PREFISSO}_per_recettore.csv")
