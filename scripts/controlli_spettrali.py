#!/usr/bin/env python3
"""Rigenera e verifica la riga di isospettralita' di controlli_correttezza.csv.

Il valore pubblicato nel manoscritto (1 - coseno fra gli spettri IR di due enantiomeri)
deve venire dai dati, non essere scritto a mano: una versione precedente riportava
"<= 1.4e-05" mentre il massimo vero e' 1.425e-05, falso per arrotondamento.

Uso:  python3 controlli_spettrali.py [cartella_dati]      (default: Data)
      python3 controlli_spettrali.py --check              (non scrive, esce 1 se diverge)
      python3 controlli_spettrali.py Data --check

Perimetro. Si rigenera dai dati solo la prima meta' della riga: massimo, coppia peggiore,
conteggio sotto 1e-8 e mediana, tutti da metriche_spettrali_coppie.csv. La coda sul
max |dnu| viene dall'esecuzione xtb e NON e' ricalcolabile dai file distribuiti (non c'e'
nessuna colonna di frequenze qui): e' riportata come tale dentro la frase, ed e' l'unica
parte che va aggiornata a mano se gli spettri vengono ricalcolati. Le altre sei righe di
controlli_correttezza.csv hanno la stessa provenienza xtb e questo script non le tocca.
"""
import sys, os
import pandas as pd

RIGA = "Enantiomeri: isospettralita"


def frase(dati):
    ms = pd.read_csv(os.path.join(dati, "metriche_spettrali_coppie.csv"))
    en = ms[ms["family"].astype(str).str.contains("ENANT", case=False, na=False)]
    v = en["dcos_full_0_4000"].astype(float)
    if len(v) == 0:
        raise SystemExit("nessuna coppia enantiomerica in metriche_spettrali_coppie.csv")
    # 1-cos e' una proprieta' della coppia, non di un enantiomero: la coppia va nominata intera.
    i = v.idxmax()
    peggio = f"{en.loc[i, 'id_a']} / {en.loc[i, 'id_b']}"
    n_lo = int((v < 1e-8).sum())
    return (
        f"1-cos <= {v.max():.3e} su tutte e {len(v)} le coppie (massimo: {peggio}), "
        f"con {n_lo}/{len(v)} sotto 1e-8 e mediana {v.median():.2e}. "
        "Dal calcolo xtb, non rigenerabile da questi file: max |dnu| = 0 esatto in 7/12 e un "
        "solo scarto rilevante (22.1 cm-1) su un modo torsionale a 43 cm-1 del diidrocarveolo, "
        "imputabile al rumore dell Hessiana numerica sui modi molli"
    ), float(v.max()), len(v), n_lo


def main():
    check = "--check" in sys.argv
    posiz = [a for a in sys.argv[1:] if not a.startswith("-")]
    dati = posiz[0] if posiz else "Data"
    testo, vmax, n, n_lo = frase(dati)
    path = os.path.join(dati, "controlli_correttezza.csv")
    cc = pd.read_csv(path)
    riga = cc.index[cc["controllo"].astype(str).str.startswith(RIGA)]
    if len(riga) != 1:
        raise SystemExit(f"attesa una riga '{RIGA}...', trovate {len(riga)}")
    i = riga[0]
    attuale = str(cc.loc[i, "risultato"])
    uguale = attuale.strip() == testo.strip()
    print(f"coppie enantiomeriche: {n} | max 1-cos = {vmax:.4e} | sotto 1e-8: {n_lo}/{n}")
    if uguale:
        print("OK  la riga nel CSV coincide con i dati")
        return 0
    print("XX  la riga nel CSV NON coincide con i dati")
    print("    nel file:", attuale[:110])
    print("    dai dati:", testo[:110])
    if check:
        return 1
    cc.loc[i, "risultato"] = testo
    cc.to_csv(path, index=False)
    print("    -> riga riscritta in", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
