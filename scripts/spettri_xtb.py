#!/usr/bin/env python3
"""Rifa' gli spettri IR armonici GFN2-xTB delle sei specie della figura S10.

La figura S10 disegna tre coppie: i due enantiomeri del carvone, il muscone contro il suo
isotopologo perdeuterato, e la citralva contro il citrale. Gli spettri non erano depositati e la
figura non si poteva ridisegnare. Questo script li rifa' dagli SMILES, che invece sono
depositati in `odoranti_molecole_descrittori.csv`, e scrive un CSV di frequenze e intensita'
che `figure.py` legge.

Serve l'eseguibile xtb, che non e' una libreria Python: si scarica dai rilasci ufficiali
(github.com/grimme-lab/xtb). Indicarlo con --xtb o con la variabile d'ambiente XTB.

Protocollo. Conformeri ETKDGv3 con seme fisso, ottimizzati MMFF94, si tiene quello a energia
minima; poi xtb --gfn 2 --ohess, che ottimizza e calcola l'hessiano numerico in fase gassosa.
Per la coppia enantiomerica il conformero di B e' l'immagine speculare di quello di A, come
dichiara la colonna `base_conformer` di `metriche_spettrali_coppie.csv`: due enantiomeri sono
isospettrali per simmetria, e prenderli da ricerche conformazionali indipendenti misurerebbe il
rumore della ricerca invece della simmetria. Per l'isotopologo la geometria e' la stessa del
muscone e cambiano solo le masse, impostate con il gruppo $hess di xcontrol.

Uso: python spettri_xtb.py <Data> <uscita.csv> [--xtb PERCORSO]
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

SEME = 0xF00D
N_CONFORMERI = 50
MASSA_D = 2.0141017778

# id della figura -> (InChIKey in odoranti_molecole_descrittori.csv, etichetta)
# l'ordine conta: un isotopologo va dopo il suo genitore, di cui riusa la geometria
SPECIE = {
    "r_carvone": ("ULDHMXUKGWMISQ-SECBINFHSA-N", "(R)-carvone"),
    "plus_carvone": ("ULDHMXUKGWMISQ-VIFPVBQESA-N", "(+)-carvone"),
    "l_muscone": ("ALHUZKCOMYUFRB-OAHLLOKOSA-N", "L-muscone"),
    "muscone_d30": ("ALHUZKCOMYUFRB-OAHLLOKOSA-N", "muscone-d30"),
    "citralva": ("HLCSDJLATUNSSI-JXMROGBWSA-N", "citralva"),
    "citral": ("WTEVQBCEXWBHNA-JXMROGBWSA-N", "citrale"),
}
# B e' l'immagine speculare del conformero scelto per A
SPECULARI = {"plus_carvone": "r_carvone"}
# stessa geometria di A, masse dell'idrogeno sostituite
DEUTERATI = {"muscone_d30": "l_muscone"}


def conformero(smiles):
    """Conformero a energia MMFF minima, come oggetto RDKit con un solo conformero."""
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    par = AllChem.ETKDGv3()
    par.randomSeed = SEME
    cids = list(AllChem.EmbedMultipleConfs(m, numConfs=N_CONFORMERI, params=par))
    if not cids:
        raise SystemExit("nessun conformero per " + smiles)
    energie = AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=5000)
    scelto = cids[min(range(len(energie)), key=lambda i: energie[i][1])]
    fuori = Chem.Mol(m)
    fuori.RemoveAllConformers()
    fuori.AddConformer(m.GetConformer(scelto), assignId=True)
    return fuori


def specchia(m):
    """Immagine speculare: inverte la coordinata x di ogni atomo."""
    fuori = Chem.Mol(m)
    c = fuori.GetConformer()
    for i in range(fuori.GetNumAtoms()):
        p = c.GetAtomPosition(i)
        c.SetAtomPosition(i, (-p.x, p.y, p.z))
    return fuori


def _e_numero(x):
    try:
        float(x)
        return True
    except ValueError:
        return False


def esegui_xtb(binario, mol, cartella, nome, deutera=False, geometria=None):
    """Lancia xtb e restituisce (frequenze, intensita') dalle righe di vibspectrum.

    Per l'isotopologo si parte dalla geometria gia' ottimizzata del genitore e si calcola il
    solo hessiano: la sostituzione isotopica non cambia la superficie di energia potenziale,
    quindi riottimizzare sarebbe inutile, e partire dalla geometria MMFF non ottimizzata
    sarebbe sbagliato, perche' la differenza fra i due spettri finirebbe per misurare la
    distanza fra due geometrie invece dell'effetto delle masse.
    """
    xyz = os.path.join(cartella, nome + ".xyz")
    if geometria is not None:
        with open(xyz, "w") as f:
            f.write(open(geometria).read())
    else:
        Chem.MolToXYZFile(mol, xyz)
    cmd = [binario, xyz, "--gfn", "2", "--namespace", nome]
    if deutera:
        controllo = os.path.join(cartella, nome + ".inp")
        with open(controllo, "w") as f:
            f.write("$hess\n   element mass: 1,%.7f\n$end\n" % MASSA_D)
        cmd += ["--hess", "--input", controllo]
    else:
        cmd += ["--ohess"]
    reso = subprocess.run(cmd, cwd=cartella, capture_output=True, text=True)
    if reso.returncode != 0:
        sys.stderr.write(reso.stdout[-2000:] + reso.stderr[-2000:])
        raise SystemExit("xtb ha fallito su " + nome)
    spettro = os.path.join(cartella, nome + ".vibspectrum")
    tutti = []
    for riga in open(spettro):
        pezzi = riga.split()
        if pezzi and pezzi[0].isdigit():
            numeri = [x for x in pezzi[1:] if _e_numero(x)]
            if len(numeri) >= 2:
                tutti.append((float(numeri[-2]), float(numeri[-1])))
    # xtb elenca per primi i sei modi di traslazione e rotazione, che vanno tolti per
    # indice e non per soglia: con masse diverse uno di loro puo' uscire da una soglia
    # qualsiasi, e un numero diverso di modi fra due spettri li renderebbe non confrontabili.
    tutti = tutti[6:]
    atteso = 3 * mol.GetNumAtoms() - 6
    if len(tutti) != atteso:
        raise SystemExit(f"{nome}: {len(tutti)} modi invece di {atteso}")
    freq = np.array([t[0] for t in tutti])
    inte = np.array([t[1] for t in tutti])
    return freq, inte


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    D, uscita = sys.argv[1], sys.argv[2]
    binario = os.environ.get("XTB", "xtb")
    if "--xtb" in sys.argv:
        binario = sys.argv[sys.argv.index("--xtb") + 1]
    if not (os.path.isfile(binario) or
            subprocess.run(["which", binario], capture_output=True).returncode == 0):
        raise SystemExit(
            "xtb non trovato. E' un eseguibile, non un pacchetto Python: scaricarlo dai\n"
            "rilasci ufficiali su github.com/grimme-lab/xtb e indicarlo con --xtb PERCORSO\n"
            "oppure con la variabile d'ambiente XTB.")

    O = pd.read_csv(os.path.join(D, "odoranti_molecole_descrittori.csv")).set_index("mol_key")
    righe = []
    with tempfile.TemporaryDirectory() as lavoro:
        conformeri = {}
        for nome, (chiave, etichetta) in SPECIE.items():
            if nome in DEUTERATI:
                continue
            if nome in SPECULARI:
                conformeri[nome] = specchia(conformeri[SPECULARI[nome]])
            else:
                conformeri[nome] = conformero(O.loc[chiave, "isomeric_smiles"])
        for nome in DEUTERATI:
            conformeri[nome] = conformeri[DEUTERATI[nome]]

        for nome, (chiave, etichetta) in SPECIE.items():
            genitore = DEUTERATI.get(nome)
            geo = os.path.join(lavoro, genitore + ".xtbopt.xyz") if genitore else None
            freq, inte = esegui_xtb(binario, conformeri[nome], lavoro, nome,
                                    deutera=genitore is not None, geometria=geo)
            print(f"{nome:14s} {len(freq):4d} modi, "
                  f"{freq.min():7.1f} - {freq.max():7.1f} cm-1, "
                  f"intensita' totale {inte.sum():8.1f} km/mol")
            for f, i in zip(freq, inte):
                righe.append({"specie": nome, "etichetta": etichetta,
                              "frequenza_cm1": round(f, 2), "intensita_km_mol": round(i, 5)})

    pd.DataFrame(righe).to_csv(uscita, index=False)
    print("\nscritto", uscita, f"({len(righe)} modi su {len(SPECIE)} specie)")


if __name__ == "__main__":
    main()
