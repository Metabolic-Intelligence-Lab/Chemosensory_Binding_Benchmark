"""RMSD pose co-foldate vs riferimento sperimentale.
Allineamento CA (predetto -> sperimentale), poi RMSD simmetrico RDKit CalcRMS
su molecole con ordini di legame assegnati dal template SMILES."""
import os, re, sys, glob, json, warnings
import numpy as np, pandas as pd
from Bio.PDB import MMCIFParser, PDBParser, Superimposer
from Bio.PDB.Polypeptide import three_to_index, index_to_one
from Bio import Align
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign, rdFMCS
warnings.filterwarnings("ignore"); RDLogger.DisableLog("rdApp.*")

P = MMCIFParser(QUIET=True)
PP = PDBParser(QUIET=True)
def parse(path, name="s"):
    return (PP if path.lower().endswith(".pdb") else P).get_structure(name, path)[0]
aligner = Align.PairwiseAligner(open_gap_score=-10, extend_gap_score=-0.5,
                               match_score=2, mismatch_score=-1, mode="global")

def seq_res(chain):
    s, res = "", []
    for r in chain:
        if r.id[0] != " ": continue
        try: s += index_to_one(three_to_index(r.get_resname()))
        except Exception: s += "X"
        res.append(r)
    return s, res

def align_ca(pred_ch, ref_ch):
    sp, rp = seq_res(pred_ch); sr, rr = seq_res(ref_ch)
    aln = aligner.align(sp, sr)[0]
    fixed, moving = [], []
    for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
        for k in range(a1 - a0):
            pi, ri = a0 + k, b0 + k
            if "CA" in rp[pi] and "CA" in rr[ri]:
                moving.append(rp[pi]["CA"]); fixed.append(rr[ri]["CA"])
    su = Superimposer(); su.set_atoms(fixed, moving)
    return su.rotran, su.rms, len(fixed)

def res_to_mol(res, smiles, rot=None):
    """Residuo Bio.PDB -> RDKit Mol con ordini di legame dal template SMILES."""
    atoms = [a for a in res if a.element not in ("H", "D")]
    lines = []
    for i, a in enumerate(atoms):
        c = a.coord
        if rot is not None: c = np.dot(c, rot[0]) + rot[1]
        el = a.element.capitalize() if len(a.element) > 1 else a.element
        lines.append("HETATM%5d %-4s %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s" %
                     (i + 1, a.get_id()[:4], "LIG", 1, c[0], c[1], c[2], el.rjust(2)))
    blk = "\n".join(lines) + "\nEND\n"
    m = Chem.MolFromPDBBlock(blk, sanitize=False, removeHs=True, proximityBonding=True)
    if m is None: return None
    tmpl = Chem.MolFromSmiles(smiles)
    if tmpl is None: return None
    tmpl = Chem.RemoveHs(tmpl)
    try:
        return AllChem.AssignBondOrdersFromTemplate(tmpl, m)
    except Exception:
        try:
            Chem.SanitizeMol(m, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
            return m
        except Exception:
            return None

def rmsd_sym(prb, ref):
    """RMSD invariante per simmetria, senza riallineamento (CalcRMS non allinea)."""
    try:
        return float(rdMolAlign.CalcRMS(prb, ref)), "CalcRMS"
    except Exception:
        pass
    try:
        mcs = rdFMCS.FindMCS([prb, ref], timeout=20, ringMatchesRingOnly=True,
                             atomCompare=rdFMCS.AtomCompare.CompareElements,
                             bondCompare=rdFMCS.BondCompare.CompareAny,
                             matchValences=False, completeRingsOnly=False)
        q = Chem.MolFromSmarts(mcs.smartsString)
        mps = prb.GetSubstructMatches(q, uniquify=False, maxMatches=2000)
        mrs = ref.GetSubstructMatches(q, uniquify=False, maxMatches=2000)
        if not mps or not mrs: return np.nan, "fallito"
        cp, cr = prb.GetConformer(), ref.GetConformer()
        best = np.inf
        for mp in mps:
            for mr in mrs:
                d = np.array([np.array(cp.GetAtomPosition(i)) - np.array(cr.GetAtomPosition(j))
                              for i, j in zip(mp, mr)])
                best = min(best, float(np.sqrt((d ** 2).sum(axis=1).mean())))
        return best, f"MCS({len(mps[0])})"
    except Exception as e:
        return np.nan, f"errore:{type(e).__name__}"

def conf_json(pdir, pdb):
    out = {}
    for f in glob.glob(os.path.join(pdir, "confidence_*.json")):
        m = re.search(r"model_(\d+)", os.path.basename(f))
        try: out[int(m.group(1))] = json.load(open(f))
        except Exception: pass
    return out

def run(outdir, refdir, pannello_csv, dest, col_pdb="pdb_id"):
    pan = pd.read_csv(pannello_csv).set_index(col_pdb)
    righe, permod = [], []
    for d in sorted(glob.glob(os.path.join(outdir, "boltz_results_*"))):
        pdb = os.path.basename(d).replace("boltz_results_", "")
        if pdb not in pan.index: continue
        info = pan.loc[pdb]
        pdir = os.path.join(d, "predictions", pdb)
        preds = sorted(glob.glob(os.path.join(pdir, f"{pdb}_model_*.*")))
        if not preds:
            righe.append(dict(pdb_id=pdb, stato="nessuna predizione")); continue
        conf = conf_json(pdir, pdb)
        ref = P.get_structure(pdb, os.path.join(refdir, f"{pdb}.cif"))[0]
        ref_ch = ref[info.catena]
        ref_res = [r for r in ref.get_residues() if r.get_resname() == info.ligando and r.id[0] != " "]
        if not ref_res:
            righe.append(dict(pdb_id=pdb, stato="ligando di riferimento assente")); continue
        ref_mols = [m for m in (res_to_mol(r, info.smiles) for r in ref_res) if m is not None]
        if not ref_mols:
            righe.append(dict(pdb_id=pdb, stato="riferimento non interpretabile")); continue
        for p in preds:
            k = int(re.search(r"model_(\d+)", p).group(1))
            st = parse(p, "p")
            if "A" not in st or "L" not in st:
                permod.append(dict(pdb_id=pdb, modello=k, nota="catena mancante")); continue
            rot, rms_ca, n_ca = align_ca(st["A"], ref_ch)
            pl = [r for r in st["L"].get_residues()]
            pm = res_to_mol(pl[0], info.smiles, rot=rot) if pl else None
            if pm is None:
                permod.append(dict(pdb_id=pdb, modello=k, nota="predetto non interpretabile")); continue
            vals = [rmsd_sym(pm, rm) for rm in ref_mols]
            vals = [v for v in vals if not np.isnan(v[0])] or [(np.nan, "fallito")]
            rms, meth = min(vals, key=lambda v: v[0] if not np.isnan(v[0]) else np.inf)
            cj = conf.get(k, {})
            permod.append(dict(pdb_id=pdb, modello=k, rmsd_A=rms, metodo=meth,
                               rmsd_CA_A=rms_ca, n_CA=n_ca,
                               confidence_score=cj.get("confidence_score"),
                               ligand_iptm=cj.get("ligand_iptm"), iptm=cj.get("iptm"),
                               complex_plddt=cj.get("complex_plddt")))
        sub = [r for r in permod if r["pdb_id"] == pdb and r.get("rmsd_A") is not None
               and not (isinstance(r.get("rmsd_A"), float) and np.isnan(r["rmsd_A"]))]
        if not sub:
            righe.append(dict(pdb_id=pdb, stato="nessun RMSD calcolabile")); continue
        r0 = [r for r in sub if r["modello"] == 0]
        rec = dict(pdb_id=pdb, stato="ok",
                   rmsd_rango1_A=r0[0]["rmsd_A"] if r0 else np.nan,
                   rmsd_migliore_A=min(r["rmsd_A"] for r in sub),
                   n_modelli=len(sub),
                   confidence_score=r0[0]["confidence_score"] if r0 else np.nan,
                   ligand_iptm=r0[0]["ligand_iptm"] if r0 else np.nan,
                   rmsd_CA_A=r0[0]["rmsd_CA_A"] if r0 else np.nan,
                   metodo=r0[0]["metodo"] if r0 else "")
        for col in ("famiglia", "ligando", "n_atomi_pesanti", "data_rilascio", "periodo", "nel_pilota", "smiles"):
            if col in pan.columns: rec[col] = info[col]
        righe.append(rec)
    pd.DataFrame(righe).to_csv(dest + "_per_complesso.csv", index=False)
    pd.DataFrame(permod).to_csv(dest + "_per_modello.csv", index=False)
    print("complessi:", len(righe), "| modelli:", len(permod))

if __name__ == "__main__":
    run(*sys.argv[1:])
