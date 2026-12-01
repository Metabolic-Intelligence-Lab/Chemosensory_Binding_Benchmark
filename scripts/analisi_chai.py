"""RMSD delle pose Chai-1 e accordo con Boltz-2 sullo stesso pannello."""
import sys, os, glob, json, re, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
import importlib.util
spec = importlib.util.spec_from_file_location("r2", "rmsd2.py")
r2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(r2)

def main(chai_dir, refdir, pannello_csv, boltz_csv, dest):
    pan = pd.read_csv(pannello_csv).set_index("pdb_id")
    righe = []
    for d in sorted(glob.glob(os.path.join(chai_dir, "*"))):
        pdb = os.path.basename(d)
        if pdb not in pan.index: continue
        info = pan.loc[pdb]
        preds = sorted(glob.glob(os.path.join(d, "pred.model_idx_*.cif")))
        if not preds:
            righe.append(dict(pdb_id=pdb, stato="nessuna predizione")); continue
        ref = r2.P.get_structure(pdb, os.path.join(refdir, f"{pdb}.cif"))[0]
        ref_ch = ref[info.catena]
        ref_res = [x for x in ref.get_residues() if x.get_resname() == info.ligando and x.id[0] != " "]
        if not ref_res:
            righe.append(dict(pdb_id=pdb, stato="ligando di riferimento assente")); continue
        ref_mols = [m for m in (r2.res_to_mol(x, info.smiles) for x in ref_res) if m is not None]
        if not ref_mols:
            righe.append(dict(pdb_id=pdb, stato="riferimento non interpretabile")); continue
        vals, confs = [], []
        for p in preds:
            k = int(re.search(r"model_idx_(\d+)", p).group(1))
            st = r2.parse(p, "p")
            chains = list(st.get_chains())
            prot = max(chains, key=lambda c: sum(1 for x in c if x.id[0] == " "))
            lig = [x for c in chains for x in c if x.id[0] != " " and x.get_resname() not in ("HOH",)]
            if not lig: continue
            try:
                rot, rms_ca, n_ca = r2.align_ca(prot, ref_ch)
            except Exception:
                continue
            pm = r2.res_to_mol(lig[0], info.smiles, rot=rot)
            if pm is None: continue
            vv = [r2.rmsd_sym(pm, rm) for rm in ref_mols]
            vv = [x for x in vv if not np.isnan(x[0])] or [(np.nan, "fallito")]
            rms, meth = min(vv, key=lambda x: x[0] if not np.isnan(x[0]) else np.inf)
            vals.append((k, rms, rms_ca, meth))
            sj = os.path.join(d, f"scores.model_idx_{k}.npz")
            if os.path.exists(sj):
                try:
                    z = np.load(sj)
                    confs.append((k, float(z["aggregate_score"][0]) if "aggregate_score" in z else np.nan,
                                  float(z["ptm"][0]) if "ptm" in z else np.nan,
                                  float(z["iptm"][0]) if "iptm" in z else np.nan))
                except Exception: pass
        if not vals:
            righe.append(dict(pdb_id=pdb, stato="nessun RMSD calcolabile")); continue
        vals.sort()
        cd = {k: (a, p_, i_) for k, a, p_, i_ in confs}
        rec = dict(pdb_id=pdb, stato="ok", rmsd_rango1_A=vals[0][1],
                   rmsd_migliore_A=min(v[1] for v in vals), n_modelli=len(vals),
                   rmsd_CA_A=vals[0][2], metodo=vals[0][3],
                   aggregate_score=cd.get(0, (np.nan,)*3)[0], ptm=cd.get(0, (np.nan,)*3)[1],
                   iptm=cd.get(0, (np.nan,)*3)[2])
        for c in ("famiglia", "n_atomi_pesanti", "data_rilascio", "periodo", "smiles"):
            if c in pan.columns: rec[c] = info[c]
        righe.append(rec)
    C = pd.DataFrame(righe)
    C.to_csv(dest + "_per_complesso.csv", index=False)
    B = pd.read_csv(boltz_csv)
    M = C[C.stato == "ok"].merge(B[B.stato == "ok"], on="pdb_id", suffixes=("_chai", "_boltz"))
    from scipy import stats
    out = [f"CHAI-1 su {len(C[C.stato=='ok'])} complessi; confronto con Boltz-2 su {len(M)} in comune", ""]
    for nome, col in [("Chai-1", "rmsd_rango1_A_chai"), ("Boltz-2", "rmsd_rango1_A_boltz")]:
        k = int((M[col] < 2).sum())
        out.append(f"  {nome:8s}: {k}/{len(M)} = {100*k/len(M):.1f}% sotto 2 A   mediana {M[col].median():.2f} A")
    a = (M.rmsd_rango1_A_chai < 2); b = (M.rmsd_rango1_A_boltz < 2)
    out.append("")
    out.append(f"  concordanza sui successi: entrambi {int((a&b).sum())}, solo Chai {int((a&~b).sum())}, solo Boltz {int((~a&b).sum())}, nessuno {int((~a&~b).sum())}")
    tab = [[int((a&b).sum()), int((a&~b).sum())], [int((~a&b).sum()), int((~a&~b).sum())]]
    try:
        out.append(f"  McNemar (differenza fra i due): p = {stats.binomtest(tab[0][1], tab[0][1]+tab[1][0], 0.5).pvalue:.3f}")
    except Exception: pass
    rho, p = stats.spearmanr(M.rmsd_rango1_A_chai, M.rmsd_rango1_A_boltz)
    out.append(f"  correlazione fra gli RMSD dei due modelli: rho = {rho:+.3f}, p = {p:.2e}")
    M["consenso_A"] = np.abs(M.rmsd_rango1_A_chai - M.rmsd_rango1_A_boltz)
    out.append("")
    out.append("  L'ACCORDO FRA I DUE MODELLI PREDICE L'ACCURATEZZA?")
    for nome, col, tgt in [("distanza fra le due pose", "consenso_A", "rmsd_rango1_A_boltz"),
                           ("confidenza Boltz-2", "confidence_score", "rmsd_rango1_A_boltz"),
                           ("confidenza Chai-1", "aggregate_score", "rmsd_rango1_A_chai")]:
        s = M[[col, tgt]].dropna()
        if len(s) > 5:
            rr, pp = stats.spearmanr(s[col], s[tgt])
            out.append(f"    {nome:26s} vs RMSD: rho = {rr:+.3f}, p = {pp:.4f}  (n = {len(s)})")
    M.to_csv(dest + "_confronto.csv", index=False)
    txt = "\n".join(out); open(dest + ".txt", "w").write(txt); print(txt)

if __name__ == "__main__":
    main(*sys.argv[1:])
