"""Freeze the benchmark geometries (run locally; needs the X23 and OMol25 pickles).

X23 monomers and nearest-contact dimers come from the crystal many-body tables; OMol25 dimers are
neutral-or-charged closed-shell pairs picked by atom count from the held-out split with a fixed seed.
Writes inputs.json: {set: [{"id", "natom", "molecule"}...]} with QCSchema v1 molecule dicts.
"""
import hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import qcelemental as qcel

X23 = Path("/home/awallace43/gits/ai4science_qc/data/crystals/x23_dfs/main_df.pkl")
OMOL = Path("/home/awallace43/data/omol25-splinter-sapt0indu-v1/raw/splinter_omol25_sapt0indu_v1_test.pkl")
A2B = qcel.constants.conversion_factor("angstrom", "bohr")


def mol(sym, geom_bohr, charge=0):
    m = qcel.models.Molecule(  # v1 layout, as QCFractal sends
        symbols=list(sym), geometry=np.asarray(geom_bohr).ravel(), molecular_charge=charge,
                             molecular_multiplicity=1, fix_com=True, fix_orientation=True)
    nel = sum(qcel.periodictable.to_Z(s) for s in sym) - int(charge)
    assert nel % 2 == 0, (sym, charge)
    return json.loads(m.json())


def rmin(xyz):
    return np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)[np.triu_indices(len(xyz), 1)].min()


def x23():
    df = pd.read_pickle(X23)
    df = df[df["N-mer Name apprx"].fillna("").str.startswith("2mer") & df["output b3lyp"].notna() & df["mol apprx"].notna()]
    out = {}
    for crystal, g in df.groupby(df["output b3lyp"].str.extract(r"x23-crystals/([^/]+)/")[0]):
        row = g.sort_values("Minimum Monomer Separations (A) b3lyp").iloc[0]
        m = row["mol apprx"]
        out[crystal] = m
    return out


def main():
    dim = x23()
    print({k: len(v.symbols) for k, v in dim.items()})
    recs = {}

    def dimer(k):
        m = dim[k]
        recs[f"x23-{k}-dimer"] = mol(m.symbols, m.geometry)

    def monomer(k):
        m = dim[k]
        idx = list(m.fragments[0])
        recs[f"x23-{k}-monomer"] = mol(np.asarray(m.symbols)[idx], np.asarray(m.geometry).reshape(-1, 3)[idx])

    for k in SMALL_MONO:
        monomer(k)
    for k in SMALL_DIMER + MEDIUM_DIMER:
        dimer(k)

    om = pd.read_pickle(OMOL)
    om = om[om.source == "omol25"].reset_index(drop=True)
    om["n"] = [len(a) + len(b) for a, b in zip(om.ZA, om.ZB)]
    light = [set(np.r_[a, b].astype(int)) <= {1, 6, 7, 8, 9, 15, 16, 17} for a, b in zip(om.ZA, om.ZB)]
    om = om[light]
    print(om.n.describe())
    for n in OMOL_N:
        c = om[om.n == n].sample(frac=1, random_state=20261230)
        row = next(r for _, r in c.iterrows() if rmin(np.r_[r.RA, r.RB]) > 0.9)
        q = int(round(row.TQA + row.TQB))
        z = np.r_[row.ZA, row.ZB].astype(int)
        sym = [qcel.periodictable.to_E(int(i)) for i in z]
        recs[f"omol25-{n}at-{hashlib.sha256(str(row.id).encode()).hexdigest()[:8]}"] = mol(sym, np.r_[row.RA, row.RB] * A2B, q)

    table = [{"id": k, "natom": len(v["symbols"]), "charge": v["molecular_charge"], "molecule": v} for k, v in recs.items()]
    for t in table:
        g = np.asarray(t["molecule"]["geometry"]).reshape(-1, 3)
        d = np.linalg.norm(g[:, None] - g[None], axis=-1)[np.triu_indices(len(g), 1)].min() / A2B
        print(f"{t['id']:40s} {t['natom']:3d} q={t['charge']:+.0f} rmin={d:.2f} A")
        assert d > 0.7
    out = Path(__file__).with_name("inputs.json")
    out.write_text(json.dumps(table, indent=0))
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())


SMALL_MONO = ["urea", "acetic_acid", "imidazole", "uracil", "cytosine", "hexamine"]
SMALL_DIMER = ["acetic_acid", "urea", "uracil", "formamide", "pyrazine", "succinic_acid"]
MEDIUM_DIMER = ["14-cyclohexanedione", "hexamine"]
OMOL_N = [16, 22, 40, 48, 56, 64, 72]
if __name__ == "__main__":
    main()
