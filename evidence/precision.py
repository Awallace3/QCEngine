"""Trace the energy difference between batches and single molecules to ORB float32 reference energies.

usage: python precision.py cuda inputs.json
"""
import json, os, sys, torch
import qcengine as q
from ase.data import atomic_numbers as Z

dev = sys.argv[1]
path = sys.argv[2]
model, ad = q.get_program("orb").load_model("orb-v3-direct-omol", dev)
ref = model.heads["energy"].reference
mols = [torch.tensor([Z[s] for s in i["molecule"]["symbols"]], device=dev) for i in json.load(open(path))]


def R(ms):
    return ref(torch.cat(ms), torch.tensor([len(m) for m in ms], device=dev)).double().reshape(-1).cpu()


w = ref.linear.weight.double().reshape(-1).cpu()
exact = torch.stack([torch.bincount(m.cpu(), minlength=len(w))[: len(w)].double() @ w for m in mols])
one = torch.cat([R([m]) for m in mols])
H = 27.211386
print("ref dtype", ref.linear.weight.dtype, "range eV", exact.abs().min().item(), exact.abs().max().item())
print("scalar vs exact: max %.2e Eh" % ((one - exact).abs().max() / H))
for n in (2, 4, 8, 16, 32, 64, 100, 120, 128):
    b = torch.cat([R(mols[i : i + n]) for i in range(0, 128, n)])
    d = (b - one).abs()
    print(
        n,
        "batch vs scalar max %.2e Eh = %.7f eV; differing %d; at |ref| %.0f eV; batch vs exact %.2e Eh"
        % (d.max() / H, d.max(), (d > 0).sum(), exact[d.argmax()].abs(), (b - exact).abs().max() / H),
    )
# whole energy, split into the network's part and the reference
import numpy as np
from ase import Atoms

at = [
    Atoms(
        numbers=[Z[s] for s in i["molecule"]["symbols"]],
        positions=np.array(i["molecule"]["geometry"]).reshape(-1, 3) * 0.529177210903,
        info={"charge": i["molecule"]["molecular_charge"], "spin": i["molecule"]["molecular_multiplicity"]},
    )
    for i in json.load(open(path))
]


def full(a):
    g = ad.from_ase_atoms_list(a, device=dev)
    e = model.predict(g)["energy"].reshape(-1).double()
    r = ref(g.atomic_numbers, g.n_node).double().reshape(-1)
    return e.cpu(), (e - r).cpu()


s = [full([a]) for a in at]
se, si = [torch.cat(x) for x in zip(*s)]
for n in (16, 32, 64, 96, 128):
    o = [full(at[i : i + n]) for i in range(0, 128, n)]
    e, i = [torch.cat(x) for x in zip(*o)]
    print(
        "full",
        n,
        "total %.2e Eh (n>1e-6: %d)  network part %.2e Eh"
        % ((e - se).abs().max() / H, ((e - se).abs() / H > 1e-6).sum(), (i - si).abs().max() / H),
    )
