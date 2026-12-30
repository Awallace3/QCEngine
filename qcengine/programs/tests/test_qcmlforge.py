"""Tests for the QCMLForge FF6-DH harness. Weights must be cached or QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED=1 set."""

import numpy as np
import pytest
import qcelemental as qcel
from qcelemental.testing import compare_values

import qcengine as qcng
from qcengine.testing import checkver_and_convert, from_v2, schema_versions, uusing

OMOL, OPOLY = "omol25|wb97m-v/def2-tzvpd", "opoly26|wb97m-v/def2-tzvpd"

WATER_DIMER = """
0 1
O  0.00  0.00 0.0
H  0.96  0.00 0.0
H -0.24  0.93 0.0
--
0 1
O  2.90  0.10 0.2
H  3.10  1.00 0.4
H  3.60 -0.40 0.1
units angstrom
"""
NACL = """
1 1
Na 0.0 0.0 0.0
--
-1 1
Cl 2.6 0.0 0.0
units angstrom
"""


def _input(models, nodename, molecule, driver="energy", method="ff6-dh", keywords=None):
    spec = {"driver": driver, "model": {"method": method, "basis": None}, "keywords": keywords or {}}
    if from_v2(nodename):
        return models.AtomicInput(molecule=molecule, specification=spec)
    return models.AtomicInput(molecule=molecule, **spec)


def _energy(molecule, **keywords):
    inp = _input(qcel.models.v2, "as_v2", molecule, keywords=keywords)
    return qcng.compute(inp, "qcmlforge", raise_error=True).return_result


@uusing("qcmlforge")
@pytest.mark.parametrize(
    "molecule, group, expected_ev",
    [
        # absolute energies [eV] from the QCMLForge test suite, computed with the original implementation
        pytest.param(WATER_DIMER, OMOL, -4159.57416411, id="water_dimer-omol25"),
        pytest.param(NACL, OPOLY, -16940.06367497, id="nacl-opoly26"),
    ],
)
def test_qcmlforge_energy(molecule, group, expected_ev, schema_versions, request):
    models, retver, _ = schema_versions

    molecule = models.Molecule.from_data(molecule)
    atomic_input = _input(models, request.node.name, molecule, keywords={"group": group})
    atomic_input = checkver_and_convert(atomic_input, request.node.name, "pre")
    result = qcng.compute(atomic_input, "qcmlforge", raise_error=True, return_version=retver)
    result = checkver_and_convert(result, request.node.name, "post")

    expected = expected_ev * qcng.units.ureg.conversion_factor("eV", "hartree")
    assert compare_values(expected, result.return_result, atol=2.0e-6)
    assert result.properties.return_energy == result.return_result
    assert result.extras["qcmlforge"]["group"] == group


@uusing("qcmlforge")
def test_qcmlforge_charge():
    """The molecular charge reaches the model, including with a neutral or charged ghost partner."""
    from apnet_pt.ff6_dh import FF6DH, pack

    dimer = qcel.models.v2.Molecule.from_data(NACL)
    native = FF6DH.from_pretrained()(pack([11], [[0, 0, 0]], [1], [1]), absolute=True).item()
    native *= qcng.units.ureg.conversion_factor("eV", "hartree")

    assert compare_values(native, _energy(dimer.get_fragment(0)), atol=1.0e-8)
    assert _energy(dimer.get_fragment(0, 1)) == _energy(dimer.get_fragment(0))


@uusing("qcmlforge")
@pytest.mark.parametrize("ghost_first", [False, True])
@pytest.mark.parametrize("shift", [-2.0, 0.0, 3.0, 1000.0])
def test_qcmlforge_ghosts_are_inert(shift, ghost_first):
    """Neither the presence, position nor ordering of ghost atoms changes the energy.

    Shifts [Angstrom] along the O-O axis place the ghost water from 0.9 A off the real oxygen to far outside any cutoff.
    """
    water, ghost = WATER_DIMER.replace("units angstrom", "").replace("0 1", "").split("--")
    ghost = "\n".join(
        f"@{el} {float(x) + shift} {y} {z}" for el, x, y, z in (line.split() for line in ghost.strip().splitlines())
    )
    atoms = [ghost, water] if ghost_first else [water, ghost]
    kwargs = {"fix_com": True, "fix_orientation": True}
    alone = qcel.models.v2.Molecule.from_data(f"0 1\n{water}\nunits angstrom", **kwargs)
    ghosted = qcel.models.v2.Molecule.from_data("0 1\n" + "\n".join(atoms) + "\nunits angstrom", **kwargs)
    assert ghosted.real.tolist() == ([False] * 3 + [True] * 3 if ghost_first else [True] * 3 + [False] * 3)

    result = qcng.compute(_input(qcel.models.v2, "as_v2", ghosted), "qcmlforge", raise_error=True)
    assert compare_values(_energy(alone), result.return_result, atol=1.0e-9)
    # the ghosts are still part of the record
    assert result.input_data.molecule == ghosted
    assert result.molecule == ghosted
    assert result.properties.calcinfo_natom == 6


@uusing("qcmanybody")
@uusing("qcmlforge")
def test_qcmlforge_manybody_counterpoise():
    """Without a basis there is no superposition error: CP equals no-CP and both equal E(AB) - E(A) - E(B)."""
    from apnet_pt.ff6_dh import FF6DH, pack
    from qcmanybody.models.v2 import ManyBodyInput

    dimer = qcel.models.v2.Molecule(**qcng.get_molecule("eneyne", return_dict=True))
    mbe = ManyBodyInput(
        molecule=dimer,
        specification={
            "driver": "energy",
            "keywords": {"bsse_type": ["cp", "nocp"], "return_total_data": True},
            "specification": {"program": "qcmlforge", "driver": "energy", "model": {"method": "ff6-dh"}},
            "protocols": {"cluster_results": "all"},
        },
    )
    result = qcng.compute(mbe, "qcmanybody", raise_error=True)
    # AB, A and B, plus A and B each with the other as ghosts
    assert len(result.cluster_results) == 5
    assert sum(not all(r.molecule.real) for r in result.cluster_results.values()) == 2

    props = result.properties
    cp = props.cp_corrected_interaction_energy_through_2_body
    assert compare_values(props.nocp_corrected_interaction_energy_through_2_body, cp, atol=1.0e-9)

    batch = pack(
        dimer.atomic_numbers,
        dimer.geometry * qcel.constants.bohr2angstroms,
        counts=[[len(f) for f in dimer.fragments]],
        charges=[[0, 0]],
    )
    native = FF6DH.from_pretrained().three_pass(batch).item()
    assert compare_values(native, cp * qcel.constants.hartree2kcalmol, atol=1.0e-3)


@uusing("qcmlforge")
def test_qcmlforge_model_reuse():
    harness = qcng.get_program("qcmlforge")
    assert harness.load_model("ff6-dh") is harness.load_model("FF6-DH")


@uusing("qcmlforge")
@pytest.mark.parametrize(
    "molecule, options, match",
    [
        pytest.param("0 1\nHe 0 0 0", {"driver": "gradient"}, "gradient not implemented", id="driver"),
        pytest.param("0 1\nHe 0 0 0", {"method": "ff6-dh-direct"}, "not recognized", id="method"),
        pytest.param("0 1\nHe 0 0 0", {"keywords": {"device": "cuda"}}, "device", id="keyword"),
        pytest.param("0 1\nHe 0 0 0", {"keywords": {"group": "bad"}}, "group", id="group"),
        pytest.param("0 1\nHe 0 0 0", {"keywords": {"group": OPOLY}}, "absolute energy reference", id="reference"),
        pytest.param("0 1\nNe 0 0 0", {}, "unsupported element", id="element"),
        pytest.param("0 3\nO 0 0 0", {}, "singlet", id="triplet"),
        pytest.param("1 2\nHe 0 0 0", {}, "singlet", id="doublet"),
        pytest.param("0 1\n@He 0 0 0", {}, "counts", id="all_ghost"),
    ],
)
def test_qcmlforge_input_errors(molecule, options, match, schema_versions, request):
    models, retver, _ = schema_versions

    atomic_input = _input(models, request.node.name, models.Molecule.from_data(molecule), **options)
    atomic_input = checkver_and_convert(atomic_input, request.node.name, "pre")
    with pytest.raises(qcng.exceptions.InputError, match=match):
        qcng.compute(atomic_input, "qcmlforge", raise_error=True, return_version=retver)
