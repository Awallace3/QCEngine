"""Tests for the QCMLForge harness. Weights must be cached or QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED=1 set."""

import numpy as np
import pytest
import qcelemental as qcel
from qcelemental.testing import compare_values

import qcengine as qcng
from qcengine.testing import checkver_and_convert, from_v2, schema_versions, uusing

KCAL = qcel.constants.hartree2kcalmol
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


def _input(models, nodename, molecule, driver="energy", method="apnet2", keywords=None):
    spec = {"driver": driver, "model": {"method": method, "basis": None}, "keywords": keywords or {}}
    if from_v2(nodename):
        return models.AtomicInput(molecule=molecule, specification=spec)
    return models.AtomicInput(molecule=molecule, **spec)


def _compute(molecule, method="apnet2", driver="energy", **keywords):
    inp = _input(qcel.models.v2, "as_v2", molecule, driver, method, keywords)
    return qcng.compute(inp, "qcmlforge", raise_error=True)


def _energy(molecule, method="apnet2", **keywords):
    return _compute(molecule, method, **keywords).return_result


# the dimer in the QCMLForge test suite
WATER_DIMER_REF = """
0 1
O 0.000000 0.000000  0.000000
H 0.758602 0.000000  0.504284
H 0.260455 0.000000 -0.872893
--
0 1
O 3.000000 0.500000  0.000000
H 3.758602 0.500000  0.504284
H 3.260455 0.500000 -0.872893
units angstrom
"""
WATER_CHLORIDE = """
0 1
O  0.00  0.00 0.0
H  0.96  0.00 0.0
H -0.24  0.93 0.0
--
-1 1
Cl 3.10  0.00 0.0
units angstrom
"""


@uusing("qcmlforge")
@pytest.mark.parametrize(
    "keywords, expected",
    [
        # total, elst, exch, ind, disp [kcal/mol] from the QCMLForge test suite
        pytest.param({}, [-2.67262248, -3.41546969, 2.33096213, -0.61418158, -0.97393334], id="default"),
        pytest.param(
            {"weights": "ap2_tf_paper"}, [-2.61708314, -3.52547402, 2.46066155, -0.58232477, -0.96994591], id="paper"
        ),
    ],
)
def test_qcmlforge_apnet2(keywords, expected, schema_versions, request):
    """The interaction energy is the energy, with components as Psi4 names them for SAPT."""
    models, retver, _ = schema_versions

    atomic_input = _input(
        models, request.node.name, models.Molecule.from_data(WATER_DIMER_REF), method="APNet2", keywords=keywords
    )
    atomic_input = checkver_and_convert(atomic_input, request.node.name, "pre")
    result = qcng.compute(atomic_input, "qcmlforge", raise_error=True, return_version=retver)
    result = checkver_and_convert(result, request.node.name, "post")

    qcvars = result.extras["qcvars"]
    terms = ["TOTAL", "ELST", "EXCH", "IND", "DISP"]
    assert compare_values(expected, [qcvars[f"SAPT {term} ENERGY"] * KCAL for term in terms], atol=2.0e-5)
    assert result.return_result == result.properties.return_energy
    assert result.return_result == qcvars["SAPT TOTAL ENERGY"] == qcvars["CURRENT ENERGY"]
    assert result.extras["qcmlforge"]["weights"] == keywords.get("weights", "qcmlforge")


@uusing("qcmlforge")
def test_qcmlforge_apnet2_charged():
    """Fragment charges and single-atom fragments work, in either order."""
    from apnet_pt.pretrained_models import apnet2_model_predict

    dimer = qcel.models.v2.Molecule.from_data(WATER_CHLORIDE)
    swapped = qcel.models.v2.Molecule.from_data(
        "\n--\n".join(WATER_CHLORIDE.replace("units angstrom", "").split("--")[::-1]) + "units angstrom"
    )
    native = apnet2_model_predict([dimer], compile=False, use_GPU=False)[0, 0]

    assert compare_values(native, _energy(dimer) * KCAL, atol=1.0e-5)
    assert compare_values(native, _energy(swapped) * KCAL, atol=1.0e-5)


@uusing("qcmlforge")
def test_qcmlforge_apnet2_ghosts_are_inert():
    """Ghost atoms, within a monomer or as their own fragment, do not change the interaction energy."""
    a, b = WATER_DIMER.replace("units angstrom", "").split("--")
    kwargs = {"fix_com": True, "fix_orientation": True}
    ghosted = qcel.models.v2.Molecule.from_data(
        f"{a}@H 1.4 0.1 0.1\n--\n{b}--\n0 1\n@O 1.5 0.0 1.5\nunits angstrom", **kwargs
    )
    assert ghosted.real.sum() == 6 and len(ghosted.fragments) == 3

    result = _compute(ghosted)
    assert compare_values(
        _energy(qcel.models.v2.Molecule.from_data(WATER_DIMER, **kwargs)), result.return_result, atol=1.0e-9
    )
    assert result.molecule == ghosted
    assert result.properties.calcinfo_natom == 8


@uusing("qcmlforge")
def test_qcmlforge_dapnet2(schema_versions, request):
    """The result is the error of ``m1``, so subtracting it brings HF close to a correlated reference."""
    from apnet_pt.pretrained_models import dapnet2_model_predict

    models, retver, _ = schema_versions
    m1 = "HF/aug-cc-pVDZ/CP"
    dimer = models.Molecule.from_data(WATER_DIMER)
    atomic_input = _input(models, request.node.name, dimer, method="dapnet2", keywords={"m1": m1})
    atomic_input = checkver_and_convert(atomic_input, request.node.name, "pre")
    result = qcng.compute(atomic_input, "qcmlforge", raise_error=True, return_version=retver)
    result = checkver_and_convert(result, request.node.name, "post")

    native = dapnet2_model_predict([dimer], m1, "CCSD(T)/CBS/CP", compile=False, use_GPU=False)[0]
    error = result.return_result * KCAL
    assert compare_values(native, error, atol=1.0e-5)
    assert result.properties.return_energy == result.return_result
    assert result.extras["qcmlforge"] == {"m1": m1, "m2": "CCSD(T)/CBS/CP"}

    # Psi4 1.11 counterpoise-corrected interaction energies [kcal/mol]
    hf_adz, mp2_cbs = -2.39594, -3.85162
    assert abs(hf_adz - error - mp2_cbs) < 0.3 < abs(hf_adz - mp2_cbs)


@uusing("qcmlforge")
@pytest.mark.parametrize(
    "molecule, group, expected_ev",
    [
        # absolute energies [eV] from the QCMLForge test suite, computed with the original implementation
        pytest.param(WATER_DIMER, OMOL, -4159.57416411, id="water_dimer-omol25"),
        pytest.param(NACL, OPOLY, -16940.06367497, id="nacl-opoly26"),
    ],
)
def test_qcmlforge_ff6dh_energy(molecule, group, expected_ev, schema_versions, request):
    models, retver, _ = schema_versions

    molecule = models.Molecule.from_data(molecule)
    atomic_input = _input(models, request.node.name, molecule, method="ff6-dh", keywords={"group": group})
    atomic_input = checkver_and_convert(atomic_input, request.node.name, "pre")
    result = qcng.compute(atomic_input, "qcmlforge", raise_error=True, return_version=retver)
    result = checkver_and_convert(result, request.node.name, "post")

    expected = expected_ev * qcng.units.ureg.conversion_factor("eV", "hartree")
    assert compare_values(expected, result.return_result, atol=2.0e-6)
    assert result.properties.return_energy == result.return_result
    assert result.extras["qcmlforge"]["group"] == group


@uusing("qcmlforge")
def test_qcmlforge_ff6dh_charge():
    """The molecular charge reaches the model, including with a neutral or charged ghost partner."""
    from apnet_pt.ff6_dh import FF6DH, pack

    dimer = qcel.models.v2.Molecule.from_data(NACL)
    native = FF6DH.from_pretrained()(pack([11], [[0, 0, 0]], [1], [1]), absolute=True).item()
    native *= qcng.units.ureg.conversion_factor("eV", "hartree")

    assert compare_values(native, _energy(dimer.get_fragment(0), "ff6-dh"), atol=1.0e-8)
    assert _energy(dimer.get_fragment(0, 1), "ff6-dh") == _energy(dimer.get_fragment(0), "ff6-dh")


@uusing("qcmlforge")
@pytest.mark.parametrize("ghost_first", [False, True])
@pytest.mark.parametrize("shift", [-2.0, 0.0, 3.0, 1000.0])
def test_qcmlforge_ff6dh_ghosts_are_inert(shift, ghost_first):
    """Neither the presence, position nor ordering of ghost atoms changes the energy or forces, and ghosts feel none.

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

    alone = _compute(alone, "ff6-dh", "gradient")
    result = _compute(ghosted, "ff6-dh", "gradient")
    assert compare_values(alone.properties.return_energy, result.properties.return_energy, atol=1.0e-9)
    assert compare_values(alone.return_result, result.return_result[ghosted.real], atol=1.0e-8)
    assert not result.return_result[~ghosted.real].any()
    # the ghosts are still part of the record
    assert result.input_data.molecule == ghosted
    assert result.molecule == ghosted
    assert result.properties.calcinfo_natom == 6


@uusing("qcmlforge")
def test_qcmlforge_ff6dh_gradient(schema_versions, request):
    """The gradient matches the native forces and finite differences of the energy."""
    from apnet_pt.ff6_dh import FF6DH, pack

    models, retver, _ = schema_versions
    molecule = models.Molecule.from_data(WATER_DIMER, fix_com=True, fix_orientation=True)
    atomic_input = _input(models, request.node.name, molecule, "gradient", "ff6-dh")
    atomic_input = checkver_and_convert(atomic_input, request.node.name, "pre")
    result = qcng.compute(atomic_input, "qcmlforge", raise_error=True, return_version=retver)
    result = checkver_and_convert(result, request.node.name, "post")

    batch = pack(molecule.atomic_numbers, molecule.geometry * qcel.constants.bohr2angstroms, counts=[6], charges=[0])
    native = -FF6DH.from_pretrained().energy_forces(batch)[1].numpy()
    native *= qcel.constants.conversion_factor("eV/angstrom", "hartree/bohr")
    assert compare_values(native, result.return_result, atol=1.0e-7)
    assert compare_values(result.properties.return_gradient, result.return_result, atol=1.0e-12)

    dimer = qcel.models.v2.Molecule.from_data(WATER_DIMER, fix_com=True, fix_orientation=True)
    assert compare_values(_energy(dimer, "ff6-dh"), result.properties.return_energy, atol=1.0e-7)
    step = 1.0e-2
    for atom, axis in [(0, 0), (1, 0), (3, 1)]:
        energies = []
        for sign in (1, -1):
            geometry = np.array(dimer.geometry)
            geometry[atom, axis] += sign * step
            energies.append(_energy(dimer.model_copy(update={"geometry": geometry}), "ff6-dh"))
        numerical = (energies[0] - energies[1]) / (2 * step)
        assert compare_values(numerical, result.return_result[atom, axis], atol=1.0e-4)


@uusing("qcmanybody")
@uusing("qcmlforge")
def test_qcmlforge_ff6dh_manybody_counterpoise():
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
    assert harness.load_apnet2("qcmlforge") is harness.load_apnet2("qcmlforge")
    assert harness.load_ff6_dh() is harness.load_ff6_dh()
    assert harness.load_ff6_dh("float64") is not harness.load_ff6_dh()
    assert harness.load_ff6_dh("float64") is harness.load_ff6_dh("float64", "cpu")


@uusing("qcmlforge")
@pytest.mark.parametrize("method, keywords", [("apnet2", {}), ("dapnet2", {"m1": "HF/aug-cc-pVDZ/CP"})])
def test_qcmlforge_batch_dimers(method, keywords):
    """Both interaction models accept a list of dimers, not isolated monomers."""
    models = qcel.models.v2
    dimers = [models.Molecule.from_data(s) for s in (WATER_CHLORIDE, WATER_DIMER_REF)]
    inputs = [_input(models, "as_v2", m, method=method, keywords=keywords) for m in dimers]
    inputs.insert(1, _input(models, "as_v2", dimers[0].get_fragment(0), method=method, keywords=keywords))
    first, bad, last = qcng.compute_batch(inputs, "qcmlforge")
    assert not bad.success and "two fragments" in bad.error.error_message
    for mol, result in zip(dimers, [first, last]):
        assert result.provenance.batch_size == 3
        assert result.molecule == mol
        scalar = _compute(mol, method, **keywords)
        assert result.return_result == pytest.approx(scalar.return_result, abs=1e-7)
        if method == "apnet2":
            assert result.extras["qcvars"] == pytest.approx(scalar.extras["qcvars"], abs=1e-7)


@uusing("qcmlforge")
@pytest.mark.parametrize("driver", ["energy", "gradient"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_qcmlforge_batch_ff6dh(driver, dtype, capfd):
    """One forward pass, including different real atom counts, charged fragments and ghosts."""
    from apnet_pt.ff6_dh import pack

    models = qcel.models.v2
    water = models.Molecule.from_data(WATER_DIMER)
    charged = models.Molecule.from_data(NACL).get_fragment(0, 1)
    mols = [water, charged, water.get_fragment(1, 0)]
    inputs = [_input(models, "as_v2", m, driver, "ff6-dh", {"dtype": dtype}) for m in mols]
    model = qcng.get_program("qcmlforge").load_ff6_dh(dtype)
    calls = []
    hook = model.register_forward_pre_hook(lambda _, args: calls.append(args[0]["n"]))
    try:
        results = qcng.compute_batch(inputs, "qcmlforge", raise_error=True)
    finally:
        hook.remove()
    assert calls == [3]
    assert not capfd.readouterr().out
    if driver == "gradient":
        # Compare the packed forces directly: mixed-precision reductions can differ
        # between a batch and scalar calls even when every atom is mapped correctly.
        native = pack(
            np.concatenate([m.atomic_numbers[m.real] for m in mols]),
            np.vstack([m.geometry[m.real] for m in mols]) * qcng.units.ureg.conversion_factor("bohr", "angstrom"),
            counts=[6, 1, 3],
            charges=[0, 1, 0],
        )
        _, forces = model.energy_forces(native)
        gradients = -forces.numpy() * qcng.units.ureg.conversion_factor("eV/angstrom", "hartree/bohr")
        np.testing.assert_allclose(
            np.vstack([r.return_result[r.molecule.real] for r in results]), gradients, rtol=0, atol=1e-10
        )
    energy_tol = 1e-10 if dtype == "float64" else 2e-6
    gradient_tol = 1e-10 if dtype == "float64" else 1e-5
    for inp, result in zip(inputs, results, strict=True):
        scalar = qcng.compute(inp, "qcmlforge", raise_error=True)
        assert result.provenance.batch_size == 3
        assert result.molecule == inp.molecule
        assert result.extras["qcmlforge"] == {"dtype": dtype, "device": "cpu", "group": OMOL}
        assert result.properties.return_energy == pytest.approx(scalar.properties.return_energy, abs=energy_tol)
        if driver == "gradient":
            np.testing.assert_allclose(result.return_result, scalar.return_result, rtol=0, atol=gradient_tol)
            assert not result.return_result[~inp.molecule.real].any()
        else:
            assert result.return_result == result.properties.return_energy


@uusing("qcmlforge")
def test_qcmlforge_batch_ff6dh_trimer():
    """The seven real subsets of a frozen ammonia trimer must cancel in double precision."""
    models = qcel.models.v2
    trimer = models.Molecule.from_data(
        """
        0 1
        N 2.04278704 2.04278704 2.04278704
        H 3.57657399 2.58959857 1.12367830
        H 1.12367830 3.57657399 2.58959857
        H 2.58959857 1.12367830 3.57657399
        --
        0 1
        N 2.80483290 7.65245284 -2.80483290
        H 1.27104595 7.10564131 -3.72394164
        H 3.72394164 6.11866589 -2.25802137
        H 2.25802137 8.57156158 -1.27104595
        --
        0 1
        N 7.65245284 6.89040699 2.80483290
        H 6.11866589 7.43721852 3.72394164
        H 8.57156158 8.42419394 2.25802137
        H 7.10564131 5.97129825 1.27104595
        units bohr
        """,
        fix_com=True,
        fix_orientation=True,
    )
    subsets = [[0], [1], [2], [0, 1], [0, 2], [1, 2], [0, 1, 2]]
    inputs = [
        _input(models, "as_v2", trimer.get_fragment(f), method="ff6-dh", keywords={"dtype": "float64"}) for f in subsets
    ]
    results = qcng.compute_batch(inputs, "qcmlforge", raise_error=True)
    assert all(r.provenance.batch_size == 7 for r in results)
    a, b, c, ab, ac, bc, abc = [r.return_result for r in results]
    # Independent FF6-DH E49 predictions from residuals (no absolute reference offsets), hartree.
    assert abc - ab - ac - bc + a + b + c == pytest.approx(0.00011377920274, abs=1e-10)
    scalar = qcng.compute_batch(inputs, "qcmlforge", max_batch_size=1, raise_error=True)
    assert ab - a - b == pytest.approx(
        scalar[3].return_result - scalar[0].return_result - scalar[1].return_result, abs=1e-10
    )


@uusing("qcmlforge")
def test_qcmlforge_batch_ff6dh_precision_and_errors():
    models = qcel.models.v2
    singlet = models.Molecule.from_data(WATER_DIMER)
    triplet = models.Molecule.from_data("0 3\nO 0 0 0")
    inputs = [
        _input(models, "as_v2", mol, method="ff6-dh", keywords={"dtype": dtype})
        for mol, dtype in [(singlet, "float32"), (singlet, "float64"), (triplet, "float32"), (singlet, "float64")]
    ]
    results = qcng.compute_batch(inputs, "qcmlforge")
    assert not results[2].success and "singlet" in results[2].error.error_message
    for i in (0, 1, 3):
        assert results[i].provenance.batch_size == 2
        assert results[i].extras["qcmlforge"]["dtype"] == inputs[i].specification.keywords["dtype"]


@uusing("qcmlforge")
def test_qcmlforge_ff6dh_cuda():
    import torch

    water = qcel.models.v2.Molecule.from_data(WATER_DIMER)
    if not torch.cuda.is_available():
        with pytest.raises(qcng.exceptions.ResourceError, match="CUDA"):
            _compute(water, "ff6-dh", device="cuda")
        return
    inputs = [
        _input(qcel.models.v2, "as_v2", m, "gradient", "ff6-dh", {"device": "cuda", "dtype": "float64"})
        for m in [water, water.get_fragment(0, 1)]
    ]
    for result in qcng.compute_batch(inputs, "qcmlforge", raise_error=True):
        cpu = _compute(result.molecule, "ff6-dh", "gradient", dtype="float64")
        assert result.provenance.batch_size == 2
        assert result.extras["qcmlforge"]["device"].startswith("cuda:")
        np.testing.assert_allclose(result.return_result, cpu.return_result, atol=1e-8, rtol=0)


@uusing("qcmlforge")
@pytest.mark.parametrize("method, keywords", [("apnet2", {}), ("dapnet2", {"m1": "HF/aug-cc-pVDZ/CP"}), ("ff6-dh", {})])
def test_qcmlforge_clean_stdout(method, keywords, monkeypatch, capfd):
    """Loading a model prints nothing to stdout, where QCFractal expects only the serialized result."""
    monkeypatch.setattr(type(qcng.get_program("qcmlforge")), "_CACHE", {})
    _compute(qcel.models.v2.Molecule.from_data(WATER_DIMER), method, **keywords)
    assert capfd.readouterr().out == ""


HE = "0 1\nHe 0 0 0"
FF = {"method": "ff6-dh"}


@uusing("qcmlforge")
@pytest.mark.parametrize(
    "molecule, options, match",
    [
        pytest.param(WATER_DIMER, {"method": "apnet3"}, "not recognized", id="method"),
        pytest.param(WATER_DIMER, {"driver": "gradient"}, "gradient not implemented", id="apnet2-driver"),
        pytest.param(WATER_DIMER, {"keywords": {"group": OMOL}}, "group", id="apnet2-keyword"),
        pytest.param(WATER_DIMER, {"keywords": {"weights": "bad"}}, "Unknown APNet2 weight set", id="apnet2-weights"),
        pytest.param("0 1\nO 0 0 0\nH 0 0 1\nH 0 1 0", {}, "two fragments of real atoms, not 1", id="monomer"),
        pytest.param("0 1\nF 0 0 0\nH 0 0 1\n--\n0 1\n@F 0 0 3", {}, "not 1", id="monomer_in_dimer_basis"),
        pytest.param("-1 1\nF 0 0 0\n--\n-1 1\nF 0 0 3\n--\n-1 1\nF 0 0 6", {}, "not 3", id="trimer"),
        pytest.param("0 2\nH 0 0 0\n--\n-1 1\nF 0 0 3", {}, "singlet fragments", id="doublet_fragment"),
        pytest.param("0.5 1\nH 0 0 0\nF 0 0 1\n--\n-1 1\nF 0 0 4", {}, "integer fragment charges", id="charge"),
        pytest.param("0 1\nHe 0 0 0\n--\n-1 1\nF 0 0 3", {}, r"not trained for atomic numbers \[2\]", id="untrained"),
        pytest.param(WATER_DIMER, {"method": "dapnet2"}, "needs keyword 'm1'", id="dapnet2-no_m1"),
        pytest.param(WATER_DIMER, {"method": "dapnet2", "keywords": {"m1": "HF/sto-3g"}}, "HF/sto-3g", id="dapnet2-m1"),
        pytest.param(HE, {**FF, "driver": "hessian"}, "hessian not implemented", id="ff6dh-driver"),
        pytest.param(HE, {**FF, "keywords": {"device": "bad"}}, "device", id="ff6dh-device"),
        pytest.param(HE, {**FF, "keywords": {"dtype": "float16"}}, "dtype", id="ff6dh-dtype"),
        pytest.param(HE, {**FF, "keywords": {"group": "bad"}}, "group", id="ff6dh-group"),
        pytest.param(HE, {**FF, "keywords": {"group": OPOLY}}, "absolute energy reference", id="ff6dh-reference"),
        pytest.param("0 1\nNe 0 0 0", FF, "unsupported element", id="ff6dh-element"),
        pytest.param("0 3\nO 0 0 0", FF, "singlet", id="ff6dh-triplet"),
        pytest.param("1 2\nHe 0 0 0", FF, "singlet", id="ff6dh-doublet"),
        pytest.param("0 1\n@He 0 0 0", FF, "counts", id="ff6dh-all_ghost"),
    ],
)
def test_qcmlforge_input_errors(molecule, options, match, schema_versions, request):
    models, retver, _ = schema_versions

    atomic_input = _input(models, request.node.name, models.Molecule.from_data(molecule), **options)
    atomic_input = checkver_and_convert(atomic_input, request.node.name, "pre")
    with pytest.raises(qcng.exceptions.InputError, match=match):
        qcng.compute(atomic_input, "qcmlforge", raise_error=True, return_version=retver)
