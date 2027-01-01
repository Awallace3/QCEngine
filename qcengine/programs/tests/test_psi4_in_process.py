"""
Tests of Psi4 staying loaded between calculations (``in_process`` of the task configuration)
"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pytest

import qcengine as qcng
from qcengine.programs.psi4 import Psi4Harness
from qcengine.testing import uusing

WATER = qcng.get_molecule("water", return_dict=True)
CATION = {**WATER, "molecular_charge": 1, "molecular_multiplicity": 2}
HELIUM = {"symbols": ["He"], "geometry": [0, 0, 0]}
CONFIG = {"ncores": 1, "memory": 1}


def make_input(molecule, method, basis, driver="energy", extras=None, **keywords):
    spec = {
        "driver": driver,
        "model": {"method": method, "basis": basis},
        "keywords": keywords,
        "extras": extras or {},
        "protocols": {"native_files": "all"},
    }
    return {"schema_version": 2, "molecule": molecule, "specification": spec}


# Each of these sets something that the ones after it must not see
ESP = make_input(WATER, "hf", "sto-3g", "properties", {"extra_infiles": {"grid.dat": "0 0 5\n"}})
ESP["specification"]["keywords"] = {"function_kwargs": {"properties": ["GRID_ESP", "dipole"]}}
INPUTS = {
    "first": make_input(WATER, "hf", "6-31g"),
    "options": make_input(WATER, "b3lyp", "sto-3g", scf_type="df", dft_spherical_points=110, e_convergence=1e-9),
    "gradient": make_input(WATER, "hf", "sto-3g", "gradient", scf_type="pk"),
    "open-shell": make_input(CATION, "hf", "6-31g"),
    "correlated": make_input(WATER, "mp2", "cc-pvdz", freeze_core=True),
    "diverged": make_input(WATER, "hf", "6-31g", maxiter=1),
    "rohf": make_input(CATION, "hf", "6-31g", reference="rohf"),
    "bad basis": make_input(WATER, "hf", "not-a-basis"),
    "files": ESP,
    "composite": make_input(HELIUM, "hf/cc-pv[dt]z", ""),
    "diverged composite": make_input(HELIUM, "hf/cc-pv[dt]z", "", maxiter=1),
    "last": make_input(WATER, "hf", "6-31g"),
}
ERRORS = {"diverged": "convergence_error", "bad basis": "unknown_error", "diverged composite": "unknown_error"}


@pytest.fixture
def no_subprocess(monkeypatch):
    def execute(*args, **kwargs):
        raise AssertionError("started a process")

    monkeypatch.setattr("qcengine.programs.psi4.execute", execute)


@uusing("psi4")
def test_matches_separate_processes(tmp_path, monkeypatch):
    """Different specifications in sequence, with failures among them, don't affect each other"""
    import psi4

    workdir, scratch = tmp_path / "work", tmp_path / "scratch"
    workdir.mkdir()
    scratch.mkdir()
    monkeypatch.chdir(workdir)
    config = {**CONFIG, "scratch_directory": str(scratch)}
    session = psi4.core.IOManager.shared_object().get_default_path()

    inputs = list(INPUTS.values())
    with ProcessPoolExecutor(3, multiprocessing.get_context("spawn")) as pool:
        separate = list(pool.map(partial(qcng.compute, program="psi4", task_config=config), inputs))
    monkeypatch.setattr("qcengine.programs.psi4.execute", None)
    together = qcng.compute_batch(inputs, "psi4", task_config={**config, "in_process": True})

    for name, ref, ret in zip(INPUTS, separate, together):
        assert ret.success == ref.success == (name not in ERRORS), name
        if name in ERRORS:
            assert ret.error.error_type == ERRORS[name]
            assert ref.error.error_type == "unknown_error"  # as before
            continue

        assert ret.extras["psiapi_evaluated"] and "psiapi_evaluated" not in ref.extras
        assert ret.provenance.nthreads == 1 and ret.provenance.memory == 1
        assert ret.native_files.keys() == ref.native_files.keys(), name
        # Importing psi4 makes QCElemental keep more digits of a geometry
        geometry = ref.input_data.molecule.geometry
        np.testing.assert_allclose(ret.input_data.molecule.geometry, geometry, rtol=0, atol=1e-8)
        assert ret.input_data.specification == ref.input_data.specification
        if name != "files":
            np.testing.assert_allclose(ret.return_result, ref.return_result, rtol=0, atol=1e-8, err_msg=name)
        qcvars = ret.extras["qcvars"]
        assert qcvars.keys() == ref.extras["qcvars"].keys(), name
        for key, value in ref.extras["qcvars"].items():
            np.testing.assert_allclose(qcvars[key], value, rtol=0, atol=1e-6, err_msg=f"{name} {key}")

    # Nothing is left behind, and the session is where it was
    assert list(scratch.iterdir()) == []
    assert [x.name for x in workdir.iterdir() if x.name != "timer.dat"] == []
    assert os.getcwd() == str(workdir)
    assert psi4.core.IOManager.shared_object().get_default_path() == session


@uusing("psi4")
@pytest.mark.parametrize("max_batch_size", [None, 1, 8])
def test_batch_of_one(no_subprocess, max_batch_size):
    config = {**CONFIG, "in_process": True}
    (ret,) = qcng.compute_batch([INPUTS["first"]], "psi4", task_config=config, max_batch_size=max_batch_size)
    assert ret.success and ret.extras["psiapi_evaluated"]
    assert ret.return_result == pytest.approx(-75.98, abs=0.1)


@uusing("psi4")
def test_resources_of_each_call(no_subprocess):
    import psi4

    threads, memory = psi4.core.get_num_threads(), psi4.core.get_memory()
    try:
        for ncores, gib in [(2, 1.5), (1, 1)]:
            config = {"ncores": ncores, "memory": gib, "in_process": True}
            ret = qcng.compute(INPUTS["first"], "psi4", raise_error=True, task_config=config)
            assert ret.provenance.nthreads == ncores
            assert f"Threads:    {ncores:>6}" in ret.stdout or f"{ncores} Threads" in ret.stdout
            assert psi4.core.get_memory() == pytest.approx(gib * 1024**3)
    finally:
        psi4.core.set_num_threads(threads, quiet=True)
        psi4.core.set_memory_bytes(memory, True)


@uusing("psi4")
def test_relative_scratch(tmp_path, monkeypatch, no_subprocess):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "scratch").mkdir()
    config = {**CONFIG, "in_process": True, "scratch_directory": "scratch"}
    assert qcng.compute(INPUTS["first"], "psi4", task_config=config).success
    assert list((tmp_path / "scratch").iterdir()) == []


def test_opt_in():
    harness = Psi4Harness()
    assert harness.supports_in_process
    assert harness.default_batch_size == 1  # batching for other programs must not change how Psi4 runs
    assert qcng.get_config().in_process is False
    assert qcng.get_config(task_config={"in_process": True}).in_process is True
    assert [p for p in qcng.list_all_programs() if qcng.get_program(p, check=False).supports_in_process] == ["psi4"]
