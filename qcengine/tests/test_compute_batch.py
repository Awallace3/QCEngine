"""
Tests of qcng.compute_batch with a toy harness, whose energy is the nuclear repulsion, that logs every dispatch
"""
import copy
import logging
import sys

import numpy as np
import pytest
import qcelemental as qcel
from qcelemental.models.v2 import AtomicInput, AtomicResult, FailedOperation

import qcengine as qcng
from qcengine.exceptions import InputError, RandomError, ResourceError
from qcengine.testing import uusing

py314_v1 = pytest.mark.skipif(sys.version_info >= (3, 14), reason="QCSchema v1 not available for Py >=3.14")


class ToyHarness(qcng.programs.ProgramHarness):
    """``dispatches`` lists the ids passed to each call; ``break_batch`` tampers with the native outputs."""

    model_config = {"frozen": False}
    _defaults = {
        "name": "toybatch",
        "scratch": False,
        "thread_safe": True,
        "thread_parallel": False,
        "node_parallel": False,
        "managed_memory": False,
        "default_batch_size": 4,
    }
    dispatches: list = []
    configs: list = []
    break_batch: object = None

    @staticmethod
    def found(raise_error=False):
        return True

    def get_version(self):
        return "1.0"

    def evaluate(self, inp):
        if inp.specification.keywords.get("fail_ids") and inp.id in inp.specification.keywords["fail_ids"]:
            raise InputError(f"toy rejects {inp.id}")
        energy = inp.molecule.nuclear_repulsion_energy()
        return AtomicResult(
            id=inp.id,
            input_data=inp,
            molecule=inp.molecule,
            properties={"return_energy": energy},
            return_result=energy,
            provenance={"creator": "toy", "version": "1.0"},
            success=True,
        )

    def compute(self, input_data, config):
        self.dispatches.append([input_data.id])
        self.configs.append(config)
        return self.evaluate(input_data)

    def batch_key(self, input_data):
        if input_data.specification.keywords.get("solo"):
            return None
        return super().batch_key(input_data)

    def compute_batch(self, inputs, config):
        self.dispatches.append([inp.id for inp in inputs])
        self.configs.append(config)
        outputs = []
        for inp in inputs:
            try:
                outputs.append(self.evaluate(inp))
            except (InputError, RandomError) as exc:
                outputs.append(exc)
        return self.break_batch(outputs) if self.break_batch else outputs


@pytest.fixture
def toy():
    harness = ToyHarness(dispatches=[], configs=[])
    qcng.register_program(harness)
    yield harness
    qcng.unregister_program(harness.name)


def make_input(index, version=2, extras=None, **keywords):
    """H2 with a bond length, so energy of 1 / (1 + index), specific to the index"""
    molecule = {"symbols": ["H", "H"], "geometry": [0, 0, 0, 0, 0, 1.0 + index]}
    spec = {"driver": "energy", "model": {"method": "toy"}, "keywords": keywords, "extras": extras or {}}
    if version == 1:
        return {"id": str(index), "schema_version": 1, "molecule": molecule, **spec}
    return {"id": str(index), "schema_version": 2, "molecule": molecule, "specification": spec}


def energy(index):
    return pytest.approx(1 / (1 + index))


def stripped(result):
    """Serialized result without the fields that legitimately differ between a batch and a scalar run"""
    data = copy.deepcopy(result) if isinstance(result, dict) else result.model_dump()
    for prov in [data.get("provenance"), (data.get("input_data") or {}).get("provenance")]:
        for key in ["wall_time", "batch_wall_time", "batch_size"]:
            (prov or {}).pop(key, None)
    return data


def test_order_and_dispatch(toy):
    ret = qcng.compute_batch((make_input(i) for i in range(10)), "toybatch")

    assert toy.dispatches == [list("0123"), list("4567"), list("89")]
    assert [r.id for r in ret] == list("0123456789")
    for i, r in enumerate(ret):
        assert r.success and r.return_result == energy(i)
        size = 4 if i < 8 else 2
        assert r.provenance.batch_size == size
        assert r.provenance.wall_time * size == pytest.approx(r.provenance.batch_wall_time)


@pytest.mark.parametrize(
    "kwargs, dispatches",
    [
        pytest.param({}, [4, 4, 2], id="omitted"),
        pytest.param({"max_batch_size": None}, [4, 4, 2], id="none"),
        pytest.param({"max_batch_size": 3}, [3, 3, 3, 1], id="below default"),
        pytest.param({"max_batch_size": 6}, [6, 4], id="above default"),
        pytest.param({"max_batch_size": 100}, [10], id="above input count"),
        pytest.param({"max_batch_size": 1}, [1] * 10, id="scalar"),
    ],
)
def test_batch_size(toy, kwargs, dispatches):
    """The harness's default is a recommendation that the caller may override in either direction"""
    ret = qcng.compute_batch([make_input(i) for i in range(10)], "toybatch", **kwargs)

    assert [len(ids) for ids in toy.dispatches] == dispatches
    assert [r.return_result for r in ret] == [energy(i) for i in range(10)]


def test_empty_and_singleton(toy):
    assert qcng.compute_batch([], "toybatch") == []
    assert toy.dispatches == []

    (ret,) = qcng.compute_batch([make_input(0)], "toybatch")
    assert ret.return_result == energy(0)
    assert "batch_size" not in ret.provenance.model_dump()  # took the scalar path


@pytest.mark.parametrize("max_batch_size", [None, 1, 2, 100])
def test_scalar_only_harness(max_batch_size):
    """A harness that doesn't opt in gets one input at a time, no matter what the caller asks for"""

    class ScalarHarness(qcng.programs.ProgramHarness):
        _defaults = {k: v for k, v in ToyHarness._defaults.items() if k != "default_batch_size"} | {"name": "toyscalar"}
        dispatches: list = []
        found = staticmethod(ToyHarness.found)

        def compute(self, input_data, config):
            self.dispatches.append(input_data.id)
            return ToyHarness.evaluate(self, input_data)

    harness = ScalarHarness(dispatches=[])
    qcng.register_program(harness)
    try:
        ret = qcng.compute_batch([make_input(i) for i in range(3)], "toyscalar", max_batch_size=max_batch_size)
    finally:
        qcng.unregister_program("toyscalar")

    assert harness.default_batch_size == 1
    assert harness.dispatches == ["0", "1", "2"]
    assert [r.return_result for r in ret] == [energy(i) for i in range(3)]
    assert not any("batch_size" in r.provenance.model_dump() for r in ret)


def test_procedure_fallback(monkeypatch):
    """Procedures have no batch hook, so each input goes to compute"""
    import importlib

    module = importlib.import_module("qcengine.compute")
    calls = []
    monkeypatch.setattr(module, "compute", lambda inp, program, **kwargs: calls.append((inp, program)) or inp)

    assert qcng.compute_batch(["a", "b"], "geometric") == ["a", "b"]
    assert calls == [("a", "geometric"), ("b", "geometric")]


@pytest.mark.parametrize("return_dict", [False, True])
@pytest.mark.parametrize("return_version", [-1, 1, 2])
@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("as_model", [False, True])
@py314_v1
def test_matches_scalar(toy, version, return_version, return_dict, as_model):
    """Successes and failures from native batches have the type and content that compute gives"""
    inputs = [make_input(i, version=version, fail_ids=["1"]) for i in range(3)]
    if as_model:
        inputs = [{1: qcel.models.v1, 2: qcel.models.v2}[version].AtomicInput(**inp) for inp in inputs]
    kwargs = {"return_version": return_version, "return_dict": return_dict}

    scalar = [qcng.compute(copy.deepcopy(inp), "toybatch", **kwargs) for inp in inputs]
    toy.dispatches.clear()
    batch = qcng.compute_batch(inputs, "toybatch", **kwargs)

    assert toy.dispatches == [["0", "1", "2"]]
    for b, s in zip(batch, scalar):
        assert type(b) is type(s)
        assert qcel.testing.compare_recursive(stripped(s), stripped(b))
    success = [r["success"] if return_dict else r.success for r in batch]
    assert success == [True, False, True]


def test_v1_dict_with_shim(toy, monkeypatch):
    """The compute() workaround for QCSchema v1 on Python 3.14+ also works for native batches"""
    monkeypatch.setenv("QCNG_USE_V1V2_SHIM", "1")
    ret = qcng.compute_batch([make_input(i, version=1) for i in range(3)], "toybatch", return_dict=True)

    assert toy.dispatches == [list("012")]
    assert [r["return_result"] for r in ret] == [energy(i) for i in range(3)]
    assert [r["schema_version"] for r in ret] == [1] * 3
    assert "input_data" not in ret[0]


@py314_v1
def test_mixed_inputs(toy):
    """Incompatible, differently versioned, and invalid inputs may share a call"""
    inputs = [
        make_input(0),
        {"id": "bad"},
        make_input(2, version=1),
        make_input(3, other=True),
        None,
        make_input(5, solo=True),
        make_input(6),
        make_input(7, solo=True),
    ]
    ret = qcng.compute_batch(inputs, "toybatch")

    # the v1 input is batched with v2 inputs of like specification
    assert sorted(toy.dispatches) == [["0", "2", "6"], ["3"], ["5"], ["7"]]
    assert [r.success for r in ret] == [True, False, True, True, False, True, True, True]
    assert [ret[i].schema_version for i in (0, 2, 6)] == [2, 1, 2]
    assert ret[1].error.error_type == "input_error"
    assert ret[1].input_data["id"] == "bad"
    assert "None" in ret[4].input_data["input_data"]
    for i in (0, 2, 3, 5, 6, 7):
        assert ret[i].return_result == energy(i)


def test_unknown_program():
    ret = qcng.compute_batch([make_input(0), make_input(1)], "nonexistent", return_version=2)
    assert [r.error.error_type for r in ret] == ["input_error"] * 2


def test_config(toy):
    """The batch gets the requested resources, and inputs with other local options aren't lumped in"""
    local = {"_qcengine_local_config": {"ncores": 1}}
    inputs = [AtomicInput(**make_input(i, extras=copy.deepcopy(local) if i % 2 else None)) for i in range(4)]
    ret = qcng.compute_batch(inputs, "toybatch", task_config={"ncores": 2, "memory": 3})

    assert all(r.success for r in ret)
    assert toy.dispatches == [["0", "2"], ["1", "3"]]
    assert [(c.ncores, c.memory) for c in toy.configs] == [(2, 3), (1, 3)]
    assert inputs[1].specification.extras == local  # caller's input is untouched
    assert ret[1].input_data.specification.extras == {}


def fail_together(outputs):
    """Like a vectorized model, fail for all if any input is bad"""
    if any(isinstance(out, Exception) for out in outputs):
        raise RuntimeError("toy tensor error")
    return outputs


def test_repeat_input_preserves_config(toy):
    inp = AtomicInput(**make_input(0, extras={"_qcengine_local_config": {"ncores": 1}}))
    qcng.compute_batch([inp, inp], "toybatch", max_batch_size=1, task_config={"ncores": 2})
    assert [c.ncores for c in toy.configs] == [1, 1]


def test_keyword_order(toy):
    qcng.compute_batch([make_input(0, a=1, b=2), make_input(1, b=2, a=1)], "toybatch")
    assert toy.dispatches == [["0", "1"]]


def test_isolation_preserves_local_config(toy):
    """Retesting a good input after a failure must use its original resource limits."""
    local = {"_qcengine_local_config": {"ncores": 1}}
    inputs = [AtomicInput(**make_input(i, extras=local, fail_ids=["1"])) for i in range(2)]
    toy.break_batch = fail_together
    qcng.compute_batch(inputs, "toybatch", task_config={"ncores": 4})

    assert toy.dispatches == [["0", "1"], ["0"], ["1"], ["0"]]
    assert all(config.ncores == 1 for config in toy.configs)
    assert all(inp.specification.extras == local for inp in inputs)


@pytest.mark.parametrize("bad", [["0"], ["1"], ["3"], ["0", "2"], ["2", "3"]])
def test_isolate_responsible(toy, bad, monkeypatch):
    """If a batch fails as a whole, good members are saved and each bad one is identified"""
    # Other programs may have disabled logging or replaced pytest's capture handler.
    messages = []
    monkeypatch.setattr(
        logging.getLogger("qcengine.compute"), "warning", lambda fmt, *args: messages.append(fmt % args)
    )
    toy.break_batch = fail_together
    inputs = [make_input(9, solo=True), *(make_input(i, fail_ids=bad) for i in range(8))]
    ret = qcng.compute_batch(inputs, "toybatch")

    # members are rerun once, plus a check that the program still works if the last one failed
    assert toy.dispatches[:5] == [list("0123"), ["0"], ["1"], ["2"], ["3"]]
    check = [[min(set("0123") - set(bad))]] if "3" in bad else []
    assert toy.dispatches[5:] == check + [list("4567"), ["9"]]

    (summary,) = messages
    assert "toybatch batch of 4 inputs failed with: RuntimeError: toy tensor error" in summary
    for i, r in enumerate(ret[1:5]):
        label = f"input {i + 1} (id '{i}', H2)"
        assert (label in summary) == (str(i) in bad)
        if str(i) in bad:
            assert r.error.error_type == "input_error"
            assert f"toy rejects {i}" in r.error.error_message
            assert f"{label} also failed alone" in r.error.error_message
            assert "toy tensor error" in r.error.error_message
            expected = {"index": i + 1, "size": 4, "error": "RuntimeError: toy tensor error", "responsible": True}
            assert r.error.extras["batch"] == expected
            assert r.input_data.id == str(i)
        else:
            assert r.return_result == energy(i)
            assert r.provenance.batch_error == "RuntimeError: toy tensor error"
    for r in ret[5:]:
        assert r.success and not hasattr(r.provenance, "batch_error")


def test_isolate_combination(toy):
    """No input is blamed for a batch that is too large"""

    def explode(outputs):
        raise MemoryError("toy out of memory")

    toy.break_batch = explode
    ret = qcng.compute_batch([make_input(i) for i in range(3)], "toybatch")

    assert toy.dispatches == [list("012"), ["0"], ["1"], ["2"]]
    assert [r.return_result for r in ret] == [energy(i) for i in range(3)]
    assert [r.provenance.batch_error for r in ret] == ["MemoryError: toy out of memory"] * 3


def test_isolate_shared_cause(toy):
    """No input is blamed if all fail alone, too"""
    toy.break_batch = fail_together
    ret = qcng.compute_batch([make_input(i, fail_ids=["0", "1"]) for i in range(2)], "toybatch")

    for r in ret:
        assert r.error.extras["batch"]["responsible"] is None
        assert "toy tensor error" in r.error.error_message


def test_isolate_broken_process(toy, monkeypatch):
    """Inputs aren't blamed if the program stops working along the way, as after some GPU errors"""
    evaluate = ToyHarness.evaluate

    def fragile(self, inp):
        if len(self.dispatches) > 1 and ["1"] in self.dispatches:
            raise RuntimeError("toy device lost")
        return evaluate(self, inp)

    monkeypatch.setattr(ToyHarness, "evaluate", fragile)
    toy.break_batch = fail_together
    ret = qcng.compute_batch([make_input(i, fail_ids=["1"]) for i in range(4)], "toybatch")

    assert toy.dispatches == [list("0123"), ["0"], ["1"], ["2"], ["3"]]
    assert ret[0].return_result == energy(0)
    for r in ret[1:]:
        assert r.error.extras["batch"]["responsible"] is None
        assert "toy device lost" in r.error.error_message


@pytest.mark.parametrize("return_dict", [False, True])
@pytest.mark.parametrize("return_version", [1, 2])
@py314_v1
def test_isolate_matches_scalar(toy, return_version, return_dict):
    """Other than the added information, results after a failed batch are those of compute"""
    inputs = [make_input(i, fail_ids=["1"]) for i in range(3)]
    kwargs = {"return_version": return_version, "return_dict": return_dict}
    scalar = [qcng.compute(copy.deepcopy(inp), "toybatch", **kwargs) for inp in inputs]
    toy.break_batch = fail_together
    batch = qcng.compute_batch(inputs, "toybatch", **kwargs)

    for b, s in zip(batch, scalar):
        assert type(b) is type(s)
        b, s = stripped(b), stripped(s)
        if s["success"]:
            batch_error = b["provenance"].pop("batch_error")
            assert batch_error == "RuntimeError: toy tensor error"
        else:
            batch_extras, batch_message = b["error"].pop("extras"), b["error"].pop("error_message")
            scalar_extras, scalar_message = s["error"].pop("extras", None), s["error"].pop("error_message")
            assert batch_extras["batch"]["index"] == 1
            assert not scalar_extras
            assert batch_message.startswith(scalar_message)
        assert qcel.testing.compare_recursive(s, b)


@pytest.mark.parametrize("retries, glitches", [(0, 1), (1, 1), (2, 2), (1, 2)])
def test_member_retry(toy, monkeypatch, retries, glitches):
    """Only the affected member uses the remaining retries."""
    evaluate = ToyHarness.evaluate

    def flaky(self, inp):
        if inp.id == "1" and len(self.dispatches) <= glitches:
            raise RandomError("temporary")
        return evaluate(self, inp)

    monkeypatch.setattr(ToyHarness, "evaluate", flaky)
    results = qcng.compute_batch([make_input(i) for i in range(3)], "toybatch", task_config={"retries": retries})
    assert toy.dispatches == [["0", "1", "2"]] + [["1"]] * min(retries, glitches)
    assert [r.success for r in results] == [True, retries >= glitches, True]
    if results[1].success:
        assert results[1].provenance.retries == glitches
        assert results[1].return_result == energy(1)
    else:
        assert results[1].error.error_type == "random_error"


@pytest.mark.parametrize("error", [RandomError, ResourceError])
@pytest.mark.filterwarnings("error")
def test_inconclusive_failure(toy, monkeypatch, error):
    """An unrelated failure during recovery doesn't establish the cause of a batch failure."""
    evaluate = ToyHarness.evaluate

    def flaky(self, inp):
        if inp.id == "1" and len(self.dispatches) > 1:
            raise error("transient")
        return evaluate(self, inp)

    def too_large(outputs):
        raise MemoryError("too large")

    toy.break_batch = too_large
    monkeypatch.setattr(ToyHarness, "evaluate", flaky)
    results = qcng.compute_batch([make_input(i) for i in range(3)], "toybatch")
    assert [r.success for r in results] == [True, False, True]
    assert results[1].error.extras["batch"]["responsible"] is None
    assert "transient" in results[1].error.error_message


@pytest.mark.parametrize("retries, nfail, success", [(0, 1, False), (2, 2, True), (1, 2, False)])
def test_random_error_retries(toy, retries, nfail, success):
    def flaky(outputs):
        if len(toy.dispatches) <= nfail:
            raise RandomError("toy glitch")
        return outputs

    toy.break_batch = flaky
    ret = qcng.compute_batch([make_input(0), make_input(1)], "toybatch", task_config={"retries": retries})

    assert toy.dispatches[: retries + 1] == [["0", "1"]] * (min(retries, nfail) + 1)
    assert [r.return_result for r in ret] == [energy(0), energy(1)]
    if success:
        assert ret[0].provenance.retries == nfail
    else:
        assert toy.dispatches[retries + 1 :] == [["0"], ["1"]]
        assert "toy glitch" in ret[0].provenance.batch_error


@pytest.mark.parametrize(
    "tamper, message",
    [
        pytest.param(lambda out: out[:-1], "returned 3 results", id="short"),
        pytest.param(lambda out: out + out[:1], "returned 5 results", id="long"),
        pytest.param(lambda out: None, "returned NoneType", id="none"),
    ],
)
def test_unmatched_output(toy, tamper, message):
    """None of a harness's results are used if they can't be matched to inputs"""
    toy.break_batch = tamper
    ret = qcng.compute_batch([make_input(i) for i in range(4)], "toybatch")

    assert toy.dispatches == [list("0123"), ["0"], ["1"], ["2"], ["3"]]
    assert [r.return_result for r in ret] == [energy(i) for i in range(4)]
    assert message in ret[0].provenance.batch_error


@pytest.mark.parametrize(
    "tamper, success, message",
    [
        pytest.param(lambda out: [out[0], out[2], out[1], out[3]], [True, False, False, True], "order", id="swapped"),
        pytest.param(lambda out: [out[0], None, *out[2:]], [True, False, True, True], "NoneType", id="missing"),
    ],
)
def test_wrong_entry(toy, tamper, success, message):
    """Only results that are certain to belong to their input are kept, and nothing is rerun"""
    toy.break_batch = tamper
    ret = qcng.compute_batch([make_input(i) for i in range(4)], "toybatch")

    assert toy.dispatches == [list("0123")]
    assert [r.success for r in ret] == success
    for i, r in enumerate(ret):
        if r.success:
            assert r.return_result == energy(i)
        else:
            assert message in r.error.error_message
            assert r.input_data.id == str(i)


def test_failed_operation_entry(toy):
    """Harnesses may return FailedOperation as well as exceptions, with or without the input"""
    toy.break_batch = lambda out: [
        out[0],
        FailedOperation(error={"error_type": "convergence_error", "error_message": "toy diverged"}),
    ]
    ret = qcng.compute_batch([make_input(0), make_input(1)], "toybatch")

    assert [r.success for r in ret] == [True, False]
    assert ret[1].error.error_type == "convergence_error"
    assert ret[1].input_data.id == "1"


def test_failed_operation_dict_input(toy):
    """A failed operation can echo a serialized input, including one from the wrong slot."""

    def failure(result):
        return FailedOperation(
            input_data=result.input_data.model_dump(),
            error={"error_type": "convergence_error", "error_message": "toy diverged"},
        )

    toy.break_batch = lambda out: [failure(out[0]), failure(out[0])]
    first, second = qcng.compute_batch([make_input(0), make_input(1)], "toybatch")

    assert first.error.error_type == "convergence_error"
    assert "out of order" in second.error.error_message
    assert second.input_data.id == "1"


@pytest.mark.parametrize("echo", [{"id": "1"}, make_input(1, version=1)])
def test_failed_operation_partial_input(toy, echo):
    failure = FailedOperation(input_data=echo, error={"error_type": "convergence_error", "error_message": "diverged"})
    toy.break_batch = lambda out: [out[0], failure]
    _, result = qcng.compute_batch([make_input(0), make_input(1)], "toybatch")
    assert result.error.error_type == "convergence_error"
    assert result.error.error_message == "diverged"
    assert result.input_data.id == "1"


def test_unconvertible_result(toy, monkeypatch):
    """An error in finishing one result doesn't affect its neighbors"""
    convert_v = AtomicResult.convert_v

    def picky(self, version):
        if self.id == "1":
            raise ValueError("toy can't convert")
        return convert_v(self, version)

    monkeypatch.setattr(AtomicResult, "convert_v", picky)
    ret = qcng.compute_batch([make_input(i) for i in range(3)], "toybatch")

    assert toy.dispatches == [list("012")]
    assert [r.success for r in ret] == [True, False, True]
    assert "toy can't convert" in ret[1].error.error_message


@pytest.mark.parametrize("together", [False, True])
def test_raise_error(toy, together):
    """The error raised is the input's own and says which input it is"""
    toy.break_batch = fail_together if together else None
    with pytest.raises(InputError, match="toy rejects 1") as err:
        qcng.compute_batch([make_input(i, fail_ids=["1"]) for i in range(3)], "toybatch", raise_error=True)
    notes = " ".join(err.value.__notes__)
    assert "input 1 (id '1'" in notes
    assert ("batch of 3 failed with: RuntimeError: toy tensor error" in notes) == together

    with pytest.raises(InputError) as err:
        qcng.compute_batch([{"id": "bad"}], "toybatch", raise_error=True)
    assert "input 0 (id 'bad')" in err.value.__notes__[0]


@pytest.mark.parametrize(
    "inputs, kwargs, error",
    [
        (make_input(0), {}, TypeError),
        (AtomicInput(**make_input(0)), {}, TypeError),
        ([], {"max_batch_size": 0}, ValueError),
        ([], {"return_version": 3}, ValueError),
    ],
)
def test_misuse(inputs, kwargs, error):
    with pytest.raises(error):
        qcng.compute_batch(inputs, "toybatch", **kwargs)


@pytest.mark.parametrize("driver", ["hessian", "energy"])
def test_orb_bad_specification(monkeypatch, driver):
    from qcengine.programs.orb import ORBHarness

    loads = []

    def missing(self, name, device):
        loads.append(name)
        raise InputError("unknown model")

    monkeypatch.setattr(ORBHarness, "found", staticmethod(lambda raise_error=False: True))
    monkeypatch.setattr(ORBHarness, "resolve_device", staticmethod(lambda keywords: "cpu"))
    monkeypatch.setattr(ORBHarness, "load_model", missing)
    inputs = [make_input(i) for i in range(3)]
    for inp in inputs:
        inp["specification"]["driver"] = driver
    results = qcng.compute_batch(inputs, "orb")
    assert loads == ([] if driver == "hessian" else ["toy"])
    assert all(r.error.error_type == "input_error" for r in results)
    assert all("batch" not in (r.error.extras or {}) for r in results)


@uusing("orb")
@pytest.mark.parametrize("model", ["orb-v3-direct-omol", "orb-v3-conservative-omol"])
def test_orb(model):
    """Molecules of differing size, charge, and spin give the same answers together as alone"""
    molecules = [qcng.get_molecule(name, return_dict=True) for name in ["water", "ethane", "hydrogen"]]
    water = {"symbols": ["O", "H", "H"], "geometry": [0, 0, 0, 0, 0, 1.9, 0, 1.9, 0]}
    molecules.append({**water, "molecular_charge": 1, "molecular_multiplicity": 2})
    spec = {"driver": "gradient", "model": {"method": model}, "keywords": {"device": "cpu"}}
    inputs = [AtomicInput(id=str(i), molecule=mol, specification=spec) for i, mol in enumerate(molecules)]

    scalar = [qcng.compute(inp, "orb", raise_error=True) for inp in inputs]
    batch = qcng.compute_batch(inputs, "orb", raise_error=True)

    for b, s in zip(batch, scalar):
        assert b.provenance.batch_size == len(inputs)
        assert b.input_data.id == s.input_data.id
        assert b.properties.return_energy == pytest.approx(s.properties.return_energy, abs=1e-5)
        assert np.allclose(b.return_result, s.return_result, atol=1e-5)


@uusing("orb")
@pytest.mark.parametrize(
    "max_batch_size, reported",
    [(None, [16] * 16 + [2] * 2), (6, [6] * 18), (32, [18] * 18), (1, [None] * 18)],
)
def test_orb_batch_size(max_batch_size, reported):
    spec = {"driver": "energy", "model": {"method": "orb-v3-direct-omol"}, "keywords": {"device": "cpu"}}
    inputs = [{**make_input(0.4 + 0.1 * i), "specification": spec} for i in range(18)]
    ret = qcng.compute_batch(inputs, "orb", raise_error=True, max_batch_size=max_batch_size)

    assert [r.provenance.model_dump().get("batch_size") for r in ret] == reported
    assert [r.input_data.id for r in ret] == [inp["id"] for inp in inputs]


@uusing("orb")
def test_orb_not_finite():
    """ORB would fail the whole batch for this input but return an energy for it alone"""
    inputs = [make_input(0.4 + 0.1 * i) for i in range(3)]
    inputs[1]["molecule"]["geometry"][5] = float("nan")
    for inp in inputs:
        inp["specification"].update(model={"method": "orb-v3-direct-omol"}, keywords={"device": "cpu"})

    alone = qcng.compute(copy.deepcopy(inputs[1]), "orb")
    batch = qcng.compute_batch(inputs, "orb", return_version=2)
    assert [r.success for r in batch] == [True, False, True]
    for r in (alone, batch[1]):
        assert r.error.error_type == "input_error"
        assert "not finite for atoms [1]" in r.error.error_message


@uusing("orb")
def test_orb_out_of_memory(monkeypatch):
    import torch

    spec = {"driver": "energy", "model": {"method": "orb-v3-direct-omol"}, "keywords": {"device": "cpu"}}
    model, _ = qcng.get_program("orb").load_model("orb-v3-direct-omol", "cpu")
    predict = model.predict

    def limited(batch):
        if len(batch.n_node) > 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory.")
        return predict(batch)

    monkeypatch.setattr(model, "predict", limited)
    inputs = [{**make_input(0.4 + 0.1 * i), "specification": spec} for i in range(3)]
    ret = qcng.compute_batch(inputs, "orb")

    assert all(r.success for r in ret)
    assert ret[0].provenance.batch_error.startswith("ResourceError: ORB ran out of GPU memory for 3 molecule(s)")
    assert "6 atoms in total" in ret[0].provenance.batch_error
