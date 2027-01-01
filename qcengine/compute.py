"""
Integrates the computes together
"""
import gc
import logging
import os
import sys
import time
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import qcelemental

from .config import get_config
from .exceptions import InputError, RandomError, UnknownError
from .procedures import get_procedure, list_all_procedures
from .programs import get_program
from .util import QCEL_V1V2_SHIM_CODE, compute_wrapper, environ_context, handle_output_metadata

if TYPE_CHECKING:
    from pydantic.main import BaseModel
    from qcelemental.models.v2 import AtomicInput, FailedOperation

    from .config import TaskConfig
    from .programs import ProgramHarness


__all__ = ["compute", "compute_batch", "compute_procedure"]


def _process_failure_and_return(model, return_dict, raise_error):
    if isinstance(model, (qcelemental.models.v1.FailedOperation, qcelemental.models.v2.FailedOperation)):
        if raise_error:
            raise InputError(model.error.error_message)
        elif return_dict:
            return model.model_dump()
        else:
            return model
    else:
        return False


def _prepare_config(input_data, task_config):
    """Resolve local overrides without removing them from an input that may be run again."""
    spec = input_data.specification
    if "_qcengine_local_config" in spec.extras:
        extras = spec.extras.copy()
        task_config = {**(task_config or {}), **extras.pop("_qcengine_local_config")}
        input_data = input_data.model_copy(update={"specification": spec.model_copy(update={"extras": extras})})
    return input_data, get_config(task_config=task_config)


def compute(
    input_data: Union[Dict[str, Any], "BaseModel"],  # TODO Input base class
    program: str,
    raise_error: bool = False,
    task_config: Optional[Dict[str, Any]] = None,
    return_dict: bool = False,
    return_version: int = -1,
) -> Union[
    "BaseModel", "FailedOperation", Dict[str, Any]
]:  # TODO Output base class, was AtomicResult OptimizationResult
    """Executes a single CMS program given a QCSchema input.

    The full specification can be found at:
        http://molssi-qc-schema.readthedocs.io/en/latest/index.html#

    Parameters
    ----------
    input_data
        A QCSchema input specification in dictionary or model from QCElemental.models
    program
        The CMS program or procedure with which to execute the input. E.g., "psi4", "rdkit", "geometric".
    raise_error
        If computation doesn't succeed, should compute raise an error (`True`) or encode in a
        `FailedOperation` (`False`). See also: `return_dict`.
    retries : int, optional
        The number of random tries to retry for.
    task_config
        A dictionary of local configuration options corresponding to a TaskConfig object.
        Formerly local_options.
    return_dict
        Returns a dictionary serialization instead of a Result or FailedOperation model from
        QCElemental.models. Note that `raise_error` take precedence.
    return_version
        The schema version to return. If -1, the input schema_version is used.

    Returns
    -------
    result
        AtomicResult, OptimizationResult, FailedOperation, etc., or Dict representation of any object type
        A QCSchema representation of the requested output, type depends on return_dict key.

        .. _`table:compute_result`:

        +-----------+-------------+-------------+--------------------------------------------------+
        | good_calc | raise_error | return_dict | output                                           |
        +===========+=============+=============+==================================================+
        | T         | F (def)     | F (def)     | ``AtomicResult`` object                          |
        +-----------+-------------+-------------+--------------------------------------------------+
        | T         | T           | F (def)     | ``AtomicResult`` object                          |
        +-----------+-------------+-------------+--------------------------------------------------+
        | T         | T           | T           | dict of ``AtomicResult``                         |
        +-----------+-------------+-------------+--------------------------------------------------+
        | T         | F (def)     | T           | dict of ``AtomicResult``                         |
        +-----------+-------------+-------------+--------------------------------------------------+
        | F         | F (def)     | F (def)     | ``FailedOperation`` object                       |
        +-----------+-------------+-------------+--------------------------------------------------+
        | F         | T           | F (def)     | raises ``InputError`` (type encoded in FailedOp) |
        +-----------+-------------+-------------+--------------------------------------------------+
        | F         | T           | T           | raises ``InputError`` (type encoded in FailedOp) |
        +-----------+-------------+-------------+--------------------------------------------------+
        | F         | F (def)     | T           | dict of ``FailedOperation``                      |
        +-----------+-------------+-------------+--------------------------------------------------+

        .. _`table:compute_result_schver`:

        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | good_calc? | input_data ver | return_version | return_dict | output                                                                 |
        +============+================+================+=============+========================================================================+
        | T          | 1              | -1 (def) or 1  | F (def)     | ``v1.AtomicResult`` object (not avail. Py 3.14+ ^^)                    |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | T          | 1              |  2             | F (def)     | ``v2.AtomicResult`` object                                             |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | T          | 1              | -1 (def) or 1  | T           | dict of ``v1.AtomicResult`` @@                                         |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | T          | 1              |  2             | T           | dict of ``v2.AtomicResult``                                            |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | T          | 2              | -1 (def) or 2  | F (def)     | ``v2.AtomicResult`` object                                             |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | T          | 2              |  1             | F (def)     | ``v1.AtomicResult`` object (not avail. Py 3.14+ ^^)                    |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | T          | 2              | -1 (def) or 2  | T           | dict of ``v2.AtomicResult``                                            |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | T          | 2              |  1             | T           | dict of ``v1.AtomicResult`` @@                                         |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | F          | 1              | -1 (def) or 1  | F (def)     | ``v1.FailedOperation`` object (not avail. Py 3.14+ ^^) **              |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | F          | 1              |  2             | F (def)     | ``v2.FailedOperation`` object                                          |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | F          | 1              | -1 (def) or 1  | T           | dict of ``v1.FailedOperation`` @@ **                                   |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | F          | 1              |  2             | T           | dict of ``v2.FailedOperation``                                         |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | F          | 2              | -1 (def) or 2  | F (def)     | ``v2.FailedOperation`` object **                                       |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | F          | 2              |  1             | F (def)     | ``v1.FailedOperation`` object (not avail. Py 3.14+ ^^)                 |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | F          | 2              | -1 (def) or 2  | T           | dict of ``v2.FailedOperation`` **                                      |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | F          | 2              |  1             | T           | dict of ``v1.FailedOperation`` @@                                      |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        | ** F       |                | ** -1          |             | for errors *before* input ver detected, returns v2 if Py 3.14+ else v1 |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        |            |                | ^^ 1           | ^^ F        | for Py 3.14+, returns v2.FailedOp for minimal API surprise             |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+
        |            |                | @@ 1           | @@ T        | for Py 3.14+, returns dict of v1 (like all other Py) with brittle      |
        +            +                +                +             +                                                                        +
        |            |                |                |             |   :envvar:`QCNG_USE_V1V2_SHIM=1`, otherwise dict of v2.FailedOp        |
        +------------+----------------+----------------+-------------+------------------------------------------------------------------------+

    .. versionadded:: 0.50.0
       input_data can newly be QCSchema v2 as well as longstanding v1.
       Note that the QCSchema v2 layout will not be official until v0.60.0 .
       The compute_procedure is newly incorporated into compute.
       The *return_version* parameter was added.

    """

    try:
        # models, v1 or v2
        output_data = input_data.model_copy()
    except AttributeError:
        # dicts
        output_data = input_data.copy()  # lgtm [py/multiple-definition]

    with compute_wrapper(capture_output=False, raise_error=raise_error) as metadata:
        # Grab the executor harness
        try:
            executor = get_procedure(program)
        except InputError:
            executor = get_program(program)

        # Build the model and validate
        # * calls model_wrapper with the (Atomic|Optimization|etc)Input for which the harness was designed
        # * upon return, input_data is a model of the type (e.g., Atomic) and version (e.g., 1 or 2) the harness prefers: all v2.
        input_data, input_schema_version = executor.build_input_model(input_data, return_input_schema_version=True)
        return_version = input_schema_version if return_version == -1 else return_version

        # V1V2TEST if return_version == 1:
        if sys.version_info >= (3, 14) and return_version == 1:  # forbidden by pydantic ...

            _MSG314 = (
                f"QCSchema v1 models (this: {input_data.schema_name}) cannot be instantiated in this environment. "
                + "Reason: pydantic.v1 is unavailable on Python 3.14+. You can: "
                + "(a) use Python <3.14; or "
                + "(b) use QCSchema v2 (either input or ask for output with `return_version=2`; "
                + " note that QCSchema v2 not finalized until QCElemental v0.60); or "
                + "(c) ask for a QCSchema v1 dictionary back rather than the model with `return_dict=True` "
                + " while setting envvar `QCNG_USE_V1V2_SHIM=1` to acknowledge this is brittle."
            )

            # V1V2TEST if input_data.schema_name == "qcschema_atomic_input":
            if (
                return_dict is True and input_data.schema_name == "qcschema_atomic_input"
            ):  # ... but we have a workaround ...

                if bool(os.environ.get("QCNG_USE_V1V2_SHIM", False)):  # ... if choose to use it
                    # return_version = -12 = QCEL_V1V2_SHIM_CODE signals to use the shim classes that represent certain
                    #   QCSchema v1 layouts (QCSk v1 only exist in pydantic.v1 API) in pydantic v2 API.
                    #   We never want to release these into the wild so only available if returning
                    #   dict and only for Atomic models (i.e., shims not avail for TD, MBE; shim avail for Opt but not enabled here).
                    return_version = QCEL_V1V2_SHIM_CODE
                else:
                    # reset retver so that FailedOp w/_MSG314 can be constructed
                    return_version = 2
                    raise RuntimeError(_MSG314)
            else:
                # reset retver so that FailedOp w/_MSG314 can be constructed
                return_version = 2
                raise RuntimeError(_MSG314)

        input_data, config = _prepare_config(input_data, task_config)

        # Set environment parameters and execute
        with environ_context(config=config):

            # Handle optional retries
            for x in range(config.retries + 1):
                try:
                    output_data = executor.compute(input_data, config)
                    break
                except RandomError as e:
                    if return_version >= 2:
                        output_data = input_data

                    if x == config.retries:
                        raise e
                    else:
                        metadata["retries"] += 1
                except Exception:
                    if return_version >= 2:
                        output_data = input_data
                    raise

    return handle_output_metadata(
        output_data, metadata, raise_error=raise_error, return_dict=return_dict, convert_version=return_version
    )


def compute_batch(
    inputs: Iterable[Union[Dict[str, Any], "BaseModel"]],
    program: str,
    *,
    raise_error: bool = False,
    task_config: Optional[Dict[str, Any]] = None,
    return_dict: bool = False,
    return_version: int = -1,
    max_batch_size: Optional[int] = None,
) -> List[Union["BaseModel", "FailedOperation", Dict[str, Any]]]:
    """Executes a single CMS program on many QCSchema inputs in the current process.

    Harnesses that opt in (see :attr:`~qcengine.programs.ProgramHarness.default_batch_size`) receive compatible
    inputs together. Everything else, including every procedure, runs through :func:`compute` one input at a time.

    Programs that start slowly can also stay loaded between inputs, and between calls, with the ``in_process`` field of
    ``task_config``. This needs :attr:`~qcengine.programs.ProgramHarness.supports_in_process` (for now, only Psi4).

    Parameters
    ----------
    inputs
        QCSchema inputs, each anything that :func:`compute` accepts. Specifications, schema versions, and dictionaries
        or models may be mixed.
    program
        The CMS program or procedure with which to execute every input.
    raise_error
        Raise the first error encountered, discarding other results (`True`), or encode each error in the
        `FailedOperation` for its input (`False`).
    task_config
        A dictionary of local configuration options corresponding to a TaskConfig object. This is the budget for the
        whole call: batches run one after another and each may use all of it. A native batch is retried as a unit, up
        to ``retries`` times, if the harness raises ``RandomError``. A ``RandomError`` returned for one input uses
        that input's remaining retries alone. If the whole batch fails, each scalar fallback gets its own retry budget.
    return_dict
        Returns dictionary serializations instead of models. See :func:`compute`.
    return_version
        The schema version to return. If -1, the version of each input is used.
    max_batch_size
        Most inputs that the harness receives together. By default, the harness's own ``default_batch_size``, which may
        be exceeded here. More inputs generally need more memory. Use 1 to disable native batching. Harnesses without
        native batching always receive one input at a time.

    Returns
    -------
    results
        One result or FailedOperation per input, in input order, each as :func:`compute` would return it. For results
        from a native batch, provenance has the additional fields ``batch_size`` and ``batch_wall_time``, and
        ``wall_time`` is an equal share of the latter plus any time spent retrying that input alone.

    Notes
    -----
    If a whole batch fails, its members run individually and a log message summarizes the outcome. Successful
    results keep the batch error in ``provenance.batch_error``. Failures keep their own error and store the original
    input index, batch size and batch error in ``error.extras["batch"]``. Its ``responsible`` field is True for an
    input or convergence error observed alone when a later calculation succeeds, and None otherwise. This flag
    describes the scalar failure, not the cause of the batch failure. With ``raise_error``, an exception identifies
    the input and the original batch error.

    .. versionadded:: 0.53.0

    """
    if isinstance(inputs, (dict, str)) or hasattr(inputs, "schema_version"):
        raise TypeError("compute_batch takes a sequence of inputs. Use compute for a single input.")
    if max_batch_size is not None and max_batch_size < 1:
        raise ValueError(f"max_batch_size must be at least 1, not {max_batch_size}.")
    if return_version not in (-1, 1, 2):
        raise ValueError(f"return_version must be -1, 1, or 2, not {return_version}.")

    inputs = list(inputs)
    results = [None] * len(inputs)
    executor, batches = _plan_native_batches(inputs, program, task_config, return_dict, return_version, max_batch_size)

    def run_alone(index):
        input_data = inputs[index]
        result = None
        with compute_wrapper(capture_output=False, raise_error=raise_error) as metadata:
            with _naming_input(index, input_data):
                result = compute(
                    input_data,
                    program,
                    raise_error=raise_error,
                    task_config=task_config,
                    return_dict=return_dict,
                    return_version=return_version,
                )
        if not metadata["success"]:
            # compute() can still raise for, e.g., inputs that aren't a dict or model
            result = _unprocessable_input(input_data, metadata, return_dict, return_version)
        return result

    for batch in batches:
        batch_results, error = _compute_native_batch(executor, batch, raise_error, return_dict)
        if error is not None:
            batch_results = _isolate_failure(executor.name, batch, error, run_alone)
        for item, result in zip(batch, batch_results):
            results[item.index] = result

    for index in range(len(inputs)):
        if results[index] is None:
            results[index] = run_alone(index)

    return results


@dataclass
class _BatchItem:
    """An input that has been validated for a native batch."""

    index: int  # position among the inputs to compute_batch
    original: Union[Dict[str, Any], "BaseModel"]
    model: "AtomicInput"
    config: "TaskConfig"
    return_version: int

    def fail(self, metadata: Dict[str, Any], return_dict: bool) -> Union["FailedOperation", Dict[str, Any]]:
        """Encode the error in ``metadata`` with the same payload as `compute`."""
        payload = self.original
        if self.return_version >= 2:
            payload = self.model
        elif isinstance(payload, dict):
            payload = payload.copy()
        return handle_output_metadata(payload, metadata, return_dict=return_dict, convert_version=self.return_version)


def _plan_native_batches(
    inputs, program, task_config, return_dict, return_version, max_batch_size
) -> Tuple[Optional["ProgramHarness"], List[List[_BatchItem]]]:
    """Group the inputs that the harness can take together. Inputs left out are to be run by `compute`, which also
    reports any problem encountered here."""

    try:
        if program.lower() in list_all_procedures():
            return None, []
        executor = get_program(program)
    except Exception:
        return None, []

    limit = max_batch_size or executor.default_batch_size
    if executor.default_batch_size < 2 or limit < 2:  # harness hasn't opted in, or caller has opted out
        return executor, []

    groups = {}
    for index, original in enumerate(inputs):
        try:
            model, input_version = executor.build_input_model(original, return_input_schema_version=True)
            version = input_version if return_version == -1 else return_version
            if version == 1 and sys.version_info >= (3, 14):
                # see compute() for v1 on Python 3.14+
                if not (return_dict and os.environ.get("QCNG_USE_V1V2_SHIM")):
                    continue
                version = QCEL_V1V2_SHIM_CODE

            model, config = _prepare_config(model, task_config)
            key = executor.batch_key(model)
        except Exception:
            continue
        if key is not None:
            item = _BatchItem(index, original, model, config, version)
            groups.setdefault((key, config.model_dump_json()), []).append(item)

    batches = [group[i : i + limit] for group in groups.values() for i in range(0, len(group), limit)]
    return executor, [batch for batch in batches if len(batch) > 1]


def _compute_native_batch(
    executor, batch: List[_BatchItem], raise_error: bool, return_dict: bool
) -> Tuple[Optional[List[Any]], Optional[str]]:
    """Run one batch through the harness. Return either a finished result or FailedOperation for each item or, if the
    batch failed as a whole, a description of the error."""

    config = batch[0].config
    batch_metadata = {"retries": 0}
    outputs = None
    start = time.time()
    try:
        with environ_context(config=config):
            for attempt in range(config.retries + 1):
                try:
                    outputs = executor.compute_batch([item.model for item in batch], config)
                    break
                except RandomError:
                    if attempt == config.retries:
                        raise
                    batch_metadata["retries"] += 1

        if not isinstance(outputs, (list, tuple)) or len(outputs) != len(batch):
            found = f"{len(outputs)} results" if isinstance(outputs, (list, tuple)) else type(outputs).__name__
            raise UnknownError(f"{executor.name} batch of {len(batch)} inputs returned {found}; results discarded.")
    except Exception as exc:
        # keep only the text, since the traceback can hold on to the batch's memory
        return None, f"{type(exc).__name__}: {exc}"
    batch_metadata["wall_time"] = time.time() - start

    shared = {
        "retries": batch_metadata["retries"],
        "wall_time": batch_metadata["wall_time"] / len(batch),
        "provenance": {"batch_size": len(batch), "batch_wall_time": batch_metadata["wall_time"]},
    }

    results = []
    for item, output in zip(batch, outputs):
        details = shared.copy()
        with _naming_input(item.index, item.model), compute_wrapper(
            capture_output=False, raise_error=raise_error
        ) as metadata:
            # A returned RandomError belongs to this member. Never replay successful neighbors.
            while isinstance(output, RandomError) and details["retries"] < config.retries:
                details["retries"] += 1
                start = time.time()
                try:
                    with environ_context(config=config):
                        output = executor.compute(item.model, config)
                except RandomError as exc:
                    output = exc
                finally:
                    details["wall_time"] += time.time() - start

            # finishing is guarded, too, so that one bad output can't take down its neighbors
            result = handle_output_metadata(
                _check_batch_output(output, item, executor.name),
                {**metadata, **details},
                raise_error=raise_error,
                return_dict=return_dict,
                convert_version=item.return_version,
            )
        if not metadata["success"]:
            result = item.fail({**metadata, **details}, return_dict)
        results.append(result)

    return results, None


def _isolate_failure(program: str, batch: List[_BatchItem], error: str, run_alone: Callable[[int], Any]) -> List[Any]:
    """Recover each member independently and attach the original batch error."""

    def succeeded(result):
        return result["success"] if isinstance(result, dict) else result.success

    gc.collect()  # the failed batch may have left, e.g., arrays on a GPU in reference cycles
    size = len(batch)
    results = []
    for item in batch:
        try:
            results.append(run_alone(item.index))
        except Exception as exc:  # only if raise_error
            _add_note(exc, f"This input was run alone because its batch of {size} failed with: {error}")
            raise

    good = {i for i, result in enumerate(results) if succeeded(result)}
    last_good = max(good, default=-1)
    checked = False
    failures = []
    for i, (item, result) in enumerate(zip(batch, results)):
        if i in good:
            results[i] = _amend(result, "provenance", batch_error=error)
            continue

        label = _label(item.index, item.model)
        failures.append(label)
        old = result["error"] if isinstance(result, dict) else result.error.model_dump()
        specific = old["error_type"] in ("input_error", "convergence_error")
        # Only recheck the process if a later success could make this failure conclusive.
        if specific and good and i > last_good and not checked:
            checked = True
            if succeeded(run_alone(batch[min(good)].index)):
                last_good = size
        conclusive = specific and i < last_good
        batch_info = {"index": item.index, "size": size, "error": error, "responsible": True if conclusive else None}
        note = f"The calculation for {label} also failed alone after its {program} batch of {size} failed with: {error}"
        results[i] = _amend(
            result,
            "error",
            error_message=f"{old['error_message'].rstrip()}\n\n{note}",
            extras={**(old.get("extras") or {}), "batch": batch_info},
        )

    summary = (
        "Also failed alone: " + ", ".join(failures) if failures else "All succeeded alone. Try a lower max_batch_size."
    )
    logging.getLogger(__name__).warning("%s batch of %d inputs failed with: %s\n%s", program, size, error, summary)
    return results


def _amend(result, field: str, **updates):
    """Copy of a result, which may be a dict or model, with changes to the members of one field"""
    if isinstance(result, dict):
        return {**result, field: {**result[field], **updates}}
    return result.model_copy(update={field: getattr(result, field).model_copy(update=updates)})


def _label(index: int, input_data) -> str:
    """Describe an input to `compute_batch` well enough for a user to find it."""
    is_dict = isinstance(input_data, dict)
    details = []
    ident = input_data.get("id") if is_dict else getattr(input_data, "id", None)
    if ident is not None:
        details.append(f"id {ident!r}")
    molecule = None if is_dict else getattr(input_data, "molecule", None)
    if hasattr(molecule, "get_molecular_formula"):
        details.append(molecule.get_molecular_formula())
    return f"input {index}" + (f" ({', '.join(details)})" if details else "")


@contextmanager
def _naming_input(index: int, input_data):
    """Note on any exception which input to `compute_batch` it came from."""
    try:
        yield
    except Exception as exc:
        _add_note(exc, f"Raised for {_label(index, input_data)} of compute_batch.")
        raise


def _add_note(exc: Exception, note: str) -> None:
    """Same as ``exc.add_note``, which needs Python 3.11. Tracebacks show notes from then on."""
    exc.__notes__ = [*getattr(exc, "__notes__", []), note]


def _check_batch_output(output, item: _BatchItem, program: str):
    """Return a harness's output for ``item`` if it belongs there, else raise."""
    from qcelemental.models.v2 import AtomicInput, AtomicResult, FailedOperation

    if isinstance(output, Exception):
        raise output
    if not isinstance(output, (AtomicResult, FailedOperation)):
        raise UnknownError(f"{program} batch returned a {type(output).__name__}, not a v2 result, for an input.")

    echo = output.input_data
    if isinstance(output, FailedOperation) and not isinstance(echo, AtomicInput):
        # Partial or legacy error payloads cannot establish a mismatch. Keep the harness error.
        try:
            echo = AtomicInput.model_validate(echo)
        except ValueError:
            return output.model_copy(update={"input_data": item.model})
    if echo is not item.model and echo.model_dump_json() != item.model.model_dump_json():
        raise UnknownError(f"{program} batch returned the result of another input; outputs may be out of order.")
    return output


def _unprocessable_input(input_data, metadata: Dict[str, Any], return_dict: bool, return_version: int):
    """Encode an error that `compute` raised rather than returned."""
    if return_version == -1:
        is_dict = isinstance(input_data, dict)
        schema_version = input_data.get("schema_version") if is_dict else getattr(input_data, "schema_version", 1)
        return_version = 2 if schema_version == 2 else 1
    if sys.version_info >= (3, 14):
        return_version = 2

    return handle_output_metadata(
        {"input_data": repr(input_data)}, metadata, return_dict=return_dict, convert_version=return_version
    )


def compute_procedure(*args, **kwargs):
    from qcelemental.models.common_models import _qcsk_v2_default_v1_importpathschange

    warnings.warn(
        "Using the `compute_procedure` function is deprecated in favor of using `compute`, "
        f"and as soon as version {_qcsk_v2_default_v1_importpathschange} it will stop working.",
        category=FutureWarning,
        stacklevel=2,
    )
    if "procedure" in kwargs:
        kwargs["program"] = kwargs.pop("procedure")
    return compute(*args, **kwargs)
