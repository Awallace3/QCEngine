from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Union

import numpy as np
from qcelemental.models.v2 import AtomicResult, Provenance
from qcelemental.util import safe_version, which_import

from qcengine.exceptions import InputError, ResourceError, UnknownError
from qcengine.programs.model import ProgramHarness

if TYPE_CHECKING:
    from qcelemental.models.v2 import AtomicInput

    from qcengine.config import TaskConfig


class ORBHarness(ProgramHarness):
    """A harness to run ORB models <https://github.com/orbital-materials/orb-models>"""

    _CACHE = {}

    _defaults: ClassVar[Dict[str, Any]] = {
        "name": "ORB",
        "scratch": False,
        "thread_safe": True,
        "thread_parallel": False,
        "node_parallel": False,
        "managed_memory": False,
        "default_batch_size": 16,  # gives most of the gain on both CPU and GPU
    }

    version_cache: Dict[str, str] = {}

    @staticmethod
    def found(raise_error: bool = False) -> bool:
        return which_import(
            "orb_models",
            return_bool=True,
            raise_error=raise_error,
            raise_msg="Please install via `pip install orb-models`.",
        )

    def get_version(self) -> str:
        self.found(raise_error=True)

        which_prog = which_import("orb_models")
        if which_prog not in self.version_cache:
            import orb_models

            self.version_cache[which_prog] = safe_version(orb_models.__version__)

        return self.version_cache[which_prog]

    @staticmethod
    def resolve_device(keywords: Dict[str, Any]) -> str:
        """Pick the torch device, honouring an explicit ``device`` keyword over autodetection.

        orb loads models with an unconditional ``.cuda(device)``, so cpu and cuda are the only
        options (no mps)
        """
        import torch

        requested = keywords.get("device", "auto")
        if requested != "auto":
            return requested
        return "cuda" if torch.cuda.is_available() else "cpu"

    def load_model(self, name: str, device: str):
        """Return the (model, adapter) pair orb's loaders hand back."""
        # cache on device too, else a cpu-loaded model is handed back for a gpu request
        key = (name.lower(), device)
        if key in self._CACHE:
            return self._CACHE[key]

        from orb_models.forcefield import pretrained

        if key[0] not in pretrained.ORB_PRETRAINED_MODELS:
            raise InputError(f"ORB model {name} not recognized. Available: {sorted(pretrained.ORB_PRETRAINED_MODELS)}")

        self._CACHE[key] = pretrained.ORB_PRETRAINED_MODELS[key[0]](device=device)
        return self._CACHE[key]

    def compute(self, input_data: "AtomicInput", config: "TaskConfig") -> "AtomicResult":
        result = self.compute_batch([input_data], config)[0]
        if isinstance(result, Exception):
            raise result
        return result

    def compute_batch(
        self, inputs: List["AtomicInput"], config: "TaskConfig"
    ) -> List[Union["AtomicResult", InputError, UnknownError]]:
        """Evaluate molecules in one model call. All ``inputs`` have the same specification; see `batch_key`.

        ORB sums reference energies in float32, so a total energy may differ from `compute` in its last float32 digit,
        up to 3e-4 hartree at 3000 hartree. Forces are predicted, and returned in properties, for any driver.
        """
        self.found(raise_error=True)

        from qcengine.units import ureg

        specification = inputs[0].specification
        if specification.driver not in ["energy", "gradient"]:
            message = f"ORB can only compute energy and gradient driver methods. Requested {specification.driver} not supported."
            return [InputError(message) for _ in inputs]

        device = self.resolve_device(specification.keywords)
        try:
            model, adapter = self.load_model(name=specification.model.method, device=device)
        except InputError as exc:
            return [InputError(exc.raw_message, extras=exc.extras) for _ in inputs]

        # ORB may either raise for the whole batch or return a meaningless energy for these
        results = [self._check_geometry(input_data) for input_data in inputs]
        valid = [i for i, error in enumerate(results) if error is None]
        if not valid:
            return results

        import torch
        from ase import Atoms

        # the omol models are charge/spin conditioned and require both together in atoms.info
        atoms = [
            Atoms(
                numbers=input_data.molecule.atomic_numbers,
                positions=input_data.molecule.geometry * ureg.conversion_factor("bohr", "angstrom"),
                info={
                    "charge": input_data.molecule.molecular_charge,
                    "spin": input_data.molecule.molecular_multiplicity,
                },
            )
            for input_data in (inputs[i] for i in valid)
        ]
        try:
            batch = adapter.from_ase_atoms_list(atoms, device=device)
            out = model.predict(batch)
        except torch.cuda.OutOfMemoryError as exc:
            raise ResourceError(
                f"ORB ran out of GPU memory for {len(atoms)} molecule(s) at once with {sum(map(len, atoms))} atoms in "
                f"total, the largest with {max(map(len, atoms))}. {exc}"
            ) from None

        # conservative regressors name their outputs on the model (and may suffix a level of
        # theory); direct regressors just key on the head names
        energies = out[getattr(model, "energy_name", "energy")].reshape(-1).tolist()
        forces = out[getattr(model, "grad_forces_name", "forces")].detach().cpu().numpy()

        start = 0
        for i, energy in zip(valid, energies):
            stop = start + len(inputs[i].molecule.atomic_numbers)
            if np.isfinite(energy) and np.isfinite(forces[start:stop]).all():
                results[i] = self._build_result(inputs[i], energy, forces[start:stop], device)
            else:
                results[i] = UnknownError("ORB predicted an energy or forces that are not finite for this molecule.")
            start = stop
        return results

    @staticmethod
    def _check_geometry(input_data: "AtomicInput"):
        """Return an error if any coordinate is NaN or infinite."""
        bad = np.flatnonzero(~np.isfinite(input_data.molecule.geometry).all(axis=1)).tolist()
        if bad:
            return InputError(f"Molecule has coordinates that are not finite for atoms {bad} (counting from 0).")
        return None

    def _build_result(self, input_data: "AtomicInput", energy: float, forces, device: str) -> "AtomicResult":
        """Package a prediction (eV, eV/angstrom) for one molecule."""
        from qcengine.units import ureg

        ret_data = {
            "input_data": input_data,
            "molecule": input_data.molecule,
            "success": False,
            "properties": {
                "return_energy": energy * ureg.conversion_factor("eV", "hartree"),
                "return_gradient": -1.0 * forces * ureg.conversion_factor("eV / angstrom", "hartree / bohr"),
                "calcinfo_natom": len(input_data.molecule.atomic_numbers),
            },
            "extras": {"orb": {"device": device}},
        }
        if input_data.specification.driver == "energy":
            ret_data["return_result"] = ret_data["properties"]["return_energy"]
        else:
            ret_data["return_result"] = ret_data["properties"]["return_gradient"]

        ret_data["provenance"] = Provenance(creator="orb_models", version=self.get_version(), routine="load_model")

        ret_data["success"] = True

        return AtomicResult(**ret_data)
