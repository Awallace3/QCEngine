import importlib.metadata
import os
from typing import TYPE_CHECKING, Any, ClassVar, Dict

from qcelemental.models.v2 import AtomicResult, Provenance
from qcelemental.util import safe_version, which_import

from qcengine.exceptions import InputError, ResourceError
from qcengine.programs.model import ProgramHarness

if TYPE_CHECKING:
    from qcelemental.models.v2 import AtomicInput

    from qcengine.config import TaskConfig


class QCMLForgeHarness(ProgramHarness):
    """A harness to run QCMLForge total-energy models <https://github.com/Awallace3/QCMLForge>

    ``model.method`` is ``ff6-dh``. The result is always the absolute energy of the molecule. FF6-DH's direct
    interaction energies are a different quantity and are not available here; for interaction energies, run this
    harness through QCManyBody.

    Ghost atoms are ignored, since the model has no basis functions to place on them. Counterpoise-corrected and
    uncorrected many-body results are therefore equal.

    Each call evaluates one molecule. The loaded model is reused by later calls in the same Python process.

    Weights download from Hugging Face on first use if ``QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED=1``. Runs on CPU.

    Keywords:
        group (str): training level of theory that sets the absolute energy scale, default
            ``omol25|wb97m-v/def2-tzvpd``. See ``apnet_pt.ff6_dh.GROUPS``.
    """

    _CACHE = {}

    _defaults: ClassVar[Dict[str, Any]] = {
        "name": "QCMLForge",
        "scratch": False,
        "thread_safe": True,
        "thread_parallel": False,
        "node_parallel": False,
        "managed_memory": False,
    }

    version_cache: Dict[str, str] = {}

    @staticmethod
    def found(raise_error: bool = False) -> bool:
        # look for ff6_dh on disk, since `which_import("apnet_pt.ff6_dh")` would import torch
        package = which_import("apnet_pt")
        found = package is not None and os.path.isdir(os.path.join(os.path.dirname(package), "ff6_dh"))
        if raise_error and not found:
            raise ModuleNotFoundError(
                "QCMLForge with FF6-DH (Python module 'apnet_pt.ff6_dh') not found. "
                "Please install via `pip install git+https://github.com/Awallace3/QCMLForge.git`."
            )
        return found

    def get_version(self) -> str:
        self.found(raise_error=True)

        which_prog = which_import("apnet_pt")
        if which_prog not in self.version_cache:
            try:
                version = importlib.metadata.version("qcmlforge")
            except importlib.metadata.PackageNotFoundError:  # source tree on PYTHONPATH
                version = "0+unknown"
            self.version_cache[which_prog] = safe_version(version)

        return self.version_cache[which_prog]

    def load_model(self, name: str):
        model_name = name.lower()
        if model_name in self._CACHE:
            return self._CACHE[model_name]

        if model_name != "ff6-dh":
            raise InputError(f"QCMLForge model {name} not recognized. Available: ['ff6-dh']")

        from apnet_pt.ff6_dh import FF6DH

        try:
            self._CACHE[model_name] = FF6DH.from_pretrained()
        except RuntimeError as e:  # weights not cached and download declined or failed
            raise ResourceError(str(e)) from e
        return self._CACHE[model_name]

    def compute(self, input_data: "AtomicInput", config: "TaskConfig"):
        self.found(raise_error=True)

        import torch
        from apnet_pt.ff6_dh import GROUPS, pack

        from qcengine.units import ureg

        spec = input_data.specification
        if spec.driver != "energy":
            raise InputError(f"QCMLForge driver {spec.driver} not implemented. Only energy is available.")
        unknown = set(spec.keywords) - {"group"}
        if unknown:
            raise InputError(f"QCMLForge does not support keywords {sorted(unknown)}. Available: ['group']")
        group = spec.keywords.get("group", GROUPS[0])

        model = self.load_model(spec.model.method)

        # ghosts never reach the model; charge and multiplicity already describe the real atoms only
        mol = input_data.molecule
        real = mol.real
        try:
            batch = pack(
                mol.atomic_numbers[real],
                mol.geometry[real] * ureg.conversion_factor("bohr", "angstrom"),
                counts=[int(real.sum())],
                charges=[mol.molecular_charge],
                multiplicity=mol.molecular_multiplicity,
                group=group,
            )
            with torch.no_grad():
                energy = model(batch, absolute=True).item()
        except ValueError as e:  # unsupported element, charge, multiplicity or group
            raise InputError(f"QCMLForge {spec.model.method}: {e}") from e
        energy *= ureg.conversion_factor("eV", "hartree")

        return AtomicResult(
            input_data=input_data,
            molecule=mol,
            success=True,
            properties={"return_energy": energy, "calcinfo_natom": len(mol.symbols)},
            return_result=energy,
            extras={"qcmlforge": {"group": group}},
            provenance=Provenance(creator="QCMLForge", version=self.get_version(), routine="FF6DH"),
        )
