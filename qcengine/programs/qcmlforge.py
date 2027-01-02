import contextlib
import importlib.metadata
import os
import sys
from typing import TYPE_CHECKING, Any, ClassVar, Dict, List, Union

import numpy as np
from qcelemental.models.v2 import AtomicResult, Molecule, Provenance
from qcelemental.util import safe_version, which_import

from qcengine.exceptions import InputError, ResourceError, UnknownError
from qcengine.programs.model import ProgramHarness
from qcengine.units import ureg

if TYPE_CHECKING:
    from qcelemental.models.v2 import AtomicInput

    from qcengine.config import TaskConfig


class QCMLForgeHarness(ProgramHarness):
    """Run QCMLForge <https://github.com/Awallace3/QCMLForge> models on one or more molecules.

    As for SAPT in Psi4, one AP-Net calculation on a dimer returns its **interaction** energy, not a total energy.
    The molecule needs two closed-shell fragments, and the monomers are not calculated separately, so do not run these
    methods through QCManyBody. ``model.method`` is one of:

    ``apnet2``
        AP-Net2 ensemble trained on SAPT0/aug-cc-pV(D+d)Z. ``return_result`` is the total interaction energy.
        ``extras["qcvars"]`` holds it and its components under Psi4's names: ``SAPT ELST ENERGY``,
        ``SAPT EXCH ENERGY``, ``SAPT IND ENERGY``, ``SAPT DISP ENERGY`` and ``SAPT TOTAL ENERGY``.

        Keyword ``weights`` (str): weight set, default ``qcmlforge``. See
        ``apnet_pt.hf_pretrained.apnet2_weight_sets()``.

    ``dapnet2``
        dAP-Net2 estimate of the error in another method's interaction energy, E(m1) - E(CCSD(T)/CBS/CP).
        **Subtract** ``return_result`` from the m1 interaction energy to correct it.

        Keyword ``m1`` (str, required): the method to correct, such as ``HF/aug-cc-pVDZ/CP``. See
        ``apnet_pt.pretrained_models.dapnet2_levels_of_theory_pretrained()``.

    ``ff6-dh``
        Experimental. Unlike the methods above, returns the absolute energy or gradient of any closed-shell molecule.

        Keyword ``group`` (str): training level of theory. See ``apnet_pt.ff6_dh.GROUPS``.
        ``dtype`` is ``float32`` (training precision, mixed) or ``float64`` (recommended for energy differences).
        ``device`` is ``cpu`` (default) or ``cuda``. Only FF6-DH is suitable for QCManyBody subset energies.

    Ghost atoms never reach a model. Their gradient is zero.

    Weights download from Hugging Face on first use if ``QCMLFORGE_AUTO_DOWNLOAD_PRETRAINED=1``.
    """

    _CACHE = {}

    _defaults: ClassVar[Dict[str, Any]] = {
        "name": "QCMLForge",
        "scratch": False,
        "thread_safe": True,
        "thread_parallel": False,
        "node_parallel": False,
        "managed_memory": False,
        "default_batch_size": 8,
    }

    version_cache: Dict[str, str] = {}

    @staticmethod
    def found(raise_error: bool = False) -> bool:
        # releases through 0.1.0 have no `hf_pretrained`. look on disk since importing it would import torch
        package = which_import("apnet_pt")
        found = package is not None and os.path.isfile(os.path.join(os.path.dirname(package), "hf_pretrained.py"))
        if raise_error and not found:
            raise ModuleNotFoundError(
                "QCMLForge newer than 0.1.0 (Python module 'apnet_pt.hf_pretrained') not found. "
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

    def load_apnet2(self, weights: str) -> list:
        """The AP-Net2 ensemble members of a weight set."""
        key = ("apnet2", weights)
        if key not in self._CACHE:
            from apnet_pt.AtomPairwiseModels.apnet2 import APNet2Model
            from apnet_pt.hf_pretrained import apnet2_weight_set_size, resolve_apnet2_weights

            try:
                paths = [resolve_apnet2_weights(i, weights) for i in range(apnet2_weight_set_size(weights))]
            except ValueError as e:  # unknown weight set
                raise InputError(f"QCMLForge apnet2: {e}") from e
            except RuntimeError as e:  # weights not cached and download declined or failed
                raise ResourceError(str(e)) from e
            self._CACHE[key] = [
                APNet2Model(pre_trained_model_path=p["pair"], atom_model_pre_trained_path=p["atom"], use_GPU=False)
                for p in paths
            ]
        return self._CACHE[key]

    def load_ff6_dh(self, dtype: str = "float32", device: str = "cpu"):
        import torch

        if dtype not in ("float32", "float64"):
            raise InputError("QCMLForge ff6-dh dtype must be 'float32' or 'float64'.")
        if device not in ("cpu", "cuda"):
            raise InputError("QCMLForge ff6-dh device must be 'cpu' or 'cuda'.")
        if device == "cuda":
            if not torch.cuda.is_available():
                raise ResourceError("QCMLForge ff6-dh requested CUDA, but CUDA is not available.")
            device = f"cuda:{torch.cuda.current_device()}"

        key = ("ff6-dh", dtype, device)
        if key not in self._CACHE:
            from apnet_pt.ff6_dh import FF6DH

            try:
                self._CACHE[key] = FF6DH.from_pretrained(dtype=getattr(torch, dtype)).to(device)
            except (RuntimeError, ValueError) as e:
                raise ResourceError(str(e)) from e
        return self._CACHE[key]

    @staticmethod
    def _dimer(mol: Molecule) -> Molecule:
        """The two monomers without ghost atoms, or an error if the models do not apply to them.

        QCMLForge itself ignores multiplicities, truncates charges and accepts untrained elements.
        """
        from apnet_pt.constants import ALLOWED_ELEMENTS

        monomers = [
            (atoms[mol.real[atoms]], charge, multiplicity)
            for atoms, charge, multiplicity in zip(mol.fragments, mol.fragment_charges, mol.fragment_multiplicities)
            if mol.real[atoms].any()
        ]
        if len(monomers) != 2:
            raise InputError(
                f"QCMLForge AP-Net models need a molecule with two fragments of real atoms, not {len(monomers)}. "
                "They return the interaction energy directly, so do not calculate the monomers."
            )
        atoms, charges, multiplicities = zip(*monomers)
        if set(multiplicities) != {1}:
            raise InputError(f"QCMLForge AP-Net models need singlet fragments, not multiplicities {multiplicities}.")
        if not all(float(charge).is_integer() for charge in charges):
            raise InputError(f"QCMLForge AP-Net models need integer fragment charges, not {charges}.")
        order = np.concatenate(atoms)
        unknown = set(mol.atomic_numbers[order].tolist()) - ALLOWED_ELEMENTS
        if unknown:
            raise InputError(f"QCMLForge AP-Net models are not trained for atomic numbers {sorted(unknown)}.")

        n_a = len(atoms[0])
        return Molecule(
            symbols=mol.symbols[order],
            geometry=mol.geometry[order],
            fragments=[np.arange(n_a), np.arange(n_a, len(order))],
            fragment_charges=charges,
            fragment_multiplicities=multiplicities,
            fix_com=True,
            fix_orientation=True,
        )

    def _apnet2(self, dimers: List[Molecule], driver: str, weights: str = "qcmlforge"):
        members = [model.predict_qcel_mols(dimers, batch_size=len(dimers)) for model in self.load_apnet2(weights)]
        components = np.mean(members, axis=0) * ureg.conversion_factor("kcal/mol", "hartree")
        return [self._sapt_result(row, weights) for row in components]

    @staticmethod
    def _sapt_result(components, weights):
        elst, exch, ind, disp = components
        total = float(elst + exch + ind + disp)
        qcvars = {
            "SAPT ELST ENERGY": float(elst),
            "SAPT EXCH ENERGY": float(exch),
            "SAPT IND ENERGY": float(ind),
            "SAPT DISP ENERGY": float(disp),
            "SAPT TOTAL ENERGY": total,
            "CURRENT ENERGY": total,
        }
        return {"energy": total, "extras": {"qcvars": qcvars, "qcmlforge": {"weights": weights}}}

    def _dapnet2(self, dimers: List[Molecule], driver: str, m1: str = None):
        from apnet_pt.pretrained_models import dapnet2_levels_of_theory_pretrained, dapnet2_model_predict

        levels = dapnet2_levels_of_theory_pretrained()
        if m1 not in levels:
            raise InputError(f"QCMLForge dapnet2 needs keyword 'm1' from {levels}, not {m1!r}.")
        m2 = "CCSD(T)/CBS/CP"
        try:
            energies = dapnet2_model_predict(dimers, m1, m2, compile=False, use_GPU=False, batch_size=len(dimers))
        except RuntimeError as e:
            raise ResourceError(str(e)) from e
        factor = ureg.conversion_factor("kcal/mol", "hartree")
        return [{"energy": float(e * factor), "extras": {"qcmlforge": {"m1": m1, "m2": m2}}} for e in energies]

    def _ff6_dh(
        self,
        mols: List[Molecule],
        driver: str,
        group: str = "omol25|wb97m-v/def2-tzvpd",
        dtype: str = "float32",
        device: str = "cpu",
    ):
        import torch
        from apnet_pt.ff6_dh import pack

        model = self.load_ff6_dh(dtype, device)
        target = next(model.parameters()).device
        # One count per structure (not per fragment) selects the total-energy head.
        counts = [int(m.real.sum()) for m in mols]
        xyz = np.concatenate([m.geometry[m.real] for m in mols]) * ureg.conversion_factor("bohr", "angstrom")
        try:
            batch = pack(
                np.concatenate([m.atomic_numbers[m.real] for m in mols]),
                torch.as_tensor(xyz, dtype=torch.float64, device=target),
                counts=counts,
                charges=[m.molecular_charge for m in mols],
                group=group,
            )
            if driver == "gradient":
                energies, forces = model.energy_forces(batch)
                gradients = -forces.cpu().numpy() * ureg.conversion_factor("eV/angstrom", "hartree/bohr")
            else:
                with torch.no_grad():
                    energies = model(batch, absolute=True)
        except torch.cuda.OutOfMemoryError as e:
            raise ResourceError(f"QCMLForge ff6-dh ran out of memory for {len(mols)} structures: {e}") from None
        except ValueError as e:  # unsupported element, charge, multiplicity or group
            raise InputError(f"QCMLForge ff6-dh: {e}") from e

        outputs = []
        start = 0
        for mol, count, energy in zip(mols, counts, energies.tolist(), strict=True):
            ret = {
                "energy": energy * ureg.conversion_factor("eV", "hartree"),
                "extras": {"qcmlforge": {"group": group, "dtype": dtype, "device": str(target)}},
            }
            if driver == "gradient":
                ret["gradient"] = np.zeros_like(mol.geometry)
                ret["gradient"][mol.real] = gradients[start : start + count]
                start += count
            outputs.append(ret)
        return outputs

    def compute(self, input_data: "AtomicInput", config: "TaskConfig"):
        result = self.compute_batch([input_data], config)[0]
        if isinstance(result, Exception):
            raise result
        return result

    def compute_batch(
        self, inputs: List["AtomicInput"], config: "TaskConfig"
    ) -> List[Union[AtomicResult, InputError, UnknownError]]:
        """Evaluate a common specification while keeping original molecules and input order."""
        self.found(raise_error=True)

        # method: (function, keywords, drivers, provenance)
        methods = {
            "apnet2": (self._apnet2, {"weights"}, {"energy"}, "APNet2Model"),
            "dapnet2": (self._dapnet2, {"m1"}, {"energy"}, "dAPNet2Model"),
            "ff6-dh": (self._ff6_dh, {"group", "device", "dtype"}, {"energy", "gradient"}, "FF6DH"),
        }
        spec = inputs[0].specification
        method = spec.model.method.lower()
        if method not in methods:
            raise InputError(f"QCMLForge method {spec.model.method} not recognized. Available: {sorted(methods)}")
        evaluate, keywords, drivers, routine = methods[method]
        driver = spec.driver.value
        if driver not in drivers:
            raise InputError(f"QCMLForge {method} driver {driver} not implemented. Available: {sorted(drivers)}")
        unknown = set(spec.keywords) - keywords
        if unknown:
            raise InputError(f"QCMLForge {method} does not support keywords {sorted(unknown)}. Available: {keywords}")

        results = [None] * len(inputs)
        valid = []
        mols = []
        # Keep bad inputs out of the model call. If the model itself rejects a batch,
        # compute_batch's scalar recovery can still identify the offending molecule.
        with contextlib.redirect_stdout(sys.stderr):
            for i, item in enumerate(inputs):
                mol = item.molecule
                try:
                    if not np.isfinite(mol.geometry[mol.real]).all():
                        raise InputError("QCMLForge expects finite coordinates.")
                    if method == "ff6-dh":
                        if mol.molecular_multiplicity != 1:
                            raise InputError("QCMLForge ff6-dh only supports singlet structures.")
                    else:
                        mol = self._dimer(mol)
                except InputError as e:
                    results[i] = e
                    continue
                valid.append(i)
                mols.append(mol)

            if not valid:
                return results
            predictions = evaluate(mols, driver, **spec.keywords)

        for i, ret in zip(valid, predictions, strict=True):
            if not np.isfinite(ret["energy"]) or not np.isfinite(ret[driver]).all():
                results[i] = UnknownError(f"QCMLForge {method} returned a non-finite prediction.")
            else:
                results[i] = self._build_result(inputs[i], driver, routine, ret)
        return results

    def _build_result(self, input_data, driver, routine, ret):
        mol = input_data.molecule
        properties = {"return_energy": ret["energy"], "calcinfo_natom": len(mol.symbols)}
        if driver == "gradient":
            properties["return_gradient"] = ret["gradient"]
        return AtomicResult(
            input_data=input_data,
            molecule=mol,
            success=True,
            properties=properties,
            return_result=ret[driver],
            extras=ret["extras"],
            provenance=Provenance(creator="QCMLForge", version=self.get_version(), routine=routine),
        )
