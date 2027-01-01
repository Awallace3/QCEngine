Single Compute
==============

QCEngine's primary purpose is to consume the MolSSI `QCSchema <https://github.com/MolSSI/QC_JSON_Schema>`_ and produce
QCSchema results for a variety of quantum chemistry, semiempirical, and molecular mechanics programs. Single QCSchema representation
comprises of a single ``energy``, ``gradient``, ``hessian``, or ``properties`` evaluation.

Input Description
-----------------

An input description has the following fields:

- ``molecule`` - A QCSchema compliant dictionary or Molecule model.
- ``driver`` - The ``energy``, ``gradient``, ``hessian``, or ``properties`` option.
- ``model`` - A description of the evaluation model. For quantum chemistry this is typically ``method`` and ``basis``. However,
  non-quantum chemistry models are often a simple ``method`` as in ``method = 'UFF'`` for forcefield evaluation.
- ``keywords`` - a dictionary of keywords to pass to the underlying program. These are program-specific keywords.

An example input is as follows:

.. code:: python

    >>> import qcengine as qcng
    >>> import qcelemental as qcel

    >>> mol = qcel.models.Molecule.from_data("""
    >>>     O  0.0  0.000  -0.129
    >>>     H  0.0 -1.494  1.027
    >>>     H  0.0  1.494  1.027
    >>> """)

    >>> inp = qcel.models.AtomicInput(
    >>>     molecule=mol,
    >>>     driver="energy",
    >>>     model={"method": "SCF", "basis": "sto-3g"},
    >>>     keywords={"scf_type": "df"}
    >>> )


Computation
-----------

A single computation can be evaluated with the ``compute`` function as follows:

.. code:: python

    >>> ret = qcng.compute(inp, "psi4")

By default the job is given resources relating to the compute environment it is in; however, these variables can be overridden:

.. code:: python

    >>> ret = qcng.compute(inp, "psi4", local_options={"memory": 2, "ncores": 3})

By default, the job returns a QCSchema Result of the same ``schema_version`` as the Input (v1 if Input version can't be determined). To request a specific version back, use the ``return_version`` keyword:

.. code:: python

    >>> ret = qcng.compute(inp, "psi4", return_version=2)


Many Inputs
-----------

To run many inputs with the same program, pass them to ``compute_batch``:

.. code:: python

    >>> rets = qcng.compute_batch([inp1, inp2, inp3], "orb", task_config={"memory": 8, "ncores": 4})
    >>> [ret.success for ret in rets]
    [True, False, True]

Each input gets a result or ``FailedOperation`` in its original position. Compatible inputs share a native batch
when the harness supports it. Other inputs run through ``compute`` individually. Batches run sequentially in the
current process and share the resource budget in ``task_config``.

ORB defaults to 16 molecules. Use ``max_batch_size`` to request more or fewer, or 1 to disable batching.
Larger batches need more memory and may change the last digits of an energy. If a whole batch fails, QCEngine
tries its members individually. Later batches still use the requested size, so lower it after a memory error.

Successful retries record the batch error in ``provenance.batch_error``. Failed retries keep their own error
and the batch details in ``error.extras["batch"]``. See :func:`~qcengine.compute_batch` for retry and reporting rules.

Keeping a Program Loaded
------------------------

Starting Psi4 takes several seconds, often longer than a small calculation. With ``in_process``, QCEngine runs Psi4 inside
the calling process, so it is loaded only once:

.. code:: python

    >>> rets = qcng.compute_batch(inputs, "psi4", task_config={"in_process": True, "memory": 8, "ncores": 4})

The inputs run one after another, each as it would by itself: specifications can differ, one failure does not affect the
others, and every input gets its own scratch and working directory. Single calls to ``compute`` accept it, too. It is a
setting of ``task_config`` rather than of the input, because it changes where a calculation runs and not what it computes.

- If Psi4 crashes, it takes the calling process with it. Use a separate process if that matters.
- Memory that Psi4 does not release adds up. Restart the process now and then if you see it grow.
- Psi4 settings of the calling session, such as options and memory, are replaced.
- Failed SCF convergence is reported as a ``convergence_error`` instead of an ``unknown_error``.
- Programs other than Psi4 ignore it.

Results
-------

The results contain a complete record of the computation:

.. code:: python

    >>> ret.return_result
    -74.45994963230625

    >>> ret.properties.scf_dipole_moment
    [0.0, 0.0, 0.6635967188869244]

    >>> ret.provenance.cpu
    Intel(R) Core(TM) i7-7820HQ CPU @ 2.90GHz


Input Fields
-------------

Note this is QCSchema v2 ``AtomicInput``. See the QCElemental docs for the
longstanding v1 model.

.. autopydantic_model:: qcelemental.models.v2.AtomicInput
   :noindex:

Returned Fields
---------------

Note this is QCSchema v2 ``AtomicResult``. See the QCElemental docs for the
longstanding v1 model.

.. autopydantic_model:: qcelemental.models.v2.AtomicResult
   :noindex:

FAQ
---

#. Where is scratch so I can access the CMS code's files?

   The QCArchive philosophy is that you shouldn't go looking in scratch for CMS-code-written files since the scratch directory is deleted automatically by QCEngine and even if preserved may be subject to autodeletion if run from a cluster. Instead, QCEngine brings back the primary input and output and any ancillary files from which it can harvest results. Whether these are returned to the user in ``AtomicResult`` can be controlled through protocols in the input like ``atomicinput.protocols.stdout = True`` and eventually (https://github.com/MolSSI/QCElemental/pull/275) ``atomicinput.protocols.native_files = "all"``.

   Nevertheless, you can, of course, access the scratch directory and CMS-code-written files. Pass an existing directory to the compute command (this directory will be parent) and tell it to not delete after the run: ``qcng.compute(..., local_options={"scratch_directory": "/existing/parent/dir", "scratch_messy": True})``.

#. sdfs
