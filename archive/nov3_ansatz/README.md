# Exact Pauli description of Nov3

This archived derivation covers the earlier Nov3 circuit. The [root workflow](../../README.md) specifies Nov23 for new work.

Read **[ansatz_explained.pdf](ansatz_explained.pdf)** (six pages). It derives:

- The stored Z basis versus the globally Hadamard-rotated X basis, including layer order and initial state.
- The construction and normalization of J, K, and M and the resulting two-body XX cost gate in rotated coordinates.
- The bare SNAP generator: identity, single-Z, within-triplet ZZ, and within-triplet ZZZ terms, with exact coefficients and a proof.
- The complete state and energy objective, a worked example, and the distinction from an arbitrary diagonal SNAP.
- Numerical agreement with the repository implementation.

`verify_ansatz.py` independently builds dense Pauli operators, using scalar sums for the matrix templates and SciPy matrix exponentials for gates. It compares against the actual frozen CPU evolution and GPU module's host builders. It uses no GPU. Twelve circuit cases cover N=3,6, two seeds per size, and L=1,2,3; additional checks cover zero templates and all eight triplet basis states.

Run from the repository root:

```bash
.venv/bin/python archive/nov3_ansatz/verify_ansatz.py
.venv/bin/python archive/nov3_ansatz/build_pdf.py
```

Tests require the repository's NumPy, SciPy, and Numba environment. PDF generation additionally requires Matplotlib. On the authoring machine an existing Matplotlib installation was reused without changing the project environment:

```bash
PYTHONPATH=/tmp/qsk_observables_plot_deps .venv/bin/python archive/nov3_ansatz/build_pdf.py
```

The `/tmp` path is machine-specific; elsewhere install Matplotlib into your chosen environment and use the ordinary command. `verification_results.json` records measured errors, cases, tolerance, and hashes of the tested source files. Rerun verification before rebuilding the PDF after source changes. `build_pdf.py` contains the editable document source and creates two PNG layout previews.

Result: PASS. Largest measured absolute discrepancy was approximately 1.33e-14, below the 2e-11 test tolerance. This validates the operator identities on small systems against CPU evolution and GPU host construction; CUDA execution and optimizer performance are outside these tests.
