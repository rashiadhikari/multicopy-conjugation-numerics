# Numerical benchmarks for multi-copy unitary complex conjugation

This repository contains the numerical reproducibility materials for
*Optimal quantum circuits for multi-copy unitary complex conjugation*, by
Rashi Adhikari, Marco Túlio Quintino, and Michał Studziński.

The bundle covers the paper's numerical benchmark and solver-gap tables.
It includes the coherent and wrapped-sector SDPs, the full covariant primal
and physical dual, selected solver records, and verification scripts. No
manuscript source or LaTeX installation is needed.

## Verify a fresh download

After unpacking the ZIP, enter the directory containing this README. On macOS
or Linux, use the following commands. You can check the byte integrity, the
displayed decimals, and the archived source and solver hashes with only Python
3.12 and the system checksum utility:

```bash
shasum -a 256 -c SHA256SUMS.txt
python3.12 table1_verification/audit_table1_provenance.py
python3.12 table1_verification/rerun_selected.py --list
```

The audit should report 31 numerical entries and nine unreported cells across
ten parameter tuples. The bundled `reports/manuscript_table.csv` transcribes
the paper's numerical benchmark table. To check a manuscript revision instead,
pass `--manuscript /path/to/manuscript.tex` to the audit command. The LaTeX file
must contain the table labelled `tab:all_numerical_formulations`.

## Install the numerical dependencies and run the checks

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r schur_simulations/requirements.txt
python -m pytest -q schur_simulations/tests
python table1_verification/check_formula_maps.py --output runs/formula_maps.json
python table1_verification/check_saved_feasibility.py --output runs/saved_feasibility.json
```

The independent feasibility checker recomputes the constraints and objectives
for the 21 selected coherent, full-primal and full-dual records. The ten
wrapped-sector entries are checked for provenance and agreement with the
printed decimals by the first audit; they are not part of this feasibility
check. A blank table entry represents no accepted numerical result, not
infeasibility. Floating-point checks are not exact optimality certificates.

## Rerun a benchmark

```bash
python table1_verification/rerun_selected.py --case d4_k2_ell2 --output-dir runs/benchmark-422
python table1_verification/check_saved_feasibility.py runs/benchmark-422/fresh_runs/*.json --output runs/benchmark-422/feasibility.json
```

The selected coherent, full-primal and full-dual runs for this case should
round to 0.16118 and meet their recorded acceptance tolerances. The runner uses
each selected record's exact solver options. Fresh outputs and logs go under
`runs/`, never into the bundled archives. The same command without `--case`
replays all 21 selected solves; some original solves took several minutes and
may require substantial memory. To rerun a wrapped-sector instance or choose
different solver options, see
`python schur_simulations/run_simulations.py --help`.
The replay runner always enforces a time limit; it also checks resident memory
where the system permits `ps`, and warns if that check is unavailable.

## Where to find the evidence

- [Model and conventions](schur_simulations/NUMERICAL_FORMULATION.md)
  explain the query-first IP:OF basis and physical trace maps.
- [Accepted-results ledger](reports/accepted_results.json) records the
  selected archives, full-precision objectives, solver options and gap
  diagnostics. The recorded environment is in
  [environment_freeze.txt](reports/environment_freeze.txt).
- [Historical replay index](table1_verification/verified_table.csv)
  and the companion `fresh_runs/` contain the October 2026 replay evidence,
  separate from any runs made with this release.
- [Release provenance](reports/release_provenance.json) records the original
  ZIP hash, the original hashes of records whose private path metadata was
  removed, and the checksums before and after the folder rename.
  Some archive files have updated path metadata; their numerical contents and
  the production Python files are unchanged. Historical driver and runner
  hashes identify the scripts used at the time of the runs. `SHA256SUMS.txt`
  checks the files as shipped in this release.

When using this material, cite the paper and the specific tagged software
release you used.
