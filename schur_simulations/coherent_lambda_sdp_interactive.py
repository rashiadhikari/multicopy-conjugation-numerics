#!/usr/bin/env python3
"""Interactive frontend for the single, shared split-basis SDP implementation.

With command-line arguments this script is an exact frontend to
``coherent_lambda_sdp.py``. With no arguments it prompts for a run and then
passes the same arguments to that script. No mathematical routines or solver
settings are duplicated here.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence


def _read_integer(prompt: str, minimum: int, default: int) -> int:
    while True:
        raw = input(f"{prompt} [{default}]: ").strip()
        try:
            value = int(raw) if raw else default
        except ValueError:
            print("Enter an integer.")
            continue
        if value >= minimum:
            return value
        print(f"Enter an integer greater than or equal to {minimum}.")


def _read_choice(prompt: str, choices: Sequence[str], default: str) -> str:
    while True:
        raw = input(f"{prompt} ({'/'.join(choices)}) [{default}]: ").strip()
        if not raw:
            return default
        for choice in choices:
            if raw.casefold() == choice.casefold():
                return choice
        print("Choose one of the displayed values.")


def _prompt_arguments() -> list[str]:
    import cvxpy as cp

    print("Coherent split-basis SDP: query-first IP:OF ordering")
    print("The common solver writes a self-contained JSON run record.")
    d = _read_integer("Local dimension d", minimum=2, default=2)
    k = _read_integer("Number of queries k", minimum=1, default=1)
    ell = _read_integer("Number of target copies ell", minimum=1, default=1)
    mode = _read_choice("Mode", ("all", "wrapped", "antisymmetric"), "all")

    installed = {name.upper() for name in cp.installed_solvers()}
    # These installed SDP backends have reproducible settings in solver_common.
    preference = ("CLARABEL", "SCS")
    solvers = [name for name in preference if name in installed]
    if not solvers:
        raise RuntimeError(
            "No supported semidefinite solver is installed. Install the "
            "package requirements (which include CLARABEL and SCS)."
        )
    solver = _read_choice("Installed SDP solver", solvers, solvers[0])
    default_output = str(Path("results") / f"d{d}_k{k}_ell{ell}_{mode}.json")
    output = input(f"Output JSON path [{default_output}]: ").strip() or default_output
    return [
        "--d", str(d), "--k", str(k), "--ell", str(ell),
        "--mode", mode, "--solver", solver, "--output", output,
    ]


def main(argv: Sequence[str] | None = None) -> int:
    from coherent_lambda_sdp import main as solver_main

    args = list(sys.argv[1:] if argv is None else argv)
    try:
        if not args:
            args = _prompt_arguments()
        result = solver_main(args)
        return 0 if result is None else int(result)
    except (EOFError, KeyboardInterrupt):
        print("\nRun cancelled.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
