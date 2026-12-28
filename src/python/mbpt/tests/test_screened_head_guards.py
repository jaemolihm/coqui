"""
Inputs that div_treatment "yukawa" refuses. Each case runs screened_head_guard_runner.py as a process of its own (the
refusal calls MPI_Abort); the test checks that the run stops with the message of the guard meant.
"""

from mpi4py import MPI

import os
import subprocess
import sys

import pytest

# case -> part of the message of its guard
GUARD_CASES = {
    "two_dimensions": "'yukawa' takes the suffixes",
    "metal_suffix": "'yukawa' takes the suffixes",
    "bare_hf": "needs hf_div_treatment",
    "bare_downfold": "needs bare_div_treatment",
    "gf2": "the GF2 solver has no q = 0 term",
    "cholesky": "needs a THC ERI",
    "cd_dir": "needs the G = 0 component",
    "lr": "is not implemented for linear response",
    "lr_mf_dft": "is not implemented for linear response",
}


@pytest.mark.parametrize("case", sorted(GUARD_CASES))
def test_yukawa_refusals(case, tmp_path):
    comm = MPI.COMM_WORLD
    payload = None
    if comm.Get_rank() == 0:
        runner = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screened_head_guard_runner.py")
        # without the launcher's MPI environment the child is a job of its own
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_", "PMI_"))}
        try:
            proc = subprocess.run(["mpirun", "--bind-to", "none", "-np", "1", sys.executable, runner, case, str(tmp_path)],
                                  env=env, capture_output=True, text=True, timeout=600)
            out = proc.stdout + proc.stderr
            if proc.returncode == 0 or "GUARD_NOT_TRIGGERED" in out:
                payload = f"'{case}' was accepted:\n{out[-2000:]}"
            elif GUARD_CASES[case] not in out:
                payload = f"'{case}' stopped, but not by the guard '{GUARD_CASES[case]}':\n{out[-3000:]}"
        except Exception as exc:                                  # noqa: BLE001
            payload = f"'{case}' runner raised {type(exc).__name__}: {exc}"
    payload = comm.bcast(payload, root=0)
    assert payload is None, payload
