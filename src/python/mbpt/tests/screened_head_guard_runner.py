"""
Out-of-process driver for the refusals of div_treatment "yukawa" (test_screened_head_guards.py).

CoQuí rejects invalid input through utils::check, which calls MPI_Abort instead of raising, so an expected rejection cannot
be observed from inside the pytest process. Each case is run here as its own process, in a scratch directory.

Usage:  mpirun -np 1 python screened_head_guard_runner.py <case> <scratch dir>
"""

from mpi4py import MPI  # noqa: F401 - MPI init required before coqui import

import os
import sys

import h5py
import numpy as np

import coqui
from coqui.mbpt.mbpt_driver import _run_mbpt, run_lr
from coqui.mean_field.tests.test_qe import construct_qe_mf


def run_case(case):
    mpi = coqui.MpiHandler()
    mf = construct_qe_mf(mpi, "qe_lih222" if case in ("cholesky", "cd_dir", "lr", "lr_mf_dft") else "qe_lih222_sym")
    gw = {"restart": False, "output": "ground_state", "niter": 1, "beta": 100, "iaft": {"prec": "medium", "basis": "dlr"},
          "div_treatment": "yukawa"}
    thc_params = {"storage": "incore", "thresh": 1e-4, "ecut": mf.ecutrho(), "chol_block_size": 1, "init": True}
    if case == "cholesky":
        chol = coqui.make_chol_coulomb(mf, {"tol": 1e-3, "storage": "outcore", "path": "./", "chol_block_size": 32})
        coqui.run_gw(gw, h_int=chol)
        return
    if case == "cd_dir":
        # LS-THC on stored Cholesky vectors: no G = 0 component of the interpolating vectors
        coqui.make_chol_coulomb(mf, {"tol": 1e-3, "storage": "outcore", "path": "./", "chol_block_size": 32})
        thc = coqui.make_thc_coulomb(mf, dict(thc_params, cd_dir="./", nIpts=mf.nbnd() * 10, thresh=1e-10))
        coqui.run_gw(gw, h_int=thc)
        return

    thc = coqui.make_thc_coulomb(mf, thc_params)
    if case == "two_dimensions":
        coqui.run_gw(dict(gw, div_treatment="yukawa_2d"), h_int=thc)
    elif case == "metal_suffix":
        coqui.run_gw(dict(gw, div_treatment="yukawa_metal"), h_int=thc)
    elif case == "bare_hf":
        coqui.run_gw(dict(gw, hf_div_treatment="ignore_g0"), h_int=thc)
    elif case == "bare_downfold":
        coqui.downfold_2e(thc, {"prefix": "ground_state", "screen_type": "rpa", "wannier_file": "none.h5",
                                "greens_func_source": "mf", "div_treatment": "yukawa", "bare_div_treatment": "ignore_g0"})
    elif case == "gf2":
        _run_mbpt("gf2", gw, thc)
    elif case in ("lr", "lr_mf_dft"):
        # linear response: on a ground state with "yukawa", and with W0 from the DFT G0 and "yukawa" asked for
        coqui.run_gw(dict(gw, div_treatment="yukawa" if case == "lr" else "gygi"), h_int=thc)
        d = np.zeros((mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()), dtype=complex)
        d[:] = 0.01 * np.eye(mf.nbnd())
        p = {"prefix": "ground_state", "output": "response", "gw_mode": "full"}
        if case == "lr_mf_dft":
            p["div_treatment"] = "yukawa"
        h5py.File("response.mbpt.h5", "w").close()
        run_lr(p, thc, np.zeros(3), d, gw_mode="full", **({"unperturbed": "mf_dft"} if case == "lr_mf_dft" else {}))
    else:
        raise ValueError(f"unknown case {case}")


if __name__ == "__main__":
    os.chdir(sys.argv[2])
    run_case(sys.argv[1])
    print("GUARD_NOT_TRIGGERED")
