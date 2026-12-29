"""
==========================================================================
CoQuí: Correlated Quantum ínterface

Copyright (c) 2022-2026 Simons Foundation & The CoQuí developer team

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==========================================================================
"""
"""
A splitting of levels that are degenerate by symmetry, on the symmetry path (thc_symmetry) with div_treatment "yukawa".
The self-energy of that path sees G projected onto the little group of k, the exchange sees G as it is: the head of the
exchange, which amplifies a splitting by madelung() times the static susceptibility of the pair, has to be cancelled by
the head of the self-energy acting on G as it is.
"""

import os
import shutil

import h5py
from mpi4py import MPI
import numpy as np
import pytest

import coqui
from coqui.utils.imag_axes_ft import IAFT
from coqui.utils.tests.test_coqui_env import mpi
from coqui.mean_field.tests.test_qe import utest_filename

PREFIX = "splitting"
# inverse temperature (1/Ha) at which the bare exchange head amplifies the splitting of a pair near E_F more than once
BETA = 300.0


def complex_(x):
    return x[..., 0] + 1j * x[..., 1]


def read_last(folder):
    """F, Sigma(i nu_0) and the levels' data of the last iteration of the checkpoint in folder."""
    path = f"{folder}/{PREFIX}.mbpt.h5"
    iaft = IAFT.from_coqui_chkpt(path, verbose=False)
    with h5py.File(path, "r") as f:
        it = f["scf/final_iter"][()]
        group = f[f"scf/iter{it}"]
        F = complex_(group["F_skij"][()])
        Sigma_w = iaft.tau_to_w(complex_(group["Sigma_tskij"][()]), stats='f')
        Sigma0 = Sigma_w[list(iaft.wn_mesh('f')).index(1)]
        H0, mu = complex_(f["system/H0_skij"][()]), group["mu"][()]
    return F, Sigma0, H0, mu, it


def closest_degenerate_level(F, Sigma0, H0, mu):
    """
    (distance to mu, level - mu, s, k, eigenvectors (band, degeneracy)) of the degenerate level of
    H0 + F + Re Sigma(i nu_0) closest to mu.
    """
    best = None
    for s in range(F.shape[0]):
        for k in range(F.shape[1]):
            h = H0[s, k] + F[s, k] + 0.5 * (Sigma0[s, k] + Sigma0[s, k].conj().T)
            e, v = np.linalg.eigh(0.5 * (h + h.conj().T))
            n = 0
            while n < len(e):
                m = n + 1
                while m < len(e) and e[m] - e[n] < 1e-5:
                    m += 1
                if m - n > 1 and (best is None or abs(e[n] - mu) < best[0]):
                    best = (abs(e[n] - mu), e[n] - mu, s, k, v[:, n:m])
                n = m
    return best


def gains(mpi, thc, div_treatment, delta=1e-4):
    """
    One scGW iteration from a symmetric state and from the same state with a splitting delta (Ha) of F put on the
    degenerate level closest to mu, moved to mu. Returns the splitting of F, and of F + Re Sigma(i nu_0), of the response, both
    over delta.
    """
    common = {"beta": BETA, "iaft": {"prec": "high"}, "div_treatment": div_treatment, "hf_div_treatment": "gygi",
              "thc_symmetry": True, "iter_alg": {"alg": "damping", "mixing": 1.0}, "niter": 1}
    folders = [os.path.abspath(f"{PREFIX}_{div_treatment}_{x}") for x in ("start", "symmetric", "split")]
    if mpi.root():
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folders[0])
    mpi.barrier()
    coqui.run_gw({**common, "restart": False, "output": f"{folders[0]}/{PREFIX}"}, h_int=thc)
    mpi.barrier()
    pair = None
    if mpi.root():
        F, Sigma0, H0, mu, it = read_last(folders[0])
        distance, level, s, k, Q = closest_degenerate_level(F, Sigma0, H0, mu)
        P = Q[:, :2]
        pair = (s, k, P, distance)
        for folder in folders[1:]:
            shutil.copytree(folders[0], folder)
        # both states: the degenerate level moved to mu, where the susceptibility of its pair is largest (the level stays
        # degenerate); the second state has the splitting delta on two of its vectors besides
        shift = -level * Q @ Q.conj().T
        for folder, d in zip(folders[1:], (shift, shift + P @ np.diag([0.5, -0.5]) @ P.conj().T * delta)):
            with h5py.File(f"{folder}/{PREFIX}.mbpt.h5", "a") as f:
                f[f"scf/iter{it}/F_skij"][s, k] += np.stack([d.real, d.imag], -1)
    pair = MPI.COMM_WORLD.bcast(pair, root=0)
    s, k, P, distance = pair
    for folder in folders[1:]:
        coqui.run_gw({**common, "restart": True, "output": f"{folder}/{PREFIX}"}, h_int=thc)
        mpi.barrier()
    result = None
    if mpi.root():
        (F1, S1, *_), (F2, S2, *_) = read_last(folders[1]), read_last(folders[2])
        def split(x):
            y = P.conj().T @ x[s, k] @ P
            return (y[0, 0] - y[1, 1]).real / delta
        result = (split(F2 - F1), split(F2 + S2 - F1 - S1), k, distance)
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)
    return MPI.COMM_WORLD.bcast(result, root=0)


def test_splitting_is_not_amplified_by_the_head(mpi):
    outdir, prefix = utest_filename("qe_svo222_sym")
    # 38 bands, the most of the 40 that split no multiplet
    mf = coqui.make_mf(mpi, {"prefix": prefix, "outdir": outdir, "filetype": "h5", "nbnd": 38}, "qe")
    thc = coqui.make_thc_coulomb(mf, {"storage": "incore", "thresh": 1e-4, "ecut": mf.ecutwfc() * 1.5, "init": True,
                                      "thc_symmetry": True})
    g_F, g, k, distance = gains(mpi, thc, "yukawa")
    if mpi.root():
        print(f"yukawa: splitting of the degenerate level at k = {k}, {distance:.4f} Ha from mu before it is moved "
              f"there: response of F {g_F:+.3f}, of F + Sigma_c {g:+.3f} times the splitting")
    # the exchange head amplifies the splitting here: the self-energy has to take it back
    assert g_F > 1.5
    assert abs(g) < 0.3
