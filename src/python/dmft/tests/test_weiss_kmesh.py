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
G_loc(iw) of the Weiss field on a k mesh denser than that of the GW calculation (edmft.weiss_kp_grid), on a
tight-binding model of three orbitals with hoppings to neighbours, for which the Fourier interpolation is exact.
"""

import os

import h5py
import numpy as np
import pytest
from mpi4py import MPI

from coqui.utils.imag_axes_ft import IAFT
import coqui
from coqui.utils.tests.test_coqui_env import mpi
from coqui.mean_field.tests.test_qe import utest_filename
from coqui.dmft.weiss_kmesh import dense_local_gf, interpolate_kmesh, lattice_h_eff, wigner_seitz_vectors

# reciprocal vectors of the model
CUBIC = np.eye(3)
COARSE, DENSE = (4, 4, 3), (8, 6, 5)
MU = 0.1


def mesh(grid):
    """The points [k][3] of a Gamma-centered mesh in crystal coordinates."""
    return np.stack(np.meshgrid(*[np.arange(n) / n for n in grid], indexing='ij'), axis=-1).reshape(-1, 3)


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.fixture(scope="module")
def model():
    """
    h_eff(k, iw) = h_0(k) + h_1(k) / (iw - 1) [w][s][k][a][b] with hoppings R_x in {-1, 0, 1}, as a function of the
    k points, and the positive fermionic frequencies.
    """
    pytest.importorskip("coqui._lib.iaft_module")
    iaft = IAFT(beta=10.0, wmax=10.0, prec="medium", basis="dlr", verbose=False)
    wn = np.asarray(iaft.wn_mesh('f'))
    iw = 1j * np.pi / iaft.beta * wn[wn > 0]
    rng = np.random.default_rng(7)
    R = [np.array(r) for r in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 1))]
    hoppings = 0.1 * (rng.standard_normal((2, 2, len(R), 3, 3)) + 1j * rng.standard_normal((2, 2, len(R), 3, 3)))
    hoppings[..., 0, :, :] += np.diag([-0.3, 0.0, 0.4])

    def h_eff(kpoints):
        phases = np.exp(2j * np.pi * kpoints @ np.array(R).T)                        # [k][R]
        h = np.einsum('kR,psRab->pskab', phases, hoppings)
        h = h + np.swapaxes(h, -2, -1).conj()                                        # [part][s][k][a][b], Hermitian
        return h[0] + 0.3 * h[1] / (iw - 1)[:, None, None, None, None]

    return dict(iaft=iaft, iw=iw, h_eff=h_eff)


def test_interpolation_is_exact_for_short_range_hoppings(model):
    # points of the coarse mesh in an arbitrary order; h_eff on the dense mesh and its mean over k
    kpoints = mesh(COARSE)[np.random.default_rng(1).permutation(np.prod(COARSE))]
    h = model["h_eff"](kpoints)
    dense = interpolate_kmesh(h, kpoints, COARSE, DENSE, CUBIC, MPI.COMM_SELF)
    expected = model["h_eff"](mesh(DENSE))
    assert rel(np.moveaxis(dense, 0, 2), expected) < 1e-12
    assert rel(dense.mean(axis=0), h.mean(axis=2)) < 1e-12
    with pytest.raises(ValueError, match="all points"):
        interpolate_kmesh(h, kpoints, (4, 4, 4), DENSE, CUBIC, MPI.COMM_SELF)


def density(iaft, G_iw):
    """Electrons of G_iw [w][s][a][b] on all fermionic nodes, summed over s."""
    G_t = iaft.w_to_tau(G_iw, stats='f')
    return -np.trace(iaft.tau_interpolate(G_t, np.array([iaft.beta]), stats='f')[0], axis1=-2, axis2=-1).real.sum()


@pytest.mark.parametrize("dense_grid", [COARSE, DENSE])
def test_dense_local_gf(model, dense_grid):
    # G_loc is the direct sum over the dense mesh at a shifted mu that keeps the density of the coarse mesh
    iaft, iw = model["iaft"], model["iw"]
    kpoints = mesh(COARSE)
    h = model["h_eff"](kpoints)
    G, shift = dense_local_gf(h, kpoints, COARSE, dense_grid, MU, iaft, CUBIC, MPI.COMM_WORLD)

    def direct(grid, mu):
        G_k = np.linalg.inv((iw + mu)[:, None, None, None, None] * np.eye(3) - model["h_eff"](mesh(grid)))
        G = G_k.mean(axis=2)
        # real G(tau), as for real Wannier functions
        return 0.5 * (G + np.swapaxes(G, -2, -1))

    wn = np.asarray(iaft.wn_mesh('f'))
    assert rel(G[wn > 0], direct(dense_grid, MU + shift)) < 1e-12
    n_min = wn[wn > 0][0]
    assert rel(G[wn == -n_min][0], np.swapaxes(G[wn == n_min][0], -2, -1).conj()) < 1e-14

    G_coarse = np.zeros_like(G)
    G_coarse[wn > 0] = direct(COARSE, MU)
    G_coarse[wn < 0] = np.swapaxes(G_coarse[wn > 0][::-1], -2, -1).conj()
    assert abs(density(iaft, G) - density(iaft, G_coarse)) < 1e-10
    if dense_grid == COARSE:
        assert abs(shift) < 1e-10 and rel(G, G_coarse) < 1e-12
    else:
        assert rel(G, G_coarse) > 1e-3


def test_dense_mesh_has_no_fewer_points(model):
    kpoints = mesh(COARSE)
    with pytest.raises(ValueError, match="fewer points"):
        dense_local_gf(model["h_eff"](kpoints), kpoints, COARSE, (8, 6, 2), MU, model["iaft"], CUBIC, MPI.COMM_WORLD)


def test_interpolation_keeps_the_point_group_of_an_fcc_lattice():
    # h(k) = sum_R exp(-3 |R|) cos(2 pi k R) with all vectors R of an fcc lattice: hoppings beyond the mesh, so that the
    # interpolation is not exact, and h(M k) = h(k) under the rotation by 90 degrees about z, which mixes the three axes
    A = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]) / 2
    recv = 2 * np.pi * np.linalg.inv(A).T
    C4 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    M = np.rint(A @ C4.T @ np.linalg.inv(A)).astype(int)
    R = np.indices((17, 17, 17)).reshape(3, -1).T - 8
    # a sphere of hoppings, which the rotation keeps
    R = R[np.linalg.norm(R @ A, axis=1) < 4]
    hopping = np.exp(-3 * np.linalg.norm(R @ A, axis=1))
    coarse, dense = (6, 6, 6), (9, 9, 9)
    h = (np.cos(2 * np.pi * mesh(coarse) @ R.T) @ hopping)[:, None, None].astype(complex)
    h_dense = interpolate_kmesh(h, mesh(coarse), coarse, dense, recv, MPI.COMM_SELF)[:, 0, 0]
    rotated = np.ravel_multi_index((np.rint(mesh(dense) @ M.T * 9).astype(int) % 9).T, dense)
    assert rel(h_dense[rotated], h_dense) < 1e-12
    # the vectors of the mesh: one weight for each of the 216 classes, the set of which the rotation keeps
    vectors, weights = wigner_seitz_vectors(recv, coarse)
    assert abs(weights.sum() - 216) < 1e-10
    assert {tuple(v) for v in vectors @ M} == {tuple(v) for v in vectors}


def test_time_reversed_k_points(mpi):
    # LiH 2x2x3 with time reversal pairs: G_loc of the shell from h_eff on the GW mesh is that of downfold_local_gf_w
    pytest.importorskip("coqui._lib.iaft_module")
    outdir, prefix = utest_filename("qe_lih223_inv")
    mf = coqui.make_mf(mpi, {"prefix": prefix, "outdir": outdir, "filetype": "h5"}, "qe")
    thc = coqui.make_thc_coulomb(mf, {"storage": "incore", "thresh": 1e-3, "ecut": mf.ecutwfc(), "init": True,
                                      "thc_symmetry": True})
    coqui.run_gw({"restart": False, "output": "./weiss_trev", "niter": 1, "beta": 100, "iaft": {"prec": "medium"},
                  "iter_alg": {"alg": "damping", "mixing": 1.0}, "thc_symmetry": True}, h_int=thc)
    mpi.barrier()
    with h5py.File("weiss_trev.mbpt.h5", "r") as f:
        kpoints, time_reversed = f["system/kpoints_crys"][()], f["system/k_trev"][()]
    assert np.sum(time_reversed) > 0
    # complex projectors on three of the six lowest bands, different at every k
    rng = np.random.default_rng(3)
    P = np.array([np.linalg.qr(rng.standard_normal((6, 3)) + 1j * rng.standard_normal((6, 3)))[0].conj().T
                  for _ in kpoints])
    proj_info = {"proj_mat": P[:, None, None], "band_window": np.tile([1, 6], (1, len(kpoints), 1)), "kpts_w90": kpoints}
    iaft = IAFT.from_coqui_chkpt("weiss_trev.mbpt.h5", verbose=False)
    gloc = {"outdir": "./", "prefix": "weiss_trev", "greens_func_source": "scf", "greens_func_iteration": 1}
    expected = coqui.downfold_local_gf_w(mf, gloc, projector_info=proj_info)
    h_eff, kpoints, kp_grid, mu, recv = lattice_h_eff("weiss_trev.mbpt.h5", "scf/iter1", proj_info, iaft)
    G, shift = dense_local_gf(h_eff, kpoints, kp_grid, kp_grid, mu, iaft, recv)
    assert rel(G, expected) < 1e-10 and abs(shift) < 1e-8
    mpi.barrier()
    if mpi.root():
        os.remove("weiss_trev.mbpt.h5")
