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
G_loc(iw) of the correlated shell on a k mesh that is denser than that of the GW calculation, for the Weiss field of
GW+EDMFT (edmft.weiss_kp_grid). The hybridization at low temperature needs a finer mesh than GW can have, while

    h_eff(k, iw) = iw + mu - [P(k) G(k, iw) P(k)^dagger]^-1,

a matrix of the shell that holds the bands, the lattice self-energy and the hybridization with all other bands, is smooth
in k. It is interpolated from the mesh of the GW calculation to the dense one. coqui.downfold_local_gf_w returns only the
k sum of P G P^dagger, so the projection per k is made here from the checkpoint.
"""

import h5py
import numpy as np
from mpi4py import MPI
from scipy.optimize import brentq

from coqui import app_log
from coqui.dmft.weiss import Hartree_eV


def _at_all_nodes(X_pos, wn):
    """X [w][..][a][b] on the positive fermionic nodes to all nodes wn (units of pi/beta): X(-iw) = X(iw)^dagger."""
    positive = np.flatnonzero(wn > 0)
    X = np.zeros((len(wn),) + X_pos.shape[1:], dtype=complex)
    X[positive] = X_pos
    mirrored = [int(np.flatnonzero(wn[positive] == -n)[0]) for n in wn[wn < 0]]
    X[wn < 0] = np.swapaxes(X_pos[mirrored], -2, -1).conj()
    return X


def lattice_h_eff(checkpoint, group, projector_info, iaft, comm=MPI.COMM_WORLD):
    """
    h_eff(k, iw) of the shell on the mesh of the GW calculation, from the lattice Green's function of checkpoint/group (F,
    Sigma(tau) and mu of an scf or embed iteration), for dense_local_gf. The Dyson equation is solved at the irreducible
    points and projected at all points with the projectors of projector_info (those of downfold_local_gf). Collective.

    Returns (h_eff [w][s][k][a][b] on the positive fermionic nodes, k points [k][3] in crystal coordinates, the mesh
    (N1, N2, N3), mu, the reciprocal vectors [3][3] (rows; zero for a direction with N_i = 1)).
    """
    wn = np.asarray(iaft.wn_mesh('f'))
    positive = np.flatnonzero(wn > 0)
    iw = 1j * np.pi / iaft.beta * wn[positive]
    windows = np.asarray(projector_info["band_window"])[0] - [1, 0]
    P = np.asarray(projector_info["proj_mat"])[:, :, 0]                              # [k][s][a][band]
    nspin, nbnd = P.shape[1], P.shape[2]
    with h5py.File(checkpoint, "r", locking=False) as f:
        system, g = f["system"], f[group]
        kpoints, kp_to_ibz, time_reversed, kp_grid = (system[x][()] for x in
                                                      ("kpoints_crys", "kp_to_ibz", "k_trev", "kp_grid"))
        if not np.allclose((np.asarray(projector_info["kpts_w90"]) - kpoints + 0.5) % 1, 0.5, atol=1e-6):
            raise ValueError("weiss_kp_grid: the k points of the projectors are not those of the checkpoint")
        points = kpoints * kp_grid
        if np.max(np.abs(points - np.round(points))) > 1e-4:
            raise ValueError("weiss_kp_grid needs a Gamma-centered k mesh of the GW calculation")
        # k_cartesian = k_crystal B, for the lattice vectors of the interpolation
        active = np.flatnonzero(kp_grid > 1)
        recv = np.zeros((3, 3))
        recv[active] = np.linalg.lstsq(kpoints[:, active], system["kpoints"][()], rcond=None)[0]
        if not np.allclose(kpoints[:, active] @ recv[active], system["kpoints"][()], rtol=0, atol=1e-6):
            raise ValueError("weiss_kp_grid: the crystal and cartesian k points of the checkpoint do not match")
        mu = g["mu"][()]
        # bands of each k point; the slots above them are zero (keep_multiplets), and nbnd_k is written only then
        nbnd_k = system["nbnd_k"][()] if "nbnd_k" in system else np.full(len(kpoints), system["S_skij"].shape[2])
        # 1. P(k) [(iw + mu) S - H0 - F - Sigma(iw)]^-1 P(k)^dagger, the band matrices of the irreducible point of k
        #    (transposed at time-reversed k)
        G = np.zeros((len(iw), nspin, len(kpoints), nbnd, nbnd), dtype=complex)
        for j in range(comm.rank, kp_to_ibz.max() + 1, comm.size):
            for s in range(nspin):
                m = nbnd_k[j]
                S, H0, F = (x[s, j, :m, :m] @ [1, 1j] for x in (system["S_skij"], system["H0_skij"], g["F_skij"]))
                sigma = iaft.tau_to_w(g["Sigma_tskij"][:, s, j, :m, :m] @ [1, 1j], stats="f")[positive]
                G_bands = np.linalg.inv((iw + mu)[:, None, None] * S - H0 - F - sigma)
                for k in np.flatnonzero(kp_to_ibz == j):
                    bands = slice(*windows[k])
                    X = G_bands[:, bands, bands]
                    G[:, s, k] = P[k, s] @ (np.swapaxes(X, -2, -1) if time_reversed[k] else X) @ P[k, s].conj().T
    comm.Allreduce(MPI.IN_PLACE, G)
    # 2. h_eff = iw + mu - G^-1
    h_eff = (iw + mu)[:, None, None, None, None] * np.eye(nbnd) - np.linalg.inv(G)
    return h_eff, kpoints, tuple(int(n) for n in kp_grid), mu, recv


def wigner_seitz_vectors(recv, kp_grid):
    """
    The lattice vectors of the Wigner-Seitz cell of the supercell (N1 a1, N2 a2, N3 a3) of the mesh kp_grid: for each of
    the N1 N2 N3 classes of R modulo the supercell, its images of smallest length, each with the weight 1/(number of
    them). Used by interpolate_kmesh; the set has the point group of the lattice. recv [3][3] holds the reciprocal vectors
    b_i as rows; only the lengths |R| relative to each other enter. Directions with N_i = 1 have R_i = 0 only.

    Returns (R [n][3] in units of a_i, weights [n]).
    """
    N = np.array(kp_grid)
    active = np.flatnonzero(N > 1)
    if not len(active):
        return np.zeros((1, 3), dtype=int), np.ones(1)
    B = np.asarray(recv)[active]
    # 1. |R|^2 = R M R^T with M_ij = a_i . a_j proportional to (B B^T)^-1
    M = np.linalg.inv(B @ B.T)
    # 2. the images r + n N of each class r
    classes = np.indices(N[active]).reshape(len(active), -1).T
    shifts = (np.indices((7,) * len(active)).reshape(len(active), -1).T - 3) * N[active]
    images = classes[:, None, :] + shifts[None, :, :]
    length = np.einsum('cni,ij,cnj->cn', images, M, images)
    nearest = length <= length.min(axis=1, keepdims=True) * (1 + 1e-6) + 1e-12
    R = np.zeros((int(nearest.sum()), 3), dtype=int)
    R[:, active] = images[nearest]
    weights = np.repeat(1.0 / nearest.sum(axis=1), nearest.sum(axis=1))
    return R, weights


def interpolate_kmesh(h_k, kpoints, kp_grid, dense_grid, recv, comm=MPI.COMM_WORLD):
    """
    h_k [..][k][a][b] on the Gamma-centered mesh kp_grid to the points of this rank of the mesh dense_grid, by Fourier
    interpolation with the lattice vectors R of the Wigner-Seitz cell of the mesh and their weights w_R
    (wigner_seitz_vectors of the reciprocal vectors recv):

        h(k') = sum_R w_R e^{2 pi i k' R} h(R),   h(R) = 1/N sum_k e^{-2 pi i k R} h(k).

    Returns [k'][..][a][b], k' the points comm.rank, comm.rank + comm.size, ... of the dense mesh in C order.
    """
    N = tuple(kp_grid)
    lead, nbnd = h_k.shape[:-3], h_k.shape[-1]
    points = np.round(np.asarray(kpoints) * N).astype(int) % N
    if len(np.unique(points, axis=0)) != np.prod(N) or h_k.shape[-3] != np.prod(N):
        raise ValueError("interpolate_kmesh: kpoints are not all points of the mesh kp_grid")
    flat = np.moveaxis(h_k, -3, 0).reshape(len(points), int(np.prod(lead)) * nbnd**2)
    R, weights = wigner_seitz_vectors(recv, N)
    mine = np.arange(comm.rank, int(np.prod(dense_grid)), comm.size)
    dense = np.stack(np.unravel_index(mine, dense_grid), axis=1) / dense_grid
    coarse = weights[:, None] * np.exp(-2j * np.pi * R @ (points / N).T)                      # [R][k]
    h_dense = np.zeros((len(mine), flat.shape[1]), dtype=complex)
    for block in range(0, len(mine), 1024):
        # T(k', k) = 1/N sum_R w_R cos(2 pi (k' - k) R), real since the set of R is that of -R
        T = (np.exp(2j * np.pi * dense[block:block + 1024] @ R.T) @ coarse).real / len(points)
        h_dense[block:block + 1024] = T @ flat
    return h_dense.reshape((len(mine),) + lead + (nbnd, nbnd))


def dense_local_gf(h_eff, kpoints, kp_grid, dense_grid, mu, iaft, recv, comm=MPI.COMM_WORLD):
    """
    G_loc(iw) = 1/N' sum_k' [iw + mu + dmu - h_eff(k', iw)]^-1 on the mesh dense_grid, from h_eff [w][s][k][a][b] of
    lattice_h_eff (with its kpoints, kp_grid, mu and recv). No N'_i may be smaller than N_i. The shift dmu keeps the
    density of the shell that of the mesh of the GW calculation, for which the lattice has the right number of electrons
    in all bands. Since the mean of h_eff over k' is that over k, the static local one-body term of this G_loc is
    Hloc - dmu. As downfold_local_gf_w with its force_real, G_loc is averaged with its transpose in the orbitals, G(tau)
    being real for real Wannier functions. Collective.

    Returns (G_loc [w][s][a][b] on all fermionic nodes, dmu).
    """
    wn = np.asarray(iaft.wn_mesh('f'))
    iw = 1j * np.pi / iaft.beta * wn[wn > 0]
    one = np.eye(h_eff.shape[-1])
    if any(M < N for M, N in zip(dense_grid, kp_grid)):
        raise ValueError(f"weiss_kp_grid = {tuple(dense_grid)} has fewer points than the k mesh of the GW calculation, "
                         f"{tuple(kp_grid)}")
    h_dense = interpolate_kmesh(h_eff, kpoints, kp_grid, dense_grid, recv, comm)

    def force_real(G):
        return 0.5 * (G + np.swapaxes(G, -2, -1))

    def local_gf(shift):
        level = (iw + mu + shift)[:, None, None, None] * one
        total = np.zeros(h_eff.shape[:2] + h_eff.shape[-2:], dtype=complex)
        for h in h_dense:
            total += np.linalg.inv(level - h)
        return force_real(comm.allreduce(total) / np.prod(dense_grid))

    def density(G_pos):
        G_t = iaft.w_to_tau(_at_all_nodes(G_pos, wn), stats="f")
        G_beta = iaft.tau_interpolate(G_t, np.array([iaft.beta]), stats="f")[0]
        return comm.bcast(-np.trace(G_beta, axis1=-2, axis2=-1).real.sum())

    G_coarse = force_real(np.linalg.inv((iw + mu)[:, None, None, None, None] * one - h_eff).mean(axis=2))
    target = density(G_coarse)
    bound = 0.01
    while (density(local_gf(-bound)) - target) * (density(local_gf(bound)) - target) > 0:
        bound *= 2
        if bound > 1.0:
            raise RuntimeError("weiss_kp_grid: no shift of mu within 1 Ha gives the density of the GW mesh")
    shift = brentq(lambda x: density(local_gf(x)) - target, -bound, bound, xtol=1e-14)
    G_pos = local_gf(shift)
    first = np.argmin(iw.imag)
    app_log(1, f"G_loc of the Weiss field on {'x'.join(map(str, dense_grid))} k points: dmu = {shift * Hartree_eV:.4f} eV, "
               f"1/G_loc(iw_0) of orbital 0 = {Hartree_eV / G_coarse[first, 0, 0, 0]:.4f} -> "
               f"{Hartree_eV / G_pos[first, 0, 0, 0]:.4f} eV\n")
    return _at_all_nodes(G_pos, wn), shift
