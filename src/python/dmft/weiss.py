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
Utility functions for EDMFT.
"""
from h5 import HDFArchive
import numpy as np
import itertools

import coqui.dmft as coqui_dmft
from coqui import app_log


Hartree_eV = 27.211386245988


def make_h5_sumk_format(mlwf_h5, orb_list=None):
    l, SO = 2, 0
    n_inequiv_shells = 1
    with HDFArchive(mlwf_h5, 'a') as ar:
        dft_inp = ar["dft_input"]

        # modify proj_mat and band_window
        if orb_list is not None:
            proj_mat = dft_inp["proj_mat"]
            dft_inp["proj_mat"] = proj_mat[:, :, :, orb_list]

            shell = dft_inp["corr_shells"]
            shell[0]["dim"] = len(orb_list)
            dft_inp["corr_shells"] = shell

            shell = dft_inp["shells"]
            shell[0]["dim"] = len(orb_list)
            dft_inp["shells"] = shell

        # dummy values that are unused but required by SumkDFT
        kpts_w90 = dft_inp['kpts']
        dft_inp["n_k"] = kpts_w90.shape[0]
        dft_inp["k_dep_projection"] = 0
        dft_inp["n_shells"] = n_inequiv_shells
        dft_inp["n_corr_shells"] = n_inequiv_shells
        dft_inp["n_inequiv_shells"] = n_inequiv_shells
        dft_inp["corr_to_inequiv"] = [0]
        dft_inp["inequiv_to_corr"] = [0]

        dft_inp["n_reps"] = [1 for i in range(n_inequiv_shells)]
        dft_inp["dim_reps"] = [0 for i in range(n_inequiv_shells)]

        ll = 2 * l + 1
        lmax = ll * (SO + 1)
        dft_inp["T"] = [np.zeros([lmax, lmax], dtype=complex) for i in range(n_inequiv_shells)]


def get_proj_info(modest_proj):
    return {'proj_mat': modest_proj.P_k[:,:,np.newaxis],
            'band_window': modest_proj.band_window[:1],
            'kpts_w90': modest_proj.kpts}


def set_n_iw(iaft):
    iw_idx_f = iaft.wn_mesh('fermion', phys_notation=True)
    iw_idx_b = iaft.wn_mesh('boson', phys_notation=True)
    max_idx = max(abs(iw_idx_f[0]), abs(iw_idx_f[-1]), abs(iw_idx_b[0]), abs(iw_idx_b[-1]))
    return int(max_idx + 1)


def chemistry_to_product_basis(A_abcd_chem):
    # C++ twin: methods::chemistry_to_product_basis (src/methods/embedding/dc_response.hpp)
    if A_abcd_chem.ndim < 4:
        raise ValueError("chemistry_to_product_basis: "
                         "A_abcd must have at least 4 dimensions (..., norb, norb, norb, norb).")
    n1, n2, n3, n4 = A_abcd_chem.shape[-4:]
    if not (n1 == n2 == n3 == n4):
        raise ValueError("The last four axes must have equal length (nbnd).")

    A_abcd_pb = np.swapaxes(A_abcd_chem, -3, -4)
    return A_abcd_pb


def product_basis_to_density_density(A_abcd):
    if A_abcd.ndim < 4:
        raise ValueError("A must have at least 4 dimensions.")
    n1, n2, n3, n4 = A_abcd.shape[-4:]
    if not (n1 == n2 == n3 == n4):
        raise ValueError("The last four axes must have equal length (nbnd).")

    lead_shape = A_abcd.shape[:-4]
    out_shape = lead_shape + (n1, n1)
    A_ab = np.zeros(out_shape, dtype=A_abcd.dtype)

    for a, b in itertools.product(range(n1), repeat=2):
        if lead_shape:  # with leading dims, e.g. (nw, norb, norb, norb, norb)
            A_ab[..., a, b] = A_abcd[..., a, a, b, b]
        else:           # no leading dims, just (norb, norb, norb, norb)
            A_ab[a, b] = A_abcd[a, a, b, b]

    return A_ab


def density_density_to_product_basis(A_ab):
    # C++ twin: methods::density_density_to_product_basis (src/methods/embedding/dc_response.hpp)
    if A_ab.ndim < 2:
        raise ValueError("A_ab must have at least 2 dimensions (..., norb, norb).")

    n1, n2 = A_ab.shape[-2:]
    if n1 != n2:
        raise ValueError("Last two dimensions of A_ab must be equal (norb, norb).")

    lead_shape = A_ab.shape[:-2]
    out_shape = lead_shape + (n1, n1, n1, n1)
    A_abcd = np.zeros(out_shape, dtype=A_ab.dtype)

    # Iterate over orbital indices
    for a, b in itertools.product(range(n1), repeat=2):
        if lead_shape:  # with leading dims, e.g. (nw, norb, norb)
            A_abcd[..., a, a, b, b] = A_ab[..., a, b]
        else:           # no leading dims, just (norb, norb)
            A_abcd[a, a, b, b] = A_ab[a, b]

    return A_abcd


def symmetric_pairs(n):
    """
    Orthonormal symmetric matrices Lambda[A][a][b] of n orbitals (tr Lambda_A Lambda_B = delta_AB), the n densities first:
    |a><a|, then (|a><b| + |b><a|)/sqrt(2) for a < b. Used by the mixing of Pi between all pairs, since U and W of the
    antisymmetric pairs vanish for real orbitals, so that Pi is invertible only in this space.
    """
    e = np.eye(n)
    densities = [np.outer(e[a], e[a]) for a in range(n)]
    pairs = [(np.outer(e[a], e[b]) + np.outer(e[b], e[a])) / np.sqrt(2) for a, b in itertools.combinations(range(n), 2)]
    return np.array(densities + pairs)


def symmetric_pair_part(X_abcd):
    """X [..][a][b][c][d] projected on the symmetric pairs in (ab) and in (cd)."""
    X = 0.5 * (X_abcd + np.swapaxes(X_abcd, -4, -3))
    return 0.5 * (X + np.swapaxes(X, -2, -1))


def replace_antisymmetric_pairs(Pi_imp, Pi_dc):
    """
    Pi_imp [w][a][b][c][d] with everything outside the symmetric pairs taken from Pi_dc: the impurity solver has nothing to
    say there (U = 0), so Pi_imp - Pi_dc of the antisymmetric pairs must not reach the lattice. Used for the solver results
    and after their mixing.
    """
    return symmetric_pair_part(Pi_imp) + Pi_dc - symmetric_pair_part(Pi_dc)


def screened_from_polarization(V, U_iw, Pi_iw):
    """
    W_imp - V and chi, each [w][a][b][c][d], of an impurity with interaction V + U_iw and polarizability Pi_iw, matrix
    products in the pairs [ab][cd]. Used for the results of the impurity solver of impurity_channels = "all", which
    returns Pi only. U is not inverted, so it may be singular.
    """
    shape, npair = U_iw.shape, V.shape[0]**2
    U = (V + U_iw).reshape(-1, npair, npair)
    Pi = Pi_iw.reshape(-1, npair, npair)
    # 1. chi = Pi (U Pi - 1)^-1
    chi = Pi @ np.linalg.inv(U @ Pi - np.eye(npair))
    # 2. W = U - U chi U
    W = U - U @ chi @ U
    return W.reshape(shape) - V, chi.reshape(shape)


def fill_pairs_with_bubble(Pi_dd, Gloc_t, iaft):
    """
    Pi [w][a][b][c][d] on the positive bosonic nodes: the bubble of the local Green's function Gloc_t [t][s][a][b] in all
    elements, with the density-density elements [aa][cc] replaced by Pi_dd [w][a][c] (by zero if Pi_dd is None).
    Used where the impurity has densities only: hund_coupling = "weiss", and the start of impurity_channels = "all" from
    impurity results with densities.
    """
    # 1. Pi_abcd(w) = F[-sum_s G_bd(tau) G_ca(-tau)]
    Pi = iaft.tau_to_w_phsym(eval_pi_rpa(Gloc_t, density_only=False), stats='b')
    # 2. Pi_aacc(w) = Pi_dd_ac(w)
    nbnd = Pi.shape[-1]
    is_dd = density_density_to_product_basis(np.ones((nbnd, nbnd))).astype(bool)
    Pi_dd = np.zeros((Pi.shape[0], nbnd, nbnd)) if Pi_dd is None else Pi_dd
    return np.where(is_dd, density_density_to_product_basis(Pi_dd), Pi)


def static_pair_interaction(V, U_iw):
    """
    V [a][b][c][d] with the elements between pairs, [ab][cd] with a != b and c != d, replaced by those of V + U_iw[0], the
    static Weiss field; U_iw [w][a][b][c][d] is U(iw) - V. hund_coupling = "weiss" uses it as the static interaction of
    the pairs (Hund's J) both in the density-density impurity solver and in the exchange of the double counting.
    """
    off_diagonal = ~np.eye(V.shape[0], dtype=bool)
    between_pairs = off_diagonal[:, :, None, None] & off_diagonal[None, None, :, :]
    return np.where(between_pairs, V + U_iw[0], V)


def _double_counting_interactions(V, W_t, U_iw, hund_coupling):
    """
    Static interaction of the exchange and dynamic interaction W(tau) - V of Sigma_dc, for solve_gw_dc and the initial
    double counting of init_weiss_fields_w. "bare": (V, W_t). "weiss", a functional of densities only for the dynamics:
    static_pair_interaction(V, U_iw), the static J of the solver, and the density-density elements of W_t.
    """
    if hund_coupling != "weiss":
        return V, W_t
    W_densities = density_density_to_product_basis(product_basis_to_density_density(W_t))
    return static_pair_interaction(V, U_iw), W_densities


def dynamic_4idx_u_to_dd_basis(u_wabcd_pb, nspin=2, screen_j=False):
    """
    :param u_wabcd_pb: bosonic Weiss field in the product basis
    :param nspin:
    :param screen_j:
    :return:
    """
    nw, nbnd = u_wabcd_pb.shape[:2]
    U  = np.zeros((nw,nbnd,nbnd), dtype=u_wabcd_pb.dtype)      # matrix for same spin
    Uprime = np.zeros((nw,nbnd,nbnd), dtype=u_wabcd_pb.dtype)  # matrix for opposite spin
    for m in range(nbnd):
        for mp in range(nbnd):
            U[:,m,mp]  = u_wabcd_pb[:,m,m,mp,mp] - u_wabcd_pb[:,m,mp,mp,m]
            Uprime[:,m,mp] = u_wabcd_pb[:,m,m,mp,mp]

    if not screen_j:
        # set same-spin U = opposite-spin U
        U[:] = Uprime[:]
    else:
        # fill diagonals of same-spin U
        for m in range(nbnd):
            U[:,m,m] = Uprime[:,m,m]

    U_s1s2 = np.empty((nw, nspin, nspin, nbnd, nbnd), dtype=u_wabcd_pb.dtype)
    U_s1s2[:,0,0], U_s1s2[:,1,1] = U, U
    U_s1s2[:,0,1], U_s1s2[:,1,0] = Uprime, Uprime

    return U_s1s2


def init_weiss_fields_w(*, iaft, local_gf, init_imp_results="dc", density_only=False, hund_coupling="bare"):
    """
    Weiss fields (g_weiss_w, u_weiss_w, h0, delta_w) of the initial impurity results: the DC (RPA polarizability,
    local GW self-energy and HF potential evaluated on local_gf) or zero impurity self-energies. hund_coupling = "weiss"
    (see solve_gw_dc) adds the bubble of the pairs to Pi_imp in both cases.
    """
    # checking inputs: Gloc_t for the double counting, Gloc_w for the Weiss field (compute_weiss_fields_w)
    missing = {"Gloc_t", "Gloc_w", "Hloc", "Wloc_t", "Vloc"} - local_gf.keys()
    if missing:
        raise ValueError(f"Missing keys in local_gf: {missing}")

    if init_imp_results not in {"dc", "zero"}:
        raise ValueError(f"init_imp_results must be 'dc' or 'zero', got {init_imp_results}")

    if init_imp_results == "dc":
        app_log(2, "Evaluate the impurity self-energies from the local GW and RPA double counting.")
        # the bubble of the pairs too without density_only, and for "weiss", whose solver does not have them
        all_elements = not density_only or hund_coupling == "weiss"
        pi_imp_w = iaft.tau_to_w_phsym(eval_pi_rpa(local_gf["Gloc_t"], density_only=not all_elements), stats='b')
        u_weiss_w = compute_weiss_boson_w(
            local_gf["Vloc"],
            iaft.tau_to_w_phsym(local_gf["Wloc_t"], stats='b'),
            density_density_to_product_basis(pi_imp_w) if pi_imp_w.ndim == 3 else pi_imp_w
        )
        V_dc, W_dc = _double_counting_interactions(local_gf["Vloc"], local_gf["Wloc_t"], u_weiss_w, hund_coupling)
        impurity_selfenergies = {
            "Vhf_imp": eval_hf_dc(
                -iaft.tau_interpolate(local_gf["Gloc_t"], iaft.beta, stats='f')[0],
                V_dc,
                u_weiss_w[0]+local_gf["Vloc"]
            ),
            "Sigma_imp_w": iaft.tau_to_w(eval_gw_dc_t(local_gf["Gloc_t"], W_dc), stats='f'),
            "Pi_imp_w": pi_imp_w,
        }
    else:
        app_log(2, "Evaluate the Weiss fields using zero impurity self-energies.")
        pi_imp_w = fill_pairs_with_bubble(None, local_gf["Gloc_t"], iaft) if hund_coupling == "weiss" else None
        impurity_selfenergies = {"Vhf_imp": None, "Sigma_imp_w": None, "Pi_imp_w": pi_imp_w}

    return compute_weiss_fields_w(
        iaft=iaft, local_gf=local_gf, impurity_selfenergies=impurity_selfenergies, density_only=density_only
    )


def compute_weiss_fields_w(*, iaft, local_gf, impurity_selfenergies, density_only=False):
    """
    Weiss fields from the local lattice quantities local_gf = {"Gloc_w", "Hloc", "Wloc_t", "Vloc"} and the impurity
    self-energies {"Vhf_imp", "Sigma_imp_w", "Pi_imp_w"} (each may be None for a zero impurity self-energy).

    Gloc_w (nw_f, nspin, n, n) is the pointwise local Green's function G_loc(iw) = P <G_k(iw)> P^dagger of the lattice
    Dyson equation (coqui.downfold_local_gf_w), not tau_to_w of G_loc(tau): that is a rank-reducing projection on the
    DLR grid.

    Hloc (nspin, n, n) is the static local one-body term of Gloc, its 1/(i w)^2 moment (-mu included).
    The fermionic Weiss field splits as
        g_weiss^{-1}(iw) = iw - h0 - Delta(iw),    h0 = Hloc - Vhf_imp,
    which holds for Delta -> 0 at large w where P S P^dagger = 1. The check_leakage of Delta reads any residual
    constant tail.

    Returns (g_weiss_w, u_weiss_w, h0_sab, delta_wsab).
    """
    # checking inputs
    missing = {"Gloc_w", "Hloc", "Wloc_t", "Vloc"} - local_gf.keys()
    if missing:
        raise ValueError(f"Missing keys in local_gf: {missing}")

    missing = {"Vhf_imp", "Sigma_imp_w", "Pi_imp_w"} - impurity_selfenergies.keys()
    if missing:
        raise ValueError(f"Missing keys in impurity_selfenergies: {missing}")

    # bosonic first
    app_log(2, "Evaluate the bosonic Weiss field using the provided impurity polarizability.")
    pi_imp_w = impurity_selfenergies["Pi_imp_w"]
    # check if pi_imp_w contains only density-density
    if pi_imp_w is not None and pi_imp_w.ndim == 3:
        pi_imp_w_pb = density_density_to_product_basis(pi_imp_w)
    else:
        pi_imp_w_pb = pi_imp_w

    u_weiss_w = compute_weiss_boson_w(
        local_gf["Vloc"],
        iaft.tau_to_w_phsym(local_gf["Wloc_t"], stats='b'),
        pi_imp_w_pb
    )
    iaft.check_leakage_phsym(u_weiss_w, 'b', 'u_weiss', w_input=True)
    app_log(2, "")

    # fermionic
    app_log(2, "Evaluate the fermionic Weiss field using the provided impurity self-energy.")
    vhf_imp = impurity_selfenergies["Vhf_imp"]
    sigma_imp_w = impurity_selfenergies["Sigma_imp_w"]

    g_weiss_w = compute_weiss_fermion_w(local_gf["Gloc_w"], vhf_imp, sigma_imp_w)
    iaft.check_leakage(g_weiss_w, 'f', 'g_weiss', w_input=True)
    app_log(2, "")

    # h0 = Hloc - Vhf_imp, Delta(iw) = iw - h0 - g_weiss^{-1}(iw)
    h0_sab = local_gf["Hloc"] - (vhf_imp if vhf_imp is not None else 0)
    iw_n = 1j * iaft.wn_mesh('f') * np.pi / iaft.beta
    nbnd = g_weiss_w.shape[-1]
    delta_wsab = np.zeros(g_weiss_w.shape, dtype=complex)
    for n in range(g_weiss_w.shape[0]):
        for s in range(g_weiss_w.shape[1]):
            delta_wsab[n, s] = iw_n[n] * np.eye(nbnd) - h0_sab[s] - np.linalg.inv(g_weiss_w[n, s])
    iaft.check_leakage(delta_wsab, 'f', 'delta', w_input=True)
    app_log(2, "")

    return g_weiss_w, u_weiss_w, h0_sab, delta_wsab


def compute_weiss_fermion_w(g_wsab, vhf_sab, sigma_wsab):
    if vhf_sab is None:
        assert sigma_wsab is None, (
            "compute_weiss_fermion_w: sigma_wsab should be None if vhf_sab is None"
        )
        return g_wsab.copy()

    nw, nspin, nbnd = g_wsab.shape[:3]
    g_weiss_wsab = np.zeros(g_wsab.shape, dtype=g_wsab.dtype)

    #  g(w) = [G(w)^{-1} + Sigma_imp]^{-1]
    for ws in range(nw*nspin):
        w = ws // nspin
        s = ws % nspin
        X_inv = np.linalg.solve(g_wsab[w, s], np.eye(nbnd)) + vhf_sab[s] + sigma_wsab[w, s]
        g_weiss_wsab[w, s] = np.linalg.solve(X_inv, np.eye(nbnd))

    return g_weiss_wsab


def compute_weiss_boson_w(V_abcd, W_wabcd, Pi_wabcd):
    if Pi_wabcd is None:
        return W_wabcd

    nbnd = V_abcd.shape[0]
    nbnd2 = nbnd*nbnd
    Wfull_pb = (W_wabcd + V_abcd[np.newaxis, ...]).reshape(-1,nbnd2,nbnd2)
    Pi_pb = Pi_wabcd.reshape(-1,nbnd2,nbnd2)

    # U(w) = W(w)[I + Pi(w)*W(w)]^{-1}
    U_pb = np.zeros(Wfull_pb.shape, dtype=Wfull_pb.dtype)
    for n, W in enumerate(Wfull_pb):
        X = np.eye(nbnd2) + Pi_pb[n] @ W
        cond = np.linalg.cond(X)
        if cond > 100: 
            app_log(1, f"WARNING: Large condition number for [I + Pi(w)*W(w)] = {cond} at n = {n}.")    
        U_pb[n] = W @ np.linalg.pinv(X)

    return U_pb.reshape(W_wabcd.shape) - V_abcd


def eval_pi_rpa_pair(G1_tsab, G2_tsab, *, density_only=False):
    """
    Bilinear form behind eval_pi_rpa on the half tau grid (mt = nts-1-t):
    Pi[t]_{abcd} = sf * G1_bd(tau_t) G2_ca(tau_mt), or Pi[t]_{ab} = sf * G1_ab(tau_t) G2_ba(tau_mt) if
    density_only, with sf = -2 (nspin = 1) or -1 and a spin sum.
    Reference of methods::lr_eval_pi_rpa_cells (src/methods/embedding/dc_response.hpp).
    """
    nts, nspin, nbnd = G1_tsab.shape[:3]
    nts_half = nts//2 if nts%2==0 else nts//2 + 1
    spin_factor = -2.0 if nspin == 1 else -1.0
    if not density_only:
        pi_t = np.zeros((nts_half, nbnd, nbnd, nbnd, nbnd), dtype=complex)
        for t in range(nts_half):
            mt = nts-t-1
            pi_t[t] += spin_factor * np.einsum(
                'sbd,sca->abcd',
                G1_tsab[t], G2_tsab[mt]
            )
    else:
        pi_t = np.zeros((nts_half, nbnd, nbnd), dtype=complex)
        for t in range(nts_half):
            mt = nts-t-1
            for s in range(nspin):
                for a, b in itertools.product(range(nbnd), repeat=2):
                    pi_t[t, a, b] += spin_factor * G1_tsab[t, s, a, b] * G2_tsab[mt, s, b, a]
    return pi_t


def eval_pi_rpa(G_tsab, *, density_only=False):
    return eval_pi_rpa_pair(G_tsab, G_tsab, density_only=density_only)


def eval_hf_dc(Dm_sab, V_abcd, U0_abcd):
    """
    Evaluate the Hartree and exchange contributions to the self-energy.

    Parameters:
    - Dm_sab: Density matrix in dimensions (spin, band, band).
    - V_abcd: Bare interaction on a product basis (band, band, band, band)
    - U0_abcd: Static screened interaction on a product basis (band, band, band, band)

    Returns:
    - Hartree-Fock potential for an impurity with dynamic interactions.
    """

    Vhf_sab = np.zeros(Dm_sab.shape, dtype=Dm_sab.dtype)

    # Hartree contribution
    spin_factor = 2.0 if Dm_sab.shape[0] == 1 else 1.0
    for s in range(Dm_sab.shape[0]):
        Vhf_sab += spin_factor * np.einsum('dc,bacd->ab', Dm_sab[s], U0_abcd)

    # Exchange contribution
    Vhf_sab -= np.einsum('sab,aibj->sij', Dm_sab, V_abcd)

    return Vhf_sab


def eval_gw_dc_t(G_tsab, W_tabcd):
    """
    Evaluate the GW self-energy contribution to the impurity Green's function.

    Parameters:
    - G_tsab: Impurity Green's function in time, spin, and band indices.
    - W_tabcd: Dynamic interaction on a product basis.

    Returns:
    - GW self-energy contribution to the impurity Green's function.
    Reference of methods::lr_eval_gw_dc_cells (src/methods/embedding/dc_response.hpp); kernel gw_sigma_dc_kernel in
    src/methods/embedding/dc_kernels.hpp.
    """

    nts, nts_half = G_tsab.shape[0], W_tabcd.shape[0]
    sigma_tsab = np.zeros(G_tsab.shape, dtype=G_tsab.dtype)
    for t in range(nts_half):
        mt = nts-t-1
        sigma_tsab[t] = -1 * np.einsum('sab,aibj->sij', G_tsab[t], W_tabcd[t])
        if mt != t:
            sigma_tsab[mt] = -1 * np.einsum('sab,aibj->sij', G_tsab[mt], W_tabcd[t])

    return sigma_tsab


def solve_gw_dc(G_t, V, W_t, u_weiss_iw, iaft, density_only=True,
                *, gf_struct=None, hund_coupling="bare"):
    """
    GW double counting of one impurity from its local Green's function G_t, the bare V, W_t = W(tau) - V and the Weiss
    field u_weiss_iw = U(iw) - V: Sigma_infty_dc (Hartree with U(0), exchange), Sigma_iw_dc_data (G W) and Pi_iw_dc_data
    (bubble; of the densities if density_only). hund_coupling = "bare": exchange with V, dynamic part with all elements of
    W_t. "weiss", for the density-density solver: exchange with static_pair_interaction(V, u_weiss_iw) and the dynamic
    part with the density-density elements of W_t only.
    """
    V_dc, W_dc = _double_counting_interactions(V, W_t, u_weiss_iw, hund_coupling)
    dm = -iaft.tau_interpolate(G_t, iaft.beta, stats='f')[0]
    vhf_dc = eval_hf_dc(dm, V_dc, u_weiss_iw[0]+V)
    
    sigma_dc_iw = iaft.tau_to_w(eval_gw_dc_t(G_t, W_dc), stats='f')

    # (niw, norb, norb) if density_only else (niw, norb, norb, norb, norb)
    pi_dc_iw = iaft.tau_to_w_phsym(eval_pi_rpa(G_t, density_only=density_only), stats='b')

    if gf_struct is not None:
        # convert to block matrix format
        vhf_dc = coqui_dmft.arr_to_blk_arr(vhf_dc, gf_struct)
        sigma_dc_iw = coqui_dmft.arr_to_blk_arr(sigma_dc_iw, gf_struct)
        pi_dc_iw = [pi_dc_iw]

    return {
        "Sigma_infty_dc": vhf_dc,
        "Sigma_iw_dc_data": sigma_dc_iw,
        "Pi_iw_dc_data": pi_dc_iw
    }


def embed_impurities(embeding_1e, embeding_2e, solver_results, spin_average=False):
    # C++ twin of the Pi map: methods::density_density_to_product_basis (src/methods/embedding/dc_response.hpp)
    # A list of 3D arrays (w, i, j) with the length of the list = number of spins
    Sigma_imp_embed = embeding_1e.embed([ Res['Sigma_iw_data'] for Res in solver_results ])
    Vhf_imp_embed   = embeding_1e.embed([ Res['Sigma_infty'] for Res in solver_results ])
    Pi_imp_embed    = embeding_2e.embed([ Res['Pi_iw_data'] for Res in solver_results ])

    # The same applied to the DC terms
    Sigma_dc_embed = embeding_1e.embed([ Res['Sigma_iw_dc_data'] for Res in solver_results ])
    Vhf_dc_embed   = embeding_1e.embed([ Res['Sigma_infty_dc'] for Res in solver_results ])
    Pi_dc_embed    = embeding_2e.embed([ Res['Pi_iw_dc_data'] for Res in solver_results ])

    #combine spins to a single array and add auxiliary impurity index
    Sigma_imp_embed = np.stack(Sigma_imp_embed, axis=1)[:,:,None]
    Sigma_dc_embed  = np.stack(Sigma_dc_embed, axis=1)[:,:,None]
    Vhf_imp_embed   = np.stack(Vhf_imp_embed, axis=0)[:,None]
    Vhf_dc_embed    = np.stack(Vhf_dc_embed, axis=0)[:,None]
    Pi_imp_embed    = Pi_imp_embed[0]
    Pi_dc_embed     = Pi_dc_embed[0]

    if spin_average:
        # Average over spin
        Sigma_imp_embed = np.sum(Sigma_imp_embed, axis=1)[:, None] * 0.5
        Sigma_dc_embed = np.sum(Sigma_dc_embed, axis=1)[:, None] * 0.5
        Vhf_imp_embed = np.sum(Vhf_imp_embed, axis=0)[None, :] * 0.5
        Vhf_dc_embed = np.sum(Vhf_dc_embed, axis=0)[None, :] * 0.5

    local_sigma_w = {'imp': Sigma_imp_embed, 'dc': Sigma_dc_embed}
    local_hf      = {'imp': Vhf_imp_embed, 'dc': Vhf_dc_embed}
    # Pi has two orbital axes (densities) or four (all pairs)
    local_pi_w    = {
        'imp': density_density_to_product_basis(Pi_imp_embed) if Pi_imp_embed.ndim == 3 else Pi_imp_embed,
        'dc': density_density_to_product_basis(Pi_dc_embed) if Pi_dc_embed.ndim == 3 else Pi_dc_embed
    }

    return local_sigma_w, local_hf, local_pi_w


def hubbard_kanamori_coulomb(V_abcd):
    n_orb = V_abcd.shape[0]
    U, Up, J_pair, J_spin = 0.0, 0.0, 0.0, 0.0

    # intra-orbital U
    for i in range(n_orb):
        U += V_abcd[i, i, i, i]
    U /= n_orb

    if n_orb == 1:
        return U, Up, J_pair, J_spin

    # inter-orbital U
    for i in range(n_orb):
        for j in range(i+1, n_orb):
            if i != j:
                Up += V_abcd[i, i, j, j]
    Up /= (n_orb * (n_orb - 1)) / 2

    # Hund's coupling J: pair-hopping
    for i in range(n_orb):
        for j in range(i+1, n_orb):
            if i != j:
                J_pair += V_abcd[i, j, i, j]
    J_pair /= (n_orb * (n_orb - 1)) / 2

    # Hund's coupling J: spin-flip
    for i in range(n_orb):
        for j in range(i+1, n_orb):
            if i != j:
                J_spin += V_abcd[i, j, j, i]
    J_spin /= (n_orb * (n_orb - 1)) / 2

    if U.imag > 1e-8:
        app_log(1, f"Warning: complex value encountered in intra-orbital U.imag = {U.imag}.")
    if Up.imag > 1e-8:
        app_log(1, f"Warning: complex value encountered in inter-orbital U.imag = {Up.imag}.")
    if J_pair.imag > 1e-8:
        app_log(1, f"Warning: complex value encountered in pair-hopping J.imag = {J_pair.imag}.")
    if J_spin.imag > 1e-8:
        app_log(1, f"Warning: complex value encountered in spin-flip J.imag = {J_spin.imag}.")

    return U.real, Up.real, J_pair.real, J_spin.real


def make_hermitian(g_wIij):
    if isinstance(g_wIij, list):
        return [_make_hermitian(g) for g in g_wIij]
    else:
        return _make_hermitian(g_wIij)

def _make_hermitian(g_wIij):
    # This function assume g_wIij live on the Matsubara frequencies defined in IAFT. 
    # This is dangerous without proper checks. 
    g_wIij_herm = g_wIij.copy()
    if g_wIij.ndim == 1:
        g_wIij_herm = g_wIij_herm[:, None, None]
    elif g_wIij.ndim == 2:
        g_wIij_herm = g_wIij_herm[:, :, None, None]
    elif g_wIij.ndim == 3:
        g_wIij_herm = g_wIij_herm[:, None]
    else:
        raise ValueError("make_hermitian: g_wIij must have 1, 2, or 3 dimensions.")

    nw, nbnd = g_wIij_herm.shape[0], g_wIij_herm.shape[2]
    if g_wIij_herm.shape[3] != nbnd:
        raise ValueError("make_hermitian: The last two dimensions of g_wIij must be square (nbnd, nbnd).")

    for n_neg in range(nw//2+nw%2):
        n_pos = nw - 1 - n_neg
        if n_pos == n_neg:
            continue
        for I in range(g_wIij_herm.shape[1]):
            g_wIij_herm[n_pos,I] = 0.5 * (g_wIij_herm[n_pos,I] + g_wIij_herm[n_neg,I].conj().T)
            g_wIij_herm[n_neg,I] = g_wIij_herm[n_pos,I].conj().T
    
    return g_wIij_herm.reshape(g_wIij.shape)