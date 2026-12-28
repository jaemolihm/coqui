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
impurity_channels = "all": the functions of GW+EDMFT between all orbital pairs, on small synthetic shells of three orbitals.
The interaction and the screening are positive matrices in the symmetric pairs, the orbital axes turned by an orthogonal
matrix, so that densities and pairs mix.
"""

import os
import shutil
import time

import h5py
from mpi4py import MPI
import numpy as np
import pytest

pytest.importorskip("triqs", reason="triqs is required for dmft tests")
modest_embedding = pytest.importorskip("triqs_modest.embedding", reason="triqs_modest is required")
Embedding, ImpBlockT = modest_embedding.Embedding, modest_embedding.ImpBlockT

import coqui
import coqui.dmft
from h5 import HDFArchive
from coqui.utils.imag_axes_ft import IAFT
from coqui.utils.tests.test_coqui_env import mpi
from coqui.mean_field.tests.test_qe import utest_filename
from coqui.dmft import dmft_state, io as dmft_io, scf_driver, site_symmetry, weiss
from coqui.dmft.dmft_state import mix_polarization
from coqui.dmft.triqs_utils import blk_arr_to_arr

NORB = 3
# Monte-Carlo parameters of CT-SEG that pass the checks; no test runs it
CTSEG_CYCLES = {"n_cycles": 4, "n_warmup_cycles": 1, "length_cycle": 1}


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def rotation(angle=0.4, axis=(1.0, 2.0, 3.0)):
    """Orthogonal matrix of the rotation by angle around axis."""
    n = np.array(axis) / np.linalg.norm(axis)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def turned(O, X, nidx):
    """X with its last nidx orbital axes turned by O."""
    for axis in range(X.ndim - nidx, X.ndim):
        X = np.moveaxis(np.tensordot(O, X, axes=(1, axis)), 0, axis)
    return X


def positive_pair_matrix(rng, scale):
    """[a][b][c][d] = sum Lambda_A,ab M_AB Lambda_B,cd with a positive M in the symmetric pairs."""
    Lambda = weiss.symmetric_pairs(NORB)
    X = rng.standard_normal((len(Lambda), len(Lambda)))
    M = scale * (X @ X.T + len(Lambda) * np.eye(len(Lambda))) / len(Lambda)
    return np.einsum('Aab,AB,Bcd->abcd', Lambda, M, Lambda)


@pytest.fixture(scope="module")
def shell():
    """Interaction, dynamic screened interaction and local Green's function of a shell of low symmetry."""
    pytest.importorskip("coqui._lib.iaft_module")
    rng = np.random.default_rng(5)
    iaft = IAFT(beta=10.0, wmax=10.0, prec="medium", basis="dlr", verbose=False)
    V = positive_pair_matrix(rng, 1.0)
    W_screen = positive_pair_matrix(rng, 0.2)
    nu = iaft.wn_mesh('b', positive_only=True) * np.pi / iaft.beta
    W_w = -np.einsum('w,abcd->wabcd', 4.0 / (nu**2 + 4.0), W_screen)
    # G(tau) = -exp(-tau e) / (1 + exp(-beta e)) of a level e with its axes turned
    e = np.array([-0.3, 0.1, 0.5])
    tau = iaft.tau_mesh('f')
    G_diag = -np.exp(-np.outer(tau, e)) / (1 + np.exp(-iaft.beta * e))
    G_t = turned(rotation(0.9, (0, 1, 1)), np.einsum('ta,ab->tab', G_diag, np.eye(NORB)), 2)
    G_t = np.stack([G_t, G_t], axis=1).astype(complex)
    return dict(iaft=iaft, V=V.astype(complex), W_w=W_w.astype(complex), G_t=G_t)


def test_symmetric_pairs():
    # orthonormal, symmetric, the densities first
    Lambda = weiss.symmetric_pairs(NORB)
    assert Lambda.shape == (6, NORB, NORB)
    assert rel(np.einsum('Aab,Bab->AB', Lambda, Lambda), np.eye(6)) < 1e-14
    assert np.array_equal(Lambda, np.swapaxes(Lambda, 1, 2))
    assert np.array_equal(Lambda[:NORB], [np.outer(x, x) for x in np.eye(NORB)])


def pi_dc_and_u(shell, G_t, V, W_w):
    iaft = shell["iaft"]
    Pi = iaft.tau_to_w_phsym(weiss.eval_pi_rpa(G_t, density_only=False), stats='b')
    return Pi, weiss.compute_weiss_boson_w(V, W_w, Pi)


def test_weiss_interaction_of_all_pairs_is_covariant(shell):
    # Pi_dc and U of the turned shell are the turned Pi_dc and U; elements between densities and pairs do not vanish
    O = rotation()
    Pi, U = pi_dc_and_u(shell, shell["G_t"], shell["V"], shell["W_w"])
    Pi_o, U_o = pi_dc_and_u(shell, turned(O, shell["G_t"], 2), turned(O, shell["V"], 4), turned(O, shell["W_w"], 4))
    assert rel(Pi_o, turned(O, Pi, 4)) < 1e-12
    assert rel(U_o, turned(O, U, 4)) < 1e-12
    assert np.max(np.abs(U_o[0, 0, 0, 1, 2])) > 1e-3 * np.max(np.abs(U_o[0]))


def test_fill_pairs_with_bubble(shell):
    # densities of the input, all other elements from the bubble of G
    iaft = shell["iaft"]
    bubble = iaft.tau_to_w_phsym(weiss.eval_pi_rpa(shell["G_t"], density_only=False), stats='b')
    Pi_dd = np.random.default_rng(1).standard_normal((bubble.shape[0], NORB, NORB))
    Pi = weiss.fill_pairs_with_bubble(Pi_dd, shell["G_t"], iaft)
    assert np.array_equal(weiss.product_basis_to_density_density(Pi), Pi_dd)
    others = ~weiss.density_density_to_product_basis(np.ones((NORB, NORB))).astype(bool)
    assert np.array_equal(Pi[:, others], bubble[:, others])
    assert np.array_equal(weiss.product_basis_to_density_density(weiss.fill_pairs_with_bubble(None, shell["G_t"], iaft)),
                          np.zeros_like(Pi_dd))


def test_replace_antisymmetric_pairs():
    # symmetric pairs of Pi_imp, everything else of Pi_dc
    rng = np.random.default_rng(3)
    Pi_imp, Pi_dc = (rng.standard_normal((2,) + (NORB,) * 4) for _ in range(2))
    Pi = weiss.replace_antisymmetric_pairs(Pi_imp, Pi_dc)
    assert rel(weiss.symmetric_pair_part(Pi), weiss.symmetric_pair_part(Pi_imp)) < 1e-14
    assert rel(Pi - weiss.symmetric_pair_part(Pi), Pi_dc - weiss.symmetric_pair_part(Pi_dc)) < 1e-14


def test_mix_polarization():
    # x = 1 and x = 0 give the new and the previous Pi; for a Pi diagonal in the symmetric pairs, P is the inverse of the
    # mean inverse
    rng = np.random.default_rng(4)
    new, prev = (-np.array([positive_pair_matrix(rng, 1.0), positive_pair_matrix(rng, 2.0)]) + 0j for _ in range(2))
    assert rel(mix_polarization(new, prev, 1.0), new) < 1e-12
    assert rel(mix_polarization(new, prev, 0.0), prev) < 1e-12
    Lambda = weiss.symmetric_pairs(NORB)
    a, b = -(1 + rng.random((2, 6)))
    diagonal = lambda x: np.einsum('Aab,A,Acd->abcd', Lambda, x, Lambda)[None] + 0j
    assert rel(mix_polarization(diagonal(a), diagonal(b), 0.3), diagonal(1 / (0.3 / a + 0.7 / b))) < 1e-12


def test_pi_dc_of_one_level():
    # Pi_dc of one level e, both spins: -2 beta f (1 - f) at nu = 0, zero at all other frequencies
    pytest.importorskip("coqui._lib.iaft_module")
    iaft = IAFT(beta=10.0, wmax=10.0, prec="high", basis="dlr", verbose=False)
    e = 0.15
    G = -np.exp(-iaft.tau_mesh('f') * e) / (1 + np.exp(-iaft.beta * e))
    G_t = np.stack([G, G], axis=1)[:, :, None, None].astype(complex)
    nw = len(iaft.wn_mesh('b', positive_only=True))
    U_iw = np.zeros((nw, 1, 1, 1, 1), complex)
    V = np.ones((1, 1, 1, 1), complex)
    W_t = iaft.w_to_tau_phsym(U_iw, stats='b')
    f = 1 / (np.exp(iaft.beta * e) + 1)
    expected = np.where(iaft.wn_mesh('b', positive_only=True) == 0, -2 * iaft.beta * f * (1 - f), 0.0)
    for density_only in (True, False):
        Pi = weiss.solve_gw_dc(G_t, V, W_t, U_iw, iaft, density_only=density_only)["Pi_iw_dc_data"]
        assert rel(Pi.reshape(nw), expected) < 1e-8


def test_solve_all_pairs():
    # a two-fold rotation about (1, 2, 3): the solver gets h0 - mu_imp, its G, Sigma and Pi are stored averaged, its
    # densities as they are (an invariant density matrix has off-diagonal elements, without which the average of the
    # diagonal is wrong)
    pytest.importorskip("coqui._lib.iaft_module")
    iaft = IAFT(beta=10.0, wmax=10.0, prec="medium", basis="dlr", verbose=False)
    symmetry = site_symmetry.close_group([rotation(np.pi)])
    average = site_symmetry.average_over_symmetry
    n = np.array([[0.278, 0.348, 0.374], [0.4, 0.3, 0.2]])
    nw_f = len(iaft.wn_mesh('f'))
    nw_b = len(iaft.wn_mesh('b', positive_only=True))
    rng = np.random.default_rng(8)
    one_body = rng.standard_normal((nw_f, 2, 3, 3))
    Pi = np.array([-positive_pair_matrix(rng, 1.0) for _ in range(nw_b)])
    got = {}

    def solver(iaft, h0, delta_iw, V, U_iw, *, symmetry, density):
        got["h0"] = h0
        return {"G_iw": one_body, "Sigma_infty": one_body[0], "Sigma_iw": 2 * one_body, "Pi_iw": Pi, "density": n}

    V = average(positive_pair_matrix(rng, 1.0), symmetry, pairs=True)
    h0 = average(rng.standard_normal((2, 3, 3)), symmetry) + 0j
    zero = np.zeros((2, 3, 3), complex)
    Input = {"gf_struct": [("up", 3), ("down", 3)], "h0": h0, "Hloc": zero, "delta_iw": np.zeros((nw_f, 2, 3, 3), complex),
             "Vloc": V.astype(complex), "Wloc_t": np.zeros((3,) + (3,) * 4, complex),
             "u_weiss_iw": np.zeros((nw_b,) + (3,) * 4, complex), "density": 1.0}
    results = scf_driver._solve_impurity_all_pairs(solver, Input, iaft, symmetry, {}, mu_imp=0.3)
    assert rel(got["h0"], h0.real - 0.3 * np.eye(3)) < 1e-14
    assert np.array_equal(results["orbital_occupations"], n) and results["density"] == n.sum()
    gf_struct = Input["gf_struct"]
    for key, X in (("G_iw_data", one_body), ("Sigma_iw_data", 2 * one_body)):
        assert rel(average(X, symmetry), X) > 1e-2, key
        assert rel(blk_arr_to_arr(results[key], gf_struct), average(X, symmetry)) < 1e-12, key
    assert rel(np.array(results["Sigma_infty"]), average(one_body[0], symmetry)) < 1e-12
    assert rel(average(Pi, symmetry, pairs=True), Pi) > 1e-2
    assert rel(results["Pi_iw_data"][0], average(Pi, symmetry, pairs=True)) < 1e-12


def test_mix_polarization_warns(monkeypatch):
    # a pair without polarizability: the inverse mixing is ill defined
    warnings = []
    monkeypatch.setattr(dmft_state, "app_log", lambda level, text: warnings.append(text))
    Lambda = weiss.symmetric_pairs(NORB)
    Pi = lambda values: np.einsum('Aab,A,Acd->abcd', Lambda, values, Lambda)[None] + 0j
    a = -np.arange(1.0, 7.0)
    mix_polarization(Pi(a), Pi(2 * a), 0.5)
    assert not warnings
    empty = np.where(np.arange(6) == 5, -1e-9, a)
    mix_polarization(Pi(empty), Pi(empty), 0.5)
    assert len(warnings) == 1 and "mix_polarization" in warnings[0]


def test_embed_all_pairs_on_equivalent_shells():
    # two equivalent shells of three orbitals with one block per orbital: the merged embedding keeps every element of a
    # one-body quantity, and embed_impurities passes a Pi with four orbital axes to both shells
    psi = np.empty((6, 2), dtype=object)
    for alpha in range(6):
        for sigma in range(2):
            psi[alpha, sigma] = ImpBlockT(0, alpha % 3, sigma)
    fine = Embedding([1] * 6, [[1, 1, 1]], psi, ["up", "down"])
    one = fine.merge_embed_block_by_imp
    two = one.slice_sigma
    rng = np.random.default_rng(0)
    rand = lambda *shape: rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    X = np.zeros((4, 6, 6), complex)
    X[:, :3, :3] = X[:, 3:, 3:] = rand(4, 3, 3)
    blocks = one.extract([X, 2 * X])
    assert [b.shape for b in blocks[0]] == [(4, 3, 3), (4, 3, 3)]
    assert rel(one.embed(blocks)[0], X) < 1e-15
    # the merged block is made of the blocks of the finer structure in their order
    diagonal = np.zeros_like(X)
    for a in range(6):
        diagonal[:, a, a] = X[:, a, a]
    fine_struct = fine.imp_block_structure[0]
    merged_blocks, fine_blocks = one.extract([diagonal, diagonal])[0], fine.extract([diagonal, diagonal])[0]
    assert np.array_equal(np.diagonal(merged_blocks[0], axis1=1, axis2=2),
                          np.diagonal(blk_arr_to_arr(fine_blocks, fine_struct)[:, 0], axis1=1, axis2=2))

    Pi = rand(2, 3, 3, 3, 3)
    result = {
        "Sigma_iw_data": blocks[0], "Sigma_infty": [b[0] for b in blocks[0]], "Pi_iw_data": [Pi],
        "Sigma_iw_dc_data": blocks[0], "Sigma_infty_dc": [b[0] for b in blocks[0]], "Pi_iw_dc_data": [2 * Pi],
    }
    _, _, pi = weiss.embed_impurities(one, two, [result])
    for key, factor in (("imp", 1), ("dc", 2)):
        assert np.array_equal(pi[key][:, :3, :3, :3, :3], factor * Pi)
        assert np.array_equal(pi[key][:, 3:, 3:, 3:, 3:], factor * Pi)
        assert np.all(pi[key][:, :3, :3, 3:, 3:] == 0)


def test_close_group_and_average():
    # the cubic t2g shell: the sign changes of two orbitals and the permutations generate 24 signed permutation matrices,
    # which leave only Kanamori-like elements; non-orthogonal generators are refused
    cyclic = np.eye(3)[[1, 2, 0]]
    swap = np.eye(3)[[1, 0, 2]]
    group = site_symmetry.close_group([cyclic, swap, np.diag([-1.0, -1.0, 1.0])])
    assert group.shape == (24, 3, 3)
    assert np.array_equal(group[0], np.eye(3))
    rng = np.random.default_rng(6)
    X = site_symmetry.average_over_symmetry(rng.standard_normal((3, 3)), group)
    assert rel(X, X[0, 0] * np.eye(3)) < 1e-14
    X = site_symmetry.average_over_symmetry(rng.standard_normal((3,) * 4), group, pairs=True)
    assert abs(X[0, 0, 0, 1]) < 1e-14 and abs(X[0, 0, 1, 2]) < 1e-14
    assert abs(X[0, 0, 0, 0] - X[2, 2, 2, 2]) < 1e-14 and abs(X[0, 1, 0, 1] - X[1, 2, 1, 2]) < 1e-14
    with pytest.raises(ValueError, match="not orthogonal"):
        site_symmetry.close_group([2 * np.eye(3)])
    with pytest.raises(ValueError, match="finite group"):
        angle = 1.0
        site_symmetry.close_group([[[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]])


def test_screened_from_polarization_inverts_the_weiss_field(shell):
    # U = W (1 + Pi W)^-1 of W_imp(U, Pi) is U again, for a U that is singular in the pairs
    iaft = shell["iaft"]
    Pi, U = pi_dc_and_u(shell, shell["G_t"], shell["V"], shell["W_w"])
    W, chi = weiss.screened_from_polarization(shell["V"], U, Pi)
    assert rel(weiss.compute_weiss_boson_w(shell["V"], W, Pi), U) < 1e-7
    # Pi = chi (U chi - 1)^-1
    Us, Ps, Cs = (x.reshape(-1, 9, 9) for x in (shell["V"] + U, Pi, chi))
    assert rel(Cs @ np.linalg.inv(Us @ Cs - np.eye(9)), Ps) < 1e-10


def normalize(params, channels="density"):
    return dmft_io._normalize_solver_params_list([params], 4, channels)


def lr_flags(impurity):
    from coqui.dmft.lr_scf_driver import _check_ground_state_flags
    _check_ground_state_flags({"impurity": impurity, "wloc": {"screen_type": "gw_edmft"}})


def convert(folder, **edmft):
    """convert_gw_edmft_params of a minimal parameter set; folder needs a GW checkpoint file, which is not read."""
    (folder / "x.mbpt.h5").touch()
    return dmft_io.convert_gw_edmft_params(
        {"niter": 1, "outdir": str(folder), "prefix": "x", "edmft": {"impurity": {}, **edmft}})


@pytest.mark.parametrize("call, message", [
    (lambda tmp: normalize({"degenerate_blk": [[0, 1]]}, "all"), "degenerate_blk"),
    (lambda tmp: normalize({"screen_j": True}, "all"), "screen_j"),
    (lambda tmp: normalize({"causal_projection": {"w0_treatment_for_pi": "flatten"}}, "all"), "causal_projection"),
    (lambda tmp: normalize({"chemical_potential": {"tolerance": 0.1}}, "all"), "chemical_potential"),
    (lambda tmp: normalize({"hund_coupling": "weiss"}, "all"), "hund_coupling"),
    (lambda tmp: normalize({"site_symmetry": [np.eye(3)]}), "site_symmetry"),
    (lambda tmp: normalize({**CTSEG_CYCLES, "hund_coupling": "static"}), "valid options"),
    (lambda tmp: normalize({**CTSEG_CYCLES, "hund_coupling": "weiss", "screen_j": True}), "twice"),
    (lambda tmp: convert(tmp, hund_coupling="weiss"), "edmft.impurity, not of edmft"),
    *[(lambda tmp, grid=grid: convert(tmp, weiss_kp_grid=grid), "weiss_kp_grid") for grid in (0, [4, 4], 2.5)],
    (lambda tmp: lr_flags({"solver": [{"hund_coupling": "weiss"}]}), "hund_coupling"),
    (lambda tmp: lr_flags({"weiss_kp_grid": 16, "solver": {}}), "weiss_kp_grid"),
])
def test_refused_options(tmp_path, call, message):
    with pytest.raises(ValueError, match=message):
        call(tmp_path)


def test_accepted_options():
    params = {"solver_option": "x", "chemical_potential": {"update": "predict"}, "n_cycles": 100, "hund_coupling": "bare"}
    assert normalize(params, "all")[0] == params
    assert normalize(CTSEG_CYCLES)[0]["hund_coupling"] == "bare"


def test_unknown_keys_of_the_edmft_section(tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(dmft_io, "app_log", lambda level, text: warnings.append(text))
    convert(tmp_path, weiss_kp_grid=4)
    assert not warnings
    convert(tmp_path, weiss_kpgrid=4)
    assert len(warnings) == 1 and "weiss_kpgrid" in warnings[0]


def write_iterations(path, *iterations):
    """An impurity checkpoint with one list per iteration: the inputs of each impurity (None: no inputs, only results)."""
    with HDFArchive(str(path), "w") as ar:
        ar.create_group("dmft")
        dmft = ar["dmft"]
        dmft["final_iter"] = len(iterations) - 1
        for it, impurities in enumerate(iterations):
            dmft.create_group(f"iter{it}")
            for index, inputs in enumerate(impurities):
                dmft[f"iter{it}"].create_group(f"impurity_{index}")
                grp = dmft[f"iter{it}"][f"impurity_{index}"]
                if inputs is None or it < len(iterations) - 1:
                    grp.create_group("results")
                if inputs is not None:
                    grp.create_group("inputs")
                    for key, value in inputs.items():
                        grp["inputs"][key] = value


def test_settings_of_files_made_by_hand(tmp_path):
    path = tmp_path / "imp.h5"

    def check(iteration=-1, hund_couplings=("bare",), impurity_indices=None):
        dmft_io.check_impurity_settings(
            str(path), iteration, impurity_channels="density", hund_couplings=list(hund_couplings), weiss_kp_grid=None,
            impurity_indices=impurity_indices, caller="test")

    # hund_couplings is in the order of impurity_indices, not of the impurities of the file
    write_iterations(path, [{"hund_coupling": "bare"}, {"hund_coupling": "weiss"}])
    check(hund_couplings=["weiss"], impurity_indices=[1])
    with pytest.raises(ValueError, match=r"'weiss' \(impurity 1\)"):
        check(impurity_indices=[1])

    # results without inputs stand for the defaults
    write_iterations(path, [None])
    check(iteration=None)
    with pytest.raises(ValueError, match="hund_coupling"):
        check(hund_couplings=["weiss"])

    # a restart continues from the last iteration with results, not from inputs that were never solved
    write_iterations(path, [{"hund_coupling": "bare"}], [{"hund_coupling": "weiss"}])
    check(iteration=None)
    with pytest.raises(ValueError, match="hund_coupling"):
        check(iteration=-1)

    # an error of the reading rank is raised on all ranks
    with pytest.raises(ValueError, match="cannot be read"):
        check(iteration=7)


def test_initial_double_counting_of_weiss(shell):
    # hund_coupling = "weiss": the Weiss fields of the starting double counting are made with the Sigma of solve_gw_dc
    iaft = shell["iaft"]
    G_t, V = shell["G_t"], shell["V"]
    W_t = iaft.w_to_tau_phsym(shell["W_w"], stats='b')
    wn = np.asarray(iaft.wn_mesh('f')) * np.pi / iaft.beta
    Gloc_w = np.linalg.inv(1j * wn[:, None, None, None] * np.eye(NORB) - np.diag([-0.3, 0.1, 0.5]))
    Gloc_w = np.repeat(Gloc_w, 2, axis=1)
    Hloc = np.zeros((2, NORB, NORB), complex)
    local_gf = {"Gloc_t": G_t, "Gloc_w": Gloc_w, "Hloc": Hloc, "Wloc_t": W_t, "Vloc": V}
    g_weiss, u_weiss, h0, _ = weiss.init_weiss_fields_w(iaft=iaft, local_gf=local_gf, density_only=True,
                                                        hund_coupling="weiss")
    dc = weiss.solve_gw_dc(G_t, V, W_t, u_weiss, iaft, hund_coupling="weiss")
    bare = weiss.solve_gw_dc(G_t, V, W_t, u_weiss, iaft, hund_coupling="bare")
    assert rel(bare["Sigma_infty_dc"], dc["Sigma_infty_dc"]) > 1e-4
    assert rel(h0, Hloc - dc["Sigma_infty_dc"]) < 1e-12
    expected = weiss.compute_weiss_fermion_w(Gloc_w, dc["Sigma_infty_dc"], dc["Sigma_iw_dc_data"])
    assert rel(g_weiss, expected) < 1e-12


# ---------------------------------------------------------------------------------------------------------
# run_gw_edmft with a solver passed in, on the t2g shell of SrVO3 (2 x 2 x 2), with the THC symmetry path (thc_symmetry)
# ---------------------------------------------------------------------------------------------------------

PREFIX = "svo_pairs"
# the THC build, the GW steps and W_loc on the symmetry path
SYMMETRY = {"thc_symmetry": True}


def t2g_embedding():
    psi = np.empty((3, 2), dtype=object)
    for alpha in range(3):
        for sigma in range(2):
            psi[alpha, sigma] = ImpBlockT(0, alpha, sigma)
    return Embedding([1] * 3, [[1, 1, 1]], psi, ["up", "down"])


@pytest.fixture(scope="module")
def svo(mpi):
    """
    scGW checkpoints of one iteration (one for each div_treatment, which a restart cannot change), the THC object and the
    projectors of the t2g shell.
    """
    pytest.importorskip("coqui._lib.iaft_module")
    modest = pytest.importorskip("triqs_modest")
    outdir, prefix = utest_filename("qe_svo222_sym")
    # 38 bands, the most of the 40 that split no multiplet: the symmetry path needs closed multiplets
    mf = coqui.make_mf(mpi, {"prefix": prefix, "outdir": outdir, "filetype": "h5", "nbnd": 38}, "qe")
    thc = coqui.make_thc_coulomb(mf, {"storage": "incore", "thresh": 1e-4, "ecut": mf.ecutwfc() * 1.5, "init": True,
                                      **SYMMETRY})
    start = {div: os.path.abspath(f"{PREFIX}_start_{div}") for div in ("gygi", "yukawa", "ignore_g0")}
    for div, folder in start.items():
        if mpi.root():
            shutil.rmtree(folder, ignore_errors=True)
            os.makedirs(folder)
        mpi.barrier()
        coqui.run_gw({"restart": False, "output": f"{folder}/{PREFIX}", "niter": 1, "beta": 100, "iaft": {"prec": "high"},
                      "iter_alg": {"alg": "damping", "mixing": 0.7}, "div_treatment": div, **SYMMETRY}, h_int=thc)
        mpi.barrier()
    wan_h5 = coqui.TEST_INPUT_DIR + "qe/svo_kp222_nbnd40/mlwf/svo.mlwf.h5"
    proj_info = coqui.dmft.get_proj_info(modest.make_one_body_elements_gw(wan_h5).P)
    yield {"thc": thc, "start": start, "proj_info": proj_info}
    remove_folders(mpi, *start.values(), *(f"{PREFIX}_{x}" for x in ("scgw", "dc", "turned", "one", "two", "density")))
    mpi.barrier()


def remove_folders(mpi, *folders):
    """
    Deletes the folders on rank 0 when all ranks have left the runs that used them. A run that is refused ends on each rank
    on its own: without the barrier a slower rank would still read a folder that is gone, take another path than the others
    (no impurity checkpoint: no refusal) and wait for them forever.
    """
    mpi.barrier()
    if mpi.root():
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)


def copy_of_start(mpi, svo, name, div_treatment="gygi"):
    folder = os.path.abspath(f"{PREFIX}_{name}")
    remove_folders(mpi, folder)
    if mpi.root():
        shutil.copytree(svo["start"][div_treatment], folder)
    mpi.barrier()
    return folder


class DoubleCountingSolver:
    """
    Stand-in for an impurity solver: the GW double counting of the G_loc and W_loc of the running iteration (recorded from
    the calls of the driver), times scale. With scale = 1, Sigma_imp = Sigma_dc and Pi_imp = Pi_dc.
    """

    def __init__(self, monkeypatch, scale=1.0):
        self.scale, self.calls = scale, []
        gf, interactions = coqui.downfold_local_gf, scf_driver._local_interactions

        def record_gf(*args, **kwargs):
            result = gf(*args, **kwargs)
            self.G_t = result[1] if result[1].shape[1] == 2 else np.repeat(result[1], 2, axis=1)
            return result

        def record_interactions(*args, **kwargs):
            result = interactions(*args, **kwargs)
            self.W_t = weiss.chemistry_to_product_basis(result[1])
            return result

        monkeypatch.setattr(coqui, "downfold_local_gf", record_gf)
        monkeypatch.setattr(scf_driver, "_local_interactions", record_interactions)

    def __call__(self, iaft, h0, delta_iw, V, U_iw, *, symmetry, density, **parameters):
        self.calls.append(dict(h0=h0, delta_iw=delta_iw, V=V, U_iw=U_iw, symmetry=symmetry, parameters=parameters))
        dc = weiss.solve_gw_dc(self.G_t, V, self.W_t, U_iw, iaft, density_only=False)
        Sigma_infty, Sigma = self.scale * dc["Sigma_infty_dc"], self.scale * dc["Sigma_iw_dc_data"]
        iw = 1j * iaft.wn_mesh('f')[:, None, None, None] * np.pi / iaft.beta * np.eye(V.shape[0])
        rho = -iaft.tau_interpolate(self.G_t, iaft.beta, stats='f')[0]
        self.calls[-1]["Pi_returned"] = self.scale * dc["Pi_iw_dc_data"].real
        return {"G_iw": np.linalg.inv(iw - h0 - delta_iw - Sigma_infty - Sigma), "Sigma_infty": Sigma_infty,
                "Sigma_iw": Sigma, "Pi_iw": self.scale * dc["Pi_iw_dc_data"].real,
                "density": np.diagonal(rho, axis1=1, axis2=2).real, "note": "kept in memory"}


def solver_chkpt(folder):
    return f"{folder}/{PREFIX}.dmft.h5"


# the case in which the loop is meant to be used: the q = 0 term of the screened head and a denser mesh for G_loc
YUKAWA_DENSE = ({"div_treatment": "yukawa"}, {"weiss_kp_grid": 4})


def gw_edmft_params(folder, impurity, *, niter=1, mixing=1.0, top=(), edmft=()):
    """Parameters of run_gw_edmft in folder, with the impurity dictionary impurity and additions to the two sections."""
    params = {"niter": niter, "outdir": folder, "prefix": PREFIX, "iter_alg": {"alg": "damping", "mixing": mixing},
              **SYMMETRY, "edmft": {"chkpt_h5": solver_chkpt(folder), "impurity": impurity}}
    params.update(top)
    params["edmft"].update(edmft)
    return params


def run(mpi, svo, folder, solver, *, niter=1, mixing=1.0, proj_info=None, channels="all", top=(), edmft=(), alg=1):
    params = gw_edmft_params(folder, {"solver_option": 3}, niter=niter, mixing=mixing, top=top,
                             edmft={"impurity_channels": channels, **dict(edmft)})
    scf_driver.run_gw_edmft(svo["thc"], t2g_embedding(), alg, params=params, proj_info=proj_info or svo["proj_info"],
                            impurity_solver=solver)
    mpi.barrier()


def last_results(folder, group="results", iteration=None):
    """The arrays of dmft/iter{iteration}/impurity_0/{group} (the last iteration by default)."""
    with h5py.File(solver_chkpt(folder), "r") as f:
        it = f["dmft/final_iter"][()] if iteration is None else iteration
        out = {}

        def read(name, node):
            if isinstance(node, h5py.Dataset):
                x = node[()]
                if np.issubdtype(getattr(x, "dtype", np.dtype(object)), np.number):
                    out[name] = x[..., 0] + 1j * x[..., 1] if node.attrs.get("__complex__") is not None else x

        f[f"dmft/iter{it}/impurity_0/{group}"].visititems(read)
    return out


def lattice_sigma(folder, group):
    """Static and dynamic lattice self-energy of the last iteration in scf or embed."""
    with h5py.File(f"{folder}/{PREFIX}.mbpt.h5", "r") as f:
        it = f[f"{group}/final_iter"][()]
        out = {}
        for name, node in f[f"{group}/iter{it}"].items():
            if name.startswith(("Sigma_", "F_")) and isinstance(node, h5py.Dataset) and node.dtype == np.float64:
                x = node[()]
                out[name] = x[..., 0] + 1j * x[..., 1] if node.attrs.get("__complex__") is not None else x
    return out


@pytest.mark.parametrize("top, edmft, alg", [({}, {}, 1), ({}, {}, 2), (*YUKAWA_DENSE, 1)],
                         ids=["gygi", "gygi_fixed_gloc", "yukawa_dense"])
def test_double_counting_solver_gives_scgw(mpi, svo, monkeypatch, top, edmft, alg):
    # Sigma_imp = Sigma_dc and Pi_imp = Pi_dc: two cycles of GW+EDMFT are two iterations of scGW
    div = top.get("div_treatment", "gygi")
    folder = copy_of_start(mpi, svo, "dc", div)
    solver = DoubleCountingSolver(monkeypatch)
    run(mpi, svo, folder, solver, niter=2, top=top, edmft=edmft, alg=alg)
    monkeypatch.undo()
    reference = copy_of_start(mpi, svo, "scgw", div)
    coqui.run_gw({"restart": True, "output": f"{reference}/{PREFIX}", "niter": 2,
                  "iter_alg": {"alg": "damping", "mixing": 1.0}, **SYMMETRY, **top}, h_int=svo["thc"])
    mpi.barrier()

    assert len(solver.calls) == 2
    assert solver.calls[0]["parameters"] == {"solver_option": 3}
    assert np.array_equal(solver.calls[0]["symmetry"], np.eye(3)[None])
    results = last_results(folder)
    assert results["Pi_iw_data/0"].shape[1:] == (3,) * 4
    assert rel(results["Pi_iw_data/0"], results["Pi_iw_dc_data/0"]) < 1e-8
    with h5py.File(solver_chkpt(folder), "r") as f:
        saved = f[f"dmft/iter{f['dmft/final_iter'][()]}/impurity_0/results"]
        assert saved["impurity_channels"][()].decode() == "all"
        assert "Chi_iw_data" in saved and "W_iw_data" in saved and "G_iw" not in saved and "note" not in saved
    lattice, expected = lattice_sigma(folder, "scf"), lattice_sigma(reference, "scf")
    print("lattice datasets:", {name: rel(lattice[name], expected[name]) for name in expected})
    assert lattice and lattice.keys() == expected.keys()
    for name in lattice:
        assert rel(lattice[name], expected[name]) < 1e-8, name


def test_turned_shell_is_covariant(mpi, svo, monkeypatch):
    # the shell turned by a rotation in the projectors: all local arrays turn with it, the lattice is the same
    O = rotation()
    proj = dict(svo["proj_info"])
    proj["proj_mat"] = np.einsum('ai,skmin->skman', O, proj["proj_mat"])
    plain, turned_folder = copy_of_start(mpi, svo, "dc"), copy_of_start(mpi, svo, "turned")
    for folder, proj_info in ((plain, None), (turned_folder, proj)):
        solver = DoubleCountingSolver(monkeypatch, scale=1.05)
        run(mpi, svo, folder, solver, niter=2, mixing=0.5, proj_info=proj_info)
        monkeypatch.undo()
    a, b = last_results(plain), last_results(turned_folder)
    for key, nidx in (("Pi_iw_data/0", 4), ("Pi_iw_dc_data/0", 4), ("W_iw_data/0", 4), ("Sigma_iw_data/0", 2),
                      ("Sigma_infty/0", 2), ("Sigma_iw_dc_data/1", 2)):
        assert rel(b[key], turned(O, a[key], nidx)) < 1e-8, key
    a_in, b_in = last_results(plain, "inputs"), last_results(turned_folder, "inputs")
    for key, nidx in (("Vloc", 4), ("u_weiss_iw", 4), ("delta_iw", 2), ("h0", 2)):
        assert rel(b_in[key], turned(O, a_in[key], nidx)) < 1e-8, key
    lattice, expected = lattice_sigma(turned_folder, "embed"), lattice_sigma(plain, "embed")
    for name in expected:
        assert rel(lattice[name], expected[name]) < 1e-8, name


def test_mixing_of_the_loop(mpi, svo, monkeypatch):
    # Pi_imp of the solver is mixed by mix_polarization, with Pi_dc in the first iteration and then with the previous one
    folder = copy_of_start(mpi, svo, "one")
    solver = DoubleCountingSolver(monkeypatch, scale=1.05)
    run(mpi, svo, folder, solver, niter=2, mixing=0.4)
    monkeypatch.undo()
    stored = [coqui.dmft.read_impurity_chkpt(solver_chkpt(folder), it, read="results")[0] for it in (0, 1)]
    previous = stored[0]["Pi_iw_dc_data"][0]
    for call, results in zip(solver.calls, stored):
        Pi_dc = results["Pi_iw_dc_data"][0]
        mixed = mix_polarization(call["Pi_returned"] + 0j, previous, 0.4)
        assert rel(results["Pi_iw_data"][0], weiss.replace_antisymmetric_pairs(mixed, Pi_dc)) < 1e-10
        previous = results["Pi_iw_data"][0]


def test_complex_orbitals_are_refused(mpi, svo, monkeypatch):
    # (xz + i yz), (xz - i yz): the symmetrization of V_loc and W_loc for real orbitals changes them
    C = np.array([[1, 1j, 0], [1, -1j, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)
    proj = dict(svo["proj_info"])
    proj["proj_mat"] = np.einsum('ai,skmin->skman', C, proj["proj_mat"])
    folder = copy_of_start(mpi, svo, "turned")
    with pytest.raises(ValueError, match="needs real orbitals"):
        run(mpi, svo, folder, DoubleCountingSolver(monkeypatch), proj_info=proj)


def test_settings_of_the_checkpoint(mpi, svo, monkeypatch):
    # a loop, a re-solve and the linear response do not go on with other options than those of the stored iteration
    folder = copy_of_start(mpi, svo, "density")
    run_densities(mpi, svo, folder, monkeypatch)
    inputs = coqui.dmft.read_impurity_chkpt(solver_chkpt(folder), read="inputs")[0]
    assert inputs["impurity_channels"] == "density" and inputs["hund_coupling"] == "bare"
    assert "weiss_kp_grid" not in inputs
    with pytest.raises(ValueError, match="hund_coupling = 'bare'"):
        run_densities(mpi, svo, folder, monkeypatch, hund_coupling="weiss")
    with pytest.raises(ValueError, match="weiss_kp_grid = None"):
        run_densities(mpi, svo, folder, monkeypatch, edmft={"weiss_kp_grid": 4})

    resolve = lambda **impurity: scf_driver.solve_impurities_from_chkpt(
        mpi, params=gw_edmft_params(folder, {**CTSEG_CYCLES, **impurity}))
    with pytest.raises(ValueError, match="solve_impurities_from_chkpt.*hund_coupling"):
        resolve(hund_coupling="weiss")

    # an iteration without the entries was made with the defaults
    if mpi.root():
        with h5py.File(solver_chkpt(folder), "r+") as f:
            group = f[f"dmft/iter{f['dmft/final_iter'][()]}/impurity_0/inputs"]
            del group["impurity_channels"], group["hund_coupling"]
    mpi.barrier()
    check = lambda **kw: dmft_io.check_impurity_settings(
        solver_chkpt(folder), -1, **{"impurity_channels": "density", "hund_couplings": ["bare"], "weiss_kp_grid": None,
                                     "caller": "test", **kw})
    check()
    check(impurity_channels="all", hund_couplings=[None])
    with pytest.raises(ValueError, match="hund_coupling"):
        check(hund_couplings=["weiss"])

    # a loop with "all" is not solved again with densities
    run(mpi, svo, folder, DoubleCountingSolver(monkeypatch))
    monkeypatch.undo()
    with pytest.raises(ValueError, match="impurity_channels = 'all'"):
        resolve()


def test_spin_orbit_is_refused(mpi, svo):
    # a mean field with npol = 2 stands in for a run with spin-orbit coupling
    from types import SimpleNamespace
    folder = copy_of_start(mpi, svo, "density")
    h_int = SimpleNamespace(mpi=svo["thc"].mpi, mf=lambda: SimpleNamespace(npol=lambda: 2))
    for impurity, edmft in ((CTSEG_CYCLES, {"weiss_kp_grid": 4}), ({**CTSEG_CYCLES, "hund_coupling": "weiss"}, {})):
        params = gw_edmft_params(folder, impurity, edmft=edmft)
        with pytest.raises(ValueError, match="npol = 2"):
            scf_driver.run_gw_edmft(h_int, t2g_embedding(), params=params, proj_info=svo["proj_info"])


def test_restart(mpi, svo, monkeypatch):
    # one cycle and a restart give the second iteration of a run of two cycles
    two, one = copy_of_start(mpi, svo, "two"), copy_of_start(mpi, svo, "one")
    for folder, niters in ((two, (2,)), (one, (1, 1))):
        for niter in niters:
            solver = DoubleCountingSolver(monkeypatch, scale=1.05)
            run(mpi, svo, folder, solver, niter=niter, mixing=0.5)
            monkeypatch.undo()
    a, b = last_results(two), last_results(one)
    assert a.keys() == b.keys()
    # a restarted run has no Weiss fields of the previous iteration: their two convergence metrics are -1 there
    computed = b["convergence"] != -1.0
    a["convergence"], b["convergence"] = a["convergence"][computed], b["convergence"][computed]
    for key in a:
        assert np.linalg.norm(b[key] - a[key]) <= 1e-12 * np.linalg.norm(a[key]), key


def run_densities(mpi, svo, folder, monkeypatch, *, niter=1, alg=1, top=(), edmft=(), **impurity):
    """
    run_gw_edmft with impurity_channels = "density" and a stand-in for CT-SEG (made-up G, Sigma and Pi); returns the
    interactions (h_int, u_weiss_iw) that the last impurity solution got. No mixing: the stored results are those of the
    last inputs.
    """
    from triqs.gfs import Gf
    got = {}

    def ctseg(delta_iw, h0, u_weiss_iw, h_int, **parameters):
        got.update(h_int=h_int, u_weiss_iw=u_weiss_iw.copy())
        mesh_b = next(iter(u_weiss_iw))[1].mesh
        G = delta_iw.copy()
        for _, block in G:
            for w in block.mesh:
                block[w] = 1 / (complex(w.value) - 0.1)
        Sigma = G.copy()
        for _, block in Sigma:
            block.data[:] = 0.01 * block.data
        pi = Gf(mesh=mesh_b, target_shape=(3, 3))
        for w in mesh_b:
            pi[w] = -0.1 / (1 + abs(complex(w.value))**2) * np.eye(3)
        return {"G_iw": G, "Sigma_iw": Sigma, "Sigma_infty": [np.zeros((1, 1), complex) for _ in G], "Pi_iw": pi,
                "W_iw": pi.copy(), "Chi_iw": pi.copy(), "orbital_occupations": {n: np.array([0.3]) for n, _ in G},
                "average_order": 0.0, "average_sign": 1.0}

    monkeypatch.setattr(coqui.dmft.ctseg, "solve_dynamic_imp", ctseg)
    params = gw_edmft_params(folder, {**CTSEG_CYCLES, **impurity}, niter=niter, top=top, edmft=edmft)
    scf_driver.run_gw_edmft(svo["thc"], t2g_embedding(), alg, params=params, proj_info=svo["proj_info"])
    mpi.barrier()
    monkeypatch.undo()
    return got


def static_self_energy(h_int, u_weiss_iw, gf_struct, occupations):
    """
    Sigma(infinity) [s][a] of a density-density impurity in Hartree-Fock, from what CT-SEG gets: the coefficients K of
    n_i n_j in h_int and the dynamic interaction at zero frequency, Sigma_i = sum_j (K_ij + dU_ij(0)) n_j.
    occupations[s][a] are n_i.
    """
    from coqui.dmft.triqs_utils import get_c_to_solver_mapping
    # (block, index) of the solver -> (spin, orbital)
    spin_orbital = {block: (0 if spin == "up" else 1, a)
                    for (spin, a), block in get_c_to_solver_mapping(gf_struct).items()}
    nbnd = occupations.shape[1]
    K = np.zeros((2, nbnd, 2, nbnd))
    for monomial, coefficient in h_int:
        assert [op[0] for op in monomial] == [True, True, False, False]
        i, j, p, q = [spin_orbital[tuple(op[1])] for op in monomial]
        # c+_i c+_j c_j c_i = n_i n_j
        assert {p, q} == {i, j}
        K[i + j] = K[j + i] = coefficient.real if (p, q) == (j, i) else -coefficient.real
    dU = np.zeros_like(K)
    for (block_1, i), (s1, a) in spin_orbital.items():
        for (block_2, j), (s2, b) in spin_orbital.items():
            block = u_weiss_iw[(block_1, block_2)]
            zero = [w.index for w in block.mesh].index(0)
            dU[s1, a, s2, b] = block.data[zero, i, j].real
    return np.einsum('saub,ub->sa', K + dU, occupations), K


@pytest.mark.parametrize("top, edmft", [({}, {}), YUKAWA_DENSE], ids=["gygi", "yukawa_dense"])
def test_hund_coupling_weiss(mpi, svo, monkeypatch, top, edmft):
    # one static J in the solver and in Sigma_dc, so that their static parts agree; U with the bubble of the pairs
    folder = copy_of_start(mpi, svo, "density", top.get("div_treatment", "gygi"))
    got = run_densities(mpi, svo, folder, monkeypatch, niter=2, top=top, edmft=edmft, hund_coupling="weiss")

    results, inputs = coqui.dmft.read_impurity_chkpt(solver_chkpt(folder), read="both")
    results, inputs = results[0], inputs[0]
    gf_struct = inputs["gf_struct"]
    iaft = IAFT.from_coqui_chkpt(solver_chkpt(folder), verbose=False)
    G_t = blk_arr_to_arr(inputs["Gloc_t"], gf_struct)
    dm = -iaft.tau_interpolate(G_t, iaft.beta, stats='f')[0]
    V, U_iw = inputs["Vloc"], inputs["u_weiss_iw"]

    # U of the second iteration: Pi_imp of the first one, the pairs from the bubble of the present G_loc
    Pi_first = coqui.dmft.read_impurity_chkpt(solver_chkpt(folder), 0, read="results")[0]["Pi_iw_data"][0]
    Pi = weiss.fill_pairs_with_bubble(Pi_first, G_t, iaft)
    W_w = iaft.tau_to_w_phsym(inputs["Wloc_t"], stats='b')
    assert rel(U_iw, weiss.compute_weiss_boson_w(V, W_w, Pi)) < 1e-10

    # J between the orbitals a != b in h_int = the static J of V + U(0), below the bare one
    Sigma_solver, K = static_self_energy(got["h_int"], got["u_weiss_iw"], gf_struct,
                                         np.diagonal(dm, axis1=1, axis2=2).real)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        J = (V + U_iw[0])[a, b, b, a].real
        assert abs((K[0, a, 1, b] - K[0, a, 0, b]) - J) < 1e-10
        assert V[a, b, b, a].real - J > 1e-3 * J

    # Hartree-Fock of the solver and of the double counting: the same Sigma(infinity)
    Sigma_dc = blk_arr_to_arr(results["Sigma_infty_dc"], gf_struct)
    assert np.max(np.abs(dm - np.einsum('saa,ab->sab', dm, np.eye(3)))) < 1e-8
    assert rel(np.diagonal(Sigma_dc, axis1=1, axis2=2).real, Sigma_solver) < 1e-8

    # Sigma_dc(iw) holds the densities of W only
    W_densities = weiss.density_density_to_product_basis(weiss.product_basis_to_density_density(inputs["Wloc_t"]))
    Sigma_iw = iaft.tau_to_w(weiss.eval_gw_dc_t(G_t, W_densities), stats='f')
    assert rel(blk_arr_to_arr(results["Sigma_iw_dc_data"], gf_struct), Sigma_iw) < 1e-10


def test_hund_coupling_weiss_in_both_loops(mpi, svo, monkeypatch):
    # with one inner iteration the two EDMFT loops do the same
    results = []
    for alg, name in ((1, "one"), (2, "two")):
        folder = copy_of_start(mpi, svo, name, "yukawa")
        run_densities(mpi, svo, folder, monkeypatch, niter=2, alg=alg, top=YUKAWA_DENSE[0], edmft=YUKAWA_DENSE[1],
                      hund_coupling="weiss")
        results.append({**last_results(folder), **last_results(folder, "inputs")})
    for key in results[1].keys() - {"convergence"}:
        assert np.linalg.norm(results[1][key] - results[0][key]) <= 1e-12 * np.linalg.norm(results[0][key]), key


def test_densities_continued_with_all_pairs(mpi, svo, monkeypatch):
    # a loop with densities goes on with "all": Pi_imp - Pi_dc stays, the pairs of both start from the bubble of G_loc; a
    # loop with "all" is not continued with "density"
    folder = copy_of_start(mpi, svo, "density")

    run_densities(mpi, svo, folder, monkeypatch)
    results, inputs = coqui.dmft.read_impurity_chkpt(solver_chkpt(folder), read="both")
    results, inputs = results[0], inputs[0]
    expected = results["Pi_iw_data"][0] - results["Pi_iw_dc_data"][0]
    assert expected.ndim == 3 and np.linalg.norm(expected) > 1e-3
    merged = t2g_embedding().merge_embed_block_by_imp.imp_block_structure[0]
    iaft = IAFT.from_coqui_chkpt(solver_chkpt(folder), verbose=False)
    dmft_state._all_pairs_from_densities(results, inputs, iaft, merged)
    difference = results["Pi_iw_data"][0] - results["Pi_iw_dc_data"][0]
    assert np.array_equal(difference, weiss.density_density_to_product_basis(expected))

    solver = DoubleCountingSolver(monkeypatch)
    run(mpi, svo, folder, solver, mixing=1.0)
    monkeypatch.undo()
    completed = last_results(folder)
    assert completed["Pi_iw_data/0"].shape[1:] == (3,) * 4
    assert completed["Sigma_iw_data/0"].shape[1:] == (3, 3)
    with pytest.raises(ValueError, match="impurity_channels = 'all'"):
        run_densities(mpi, svo, folder, monkeypatch)


def test_folder_stays_until_all_ranks_have_left(mpi, svo):
    # the last rank is late: it still finds the impurity checkpoint of a folder that the next test starts again
    folder = copy_of_start(mpi, svo, "density")
    if mpi.root():
        open(solver_chkpt(folder), "w").close()
    mpi.barrier()
    if mpi.comm_rank() == mpi.comm_size() - 1:
        time.sleep(1)
    found = os.path.isfile(solver_chkpt(folder))
    copy_of_start(mpi, svo, "density")
    assert MPI.COMM_WORLD.allreduce(found, op=MPI.LAND)


def test_div_treatment_without_gw_step(mpi, svo, monkeypatch):
    # gw_iter_per_loop = 0: W_loc, U and Sigma_dc may not take another q = 0 term than the checkpoint
    for start, given in (("gygi", {"div_treatment": "yukawa"}), ("yukawa", {})):
        folder = copy_of_start(mpi, svo, "density", start)
        with pytest.raises(ValueError, match="div_treatment"):
            run_densities(mpi, svo, folder, monkeypatch, top={"gw_iter_per_loop": 0, **given})
        monkeypatch.undo()


def local_sigma(folder, proj_info):
    """sum_k P(k) Sigma(tau, k) P(k)^dagger / N_k [t][a][b] of the first iteration of the GW checkpoint in folder."""
    with h5py.File(f"{folder}/{PREFIX}.mbpt.h5", "r", locking=False) as f:
        kp_to_ibz, time_reversed = f["system/kp_to_ibz"][()], f["system/k_trev"][()]
        Sigma = f["scf/iter1/Sigma_tskij"][:, 0] @ [1, 1j]
    P = np.asarray(proj_info["proj_mat"])[:, 0, 0]                                      # [k][a][band]
    windows = np.asarray(proj_info["band_window"])[0] - [1, 0]
    out = 0
    for k, j in enumerate(kp_to_ibz):
        X = Sigma[:, j][:, slice(*windows[k]), slice(*windows[k])]
        out = out + P[k] @ (np.swapaxes(X, -2, -1) if time_reversed[k] else X) @ P[k].conj().T
    return out / len(kp_to_ibz)


@pytest.mark.parametrize("div_treatment", ["gygi", "yukawa"])
def test_q0_term_of_sigma_dc_is_that_of_sigma_gw(mpi, svo, div_treatment):
    # one G (that of the mean field): what the q = 0 term adds to the local Sigma_GW is what it adds to Sigma_dc through
    # W_loc
    Sigma_gw, Sigma_dc = {}, {}
    for div in (div_treatment, "ignore_g0"):
        folder = copy_of_start(mpi, svo, "dc", div)
        gloc_params = {"outdir": folder, "prefix": PREFIX, "greens_func_source": "scf", "greens_func_iteration": 0}
        G_t = coqui.downfold_local_gf(svo["thc"].mf(), gloc_params, projector_info=svo["proj_info"])[1]
        W_t = coqui.downfold_coulomb(
            svo["thc"], {**gloc_params, "screen_type": "rpa", "div_treatment": div, "output_in_tau": True, **SYMMETRY},
            projector_info=svo["proj_info"])[1]
        Sigma_dc[div] = weiss.eval_gw_dc_t(G_t, weiss.chemistry_to_product_basis(W_t))[:, 0]
        Sigma_gw[div] = local_sigma(folder, svo["proj_info"])
        mpi.barrier()
    difference = Sigma_gw[div_treatment] - Sigma_gw["ignore_g0"]
    assert np.linalg.norm(difference) > 1e-3 * np.linalg.norm(Sigma_gw["ignore_g0"])
    error = rel(Sigma_dc[div_treatment] - Sigma_dc["ignore_g0"], difference)
    print(f"q = 0 term, {div_treatment}: relative difference {error:.2e}")
    assert error < 1e-3


def test_run_refusals(mpi, svo):
    folder = copy_of_start(mpi, svo, "density")
    with pytest.raises(ValueError, match="needs impurity_solver"):
        run(mpi, svo, folder, None)
    with pytest.raises(ValueError, match="only with"):
        scf_driver.run_gw_edmft(svo["thc"], t2g_embedding(), params=gw_edmft_params(folder, CTSEG_CYCLES),
                                proj_info=svo["proj_info"], impurity_solver=print)


def test_weiss_kp_grid(mpi, svo, monkeypatch):
    # G_loc of the Weiss field on a denser k mesh: that of CoQuí on the GW mesh, everything of the double counting stays
    iaft = IAFT.from_coqui_chkpt(f"{svo['start']['gygi']}/{PREFIX}.mbpt.h5", verbose=False)
    gloc_params = {"outdir": svo["start"]["gygi"], "prefix": PREFIX, "greens_func_source": "scf", "greens_func_iteration": 1}
    default = scf_driver._local_greens_functions(svo["thc"].mf(), gloc_params, svo["proj_info"], iaft, None)
    same_mesh = scf_driver._local_greens_functions(svo["thc"].mf(), gloc_params, svo["proj_info"], iaft, (2, 2, 2))
    for name, a, b in zip(("Hloc", "Gloc_t", "Gloc_w"), same_mesh, default):
        assert rel(a, b) < 1e-12, name
    Hloc, Gloc_t, Gloc_w = scf_driver._local_greens_functions(svo["thc"].mf(), gloc_params, svo["proj_info"], iaft,
                                                              (4, 4, 3))
    assert np.array_equal(Gloc_t, default[1])
    assert rel(Gloc_w, default[2]) > 1e-3
    # Hloc - default is -dmu times the unit matrix
    shift = Hloc - default[0]
    assert np.linalg.norm(shift - shift[0, 0, 0] * np.eye(3)) < 1e-12 and abs(shift[0, 0, 0]) > 1e-6

    # Delta(iw) = iw - Hloc - G_loc^-1 goes to zero at large w with the Hloc of its mesh
    wn = np.asarray(iaft.wn_mesh('f'))
    top = int(np.argmax(wn))
    iw = 1j * np.pi / iaft.beta * wn[top] * np.eye(3)
    Delta = iw - Hloc - np.linalg.inv(Gloc_w[top])
    Delta_gw = iw - default[0] - np.linalg.inv(default[2][top])
    assert np.linalg.norm(Delta - Delta_gw) < 0.1 * abs(shift[0, 0, 0]) * np.sqrt(3)

    # through run_gw_edmft: G_loc of the dense mesh enters the Weiss field, G_loc(tau) of the double counting does not
    results = {}
    for name, grid in (("one", None), ("two", 4)):
        folder = copy_of_start(mpi, svo, name)
        solver = DoubleCountingSolver(monkeypatch)
        run(mpi, svo, folder, solver, edmft={"weiss_kp_grid": grid})
        monkeypatch.undo()
        results[name] = (solver.calls[0], last_results(folder, "inputs"))
    (call, inputs), (call_dense, inputs_dense) = results["one"], results["two"]
    assert rel(call_dense["delta_iw"], call["delta_iw"]) > 1e-3
    for key in ("Gloc_t/0", "Wloc_t", "u_weiss_iw"):
        assert rel(inputs_dense[key], inputs[key]) < 1e-12, key


def test_weiss_kp_grid_refusals(mpi, svo):
    from coqui.dmft.weiss_kmesh import lattice_h_eff
    folder = copy_of_start(mpi, svo, "density")
    for grid in (0, [4, 4], 2.5, 1, [4, 4, 1]):
        params = gw_edmft_params(folder, CTSEG_CYCLES, edmft={"weiss_kp_grid": grid})
        with pytest.raises(ValueError, match="weiss_kp_grid"):
            scf_driver.run_gw_edmft(svo["thc"], t2g_embedding(), params=params, proj_info=svo["proj_info"])
    # a k mesh without Gamma
    checkpoint = f"{folder}/{PREFIX}.mbpt.h5"
    iaft = IAFT.from_coqui_chkpt(checkpoint, verbose=False)
    proj_info = dict(svo["proj_info"])
    proj_info["kpts_w90"] = np.asarray(proj_info["kpts_w90"]) + 0.25
    mpi.barrier()    # all ranks have read the file
    if mpi.root():
        with h5py.File(checkpoint, "r+") as f:
            f["system/kpoints_crys"][...] += 0.25
    mpi.barrier()
    with pytest.raises(ValueError, match="Gamma-centered"):
        lattice_h_eff(checkpoint, "scf/iter1", proj_info, iaft)
