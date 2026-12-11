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

Electronic dielectric tensor from linear response at Q = 0.

Thin wrapper of methods::run_lr_efield_calc: eight Q = 0 LR solves on one self-consistent ground state give
chi2 = chi_bar^(2) and eps_inf = delta - 4 pi Re chi2 (see the C++ docstring for the three phases and the equations).
"""

import json

import h5py
import numpy as np
from mpi4py import MPI

from .lr_driver import _as_complex

_METHODS = ("none", "Hartree", "HF", "GW0", "GW")


def run_lr_efield(params, h_int, method="GW0", max_iter=50, tol=1e-8, iter_alg=None,
                  reuse_W=False, recompute_W=False,
                  screened_interaction_file=None, born_charges=False, born_charges_phonon=False):
    r"""
    Electronic dielectric tensor eps_inf of an insulator from Q = 0 LR solves.

        eps_inf_ab = delta_ab - 4 pi Re chi2_ab,   chi2 = <G^E_a, V^E_b> + (1/4) Tr[v_a G' v_b G']
                                                          + (1/4) Tr[Sigma'' G v_a G v_b G],

    symmetrized in (a, b), with the field source V^E_a = -(i/2)(v_a G B - B G v_a), B = S - Sigma', G' = -G B G.
    v_a is the velocity matrix of the mean field (pw2coqui ``add_velocity``) dressed by the kernel without its Hartree
    rung. The Hartree rung of ``method`` enters through B and G^E (the macroscopically unscreened response).

    Parameters
    ----------
    params : dict
        ``prefix`` of the ground-state checkpoint and optionally ``output`` (default prefix), ``input_type``,
        ``input_iter``, ``h0_source``, as run_lr.
    h_int : ThcCoulomb
        THC Coulomb integrals of a full-BZ, npol = 1 mean field that carries ``Orbitals/v0_skxij``.
    method : {"none", "Hartree", "HF", "GW0", "GW"}
        Kernel ladder rung. The ground state must have the self-energy of the rung: Sigma = 0 for
        none/Hartree/HF, the GW Sigma for GW0 and GW (checked in C++). "GW" is the full kernel
        K = K^H + K^X + K^W with dW = W dPi W: the G' and G^E_a solves use K, the v_a and Sigma'' solves
        use K^X at fixed W (K^W, and the Hartree rung, are left out of them). "GW0" omits K^W from all solves.
    max_iter, tol, iter_alg
        LR SCF iterations, tolerance and accelerator of every solve, as run_lr. The solves of GW0 and GW are
        preconditioned by HSEX (run_lr's ``precond_method``, default tolerance and sweeps) unless the accelerator
        is DIIS, which cannot take a preconditioner; the preconditioner changes the rate, not the answer.
    reuse_W, recompute_W, screened_interaction_file
        As run_lr. The W operands are loaded and built once and read by the three phases: one W for GW0 and two W
        for GW (W_full is kept through phase X), whether W is read from file, recomputed or reused. With ``reuse_W``
        the operands kept by an earlier run_lr or run_lr_efield call are reused if they hold what this call needs,
        else they are rebuilt, and the operands of this call stay cached for the next call
        (``release_lr_W_cache()`` drops them); without ``reuse_W`` the W of this call is released at its end and a W
        kept by an earlier call is neither read nor changed.

    born_charges : bool
        If True, also compute the Born effective charges from the same G^E_a solves,

            Z*_{kappa,ab} = Z_kappa delta_ab + Z^el_{kappa,ab},   Z^el_{kappa,ab} = -Omega <delta_{kappa b} H0, G^E_a>
                          = -sum_k w_k spin Tr[g^k_{kappa b} drho^{E,k}_a],

        with a the field direction (the A2 mode), b the displacement direction, kappa the atom, Z_kappa the valence
        charge of its species (``Hamiltonian/ncpp/z_valence``) and
        g^k_{kappa b}[m, n] = <phi_mk| dV_ion/du_{kappa b} |phi_nk>
        the bare e-ph vertex at q = 0 (that of ``coqui.compute_bare_eph_vertex``, local + nonlocal), in Hartree/bohr.
        The layout is (n_atom, a, b), the force on atom kappa along b per unit field along a. Needs nspin = 1 and the
        ``vloc_radial`` and ``z_valence`` data of the mean-field h5 (both checked before the solves). The bare vertex
        (3 n_atom, nk, nb, nb) is held on rank 0 only (it is read by the contraction there); building it peaks at about
        twice that size. This is the cheap path: no phonon solves.
    born_charges_phonon : bool
        Implies ``born_charges`` (``Z_el``, ``Z_star``, ``Z_sum_rule``, ``Z_el_imag_max`` are written too). Also solves
        the 3 n_atom phonon modes at Gamma (static source delta_{kappa b} H0 = g_{kappa b}, no dynamic source) in the
        same hessian batch as the three field modes, and writes the other two forms of the Born charge next to
        ``Z_el`` (same layout (n_atom, a, b) and sign convention, a the field direction):

            Z_E^el   = -Re H[(kappa b), a]       = -Omega <delta_{kappa b} H0, G^E_a>
                (``Z_el``, the existing contraction)
            Z_ph^el  = -Re H_plain[a, (kappa b)] = -Omega <V^E_a, delta_{kappa b} G>   (``Z_ph_el``)
            Z_sym^el = -Re H_sym[(kappa b), a]   = the stationary estimate of Z_E^el   (``Z_sym_el``)

        with H the LR free-energy hessian over the modes (field a, phonon (kappa b)). ``Z_el`` is the value of
        eq. Zstar of the note. Z_sym converges to it for any kernel (error bilinear in the two solve errors for a
        self-adjoint kernel, linear in the field-solve error for GW). Z_ph equals it only if the kernel is
        self-adjoint under the hessian pairing: method none/Hartree/HF/GW0, not GW (the Q = 0 K^W term, issue #141),
        so only ``Z_ph_el - Z_el`` measures that asymmetry. Cost: 3 n_atom more full-kernel solves (no extra Dyson
        solves: only the three field columns are stationary), the bare vertex held node-shared (one copy per node),
        and the hessian's Sigma/G omega stores grow from 3 to 3 + 3 n_atom modes. eps_inf and every other output are unchanged.

    Returns
    -------
    dict
        The datasets of ``linear_response_efield/`` of ``<output>.mbpt.h5``, the same on every rank: ``eps_inf``,
        ``chi2`` (3, 3); its terms ``chi2_GE_sym``, ``chi2_GE_plain``, ``chi2_vGpvGp``, ``chi2_Sigma2``; the
        diagnostics ``herm_plain``, ``herm_sym``, ``herm_M``, ``eps_inf_imag_max``, ``trace_G_half_beta``
        (max |tr G(beta/2)| of the ground state: an amplitude, the square root of the thermal occupation),
        ``kappa_bar``, ``dkappa_dmu``, ``DeltaDm_Gp_rel``, ``B_minus_S_rel``, ``trace_GE_rel`` (3,), ``niter`` (8,); and
        ``method``, ``tol``, ``precond_method`` ("HSEX" or "none"). With ``born_charges`` (or ``born_charges_phonon``):
        ``Z_el``, ``Z_star`` (n_atom, 3, 3), ``Z_sum_rule`` (3, 3) = sum over atoms of Z_star (zero for the exact Z*), and
        ``Z_el_imag_max`` (max |Im| of the complex trace). With ``born_charges_phonon``: ``Z_ph_el``, ``Z_sym_el``,
        ``Z_ph_star``, ``Z_sym_star`` (n_atom, 3, 3) and ``Z_ph_sum_rule``, ``Z_sym_sum_rule`` (3, 3).

    Notes
    -----
    A velocity matrix written before ``unfold_wfc`` rotated the orbitals of a nosym run belongs to other orbitals
    than the ones the mean field holds now; the file cannot tell, so regenerate v0 after any such rewrite.
    """
    if method not in _METHODS:
        raise ValueError(f"run_lr_efield: method must be one of {_METHODS}, got {method!r}.")
    if "prefix" not in params:
        raise ValueError("run_lr_efield: params must contain 'prefix'.")
    if screened_interaction_file is not None and recompute_W:
        raise ValueError("run_lr_efield: screened_interaction_file and recompute_W are mutually exclusive.")

    efield_params = dict(params)
    efield_params["method"] = method
    efield_params["max_iter"] = int(max_iter)
    efield_params["tol"] = float(tol)
    efield_params["iter_alg"] = dict(iter_alg or {})
    efield_params["reuse_W"] = bool(reuse_W)
    efield_params["recompute_W"] = bool(recompute_W)
    efield_params["born_charges"] = bool(born_charges)
    efield_params["born_charges_phonon"] = bool(born_charges_phonon)
    if screened_interaction_file is not None:
        efield_params["screened_interaction_file"] = str(screened_interaction_file)

    from coqui._lib.mbpt_module import run_lr_efield as run_lr_efield_cpp
    run_lr_efield_cpp(json.dumps(efield_params), h_int)

    # Rank 0 reads the group back; a failure there becomes a verdict for every rank.
    comm = MPI.COMM_WORLD
    payload = None
    if comm.Get_rank() == 0:
        try:
            out_file = str(params.get("output", params["prefix"])) + ".mbpt.h5"
            with h5py.File(out_file, "r") as f:
                grp = f["linear_response_efield"]
                result = {k: _as_complex(grp[k]) for k in grp.keys()}
                result.update({k: (v.decode() if isinstance(v, bytes) else v) for k, v in grp.attrs.items()})
            payload = ("ok", result)
        except Exception as exc:                                      # noqa: BLE001
            payload = ("error", f"{type(exc).__name__}: {exc}")
    payload = comm.bcast(payload, root=0)
    if payload[0] != "ok":
        raise RuntimeError(f"run_lr_efield: reading back linear_response_efield/ failed: {payload[1]}")
    return payload[1]
