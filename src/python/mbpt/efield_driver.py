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
                  screened_interaction_file=None, born_charges=False, field_from_z=False, field_ibz=False, w_irrep_blocks=False,
                  field_time_reversal=False, field_forward_cache_gib=0, field_shared_w=False, parent_h_int=None,
                  response_div_treatment=None, field_symmetry_diagnostics=False):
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
        (3 n_atom, nk, nb, nb) is held on rank 0 only (it is read by the contraction there), with ``field_ibz`` at the
        star representatives only (the other k follow by symmetry); building it peaks at about
        twice that size. This is the cheap path: no phonon solves (``run_phonon(efield=True)`` is the route to the
        phonon modes, Z_ph and Z_sym).

    field_from_z : bool
        If True, solve the field along z only (four solves instead of eight) and obtain the x and y directions from
        the point group of the mean field: ``eps_inf`` and the other (3, 3) tensors are the isotropic zz value times
        delta_ab, and the Born charges of the x, y fields are those of z rotated by the operations that map z to
        +-x, +-y (averaged over them, with the atoms mapped). Valid for a cubic point group; it needs the mean-field
        file written by ``mean_field.unfold_mf`` with ``store_parent_symmetry=True``, and (for GW, whose ΔW rung reads the response head) a ground state whose
        ``div_treatment`` carries the ``_closed`` suffix, or is ``gygi_average`` or ``ignore_g0``: the head of the
        response to a field along z is otherwise not the rotation of that along x (checked in C++). The result differs from the eight-solve run by the asymmetry of the
        LR operator under the point group, set by the THC fit. ``niter`` and ``trace_GE_rel`` are zero for the directions
        not solved. Not available in ``run_phonon(efield=True)``.

    w_irrep_blocks : bool
        With GW, project equilibrium W into little-group blocks and retain all
        response blocks. Requires closed pivots and parent symmetry. A field
        solve may split frequencies across ranks to keep whole pivot matrices.
        If the products still require distributed pivot tiles they run densely.
        A W leg with relative off-block norm above 1e-7 also uses the dense
        product. Default False.

    field_time_reversal : bool
        Extend the field_ibz stars by time reversal. The velocity is odd and
        the electric response is even. The corresponding input checks must pass.

    field_forward_cache_gib : int
        Maximum GiB for the forward ΔG data reused from Π in Σ during one
        kernel call. Zero disables reuse (default). Values 1 through 64
        require full GW and field_time_reversal=True. Single-host compact
        field layouts reuse the data if it fits, otherwise Σ recomputes it.
        Allow separate headroom for the rest of the calculation.

    field_shared_w : bool
        Opt in to node-shared W transforms for full GW. Requires field_time_reversal
        and w_irrep_blocks. Unsupported layouts retain the distributed transforms.
        The shared workspace has a separate 64 GiB limit. Default False.

    response_div_treatment : str or None
        Divergence treatment of the response head only (Δε⁻¹ in the ΔW rung of GW, and the head term of ΔΣ that
        multiplies G). The equilibrium head (ε⁻¹ of W_c, in ΔG W_c and the HSEX preconditioner) always uses the
        ``div_treatment`` of the checkpoint. With ``field_from_z`` the response value must be point-group invariant
        (see ``field_from_z``); a ``metal`` treatment is rejected for either head. None (default): the response head
        uses the checkpoint value, and the result is that of a run without the option.

    field_symmetry_diagnostics : bool
        Opt in to the Hermiticity / reality / T_d-invariance log lines ("field_sym_diag") of the field kernels, which
        measure ||A - A^dag||/||A|| and ||Im X_R||/||X_R|| of dG, dPi, dW, dSigma, G^R, W^R once per solve and the
        invariance of the sources under the parent point group. Requires field_ibz. Costs time; results unchanged.
        Default False.

    field_ibz : bool
        Use unitary spatial stars for the z-field GCR solve. Requires field_from_z,
        a single spin channel, closed pivots and a spatially covariant checkpoint.
        Checks the overlap, F, self-energy, G, response sources and the bare Z
        and screened W matrices used in the calculation. A failed symmetry
        check stops the calculation. Full GW can keep ΔΠ and ΔW on representative
        q points. For a split pivot tile, the self-energy gathers the required
        symmetry images from one shared τ slice at a time.

        Eligible HSEX runs with recompute_W=True and reuse_W=False evaluate
        and check equilibrium W at every q in batches. This path keeps frequency
        matrices for representative q points, the static HSEX slice and the
        real-space W columns needed by the self-energy. Other layouts use the
        standard W setup. The log identifies the batched path with
        "streamed equilibrium W complete". Default False.

    Returns
    -------
    dict
        The datasets of ``linear_response_efield/`` of ``<output>.mbpt.h5``, the same on every rank: ``eps_inf``,
        ``chi2`` (3, 3); its terms ``chi2_GE_sym``, ``chi2_GE_plain``, ``chi2_vGpvGp``, ``chi2_Sigma2``; the
        diagnostics ``herm_plain``, ``herm_sym``, ``herm_M``, ``eps_inf_imag_max``, ``trace_G_half_beta``
        (max |tr G(beta/2)| of the ground state: an amplitude, the square root of the thermal occupation),
        ``kappa_bar``, ``dkappa_dmu``, ``DeltaDm_Gp_rel``, ``B_minus_S_rel``, ``trace_GE_rel`` (3,), ``niter`` (8,); and
        ``method``, ``tol``, ``precond_method`` ("HSEX" or "none"). With ``born_charges``:
        ``Z_el``, ``Z_star`` (n_atom, 3, 3), ``Z_sum_rule`` (3, 3) = sum over atoms of Z_star (zero for the exact Z*), and
        ``Z_el_imag_max`` (max |Im| of the complex trace).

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

    if isinstance(field_forward_cache_gib, bool) or not isinstance(field_forward_cache_gib, (int, np.integer)):
        raise TypeError("field_forward_cache_gib must be an integer.")
    if not 0 <= field_forward_cache_gib <= 64:
        raise ValueError("field_forward_cache_gib must be in [0,64].")
    if field_forward_cache_gib and (method != "GW" or not field_time_reversal):
        raise ValueError("Forward ΔG caching requires GW and field_time_reversal=True.")

    if not isinstance(field_shared_w, (bool, np.bool_)):
        raise TypeError("field_shared_w must be a boolean.")
    if field_shared_w and (method != "GW" or not field_time_reversal or not w_irrep_blocks):
        raise ValueError("field_shared_w requires GW, field_time_reversal and w_irrep_blocks.")
    if parent_h_int is not None:
        if not isinstance(parent_h_int, type(h_int)):
            raise TypeError("parent_h_int must be a ThcCoulomb instance.")
        if method not in ("GW0", "GW") or not (recompute_W and not reuse_W and field_ibz and w_irrep_blocks):
            raise ValueError("parent_h_int requires method in ('GW0', 'GW'), recompute_W=True, "
                             "reuse_W=False, field_ibz=True, and w_irrep_blocks=True.")

    efield_params = dict(params)
    if not isinstance(field_symmetry_diagnostics, (bool, np.bool_)):
        raise TypeError("field_symmetry_diagnostics must be a boolean.")
    if field_symmetry_diagnostics and not field_ibz:
        raise ValueError("field_symmetry_diagnostics requires field_ibz=True.")
    efield_params["field_symmetry_diagnostics"] = bool(field_symmetry_diagnostics)
    efield_params["field_shared_w"] = bool(field_shared_w)
    efield_params["field_forward_cache_gib"] = int(field_forward_cache_gib)
    efield_params["method"] = method
    efield_params["max_iter"] = int(max_iter)
    efield_params["tol"] = float(tol)
    efield_params["iter_alg"] = dict(iter_alg or {})
    efield_params["reuse_W"] = bool(reuse_W)
    efield_params["recompute_W"] = bool(recompute_W)
    efield_params["born_charges"] = bool(born_charges)
    efield_params["field_from_z"] = bool(field_from_z)
    efield_params["field_ibz"] = bool(field_ibz)
    efield_params["field_time_reversal"] = bool(field_time_reversal)
    efield_params["w_irrep_blocks"] = bool(w_irrep_blocks)
    if screened_interaction_file is not None:
        efield_params["screened_interaction_file"] = str(screened_interaction_file)
    if response_div_treatment is not None:
        efield_params["response_div_treatment"] = str(response_div_treatment)

    from coqui._lib.mbpt_module import run_lr_efield as run_lr_efield_cpp
    if parent_h_int is not None:
        run_lr_efield_cpp(json.dumps(efield_params), h_int, parent_h_int)
    else:
        run_lr_efield_cpp(json.dumps(efield_params), h_int)

    return read_efield_results(params, "run_lr_efield")


def read_efield_results(params, caller):
    """
    The datasets and attributes of ``linear_response_efield/`` of ``<output>.mbpt.h5`` as a dict, the same on every
    rank.

    Called by run_lr_efield and run_phonon (efield=True) after their C++ run, with their name as ``caller``; rank 0
    reads the group and a failure there becomes a verdict for every rank.
    """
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
        raise RuntimeError(f"{caller}: reading back linear_response_efield/ failed: {payload[1]}")
    return payload[1]
