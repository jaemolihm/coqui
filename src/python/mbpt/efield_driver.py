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

Thin wrapper of methods::run_lr_efield_calc: eight Q = 0 LR solves (four with field_ibz) on one self-consistent ground state give
chi2 = chi_bar^(2) and eps_inf = delta - 4 pi Re chi2 (see the C++ docstring for the three phases and the equations).
"""

import json

import h5py
import numpy as np
from mpi4py import MPI

from .lr_driver import _as_complex

_METHODS = ("none", "Hartree", "HF", "GW0", "GW")
# Options of earlier versions that field_ibz now chooses itself (or, for parent_h_int, that no longer exist)
_REMOVED_OPTIONS = ("field_from_z", "field_time_reversal", "w_irrep_blocks", "field_shared_w", "field_forward_cache_gib",
                    "field_symmetry_diagnostics", "parent_h_int")


def run_lr_efield(params, h_int, method="GW0", max_iter=50, tol=1e-8, iter_alg=None,
                  reuse_W=False, recompute_W=None,
                  screened_interaction_file=None, born_charges=False, field_ibz=None, response_div_treatment=None,
                  thc_symmetry=False, **removed_options):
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
        THC Coulomb integrals of a full-BZ, npol = 1 mean field that carries ``Orbitals/v0_skxij`` (with
        ``field_ibz``: of its symmetry-reduced counterpart). With a symmetry-reduced ground state of any crystal system pass
        the in-memory view ``h_int.full_bz_view(mf.full_bz_view())`` with ``recompute_W=True`` (required for GW0 and GW): the
        IBZ checkpoint is expanded in memory and no unfolded h5 file is written; the three field directions are solved on
        the full BZ.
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

    response_div_treatment : str or None
        Divergence treatment of the response head only (Δε⁻¹ in the ΔW rung of GW, and the head term of ΔΣ that
        multiplies G). The equilibrium head (ε⁻¹ of W_c, in ΔG W_c and the HSEX preconditioner) always uses the
        ``div_treatment`` of the checkpoint. With ``field_ibz`` the response value must be point-group invariant
        (see ``field_ibz``); a ``metal`` treatment is rejected for either head. None (default): the response head
        uses the checkpoint value, and the result is that of a run without the option.

    thc_symmetry : bool
        Use the symmetry among the THC points (default False). With the THC and ground state of a symmetry-reduced (IBZ)
        mean field, both made with ``thc_symmetry=True``, it recomputes W and chooses the path, which is logged: ``field_ibz``
        where it is available (cubic point group, see its conditions below), else the full-BZ view of ``h_int`` in memory with
        the three field directions. Explicit ``field_ibz`` and ``recompute_W`` win. ``field_ibz`` for GW needs a
        point-group invariant response head, e.g. ``response_div_treatment="gygi_closed"``, and aborts without it;
        ``field_ibz=False`` selects the view.

    field_ibz : bool or None
        The symmetry path of cubic crystals (default None: chosen by ``thc_symmetry``, else off). With it, ``h_int`` and the mean field are the symmetry-reduced (IBZ)
        ones, made with closed pivots (the point group is that of the mean field), and the run uses their
        symmetry; the full-BZ input without ``field_ibz`` is the dense reference (eight solves). What it selects:

        * only the field along z is solved (four solves instead of eight): ``eps_inf`` and the other (3, 3) tensors are
          the isotropic zz value times delta_ab, and the Born charges of the x, y fields are those of z rotated by the
          operations that map z to +-x, +-y (averaged over them, atoms mapped);
        * the solves run on the stars of the spatial subgroup extended by time reversal (the A1 and Sigma'' solves on
          the stars of the whole parent group);
        * the equilibrium W is solved on the parent IBZ q points and, for GW, kept in little-group irrep blocks;
        * the forward dG of the Pi leg is reused by Sigma (one host, compact field layout, full GW), and the W transforms
          share one node-memory arena (one host, full GW), each only if it fits in the free memory of the node, else
          the distributed or recomputing path runs; the decision is the same on all ranks and logged with the numbers.

        The error against the dense run is the asymmetry of the LR operator under the point group, set by the THC fit.
        Requires method GW0 or GW, ``recompute_W=True``, ``reuse_W=False``, the GCR accelerator, nspin = npol = 1, a
        non-augmented basis, symmorphic operations, a mean field reduced with time reversal, an in-core THC with closed
        pivots, a cubic point group and, for GW, a response head that is invariant under it (``div_treatment`` of the
        checkpoint, or ``response_div_treatment``, with the ``_closed`` suffix, or ``gygi_average`` or ``ignore_g0``).
        An input that does not qualify aborts before any
        solve with the reason. Not available in ``run_phonon(efield=True)``.

    removed_options
        ``field_from_z``, ``field_time_reversal``, ``w_irrep_blocks``, ``field_shared_w``, ``field_forward_cache_gib``,
        ``field_symmetry_diagnostics`` and ``parent_h_int`` were removed; passing one raises an error naming ``field_ibz``.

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
        ``Z_el_imag_max`` (max |Im| of the complex trace), and with ``field_ibz`` also ``Z_z_sym_rel`` =
        ‖Z_z - A_H(Z_z)‖ / ‖Z_el‖, the deviation of the ẑ rows of Z_el from their average over the operations with
        R ẑ = ±ẑ.

    Notes
    -----
    A velocity matrix written before ``unfold_wfc`` rotated the orbitals of a nosym run belongs to other orbitals
    than the ones the mean field holds now; the file cannot tell, so regenerate v0 after any such rewrite.
    """
    if method not in _METHODS:
        raise ValueError(f"run_lr_efield: method must be one of {_METHODS}, got {method!r}.")
    if "prefix" not in params:
        raise ValueError("run_lr_efield: params must contain 'prefix'.")
    for name in ("thc_symmetry", "field_ibz", "recompute_W"):
        if name in params:
            raise ValueError(f"run_lr_efield: pass {name} as a keyword argument, not in params.")
    if screened_interaction_file is not None and recompute_W:
        raise ValueError("run_lr_efield: screened_interaction_file and recompute_W are mutually exclusive.")

    for name in removed_options:
        if name in _REMOVED_OPTIONS:
            raise ValueError(f"run_lr_efield: '{name}' was removed; field_ibz=True selects the symmetry-reduced path "
                             f"and chooses its settings.")
        raise TypeError(f"run_lr_efield got an unexpected keyword argument '{name}'")

    efield_params = dict(params)
    efield_params["method"] = method
    efield_params["max_iter"] = int(max_iter)
    efield_params["tol"] = float(tol)
    efield_params["iter_alg"] = dict(iter_alg or {})
    efield_params["reuse_W"] = bool(reuse_W)
    efield_params["born_charges"] = bool(born_charges)
    efield_params["thc_symmetry"] = bool(thc_symmetry)
    if screened_interaction_file is not None:  # W of a file: thc_symmetry does not recompute it
        recompute_W = False
    if recompute_W is not None:
        efield_params["recompute_W"] = bool(recompute_W)
    if field_ibz is not None:
        efield_params["field_ibz"] = bool(field_ibz)
    if screened_interaction_file is not None:
        efield_params["screened_interaction_file"] = str(screened_interaction_file)
    if response_div_treatment is not None:
        efield_params["response_div_treatment"] = str(response_div_treatment)

    from coqui._lib.mbpt_module import run_lr_efield as run_lr_efield_cpp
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
