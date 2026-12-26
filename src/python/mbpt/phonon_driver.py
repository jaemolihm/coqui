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

Phonon linear response from CoQuí's own bare phonon vertex.

Thin wrapper of methods::run_phonon_calc: the 3 n_atom perturbations g_{kappa alpha}(q) are built in C++ and solved
in one batch, by run_lr (efield=False) or inside the run_lr_efield phases at q = 0 (efield=True).
"""

import json

import numpy as np

from .efield_driver import read_efield_results
from .mbpt_driver import _full_bz_h_int

_METHODS = ("none", "Hartree", "HF", "GW0", "GW")


def run_phonon(params, h_int, q_vec, method, efield=False, hessian="none",
               max_iter=50, tol=1e-8, fix_density=False, iter_alg=None,
               precond_method="none", precond_tol=None, precond_max_iter=None,
               reuse_W=False, recompute_W=None, screened_interaction_file=None,
               save_DeltaG=False, nbnd_save=None, tr_pairing=None, w_irrep_blocks=None, thc_symmetry=False,
               response_div_treatment=None, perturbation_symmetry=None, save_response=True):
    r"""
    Phonon linear response at wavevector q: the 3 n_atom bare phonon perturbations solved in one batch.

    The perturbation of mode m = 3 kappa + alpha (atom kappa, Cartesian direction alpha) is the bare vertex
    g_m(q) = <phi_{k+q}| dV_ion/du_m |phi_k> of ``coqui.compute_bare_eph_vertex`` (local + nonlocal), built in C++ from
    the mean field. The basis is the fixed band basis of the mean field: no IBC (delta X), so this is the electronic
    part of the force constants in that basis. On a plain QE band basis it converges slowly with the number of bands
    and breaks the acoustic sum rule; the production route is the augmented basis.

    Output (``<output>.mbpt.h5``, which must exist), the same for either ``efield``. The groups ``linear_response/``
    and ``linear_response_efield/`` of any earlier run_lr, run_lr_efield or run_phonon call are deleted right before
    the first result is written (a rejected or aborted run leaves the file as it was), so
    the file holds this run's results only (the default output is the ground-state checkpoint: pass ``output`` to
    keep earlier results):

    * ``linear_response/mode{m+1}``: the per-mode datasets of run_lr (DeltaDm, DeltaF, DeltaG if ``save_DeltaG``,
      DeltaSigma, Delta_mu, niter, ...), m = 3 kappa + alpha. With ``save_response=False`` without DeltaDm, DeltaF
      and DeltaSigma (``read_lr_output`` needs DeltaDm and cannot read such a file).
    * ``linear_response/``: if ``hessian`` is not "none", the (3 n_atom, 3 n_atom) phonon x phonon hessian datasets of
      run_lr (``hessian``, ``hessian_call_index`` = m, ``hessian_herm_dev``; with "symmetric" also ``hessian_sym``
      and the other stationary datasets). H[l, p] = Tr(g_l, DeltaDm_p), spin and k-weights included: the electronic
      part of the force constants only; the ionic, <d^2 V_ion> and LO-TO terms stay with the caller.

    Parameters
    ----------
    params : dict
        ``prefix`` of the ground-state checkpoint and optionally ``output`` (default prefix, an existing .mbpt.h5),
        ``input_type``, ``input_iter``, ``h0_source``, as run_lr.
    h_int : ThcCoulomb
        THC Coulomb integrals of a full-BZ, nspin = 1, npol = 1 mean field with the radial pseudopotential data of the
        bare vertex (``vloc_radial``, ``z_valence``). With ``efield`` also the velocity matrix ``Orbitals/v0_skxij``.
        With a symmetry-reduced ground state pass the in-memory view
        ``h_int.full_bz_view(mf.full_bz_view())`` with ``recompute_W=True`` (required whenever W is read: a GW kernel
        or HSEX); no unfolded h5 file is written. See run_lr for the restrictions of a view.
    q_vec : array_like (3,)
        Phonon wavevector in crystal coordinates; must be 0 with ``efield``.
    method : {"none", "Hartree", "HF", "GW0", "GW", "HSEX"}
        Kernel ladder rung, as run_lr ("HSEX" only with ``efield=False``). The block is the exact derivative of the
        checkpoint's ground-state map only for "none" on a bare-G0 checkpoint, "HF" on HF and "GW" on scGW. Other pairs
        (GW0 on scGW, Hartree on HF) run, with a log line, and are not that derivative.
    efield : bool
        False (default): the run_lr path, unchanged, for any q; every other argument goes to run_lr. True (q = 0 only):
        the run_lr_efield phases with the phonon modes in the A2 hessian batch, which also writes
        ``linear_response_efield/`` (eps_inf, Z_el, Z_star, Z_ph_*, Z_sym_*; see run_lr_efield) and returns it. The mean
        field must carry v0. ``fix_density`` (must be False: A2 runs at fixed mu) and ``precond_method`` /
        ``precond_tol`` / ``precond_max_iter`` (must be "none" / unset: the HSEX preconditioner is chosen by the driver
        for a kernel with a Sigma) are rejected otherwise; ``method``, ``max_iter``, ``tol``, ``iter_alg``,
        ``reuse_W``, ``recompute_W`` and ``screened_interaction_file`` go to the run_lr_efield phases, ``hessian``,
        ``save_DeltaG`` and ``nbnd_save`` to the phonon-mode output.
        With ``efield=False`` the phonon block differs between ``fix_density`` True and False: on the Si fixture of
        lr_tests (HF, q = 0, tol 1e-10) by ||dH|| / ||H|| = 2.1e-7 for both ``hessian`` and ``hessian_sym``.
    hessian : {"none", "plain", "symmetric"}
        Phonon-block datasets to write, as run_lr's ``hessian``. "symmetric" costs one extra Dyson solve per phonon
        mode; "none" and "plain" cost none (with ``efield``, the three field modes always get theirs).
    thc_symmetry : bool
        Use the symmetry among the THC points (default False), as run_lr: pass the THC and ground state of a symmetry-reduced
        (IBZ) mean field, both made with ``thc_symmetry=True``. ``h_int`` is replaced by its full-BZ view in memory,
        ``recompute_W`` is on and, with ``efield=False``, ``perturbation_symmetry`` is taken where it can be and, for
        method "GW", ``w_irrep_blocks`` is on, and ``tr_pairing`` on the full BZ. An option given explicitly wins.
    max_iter, tol, fix_density, iter_alg, precond_method, precond_tol, precond_max_iter, reuse_W, recompute_W,
    screened_interaction_file, save_DeltaG, nbnd_save, tr_pairing, w_irrep_blocks
        Forwarded to run_lr; see run_lr. ``tr_pairing`` (ΔW on the TR-pair representatives, ΔΠ and ΔΣ on half of the pivot pairs) needs ``efield=False``.
    response_div_treatment : str or None
        Divergence treatment of the response head Δε⁻¹ at q = 0, for method "GW" (default None: that of the ground state).
        See run_lr, and run_lr_efield for ``efield=True``.
    perturbation_symmetry : bool or None
        As run_lr (default None: thc_symmetry; True needs thc_symmetry=True; with fractional translations the partner
        path needs q = 0). With ``efield=True`` the phonon modes are solved on the full BZ, and True is rejected.
    save_response : bool
        Write the per-mode response arrays DeltaDm, DeltaF and DeltaSigma (default True). False: they are not written;
        the hessian, niter and the other datasets are unchanged.

    Returns
    -------
    (niter, Delta_mu) : two arrays of length 3 n_atom, one entry per phonon mode m = 3 kappa + alpha (iterations of its
    solve, and its Delta_mu, which is 0 with ``efield=True``). With ``efield=True`` a third element: the dict of
    ``linear_response_efield/``.
    """
    if method not in _METHODS + (() if efield else ("HSEX",)):
        raise ValueError(f"run_phonon: method must be one of {_METHODS + (() if efield else ('HSEX',))}, "
                         f"got {method!r}.")
    if "prefix" not in params:
        raise ValueError("run_phonon: params must contain 'prefix'.")
    if hessian not in ("none", "plain", "symmetric"):
        raise ValueError(f"run_phonon: hessian must be one of 'none', 'plain', 'symmetric', got {hessian!r}.")
    if recompute_W and screened_interaction_file is not None:
        raise ValueError("run_phonon: screened_interaction_file and recompute_W are mutually exclusive.")
    if perturbation_symmetry and not thc_symmetry:
        raise ValueError("run_phonon: perturbation_symmetry=True needs thc_symmetry=True (the THC of the symmetry-reduced mean field).")
    if perturbation_symmetry and efield:
        raise ValueError("run_phonon: perturbation_symmetry is not available with efield=True (the efield phases do not solve "
                         "the phonon modes on partners).")
    if thc_symmetry:
        h_int = _full_bz_h_int(h_int, "run_phonon")
    # thc_symmetry sets the options that are not given (C++ sets tr_pairing and perturbation_symmetry, which depend on the
    # path); the ΔW options exist for the full kernel outside the efield phases
    w_irrep_blocks = (thc_symmetry and method == "GW" and not efield) if w_irrep_blocks is None else w_irrep_blocks
    recompute_W = (thc_symmetry and screened_interaction_file is None) if recompute_W is None else recompute_W
    if w_irrep_blocks and efield:
        raise ValueError("run_phonon: w_irrep_blocks is not available with efield=True (the efield phases do not forward it; "
                         "run_lr_efield with perturbation_symmetry=True applies W blocks itself).")
    if tr_pairing and efield:
        raise ValueError("run_phonon: tr_pairing is not available with efield=True (the efield phases do not forward it).")
    from coqui._lib.mbpt_module import run_phonon as run_phonon_cpp

    iter_alg = dict(iter_alg or {})
    for key, cast in (("alg", str), ("mixing", float), ("max_subsp_size", int), ("diis_warmup", int)):
        if key in iter_alg:
            iter_alg[key] = cast(iter_alg[key])

    phonon_params = dict(params)
    phonon_params.update(method=str(method), efield=bool(efield), lr_hessian=hessian, max_iter=int(max_iter),
                         tol=float(tol), fix_density=bool(fix_density), iter_alg=iter_alg,
                         precond_method=str(precond_method), reuse_W=bool(reuse_W), recompute_W=bool(recompute_W),
                         save_DeltaG=bool(save_DeltaG), save_response=bool(save_response))
    if tr_pairing is None:  # unset: chosen in C++; a key of params does not count
        phonon_params.pop("tr_pairing", None)
    else:
        phonon_params["tr_pairing"] = bool(tr_pairing)
    # run_lr_efield_calc, on the view made above, rejects the w_irrep_blocks key (with efield it is rejected above) and
    # would read thc_symmetry as that of a symmetry-reduced input
    if not efield:
        phonon_params["w_irrep_blocks"] = bool(w_irrep_blocks)
        phonon_params["thc_symmetry"] = bool(thc_symmetry)
    if perturbation_symmetry is not None:
        phonon_params["perturbation_symmetry"] = bool(perturbation_symmetry)
    if screened_interaction_file is not None:
        phonon_params["screened_interaction_file"] = str(screened_interaction_file)
    if response_div_treatment is not None:
        phonon_params["response_div_treatment"] = str(response_div_treatment)
    if precond_tol is not None:
        phonon_params["precond_tol"] = float(precond_tol)
    if precond_max_iter is not None:
        phonon_params["precond_max_iter"] = int(precond_max_iter)
    if nbnd_save is not None:
        phonon_params["nbnd_save"] = int(nbnd_save)

    niter, delta_mu = run_phonon_cpp(json.dumps(phonon_params), h_int, np.asarray(q_vec, dtype=np.float64))
    if efield:
        return niter, delta_mu, read_efield_results(params, "run_phonon")
    return niter, delta_mu
