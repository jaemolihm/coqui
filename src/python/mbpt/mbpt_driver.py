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

import json
import warnings

from coqui._lib.mbpt_module import mbpt as mbpt_cxx


def _run_mbpt(solver_type, params, h_int,
             h_int_hf = None, h_int_hartree = None, h_int_exchange = None,
             *, projector_info = None, local_polarizabilities = None):
    args = [solver_type, json.dumps(params), h_int]

    if projector_info is not None:
        ## GW+EDMFT interface with optional local polarizabilities
        if local_polarizabilities is not None:
            required_keys = {"imp", "dc"}
            missing = required_keys - local_polarizabilities.keys()
            if missing:
                raise ValueError(f"Missing keys: {missing}")

        proj_mat = projector_info.get("proj_mat")
        band_window = projector_info.get("band_window")
        kpts_w90 = projector_info.get("kpts_w90")
        mbpt_cxx(*args, proj_mat, band_window, kpts_w90, local_polarizabilities)
    else:
        # Pure MBPT interface without projector info
        if h_int_hf is not None:
            args.append(h_int_hf)
        elif h_int_hartree is not None and h_int_exchange is not None:
            args.extend([h_int_hartree, h_int_exchange])
        elif h_int_hf is None and (h_int_hartree is not None or h_int_exchange is not None):
            raise ValueError("Invalid mbpt input: hartree_eri and exchange_eri must be both provided, or neither.")
        mbpt_cxx(*args)


def run_hf(params, h_int, h_int_exchange=None):
    """
    Run a self-consistent Hartree-Fock (HF) calculation. 

    Results are written to an HDF5 checkpoint file at ``outdir/prefix.mbpt.h5``, 
    which can be used for restarting or post-processing. 

    Parameters
    ----------
    params : dict
        Calculation options. Supported keys:

        - ``outdir`` *(str, optional, default ``"./"``)*  — output directory for the
          HDF5 checkpoint file.
        - ``prefix`` *(str, required)* — prefix for the checkpoint filename 
          (written to ``outdir/prefix.mbpt.h5``).
        - ``beta`` *(float, optional, default ``1000.0``, units: 1/Hartree)* —
          inverse temperature. Large values approximate the zero-temperature limit.
        - ``niter`` *(int, optional, default ``1``)* — maximum number of SCF
          iterations.
        - ``conv_thr`` *(float, optional, default ``1e-8``)* — convergence threshold
          on the self-consistency between iterations.
        - ``restart`` *(bool, optional, default ``False``)* — if ``True``, resumes
          from an existing checkpoint file. ``div_treatment`` and ``hf_div_treatment``
          are then taken from the checkpoint when it stores them; a value that would
          run differently is an error.
        - ``const_mu`` *(bool, optional, default ``False``)* — if ``True``, fixes the
          chemical potential throughout the SCF loop.
        - ``mu`` *(float, optional, units: Hartree; ``hf``, ``gw``, ``rpa`` and ``gf2``
          only — ``run_evgw`` and ``run_qpgw`` abort)* — fixed chemical potential, used in
          every Dyson solve including the first one after a restart; the number of
          electrons then follows from it instead of being imposed. ``run_lr`` aborts
          with ``fix_density=True`` on such a ground state.
        - ``mu_tolerance`` *(float, optional, default ``1e-9``)* — tolerance for the
          chemical potential search.
        - ``thc_symmetry`` *(bool, optional, default ``False``)* — evaluate the exchange at the IBZ k-points
          with the permutation of the THC points under the space group, on top of the reduction of the k and q
          meshes to the IBZ. Needs a THC made with ``thc_symmetry=True``.
        - ``div_treatment`` *(str, optional, default ``"gygi"``)* — treatment of the
          Coulomb kernel divergence at q→0. Common choices:

          - ``"gygi"`` *(recommended)* — polynomial extrapolation of ε⁻¹ to q=0
            along the reciprocal lattice directions. The default maximum extrapolation 
            order is 10. Append ``"_order_N"`` to set the polynomial fit order manually 
            (e.g. ``"gygi_order_4"``).
          - ``"gygi_smallest_q"`` — approximates q=0 using the smallest finite
            |q| point; this was the behavior of ``"gygi"`` in earlier versions.
          - ``"ignore_g0"`` — identical to ``"gygi_smallest_q"``; used
            automatically when only one q-point is available.
          - ``"yukawa"`` — the q→0 term of W from the screened head at the zone
            centre, one formula for metals and insulators:
            F w w† − M h h† with w = (1 + W̄Π)h, F = M(a₀/ε∞)/ε∞, where a₀ is
            minus 4π/Ω times h†Πw at q=0, ε∞ is extrapolated as for ``"gygi"``,
            and M(κ²) is the Madelung constant of 4π/(q² + κ²). Needs THC and
            ``hf_div_treatment="gygi"``. Takes ``"_closed"`` and ``"_order_N"``.
            Not for ``gf2``, ``run_lr``, 2D materials, a Cholesky ERI or a THC without
            the G = 0 component of its interpolating vectors (``cd_dir``).

          Suffix modifiers (combinable, e.g. ``"gygi_2d"`` or ``"gygi_metal"``):

          - ``"_2d"`` — restricts the extrapolation to the xy-plane; use for 2D
            materials.
          - ``"_metal"`` — enforces ε⁻¹(q=0, ω=0) → 0; use for metallic systems.
          - ``"_closed"`` — fits along the symmetry-closed set of directions, the orbit of
            ±b₁, ±b₂, ±b₃ under the lattice and q-mesh point group (face-centered cubic adds
            ±(b₁+b₂+b₃), body-centered cubic gives the 12 ⟨110⟩, hexagonal adds ±(b₁-b₂) for b₁, b₂ at 60° (QE ibrav 4); simple
            cubic, tetragonal and orthorhombic are unchanged), instead of the three crystal
            axes alone. The extrapolated head is then invariant under the point group, as the head
            of a response to a symmetry-breaking perturbation (``run_lr``, ``run_lr_efield``) must
            be. A ``run_lr`` on a ground state reads the treatment from its checkpoint, so the
            ground state and the response use the same directions. Not the default.

        - ``hf_div_treatment`` *(str, optional, default ``"gygi"``)* — divergence
          treatment for the HF exchange Madelung term. Only ``"gygi"`` and
          ``"ignore_g0"`` are honoured; anything else (including the ``_2d`` /
          ``_metal`` suffixes, which have no meaning here — the exchange head
          weight is ``-madelung``, with no ε in it) is coerced to ``"gygi"``.
          Keep it in the same family as ``div_treatment``: the two head terms sum
          to ``-madelung · ε⁻¹``, so treating them differently breaks the
          cancellation, which in a metal is exact.
        - ``greens_func_source`` *(str, optional, default ``"scf"``)* — source of the
          initial Green's function. ``"mf"`` uses the mean-field Green's function;
          ``"scf"`` reads from the checkpoint.
        - ``greens_func_iteration`` *(int, optional, default ``-1``)* — checkpoint
          iteration to read the Green's function from. ``-1`` selects the latest.
        - ``h0_source`` *(str, optional, default ``"compute"``)* — source of the H0
          matrix. ``"compute"`` calculates H0 from the plane-wave orbitals;
          ``"checkpoint"`` reads it from ``outdir/prefix.mbpt.h5``.
        - ``compute_exchange`` *(bool, optional, default ``True``)* — whether to
          compute the exchange (K) term in the Fock matrix. Set to ``False`` for
          Hartree-only calculations.
        - ``dump_exchange`` *(bool, optional, default ``False``)* — if ``True``,
          additionally writes the exchange-only Fock matrix ``K_skij`` to the
          checkpoint (``scf/iter{N}/K_skij``) alongside the full Fock
          ``F_skij`` (= J + K), for every iteration ``F_skij`` is written. The
          stored ``F_skij`` is unchanged. Useful downstream for the bare-exchange
          static self-energy correction ``K - Vxc``.
        - ``iaft`` *(dict, optional)* — imaginary-axis frequency-grid settings:

          - ``wmax`` *(float, optional, units: Hartree)* — maximum frequency in Hartree. If omitted,
            estimated automatically from the mean-field bandwidth.
          - ``prec`` *(str, optional, default ``"medium"``)* — target numerical
            precision: ``"high"`` (~1e-15), ``"medium"`` (~1e-10), ``"low"`` (~1e-6).
          - ``basis`` *(str, optional, default ``"dlr"``)* — frequency basis.
            ``"dlr"`` (Discrete Lehmann Representation) or ``"ir"`` (intermediate
            representation).
          - ``eps`` *(float, optional)* — explicit accuracy target; alternative to
            ``prec``.
          - ``dlr_nodes`` *(str, optional, default ``"value_based"``)* — selection of the DLR
            tau and Matsubara nodes. ``"cppdlr"`` takes those of the cppdlr library, on which
            the scGW loop is unstable at some ``wmax``.

        - ``iter_alg`` *(dict, optional)* — SCF mixing algorithm settings:

          - ``alg`` *(str, optional, default ``"diis"``)* — mixing algorithm.
            ``"damping"`` (linear mixing) or ``"diis"`` (Pulay DIIS).
          - ``mixing`` *(float, optional, default ``0.7``)* — mixing fraction in
            ``[0, 1]`` for damping; smaller values give more conservative updates.
          - ``max_subsp_size`` *(int, optional, default ``5``)* — maximum DIIS
            subspace size (ignored for ``"damping"``).
          - ``diis_warmup`` *(int, optional, default ``3``)* — number of damping
            iterations before the DIIS extrapolation (ignored for ``"damping"``).
          - ``diis_restart_cond`` *(float, optional, default ``1e4``)* — restart threshold
            of the DIIS history: a step whose condition number of the Jacobi-scaled residual
            overlap matrix exceeds it keeps only the newest (trial, residual) entry and damps
            with ``mixing`` (if the residual has also stalled, see ``diis_restart_stall``).
            A restart needs at least 3 entries, so a slow linear mode is not locked into
            damping and ``max_subsp_size = 2`` never restarts. Must be ``> 1`` or ``<= 0`` (off), since a value in ``(0, 1]`` would
            restart at every step (ignored for ``"damping"``).
          - ``diis_restart_stall`` *(float, optional, default ``0.9``)* — a restart needs the
            history to be collinear (``diis_restart_cond``) and the residual to have stopped
            decreasing, ``|r_k| >= ratio * |r_{k-1}|``; ``<= 0`` restarts on ``diis_restart_cond``
            alone (ignored for ``"damping"``).
          - ``residual_type`` *(str, optional, default ``"commutator"``; ``"vector_diff"``
            for ``run_evgw``)* — residual definition for DIIS in the quasiparticle SCF
            (``run_evgw``, ``run_qpgw``): ``"commutator"`` (the commutator of the
            effective Hamiltonian with the density matrix) or ``"vector_diff"``
            (the trial effective Hamiltonian minus the previous accepted one). The
            Dyson SCF always uses the commutator.

          The DIIS history holds ``max_subsp_size`` (trial, residual) entries. It has no
          storage option: ``diis_storage`` or ``storage`` aborts the run.

        - ``chkpt_slim`` *(bool, optional, default ``False``)* — if ``True``,
          ``G_tskij`` and ``Sigma_tskij`` are written only for the final SCF
          iteration. A restart reads only the final iteration.

    h_int : ThcCoulomb or CholCoulomb
        Coulomb interaction object used for both the Hartree and exchange terms.
        Obtained from ``make_thc_coulomb`` or ``make_chol_coulomb``.
    h_int_exchange : ThcCoulomb or CholCoulomb, optional
        If provided, used for the exchange term only; ``h_int`` is then used for
        the Hartree term only. Useful when Hartree and exchange are computed with
        different interaction objects 

    Returns
    -------
    None
        Results are written to ``outdir/prefix.mbpt.h5``.

    Examples
    --------
    ::

        from coqui.mbpt import run_hf

        run_hf(
            {"beta": 300, "niter": 10, "prefix": "svo.hf",
             "iaft": {"prec": "medium"},
             "iter_alg": {"alg": "damping", "mixing": 0.7}},
            h_int=thc,
        )
    """
    args = ["hf", json.dumps(params), h_int]
    if h_int_exchange is not None:
        args.append(h_int_exchange)
    mbpt_cxx(*args)


def run_gw(params, h_int,
           h_int_hf = None, h_int_hartree = None, h_int_exchange = None,
           *, projector_info = None, local_polarizabilities = None):
    """
    Run a full-frequency self-consistent GW calculation.

    Computes the GW self-energy using the screened Coulomb interaction W and
    writes results to ``outdir/prefix.mbpt.h5``. Set ``niter=1`` for G0W0.

    Parameters
    ----------
    params : dict
        Accepts all keys documented in ``run_hf``, plus:

        - ``screen_type`` *(str, optional, default ``"rpa"``)* — approximation used
          to build the screened interaction W. Common choices:

          - ``"rpa"`` — random-phase approximation; standard choice for GW.
          - ``"crpa"`` — constrained RPA; excludes selected (e.g. correlated) bands
            from the polarizability, typically used when constructing low-energy
            downfolded models. This requires ``projector_info`` to be provided for 
            defining the correlated subspace. 
          - ``"gw_edmft"`` — GW+EDMFT; requires ``projector_info`` and
            ``local_polarizabilities`` to be provided so that the local EDMFT
            polarizability is added on top of the RPA contribution within the 
            correlated subspace.
        - ``save_w_loc`` *(bool, optional, default ``False``)* — with ``thc_symmetry=True`` and ``projector_info``: write
          ``V_loc`` and ``W_loc`` of the W of this GW step, as ``downfold_coulomb`` does for the same input Green's function, so that
          W is not solved again. Needs ``niter=1``; skipped when the run falls back to the dense path.
        - ``dump_w_to_h5`` *(bool, optional, default ``False``)* — if ``True``,
          saves the screened interaction W to the checkpoint file.
        - ``thc_symmetry`` *(bool, optional, default ``False``)* — use the space-group symmetry
          among the THC points, on top of the reduction of the k and q meshes to the IBZ: sets the default of
          ``pivot_permutation`` to ``True``. Needs a THC made with ``thc_symmetry=True``.
        - ``pivot_permutation`` *(bool, optional, default ``thc_symmetry``)* — opt-in fast symmetry
          path of Pi, W and the self-energy (``screen_type`` ``"rpa"`` or ``"gw_edmft"``, THC pivots closed under the space group
          and listed orbit by orbit). Pi and Sigma lift G at the IBZ k-points only, W is solved in the irrep
          blocks of the little group of each IBZ q, and only one of the pivot blocks (o, o') and (o', o) is
          computed. It replaces the former ``w_irrep_blocks``, ``unordered_pair_orbits``,
          ``real_pair_orbits``, ``cache_G_R_reps`` and ``W_ranks_per_matrix`` options, which now abort.
          When the run is not eligible (nspin or npol is not 1, ``dump_w_to_h5``, the THC Coulomb kernel not
          in core) the GW step runs the dense path and the reason is logged. The run aborts if the THC has
          fewer closed pivot blocks than ranks along an axis of the (P, Q) grid (the HF exchange also needs them):
          use a rank count whose most-square grid has at most that many ranks per axis.

    h_int : ThcCoulomb or CholCoulomb
        Primary Coulomb interaction object, used for both the polarizability and
        the GW self-energy when no split ERI arguments are provided.
    h_int_hf : ThcCoulomb or CholCoulomb, optional
        If provided, used for the HF (Hartree + exchange) part of the self-energy
        instead of ``h_int``. Mutually exclusive with ``h_int_hartree`` /
        ``h_int_exchange``.
    h_int_hartree : ThcCoulomb or CholCoulomb, optional
        Coulomb object for the Hartree channel. Must be paired with
        ``h_int_exchange``; cannot be combined with ``h_int_hf``.
    h_int_exchange : ThcCoulomb or CholCoulomb, optional
        Coulomb object for the exchange channel. Must be paired with
        ``h_int_hartree``; cannot be combined with ``h_int_hf``.
    projector_info : dict, optional
        Wannier projector data for defining corrleated subspace. Required keys:
        ``"proj_mat"``, ``"band_window"``, ``"kpts_w90"``. 
    local_polarizabilities : dict, optional
        Local polarizabilities for local EDMFT corrections. 
        Required keys: ``"imp"`` (impurity) and ``"dc"`` (double-counting). 
        Only used together with ``projector_info``.

    Returns
    -------
    None
        Results are written to ``outdir/prefix.mbpt.h5``.

    Examples
    --------
    ::

        from coqui.mbpt import run_gw

        run_gw(
            {"beta": 200, "niter": 1, "prefix": "svo.gw",
             "iaft": {"prec": "medium"},
             "screen_type": "rpa",
             "div_treatment": "gygi"},
            h_int=thc,
        )
    """
    _run_mbpt("gw", params, h_int,
              h_int_hf = h_int_hf, h_int_hartree = h_int_hartree, h_int_exchange = h_int_exchange,
              projector_info = projector_info, local_polarizabilities = local_polarizabilities)


def run_evgw(params, h_int,
               h_int_hf = None, h_int_hartree = None, h_int_exchange = None):
    """
    Run an eigenvalue-only self-consistent GW (evGW or evGW0) calculation.

    Updates quasiparticle energies self-consistently while keeping the
    wavefunctions fixed at the DFT level. 

    Parameters
    ----------
    params : dict
        Accepts all keys documented in ``run_hf``, plus:

        - ``keep_scr_coulomb_fixed`` *(bool, optional, default ``False``)* — if
          ``True``, the screened Coulomb interaction W is held fixed at the 
          first iteration (evGW0); if ``False``, W is updated each iteration (evGW).
        - ``ac_alg`` *(str, optional, default ``"pade"``)* — analytic continuation
          algorithm used to extract quasiparticle energies from the Matsubara
          self-energy. Currently only ``"pade"`` is implemented. 
        - ``eta`` *(float, optional, default ``π/beta``, units: Hartree)* —
          broadening for the analytic continuation.
        - ``Nfit`` *(int, optional, default ``18``)* — number of Matsubara
          frequencies used for the Padé fit. Set ``-1`` to use all Matsubara frequencies 
          on a DLR mesh. 

    h_int : ThcCoulomb or CholCoulomb
        Primary Coulomb interaction object.
    h_int_hf : ThcCoulomb or CholCoulomb, optional
        If provided, used for the HF part instead of ``h_int``. Mutually
        exclusive with ``h_int_hartree`` / ``h_int_exchange``.
    h_int_hartree : ThcCoulomb or CholCoulomb, optional
        Coulomb object for the Hartree channel. Must be paired with
        ``h_int_exchange``.
    h_int_exchange : ThcCoulomb or CholCoulomb, optional
        Coulomb object for the exchange channel. Must be paired with
        ``h_int_hartree``.

    Returns
    -------
    None
        Results are written to ``outdir/prefix.mbpt.h5``.

    Examples
    --------
    ::

        from coqui.mbpt import run_evgw

        run_evgw(
            {"beta": 200, "niter": 5, "prefix": "svo.evgw",
             "iaft": {"prec": "medium"},
             "keep_scr_coulomb_fixed": False},
            h_int=thc,
        )
    """
    _run_mbpt("evgw", params, h_int,
              h_int_hf = h_int_hf, h_int_hartree = h_int_hartree, h_int_exchange = h_int_exchange,
              projector_info = None, local_polarizabilities = None)


def run_qpgw(params, h_int,
               h_int_hf = None, h_int_hartree = None, h_int_exchange = None):
    """
    Run a quasiparticle self-consistent GW (qpGW) calculation.

    Updates both quasiparticle energies and wavefunctions self-consistently by
    constructing a Hermitian, energy-independent effective Hamiltonian from the
    GW self-energy at each iteration.

    Parameters
    ----------
    params : dict
        Accepts all keys documented in ``run_hf``, plus:

        - ``ac_alg`` *(str, optional, default ``"pade"``)* — analytic continuation
          algorithm used to extract quasiparticle energies from the Matsubara
          self-energy.
        - ``eta`` *(float, optional, default ``π/beta``, units: Hartree)* —
          broadening for the analytic continuation.
        - ``Nfit`` *(int, optional, default ``18``)* — number of Matsubara
          frequencies used for the Padé fit. Set ``-1`` to use all Matsubara 
          frequencies on a DLR mesh. 
        - ``off_diag_mode`` *(str, optional, default ``"fermi"``)* — frequency at
          which off-diagonal self-energy matrix elements are evaluated when
          constructing the qpGW Hamiltonian. ``"fermi"`` evaluates at the Fermi
          level; ``"qp_energy"`` evaluates at the quasiparticle energy of each
          state.

    h_int : ThcCoulomb or CholCoulomb
        Primary Coulomb interaction object.
    h_int_hf : ThcCoulomb or CholCoulomb, optional
        If provided, used for the HF part instead of ``h_int``. Mutually
        exclusive with ``h_int_hartree`` / ``h_int_exchange``.
    h_int_hartree : ThcCoulomb or CholCoulomb, optional
        Coulomb object for the Hartree channel. Must be paired with
        ``h_int_exchange``.
    h_int_exchange : ThcCoulomb or CholCoulomb, optional
        Coulomb object for the exchange channel. Must be paired with
        ``h_int_hartree``.

    Returns
    -------
    None
        Results are written to ``outdir/prefix.mbpt.h5``.

    Examples
    --------
    ::

        from coqui.mbpt import run_qpgw

        run_qpgw(
            {"beta": 200, "niter": 5, "prefix": "svo.qpgw",
             "iaft": {"prec": "medium"},
             "off_diag_mode": "fermi"},
            h_int=thc,
        )
    """
    _run_mbpt("qpgw", params, h_int,
              h_int_hf = h_int_hf, h_int_hartree = h_int_hartree, h_int_exchange = h_int_exchange,
              projector_info = None, local_polarizabilities = None)

def _full_bz_h_int(h_int, caller):
    """The in-memory full-BZ view of a symmetry-reduced h_int (thc_symmetry of run_lr and run_phonon, named by caller)"""
    if h_int.nkpts_ibz() == h_int.nkpts():
        raise ValueError(f"{caller}: thc_symmetry needs the THC of the symmetry-reduced mean field (nkpts_ibz < nkpts), not its "
                         "full-BZ view or an unfolded one.")
    return h_int.full_bz_view(h_int.mf().full_bz_view())


def run_lr(params, h_int, q_vec, DeltaH0_skij,
           include_hartree=True, include_exchange=True,
           gw_mode="none",
           max_iter=50, tol=1e-8, fix_density=False, iter_alg=None,
           DeltaX_left=None, DeltaX_right=None,
           DeltaV_qPQ=None,
           screened_interaction_file=None,
           recompute_W=None,
           unperturbed="checkpoint",
           split_sigma_terms=False,
           div_treatment=None,
           save_DeltaG=False,
           nbnd_save=None,
           method=None,
           precond_method="none",
           precond_tol=None, precond_max_iter=None,
           hessian="none",
           *, projector_info=None, local_polarizabilities=None, lr_impurity_response=None,
           reuse_W=False, exclude_hartree_head=False, DeltaH_mwskij=None,
           w_irrep_blocks=None, thc_symmetry=False, response_div_treatment=None,
           perturbation_symmetry=None, save_response=True):
    """
    Run unified linear response calculation.

    Runs the LR SCF loop with configurable Hartree, Exchange, and GW self-energy:
        ΔH0 → ΔG → ΔDm → [ΔF] → [ΔΣ] → ΔG → ... (iterate until convergence)

    Parameters
    ----------
    params : dict
        Parameters including:
        - prefix: Input checkpoint prefix (reads {prefix}.mbpt.h5)
        - output: Output checkpoint prefix (default: same as prefix).
          Must refer to an existing .mbpt.h5 checkpoint; results are appended.
        - input_type: HDF5 group to read checkpoint from (default: "scf")
        - input_iter: Iteration number to read (default: -1 = use final_iter)
        - include_xc: LR-DFT. Add the semilocal xc kernel to the direct
          (Hartree) channel, i.e. use (V + Vxc)(q) in ΔJ (default False).
          Works only in the Hartree mode: requires ``include_hartree=True``,
          ``include_exchange=False``, ``gw_mode="none"``, and a ``h_int`` built
          with the THC ``Vxc_file`` option; each is a hard error otherwise.
          (f_xc and ΔΣ_GW both carry the correlation response, so combining them
          would double-count it.) It is an explicit flag rather than being keyed
          off the presence of Vxc in the THC file, so a Hartree run against a
          Vxc-carrying THC stays a Hartree run.
        - output_aux_fock: Also write DeltaF_ibc_skij and the aux-basis (THC)
          Fock matrices F_PQ_skij / DeltaF_PQ_skij to "linear_response/"
          (default False). Only the DeltaX/IBC ddF curvature post-processors read
          them. The two _PQ arrays are (nspin, nkpts_ibz, Np, Np) — ~13 GB at
          Np = 3.7k — and capturing DeltaF_PQ costs one extra Fock build on the
          converged DeltaDm, so a run that does not do IBC should leave this off.
          npol > 1 is not supported for the _PQ output.
    h_int : ThcCoulomb
        THC ERI handler. With a symmetry-reduced ground state pass the in-memory view
        ``h_int.full_bz_view(mf.full_bz_view())``: the IBZ checkpoint is expanded to the full BZ in memory and no
        unfolded h5 file is written. On a view ``recompute_W=True`` is required whenever W is read (a GW kernel or
        HSEX), and ``unperturbed="mf_dft"``, ``include_xc``, ``qp_static_sigma``, the local projection (embedding)
        and ``DeltaX``/``DeltaV_qPQ`` are rejected. A view serves linear response only.
    q_vec : array-like
        Perturbation wavevector in crystal coordinates, shape (3,)
    DeltaH0_skij : np.ndarray or None
        External perturbation matrix, shape (ns, nk, nb, nb), or a stack of
        perturbations at the same q, shape (nmodes, ns, nk, nb, nb).
        Required on the MPI global root; ignored on non-root ranks.
        A stack is solved in one call: the unperturbed state, W, the G^R/G(iw)
        caches and the solvers are set up once and reused, which is the bulk of
        the per-perturbation cost. Each perturbation is written to its own
        ``linear_response/mode{m}`` group (1-based); a single 4-D perturbation
        keeps writing ``linear_response/`` exactly as before.
    include_hartree : bool, optional
        Include Hartree (Coulomb) term in SCF loop (default True)
    include_exchange : bool, optional
        Include Exchange term in SCF loop (default True)
    gw_mode : str, optional
        GW self-energy update mode (default "none"):
        - "none": No GW self-energy
        - "fixed_W": ΔΣ = -ΔG⊙W (W frozen)
        - "full": ΔΣ = -ΔG⊙W - G⊙ΔW (full LR-scGW)
    max_iter : int, optional
        Maximum number of SCF iterations (default 50). Use 1 for one-shot: one
        kernel evaluation, then the Dyson pass at its output (with a
        ``precond_method``, one step from the preconditioner start). 0 skips the
        loop and returns the start (niter = 0): the preconditioner solution of
        ΔH0, or without a ``precond_method`` the non-interacting response χ ΔH0.
        With max_iter = 0 no kernel is evaluated, so DeltaX_left/DeltaX_right,
        DeltaV_qPQ and lr_impurity_response are rejected. Otherwise a run that does not converge
        (tol = 0 included) returns niter = max_iter + 1, so niter jumps from 0
        at max_iter = 0 to 2 at max_iter = 1.
    tol : float, optional
        Convergence tolerance (default 1e-8). DIIS/damping converge on the
        successive-iterate differences of ΔDm, ΔF and ΔΣ; GCR on the residual
        ||g(x) - x|| of the iterate, the concatenation (ΔF, ΔΣ) (ΔF alone when
        the kernel has no Sigma).
    fix_density : bool, optional
        If True, compute Δμ to enforce particle conservation ΔN=0 (default False).
        Only meaningful for q=0 perturbations.
    iter_alg : dict or None, optional
        Iteration algorithm configuration. If None, uses GCR (DIIS with mixing=1.0
        and a subspace of 10 for qp_static_sigma). Keys:
        - alg : str - "GCR" (default; "DIIS" with qp_static_sigma), "DIIS" or
          "damping"
        - mixing : float - Damping/mixing parameter (default 1.0; ignored by GCR)
        - max_subsp_size : int - DIIS subspace size (default 10), or the GCR
          basis capacity (default 50 when the kernel has no Sigma, i.e. a
          ΔF-only iterate; 10 when it has one, since each pair then holds a
          ΔΣ(τ))
        "GCR" solves the affine problem by GCR in probe form, converging on the
        residual ||r|| <= tol, optionally preconditioned (see precond_method).
        It is rejected for a qpGW kernel, whose Pade statification of ΔΣ is
        not additive. Memory: each basis pair holds a ΔF and, with a Sigma in
        the kernel, a ΔΣ(τ), so the basis costs about as much as a DIIS
        history of the same depth.
        - diis_warmup : int - Warmup iterations before DIIS (default 0)
    DeltaX_left : np.ndarray or None, optional
        Perturbation of collocation matrix δ^q X, shape (ns, nkpts, Np, nb).
        Full BZ indexed. Required together with DeltaX_right. Required on the
        MPI global root; ignored on non-root ranks.
    DeltaX_right : np.ndarray or None, optional
        Perturbation of collocation matrix δ^{-q} X, shape (ns, nkpts, Np, nb).
        Full BZ indexed. Required together with DeltaX_left. Required on the
        MPI global root; ignored on non-root ranks.
    DeltaV_qPQ : np.ndarray or None, optional
        Perturbation of THC auxiliary-basis Coulomb matrix δV^q, shape
        (nkpts, Np, Np), full-BZ q-grid. When provided, adds the δV
        correction terms to ΔJ (δV^{q=q_pert}·Dm) and ΔK (δV^R ⊙ Dm^R).
    screened_interaction_file : str or None, optional
        Explicit path to the screened-interaction HDF5 file (W_qtPQ). Used only
        when gw_mode != "none" and recompute_W is False. If None (default), W is
        read from thc_screened_interaction.h5 in the input checkpoint's
        directory. Ignored when recompute_W is True.
    recompute_W : bool, optional
        If True, recompute W on the fly from the checkpoint Green's function
        (RPA: Π = eval_Pi_qdep(G), W_c = dyson_W_from_Pi_tau(Π)) instead of
        reading it from disk. Guarantees W is consistent with the currently-
        loaded THC. Standard GW (RPA) only; requires a full-BZ ``h_int``
        (no-symmetry ground state, or a full_bz_view of a symmetry-reduced
        one, which has no other source of W). Default: thc_symmetry.
    unperturbed : str, optional
        Unperturbed reference (default "checkpoint"):
        - "checkpoint": interacting G rebuilt from the checkpoint F+Σ (scGW LR)
        - "mf_dft": DFT/KS mean-field G0 built directly from the mean-field
          eigenvalues/orbitals (one-shot G0W0@DFT). W0 is then the RPA screened
          interaction from G0 (recompute_W is forced on) and the checkpoint is
          used only for the IAFT grid + metadata.
    reuse_W : bool, optional
        If True and W operands are kept from an earlier reuse_W call, read them directly (no copy)
        instead of recomputing or reading W; otherwise build them from the source and keep them
        until release_lr_W_cache() (call it on every rank). The kept operands are W_c(t,R), plus
        W_full(iw) for gw_mode="full", W_c(i nu = 0) for HSEX and the local W^loc(iw) for
        GW+EDMFT, with the eps^-1 heads; between calls they hold up to two W arrays
        (gw_mode="full"). A kept set that lacks an operand this call needs, or has another
        shape (another THC or impurity size), is rebuilt from the source and replaces the
        kept one. The caller guarantees that the kept W belongs to this call's
        ground state and THC (checkpoint, unperturbed, W source, div_treatment, local
        polarizabilities, projector): call release_lr_W_cache() before switching. Results are
        identical to a fresh call. Default False: nothing is kept or read.
    split_sigma_terms : bool, optional
        If True, store the two one-shot ΔΣ terms separately (default False):
        DeltaSigma_tskij = term 1 (dG0·W_c0), DeltaSigma_term2_tskij = term 2
        (G0·dW0). Requires gw_mode="full", max_iter=1 and mixing >= 1. See
        run_lr_g0w0.
    perturbation_symmetry : bool or None, optional
        Solve one partner per irrep of the sources on the k and q stars of its subgroup H, with W from the IBZ
        (needs thc_symmetry=True). None (default): thc_symmetry. Such a run takes that path if it can, else it logs the
        reason and solves every perturbation on the full BZ; with True it aborts with the reason instead. False: the full
        BZ. The path needs: every q on the k mesh; HF, GW0 or GW (the exchange rung, with or without Hartree);
        iter_alg GCR; with a W, recompute_W (reuse_W has no effect there, W is solved on the IBZ); nspin = npol = 1;
        with a W or an HSEX preconditioner, enough closed pivot blocks for the ranks; with symmetry operations with
        fractional translations only Q = 0;
        static sources with a common transpose parity ΔV(-k-Q) = ±ΔV(k)^T (even with the ΔW rung); no DeltaX,
        DeltaV_qPQ, embedding, include_xc or output_aux_fock.
        With exclude_hartree_head the stars at Q != 0 take only the operations with S q = q for the q of the THC (without a
        reciprocal lattice vector), the group under which the Hartree kernel without its G = 0 term is invariant.
        The output is that of the full-BZ solve, the per-mode datasets rotated from the partners; niter of a mode is the
        largest count of the partners that enter it. fix_density acts only at q = 0, on the
        totally symmetric part (every other irrep has Δμ = 0).
        With the default "gygi" response head, the head term of ΔΣ of a mode that is not totally symmetric is zero here
        (by symmetry), while the full-BZ solve has a spurious one: the per-mode ΔΣ differ by it (about 1e-3 to 1e-2
        relative), and through it, much less, ΔDm, ΔF and the hessian (diamond 4^3: 7e-6 and 2e-6).
    thc_symmetry : bool, optional
        Use the symmetry among the THC points (default False): pass the THC and ground state of a symmetry-reduced (IBZ)
        mean field, both made with thc_symmetry=True; ΔH0 and the outputs are on the full BZ (mf.full_bz_view()).
        h_int is replaced by its full-BZ view in memory, recompute_W is on, perturbation_symmetry is taken where it can be
        and, with gw_mode="full" (method="GW"), w_irrep_blocks is on. An option given explicitly wins.
        A view does not take DeltaX, DeltaV_qPQ or a local projection.
    w_irrep_blocks : bool, optional
        In full GW, apply equilibrium W in little-group blocks. Requires closed pivots and stored parent
        symmetry. Retains all ΔΠ blocks. Projecting W can change results if the inputs break symmetry.
        The products need every W(iω, q) matrix on one rank. The q points of the Dyson are split in q pools up to as many ranks as q points, and in frequency ranges up to nw times
        that, with nw the number of bosonic frequencies of the half mesh. With more ranks all products are dense, as
        they are for individual W matrices whose relative Frobenius projection error exceeds 1e-7; with response stars
        (perturbation_symmetry, and the E-field) such a matrix aborts the run. Default: thc_symmetry with gw_mode="full".
    div_treatment : str or None, optional
        Divergence treatment for the ε⁻¹ head. Accepted only for
        unperturbed="mf_dft"; a hard error otherwise, since the LR run must reuse
        the ground-state treatment, read from "scf/div_treatment" and
        "scf/hf_div_treatment" in the checkpoint.
    response_div_treatment : str or None, optional
        Divergence treatment of the response head only: Δε⁻¹ in the ΔW rung, which enters the G·ΔW term of ΔΣ at
        q = 0 (no effect at q != 0). None (default): that of the ground state, so that ΔΣ is the derivative of the
        ground-state Σ; with thc_symmetry=True and a ground state with "gygi", "gygi_closed". The equilibrium head of
        W_c always has the ground-state treatment. Requires gw_mode="full"; a "_metal" value needs a "_metal" ground
        state, which takes no other value but "ignore_g0".
        For a perturbation that is not totally symmetric the head is zero by symmetry, but the fit directions of plain
        "gygi" are not closed under the point group on a hexagonal, face-centered or body-centered lattice (cubic,
        tetragonal or orthorhombic), nor in general are the q points of "gygi_smallest_q" and "gygi_extrplt": ΔΣ then
        has a spurious head term, which "gygi_closed" removes. On a non-cubic lattice "gygi_closed" also changes the
        head of a totally symmetric perturbation, whose ΔΣ is then not the derivative of a ground state made with plain
        "gygi"; make the ground state with "gygi_closed" there.
    save_DeltaG : bool, optional
        Write DeltaG_tskij to the checkpoint (default False). It is the largest
        LR dataset; pass True for post-processing that reads it (IBC, finite-difference
        comparisons).
    save_response : bool, optional
        Write the response arrays DeltaDm_skij, DeltaF_skij, DeltaVcorr_skij and DeltaSigma_tskij (default True).
        False: they are not written; the hessian, niter and the other datasets are unchanged.
    hessian : {"none", "plain", "symmetric"}, optional
        Free-energy hessian (default "none"; a bool raises TypeError).
        "plain" writes the plain contraction ``hessian`` (linear in ΔDm; its
        error is linear in the linear-response solution error) and needs no extra
        kernel evaluation or omega store; it is the one to use for a run
        of fixed order (max_iter = n, tol = 0), whose ΔF/ΔΣ are the iterate the
        final Dyson pass was fed. "symmetric" also evaluates it through the
        variationally-stationary (quadratic-error) functional: the error in
        hessian_sym then falls as the SQUARE of the solution error, at the cost
        of one extra kernel evaluation and Dyson solve per perturbation plus two
        striped omega stores of the per-mode dSigma / dG.

        "symmetric" writes the mode-PAIR matrices hessian, hessian_sym, hessian_M,
        hessian_M_prime, hessian_static_prime, hessian_call_index,
        Delta_mu_improved and the hessian_*_herm_dev diagnostics into the TOP-LEVEL
        "linear_response/" group; the per-mode subgroups are untouched. Shapes
        are (npert, npert) over the perturbations solved in this call, never
        padded to a full mode count, so a partial batch yields a sub-block for
        inspection rather than a dynamical matrix. Read them with
        coqui.mbpt.read_lr_hessian.

        A "plain" write removes the stationary datasets an earlier run left in
        the same file. Requires the bare-vertex path: rejected together with
        DeltaX/DeltaV (IBC) and with a qpGW static map.
    projector_info : dict or None, optional
        Local projector, as run_gw / dmft_embed: "proj_mat", "band_window", "kpts_w90".
        Given, it switches on the local outputs ``DeltaGloc_tsIab`` (nt, ns, 1, n, n), the
        (k+Q, k) local projection (1/N_k) sum_k C^{k+Q} dG^k C^{k dagger} of the returned
        dG(tau), and, with gw_mode="full", ``DeltaWloc_tabcd`` (nt_half, n, n, n, n), the
        local projection of dW_c(tau) as lr_downfold_coulomb (chemistry order).
        DeltaWloc_tabcd is the dW^loc of the last kernel evaluation (its input dG is the
        previous iterate; at convergence it matches the returned dG to within ``tol``).
        Also ``DeltaHloc_sIab`` (ns, 1, n, n), the static part of the same projection,
        (1/N_k) sum_k C^{k+Q} (dH0 + dF [+ dV_QPGW with qp_static_sigma])^k C^{k dagger} - Delta_mu,
        with dF the accelerator's iterate (matching the returned dG to within ``tol``, as DeltaWloc_tabcd).
        These go into the mode group of ``linear_response/``.
        Full BZ and a single impurity only. ``params["translate_home_cell"]`` (bool, default False) is passed
        to the projector. With ``local_polarizabilities`` it must also carry
        ``"dc_cells"``, the dict ``ImpurityBlockMap.cell_args`` (``cell_offset``, ``cell_size``,
        ``orb_block``).
    local_polarizabilities : dict or None, optional
        Ground-state {"imp": Pi_imp, "dc": Pi_dc} on the half bosonic grid, product basis
        (nw_half, a, b, c, d), as run_gw. It declares a GW+EDMFT ground state. run_lr then
        (i) builds the GW+EDMFT W of the checkpoint G (RPA bubble + upfolded Pi_imp - Pi_dc;
        requires ``recompute_W``), (ii) computes the ground-state local factors G^loc, W^loc,
        V^loc from its own G and W and writes them as ``Gloc_tsIab`` (nt, ns, 1, n, n), the pointwise
        ``Gloc_wsIab`` = P <G_k(iw)> P^dagger (nw_f, ns, 1, n, n; G_k(iw) = [(iw + mu) S - H0 - F - B Sigma(tau)(iw)]^-1,
        B = tau -> iw, so that T Gloc_wsIab = Gloc_tsIab with T = iw -> tau),
        ``Hloc_sIab`` (ns, 1, n, n; the 1/(i w)^2 moment of G^loc, P (H0 + F) P^dagger - mu),
        ``Wloc_tabcd`` (nt_half, n, n, n, n, chemistry order) and ``Vloc_abcd`` (n, n, n, n) to
        ``linear_response/``, and (iii) includes the linearized double counting in the kernel:
        gw_mode="full" subtracts up(dSigma_dc[dG^loc, dW^loc]) from dSigma and up(dPi_dc[dG^loc])
        from dPi before the dW solve; gw_mode="fixed_W" subtracts up(dSigma_dc[dG^loc, 0]) from
        dSigma (W is frozen, so dPi_dc has no effect). gw_mode="none", the hessian, qp and
        ``split_sigma_terms`` are rejected. Requires ``projector_info`` with ``"dc_cells"``.
        Each mode group also gets ``DeltaSigma_dc_tsIab`` (dSigma_dc of the final dG^loc and dW^loc)
        and ``DeltaSigma_imp_tsIab`` (the dSigma_imp source in tau, zero without a "Sigma" key),
        both (nt, ns, 1, n, n); dSigma minus
        up(dSigma_imp - dSigma_dc) is the plain-GW part to the solver tolerance (dSigma is the
        accelerator's iterate, dSigma_dc is evaluated at the final dG^loc).
        Each mode group also gets ``DeltaDelta_wsIab`` (nw_f, ns, 1, n, n), the response of the Weiss
        hybridization on the fermionic Matsubara mesh, per 1e alpha block of ``dc_cells["orb_block"]`` and zero
        off-block:
        dDelta = Gw^-1 dG^pw Gw^-1 - dH^loc - dSigma_imp, with Gw = ``Gloc_wsIab`` and
        dG^pw(iw) = (1/N_k) sum_k C^{k+Q} G_{k+Q}(iw) dX_k(iw) G_k(iw) C^{k dagger}, the converged source
        dX_k(iw) = dH0_k + dF_k - dmu S_k + B dSigma_k (dSigma includes up(dSigma_imp - dSigma_dc)). No transform acts
        on the product, so dDelta is the derivative of the ground-state Weiss map with the pointwise G^loc
        (``coqui.downfold_local_gf_w``). lr_dyson's G(iw) is the pointwise Dyson G of the checkpoint F, Sigma, mu (for
        unperturbed="checkpoint"), so that T dG^pw = ``DeltaGloc_tsIab`` before the projection below, and ``Gloc_wsIab``
        is built from that same G(iw).
        The ground-state map applies the force_real projection P to G^loc and H^loc (as ``coqui.downfold_local_gf_w``
        with its default); dDelta applies its derivative to dG^pw and dH^loc. At Q = 0 it applies
        P(dX)(iw_n) = [S(iw_n) + conj S(iw_-n)]/2 with S = (dX + dX^T)/2 (static dH^loc: Re (dX + dX^T)/2); at
        Q != 0 it applies Sym(dX) = (dX + dX^T)/2. P is real-linear, so DeltaH0_skij at Q = 0 must be Hermitian
        (dDelta[i V] = 0 for Hermitian V). ``DeltaGloc_tsIab`` and ``DeltaHloc_sIab`` are not projected.
        dSigma_imp = 0 without a "Sigma" key.
    lr_impurity_response : dict or None, optional
        Response of the impurity of a GW+EDMFT ground state, keys within {"Sigma", "Pi"}; a missing key
        is zero. Requires ``local_polarizabilities``, a single perturbation and a kernel with Sigma
        (gw_mode "fixed_W" or "full"). Given on every rank. Layouts are those of the ground state:

        - ``"Sigma"``: dSigma_imp(iw), shape (nw_f, ns, 1, n, n), on the full fermionic frequency grid. It is
          used as given, pointwise in iw, in ``DeltaDelta_wsIab``.
        - ``"Pi"``: dPi_imp(inu), shape (nw_half, n, n, n, n), product basis, on the half bosonic grid;
          requires gw_mode="full".

        The kernel upfolds dSigma_imp - dSigma_dc into dSigma and dPi_imp - dPi_dc into dPi (before
        the dW solve), so the returned ``DeltaSigma_tskij`` is the linearized embedded lattice Sigma,
        dSigma_GW - up(dSigma_dc) + up(dSigma_imp).
    nbnd_save : int or None, optional
        Keep only the leading nbnd_save x nbnd_save band block of the
        imaginary-time arrays (DeltaG_tskij, DeltaSigma_tskij,
        DeltaSigma_GdW_tskij). None (default) writes them whole. A trimmed
        DeltaSigma_tskij is the protected-band block of the LR self-energy, not
        full-basis ΔΣ; each trimmed dataset carries an ``nbnd_save`` HDF5
        attribute saying so. The single-time-slice arrays (DeltaDm_skij,
        DeltaF_skij, DeltaVcorr_skij) are never trimmed.
    method : str or None, optional
        Alias on the kernel ladder — "none", "Hartree", "HF", "GW0" or "GW" —
        that expands to include_hartree / include_exchange / gw_mode. When
        given it defines all three, so they need not be passed separately.

        "HSEX" is additionally accepted, and is *not* a rung of that ladder: it
        is Hartree + exchange with the bare interaction replaced by the
        statically screened one,

            ΔF_x + ΔΣ_SEX = -ΔDm ⊙ [ V + W_c(iν=0) ] = -ΔDm ⊙ W(iν=0),

        i.e. one kernel substitution inside the existing exchange path — no τ
        axis, no ΔΣ, one aux<->primary transform pair per iteration, exactly
        like "HF". It needs a screened interaction (the same W an "HF" run does
        not load). Checkpoints of such a run carry
        ``linear_response/exchange_static_W = 1`` and the head factor
        ``exchange_static_W_head`` = ε⁻¹(iν=0), which scales the exchange
        Madelung term (the aux-basis arrays carry no G=0 component, so the q→0
        head of the contracted kernel enters there).

    exclude_hartree_head : bool, optional
        Default False. Drop the G = 0 term of v(q+G) from the Hartree rung (ΔJ), so the
        solve yields the macroscopically unscreened χ̄; exchange, W and GW keep the full v.
        The removed term is that of the THC's q image, from its stored basis head; a
        no-op at q = Γ. Requires the Hartree rung. Assumes a bare-Coulomb THC.
    DeltaH_mwskij : ndarray or None, optional
        Dynamic one-body source ΔH(iω), (nmodes, nw_f, ns, nk, nb, nb), or (nw_f, ns, nk, nb, nb) for a
        single perturbation (then DeltaH0_skij must be rank 4), on the fermionic Matsubara grid of the
        checkpoint: values at iω_n = i·wn·π/β (Ha) with wn = ``iaft.wn_mesh("fermion")`` (not
        ``phys_notation=True``). Complex linear combinations of the sources the kernels treat exactly
        (time-reversal-even Hermitian ones) give the exact linear response, at npol = 1 (the npol > 1
        ΔF symmetrization in lr_hf assumes a Hermitian ΔF); with fix_density at Γ, Δμ is complex for
        such a combination. Root rank only. It is added to ΔH0 + ΔF + ΔΣ(iω) on the
        right-hand side of the Dyson equation of mode m at every iteration, and to the hessian's left operand
        (Tr_ω(ΔH_λ, ΔG_p) beside Tr(ΔH0_λ, ΔDm_p)). A source constant in iω equal to A gives the
        same result as ΔH0 = A. Rejected together with DeltaX_left/DeltaX_right/DeltaV_qPQ,
        qp_static_sigma and projector_info.
    precond_method : str, optional
        Static kernel — "none" (default), "Hartree", "HF" or "HSEX" — used only
        as the preconditioner M = 1 - K_pc χ of the iteration: GCR directions
        are z ≈ M⁻¹ r, and damping takes the step y += mixing · M⁻¹ r, solved
        inexactly by a few inner sweeps. The iteration starts at the
        preconditioner solution of ΔH0, y_0 = (K_pc χ-solve of ΔH0, 0), and
        ``max_iter = 0`` returns that start (for "HSEX", the HSEX response). The iteration
        still applies the full `method` kernel every step, so a converged run
        changes only the rate, not the answer. Requires iter_alg
        {"alg": "GCR"} or {"alg": "damping"} (DIIS is rejected) and a method
        with a Sigma (GW0 or GW); rejected with qp_static_sigma and
        split_sigma_terms. A preconditioned run writes
        ``linear_response/precond_method``.
    precond_tol : float or None, optional
        Inner stop of the preconditioner, ‖r_in‖ ≤ precond_tol · ‖K_pc χ r‖
        (default 0.01 in C++).
    precond_max_iter : int or None, optional
        Inner sweep cap (default 10 in C++). A hit cap warns at the start solve
        of a ``max_iter = 0`` run; otherwise the hits are counted and one line is
        logged after the loop if the run did not converge.

    Returns
    -------
    tuple[int, complex] or tuple[np.ndarray, np.ndarray]
        (niter, Delta_mu) — scalars for a 4-D DeltaH0_skij, per-mode arrays for
        a 5-D one. Delta_mu is always complex; it is nonzero only for fix_density at q = Γ,
        and complex there for a non-Hermitian source (Δμ = -ΔN_0/κ, κ = dN/dμ real). For a Hermitian
        source Im Δμ is numerical noise (up to ~1e-5 of Re Δμ on Si).

    Notes
    -----
    Fixed order: ``tol = 0`` never passes the convergence test of damping, so a
    run with ``max_iter = n`` makes exactly n iterations. With the preconditioned
    damping iteration at mixing 1 started from the preconditioner solution,
    V_n = Σ_{k<=n} (M⁻¹ δK χ)^k M⁻¹ ΔH0 is the GW0 response to order n in the
    dynamic part of W, with Hartree and static screened exchange summed to all
    orders. The returned niter is n + 1 (the loop variable of an unconverged run).
    Use ``hessian="plain"`` with it. The static inputs DeltaX_left/DeltaX_right/
    DeltaV_qPQ add a constant term to every kernel evaluation that the
    preconditioner never sees, so the start misses one order.

    Results are written to {output}.mbpt.h5 under the "linear_response" group,
    or "linear_response/mode{m}" when several perturbations are passed at once.
    """
    import numpy as np
    from coqui._lib.mbpt_module import run_lr as run_lr_cpp

    q_vec = np.asarray(q_vec, dtype=np.float64)
    if exclude_hartree_head:
        # Same check as run_lr_calc, before any collective
        from .lr_driver import resolve_kernel
        hartree, _, _ = resolve_kernel(method, include_hartree, include_exchange, gw_mode,
                                       caller="run_lr")
        if not hartree:
            raise ValueError("run_lr: exclude_hartree_head=True requires the Hartree rung "
                             "(include_hartree=True, or a method alias with Hartree); the "
                             "kernel here has none.")
    # Force non-root ranks to pass None: tolerates legacy callers that
    # still hand a replicated array on every rank.
    from mpi4py import MPI
    # C++ always carries the mode axis (the c2py converter fixes the rank, so
    # one binding cannot accept both), so promote a single perturbation here and
    # unwrap the length-1 result on the way out.
    squeeze = None
    if MPI.COMM_WORLD.Get_rank() == 0:
        if DeltaH0_skij is None:
            raise ValueError("run_lr: DeltaH0_skij must be provided on the MPI root rank")
        DeltaH0_skij = np.asarray(DeltaH0_skij, dtype=np.complex128)
        if DeltaH0_skij.ndim not in (4, 5):
            raise ValueError(
                "run_lr: DeltaH0_skij must be (ns, nk, nb, nb) or "
                f"(nmodes, ns, nk, nb, nb), got shape {DeltaH0_skij.shape}")
        squeeze = (DeltaH0_skij.ndim == 4)
        if squeeze:
            DeltaH0_skij = DeltaH0_skij[None]
    else:
        DeltaH0_skij = None
    squeeze = MPI.COMM_WORLD.bcast(squeeze, root=0)

    # The source carries the mode axis like ΔH0: promote a single perturbation's (nw, ns, nk, nb, nb)
    # The rank check is made on the root and its verdict broadcast, so every rank raises together
    source_error = None
    if MPI.COMM_WORLD.Get_rank() == 0 and DeltaH_mwskij is not None:
        DeltaH_mwskij = np.asarray(DeltaH_mwskij, dtype=np.complex128)
        if DeltaH_mwskij.ndim != (5 if squeeze else 6):
            source_error = (
                "run_lr: DeltaH_mwskij must have rank 5 (nw_f, ns, nk, nb, nb) for a rank-4 "
                "DeltaH0_skij, or rank 6 (nmodes, nw_f, ns, nk, nb, nb) for a rank-5 one; got shape "
                f"{DeltaH_mwskij.shape}.")
        elif squeeze:
            DeltaH_mwskij = DeltaH_mwskij[None]
    else:
        DeltaH_mwskij = None
    source_error, has_dynamic_source = MPI.COMM_WORLD.bcast((source_error, DeltaH_mwskij is not None), root=0)
    if source_error is not None:
        raise ValueError(source_error)

    if perturbation_symmetry and not thc_symmetry:
        raise ValueError("run_lr: perturbation_symmetry=True needs thc_symmetry=True (the THC of the symmetry-reduced mean field).")
    if thc_symmetry:
        h_int = _full_bz_h_int(h_int, "run_lr")
    # thc_symmetry sets the options that are not given (C++ sets perturbation_symmetry, which depends on the path); the
    # ΔW options exist for the full kernel only
    full_kernel = (gw_mode == "full") if method is None else (method == "GW")
    w_irrep_blocks = (thc_symmetry and full_kernel) if w_irrep_blocks is None else w_irrep_blocks
    recompute_W = (thc_symmetry and screened_interaction_file is None) if recompute_W is None else recompute_W
    if recompute_W and screened_interaction_file is not None:
        raise ValueError(
            "run_lr: screened_interaction_file and recompute_W are mutually "
            "exclusive. Pass a W file path to read W from disk, or recompute_W=True "
            "to recompute it from the checkpoint Green's function.")

    iter_alg = dict(iter_alg or {})
    for key, cast in (("alg", str), ("mixing", float), ("max_subsp_size", int),
                      ("diis_warmup", int)):
        if key in iter_alg:
            iter_alg[key] = cast(iter_alg[key])
    # The C++ default: GCR, or DIIS for the qpGW map (qp_static_sigma)
    alg = iter_alg.get("alg", "DIIS" if dict(params).get("qp_static_sigma", False) else "GCR")
    if alg == "GCR" and iter_alg.get("mixing", 1.0) != 1.0:
        warnings.warn("iter_alg 'GCR' ignores mixing", stacklevel=2)

    if MPI.COMM_WORLD.Get_rank() == 0:
        if (DeltaX_left is None) != (DeltaX_right is None):
            raise ValueError("DeltaX_left and DeltaX_right must both be provided or both be None.")
        dx_left = np.asarray(DeltaX_left, dtype=np.complex128) if DeltaX_left is not None else None
        dx_right = np.asarray(DeltaX_right, dtype=np.complex128) if DeltaX_right is not None else None
        dv_qPQ = np.asarray(DeltaV_qPQ, dtype=np.complex128) if DeltaV_qPQ is not None else None
    else:
        dx_left = None
        dx_right = None
        dv_qPQ = None

    # The C++ run_lr_calc reads every option off the params dict; only the
    # arrays are passed positionally.
    lr_params = dict(params)
    lr_params["include_hartree"] = bool(include_hartree)
    lr_params["include_exchange"] = bool(include_exchange)
    lr_params["gw_mode"] = str(gw_mode)
    lr_params["max_iter"] = int(max_iter)
    lr_params["tol"] = float(tol)
    lr_params["fix_density"] = bool(fix_density)
    lr_params["iter_alg"] = iter_alg
    # Optional explicit path to the screened-interaction (W) HDF5 file. When
    # omitted, C++ auto-derives it from the input checkpoint's directory.
    if screened_interaction_file is not None:
        lr_params["screened_interaction_file"] = str(screened_interaction_file)
    # Recompute W from the checkpoint Green's function instead of reading it.
    lr_params["recompute_W"] = bool(recompute_W)
    lr_params["reuse_W"] = bool(reuse_W)
    lr_params["exclude_hartree_head"] = bool(exclude_hartree_head)
    # Unperturbed reference and split-term output (one-shot G0W0@DFT).
    lr_params["unperturbed"] = str(unperturbed)
    lr_params["split_sigma_terms"] = bool(split_sigma_terms)
    lr_params["thc_symmetry"] = bool(thc_symmetry)
    lr_params["w_irrep_blocks"] = bool(w_irrep_blocks)
    if perturbation_symmetry is not None:
        lr_params["perturbation_symmetry"] = bool(perturbation_symmetry)
    if div_treatment is not None:
        lr_params["div_treatment"] = str(div_treatment)
    if response_div_treatment is not None:
        lr_params["response_div_treatment"] = str(response_div_treatment)
    # LR output volume (read by C++ dump_lr). By default DeltaG_tskij is not written and nothing is trimmed.
    lr_params["save_DeltaG"] = bool(save_DeltaG)
    if not save_response:  # else the C++ default True, or params["save_response"]
        lr_params["save_response"] = False
    if nbnd_save is not None:
        lr_params["nbnd_save"] = int(nbnd_save)
    if not isinstance(hessian, str):
        raise TypeError("run_lr: hessian must be one of 'none', 'plain', 'symmetric', "
                        f"got {hessian!r}.")
    if hessian not in ("none", "plain", "symmetric"):
        raise ValueError("run_lr: hessian must be one of 'none', 'plain', 'symmetric', "
                         f"got {hessian!r}.")
    lr_params["lr_hessian"] = hessian
    # Kernel ladder alias, which overrides include_hartree/include_exchange/
    # gw_mode when given, and the GCR preconditioner kernel.
    if method is not None:
        lr_params["method"] = str(method)
    if not isinstance(precond_method, str):
        raise TypeError("precond_method must be one of 'none', 'Hartree', 'HF', "
                        f"'HSEX', got {precond_method!r}.")
    lr_params["precond_method"] = precond_method
    if precond_tol is not None:
        lr_params["precond_tol"] = float(precond_tol)
    if precond_max_iter is not None:
        lr_params["precond_max_iter"] = int(precond_max_iter)

    if lr_impurity_response is not None:
        bad = set(lr_impurity_response) - {"Sigma", "Pi"}
        if bad:
            raise ValueError(f"run_lr: lr_impurity_response keys must be within {{'Sigma', 'Pi'}}, got {sorted(bad)}.")
        lr_impurity_response = {k: np.asarray(v, dtype=np.complex128) for k, v in lr_impurity_response.items()}
    local_pi = (None if local_polarizabilities is None else
                {k: np.asarray(local_polarizabilities[k], dtype=np.complex128) for k in ("imp", "dc")})
    if projector_info is None:
        proj_args = [None, None, None, local_pi, None, lr_impurity_response]
    else:
        dc_cells = (None if "dc_cells" not in projector_info else
                    {k: np.asarray(projector_info["dc_cells"][k], dtype=np.int64)
                     for k in ("cell_offset", "cell_size", "orb_block")})
        proj_args = [np.asarray(projector_info["proj_mat"], dtype=np.complex128),
                     np.asarray(projector_info["band_window"], dtype=np.int64),
                     np.asarray(projector_info["kpts_w90"], dtype=np.float64),
                     local_pi, dc_cells, lr_impurity_response]

    niter, delta_mu = run_lr_cpp(
        json.dumps(lr_params), h_int, q_vec, DeltaH0_skij, dx_left, dx_right, dv_qPQ,
        *proj_args, DeltaH_mwskij)
    if squeeze:
        return int(niter[0]), complex(delta_mu[0])
    return niter, delta_mu

def run_lr_g0w0(params, h_int, q_vec, DeltaH0_skij, div_treatment=None,
                save_DeltaG=False, nbnd_save=None, *, thc_symmetry=False):
    """
    One-shot G0W0@DFT electron-phonon linear response.

    Computes the one-shot response of the G0W0 self-energy to a perturbation,
    on top of a DFT/KS mean-field reference:

        G0  = DFT/KS Green's function (built from the mean-field eigenvalues/orbitals)
        W0  = RPA screened interaction from G0
        dG0 = G0 · ΔH0 · G0
        dΣ  = dG0·W0 + G0·dW0,   dW0 = (Z+W_c0)·dΠ0·(Z+W_c0),  dΠ0 = -dG0·G0 - G0·dG0

    This is a thin wrapper over run_lr that pins the one-shot G0W0 configuration:
    unperturbed="mf_dft", gw_mode="full", max_iter=1, and split-term output. The
    Hartree response is excluded (include_hartree=False) because the perturbation
    ΔH0 is expected to be the DFT-screened potential ΔH_KS (= g_scr), which already
    contains the DFT Hartree/xc screening; the exchange response is kept
    (include_exchange=True) so that, together with ΔΣ term 1, it reconstitutes the
    full-W term dG0·W0. The DFT exchange-correlation should be subtracted downstream.

    Output in {output}.mbpt.h5 / "linear_response":
        DeltaSigma_tskij     = total correlation ΔΣ = dG0·W_c0 + G0·dW0
        DeltaSigma_GdW_tskij = the G0·dW0 piece, broken out separately
        DeltaF_skij          = exchange ΔK (= -dG0·v, the v part of dG0·W0)
        DeltaG_tskij         = G0·(ΔH0 + ΔF + ΔΣ)·G0, the Dyson response to the
                               one-shot ΔF/ΔΣ (written only with save_DeltaG=True);
                               DeltaDm_skij is its density matrix
    so dG0·W_c0 = DeltaSigma_tskij - DeltaSigma_GdW_tskij, and the full
    dG0·W0 = DeltaF_skij + (DeltaSigma_tskij - DeltaSigma_GdW_tskij). No output
    holds dG0 = G0·ΔH0·G0 itself.

    Parameters
    ----------
    params : dict
        Parameters including prefix/output/input_type/input_iter (see run_lr).
        The checkpoint is used only for the IAFT grid + metadata; G0 is rebuilt
        from the mean field.
    h_int : ThcCoulomb
        THC ERI handler: that of a no-symmetry mean field, or, with thc_symmetry=True, that of a symmetry-reduced one.
    q_vec : array-like
        Perturbation wavevector in crystal coordinates, shape (3,).
    DeltaH0_skij : np.ndarray or None
        DFT-screened perturbation ΔH_KS (= g_scr), shape (ns, nk, nb, nb), or
        (nmodes, ns, nk, nb, nb) to solve several perturbations at this q in one
        call — the setup and W0 are then shared across them, and each mode is
        written to its own "linear_response/mode{m}" group.
        Required on the MPI global root; ignored on non-root ranks.
    div_treatment : str or None, optional
        q→0 divergence scheme for the ε⁻¹ head (default "gygi" in C++), selecting
        how W0's head is built and how the LR head correction is applied. Accepted
        here, unlike in run_lr, because G0W0@DFT builds W0 fresh from the DFT G0
        and a mean-field checkpoint carries no ground-state value to inherit.
        Use "gygi_metal" for metals; see run_lr's ``div_treatment`` entry.
    save_DeltaG : bool, optional
        Write DeltaG_tskij, the largest LR dataset, to the checkpoint (default
        False). The call returns no ΔG, so pass True to have it on disk.
    nbnd_save : int or None, optional
        Keep only the leading nbnd_save x nbnd_save band block of the
        imaginary-time arrays. See run_lr for the full description.

    thc_symmetry : bool, optional
        As in run_lr (default False): h_int is the THC of a symmetry-reduced mean field, made with thc_symmetry=True; G0
        and W0 are built on its IBZ and the perturbations are solved on irrep partners (a run that cannot take that path
        aborts; with fractional translations only q_vec = 0). DeltaH0_skij and the outputs are on the full BZ (mf.full_bz_view()). As in run_lr, the head of ΔW is then
        "gygi_closed" if div_treatment is "gygi".

    Returns
    -------
    tuple[int, complex]
        (niter, Delta_mu). The one-shot loop does not converge, so niter = 2.
    """
    return run_lr(params, h_int, q_vec, DeltaH0_skij,
                  include_hartree=False, include_exchange=True,
                  gw_mode="full", max_iter=1,
                  unperturbed="mf_dft", split_sigma_terms=True,
                  div_treatment=div_treatment,
                  save_DeltaG=save_DeltaG, nbnd_save=nbnd_save, thc_symmetry=thc_symmetry,
                  # with thc_symmetry a run that cannot use irrep partners aborts with the reason: the full-BZ fallback
                  # does not take unperturbed="mf_dft" on the full_bz_view
                  perturbation_symmetry=True if thc_symmetry else None)

def run_lr_qpgw(params, h_int, q_vec, DeltaH0_skij,
                gw_mode="full", max_iter=50, tol=1e-8,
                fix_density=False, iter_alg=None):
    """
    Quasiparticle-GW (qpGW) electron-phonon linear response.

    Linear response of the static qpGW effective Hamiltonian
    H_eff = H0 + F[Dm] + V_QPGW to a one-body perturbation ΔH0, on top of a
    converged qpGW checkpoint. Each LR iteration:

        ΔG_QP = G_QP · [ΔH0 + ΔF + ΔV_QPGW - Δμ·S] · G_QP     (frozen G_QP)
        ΔF     = lr_hf(ΔDm)                                   (Hartree + exchange)
        ΔΣ(iω) = -ΔG_QP⊙W0 - G_QP⊙ΔW                          (gw_mode="full")
        ΔV_QPGW = lr_qp_approx(ΔΣ; frozen C, ε, μ, kpq_map)   (q-aware static map)

    The frozen QP orbitals/energies (C, ε, μ) are reconstructed from the
    checkpoint's Heff = H0 + F; W0 is the RPA screened interaction from G_QP
    (recompute_W is forced on). The static ΔV_QPGW is the DIIS/damping-mixed and
    convergence-tracked quantity; the dynamic ΔΣ is not in the Dyson RHS.

    Adopted approximations (both quantified by the FD test, see docs):
      - Frozen-orbital linearization of the static map (drop ΔC, Δε inside
        lr_qp_approx; the full QP-state response is still kept exactly in G_QP
        via the two-sided resolvent).
      - The Padé analytic continuation is nonlinear in its input, so feeding ΔΣ
        through it gives Padé[ΔΣ], not the consistent d/dλ(Padé[Σ]).

    Parameters
    ----------
    params : dict
        prefix/output/input_type/input_iter (see run_lr). Must point at a
        converged qpGW checkpoint.
    h_int : ThcCoulomb
        THC ERI handler. Requires the no-symmetry (full-q) ground state; a
        full_bz_view is rejected.
    q_vec : array-like
        Perturbation wavevector in crystal coordinates, shape (3,).
    DeltaH0_skij : np.ndarray or None
        Perturbation, shape (ns, nk, nb, nb). Required on the MPI global root.
    gw_mode : str, optional
        Screening response of ΔΣ: "full" (ΔW responds via lr_rpa_pi, default) or
        "fixed_W" (W frozen). Match the unperturbed qpGW run.
    max_iter : int, optional
        Max LR SCF iterations (default 50 = self-consistent). Use 1 for the
        one-shot/linearized variant.
    tol : float, optional
        Convergence tolerance on ||ΔV_QPGW_new - ΔV_QPGW_old|| (default 1e-8).
    fix_density : bool, optional
        Enforce ΔN=0 via Δμ (q=0 only). Default False.
    iter_alg : dict or None, optional
        Iteration algorithm, "DIIS" (default here) or "damping"; GCR is
        rejected for the qpGW map. See run_lr.

    Notes on parameters
    -------------------
    The AC parameters (ac_alg, Nfit, eta, off_diag_mode) and div_treatment are
    NOT accepted here: the LR run always reuses exactly what the ground-state
    qpGW run used, read from the checkpoint ("scf/qp_params" and
    "scf/div_treatment", written by run_qpgw). Re-run qpGW if the checkpoint
    predates this and does not carry them.

    Returns
    -------
    tuple[int, complex]
        (niter, Delta_mu).

    Notes
    -----
    Output in {output}.mbpt.h5 / "linear_response": DeltaVcorr_skij (static
    ΔV_QPGW) alongside ΔG/ΔDm/ΔF and the (informational) dynamic ΔΣ.
    """
    p = dict(params)
    p["qp_static_sigma"] = True
    if gw_mode not in ("fixed_W", "full"):
        raise ValueError(f"run_lr_qpgw: gw_mode must be 'fixed_W' or 'full', got '{gw_mode}'.")
    return run_lr(p, h_int, q_vec, DeltaH0_skij,
                  include_hartree=True, include_exchange=True,
                  gw_mode=gw_mode, max_iter=max_iter, tol=tol,
                  fix_density=fix_density, iter_alg=iter_alg,
                  unperturbed="checkpoint")

def run_lr_hf(h_int, q_vec, DeltaDm_skij, S_skij=None, compute_hartree=True, compute_exchange=True):
    """
    Compute linear response Fock matrix from LR density matrix.

    Computes ΔF = ΔJ + ΔK from the LR density matrix ΔDm using THC-ERI.
    This function is used for Step 2.1 of LR-HF Phase 2 implementation.

    Parameters
    ----------
    h_int : ThcCoulomb
        THC ERI handler (currently only THC is supported)
    q_vec : array-like
        Perturbation wavevector in crystal coordinates, shape (3,)
    DeltaDm_skij : np.ndarray
        LR density matrix, shape (ns, nk, nb, nb)
    S_skij : np.ndarray, optional
        Overlap matrix, shape (ns, nk, nb, nb). If None, identity is assumed.
    compute_hartree : bool, optional
        Whether to compute the Hartree (Coulomb) term, default True
    compute_exchange : bool, optional
        Whether to compute the Exchange term, default True

    Returns
    -------
    np.ndarray
        LR Fock matrix ΔF, shape (ns, nk, nb, nb)

    Notes
    -----
    The LR Fock matrix is computed as:
        ΔF(k) = ΔJ(k) + ΔK(k)

    where:
        - ΔJ is the LR Hartree term (diagonal in THC auxiliary basis)
        - ΔK is the LR Exchange term

    If S_skij is not provided, an identity overlap matrix is assumed (orthonormal basis).
    """
    import numpy as np
    from coqui._lib.mbpt_module import lr_hf as lr_hf_cpp

    q_vec = np.asarray(q_vec, dtype=np.float64)
    DeltaDm_skij = np.asarray(DeltaDm_skij, dtype=np.complex128)

    # If S not provided, assume identity matrix (orthonormal basis)
    if S_skij is None:
        ns, nk, nb, _ = DeltaDm_skij.shape
        S_skij = np.zeros((ns, nk, nb, nb), dtype=np.complex128)
        for s in range(ns):
            for k in range(nk):
                S_skij[s, k] = np.eye(nb, dtype=np.complex128)
    else:
        S_skij = np.asarray(S_skij, dtype=np.complex128)

    return lr_hf_cpp(h_int, q_vec, DeltaDm_skij, S_skij, compute_hartree, compute_exchange)


def lr_qp_approx(h_int, prefix, DeltaSigma_tskij, MO_skia, E_ska, mu,
                 kpq_map, q_is_gamma, off_diag_mode="qp_energy",
                 ac_alg="pade", Nfit=18, eta=1e-3):
    """
    Statify a dynamic LR self-energy ΔΣ into a static ΔV_QPGW (LR-qpGW map).

    Thin wrapper over the C++ methods::lr_qp_approx (see the C++ docstring). The
    IAFT grid is read from the qpGW checkpoint {prefix}.mbpt.h5; the frozen QP
    eigenbasis (MO_skia, E_ska), μ, k→k+q map, and AC parameters are provided by
    the caller. Intended for testing the static map from Python.

    Parameters
    ----------
    h_int : ThcCoulomb
        THC ERI handler (source of MPI + mean field).
    prefix : str
        Checkpoint prefix; the IAFT is read from {prefix}.mbpt.h5.
    DeltaSigma_tskij : np.ndarray
        Dynamic ΔΣ_k(τ), shape (nt, ns, nk, nb, nb), complex.
    MO_skia : np.ndarray
        Frozen QP MO coefficients C, shape (ns, nk, nb, nb), complex. Must be on h_int's
        mean-field bands and k grid.
    E_ska : np.ndarray
        Frozen QP energies ε, shape (ns, nk, nb), complex. Same bands and k grid as MO_skia.
    mu : float
        Frozen chemical potential.
    kpq_map : np.ndarray
        k → k+q index map, shape (nk,), int. Build via coqui.mbpt.calculate_kpq_map.
    q_is_gamma : bool
        Whether q ≈ 0 (enables the q=0 Hermitization branch).
    off_diag_mode : str, optional
        "qp_energy" (default) or "fermi". Match the qpGW run.
    ac_alg : str, optional
        Analytic-continuation algorithm (default "pade").
    Nfit : int, optional
        Number of AC fit parameters (default 18).
    eta : float, optional
        AC broadening (default 1e-3). Pass the value the qpGW run used (π/β).

    Returns
    -------
    np.ndarray
        Static ΔV_QPGW(k) in the primary basis, shape (ns, nk, nb, nb).
    """
    import numpy as np
    from coqui._lib.mbpt_module import lr_qp_approx as lr_qp_approx_cpp

    DeltaSigma_tskij = np.asarray(DeltaSigma_tskij, dtype=np.complex128)
    MO_skia = np.asarray(MO_skia, dtype=np.complex128)
    E_ska = np.asarray(E_ska, dtype=np.complex128)
    kpq_map = np.asarray(kpq_map, dtype=np.int64)

    return lr_qp_approx_cpp(h_int, str(prefix), DeltaSigma_tskij, MO_skia, E_ska,
                            float(mu), kpq_map, bool(q_is_gamma),
                            str(off_diag_mode), str(ac_alg), int(Nfit), float(eta))


def hf_evaluate(h_int, Dm_skij, S_skij, compute_hartree=True, compute_exchange=True):
    """
    Compute HF self-energy (Fock matrix) from density matrix.

    Computes F = J + K from the density matrix Dm.

    Parameters
    ----------
    h_int : ThcCoulomb or CholCoulomb
        ERI handler (THC or Cholesky)
    Dm_skij : np.ndarray
        Density matrix, shape (ns, nk, nb, nb)
    S_skij : np.ndarray
        Overlap matrix, shape (ns, nk, nb, nb)
    compute_hartree : bool, optional
        Whether to compute the Hartree (Coulomb) term, default True
    compute_exchange : bool, optional
        Whether to compute the Exchange term, default True

    Returns
    -------
    np.ndarray
        Fock matrix F, shape (ns, nk, nb, nb)
    """
    import numpy as np
    from coqui._lib.mbpt_module import hf_evaluate as hf_evaluate_cpp

    Dm_skij = np.asarray(Dm_skij, dtype=np.complex128)
    S_skij = np.asarray(S_skij, dtype=np.complex128)

    return hf_evaluate_cpp(h_int, Dm_skij, S_skij, compute_hartree, compute_exchange)

def run_lr_gw_sigma_DeltaG(params, h_int, q_pert, DeltaG_tskij, div_corr=True):
    """
    Compute LR GW self-energy term 1: ΔΣ = -ΔG ⊙ W_c + div_corr (fixed W, R-space).

    Reads W from thc_screened_interaction.h5 and eps_inv_head from checkpoint.

    Parameters
    ----------
    params : dict
        Parameters including:
        - prefix: Input checkpoint prefix (reads {prefix}.mbpt.h5)
    h_int : ThcCoulomb
        THC ERI handler
    q_pert : array-like
        LR perturbation wavevector in crystal coordinates, shape (3,)
    DeltaG_tskij : np.ndarray or None
        LR Green's function, shape (nt, ns, nk, nb, nb). Required on the MPI
        global root; ignored on non-root ranks.
    div_corr : bool, optional
        Apply q→0 divergence correction (default True).

    Returns
    -------
    np.ndarray on rank 0, shape (nt, ns, nk, nb, nb)
    None on non-root ranks
    """
    import numpy as np
    from mpi4py import MPI
    from coqui._lib.mbpt_module import lr_gw_sigma_DeltaG as lr_gw_sigma_DeltaG_cpp

    q_pert = np.asarray(q_pert, dtype=np.float64)
    if MPI.COMM_WORLD.Get_rank() == 0:
        if DeltaG_tskij is None:
            raise ValueError("run_lr_gw_sigma_DeltaG: DeltaG_tskij must be provided on the MPI root rank")
        DeltaG_tskij = np.asarray(DeltaG_tskij, dtype=np.complex128)
    else:
        DeltaG_tskij = None

    params_with_div = dict(params)
    params_with_div["div_corr"] = bool(div_corr)

    arr = lr_gw_sigma_DeltaG_cpp(json.dumps(params_with_div), h_int, q_pert, DeltaG_tskij)
    return arr if arr.size else None

def run_lr_gw_Pi(h_int, q_pert, G_tskij, DeltaG_tskij,
                  DeltaX_left=None, DeltaX_right=None):
    """
    Compute LR polarization ΔP = -ΔG·G - G·ΔG (R-space Hadamard product).

    Uses lr_thc_comm for ΔG factors (asymmetric X(k+q)/X(k)),
    thc_solver_comm for G factors (symmetric).

    Parameters
    ----------
    h_int : ThcCoulomb
        THC ERI handler
    q_pert : array-like
        LR perturbation wavevector in crystal coordinates, shape (3,)
    G_tskij : np.ndarray
        Unperturbed Green's function, shape (nt, ns, nk, nb, nb)
    DeltaG_tskij : np.ndarray
        LR Green's function, shape (nt, ns, nk, nb, nb)
    DeltaX_left : np.ndarray or None, optional
        Perturbation of collocation matrix δ^q X, shape (ns, nkpts, Np, nb).
        Full BZ indexed. Must be provided together with DeltaX_right. Required
        on the MPI global root; ignored on non-root ranks.
        When both DeltaX arrays are given, the primary→aux IBC correction is
        applied inside ``lr_rpa_pi::evaluate_lr_Pi``. Without IBC the primary→
        aux transform of ΔG is incomplete (see run_4 in 43_lr_vs_fd_THC for
        the rationale), so the FD comparison typically needs IBC.
    DeltaX_right : np.ndarray or None, optional
        Perturbation of collocation matrix δ^{-q} X at storage k+q, shape
        (ns, nkpts, Np, nb). Full BZ indexed. Must be provided together with
        DeltaX_left. Required on the MPI global root; ignored on non-root ranks.

    Returns
    -------
    np.ndarray
        LR polarization ΔP, shape (nt_half, nkpts, NP, NP)
    """
    import numpy as np
    from mpi4py import MPI
    from coqui._lib.mbpt_module import lr_gw_Pi as lr_gw_Pi_cpp

    q_pert = np.asarray(q_pert, dtype=np.float64)
    if MPI.COMM_WORLD.Get_rank() == 0:
        if G_tskij is None:
            raise ValueError("run_lr_gw_Pi: G_tskij must be provided on the MPI root rank")
        if DeltaG_tskij is None:
            raise ValueError("run_lr_gw_Pi: DeltaG_tskij must be provided on the MPI root rank")
        G_tskij = np.asarray(G_tskij, dtype=np.complex128)
        DeltaG_tskij = np.asarray(DeltaG_tskij, dtype=np.complex128)
        if (DeltaX_left is None) != (DeltaX_right is None):
            raise ValueError("DeltaX_left and DeltaX_right must both be provided or both be None.")
        if DeltaX_left is not None:
            DeltaX_left = np.asarray(DeltaX_left, dtype=np.complex128)
        if DeltaX_right is not None:
            DeltaX_right = np.asarray(DeltaX_right, dtype=np.complex128)
    else:
        G_tskij = None
        DeltaG_tskij = None
        DeltaX_left = None
        DeltaX_right = None

    arr = lr_gw_Pi_cpp(h_int, q_pert, G_tskij, DeltaG_tskij,
                       DeltaX_left=DeltaX_left, DeltaX_right=DeltaX_right)
    return arr if arr.size else None

def gw_evaluate_Pi(params, h_int, G_tskij):
    """
    Evaluate standard RPA polarization P[G].

    Computes the RPA polarization from a given Green's function.
    Used for finite-difference testing of LR polarization.

    Parameters
    ----------
    params : dict
        Parameters including:
        - prefix: Input checkpoint prefix (reads {prefix}.mbpt.h5)
    h_int : ThcCoulomb
        THC ERI handler
    G_tskij : np.ndarray or None
        Green's function, shape (nt, ns, nk, nb, nb). Required on the MPI
        global root; ignored on non-root ranks.

    Returns
    -------
    np.ndarray on rank 0, shape (nt_half, nkpts, NP, NP)
    None on non-root ranks
    """
    import numpy as np
    from mpi4py import MPI
    from coqui._lib.mbpt_module import gw_evaluate_Pi as gw_evaluate_Pi_cpp

    if MPI.COMM_WORLD.Get_rank() == 0:
        if G_tskij is None:
            raise ValueError("gw_evaluate_Pi: G_tskij must be provided on the MPI root rank")
        G_tskij = np.asarray(G_tskij, dtype=np.complex128)
    else:
        G_tskij = None

    arr = gw_evaluate_Pi_cpp(json.dumps(params), h_int, G_tskij)
    return arr if arr.size else None

def gw_evaluate_sigma(params, h_int, G_tskij, div_corr=True):
    """
    Evaluate GW self-energy Σ = -G ⊙ W_c [+ div_corr] using W from file.

    Same R-space computation as lr_gw_sigma_DeltaG but for a full Green's function.
    Used for finite-difference testing: Σ[G+εΔG] computed by passing G+εΔG.

    Parameters
    ----------
    params : dict
        Parameters including:
        - prefix: Input checkpoint prefix (reads {prefix}.mbpt.h5)
    h_int : ThcCoulomb
        THC ERI handler
    G_tskij : np.ndarray or None
        Green's function, shape (nt, ns, nk, nb, nb). Required on the MPI
        global root; ignored on non-root ranks.
    div_corr : bool, optional
        Whether to apply divergence correction (default True).
        Set to False for FD testing of LR code (which has no div_corr).

    Returns
    -------
    np.ndarray on rank 0, shape (nt, ns, nk, nb, nb)
    None on non-root ranks
    """
    import numpy as np
    from mpi4py import MPI
    from coqui._lib.mbpt_module import gw_evaluate_sigma as gw_evaluate_sigma_cpp

    if MPI.COMM_WORLD.Get_rank() == 0:
        if G_tskij is None:
            raise ValueError("gw_evaluate_sigma: G_tskij must be provided on the MPI root rank")
        G_tskij = np.asarray(G_tskij, dtype=np.complex128)
    else:
        G_tskij = None

    arr = gw_evaluate_sigma_cpp(json.dumps(params), h_int, G_tskij, bool(div_corr))
    return arr if arr.size else None

def run_lr_gw_W(params, h_int, q_pert, DeltaPi_tqPQ):
    """
    Compute LR screened interaction ΔW = (Z+W_c) · ΔΠ · (Z+W_c).

    Reads W_c from thc_screened_interaction.h5 and IAFT from checkpoint,
    then calls lr_scr_coulomb_t::solve_lr_dyson_W to compute ΔW_c(τ).

    Parameters
    ----------
    params : dict
        Parameters including:
        - prefix: Input checkpoint prefix (reads {prefix}.mbpt.h5)
    h_int : ThcCoulomb
        THC ERI handler
    q_pert : array-like
        LR perturbation wavevector in crystal coordinates, shape (3,)
    DeltaPi_tqPQ : np.ndarray or None
        LR polarization, shape (nt_half, nkpts, NP, NP). Required on the MPI
        global root; ignored on non-root ranks.

    Returns
    -------
    np.ndarray on rank 0, shape (nt_half, nkpts, NP, NP)
    None on non-root ranks
    """
    import numpy as np
    from mpi4py import MPI
    from coqui._lib.mbpt_module import lr_gw_W as lr_gw_W_cpp

    q_pert = np.asarray(q_pert, dtype=np.float64)
    if MPI.COMM_WORLD.Get_rank() == 0:
        if DeltaPi_tqPQ is None:
            raise ValueError("run_lr_gw_W: DeltaPi_tqPQ must be provided on the MPI root rank")
        DeltaPi_tqPQ = np.asarray(DeltaPi_tqPQ, dtype=np.complex128)
    else:
        DeltaPi_tqPQ = None

    arr = lr_gw_W_cpp(json.dumps(params), h_int, q_pert, DeltaPi_tqPQ)
    return arr if arr.size else None

def gw_evaluate_W_from_Pi(params, h_int, Pi_tqPQ):
    """
    Evaluate screened interaction W_c from polarization Π via Dyson equation.

    Reads IAFT from checkpoint, applies W Dyson equation Π → W_c(τ).
    Used for finite-difference testing of LR screened interaction.

    Parameters
    ----------
    params : dict
        Parameters including:
        - prefix: Input checkpoint prefix (reads {prefix}.mbpt.h5)
    h_int : ThcCoulomb
        THC ERI handler
    Pi_tqPQ : np.ndarray or None
        Polarization, shape (nt_half, nkpts, NP, NP). Required on the MPI
        global root; ignored on non-root ranks.

    Returns
    -------
    np.ndarray on rank 0, shape (nt_half, nkpts, NP, NP)
    None on non-root ranks
    """
    import numpy as np
    from mpi4py import MPI
    from coqui._lib.mbpt_module import gw_evaluate_W_from_Pi as gw_evaluate_W_from_Pi_cpp

    if MPI.COMM_WORLD.Get_rank() == 0:
        if Pi_tqPQ is None:
            raise ValueError("gw_evaluate_W_from_Pi: Pi_tqPQ must be provided on the MPI root rank")
        Pi_tqPQ = np.asarray(Pi_tqPQ, dtype=np.complex128)
    else:
        Pi_tqPQ = None

    arr = gw_evaluate_W_from_Pi_cpp(json.dumps(params), h_int, Pi_tqPQ)
    return arr if arr.size else None

def run_lr_gw_sigma_DeltaW(params, h_int, q_pert, G_tskij, DeltaW_qtPQ, div_corr=True):
    """
    Compute LR GW self-energy term 2: ΔΣ = -G ⊙ ΔW + div_corr.

    Computes ΔΣ = -G ⊙ ΔW from a pre-computed DeltaW.
    At q_pert=0, also applies term 2 divergence correction using Δeps_inv_head from ΔW.

    Parameters
    ----------
    params : dict
        Parameters including:
        - prefix: Input checkpoint prefix (reads {prefix}.mbpt.h5)
    h_int : ThcCoulomb
        THC ERI handler
    q_pert : array-like
        LR perturbation wavevector in crystal coordinates, shape (3,)
    G_tskij : np.ndarray or None
        Unperturbed Green's function, shape (nt, ns, nk, nb, nb). Required on
        the MPI global root; ignored on non-root ranks.
    DeltaW_qtPQ : np.ndarray
        LR screened interaction, shape (nk, nt_half, NP, NP)
    div_corr : bool, optional
        Apply q→0 divergence correction (default True).

    Returns
    -------
    np.ndarray on rank 0, shape (nt, ns, nk, nb, nb)
    None on non-root ranks
    """
    import numpy as np
    from mpi4py import MPI
    from coqui._lib.mbpt_module import lr_gw_sigma_DeltaW as lr_gw_sigma_DeltaW_cpp

    q_pert = np.asarray(q_pert, dtype=np.float64)
    if MPI.COMM_WORLD.Get_rank() == 0:
        if G_tskij is None:
            raise ValueError("run_lr_gw_sigma_DeltaW: G_tskij must be provided on the MPI root rank")
        if DeltaW_qtPQ is None:
            raise ValueError("run_lr_gw_sigma_DeltaW: DeltaW_qtPQ must be provided on the MPI root rank")
        G_tskij = np.asarray(G_tskij, dtype=np.complex128)
        DeltaW_qtPQ = np.asarray(DeltaW_qtPQ, dtype=np.complex128)
    else:
        G_tskij = None
        DeltaW_qtPQ = None

    params_with_div = dict(params)
    params_with_div["div_corr"] = bool(div_corr)

    arr = lr_gw_sigma_DeltaW_cpp(json.dumps(params_with_div), h_int, q_pert, G_tskij, DeltaW_qtPQ)
    return arr if arr.size else None

def compute_eps_inv_head(params, h_int, W_c_tqPQ):
    """
    Compute eps_inv_head from correlation screened interaction W_c in THC product basis.

    Extracts the G=0,G'=0 component of (ε⁻¹ - 1) and extrapolates to q→0
    using Gygi extrapolation. This matches the convention used by
    Sigma_div_correction (which uses ε⁻¹-1, not ε⁻¹).

    Parameters
    ----------
    params : dict
        Parameters including:
        - prefix: Input checkpoint prefix (reads {prefix}.mbpt.h5 for IAFT)
    h_int : ThcCoulomb
        THC ERI handler
    W_c_tqPQ : np.ndarray or None
        Correlation screened interaction W_c = W - V, shape (nt_half, nkpts, NP, NP).
        NOT the full W. Required on the MPI global root; ignored on non-root ranks.

    Returns
    -------
    np.ndarray
        (ε⁻¹ - 1) head at q=0, shape (nt_half,) — replicated on all ranks
    """
    import numpy as np
    from mpi4py import MPI
    from coqui._lib.mbpt_module import compute_eps_inv_head as compute_eps_inv_head_cpp

    if MPI.COMM_WORLD.Get_rank() == 0:
        if W_c_tqPQ is None:
            raise ValueError("compute_eps_inv_head: W_c_tqPQ must be provided on the MPI root rank")
        W_c_tqPQ = np.asarray(W_c_tqPQ, dtype=np.complex128)
    else:
        W_c_tqPQ = None

    return compute_eps_inv_head_cpp(json.dumps(params), h_int, W_c_tqPQ)

def gw_evaluate_sigma_with_W(params, h_int, G_tskij, W_c_qtPQ, eps_inv_head, div_corr=True):
    """
    Evaluate GW self-energy Σ = -G ⊙ W_c [+ div_corr] with provided G and W_c.

    Uses the provided G and W_c arrays (not from file). Used for finite-difference
    testing of the full LR-GW self-energy.

    Parameters
    ----------
    params : dict
        Parameters including:
        - prefix: Input checkpoint prefix (reads {prefix}.mbpt.h5 for IAFT)
    h_int : ThcCoulomb
        THC ERI handler
    G_tskij : np.ndarray or None
        Green's function, shape (nt, ns, nk, nb, nb). Required on the MPI
        global root; ignored on non-root ranks.
    W_c_qtPQ : np.ndarray
        Screened interaction, shape (nkpts, nt_half, NP, NP)
    eps_inv_head : np.ndarray
        Inverse dielectric head, shape (nt_half,)
    div_corr : bool, optional
        Whether to apply divergence correction (default True)

    Returns
    -------
    np.ndarray on rank 0, shape (nt, ns, nk, nb, nb)
    None on non-root ranks
    """
    import numpy as np
    from mpi4py import MPI
    from coqui._lib.mbpt_module import gw_evaluate_sigma_with_W as gw_evaluate_sigma_with_W_cpp

    if MPI.COMM_WORLD.Get_rank() == 0:
        if G_tskij is None:
            raise ValueError("gw_evaluate_sigma_with_W: G_tskij must be provided on the MPI root rank")
        if W_c_qtPQ is None:
            raise ValueError("gw_evaluate_sigma_with_W: W_c_qtPQ must be provided on the MPI root rank")
        G_tskij = np.asarray(G_tskij, dtype=np.complex128)
        W_c_qtPQ = np.asarray(W_c_qtPQ, dtype=np.complex128)
    else:
        G_tskij = None
        W_c_qtPQ = None
    eps_inv_head = np.asarray(eps_inv_head, dtype=np.complex128)

    arr = gw_evaluate_sigma_with_W_cpp(json.dumps(params), h_int, G_tskij, W_c_qtPQ, eps_inv_head, bool(div_corr))
    return arr if arr.size else None
