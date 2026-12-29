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
from functools import partial
import os
import numpy as np
from h5 import HDFArchive

import triqs.utility.mpi as mpi
import triqs_modest as modest

import coqui
from coqui.utils.imag_axes_ft import IAFT
import coqui.dmft as coqui_dmft
from coqui.dmft.io import convert_gw_edmft_params, _normalize_solver_params_list, _read_impurity_mu_imp
from coqui.dmft.weiss_kmesh import lattice_h_eff, dense_local_gf
from coqui.dmft.weiss import Hartree_eV


def run_gw_edmft(h_int, embedding, inner_loop_alg=1, *, proj_info=None, params: dict, impurity_solver=None):
    """
    Run the GW+EDMFT self-consistency workflow.

    Parameters are passed as a dictionary via ``params``.  

    Parameters
    ----------
    h_int : ThcCoulomb
        Coulomb interaction object for the full system, used in GW and
        downfolding/upfolding steps. Obtained from ``make_thc_coulomb``.
    embedding : triqs_modest.embedding
        Embedding object from TRIQS/ModEST
        (https://github.com/TRIQS/modest) defining mappings between local MLWF
        orbitals and impurity subspaces.
    inner_loop_alg : int, optional
        EDMFT inner-loop mode.

        - ``1``: recompute ``G_loc`` and ``W_loc`` each EDMFT iteration.
        - ``2``: keep ``G_loc`` and ``W_loc`` fixed inside one EDMFT inner loop.

        Default is ``1``.
    proj_info : dict, optional
        Projector metadata for the correlated subspace. If ``None``,
        ``wannier_file`` must be provided in ``params``.
    impurity_solver : callable, optional
        Required with ``edmft.impurity_channels = "all"``, and not used otherwise. Called for each impurity on all MPI
        ranks with the same arguments,
        ``impurity_solver(iaft, h0, delta_iw, V, U_iw, symmetry=symmetry, density=density, **parameters)``.
        All arrays are in Hartree, on the nodes of the GW mesh ``iaft``; s = 0, 1 is up, down, and a, b, c, d run over all
        orbitals of the shell. No element vanishes by a block structure.

            - ``iaft``: ``coqui.utils.imag_axes_ft.IAFT``. nu_n = ``iaft.wn_mesh('f') * pi / beta`` (both signs),
              omega_m = ``iaft.wn_mesh('b', positive_only=True) * pi / beta``, omega_0 = 0.
            - ``h0`` [s][a][b], real: level eps(infinity), with -mu and the shift by mu_imp in it.
            - ``delta_iw`` [n][s][a][b]: Delta(i nu_n), without constant.
            - ``V`` [a][b][c][d], real: U(infinity). U_{pqrs} = (pq|rs) is ``V[q,p,r,s]``.
            - ``U_iw`` [m][a][b][c][d], real: U(i omega_m) - V.
            - ``symmetry`` [g][a][b]: the site symmetry D(g) of the shell, D[0] = 1. The arguments are invariant.
            - ``density``: electrons of the shell in the lattice, both spins.
            - ``**parameters``: the entries of the impurity dictionary that CoQuí does not use.

        It returns a dictionary, the same on all ranks, of ``G_iw`` [n][s][a][b], ``Sigma_infty`` [s][a][b] for the level
        ``h0`` as given, ``Sigma_iw`` [n][s][a][b] = Sigma(i nu_n) - Sigma(infinity), ``Pi_iw`` [m][a][b][c][d] (real,
        symmetric pairs, zero for the antisymmetric ones) and ``density`` [s][a], the diagonal of the density matrix.
        Further keys are kept in ``dmft_state.solver_results`` and not written. CoQuí calculates W_imp and chi from
        ``Pi_iw``. With the matrix product in [ab][cd] and U = V + U_iw, Pi = chi (U chi - 1)^-1 and
        W = U + U Pi W = U - U chi U, where chi_{[ab][cd]}(i omega) = int_0^beta dtau e^{i omega tau}
        <rho_ab(tau) rho_dc>_c and rho_ab = sum_s d^dag_as d_bs. The solver averages its G and chi over ``symmetry``
        (``coqui.dmft.average_over_symmetry``) before it inverts U chi - 1.
    params : dict
        GW+EDMFT control parameter dictionary.

        Required top-level keys
        ~~~~~~~~~~~~~~~~~~~~~~~
            - ``niter`` (int): total number of outer GW+EDMFT cycles. Must be a positive integer.
            - ``edmft`` (dict): EDMFT subsection containing impurity controls.
            - ``edmft.impurity`` (dict or list[dict]): impurity solver parameter set(s).
            - ``wannier_file`` (str), only when ``proj_info is None``:
                Wannier90 HDF5 file used to build projectors.

        Optional top-level keys and defaults
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
            - ``gw_iter_per_loop`` (int, default ``1``): number of GW updates per
                GW+EDMFT cycle.
            - ``edmft_iter_per_loop`` (int, default ``1``): number of EDMFT updates
                per GW+EDMFT cycle.
            - ``outdir`` (str, default ``"./"``): output/checkpoint directory.
            - ``prefix`` (str, default ``"coqui"``): checkpoint file prefix.
            - ``restart`` (bool, default ``True``; ``False`` is not implemented):
                continue from an existing GW checkpoint.
            - ``screen_type`` (``"rpa"``, ``"gw_edmft"``; default ``"gw_edmft"``): 
                screening prescription for the lattice irreducible polarization. 
            - ``div_treatment`` (str, default ``"gygi"``): treatment for the
                ``q -> 0`` divergence. ``"yukawa"`` takes the ``q = 0`` term of W from the screened head,
                in ``Sigma_GW``, ``W_loc`` and through it ``U`` and ``Sigma_dc`` (see ``run_gw``).
            - ``thc_symmetry`` (bool, default ``False``): use the space-group symmetry among the THC
                points in the GW step and in ``W_loc``, as in ``run_gw``. Needs a THC made with
                ``thc_symmetry=True``. ``Pi_imp - Pi_dc`` is averaged over the little group of each q;
                the log gives the size of the part this removes.
            - ``corr_only`` (bool, default ``True``): embmeding dynamic part of 
                the self-energy only. 
            - ``mu`` (float, optional): fixed lattice chemical potential (a.u.) in the
                GW and embedding Dyson solves. Default: searched for the mean-field
                number of electrons. The impurity targets the local density either way.

        ``iter_alg`` section (optional): Iterative controls for GW and EDMFT inner loops.
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        ``iter_alg`` defaults to ``{"alg": "damping", "mixing": 0.3}``.
        Currently, only ``alg="damping"`` is supported for GW+EDMFT.

            - ``mixing`` (float, default ``0.3``): fallback damping value.
            - ``gw_mixing`` (float, default ``mixing``): GW-specific damping.
            - ``edmft_mixing`` (float, default ``mixing``): EDMFT-specific damping.
            - ``edmft_mix_in_first_iter`` (bool, default ``True``): whether to mix 
                the EDMFT solution in the first iteration.

        ``edmft`` section
        ~~~~~~~~~~~~~~~~~
            - ``chkpt_h5`` (str, default ``{outdir}/{prefix}.mbpt.h5``): impurity
                solver checkpoint file path. If the file exists and ``restart=True``,
                previous EDMFT impurity results are loaded as the initial guess.
                ``weiss_kp_grid``, ``impurity_channels`` and ``hund_coupling`` are stored with the impurity inputs, and
                a loop is not continued with other values (except from ``"density"`` to ``"all"``).
            - ``weiss_kp_grid`` (int or [N1, N2, N3], default ``None``: the GW mesh): k mesh of G_loc(iw) of the Weiss
                field, denser than that of the GW calculation, whose mesh has to have Gamma. h_eff(k, iw) =
                iw + mu - [P G(k, iw) P^dagger]^-1 is Fourier interpolated to it and mu is shifted such that the
                density of the shell stays (Hloc with it). Sigma_dc, Pi_dc, W_loc, mu and the density of the lattice
                stay those of the GW mesh. No N_i may be smaller than that of the GW mesh. Not with ``run_lr_gw_edmft``.
            - ``iaft`` (dict, optional): impurity DLR mesh controls.
                - ``wmax`` (float, default GW ``wmax``): impurity DLR frequency cutoff.
                - ``eps`` (float, default GW ``eps``): impurity DLR precision.
            - ``impurity_channels`` (``"density"`` or ``"all"``, default ``"density"``): the orbital pairs of the
                impurity problem, of Pi_imp, Pi_dc and U. ``"density"``: CT-SEG with density-density interactions.
                ``"all"``: every pair, with the solver ``impurity_solver``; one block for each spin, so ``degenerate_blk``,
                ``screen_j``, causal projection of the impurity Pi and ``chemical_potential.update = "search"`` are
                refused. The checkpoint stores Pi, W and chi with four orbital indices; a loop with densities can be
                continued with ``"all"`` (the pairs of Pi_imp and Pi_dc start from the bubble of G_loc), not the other
                way round.
            - ``impurity`` (dict or list[dict], required): per-impurity solver
                configuration. A single dict applies to one impurity; use a list for
                multiple impurities.

                Per-impurity solver parameters (``edmft.impurity``)
                ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
                With ``impurity_channels = "density"`` only TRIQS/CT-SEG is supported. Post-processing options are
                part of the same impurity-solver parameter block. With ``"all"`` the CT-SEG controls below do not apply.

                    - ``site_symmetry`` (only ``"all"``, default: the identity): list of orthogonal matrices [a][b] that
                        generate the site symmetry of the shell. CoQuí closes the group and checks that Hloc, Delta, V
                        and Wloc are invariant.

                Required CT-SEG run controls:

                    - ``n_cycles`` (int): total Monte Carlo measurement cycles across MPI.
                    - ``n_warmup_cycles`` (int): warmup Monte Carlo cycles.
                    - ``length_cycle`` (int): updates per Monte Carlo cycle.

                Optional CT-SEG mesh/solver controls:

                    - ``n_iw`` (default ``2 * max_dlr_idx``): Internal uniform Matsubara 
                        mesh size within CT-SEG. 
                    - ``n_tau`` (default ``6 * n_iw + 1``): Internal uniform imaginary-time 
                        mesh size within CT-SEG.
                    - ``n_tau_bosonic`` (default ``n_tau``): Internal bosonic imaginary-time 
                        mesh size within CT-SEG. 
                    - ``measure_I_tau`` (default ``True``): measure I(tau) and F_R(tau) so that
                        the self-energy is the symmetric improved estimator; ``False`` gives the
                        asymmetric improved estimator F G^-1.
                    - ``perform_tail_fit`` (default ``False``): enable self-energy tail fit.
                    - ``fit_max_moment`` (default ``3``): highest fitted self-energy moment.
                    - ``fit_min_w`` / ``fit_max_w`` / ``fit_min_n`` / ``fit_max_n``
                        (default ``None``): tail-fit window controls.
                    - ``fit_window_fraction`` (default ``None``): if set and none of the
                        window controls above is given, the tail-fit window is the top
                        fraction of the Matsubara mesh,
                        ``n = int((1 - fit_window_fraction) * n_iw) ... n_iw - 1``.
                    - ``analytic_hf`` (default ``True``): evaluate static self-energy 
                        analytically.
                    - ``dlr_projection_method`` (default ``"fit"``): how the dense impurity
                        results (G, Σ − Σ∞, Π, W, χ) reach the impurity DLR mesh: ``"fit"``
                        (least-squares DLR fit to the whole dense mesh) or ``"fill"`` (values
                        copied at the DLR nodes).
                    - ``truncate_uchi`` (default ``False``): stabilize ``U*Chi`` inversion i
                        n DLR post-processing.

                Additional DMFT workflow options in the same impurity block:

                     - ``init_imp_results`` (str, default ``"dc"``): initialization strategy
                         for impurity self-energies (``"dc"`` or ``"zero"``).
                     - ``degenerate_blk`` (list[list[int]], default ``None``): explicit
                         orbital-degeneracy groups for symmetry enforcement.
                     - ``degenerate_blk_thresh`` (float, default ``None``): infer
                         ``degenerate_blk`` from hybridization when explicit blocks are absent.
                     - ``screen_j`` (bool, default ``False``): include screened Hund's
                         coupling in density-density mapping.
                     - ``hund_coupling`` (``"bare"`` or ``"weiss"``, default ``"bare"``; only
                         ``impurity_channels = "density"``): the static J, the interaction between the
                         pairs [ab][cd] with a != b and c != d. ``"bare"``: that of V in CT-SEG and in the
                         exchange of Sigma_dc, while Pi_imp and Pi_dc have the densities only. ``"weiss"``:
                         that of the static Weiss field V + U(0), where Pi of the pairs is Pi_dc (the bubble
                         of G_loc); CT-SEG and the exchange of Sigma_dc use it, and the dynamic part of
                         Sigma_dc holds the densities of W only, so that no first-order term of J is left
                         in Sigma_imp - Sigma_dc. Not with ``screen_j`` or ``run_lr_gw_edmft``.
                     - ``causal_projection`` (dict, default ``None``): options for bosonic
                         causal projection. A bath-fitting step is skipped when its
                         ``nbath_per_orbital_*`` key is absent or set to ``-1``; the
                         ``w0_treatment_*`` regularizations are applied whenever they are
                         set, with or without the fit.
                         Keys:

                         - ``nbath_per_orbital_wloc`` (int, default ``-1``): bath orbitals for
                           local screened interaction ``Wloc`` fitting.
                         - ``nbath_per_orbital_u_weiss`` (int, default ``-1``): bath orbitals for
                           bosonic Weiss field ``U_weiss`` fitting.
                         - ``nbath_per_orbital_impurity`` (int, default ``-1``): bath orbitals for
                           impurity ``Pi_iw`` / ``W_iw`` fitting.
                         - ``n_exclude_low_freq_wloc`` / ``n_exclude_low_freq_u_weiss`` /
                           ``n_exclude_low_freq_impurity`` (int, default ``0`` = no exclusion):
                           number of lowest-frequency Matsubara shells to drop from that
                           target's fit input (the fitted function is still evaluated on the
                           full mesh). ``1`` excludes only ``w=0``.
                         - ``w0_treatment_for_pi`` / ``w0_treatment_for_w`` / ``w0_treatment_for_weiss``
                           (str, optional): regularization applied to ``A(iw=0)`` before the
                           bath fit, and on its own when that target is not fitted
                           (``"flatten"`` or ``"extrapolate_order_<n>"``).

                         Example — fit only ``Wloc`` and ``U_weiss`` with 3 poles each::

                             {"nbath_per_orbital_wloc": 3, "nbath_per_orbital_u_weiss": 3}
                     - ``chemical_potential`` (dict, optional): auxiliary impurity chemical-
                         potential solver controls:
                         - ``update`` (str, default ``"search"``): ``"search"`` bisects mu_imp
                           with density-only solves each iteration; ``"predict"`` sets mu_imp
                           from the previous iteration without extra solves (see
                           ``_predict_mu_imp``), and the keys below except ``gain`` are unused.
                         - ``gain`` (float, default ``_mean_density_density_interaction(Vloc + u_weiss(0))``: the
                           static (nu = 0) density-density interaction of the impurity averaged over
                           spin-orbital pairs, U(nu = 0) for one orbital): density feedback gain of ``"predict"``, in energy per electron.
                         - ``tolerance`` (float, default ``0.1``)
                         - ``suppress_solver_output`` (bool, default ``True``)
                         - ``solver_output_file`` (str)
                         - ``n_cycles`` / ``n_warmup_cycles`` / ``length_cycle`` (int)

                         If omitted, defaults are derived from the main impurity solver setup:
                         ``n_cycles = int(solver_n_cycles * 0.05)``,
                         ``n_warmup_cycles = solver_n_warmup_cycles``, and
                         ``length_cycle = solver_length_cycle``.

    Returns
    -------
    None
        Results are written to checkpoint files (``{outdir}/{prefix}.mbpt.h5`` 
        and the impurity ``chkpt_h5``).

    Examples
    --------
    Minimal flat ``params`` dictionary:

    .. code-block:: python

        params = {
            "niter": 2,
            "gw_iter_per_loop": 1,
            "edmft_iter_per_loop": 1,
            "outdir": "./",
            "prefix": "svo",
            "screen_type": "gw_edmft",
            "div_treatment": "gygi",
            "wannier_file": "svo.mlwf.h5",
            "iter_alg": {
                "alg": "damping",
                "mixing": 0.4,
                "edmft_mixing": 0.2,
                "edmft_mix_in_first_iter": True,
            },
            "edmft": {
                "chkpt_h5": "./svo.dmft.h5",
                "iaft": {"wmax": 5.0, "eps": 1e-10},
                "impurity": {
                    "init_imp_results": "dc",
                    "n_iw": 3000,
                    "n_tau": 96001,
                    "length_cycle": 60,
                    "n_warmup_cycles": 6000,
                    "n_cycles": 2000000,
                    "chemical_potential": {
                        "tolerance": 0.1,
                        "n_cycles": 100000,
                    },
                },
            },
        }
        run_gw_edmft(h_int, embedding, params=params)
    """
    # Convert parameters to the internal format and set defaults
    params = convert_gw_edmft_params(params)
    coqui_mpi = h_int.mpi()
    mf = h_int.mf()

    if not isinstance(embedding, modest.embedding.Embedding):
        raise TypeError(f"Expected a modest.embedding object for 'embedding', got {type(embedding)}")

    if proj_info is None:
        obe = modest.make_one_body_elements_gw(params.pop("wannier_file"))
        proj_info = coqui_dmft.get_proj_info(obe.P)

    # Convert to the internal format
    niter, gw_iter_per_loop, edmft_iter_per_loop = (
        params.pop('niter'), params.pop('gw_iter_per_loop'), params.pop('edmft_iter_per_loop')
    )

    # http://patorjk.com/software/taag/#p=display&f=Calvin+S&t=COQUI+GW%2BEDMFT&x=none&v=4&h=4&w=80&we=false
    coqui.app_log(1, "╔═╗╔═╗╔═╗ ╦ ╦╦  ╔═╗┬ ┬╔═╗┌┬┐┌┬┐┌─┐┌┬┐\n"
                     "║  ║ ║║═╬╗║ ║║  ║ ╦│││║╣  │││││├┤  │ \n"
                     "╚═╝╚═╝╚═╝╚╚═╝╩  ╚═╝└┴┘╚═╝─┴┘┴ ┴└   ┴ \n")
    coqui.app_log(1, f"  Total GW+EDMFT cycles (niter)       = {niter}")
    coqui.app_log(1, f"  GW iterations per GW+EDMFT cycle    = {gw_iter_per_loop}")
    coqui.app_log(1, f"  EDMFT iterations per GW+EDMFT cycle = {edmft_iter_per_loop}")
    coqui.app_log(1, f"    - Fix Gloc and Wloc during EDMFT iterations = {inner_loop_alg==2}\n")

    embedding_2e = embedding.merge_embed_block_by_imp.slice_sigma
    coqui.app_log(1, embedding.description(True))

    try:
        gw_params        = params.pop('gw', None)
        wloc_params      = params.pop('wloc')
        gloc_params      = params.pop('gloc')
        embed_params     = params.pop('dmft_embed')
        impurity_params  = params.pop('impurity')
        imp_iaft_params  = impurity_params.pop('iaft', {})
        impurity_channels = impurity_params.pop('impurity_channels')
        weiss_kp_grid    = impurity_params.pop('weiss_kp_grid', None)
        iterative_params = impurity_params.pop('iter_alg', None)
    except KeyError as e:
        raise KeyError(f"run_gw_edmft: Missing required params key: {e.args[0]}")

    # Scale Monte-Carlo cycle counts by MPI communicator size.
    impurity_params['solver'] = _normalize_solver_params_list(
        impurity_params['solver'], coqui_mpi.comm_size(), impurity_channels
    )
    if impurity_channels == 'all' and impurity_solver is None:
        raise ValueError("run_gw_edmft: edmft.impurity_channels = \"all\" needs impurity_solver")
    if impurity_channels == 'density' and impurity_solver is not None:
        raise ValueError("run_gw_edmft: impurity_solver is used only with edmft.impurity_channels = \"all\"")

    # spin-orbit: the embedding would take G of the spinor orbitals as one spin channel
    hund_couplings = [params_['hund_coupling'] for params_ in impurity_params['solver']]
    if mf.npol() != 1 and (impurity_channels == 'all' or weiss_kp_grid is not None or 'weiss' in hund_couplings):
        raise ValueError("run_gw_edmft: edmft.impurity_channels = \"all\", edmft.weiss_kp_grid and hund_coupling = "
                         "\"weiss\" are not supported for npol = 2")

    coqui_chkpt_h5 = embed_params['outdir']+"/"+embed_params['prefix']+".mbpt.h5"
    solver_chkpt_h5 = impurity_params.pop('chkpt_h5', coqui_chkpt_h5)

    # W_loc, U and Sigma_dc take the q = 0 term of these parameters, which has to be that of the GW step of the
    # checkpoint: run_gw compares the two, but there may be no GW step (gw_iter_per_loop = 0)
    with HDFArchive(coqui_chkpt_h5, 'r') as ar:
        # no name for the group: it would keep the file open, and the GW step could not write it
        stored = ar["scf/div_treatment"].lower() if "div_treatment" in ar["scf"].keys() else None
    requested = wloc_params['div_treatment'].lower()
    if stored not in (None, requested) and any(name.startswith("yukawa") for name in (stored, requested)):
        raise ValueError(f"run_gw_edmft: {coqui_chkpt_h5} was made with div_treatment = {stored!r}, not {requested!r}")

    # all pairs: one block for each spin, so that no element of a one-body quantity is dropped
    embedding_1e = embedding.merge_embed_block_by_imp if impurity_channels == 'all' else embedding

    # DMFT state container
    dmft_state = coqui_dmft.DMFTState.make_dmft_state(
        coqui_chkpt_h5, embedding_1e, embedding_2e, 
        impurity_channels=impurity_channels,
        wmax_imp=imp_iaft_params.get('wmax', None),
        eps_imp=imp_iaft_params.get('eps', None),
        spin_average=mf.nspin()==1,
        screen_type=wloc_params['screen_type'],
        verbal=coqui_mpi.root()
    )
    if impurity_params.pop('restart', True):
        if os.path.isfile(solver_chkpt_h5):
            coqui_dmft.check_impurity_settings(
                solver_chkpt_h5, None, impurity_channels=impurity_channels, hund_couplings=hund_couplings,
                weiss_kp_grid=weiss_kp_grid, caller="run_gw_edmft"
            )
        dmft_state.load(solver_chkpt_h5)
    # the options that fix the meaning of an iteration: the loops read them from the inputs of each impurity, with
    # which they are saved and compared by check_impurity_settings
    for Input, solver_params in zip(dmft_state.solver_inputs, impurity_params['solver']):
        Input['impurity_channels'] = impurity_channels
        Input['hund_coupling'] = solver_params['hund_coupling']
        if weiss_kp_grid is not None:
            Input['weiss_kp_grid'] = list(weiss_kp_grid)
    if impurity_channels == 'all':
        # the group of the site symmetry of each impurity from its generators (default: the identity)
        for solver_params, gf_struct in zip(impurity_params['solver'], embedding_1e.imp_block_structure):
            nbnd = gf_struct[0][1]
            generators = solver_params.get('site_symmetry', [np.eye(nbnd)])
            if any(np.shape(D) != (nbnd, nbnd) for D in generators):
                raise ValueError(f"edmft.impurity.site_symmetry: a list of {nbnd} x {nbnd} matrices for a shell of "
                                 f"{nbnd} orbitals")
            solver_params['site_symmetry'] = coqui_dmft.close_group(generators)
    
    coqui_mpi.barrier()

    for iteration in range(niter):

        if gw_params is not None and gw_iter_per_loop >= 1:
            # update GW solution with fixed impurity self-energies and polarizabilities
            _gw_loop(
                mf, h_int, proj_info, 
                dmft_state, coqui_chkpt_h5, 
                gw_params, embed_params, gw_iter_per_loop
            )

        if edmft_iter_per_loop >= 1:
            # Set the Green's function for the non-local RPA polarizability
            with HDFArchive(coqui_chkpt_h5, 'r') as ar:
                mbpt_final_iter = ar["scf/final_iter"]
                try:
                    gf_for_wloc_source = ar[f"scf/iter{mbpt_final_iter}/greens_func_source"]
                    gf_for_wloc_iteration = ar[f"scf/iter{mbpt_final_iter}/greens_func_iteration"]
                except KeyError:
                    gf_for_wloc_source = ar[f"scf/iter{mbpt_final_iter}/input_grp"]
                    gf_for_wloc_iteration = ar[f"scf/iter{mbpt_final_iter}/input_iter"]
            wloc_params["greens_func_source"] = gf_for_wloc_source
            wloc_params["greens_func_iteration"] = gf_for_wloc_iteration
            coqui_mpi.barrier()

            # inner EDMFT loop
            edmft_alg = {1: _edmft_loop, 2: _edmft_loop_fixed_gloc_and_wloc}
            try:
                edmft_impl = edmft_alg[inner_loop_alg]
            except KeyError:
                raise ValueError(f"Unknown inner_loop_alg={inner_loop_alg!r} (expected 1, or 2)")
        
            edmft_impl(
                mf, h_int, proj_info, dmft_state, solver_chkpt_h5, coqui_chkpt_h5, 
                gloc_params, wloc_params, impurity_params['solver'], embed_params, 
                iterative_params, edmft_iter_per_loop,
                w_loc_of_gw_step=gw_params is not None and gw_iter_per_loop == 1 and gw_params.get("save_w_loc", False),
                impurity_solver=impurity_solver, weiss_kp_grid=weiss_kp_grid
            )


def _gw_loop(mf, h_int, proj_info, 
             dmft_state, coqui_chkpt_h5, 
             gw_params, embed_params, gw_iter_per_loop):
    if gw_iter_per_loop < 1:
        return

    coqui_mpi = h_int.mpi()
    for gw_iteration in range(gw_iter_per_loop):
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            greens_func_source = "embed" if "embed" in ar.keys() else "scf"
            greens_func_iteration = ar[f"{greens_func_source}/final_iter"]
        coqui_mpi.barrier()

        # GW if gw_params presents
        gw_params["greens_func_source"] = greens_func_source
        gw_params["greens_func_iteration"] = greens_func_iteration
        coqui.run_gw(
            gw_params, h_int = h_int, projector_info = proj_info,
            local_polarizabilities = dmft_state.local_pi_w
        )
        coqui_mpi.barrier()

        # Don't upfold the results if gw_iter_per_loop==1. 
        # Not sure if this is the best choice, but it allows us to skip one upfolding in the common case of 
        # doing just one GW iteration per GW+EDMFT loop, which can save some disk space in the checkpoint h5.
        if gw_iter_per_loop > 1: 
            # Updates GW+EDMFT solution with the latest GW results while keeping the impurity solutions fixed.
            # Upfolding
            coqui.dmft_embed(
                mf, embed_params,
                projector_info = proj_info,
                local_hf_potentials = dmft_state.local_sigma_infty,
                local_sigma_dynamic = dmft_state.local_sigma_w
            )
            coqui_mpi.barrier()


def _check_real_orbitals(coqui_mpi, wloc_params, coqui_chkpt_h5):
    """
    ValueError if the symmetrization of V_loc and W_loc in the last downfolding, which assumes real orbitals, changed one of
    them by more than 1e-3 of its norm (permut_symm_change of downfolded_model). Used for impurity_channels = "all", whose
    solver gets every element of V and U; the imaginary parts that the symmetrization drops cannot be seen afterwards.
    """
    change = None
    if coqui_mpi.root():
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            model = ar[f"{wloc_params['greens_func_source']}/iter{wloc_params['greens_func_iteration']}/downfolded_model"]
            change = np.asarray(model["permut_symm_change"])
    change = mpi.bcast(change)
    if np.max(change) > 1e-3:
        raise ValueError(f"impurity_channels = \"all\" needs real orbitals: the symmetrization changes V_loc by "
                         f"{change[0]:.2e} and W_loc by {change[1]:.2e} of their norms")


def _local_interactions(h_int, wloc_params, proj_info, dmft_state, coqui_chkpt_h5, w_loc_of_gw_step):
    """
    Vloc and Wloc(tau) for the EDMFT loops. With w_loc_of_gw_step, the caller states that the last GW step of this cycle used the Green's
    function of wloc_params and the current local_pi_w; its W_loc (save_w_loc of run_gw) is then read from the checkpoint if that step
    wrote it (not on the dense path). Otherwise Pi and W are evaluated again.
    """
    coqui_mpi = h_int.mpi()
    saved = None
    if w_loc_of_gw_step:
        if coqui_mpi.root():
            with HDFArchive(coqui_chkpt_h5, 'r') as ar:
                it = ar[f"{wloc_params['greens_func_source']}/iter{wloc_params['greens_func_iteration']}"]
                model = it["downfolded_model"] if "downfolded_model" in it else {}
                if "gw_step_iter" in model and model["gw_step_iter"] == ar["scf/final_iter"]:
                    saved = np.asarray(model["Vloc_abcd"]), np.asarray(model["Uloc_wabcd"])
        saved = mpi.bcast(saved)
    if saved is not None:
        coqui.app_log(1, "W_loc: read from the checkpoint, written by the GW step of this cycle.\n")
        Vloc, Wloc_t = saved[0], dmft_state.iaft.w_to_tau_phsym(saved[1], stats='b')
    else:
        Vloc, Wloc_t = coqui.downfold_coulomb(
            h_int, wloc_params, projector_info=proj_info, local_polarizabilities=dmft_state.local_pi_w
        )
    if dmft_state.impurity_channels == 'all':
        _check_real_orbitals(coqui_mpi, wloc_params, coqui_chkpt_h5)
    return Vloc, Wloc_t


def _local_greens_functions(mf, gloc_params, proj_info, iaft, weiss_kp_grid):
    """
    Hloc [s][a][b], G_loc(tau) [t][s][a][b] and G_loc(iw) [w][s][a][b] of the correlated shell from the Green's function of
    gloc_params, for both EDMFT loops.

    G_loc(iw) and Hloc enter the Weiss field. With weiss_kp_grid they are those of that denser k mesh (dense_local_gf).
    G_loc(tau) is always that of the GW mesh: Sigma_dc and Pi_dc are made from it, so that the local self-energy of the
    lattice is Sigma_imp; with the dense G_loc in Sigma_dc the error of the GW mesh in the local part would stay.
    W_loc, mu and the density of the lattice are also those of the GW mesh.
    """
    Hloc, Gloc_t = coqui.downfold_local_gf(mf, gloc_params, projector_info=proj_info)
    if weiss_kp_grid is None:
        return Hloc, Gloc_t, coqui.downfold_local_gf_w(mf, gloc_params, projector_info=proj_info)

    checkpoint = f"{gloc_params['outdir']}/{gloc_params['prefix']}.mbpt.h5"
    group = f"{gloc_params['greens_func_source']}/iter{gloc_params['greens_func_iteration']}"
    h_eff, kpoints, kp_grid, mu, recv = lattice_h_eff(checkpoint, group, proj_info, iaft)
    Gloc_w, shift = dense_local_gf(h_eff, kpoints, kp_grid, weiss_kp_grid, mu, iaft, recv)
    return Hloc - shift * np.eye(Hloc.shape[-1]), Gloc_t, Gloc_w


def _edmft_loop(mf, h_int, proj_info, dmft_state, solver_chkpt_h5, coqui_chkpt_h5, 
               gloc_params, wloc_params, solver_params_list, embed_params,
               iterative_params, num_iter, w_loc_of_gw_step=False, impurity_solver=None, weiss_kp_grid=None):

    coqui_mpi = mf.mpi()

    for iteration in range(num_iter):
        with HDFArchive(coqui_chkpt_h5, 'r') as ar:
            greens_func_source = "embed" if "embed" in ar.keys() else "scf"
            greens_func_iteration = ar[f"{greens_func_source}/final_iter"]

        # downfold for W_loc
        # greens_func_source and greens_func_iteration should be fixed during the inner loop
        Vloc, Wloc_t = _local_interactions(
            h_int, wloc_params, proj_info, dmft_state, coqui_chkpt_h5, w_loc_of_gw_step and iteration == 0
        )

        # downfold for G_loc
        gloc_params["greens_func_source"] = greens_func_source
        gloc_params["greens_func_iteration"] = greens_func_iteration
        Hloc, Gloc_t, Gloc_w = _local_greens_functions(mf, gloc_params, proj_info, dmft_state.iaft, weiss_kp_grid)

        if coqui_mpi.root():
            dmft_state.iaft.check_leakage(Gloc_t, stats='f', name='Gloc in the full MLWF space')
            dmft_state.iaft.check_leakage_phsym(Wloc_t, stats='b', name='Wloc in the full MLWF space')

        # Convert spin axis → list of length nspin
        Vloc, Wloc_t = [Vloc], [Wloc_t]
        Gloc_t = [Gloc_t[:, s] for s in range(Gloc_t.shape[1])]
        Gloc_w = [Gloc_w[:, s] for s in range(Gloc_w.shape[1])]
        Hloc = [Hloc[s] for s in range(Hloc.shape[0])]
        if mf.nspin() == 1:
            Gloc_t = [Gloc_t[0], Gloc_t[0].copy()]
            Gloc_w = [Gloc_w[0], Gloc_w[0].copy()]
            Hloc = [Hloc[0], Hloc[0].copy()]

        # Extract local Green's function and screened interactions for each impurity
        Gloc_C    = dmft_state.embedding['1e'].extract(Gloc_t)   # block matrix
        Gloc_w_C  = dmft_state.embedding['1e'].extract(Gloc_w)   # pointwise G^loc(iw), block matrix
        Hloc_C    = dmft_state.embedding['1e'].extract(Hloc)     # static local one-body term
        Vloc_C    = dmft_state.embedding['2e'].extract(Vloc)
        Wloc_C    = dmft_state.embedding['2e'].extract(Wloc_t)
        Vloc_C    = [ V[0] for V in Vloc_C ]      # spinless
        Wloc_C    = [ W_t[0] for W_t in Wloc_C ]  # spinless

        for imp_index, (G_t, G_w, H, W_t, V) in enumerate(zip(Gloc_C, Gloc_w_C, Hloc_C, Wloc_C, Vloc_C)):
            coqui_dmft.print_title_box(f"IMPURITY {imp_index}")

            solver_params = solver_params_list[imp_index]
            Res, Input = dmft_state.solver_results[imp_index], dmft_state.solver_inputs[imp_index]
            Input['Gloc_t'] = G_t
            Input['Gloc_w'] = G_w
            Input['Hloc'] = coqui_dmft.blk_arr_to_arr(H, Input['gf_struct'])
            Input['Wloc_t'] = coqui_dmft.chemistry_to_product_basis(W_t)
            Input['Vloc'] = coqui_dmft.chemistry_to_product_basis(V)

            coqui_dmft.fit_local_results_boson(
                Input, dmft_state.iaft, solver_params.get("causal_projection")
            )

            # Save previous Weiss fields before updating (for convergence check)
            prev_g_weiss_iw = Input.get('g_weiss_iw')
            prev_u_weiss_iw = Input.get('u_weiss_iw')
            prev_h0 = Input.get('h0')

            # Fermionic and bosonic Weiss fields
            # h0: (nspin, norb, norb), delta_iw: (niw, nspin, norb, norb)
            Input['g_weiss_iw'], Input['u_weiss_iw'], Input['h0'], Input['delta_iw'] = _compute_weiss_fields(
                coqui_mpi, Res, Input, solver_params, dmft_state.iaft
            )
            Input['u_weiss_iw'] = coqui_dmft.fit_u_weiss(
                Input['u_weiss_iw'], dmft_state.iaft, solver_params.get("causal_projection")
            )

            Ub, Ubp, Jb_spin, Jb_pair = coqui_dmft.hubbard_kanamori_coulomb(Input['Vloc'])
            U, Up, J_spin, J_pair = coqui_dmft.hubbard_kanamori_coulomb(Input['Vloc']+Input['u_weiss_iw'][0])
            gloc_t_arr = coqui_dmft.blk_arr_to_arr(Input['Gloc_t'], Input["gf_struct"])
            dm = -dmft_state.iaft.tau_interpolate(gloc_t_arr, dmft_state.iaft.beta, 'f')[0]
            g_beta_half = -dmft_state.iaft.tau_interpolate(gloc_t_arr, dmft_state.iaft.beta/2, 'f')[0]
            Input['density'] = (np.diag(dm[0]).sum() + np.diag(dm[1]).sum()).real
            coqui.app_log(1, "Bare/static orbital-averaged interactions for the impurity")
            coqui.app_log(1, "----------------------------------------------------------")
            coqui.app_log(1, f"  intra-orbital                  = {Ub*Hartree_eV:.4f}, {U*Hartree_eV:.4f} eV")
            coqui.app_log(1, f"  inter-orbital                  = {Ubp*Hartree_eV:.4f}, {Up*Hartree_eV:.4f} eV")
            coqui.app_log(1, f"  Hund's coupling (spin-flip)    = {Jb_spin*Hartree_eV:.4f}, {J_spin*Hartree_eV:.4f} eV")
            coqui.app_log(1, f"  Hund's coupling (pair-hopping) = {Jb_pair*Hartree_eV:.4f}, {J_pair*Hartree_eV:.4f} eV\n")

            # For metals, beta * G(beta/2) saturates with increasing beta
            # For insulators, beta * G(beta/2) decays exponentially to zero with increasing beta
            coqui.app_log(1, "Spectral weight proxy at Fermi level (eV^-1): A(w) ~ -beta/pi * G_loc(tau=beta/2)")
            coqui.app_log(1, "--------------------------------------------------------------")
            coqui.app_log(1, f"  Spin up:   {(dmft_state.iaft.beta/np.pi) * np.diag(g_beta_half[0]).real / Hartree_eV}")
            coqui.app_log(1, f"  Spin down: {(dmft_state.iaft.beta/np.pi) * np.diag(g_beta_half[1]).real / Hartree_eV}\n")

            coqui.app_log(1, "Local densities ")
            coqui.app_log(1, "-------------------")
            coqui.app_log(1, f"  Total: {Input['density']:.4f}")
            coqui.app_log(1, f"  Spin up: {np.diag(dm[0]).real}")
            coqui.app_log(1, f"  Spin down: {np.diag(dm[1]).real}\n")

            dmft_state.save_impurity_inputs(solver_chkpt_h5, imp_index)

            _solve_impurity(coqui_mpi, Input, Res, solver_params, dmft_state.iaft, prev_h0, prev_u_weiss_iw,
                            impurity_solver)
            # Causal projection
            coqui_dmft.fit_impurity_results_boson(
                Res, dmft_state.iaft, solver_params.get("causal_projection"))

            conv_metrics = _edmft_convergence_check(coqui_mpi, imp_index, Input, Res, dmft_state.iaft,
                                                    prev_g_weiss_iw, prev_u_weiss_iw)

            # Store convergence metrics array: [U_w0, A_w0, diff_g, diff_g_weiss, diff_u_weiss, diff_w, Sigma_w1]
            if coqui_mpi.root():
                A_w0  = float(np.mean((dmft_state.iaft.beta / np.pi) * np.diag(g_beta_half[0]+g_beta_half[1]).real)) * 0.5

                w1_idx = np.where(dmft_state.iaft.wn_mesh(stats='fermion') == 1)[0][0]
                sigma_w0 = 0.0
                norb_tot = 0
                for sigma_blk in Res['Sigma_iw_data']:
                    sigma_w0 += np.sum(np.diag(sigma_blk[w1_idx]).imag)
                    norb_tot += sigma_blk.shape[1]  # number of orbitals in the block
                sigma_w0 = sigma_w0 / norb_tot  # average over all orbitals

                Sigma_imp_iw0 = Res['Sigma_iw_data']
                Res['convergence'] = np.array([
                    U, A_w0,
                    conv_metrics['diff_g'], conv_metrics['diff_g_weiss'],
                    conv_metrics['diff_u_weiss'], conv_metrics['diff_w'], 
                    sigma_w0
                ])

            # GW double counting contributions (current implementation uses Gloc/Wloc inputs)
            _double_counting(Input, Res, dmft_state.iaft)

            # mixing impurity and dc solutions to facilitate convergence
            dmft_state.damp_impurity_results(
                solver_chkpt_h5, mixing=iterative_params.get('mixing', 0.7), impurity_indices=[imp_index],
                mix_in_first_iter=iterative_params.get('mix_in_first_iter', True)
            )

            # save solver results for current impurity
            dmft_state.save_impurity_results(solver_chkpt_h5, imp_index)
            
        # Embed impurity results
        dmft_state.embed_impurity_results()

        # Upfolding
        coqui.dmft_embed(
            mf, embed_params,
            projector_info = proj_info,
            local_hf_potentials = dmft_state.local_sigma_infty,
            local_sigma_dynamic = dmft_state.local_sigma_w
        )
        dmft_state.iteration += 1
        coqui_mpi.barrier()


def _edmft_loop_fixed_gloc_and_wloc(
        mf, h_int, proj_info, dmft_state, solver_chkpt_h5, coqui_chkpt_h5, 
        gloc_params, wloc_params, solver_params_list, embed_params,
        iterative_params, num_iter, w_loc_of_gw_step=False, impurity_solver=None, weiss_kp_grid=None):
    coqui_mpi = mf.mpi()
    with HDFArchive(coqui_chkpt_h5, 'r') as ar:
        greens_func_source = "embed" if "embed" in ar.keys() else "scf"
        greens_func_iteration = ar[f"{greens_func_source}/final_iter"]

    # downfold for W_loc
    # greens_func_source and greens_func_iteration should be fixed during the inner loop
    Vloc, Wloc_t = _local_interactions(h_int, wloc_params, proj_info, dmft_state, coqui_chkpt_h5, w_loc_of_gw_step)

    # downfold for G_loc
    gloc_params["greens_func_source"] = greens_func_source
    gloc_params["greens_func_iteration"] = greens_func_iteration
    Hloc, Gloc_t, Gloc_w = _local_greens_functions(mf, gloc_params, proj_info, dmft_state.iaft, weiss_kp_grid)

    if coqui_mpi.root():
        dmft_state.iaft.check_leakage(Gloc_t, stats='f', name='Gloc in the full MLWF space')
        dmft_state.iaft.check_leakage_phsym(Wloc_t, stats='b', name='Wloc in the full MLWF space')

    # Convert spin axis → list of length nspin
    Gloc_t = [Gloc_t[:, s] for s in range(Gloc_t.shape[1])]
    Gloc_w = [Gloc_w[:, s] for s in range(Gloc_w.shape[1])]
    Hloc = [Hloc[s] for s in range(Hloc.shape[0])]
    if mf.nspin() == 1:
        Gloc_t = [Gloc_t[0], Gloc_t[0].copy()]
        Gloc_w = [Gloc_w[0], Gloc_w[0].copy()]
        Hloc = [Hloc[0], Hloc[0].copy()]

    # Extract local Green's function and screened interactions for each impurity
    Gloc_C    = dmft_state.embedding['1e'].extract(Gloc_t)   # block matrix
    Gloc_w_C  = dmft_state.embedding['1e'].extract(Gloc_w)   # pointwise G^loc(iw), block matrix
    Hloc_C    = dmft_state.embedding['1e'].extract(Hloc)     # static local one-body term
    Vloc_C    = dmft_state.embedding['2e'].extract([Vloc])    # (norb, norb, norb, norb)
    Wloc_C    = dmft_state.embedding['2e'].extract([Wloc_t]) # (nts, norb, norb, norb, norb)
    Vloc_C    = [ V[0] for V in Vloc_C ]      # spinless
    Wloc_C    = [ W_t[0] for W_t in Wloc_C ]  # spinless

    for iteration in range(num_iter):
        for imp_index, (G_t, G_w, H, W_t, V) in enumerate(zip(Gloc_C, Gloc_w_C, Hloc_C, Wloc_C, Vloc_C)):
            coqui_dmft.print_title_box(f"IMPURITY {imp_index}")

            solver_params = solver_params_list[imp_index]
            Res, Input = dmft_state.solver_results[imp_index], dmft_state.solver_inputs[imp_index]
            Input['Gloc_t'] = G_t
            Input['Gloc_w'] = G_w
            Input['Hloc'] = coqui_dmft.blk_arr_to_arr(H, Input['gf_struct'])
            Input['Wloc_t'] = coqui_dmft.chemistry_to_product_basis(W_t)
            Input['Vloc'] = coqui_dmft.chemistry_to_product_basis(V)

            coqui_dmft.fit_local_results_boson(
                Input, dmft_state.iaft, solver_params.get("causal_projection"))

            # Save previous Weiss fields before updating (for convergence check)
            prev_g_weiss_iw = Input.get('g_weiss_iw')
            prev_u_weiss_iw = Input.get('u_weiss_iw')
            prev_h0 = Input.get('h0')

            # Fermionic and bosonic Weiss fields
            # h0: (nspin, norb, norb), delta_iw: (niw, nspin, norb, norb)
            Input['g_weiss_iw'], Input['u_weiss_iw'], Input['h0'], Input['delta_iw'] = _compute_weiss_fields(
                coqui_mpi, Res, Input, solver_params, dmft_state.iaft
            )
            Input['u_weiss_iw'] = coqui_dmft.fit_u_weiss(
                Input['u_weiss_iw'], dmft_state.iaft, solver_params.get("causal_projection")
            )

            Ub, Ubp, Jb_spin, Jb_pair = coqui_dmft.hubbard_kanamori_coulomb(Input['Vloc'])
            U, Up, J_spin, J_pair = coqui_dmft.hubbard_kanamori_coulomb(Input['Vloc']+Input['u_weiss_iw'][0])
            dm = -dmft_state.iaft.tau_interpolate(
                coqui_dmft.blk_arr_to_arr(Input['Gloc_t'], Input["gf_struct"]),
                dmft_state.iaft.beta, 'f')[0]
            g_beta_half = -dmft_state.iaft.tau_interpolate(
                coqui_dmft.blk_arr_to_arr(Input['Gloc_t'], Input["gf_struct"]),
                dmft_state.iaft.beta/2, 'f')[0]
            Input['density'] = (np.diag(dm[0]).sum() + np.diag(dm[1]).sum()).real
            coqui.app_log(1, "Bare/static orbital-averaged interactions for the impurity")
            coqui.app_log(1, "----------------------------------------------------------")
            coqui.app_log(1, f"  intra-orbital                  = {Ub*Hartree_eV:.4f}, {U*Hartree_eV:.4f} eV")
            coqui.app_log(1, f"  inter-orbital                  = {Ubp*Hartree_eV:.4f}, {Up*Hartree_eV:.4f} eV")
            coqui.app_log(1, f"  Hund's coupling (spin-flip)    = {Jb_spin*Hartree_eV:.4f}, {J_spin*Hartree_eV:.4f} eV")
            coqui.app_log(1, f"  Hund's coupling (pair-hopping) = {Jb_pair*Hartree_eV:.4f}, {J_pair*Hartree_eV:.4f} eV\n")

            # For metals, beta * G(beta/2) saturates with increasing beta
            # For insulators, beta * G(beta/2) decays exponentially to zero with increasing beta
            coqui.app_log(1, "Spectral weight proxy at Fermi level: A(w) ~ -beta/pi * G_loc(tau=beta/2)")
            coqui.app_log(1, "---------------------------------------------------------")
            coqui.app_log(1, f"  Spin up:   {(dmft_state.iaft.beta/np.pi) * np.diag(g_beta_half[0]).real}")
            coqui.app_log(1, f"  Spin down: {(dmft_state.iaft.beta/np.pi) * np.diag(g_beta_half[1]).real}\n")

            coqui.app_log(1, "Local densities ")
            coqui.app_log(1, "-------------------")
            coqui.app_log(1, f"Total: {Input['density']:.4f}")
            coqui.app_log(1, f"Spin up: {np.diag(dm[0]).real}")
            coqui.app_log(1, f"Spin down: {np.diag(dm[1]).real}\n")

            dmft_state.save_impurity_inputs(solver_chkpt_h5, imp_index)

            _solve_impurity(coqui_mpi, Input, Res, solver_params, dmft_state.iaft, prev_h0, prev_u_weiss_iw,
                            impurity_solver)
            # Causal projection
            coqui_dmft.fit_impurity_results_boson(
                Res, dmft_state.iaft, solver_params.get("causal_projection"))

            conv_metrics = _edmft_convergence_check(coqui_mpi, imp_index, Input, Res, dmft_state.iaft,
                                                      prev_g_weiss_iw, prev_u_weiss_iw)

            # Store convergence metrics array: [U_w0, A_w0, diff_g, diff_g_weiss, diff_u_weiss, diff_w]
            if coqui_mpi.root():
                A_w0  = float(np.mean((dmft_state.iaft.beta / np.pi) * np.diag(g_beta_half[0]+g_beta_half[1]).real)) * 0.5
                Res['convergence'] = np.array([
                    U, A_w0,
                    conv_metrics['diff_g'], conv_metrics['diff_g_weiss'],
                    conv_metrics['diff_u_weiss'], conv_metrics['diff_w']
                ])

            # GW double counting contributions
            _double_counting(Input, Res, dmft_state.iaft)

            # mixing impurity and dc solutions to facilitate convergence
            dmft_state.damp_impurity_results(
                solver_chkpt_h5, mixing = iterative_params.get('mixing', 0.7), impurity_indices=[imp_index],
                mix_in_first_iter=iterative_params.get('mix_in_first_iter', True)
            )

            # save solver results for current impurity
            dmft_state.save_impurity_results(solver_chkpt_h5, imp_index)

        # Embed impurity results
        dmft_state.embed_impurity_results()

        dmft_state.iteration += 1
        coqui_mpi.barrier()

    # Upfolding
    coqui.dmft_embed(
        mf, embed_params,
        projector_info = proj_info,
        local_hf_potentials = dmft_state.local_sigma_infty,
        local_sigma_dynamic = dmft_state.local_sigma_w
    )
    coqui_mpi.barrier()


# entries of an impurity dictionary that CoQuí uses; with impurity_channels = "all" the others go to the impurity solver
_KEYS_OF_COQUI = ('init_imp_results', 'degenerate_blk', 'degenerate_blk_thresh', 'screen_j', 'causal_projection',
                  'chemical_potential', 'set_sigma_infty_to_dc', 'site_symmetry', 'hund_coupling')


def _real_part(X, name):
    """X.real, with a warning if the imaginary part, zero for real orbitals, is not small."""
    imag = np.linalg.norm(X.imag)
    if imag > 1e-3 * np.linalg.norm(X):
        coqui.app_log(1, f"[WARNING] the imaginary part of {name} is {imag:.2e} of norm {np.linalg.norm(X):.2e}; it is "
                         f"dropped. Are the orbitals real?")
    return X.real


def _solve_impurity_all_pairs(impurity_solver, Input, iaft, symmetry, parameters, mu_imp=0.0):
    """
    Results of one impurity for impurity_channels = "all" (the keys of Res): impurity_solver is called with the arrays of
    Input averaged over the site symmetry [g][a][b], and its results are averaged again; W_imp and chi follow from its Pi.
    The interface of impurity_solver is described in run_gw_edmft. parameters is the impurity dictionary.
    """
    gf_struct = Input['gf_struct']
    nbnd = Input['h0'].shape[-1]
    # 1. the inputs have to be invariant under the site symmetry
    for name, X, pairs in (('Hloc', Input['Hloc'], False), ('Delta', Input['delta_iw'], False),
                           ('V', Input['Vloc'], True), ('Wloc', Input['Wloc_t'], True)):
        change = np.linalg.norm(coqui_dmft.average_over_symmetry(X, symmetry, pairs) - X)
        if change > 1e-3 * np.linalg.norm(X):
            coqui.app_log(1, f"[WARNING] {name} is not invariant under site_symmetry: the average changes it by "
                             f"{change:.2e} of norm {np.linalg.norm(X):.2e}")

    # 2. arguments: h0 - mu_imp and Delta, V and U(iw) - V, averaged over the symmetry. V_loc of downfold_coulomb is
    #    real and symmetric in ab and in cd (complex orbitals are refused by _check_real_orbitals)
    h0 = coqui_dmft.average_over_symmetry(_real_part(Input['h0'], 'h0'), symmetry)
    h0 = h0 - mu_imp * np.eye(nbnd)
    delta = coqui_dmft.average_over_symmetry(Input['delta_iw'], symmetry)
    V = coqui_dmft.average_over_symmetry(Input['Vloc'].real, symmetry, pairs=True)
    U_iw = coqui_dmft.average_over_symmetry(_real_part(Input['u_weiss_iw'], 'U(iw)'), symmetry, pairs=True)

    # 3. the solver
    extras = {key: value for key, value in parameters.items() if key not in _KEYS_OF_COQUI}
    result = impurity_solver(iaft, h0, delta, V, U_iw, symmetry=symmetry, density=Input['density'], **extras)

    nw_f, nw_b = delta.shape[0], U_iw.shape[0]
    shapes = {'G_iw': (nw_f, 2, nbnd, nbnd), 'Sigma_infty': (2, nbnd, nbnd), 'Sigma_iw': (nw_f, 2, nbnd, nbnd),
              'Pi_iw': (nw_b,) + (nbnd,) * 4, 'density': (2, nbnd)}
    for key, shape in shapes.items():
        if key not in result:
            raise KeyError(f"impurity_solver: the result has no {key}")
        if np.shape(result[key]) != shape:
            raise ValueError(f"impurity_solver: {key} has the shape {np.shape(result[key])}, not {shape}")

    # 4. results averaged over the symmetry, complex for the mixing and the double counting
    one_body = {key: coqui_dmft.average_over_symmetry(np.asarray(result[key], dtype=complex), symmetry)
                for key in ('G_iw', 'Sigma_infty', 'Sigma_iw')}
    Pi = coqui_dmft.average_over_symmetry(np.asarray(result['Pi_iw'], dtype=complex), symmetry, pairs=True)
    # the solver's densities as they are: the average of the diagonal alone would miss the off-diagonal density matrix
    occupations = np.asarray(result['density'])
    # 5. W_imp - V and chi from Pi
    W, chi = coqui_dmft.screened_from_polarization(V, U_iw, Pi)

    results = {key: value for key, value in result.items() if key not in shapes}
    results.update({
        'G_iw_data': coqui_dmft.arr_to_blk_arr(one_body['G_iw'], gf_struct),
        'Sigma_infty': coqui_dmft.arr_to_blk_arr(one_body['Sigma_infty'], gf_struct),
        'Sigma_iw_data': coqui_dmft.arr_to_blk_arr(one_body['Sigma_iw'], gf_struct),
        'Pi_iw_data': [Pi], 'W_iw_data': [W], 'Chi_iw_data': [chi],
        'orbital_occupations': occupations, 'density': occupations.sum(),
        'mu_imp': mu_imp, 'impurity_channels': 'all'
    })
    coqui.app_log(1, f"Total impurity densities = {results['density']}")
    coqui.app_log(1, f"Convergence of impurity density: {results['density'] - Input['density']}\n")
    return results


def _solve_impurity(coqui_mpi, Input, Res, solver_params, iaft, prev_h0, prev_u_weiss_iw, impurity_solver):
    """
    Solves one impurity problem from its inputs Input and stores the results in Res, for both EDMFT loops: with
    impurity_solver for impurity_channels = "all", else with CT-SEG. prev_h0 and prev_u_weiss_iw, the Weiss fields of
    the iteration before (None if there are none), enter the predicted mu_imp.
    """
    mu_params = solver_params.get('chemical_potential') or {}
    mu_imp = 0.0
    if mu_params.get('update', 'search') == 'predict':
        mu_imp = _predict_mu_imp(Input, Res, prev_h0, prev_u_weiss_iw, mu_params)

    if Input['impurity_channels'] == 'all':
        # arrays to the solver that was passed to run_gw_edmft
        Res.update(_solve_impurity_all_pairs(
            impurity_solver, Input, iaft, solver_params['site_symmetry'], solver_params, mu_imp
        ))
    else:
        # TRIQS containers to CT-SEG, on the meshes of the impurity
        Res.update(_solve_impurity_ctseg(
            coqui_mpi, Input, solver_params, iaft, {"fermion": Res['iw_mesh_f'], "boson": Res['iw_mesh_b']}, mu_imp
        ))


def _solve_impurity_ctseg(coqui_mpi, Input, solver_params, iaft, triqs_iw_mesh, mu_imp):
    """
    Results of one density-density impurity from CT-SEG (the keys of Res): the inputs of Input as TRIQS containers on
    triqs_iw_mesh (the argument of to_triqs_containers), symmetrized over degenerate_blk, the solver, and its results as
    arrays on the nodes of iaft. mu_imp is used for chemical_potential.update = "predict" only. Called by _solve_impurity
    and solve_impurities_from_chkpt. The degenerate blocks of degenerate_blk_thresh are kept in solver_params.
    """
    gf_struct = Input['gf_struct']
    # 1. TRIQS containers
    h0, delta_iw, h_int, u_weiss_iw = coqui_dmft.to_triqs_containers(
        Input['h0'], Input['delta_iw'], _solver_interaction(Input), Input['u_weiss_iw'],
        iaft, gf_struct = gf_struct,
        triqs_iw_mesh = triqs_iw_mesh,
        density_hamiltonian = True, real_hamiltonian = True,
        screen_j_in_u_dd = solver_params.get('screen_j', False)
    )

    # 2. equal blocks: analyzed in the first iteration and cached for the later ones
    if solver_params.get('degenerate_blk') is None and solver_params.get('degenerate_blk_thresh'):
        coqui.app_log(2, "Analyzing block symmetries via the hybridization function...\n")
        solver_params['degenerate_blk'] = modest.analyze_degenerate_blocks(
            delta_iw, threshold=solver_params['degenerate_blk_thresh']
        )
    degenerate_blk = solver_params.get('degenerate_blk')
    if degenerate_blk is not None:
        coqui_dmft.print_degenerate_blks(degenerate_blk, gf_struct)
        delta_iw   = modest.symmetrize(delta_iw, degenerate_blk)
        h0         = coqui_dmft.symmetrize_h0_op(h0, degenerate_blk, gf_struct)
        h_int      = coqui_dmft.symmetrize_h_int_op(h_int, degenerate_blk, gf_struct)
        u_weiss_iw = coqui_dmft.symmetrize_blk2_gf(u_weiss_iw, degenerate_blk, gf_struct)

    # 3. solver, then sigma_imp, vhf_imp and pi_imp from the triqs Gfs to arrays on the nodes of iaft
    results = _solver_inner_loop(coqui_mpi, h0, delta_iw, u_weiss_iw, h_int, Input['density'],
                                 mu_imp_predicted=mu_imp, **solver_params)
    results.update(coqui_dmft.imp_results_to_raw_data(
        results['G_iw'], results['Sigma_iw'], results['W_iw'], results['Pi_iw'], iaft)
    )
    return results


def _solver_interaction(Input):
    """
    Static interaction V [a][b][c][d] of the density-density containers of one impurity, for both impurity solutions of
    this module: the bare V, or, for Input['hund_coupling'] = "weiss", V with the static J of the Weiss field.
    """
    if Input['hund_coupling'] != "weiss":
        return Input['Vloc']
    V = coqui_dmft.static_pair_interaction(Input['Vloc'], Input['u_weiss_iw'])
    J = coqui_dmft.hubbard_kanamori_coulomb(V)[3]
    coqui.app_log(1, f"hund_coupling = \"weiss\": J of the impurity solver and of Sigma_dc = {J * Hartree_eV:.4f} eV\n")
    return V


def _double_counting(Input, Res, iaft):
    """
    GW double counting of one impurity (Sigma_infty_dc, Sigma_iw_dc_data, Pi_iw_dc_data of Res), called by both EDMFT loops
    after the impurity solution. For impurity_channels = "all", Pi_dc has all pairs, and Pi_imp takes from it what the
    impurity solver does not have.
    """
    Res.update(
        coqui_dmft.solve_gw_dc(
            coqui_dmft.blk_arr_to_arr(Input['Gloc_t'], Res['gf_struct']),
            Input['Vloc'], Input['Wloc_t'], Input['u_weiss_iw'],
            iaft, density_only=Input['impurity_channels'] == 'density',
            gf_struct=Res['gf_struct'], hund_coupling=Input['hund_coupling']
        )
    )
    if Input['impurity_channels'] == 'all':
        Res['Pi_iw_data'][0] = coqui_dmft.replace_antisymmetric_pairs(Res['Pi_iw_data'][0], Res['Pi_iw_dc_data'][0])


def _compute_weiss_fields(coqui_mpi, imp_results, imp_inputs, solver_params, iaft):

    density_only = imp_inputs['impurity_channels'] == 'density'
    gloc_t_mat = coqui_dmft.blk_arr_to_arr(imp_inputs['Gloc_t'], imp_inputs['gf_struct'])
    gloc_w_mat = coqui_dmft.blk_arr_to_arr(imp_inputs['Gloc_w'], imp_inputs['gf_struct'])

    if imp_results['Sigma_iw_data'] is not None:
        if solver_params.get('set_sigma_infty_to_dc', False):
            vhf_imp =  imp_results['Sigma_infty_dc']
        else:
            vhf_imp =  imp_results['Sigma_infty']

        if imp_inputs['screen_type'] == 'rpa':
            coqui.app_log(2, "screen_type = \"rpa\" -> "
                             "Set impurity polarizability to RPA for bosonic Weiss field.\n")
            # eval Pi_dc using the current Gloc
            pi_imp = iaft.tau_to_w_phsym(
                coqui_dmft.eval_pi_rpa(gloc_t_mat, density_only=density_only), stats='b'
            )
        else:
            pi_imp = imp_results['Pi_iw_data'][0] if imp_results['Pi_iw_data'] else None

        if imp_inputs['hund_coupling'] == 'weiss':
            # the pairs, which the density-density solver does not have, from the bubble of G_loc as in Pi_dc
            pi_imp = coqui_dmft.fill_pairs_with_bubble(pi_imp, gloc_t_mat, iaft)

        return (
            coqui_dmft.compute_weiss_fields_w(
                iaft = iaft,
                local_gf = {
                    "Gloc_t": gloc_t_mat,
                    "Gloc_w": gloc_w_mat,
                    "Hloc": imp_inputs['Hloc'],
                    "Wloc_t": imp_inputs['Wloc_t'],
                    "Vloc": imp_inputs['Vloc']
                },
                impurity_selfenergies = {
                    "Vhf_imp": coqui_dmft.blk_arr_to_arr(vhf_imp, imp_results['gf_struct']),
                    "Sigma_imp_w": coqui_dmft.blk_arr_to_arr(imp_results['Sigma_iw_data'], imp_results['gf_struct']),
                    "Pi_imp_w": pi_imp
                },
                density_only=density_only
            )
        )
    else:
        return (
            coqui_dmft.init_weiss_fields_w(
                iaft = iaft,
                local_gf = {
                    "Gloc_t": gloc_t_mat,
                    "Gloc_w": gloc_w_mat,
                    "Hloc": imp_inputs['Hloc'],
                    "Wloc_t": imp_inputs['Wloc_t'],
                    "Vloc": imp_inputs['Vloc']
                },
                init_imp_results = solver_params.get('init_imp_results', 'dc'),
                density_only=density_only, hund_coupling=imp_inputs['hund_coupling']
            )
        )


def _mean_density_density_interaction(V_abcd):
    """
    Density-density interaction of the product-basis tensor V_abcd (V_pb[i,j,k,l] <-> c+_j c+_k c_l c_i,
    see triqs_utils.v_pb_to_triqs_notation) averaged over the n_orb(2 n_orb - 1) spin-orbital pairs:
        U_bar = [sum_a V_aaaa + sum_{a != b} (2 V_aabb - V_abab)] / (n_orb (2 n_orb - 1)),
    i.e. [U + (n_orb - 1)(2U' - J)] / (2 n_orb - 1) for Kanamori, and U for one orbital.
    """
    norb = V_abcd.shape[0]
    total = sum(V_abcd[a, a, a, a].real for a in range(norb))
    total += sum(2 * V_abcd[a, a, b, b].real - V_abcd[a, b, a, b].real
                 for a in range(norb) for b in range(norb) if a != b)
    return total / (norb * (2 * norb - 1))


def _predict_mu_imp(Input, Res, prev_h0, prev_u_weiss_iw, mu_params):
    """
    Impurity level correction mu_imp for chemical_potential.update = "predict", without extra solves.

    The impurity solver sees the level h0^(k) - mu_imp_k. h0 = lim_{w->inf} [iw - G0^{-1}(iw)] is the static
    level of the Weiss field, G0^{-1} = Gloc^{-1} + Sigma_imp, and already contains the lattice chemical
    potential. mu_imp is an impurity-only correction, not a chemical potential, defined by
        N_k(h0^(k) - mu_imp_k) = N_target,
    with N the total impurity occupation (all spins and orbitals).
    CT-SEG builds Sigma_imp with the shifted level, so Sigma_imp carries +mu_imp and the next h0 moves by about
    -alpha*mu_imp (alpha: mixing). At the GW+EDMFT fixed point mu_imp = 0, and it does not change the solution,
    only the convergence speed: h0 lags changes of U(nu=0) because it carries the previous, damped Sigma_imp.

    "search" solves the equation above by bisection, at several extra solves. Here one Newton step is taken
    from the previous solve, whose occupation N_{k-1} at the effective level
        eps_{k-1} = <h0^(k-1)> - mu_imp_{k-1},    <h0> = average of Re diag(h0) over spins and orbitals,
    is known. To first order in the level, N_k(eps) ~ N_{k-1} - |dN/deps| (eps - eps_{k-1} + d_H), so
        eps_k = eps_{k-1} - d_H - gain (N_target - N_{k-1}),    mu_imp_k = <h0^(k)> - eps_k,
        d_H = (1/norb) sum_{a,b} dU_aabb(nu=0) N_{k-1}/norb,    dU = U_k - U_{k-1}  (static Hartree shift),
    with |dN/deps|^{-1} replaced by a constant gain, which stays finite in a gap.
    - Expanding in eps, not in mu_imp, cancels the change of h0 between iterations (lattice mu included).
    - Once U(0) is stationary (dU = 0), a stationary eps requires N = N_target if gain > 0: the fixed point
      of the bisection. With gain = 0 nothing constrains N: the first density error is carried forward and
      mu_imp stays nonzero.
    - The default gain is U_bar = _mean_density_density_interaction(Vloc + u_weiss(nu=0)), the static interaction of
      the impurity. The feedback acts on the total density, whose RPA response to a uniform level shift is
      |dN/deps| = 2 norb chi0 / (1 + chi0 (2 norb - 1) U_bar),
      so the per-iteration factor 1 - gain |dN/deps| stays above -1/(2 norb - 1): in this estimate the
      feedback never diverges, and for one orbital it is at most marginally oscillatory (chi0 U >> 1). A gain above
      about twice U_bar, such as the bare Vloc of a strongly screened shell, can diverge.

    Returns 0 when no previous solve exists, and the stored mu_imp of the previous solve when its h0 or
    u_weiss_iw is not available (first iteration after a restart, or a restart from results without a stored
    density).
    """
    if prev_h0 is None or prev_u_weiss_iw is None or 'density' not in Res:
        mu_imp = float(np.real(Res.get('mu_imp', 0.0)))
        coqui.app_log(1, f"Impurity chemical potential prediction: no previous h0/u_weiss/density, "
                         f"keeping the previous mu_imp = {mu_imp:.6f}\n")
        return mu_imp
    level = lambda h: np.mean([np.diag(h_s).real.mean() for h_s in h])
    norb = Input['h0'].shape[-1]
    dU = (Input['u_weiss_iw'][0] - prev_u_weiss_iw[0]).real
    dU_dd = np.array([[dU[a, a, b, b] for b in range(norb)] for a in range(norb)])
    n_prev = float(np.real(Res['density']))
    d_hartree = np.mean(dU_dd.sum(axis=1)) * n_prev / norb
    gain = mu_params.get('gain', _mean_density_density_interaction(Input['Vloc'] + Input['u_weiss_iw'][0]))
    d_feedback = gain * (Input['density'] - n_prev)
    eps_prev = level(prev_h0) - float(np.real(Res['mu_imp']))
    eps_new = eps_prev - d_hartree - d_feedback
    mu_imp = level(Input['h0']) - eps_new
    coqui.app_log(1, "Impurity chemical potential prediction")
    coqui.app_log(1, "--------------------------------------")
    coqui.app_log(1, f"  previous eps_eff = {eps_prev:.6f}, Hartree shift = {-d_hartree:.6f}, "
                     f"feedback = {-d_feedback:.6f} (gain = {gain:.4f}, n_target - n_imp = {Input['density'] - n_prev:.6f})")
    coqui.app_log(1, f"  mu_imp = {mu_imp:.6f}\n")
    return mu_imp


def _stored_mu_imp_for_resolve(solver_params, stored_mu_imp, dmft_iteration):
    """
    mu_imp for re-solving a stored iteration with chemical_potential.update = "predict": the
    value that iteration was solved at (its stored results/mu_imp). Returns 0 for other updates.
    """
    mu_params = solver_params.get('chemical_potential')
    if mu_params is None or mu_params.get('update', 'search') != 'predict':
        return 0.0
    if stored_mu_imp is None:
        raise ValueError(f"chemical_potential.update = 'predict': no stored results/mu_imp for DMFT "
                         f"iteration {dmft_iteration}; re-solve it with update = 'search'")
    coqui.app_log(1, f"Impurity chemical potential: stored mu_imp = {stored_mu_imp:.6f}\n")
    return stored_mu_imp


def _solver_inner_loop(coqui_mpi, h0, delta_iw, u_weiss_iw, h_int,
                       target_density, mu_imp_predicted=0.0, **solver_params):

    mu_params = solver_params.get('chemical_potential')
    # of the entries that CoQuí uses, CT-SEG gets degenerate_blk only
    solver_params = {key: value for key, value in solver_params.items()
                     if key not in _KEYS_OF_COQUI or key == 'degenerate_blk'}

    if mu_params is not None and mu_params.get('update', 'search') == 'predict':
        mu_imp = mu_imp_predicted
        gf_struct = [(bl, gf.target_shape[0]) for (bl, gf) in delta_iw]
        h0_sab = coqui_dmft.h0_operator_to_array(h0, gf_struct)
        h0_mat_shifted = np.array([ h0_mat - np.eye(h0_mat.shape[0])*mu_imp for h0_mat in h0_sab ])
        h0 = coqui_dmft.h0_operator(h0_mat_shifted, gf_struct, force_real=True)
    elif mu_params is not None:
        dens_solver_params = solver_params.copy()
        dens_solver_params['verbosity'] = 0
        dens_solver_params['suppress_solver_output'] = mu_params.get('suppress_solver_output', True)
        if mu_params.get('solver_output_file'):
            dens_solver_params['solver_output_file'] = mu_params.get('solver_output_file')
        if mu_params.get('n_warmup_cycles'):
            dens_solver_params['n_warmup_cycles'] = int(mu_params.get('n_warmup_cycles'))
        if mu_params.get('length_cycle'):
            dens_solver_params['length_cycle'] = mu_params.get('length_cycle')
        dens_solver_params['n_cycles'] = mu_params.get('n_cycles', solver_params.get('n_cycles')*0.05)

        gf_struct = [(bl, gf.target_shape[0]) for (bl, gf) in delta_iw]
        h0_sab = coqui_dmft.h0_operator_to_array(h0, gf_struct)
        compute_nelec_fcn = partial(
            coqui_dmft.compute_nelec_from_solver,
            gf_struct=gf_struct, h0_sab=h0_sab,
            delta_iw=delta_iw, u_weiss_iw=u_weiss_iw, h_int=h_int,
            **dens_solver_params
        )
        mu_imp, imp_density = coqui_dmft.compute_mu_impurity(
            target_density, compute_nelec_fcn,
            tolerance=mu_params.get('tolerance', 0.1), 
            mu0=0.0, # always start from mu=0 s.t. mu_imp falls back to 0 at convergence
        )
        # update h0 = h0 - mu_imp
        h0_mat_shifted = np.array([ h0_mat - np.eye(h0_mat.shape[0])*mu_imp for h0_mat in h0_sab ])
        h0 = coqui_dmft.h0_operator(h0_mat_shifted, gf_struct, force_real=True)
    else:
        mu_imp = 0.0

    solver_results = coqui_dmft.ctseg.solve_dynamic_imp(delta_iw, h0, u_weiss_iw, h_int, **solver_params)
    solver_results['mu_imp'] = mu_imp
    # impurity total density
    imp_density = 0.0
    for blk_name, occ in solver_results['orbital_occupations'].items():
        imp_density += occ.sum()
    solver_results['density'] = imp_density

    coqui.app_log(1, f"Total impurity densities = {imp_density}")
    coqui.app_log(1, f"Convergence of impurity density: {imp_density - target_density}\n")

    return solver_results


def _edmft_convergence_check(coqui_mpi, imp_index, Input, Res, iaft,
                              prev_g_weiss_iw=None, prev_u_weiss_iw=None):
    """Compute EDMFT self-consistency metrics and return them as a dict.

    Returns
    -------
    dict with keys:
        diff_g       : |Gloc_tau - Gimp_tau| (always computed)
        diff_g_weiss : |g_weiss_tau - g_weiss_prev_tau| (-1.0 if prev not available)
        diff_w       : |Wloc_tau - Wimp_tau| (-1.0 if W_iw_data is None)
        diff_u_weiss : |u_weiss_tau - u_weiss_prev_tau| (-1.0 if prev not available)
    G_loc of diff_g is that of the Weiss field: of the denser k mesh with Input['weiss_kp_grid'].
    The norms of W and U are over the density-density elements for impurity_channels = "density", else over all elements.
    """
    metrics = {'diff_g': -1.0, 'diff_g_weiss': -1.0, 'diff_w': -1.0, 'diff_u_weiss': -1.0}

    if not coqui_mpi.root():
        return metrics

    gf_struct = Res['gf_struct']
    density_only = Input['impurity_channels'] == 'density'

    # |Gloc - Gimp| on the imaginary-time axis
    if 'weiss_kp_grid' in Input:
        gloc_t = iaft.w_to_tau(coqui_dmft.blk_arr_to_arr(Input['Gloc_w'], gf_struct), stats='f')
    else:
        gloc_t = coqui_dmft.blk_arr_to_arr(Input['Gloc_t'], gf_struct)
    gimp_iw_mat = coqui_dmft.blk_arr_to_arr(Res['G_iw_data'], gf_struct)
    gimp_t      = iaft.w_to_tau(gimp_iw_mat, stats='f')
    norm_grid   = np.linalg.norm(gloc_t - gimp_t, axis=tuple(range(2, gloc_t.ndim)))
    metrics['diff_g'] = float(np.max(np.abs(norm_grid)))

    coqui.app_log(1, f"EDMFT self-consistency check for impurity {imp_index}:")
    coqui.app_log(1, f"  |Gloc_tau - Gimp_tau|                   = {metrics['diff_g']}")

    if prev_g_weiss_iw is not None:
        g_weiss_t      = iaft.w_to_tau(Input['g_weiss_iw'], stats='f')
        g_weiss_prev_t = iaft.w_to_tau(prev_g_weiss_iw, stats='f')
        norm_grid_gw   = np.linalg.norm(g_weiss_t - g_weiss_prev_t,
                                        axis=tuple(range(2, g_weiss_t.ndim)))
        metrics['diff_g_weiss'] = float(np.max(np.abs(norm_grid_gw)))
        coqui.app_log(1, f"  |g_weiss_tau - g_weiss_prev_tau|        = {metrics['diff_g_weiss']}")

    # elements of W and U that enter the norms
    compared = coqui_dmft.product_basis_to_density_density if density_only else (lambda x: x)

    if Res['W_iw_data'] is not None:
        wloc_compared = compared(Input['Wloc_t'])
        wimp_raw = iaft.w_to_tau_phsym(Res["W_iw_data"][0], stats='b')
        wimp_compared = wimp_raw if wimp_raw.ndim == 3 else compared(wimp_raw)
        diff_wloc = wloc_compared - wimp_compared
        norm_grid_w = np.linalg.norm(diff_wloc.reshape(len(diff_wloc), -1), axis=1)
        metrics['diff_w'] = float(np.max(np.abs(norm_grid_w)))
        # Only print when screen_type != 'rpa' since diff_w is not expected to converge there
        if Input['screen_type'] != 'rpa':
            elements = 'density-density' if density_only else 'all elements'
            coqui.app_log(1, f"  |Wloc_tau - Wimp_tau| ({elements}) = {metrics['diff_w']}")

    if prev_u_weiss_iw is not None:
        u_weiss_t      = iaft.w_to_tau_phsym(Input['u_weiss_iw'], stats='b')
        u_weiss_prev_t = iaft.w_to_tau_phsym(prev_u_weiss_iw, stats='b')
        if u_weiss_t.ndim == 3:
            u_weiss_dd      = u_weiss_t
            u_weiss_prev_dd = u_weiss_prev_t
        else:
            u_weiss_dd      = compared(u_weiss_t)
            u_weiss_prev_dd = compared(u_weiss_prev_t)
        diff_uw = u_weiss_dd - u_weiss_prev_dd
        norm_grid_uw = np.linalg.norm(diff_uw.reshape(len(diff_uw), -1), axis=1)
        metrics['diff_u_weiss'] = float(np.max(np.abs(norm_grid_uw)))
        tag = '(dd)' if density_only else '(all)'
        coqui.app_log(1, f"  |u_weiss_tau - u_weiss_prev_tau| {tag:7s} = {metrics['diff_u_weiss']}")

    coqui.app_log(1, "")
    return metrics


def solve_impurities_from_chkpt(coqui_mpi, *, dmft_iteration=-1, imp_indices=None, 
                                params: dict, save_results=False):
    """
    Re-solve EDMFT impurity problems from a saved checkpoint.

    This helper reads previously stored impurity inputs from ``chkpt_h5`` and
    reruns only the impurity-solver stage, without performing GW updates,
    downfolding, or embedding/upfolding. It accepts the same flat GW+EDMFT
    parameter layout as :func:`run_gw_edmft`, but only the EDMFT/impurity
    subsection is used.

    Parameters
    ----------
    coqui_mpi : coqui.MpiHandler
        MPI handler used for communicator size, barriers, and root-only output.
    dmft_iteration : int, optional
        DMFT iteration to read from the impurity checkpoint.

        - ``-1``: use the latest stored iteration.
        - ``>= 0``: read the specified iteration explicitly.

        Default is ``-1``.
    imp_indices : list[int], optional
        Subset of impurity indices to solve. If ``None``, all impurities stored
        in the checkpoint are processed.
    params : dict
        GW+EDMFT parameter dictionary in the same format as :func:`run_gw_edmft`.
        For the ``edmft`` subsection, including ``edmft.impurity`` solver
        options, refer directly to the docstring of :func:`run_gw_edmft`.

        In this helper, only the EDMFT/impurity part is used. In particular, 
        ``edmft.chkpt_h5`` selects the impurity checkpoint to read, ``edmft.iaft`` 
        may override the impurity DLR mesh, and ``edmft.impurity`` provides 
        the solver settings for the re-solve.

    Returns
    -------
    list[dict]
        List of impurity solver result dictionaries, one per processed impurity,
        containing TRIQS solver outputs together with raw-data conversions such
        as ``Sigma_iw_data``, ``Pi_iw_data``, and ``W_iw_data``.
    """

    params = convert_gw_edmft_params(params)
    
    imp_params = params.pop('impurity')
    imp_iaft_params = imp_params.pop('iaft', {})
    weiss_kp_grid = imp_params.get('weiss_kp_grid')
    if imp_params.pop('impurity_channels') != 'density':
        raise NotImplementedError("solve_impurities_from_chkpt: edmft.impurity_channels = \"all\" is not supported")

    # Scale Monte-Carlo cycle counts by MPI communicator size.
    solver_params_list = _normalize_solver_params_list(
        imp_params['solver'], coqui_mpi.comm_size()
    )

    coqui_dmft.check_impurity_settings(
        imp_params['chkpt_h5'], dmft_iteration, impurity_channels='density',
        hund_couplings=[p['hund_coupling'] for p in solver_params_list], weiss_kp_grid=weiss_kp_grid,
        impurity_indices=imp_indices, caller="solve_impurities_from_chkpt"
    )
    iaft = IAFT.from_coqui_chkpt(imp_params['chkpt_h5'], verbose=coqui_mpi.root())

    solver_inputs = coqui_dmft.read_impurity_chkpt(
        imp_params['chkpt_h5'], dmft_iteration, read="inputs", impurity_indices=imp_indices
    )
    stored_mu_imp = _read_impurity_mu_imp(imp_params['chkpt_h5'], dmft_iteration, imp_indices)
    solver_results = []
    for imp_index, inputs in enumerate(solver_inputs):
        coqui_dmft.print_title_box(f"IMPURITY {imp_index}")
        solver_params = solver_params_list[imp_index]
        Input = solver_inputs[imp_index]

        Input['u_weiss_iw'] = coqui_dmft.fit_u_weiss(
            Input['u_weiss_iw'], iaft, solver_params.get("causal_projection")
        )

        Ub, Ubp, Jb_spin, Jb_pair = coqui_dmft.hubbard_kanamori_coulomb(Input['Vloc'])
        U, Up, J_spin, J_pair = coqui_dmft.hubbard_kanamori_coulomb(Input['Vloc']+Input['u_weiss_iw'][0])
        dm = -iaft.tau_interpolate(
            coqui_dmft.blk_arr_to_arr(Input['Gloc_t'], Input["gf_struct"]),
            iaft.beta, 'f')[0]
        Input['density'] = (np.diag(dm[0]).sum() + np.diag(dm[1]).sum()).real
        coqui.app_log(1, "Bare/static orbital-averaged interactions for the impurity")
        coqui.app_log(1, "----------------------------------------------------------")
        coqui.app_log(1, f"  intra-orbital                  = {Ub*Hartree_eV:.4f}, {U*Hartree_eV:.4f} eV")
        coqui.app_log(1, f"  inter-orbital                  = {Ubp*Hartree_eV:.4f}, {Up*Hartree_eV:.4f} eV")
        coqui.app_log(1, f"  Hund's coupling (spin-flip)    = {Jb_spin*Hartree_eV:.4f}, {J_spin*Hartree_eV:.4f} eV")
        coqui.app_log(1, f"  Hund's coupling (pair-hopping) = {Jb_pair*Hartree_eV:.4f}, {J_pair*Hartree_eV:.4f} eV\n")

        coqui.app_log(1, "Local densities ")
        coqui.app_log(1, "-------------------")
        coqui.app_log(1, f"Total: {Input['density']:.4f}")
        coqui.app_log(1, f"Spin up: {np.diag(dm[0]).real}")
        coqui.app_log(1, f"Spin down: {np.diag(dm[1]).real}\n")

        if coqui_mpi.root():
            iaft.check_leakage(Input['delta_iw'], 'f', 'delta', w_input=True)
            iaft.check_leakage_phsym(Input['u_weiss_iw'], 'b', 'u_weiss', w_input=True)

        Input['hund_coupling'] = solver_params['hund_coupling']
        mu_imp = _stored_mu_imp_for_resolve(solver_params, stored_mu_imp[imp_index], dmft_iteration)

        # Call impurity solver, and store sigma_imp, vhf_imp, and pi_imp in "Res"
        Res = _solve_impurity_ctseg(
            coqui_mpi, Input, solver_params, iaft,
            {"dlr_wmax": imp_iaft_params.get('wmax', iaft.wmax), "dlr_eps": imp_iaft_params.get('eps', iaft.eps)},
            mu_imp
        )

        # Causal projection
        coqui_dmft.fit_impurity_results_boson(
            Res, iaft, solver_params.get("causal_projection"))

        solver_results.append(Res)

        if save_results:
            # FIXME This will write final_iter +1 if dmft_iteration=-1
            coqui_dmft.save_impurity_results(
                solver_results, imp_params['chkpt_h5'], iteration=dmft_iteration, impurity_index=imp_index
            ) 

    return solver_results
