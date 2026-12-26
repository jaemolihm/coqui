/**
 * ==========================================================================
 * CoQuí: Correlated Quantum ínterface
 *
 * Copyright (c) 2022-2026 Simons Foundation & The CoQuí developer team
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==========================================================================
 */


#ifndef COQUI_LR_DRIVER_HPP
#define COQUI_LR_DRIVER_HPP

#include <array>
#include <optional>
#include <string>
#include <vector>

#include "utilities/Timer.hpp"
#include "IO/app_loggers.h"

#include "utilities/mpi_context.h"
#include "mean_field/MF.hpp"
#include "numerics/imag_axes_ft/IAFT.hpp"
#include "numerics/shared_array/nda.hpp"
#include "methods/SCF/simple_dyson.h"
#include "methods/ERI/response_stars.hpp"
#include "methods/SCF/lr_dyson.hpp"
#include "numerics/iter_scf/mixing.hpp"
#include "methods/SCF/lr_krylov.hpp"
#include "methods/SCF/lr_ibc.hpp"
#include "methods/HF/lr_hf.hpp"
#include "methods/GW/lr_gw.hpp"
#include "methods/scr_coulomb/lr_rpa_pi.hpp"
#include "methods/scr_coulomb/lr_scr_coulomb_t.hpp"
#include "methods/SCF/qp_params_t.h"
#include "methods/embedding/dc_response.hpp"

namespace methods {

class thc_reader_t;
struct response_stars;

/**
 * The kernel components K = δ(ΔF + ΔΣ)/δΔG applied by the LR SCF loop.
 *
 * The named methods form a nested ladder
 *
 *   none ⊂ Hartree {H} ⊂ HF {H,X} ⊂ GW0 {H,X,Σ1} ⊂ GW {H,X,Σ1,Σ2}
 *
 * with Σ1 = -ΔG⊙W_c (label "dGW") and Σ2 = -G⊙ΔW (label "GdW"). Both the
 * operator's kernel and the GCR preconditioner's are masks on this ladder.
 */
struct lr_kernel_spec {
  bool hartree = false;
  bool exchange = false;
  bool sigma_dG_W = false;   // Σ1 = -ΔG ⊙ W_c, label "dGW"
  bool sigma_G_dW = false;   // Σ2 = -G  ⊙ ΔW,  label "GdW"

  bool has_F() const { return hartree || exchange; }
  bool has_sigma() const { return sigma_dG_W || sigma_G_dW; }
  bool empty() const { return !has_F() && !has_sigma(); }

  /// Component list for logging, e.g. "H, X, dGW" ("-" when empty).
  std::string to_string() const;
};

/**
 * Expand a method name on the ladder ("none", "Hartree", "HF", "GW0", "GW")
 * into its component mask. Single source of truth for the `method` and
 * `precond_method` inputs.
 */
lr_kernel_spec kernel_spec_from_method(std::string const& name);

/**
 * LR-qpGW static-map inputs. When passed to lr_setup (non-null), the driver runs
 * in "qp_static_sigma" mode: after the dynamic ΔΣ(iω) is assembled it is
 * statified via lr_qp_approx into a static ΔV_QPGW(k) (frozen orbitals C/ε/μ),
 * which enters the frequency-independent one-body term of the Dyson RHS in place
 * of the dynamic ΔΣ. DIIS/damping and convergence then track ΔV_QPGW.
 */
struct lr_qp_static_params {
  qp_params_t qp_params;
  const math::shm::shared_array<nda::array_view<ComplexType, 4>>* sMO_skia = nullptr;
  const math::shm::shared_array<nda::array_view<ComplexType, 3>>* sE_ska = nullptr;
  double mu = 0.0;
};

/**
 * @brief Parameters for LR SCF iteration algorithm: "GCR" (default), "DIIS" or "damping".
 *
 * run_lr_calc sets every field; the qpGW map (qp_static_sigma) defaults to DIIS there, since
 * lr_setup rejects GCR for it.
 */
struct lr_iter_params {
  std::string alg = "GCR";
  double mixing = 1.0;
  /// DIIS subspace depth, or the GCR basis capacity. For GCR, 0 selects the
  /// default lr_setup resolves from the kernel (see lr_driver::lr_setup).
  size_t max_subsp_size = 0;
  size_t diis_warmup = 0;
};

/// Per-node footprint of the accelerator's history (DIIS entries or lr_gcr basis):
/// n_vec vectors of the quantities the accelerator actually stores.
struct lr_hist_t {
  long depth = 0;     ///< subspace depth / basis capacity; 0 = accelerator off
  long n_vec = 0;     ///< stored vectors, each of n_F ΔF + n_Sigma ΔΣ
  long n_F = 0;       ///< # of ΔF-sized (ns,nk,nb,nb) quantities per vector
  long n_Sigma = 0;   ///< # of ΔΣ-sized (nt,ns,nk,nb,nb) quantities per vector
};

/// The sizes of an LR phase that depend on the slots it solves on (lr_driver::memory_sizes).
struct lr_slot_sizes {
  bool stars = false;           ///< response stars (else every k and q of the mesh)
  long n_k = 0;                 ///< k slots of the response arrays
  long n_q = 0;                 ///< q rows of ΔΠ/ΔW and W_full
  long pair_columns = 0;        ///< pivot-pair columns of H with the mirror selection (ΔG^R, pair buffers), over all (P,Q) tiles
  long orbit_columns = 0;       ///< G0 orbit columns of the real W(t,R) and G^R pair, over all (P,Q) tiles
  double t_node_factor = 1.0;   ///< busiest node's share of the pair columns over an even split
  double orbit_node_factor = 1.0;   ///< the same of the orbit columns
  bool w_blocks = false;        ///< the ΔW rung uses irrep blocks (lr_w_irrep_cache)
};

/// The inputs of lr_driver::memory_totals: what lr_setup derives from the run's layouts and solvers.
struct lr_memory_sizes {
  long NP = 0;                  ///< THC auxiliary basis
  long nk_G = 0;                ///< k points of the unperturbed G (the IBZ with lr_params::ibz_G_map)
  bool stars = false;           ///< response stars
  bool w_blocks = false;        ///< the ΔW rung uses irrep blocks
  long n_resp = 0;              ///< k slots of the response arrays
  long n_q = 0;                 ///< q slots of the response stars (output slots of Π)
  long W_lending_elements = 0;  ///< bound on the received legs and guest ΔΠ of W lending on one node
  double a2p_bytes_per_rank = 0.0;  ///< Y and C of the Σ projection to the band basis (two_stage_a2p_t)
  long W_tR_elements = 0;       ///< elements of W_c(t,R); 0: not held (real ones with response stars)
  long W_full_slots = 0;        ///< q rows of the caller's W_full(iω); 0: none held
  bool W_full_two_legs = false; ///< W_full(q+Q) too (response stars at Q != 0)
  long W_parent_elements = 0;   ///< node-shared irrep blocks of W on the parent IBZ q (lr_w_parent_blocks); then no W_full
  long planes_nq_node = 0;      ///< node planes of the W solve: q of the busiest node; 0: no node planes
  long planes_nq = 0;           ///< q slots of the τ plane
  long planes_nt_node = 0;      ///< τ of the τ plane (0 on one node)
  /// true: response stars with the irrep W blocks on a layout of their own: without node planes, the W step also holds the
  /// staging buffers of the redistribute between the FT layout and that layout
  bool W_redistribute_staged = false;
  lr_hist_t inner_hist;         ///< DIIS history or GCR basis of the SCF loop
  long n_tr_reps = 0;           ///< q representatives of tr_pairing (0: off)
  long packed_G_elements = -1;  ///< real elements of one G0-orbit G^R array of the response stars, -1: dense
  long packed_dG_elements = 0;  ///< complex elements of one ΔG^R array on the pair columns of H
  long response_slots = 0;      ///< q rows of ΔΠ/ΔW (field representatives or the full BZ)
  bool W_q_copy = false;        ///< the irrep W blocks keep a second W_full(q)
  double q_node_factor = 1.0;   ///< busiest node's share of an array distributed over q (W_full) over an even split
  double t_node_factor = 1.0;   ///< the same for an array on the τ pools (ΔG^R caches, ΔΠ(τ), ΔW(τ))
  double orbit_node_factor = 1.0;   ///< the same for the orbit columns (W(t,R) and the G^R pair of the response stars)
};

/**
 * Embedding data of an LR run: the projector C and the aux-basis projector B,
 * from which the driver forms δG^loc (by the caller, from the returned ΔG) and
 * δW^loc (after every ΔW solve of the kernel). With dc, the kernel also subtracts
 * the linearized double counting and adds the impurity response. Plain data; the projection math is
 * methods::local_projection and the double counting methods::lr_dc_*. The k+Q map
 * is lr_dyson::kpq_map().
 */
struct embedding_info {
  nda::array<ComplexType, 5> C_skIai;       ///< projector, MF k order (full BZ)
  std::vector<nda::range> W_rng;            ///< band window of the projector
  nda::array_view<ComplexType, 5> B_qIPab;  ///< bosonic projector B^q (node-shared view)

  /// Ground-state factors of the double counting of a GW+EDMFT ground state.
  struct dc_t {
    nda::array<ComplexType, 5> Gloc_tsIab;  ///< G^loc(τ) (nt, ns, 1, n, n)
    nda::array<ComplexType, 5> Wloc_pb;     ///< W^loc(τ) (nt_half, n, n, n, n), product basis
    dc_cells_t cells;
  };
  /// Set for a GW+EDMFT ground state: the kernel then includes the linearized double counting.
  std::optional<dc_t> dc;

  /// Response of the impurity (requires dc), zero when not given. The kernel upfolds δΣ_imp - δΣ_dc and δΠ_imp - δΠ_dc.
  nda::array<ComplexType, 5> Sigma_imp_tsIab;  ///< δΣ_imp(τ) (nt_f, ns, 1, n, n)
  nda::array<ComplexType, 5> Pi_imp_tabcd;     ///< δΠ_imp(τ) (nt_half, n, n, n, n), product basis; nonzero needs the ΔW solve
};

/**
 * The screened-interaction operands of an LR run, built from the raw W_c(iω) by build_lr_W_operands. They are
 * constant over perturbations, iterations and (efield) phases.
 *
 * Caller-owned: lr_driver::lr_setup only reads them, and they must outlive every driver they are given to. Each
 * operand is set only if the run needs it (lr_W_needs).
 */
struct lr_W_operands {
  using dArr_3D_t = memory::darray_t<nda::array<ComplexType, 3>, mpi3::communicator>;
  using dArr_4D_t = memory::darray_t<nda::array<ComplexType, 4>, mpi3::communicator>;

  std::optional<dArr_4D_t> dW_tRPQ;         ///< W_c(t,R,P,Q), τ-dist (utils::lr_W_q_local_dist); without response stars
  /// W_c(t,R) of the response stars: real, on the G0 orbits of the pair columns of this rank's tile (stars.packed_W),
  /// with the reader of the pair columns of H; set by star_W_builder instead of dW_tRPQ
  std::optional<lr_star_R> dW_tR_orbits;
  /// W_c(iω) + Z(q), q-dist (scr_coulomb_fourier_t::ft_buffer_dist); response stars with lr_w_irrep_cache::parent: the
  /// layout only, without elements (also dW_full_qpQ_wqPQ and the frequency layout of the cache)
  std::optional<dArr_4D_t> dW_full_wqPQ;
  /// W_c(iω) + Z at q+Q of the q rows of the response stars, on the layout of W_full(q) (dW_full_wqPQ or the frequency
  /// layout of the block cache); set by star_W_builder at Q != 0 only
  std::optional<dArr_4D_t> dW_full_qpQ_wqPQ;
  std::optional<dArr_3D_t> dWc0_qPQ;        ///< W_c(iν=0)(q,P,Q) on utils::lr_aux_kernel_pgrid, HSEX kernel
  double hsex_head_factor = 1.0;            ///< Re ε⁻¹(iν=0) = 1 + Re eps_inv_head_w(0), the q→0 Madelung scale of dWc0_qPQ
  nda::array<ComplexType, 1> eps_inv_head;   ///< ε⁻¹ - 1 head on τ (lr_gw term-1 correction)
  nda::array<ComplexType, 1> eps_inv_head_w; ///< the same head on ω (HSEX ν = 0, GW+EDMFT downfold)
  /// Ground-state W^loc(iω) of the GW+EDMFT double counting (embed_eri_t::downfold_W of the raw W_c(iω)); it needs
  /// the embedding library, so run_lr_calc fills it
  std::optional<nda::array<ComplexType, 5>> Wloc_gs_wabcd;
};

/// The equilibrium G^R(τ) and G^R(β-τ) of a driver in the aux basis
using lr_G_R_pair_t = std::pair<lr_G_R_cache, lr_G_R_cache>;

/**
 * Everything an LR solve needs that does not depend on the perturbation ΔH0:
 * which terms are active, how the SCF iterates, and the optional inputs shared
 * by every perturbation at this q.
 *
 * Caller-owned: lr_setup and lr_solve_one take it by reference and keep no copy,
 * so the struct and every pointer in it must outlive the last lr_solve_one call.
 * The same instance must be handed to both — lr_setup allocates against it.
 *
 * The derived predicates below are deliberately functions rather than stored
 * flags — one source of truth, and no way for a cached copy to drift from the
 * field it was computed from.
 */
struct lr_params {
  response_stars const* stars = nullptr;        ///< stars of the solve's Q; owned by the caller
  /// Q = 0 stars of the full point group (representatives: the parent IBZ), needed with stars: G is lifted on them
  response_stars const* parent_stars = nullptr;
  ibz_G_map_t const* ibz_G_map = nullptr;  ///< Optional IBZ compaction map for equilibrium sG_wskij / _sG_tskij
  star_character character;                     ///< law of the perturbation of the solve on `stars`; unused without stars
  std::shared_ptr<solvers::lr_w_irrep_cache> w_irrep_blocks;
  solvers::lr_hf_U_cache* hf_U_cache = nullptr;  ///< Optional shared U(R)/V(q) cache across phases
  using sArray_4D_t = math::shm::shared_array<nda::array_view<ComplexType, 4>>;

  // --- Active terms ---
  /// The operator's kernel K_total, applied every iteration.
  lr_kernel_spec kernel{};
  /// LR-DFT: add the semilocal xc kernel to the direct channel, i.e. use
  /// (V + Vxc)(q) in ΔJ. Requires kernel.hartree and a THC carrying Vxc;
  /// rejected together with kernel.exchange.
  bool include_xc = false;
  /// Hartree kernel V̄(q) without the G = 0 term of v(q+G), in the operator and the
  /// preconditioner alike (so the LR self-consistency gives χ̄). Requires kernel.hartree.
  bool exclude_hartree_head = false;
  /// HSEX: evaluate the exchange channel with the statically screened kernel
  /// V + W_c(iν=0) instead of the bare V, i.e.
  ///   ΔF_x + ΔΣ_SEX = -ΔDm ⊙ W(iν=0).
  /// A kernel substitution inside the existing exchange path, not a new
  /// self-energy channel: no τ axis, no ΔΣ buffer, one aux<->primary transform
  /// pair per iteration exactly as bare-exchange LR-HF has. Requires
  /// kernel.exchange and lr_W_operands::dWc0_qPQ.
  ///
  /// A flag on the exchange channel rather than a component of lr_kernel_spec:
  /// X_sex is not on the none ⊂ H ⊂ HF ⊂ GW0 ⊂ GW ladder.
  /// The aux-basis arrays carry no G=0 component, so the head of the contracted
  /// kernel enters as a Madelung term; W(iν=0)'s is -madelung·ε⁻¹(iν=0) against
  /// bare exchange's -madelung·1. It is taken from eps_inv_head_w, the same
  /// head the GW Σ uses, so exchange and correlation are treated consistently.
  bool exchange_static_W = false;

  // --- SCF control ---
  int max_iter = 1;               ///< 1 = one-shot
  /// DIIS/damping: on the successive-iterate differences of ΔDm, ΔF, ΔΣ.
  /// GCR: on the residual ||g(x) - x|| of the iterate, the concatenation
  /// (ΔF, ΔΣ) (ΔF alone for a Σ-free kernel).
  double tol = 1e-8;
  bool fix_density = false;       ///< compute Δμ to enforce ΔN = 0
  /// Whether the caller reads sDeltaG_tskij after the solve (checkpoint dump or a hessian store_mode).
  /// A batch that mixes solves with and without a dynamic source sets it; this matters only for a Σ-free kernel,
  /// since a kernel with a Σ forms ΔG(τ) in every pass.
  bool save_DeltaG = false;
  lr_iter_params iter_params{};   ///< GCR, DIIS or damping

  // --- Preconditioner (GCR or damping) ---
  /// Σ-free kernel K_pc whose resolvent z = (I - K_pc Pχ)⁻¹ r preconditions GCR
  /// or the damping step on the full equation; empty = no preconditioner.
  /// Changes the convergence rate of a converged run, not the answer. Requires
  /// iter_params.alg == "GCR" or "damping" and a Σ kernel.
  /// K_pc never takes the static inputs (ΔV_qPQ, Dm_ab, include_xc) or the IBC
  /// correction: it must be linear in the residual.
  lr_kernel_spec precond_kernel{};
  /// K_pc's exchange contracts V + W_c(iν=0) (HSEX), as exchange_static_W does
  /// for the operator.
  bool precond_hsex = false;
  /// Inner stop of the preconditioner: ‖r_in‖ ≤ precond_tol·‖K_pc χ r‖, with
  /// K_pc χ r the inner right-hand side at y_F = 0.
  double precond_tol = 0.01;
  /// Cap on the preconditioner's inner sweeps. The last sweep takes any residual.
  int precond_max_iter = 10;

  // --- Screened interaction ---
  /// Inverse dielectric head on the τ axis; required when the kernel has a Σ.
  const nda::array<ComplexType, 1>* eps_inv_head = nullptr;
  /// The same head (ε⁻¹ - 1) on the ω axis, q→0 extrapolated. Required when
  /// exchange_static_W, which reads its ν = 0 component. Supplied on the ω axis
  /// rather than transformed back from eps_inv_head: for a "*_metal"
  /// div_treatment, extrapolate_eps_inv_q0 hand-sets the ν = 0 entry, and a τ
  /// round trip smears exactly that value.
  const nda::array<ComplexType, 1>* eps_inv_head_w = nullptr;
  /// Divergence treatments the unperturbed run used, read from the checkpoint.
  std::string div_treatment = "gygi";       ///< correlation / GW head: the equilibrium head of W_c
  std::string response_div_treatment;       ///< head of the response Δε⁻¹ in the ΔW rung; empty: div_treatment
  std::string hf_div_treatment = "gygi";    ///< HF exchange Madelung term

  // --- Optional inputs ---
  const sArray_4D_t* sDeltaX_left = nullptr;   ///< δ^q X, with sDeltaX_right: IBC
  const sArray_4D_t* sDeltaX_right = nullptr;  ///< δ^{-q} X
  const nda::array<ComplexType, 4>* Dm_ab = nullptr;      ///< unperturbed Dm, for δX/δV
  const nda::array_view<ComplexType, 3>* DeltaV_qPQ = nullptr;  ///< δV^q in the aux basis
  /// Non-null puts the driver in LR-qpGW static-map mode.
  const lr_qp_static_params* qp_static = nullptr;
  /// Embedding data (nullptr: none). The driver then also forms δW^loc; see embedding_info.
  const embedding_info* embedding = nullptr;
  /// The caller's dynamic one-body source ΔH(iω) (nw_f, ns, nk, nb, nb); std::nullopt: none. A view of the caller's
  /// node-replicated memory, which the caller sets to the source of the current mode before each lr_solve_one;
  /// lr_setup reads only its presence, for the memory report (it does not size the hessian stores). It enters every outer
  /// Dyson pass (the preconditioner's start solve, the per-iteration and final passes) and never the
  /// preconditioner applies.
  opt_const_view_5D_t DeltaH_wskij = std::nullopt;

  // --- Output selection ---
  /// Store ΔΣ term 2 = -G⊙ΔW in its own array as well as in the total (one-shot
  /// G0W0).
  bool split_sigma_terms = false;
  /// Evaluate ΔW on the representatives of the pairs {q, -(q+Q)} only and fill the partners by ΔW(-(q+Q)) = ΔW(q)^T
  /// (lr_scr_coulomb_t::build_W_full_operands). Valid for a TR-even static perturbation; set by run_lr_calc.
  bool tr_pairing = false;
  /// Gather the unperturbed V_HF in the aux basis during the IBC build.
  bool keep_F_PQ = false;
  /// Evaluate the free-energy hessian through the variationally-stationary
  /// (quadratic-error) functional as well as the plain contraction, for a batch of
  /// this many perturbations; 0 leaves it off. Opt-in: it costs one kernel evaluation per
  /// perturbation and one extra Dyson solve per stationary column, plus two striped ω stores.
  ///
  /// A count rather than a flag because print_memory_estimate sizes the ω stores
  /// from it. See lr_hessian.hpp for the functional and its conventions.
  long hessian_nmodes = 0;
  /// count_dynamic_modes of the caller's mode records, the number of modes with a ΔH(iω). Sizes the node-shared ΔH(iω)
  /// line of the memory report (see dynamic_source_gathered) and, with a hessian, its striped ΔH(iω) store;
  /// > 0 iff DeltaH_wskij is set at lr_setup (checked there; a phase that sets its source after lr_setup keeps 0).
  long nmodes_dynamic_source = 0;
  /// true: the caller keeps the ΔH(iω) of the modes in the hessian's striped store and holds one node-shared slice,
  /// refilled per mode (lr_hessian_t::source_of_mode); else the caller holds all of them. Read by the memory report.
  bool dynamic_source_gathered = false;

  bool has_deltax() const { return sDeltaX_left && sDeltaX_right; }
  bool has_dynamic_source() const { return DeltaH_wskij.has_value(); }
  bool hessian() const { return hessian_nmodes > 0; }
  /// The hessian also takes the stationary (quadratic-error) functional, which
  /// needs one kernel evaluation at the returned ΔDm/ΔG(τ); false: plain hessian only.
  bool hessian_stationary = true;
};

/// A phase of a run that uses several drivers: its solves (kernel, preconditioner, accelerator, hessian and dynamic-source
/// settings; no operands) and its slots. lr_setup takes them so that the memory estimate of a driver covers the largest
/// demand of the run.
struct lr_phase {
  lr_params params;
  lr_slot_sizes slots;
};

/// The pivot-pair orbits under `operations`, summed over the (P,Q) tiles of W(t,R) on nt_f imaginary times, and the busiest
/// node's share of them over an even split, as star_W_builder::pack lays them out. With `mirrored` only one orbit of two
/// mirror pairs counts, the columns of the Π and Σ kernels (mirror_pair_selected). Collective on mpi.comm.
std::pair<long, double> star_pair_columns(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& thc,
                                          std::vector<utils::symm_op> const& operations, long nt_f, bool mirrored = false);

/// The slot sizes of the response stars of `operations` at Q (crystal), without building the stars: the representatives of
/// the k and q meshes and, for a kernel with a Σ, the pair columns under `operations` and `orbit_columns`, the
/// star_pair_columns of the parent group. Collective on mpi.comm.
lr_slot_sizes star_slot_sizes(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& thc,
                              std::vector<utils::symm_op> const& operations,
                              std::optional<std::pair<long, double>> const& orbit_columns, std::array<double, 3> const& Q,
                              long nt_f);

/**
 * @class lr_driver
 * @brief Driver for self-consistent Linear Response calculations
 *
 * Coordinates the unified LR SCF loop with configurable components:
 *
 *   ΔH0 → ΔG → ΔDm → [ΔF] → [ΔΣ] → ΔG → ... (iterate until convergence)
 *
 * Subsumes LR-Dyson (one-shot, no HF/GW), LR-HF SCF (Hartree+Exchange),
 * and LR-GW+HF SCF (Hartree+Exchange+GW self-energy).
 */
class lr_driver {
public:
  using mpi_context_t = utils::mpi_context_t<mpi3::communicator>;
  template<nda::Array Array_base_t>
  using sArray_t = math::shm::shared_array<Array_base_t>;
  using Array_view_4D_t = nda::array_view<ComplexType, 4>;
  using Array_view_5D_t = nda::array_view<ComplexType, 5>;
  // Concrete distributed-array type of the cached aux-basis operands. The
  // LR path is instantiated for THC + host mpi3 only (see lr_gw /
  // lr_scr_coulomb_t), so naming it concretely here costs no generality.
  using dArr_5D_t = memory::darray_t<nda::array<ComplexType, 5>, mpi3::communicator>;

  /**
   * @brief Constructor
   *
   * @param dyson     - [INPUT] Simple Dyson solver (provides MF, FT, H0, S)
   * @param q_vec     - [INPUT] Perturbation wavevector in crystal coordinates (3,)
   */
  lr_driver(simple_dyson& dyson, nda::array<double, 1> const& q_vec);

  lr_driver(lr_driver const&) = delete;
  lr_driver(lr_driver &&) = delete;   // the lr_hf objects point to the member _hf_field
  lr_driver & operator=(const lr_driver &) = delete;
  lr_driver & operator=(lr_driver &&) = delete;

  ~lr_driver() = default;

  /**
   * @brief Build everything an LR SCF solve needs that does not depend on ΔH0.
   *
   * The solvers, the cached W_full(iω) / dW_tRPQ / G^R operands (and the caller's G(iω)), the
   * DIIS history and the previous-iterate buffers are all functions of the
   * unperturbed state and the q-vector alone, so several perturbations at the
   * same q share one setup. Nothing here is seeded from ΔH0 — the perturbation
   * enters only through the Dyson RHS — which is what makes repeated lr_solve_one
   * calls independent of each other.
   *
   * The solvers and buffers built here are shaped by `p` — which solvers exist
   * (kernel, split_sigma_terms, qp_static), the previous-iterate sizes, the DIIS
   * capacity — so every lr_solve_one must be handed the same `p`, except what a solve reads by itself: `p.DeltaH_wskij`
   * (the current mode's source or std::nullopt), `p.character`, `p.tol`, `p.fix_density`, and the hessian settings
   * (`hessian_nmodes`, `hessian_stationary`, `nmodes_dynamic_source`, `dynamic_source_gathered`, `save_DeltaG`). `W_ops` is only read (it may be shared by
   * several drivers) and must outlive the driver; it must hold the operands `p` needs (dW_tRPQ for a Σ,
   * dW_full_wqPQ for the ΔW rung, dWc0_qPQ for HSEX) and may be null if `p` needs none.
   *
   * `sG_wskij` is the exact unperturbed G(iω) (Dyson: simple_dyson::solve_dyson's G_w; mean field:
   * update_G_omega) and the only unperturbed G the driver takes: lr_dyson linearizes about it, and the G(τ) of the
   * kernels is fitted from it here (lr_precompute_G_tau). The caller keeps it alive and in place until the
   * last solve.
   *
   * **q_vec is fixed for the lifetime of the driver.** _lr_hf, the lr_gw /
   * lr_rpa_pi / lr_scr_coulomb_t solvers and their kpq maps are all latched to
   * the constructor's q, and none of them re-checks it; a batch spanning several
   * q-points would silently reuse the wrong maps.
   */
  void lr_setup(
      const sArray_t<Array_view_5D_t>& sG_wskij,
      thc_reader_t& thc,
      const lr_W_operands* W_ops,
      const lr_params& p,
      std::vector<lr_phase> const& run_phases = {});

  /**
   * @brief Run the LR SCF loop for one perturbation. Requires a prior lr_setup.
   *
   * `p` must be the one lr_setup was given, except `p.DeltaH_wskij`, which is the source of this call: `p` selects
   * which solvers and buffers this call reads, and those were allocated by lr_setup.
   *
   * Zeros the per-perturbation state (ΔF, ΔΣ, ΔV_QPGW and the accelerator
   * subspace) on entry, so the result depends only on ΔH0 and not on
   * whichever perturbation ran before it. No clock is reset: every timer
   * accumulates over the whole call, so the table printed after the last
   * perturbation is the cost of the entire batch and each intermediate one is a
   * running total. The LR_DRIVER_SETUP_* clocks likewise stay as measured, the
   * setup being paid once for all perturbations.
   *
   * The output arrays may be the same ones on every call — they are fully
   * overwritten. qp mode requires sDeltaVcorr_skij: ΔV_QPGW is iterated in it.
   *
   * sDeltaG_tskij is the one exception: it holds the ΔG(τ) of the returned ΔDm
   * only if p.save_DeltaG or p.embedding is set, or p.hessian() with a dynamic source ΔH(iω)
   * (p.has_dynamic_source()): the hessian's Tr_ω(ΔH, ΔG) term and its ΔG store read it. A kernel with
   * a Σ materializes it in every Dyson pass anyway, and a preconditioned run also gathers r_Σ in the array
   * between those passes.
   *
   * `p.DeltaH_wskij`, when set, is a dynamic one-body source ΔH(iω); it is a constant of the affine map
   * ΔF, ΔΣ -> ΔDm, ΔG (see lr_params). ΔH0 (`DeltaH0_skij`, a view of node-replicated data;
   * std::nullopt: ΔH0 = 0), ΔDm and ΔF are (ns, n_resp, nb, nb) on the slots of the solve: the IBZ, or with response stars the
   * representatives p.stars->k.representatives (a ΔH0 computed on every k is sliced with slice_at_representatives).
   *
   * @return Tuple of (number of iterations, final Δμ)
   */
  std::tuple<int, ComplexType> lr_solve_one(
      sArray_t<Array_view_5D_t>& sDeltaG_tskij,
      sArray_t<Array_view_4D_t>& sDeltaDm_skij,
      sArray_t<Array_view_4D_t>& sDeltaF_skij,
      sArray_t<Array_view_5D_t>* sDeltaSigma_tskij,
      opt_const_view_4D_t DeltaH0_skij,
      thc_reader_t& thc,
      const lr_params& p,
      sArray_t<Array_view_5D_t>* sDeltaSigma_term2_tskij = nullptr,
      sArray_t<Array_view_4D_t>* sDeltaVcorr_skij = nullptr,
      nda::array<ComplexType, 4>* DeltaF_ibc_out = nullptr,
      nda::array<ComplexType, 4>* F_PQ_out = nullptr,
      nda::array<ComplexType, 4>* DeltaF_PQ_out = nullptr);

  /**
   * @brief The run's LR Dyson solver.
   *
   * Exposed for the stationary hessian functional, which needs ONE more solve on
   * a caller-supplied ΔV = ΔH0 + ΔF_raw + ΔΣ_raw, and must use *this* object: the
   * same operator with the same cached setup the original solves applied.
   *
   * `lr_hessian_t::evaluate` drives it — `solve_lr_dyson(...)` and, only when
   * the functional's Matsubara term needs ΔG(τ), `materialize_DeltaG_tau(...)`. Note
   * that `fix_density` must be the flag the original solves used: with it the solve
   * recomputes Δμ self-consistently from this ΔV, which keeps the constrained bubble
   * P_fd = P − u u†/⟨S,u⟩ — still self-adjoint — that they applied. lr_dyson
   * takes no Δμ input (it always solves at Δμ = 0 and shifts afterwards), so
   * passing the flag is the whole of it.
   */
  lr_dyson& dyson() {
    utils::check(_setup_done, "lr_driver::dyson: call lr_setup first.");
    return _lr_dyson;
  }

  /**
   * Estimate and report (verbosity 1 summary, verbosity 2 breakdown) the
   * per-node memory footprint of the large LR arrays (memory_totals). Called once at the top of
   * lr_setup so the layout can be inspected before the arrays allocate.
   *
   * The line "Peak with the unlisted memory included" is the largest demand of the run: the memory in use on the node at
   * this point (measured, so with THC, the arrays of the caller and the processes) plus the listed arrays of this phase that
   * are allocated later, plus what the largest of `run_phases` lists beyond this phase. It is compared with what the node
   * allows, and a warning is printed if it does not fit. run_phases[0] is that of the running star set: its drivers live
   * beside this one's ΔG^R caches, so allocate_dG_R_caches reserves its excess.
   *
   * @param p            - [INPUT] the run: kernel, hessian, dynamic source
   * @param mem          - [INPUT] sizes lr_setup derives from the layouts
   * @param run_phases   - [INPUT] the running and later star sets (lr_setup)
   */
  void print_memory_estimate(lr_params const& p, lr_memory_sizes const& mem, std::vector<lr_phase> const& run_phases);

  /**
   * Report (verbosity 2) the MPI distribution (proc-grid) each family of large
   * LR arrays uses, so the estimate above can be cross-checked against the
   * actual layouts. Printed right after print_memory_estimate.
   */
  void print_distribution_summary(long NP, bool any_Sigma, bool needs_dW, long nq_W, long n_resp_k = 0);

  void print_setup_timers();

  /**
   * Final hierarchical timer report, printed once after the LR SCF loop.
   * Each "LR_* (total)" line is followed by the corresponding solver's
   * subclocks (indented). The Pi/W/Sigma solvers are passed in as pointers
   * (null = solver not used, subclocks skipped).
   *
   * The report has the same lines for every kernel. Split-output mode evaluates
   * the G·ΔW term on its own lr_gw (`gw_solver_term2`) against its own clock keys;
   * both are summed into the single Σ line and Σ table, so the report stays
   * comparable line by line with a fused run's.
   */
  void print_timers(solvers::lr_rpa_pi* pi_solver = nullptr,
                    solvers::lr_scr_coulomb_t* scr_solver = nullptr,
                    solvers::lr_gw* gw_solver = nullptr,
                    solvers::lr_gw* gw_solver_term2 = nullptr);

  // Accessors
  bool is_q_gamma() const { return _lr_dyson.is_q_gamma(); }
  /// δW^loc(τ) (nt_half, n, n, n, n) of the last kernel evaluation of the current lr_solve_one
  /// (lr_params::embedding); empty if it ran none.
  const std::optional<nda::array<ComplexType, 5>>& DeltaWloc() const { return _DeltaWloc_tabcd; }

private:
  /// Lifetime of an array of the memory estimate: resident for the whole run (HELD: already allocated by the caller or
  /// lr_setup when the table is printed, PERSIST: allocated later), or alive only in one step of an iteration (Dyson solve,
  /// ΔΠ, W solve, ΔΣ) or in the hessian evaluation that follows the solves.
  enum lr_life_t { HELD, PERSIST, T_DYSON, T_PI, T_W, T_SIGMA, T_HESS, N_LIFE };
  struct lr_memory_entry {
    std::string name;
    std::string shape;
    double nelem;
    bool dist;
    lr_life_t life;
    double node_factor = 1.0;   ///< busiest node's share of a distributed array over an even split
  };
  /// The large arrays of one phase and their sums in GiB per node (of the busiest node)
  struct lr_memory_totals {
    std::vector<lr_memory_entry> arrays;
    double shared = 0.0, dist = 0.0, dist_per_node = 0.0;   ///< persistent, in use or allocated later (dist: all nodes)
    double later_per_node = 0.0;                            ///< persistent, allocated later
    std::array<double, N_LIFE> step{};
    long peak_step = 0;
    double caches_per_node = 0.0;   ///< the ΔG^R caches of allocate_dG_R_caches, listed at their full size
    double persistent() const { return shared + dist_per_node; }
    /// Persistent arrays plus the largest step
    double peak() const { return persistent() + step[peak_step]; }
  };

  /**
   * The large arrays of an LR phase with their lifetimes and per-node sums, without logging: the node-replicated band-basis
   * arrays (~ nk·nt·nb²), the comm-distributed aux-basis arrays (~ nk·nt·NP²), the striped previous-iterate/accelerator
   * history, the hessian stores and the per-iteration transients. The peak is the persistent arrays plus the largest of the
   * steps (Dyson, ΔΠ, W, ΔΣ, hessian evaluation), each with what is alive in it. With response stars Σ's ΔΣ_PQ buffer, the
   * pair buffers and the Σ projection arrays are kept (listed as persistent, as the optional ΔG^R caches); without them
   * the Π and Σ work buffers are listed in their steps. Called by print_memory_estimate for its phase and every other one.
   */
  lr_memory_totals memory_totals(lr_params const& p, lr_memory_sizes const& mem) const;
  /// Bytes per rank of Y and C of the Σ projection to the band basis (two_stage_a2p_t) with n_resp k slots
  double a2p_bytes(long n_resp, long Np) const;
  /// Accelerator history of a phase with `p`, from its settings. Called by lr_setup and print_memory_estimate.
  static lr_hist_t history_sizes(lr_params const& p);
  /// The GCR basis capacity of a phase with `p`
  static size_t gcr_capacity(lr_params const& p);
  /// DIIS extrapolates from this many entries; a shallower subspace keeps no history
  static constexpr size_t diis_min_subsp = 3;
  /// The sizes of an LR phase with `p` on `slots`, from its settings; lr_setup replaces those of arrays it holds
  lr_memory_sizes memory_sizes(lr_params const& p, lr_slot_sizes const& slots, long NP) const;
  /// Average a ΔF or ΔΣ kernel output over the little group of each k (response stars; no-op without).
  /// Called by apply_kernel and apply_kernel_gw inside the timer of the kernel that produced it.
  template<typename Array_t>
  void average_little_group(Array_t& a, const lr_params& p, std::optional<std::vector<long>> const& lead = std::nullopt);

  /**
   * Apply one whole kernel — the operator's p.kernel or the preconditioner's
   * p.precond_kernel — to the supplied ΔDm / ΔG. Both branches are optional — a
   * kernel carrying only ΔF does no Σ work, and vice versa.
   *
   * @param precond         - [INPUT]  apply K_pc (on _lr_hf_pc, without the
   *                                   static inputs) instead of the operator
   * @param sDeltaF_out     - [OUTPUT] this kernel's ΔF, OVERWRITTEN (not
   *                                   accumulated). Untouched when the kernel
   *                                   carries no ΔF.
   * @param pDeltaSigma_out - [OUTPUT] this kernel's ΔΣ, overwritten; null
   *                                   evaluates the ΔF branch alone.
   * @param sDeltaDm_skij   - [INPUT]  ΔDm the ΔF branch contracts
   * @param sDeltaG_tskij   - [INPUT]  ΔG the Σ branch contracts (ΔΠ and term 2 use the unperturbed _sG_tskij)
   * @param sDeltaSigma_term2_tskij - [OUTPUT] ΔΣ term 2 alone; non-null iff
   *                                   p.split_sigma_terms
   * @param DeltaF_PQ_out   - [OUTPUT] optional root-only aux-basis ΔF_PQ
   *                                   (see lr_hf::evaluate)
   */
  void apply_kernel(bool precond,
                    sArray_t<Array_view_4D_t>& sDeltaF_out,
                    sArray_t<Array_view_5D_t>* pDeltaSigma_out,
                    const sArray_t<Array_view_4D_t>& sDeltaDm_skij,
                    const sArray_t<Array_view_5D_t>* pDeltaG_tskij,
                    thc_reader_t& thc,
                    const lr_params& p,
                    sArray_t<Array_view_5D_t>* sDeltaSigma_term2_tskij = nullptr,
                    nda::array<ComplexType, 4>* DeltaF_PQ_out = nullptr);

  /**
   * The GW self-energy branch of apply_kernel, operator only: ΔΠ -> ΔW -> ΔΣ,
   * into `sSigma_tskij_out`, overwriting it. Each divergence correction is applied
   * by the evaluator that owns the term it corrects, so passing the overlap and
   * the heads is all this has to do.
   *
   * Split out from apply_kernel because it is long, not because it is a separate
   * concept: the static ΔF branch is one lr_hf::evaluate call with none of this
   * pipeline behind it.
   */
  /// Allocate _forward_dG_R and _backward_dG_R if they fit in the node memory; see the definition.
  void allocate_dG_R_caches(const lr_params& p, long field_slots, long Np);

  /// The W_c(t,R) of _W_ops as Σ reads it
  solvers::lr_W_tR W_tR() const;

  void apply_kernel_gw(sArray_t<Array_view_5D_t>& sSigma_tskij_out,
                       const sArray_t<Array_view_5D_t>& sDeltaG_tskij,
                       thc_reader_t& thc,
                       const lr_params& p,
                       sArray_t<Array_view_5D_t>* sDeltaSigma_term2_tskij);

  /**
   * The preconditioner z = M⁻¹ r, M = 1 - K_pc Pχ. `r` and `z` are this rank's
   * slices of the concatenated (ΔF, ΔΣ) residual and direction, as lr_gcr holds
   * them; GCR and the damping iteration both call it.
   *
   * Solves z_F = r_F + K_pc[Pχ(z_F, r_Σ)] for the ΔF part and passes ΔΣ through,
   * z_Σ = r_Σ: gather r, then precond_solve(r_F, &r_Σ, std::nullopt), then z = (r_F + y_F, r_Σ).
   * r_S is scratch of the shape of ΔG(τ), overwritten by the gathered r_Σ (lr_solve_one passes ΔG(τ)).
   *
   * Collective on comm.
   */
  void precond_apply(nda::array<ComplexType, 1> const& r, nda::array<ComplexType, 1>& z,
                     thc_reader_t& thc, const lr_params& p, sArray_t<Array_view_5D_t>& r_S);

  /**
   * The inner solve of precond_apply on shared arrays: y_F = K_pc[Pχ(r_F + y_F, r_Σ)]
   * from y_F = 0, left in *_sDeltaF_pc_y. For r_S = null there is no ΔΣ part (the
   * start y_F = K_pc χ(ΔH0 + y_F)); otherwise one full Dyson pass gives the ΔDm of
   * r_Σ and of the dynamic source ΔH(iω) (DeltaH_wskij, given only by the start solve of a run with
   * a source), and each sweep is a ΔDm-only Dyson pass on r_F + y_F, one K_pc evaluation
   * and one step of the ΔF-only _pc_gcr on y_F. The sweeps stop at
   * ‖r_in‖ ≤ p.precond_tol·‖r_in,0‖ or after p.precond_max_iter; the outer GCR is
   * flexible, so there the inner accuracy changes the rate only. The _pc_gcr basis
   * is recycled across solves (reset_rhs): its operator I - K_pc Pχ is the same on
   * every call. K_pc runs without the static inputs, so the inner problem has no
   * constant term. A hit cap warns at the start solve (r_Σ == nullptr) of a max_iter = 0
   * run, where the inner accuracy is part of the answer; every other hit is counted
   * (_pc_cap_hits of _pc_applies) and reported after the loop if the run did not
   * converge, since a converged run does not depend on the inner accuracy.
   *
   * `r_F` is a view of the node-replicated r_F (std::nullopt: r_F = 0).
   *
   * Collective on comm.
   */
  void precond_solve(opt_const_view_4D_t r_F,
                     const sArray_t<Array_view_5D_t>* r_S,
                     opt_const_view_5D_t DeltaH_wskij,
                     thc_reader_t& thc, const lr_params& p);

  /// The HSEX kernel V + W_c(iν=0) lr_hf contracts; called only when the operator or the preconditioner is HSEX,
  /// for which lr_setup has checked that `_W_ops` holds dWc0_qPQ.
  solvers::lr_hf::hsex_kernel_t hsex_kernel();

  simple_dyson& _dyson;
  std::shared_ptr<mpi_context_t> _mpi;
  const mf::MF* _MF;

  lr_dyson _lr_dyson;

  // --- Solvers, built once by lr_setup and reused by every lr_solve_one. Each
  //     latches the perturbation q and a cache keyed on its usage — the exchange
  //     kernel for lr_hf, the (term1, term2) combination for lr_gw. The
  //     preconditioner has its own lr_hf, since its exchange kernel may differ
  //     from the operator's.
  //     Declared before the arrays below: darray_t stores a raw communicator_t*,
  //     so communicator-owning objects must outlive the arrays built on them.
  solvers::lr_hf_field_cache _hf_field;           // field-lift workspace shared by _lr_hf and _lr_hf_pc (declared first: destroyed last)
  std::unique_ptr<solvers::lr_hf> _lr_hf;        // ΔF of the operator, and the ΔF_PQ output
  std::unique_ptr<solvers::lr_hf> _lr_hf_pc;     // ΔF of the preconditioner kernel
  std::unique_ptr<solvers::lr_gw> _lr_gw;        // ΔΣ (term 1 in split-output mode)
  std::unique_ptr<solvers::lr_gw> _lr_gw2;       // the second ΔΣ evaluation of split_sigma_terms
  std::unique_ptr<solvers::lr_rpa_pi> _lr_pi;
  std::unique_ptr<solvers::lr_scr_coulomb_t> _lr_scr;
  /// DIIS, when iter_params.alg == "DIIS" and the kernel is not empty.
  std::optional<iter_scf::diis_mixer> _diis;
  /// GCR in place of _diis when iter_params.alg == "GCR" and the kernel is
  /// not empty.
  std::unique_ptr<lr_gcr> _gcr;
  /// The preconditioner's ΔF-only inner GCR, preconditioned runs only.
  std::unique_ptr<lr_gcr> _pc_gcr;

  // --- Cached operands (constant across perturbations and SCF iterations) ---
  std::optional<sArray_t<Array_view_5D_t>> _sG_tskij;  // unperturbed G(τ), fitted from lr_setup's G(iω)
  const lr_W_operands* _W_ops = nullptr;         // caller-owned W operands, read only (set by lr_setup)
  std::optional<lr_G_R_pair_t> _G_pair;  // equilibrium G^R pair of this driver (sigma_G_dW kernels), built by lr_setup
  /// Forward ΔG^R(τ) written by Π and read by Σ in the same kernel call (GW on response stars); allocated in the first call of the driver
  /// (one phase) if it fits in the node memory, empty otherwise (Σ recomputes it)
  std::optional<lr_G_R_cache> _forward_dG_R;
  std::optional<lr_G_R_cache> _backward_dG_R;   ///< ΔG^R(β-τ), Π's second leg and Σ's backward leg; only with _forward_dG_R
  bool _forward_dG_R_decided = false;
  double _accel_hist_bytes_per_rank = 0.0;   ///< the accelerator history (GCR basis or DIIS entries) per rank, striped over the global comm
  double _a2p_bytes_per_rank = 0.0;          ///< Y and C of the Σ projection to the band basis (two_stage_a2p_t), of the largest P tile
  /// What run_phases[0] lists beyond this phase, per rank (print_memory_estimate, without ΔG^R caches)
  double _other_phases_bytes_per_rank = 0.0;
  /// largest part of ΔF, ΔΣ removed by response_stars::project_little_group, relative to _little_group_scale (response stars)
  double _little_group_defect = 0.0;
  std::array<double, 2> _little_group_scale = {0.0, 0.0};  ///< largest norm of ΔF, of ΔΣ that was averaged in the current solve
  std::optional<lr_ibc_DeltaX> _opt_ibc;

  // --- Per-perturbation buffers: allocated once. Each is either zeroed at the top
  //     of lr_solve_one or written before it is read, so mode m's solve cannot
  //     see mode m−1's state.
  /// Element slicing, over the global comm, of the node-replicated arrays (ΔF, ΔΣ): the
  /// DIIS history, the previous iterate and its norms are all elementwise, so each rank
  /// handles one slice and the whole job stores each of them once instead of once per
  /// node. The second block is ΔΣ(iω) when the kernel carries a Σ, ΔV_QPGW in qp mode,
  /// and absent otherwise.
  iter_scf::hist_vec_layout _hist_layout;
  /// The same slicing of ΔF alone, for the preconditioner's inner GCR (_pc_gcr);
  /// built only when a precond_kernel is set.
  iter_scf::hist_vec_layout _hist_layout_pc;
  /// This rank's slices of the iterate y that entered the current iteration (ΔF and the second
  /// block). apply_kernel (and lr_qp_approx in qp mode) writes g(y) into the shared arrays and
  /// the mixing then overwrites them with the next iterate, so y survives only here. The damping
  /// uses it as the target, DIIS as g(y) - y (and as the fallback target), GCR as the probe y,
  /// and the convergence norms ‖Δ - Δ_prev‖ read it.
  iter_scf::hist_vec _prev_vec;
  /// This rank's slices of the DIIS residual g(y) - y, filled before each _diis->push.
  iter_scf::hist_vec _res_vec;
  /// The same for ΔDm, which is not mixed (dyson_pass overwrites it): read only by the convergence norm ‖ΔDm - ΔDm_prev‖.
  nda::array<ComplexType, 1> _DeltaDm_prev;

  // --- response stars: ΔF, ΔDm and ΔH0 of the solve are on the slots of the star representatives (the layout of ΔG(τ), ΔΣ(τ)).
  /// sqrt of the star size of each slot (empty without stars): the full-BZ norms and GCR products of ΔF, ΔDm count slot j _slot_weight[j]^2 times
  std::vector<double> _slot_weight;
  /// Number of k of ΔF, ΔDm, ΔH0, the slots (star representatives with response stars, else the IBZ), set by lr_setup
  long _n_resp = 0;

  /// δW^loc(τ) of the last kernel evaluation of the current lr_solve_one.
  std::optional<nda::array<ComplexType, 5>> _DeltaWloc_tabcd;

  // --- Preconditioner buffers (preconditioned runs only): r_F, the ΔDm of r_Σ, the inner iterate y_F and its
  //     ΔDm. r_Σ itself is gathered in the caller's ΔG(τ).
  std::optional<sArray_t<Array_view_4D_t>> _sDeltaF_pc_r, _sDeltaF_pc_y;
  std::optional<sArray_t<Array_view_4D_t>> _sDeltaDm_pc, _sDeltaDm_pc_y;
  /// Sweeps made by the last precond_apply, for the iteration log.
  int _pc_sweeps = 0;
  int _pc_applies = 0;    ///< precond_solve calls of the current solve
  int _pc_cap_hits = 0;   ///< of them, those that stopped at precond_max_iter above tolerance

  bool _setup_done = false;

  int _nts;
  int _ns;
  int _nkpts;
  int _nkpts_ibz;
  int _nbnd;

  utils::TimerManager _Timer;
};

} // namespace methods

#endif // COQUI_LR_DRIVER_HPP
