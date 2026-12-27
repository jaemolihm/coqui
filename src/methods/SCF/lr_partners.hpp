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

#ifndef COQUI_LR_PARTNERS_HPP
#define COQUI_LR_PARTNERS_HPP

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <utility>
#include <vector>

#include "configuration.hpp"
#include "mean_field/symmetry/irrep_partners.hpp"
#include "methods/ERI/response_stars.hpp"
#include "methods/ERI/thc_reader_t.hpp"
#include "methods/SCF/lr_driver.hpp"
#include "methods/SCF/lr_hessian.hpp"
#include "methods/SCF/lr_run_inputs.hpp"

/**
 * Linear response on irrep partners: from the static sources ΔV_m of a run to the few partner sources that are solved,
 * each on the stars of its own subgroup H, and from their responses back to the user modes. The group theory is
 * mean_field/symmetry/irrep_partners.hpp; here D(S) comes from the sources on the k mesh, and the sources live on stars.
 */
namespace methods {

/// The irrep partners of the sources of one run, built by find_lr_partners.
struct lr_partner_set {
  /// stars of the candidate operations: those of the parent group that keep Q and map the k mesh onto itself
  std::unique_ptr<response_stars> group;
  /// one entry per irrep in the span of the sources; `subgroup` and `coset` index group->operations
  std::vector<mf::irrep_partners_t> irreps;
  /// ΔV(-k-Q) = η ΔV(k)^T: +1 or -1; 0 if the sources have no common η, then `irreps` is empty
  int eta = 0;
  /// largest residual r(S) = ‖S E - E D(S)‖ / ‖E‖ of the operations in use
  double max_defect = 0.0;
  /// the operations of group->operations in use (a subgroup), ascending
  std::vector<long> operations;
  /// (n_g, n_mode, n_mode): <ΔV_m|S_g ΔV_n> for the operations of group
  nda::array<ComplexType, 3> overlaps;
  /// index of group->operations[g] in the parent operations given to find_lr_partners (their Cartesian rotations)
  std::vector<long> parent_operation;

  /// H of an irrep, in the order of its characters: the operations of the stars its partners are solved on
  std::vector<utils::symm_op> subgroup_operations(long irrep) const {
    std::vector<utils::symm_op> ops;
    for (long g : irreps[irrep].subgroup) ops.push_back(group->operations[g]);
    return ops;
  }
  /// The law (χ, η) of the partners of an irrep on stars of subgroup_operations(irrep)
  star_character character(long irrep) const { return {irreps[irrep].chi, eta}; }
  /// the irreps with the same H, grouped in the order of their first appearance
  std::vector<std::vector<long>> irreps_by_subgroup() const;
  /// ||C(alpha, :, m)|| of every user mode m, the part of partner `alpha` of `irrep` in that mode
  nda::array<double, 1> mode_norms(long irrep, long alpha) const;
  /// Solver tolerance of partner `alpha` of `irrep` for user modes solved to `tol`: tol / max_m mode_norms. V_m = Σ C(α, i, m)
  /// T_i φ_α, so the residual of φ_α enters a mode that many times at most
  double partner_tol(double tol, long irrep, long alpha) const;
  /// true if user mode `mode` is a combination of the partners of copy `alpha` of `irrep`: their solves enter its results
  bool enters(long irrep, long alpha, long mode) const;
};

/**
 * What the linear-response solves on one set of k slots share: the slots and their weights, the W operands on them and
 * the response arrays. Built by run_lr_partners (one per subgroup H) and by run_lr_efield_calc (one per star set, or all
 * k), and destroyed with its arrays when the solves on these slots are done.
 */
struct lr_slot_workspace {
  using sArray_4D_t = math::shm::shared_array<Array_view_4D_t>;
  using sArray_5D_t = math::shm::shared_array<Array_view_5D_t>;

  /**
   * Allocates ΔDm, ΔF (ns, n_slot, nb, nb), ΔG(τ) and, with has_sigma, ΔΣ(τ) (nt, ns, n_slot, nb, nb). Collective on
   * the node communicator.
   *
   * @param stars         - [INPUT] the star set; nullptr: every k of the full BZ is a slot
   * @param k_weight_full - [INPUT] weights of the full-BZ k points
   * @param W             - [INPUT] W operands on these slots; must outlive the workspace
   * @param w_blocks      - [INPUT] irrep-block W cache of the ΔW rung, or nullptr
   */
  lr_slot_workspace(utils::mpi_context_t<mpi3::communicator>& mpi, response_stars const* stars,
                    nda::array<double, 1> const& k_weight_full, lr_W_inputs const& W,
                    std::shared_ptr<solvers::lr_w_irrep_cache> w_blocks, long ns, long nb, long nt, bool has_sigma,
                    bool split_sigma_terms = false);

  /// node-shared arrays on the slots: (n_w, ns, n_slot, nb, nb) and (ns, n_slot, nb, nb)
  sArray_5D_t make_5D(long n_w) const;
  sArray_4D_t make_4D() const;
  sArray_5D_t* Sigma() { return sDeltaSigma_tskij ? &*sDeltaSigma_tskij : nullptr; }
  sArray_5D_t* Sigma_GdW() { return sDeltaSigma_GdW_tskij ? &*sDeltaSigma_GdW_tskij : nullptr; }

  /// The lr_params of a solve with `kernel` and the source law `character` on these slots: `settings` (accelerator,
  /// tolerance, preconditioner, ibz_G_map, U(R) cache) plus the slots and the W operands
  lr_params make_params(lr_params const& settings, lr_kernel_spec const& kernel, star_character const& character) const;

  utils::mpi_context_t<mpi3::communicator>& mpi;
  long ns, n_slot, nb;
  response_stars const* stars;
  nda::array<double, 1> k_weight;  ///< per slot, star size included
  lr_W_inputs const& W;
  std::shared_ptr<solvers::lr_w_irrep_cache> w_blocks;
  sArray_4D_t sDeltaDm_skij, sDeltaF_skij;
  sArray_5D_t sDeltaG_tskij;
  std::optional<sArray_5D_t> sDeltaSigma_tskij;
  std::optional<sArray_5D_t> sDeltaSigma_GdW_tskij;  ///< the G·ΔW term of ΔΣ, with split_sigma_terms
};

/// The indices of the operations of `ops`, ascending, that keep Q (SQ = Q + G) and map every point of the mesh `kpts_crys`
/// (crystal coordinates) onto the mesh. Called by find_lr_partners and partner_path_ineligible_reason.
std::vector<long> mesh_operations(nda::array<double, 2> const& kpts_crys, std::vector<utils::symm_op> const& ops,
                                  std::array<double, 3> const& Q);

/// Overlaps of the sources with their images under the operations of stars, built by source_overlaps.
struct lr_source_overlaps {
  /// (n_g + 1, n_mode, n_mode): M(g) = <ΔV_m|S_g ΔV_n> for the operations of the stars, M(n_g) = <ΔV_m|Θ ΔV_n> with
  /// Θ: ΔV(k) -> ΔV(-k-Q)^T
  nda::array<ComplexType, 3> M;
  /// per operation S of the stars: number of mesh points with Sk = k plus the number with -Sk - Q = k
  std::vector<long> n_fixed;
};

/**
 * Overlaps <ΔV_m|e ΔV_n> over the mesh for every e in G × {1, Θ}, G the operations of `stars` (operation 0 the identity),
 * from the frame tensor over the representatives k0 of the stars,
 *   Ṽ_m(h; k0) = h⁻¹[ΔV_m(h k0)],  h in G × {1, Θ},
 *   <ΔV_m|e ΔV_n> = Σ_k0 1/|stab(k0)| Σ_h <Ṽ_m(e∘h; k0), Ṽ_n(h; k0)>.
 * Every h is g_i∘s with g_i the operation of the member i = h k0 and s in the stabilizer of k0, so h⁻¹ = s⁻¹ g_i⁻¹ takes
 * only the sewing the stars hold (rotate_back), and every image under G follows from one rotation of each source matrix.
 * `DeltaH0_mskij` = (mode, s, k, nb, nb) on every k. Called by find_lr_partners. Collective on mpi.comm, the
 * representatives are distributed over its ranks.
 */
lr_source_overlaps source_overlaps(utils::mpi_context_t<mpi3::communicator>& mpi, response_stars const& stars,
                                   nda::array_const_view<ComplexType, 5> DeltaH0_mskij);

/**
 * The partner set of a run without symmetry: no stars, H = {E}, one irrep whose n_mode copies are the user modes
 * themselves (partner = C = 1). Used by run_lr_efield_calc on the full-BZ view.
 */
lr_partner_set trivial_partners(long n_mode);

/**
 * The irrep partners of the sources `DeltaH0_mskij` = (mode, s, k, nb, nb), node-shared and given on every k, under the
 * operations of `group`.
 *
 * With G the operations of `group` and Θ: ΔV(k) -> ΔV(-k-Q)^T, the overlaps <ΔV_m|e ΔV_n> of every e in G × {1, Θ} are
 * sums over the representatives of `group` of the sources rotated back to them. From these: η from <ΔV_m|Θ ΔV_m>, and
 * with η set the global root runs mf::find_irrep_partners on <ΔV_m|S ΔV_n> and broadcasts. Operations with a residual
 * r(S) >= 1e-4 are not used (logged), so that a source that breaks a symmetry is solved without it.
 *
 * Collective on mpi.comm.
 */
lr_partner_set find_lr_partners(utils::mpi_context_t<mpi3::communicator>& mpi, std::unique_ptr<response_stars> group,
                                nda::array_const_view<ComplexType, 5> DeltaH0_mskij);

/**
 * Q = 0 stars of the full point group on the full-BZ view `thc`: the operations of `parent_ops` that keep the mesh, with the
 * IBZ k and q points of the parent mean field as representatives. The unperturbed G and W are invariant under them: the W
 * solve on the parent IBZ and the lift of G (lr_params::parent_stars) use these stars at any Q. Collective on mpi.comm.
 */
std::unique_ptr<response_stars> parent_response_stars(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& thc,
                                                      std::vector<utils::symm_op> const& parent_ops);

/**
 * find_lr_partners for a run on the full-BZ view `thc`: the stars of the operations of `parent_ops` that pass
 * mesh_operations, at Q = 0 parent_response_stars. Called by the linear-response drivers. Collective on mpi.comm.
 */
lr_partner_set find_lr_partners(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& thc,
                                std::vector<utils::symm_op> const& parent_ops, std::array<double, 3> const& Q,
                                nda::array_const_view<ComplexType, 5> DeltaH0_mskij);

/**
 * The partners of a field stack and a phonon stack at Q = 0, one set over n_field + n_phonon modes (the field modes
 * first), so that equivalent copies of both share H, χ and T_i and can be contracted with each other. Each copy
 * combines the modes of one stack only, the field copies first in every irrep. The velocity matrix V must be odd under
 * the transpose (checked); set.eta = +1 is the parity of the phonon copies and of the field sources V^E built from the
 * field copies, or 0 with `irreps` empty if the phonon stack is not even.
 *
 * Called by run_lr_efield_calc with the phonon modes of run_phonon(efield = true). Collective on mpi.comm.
 *
 * @param group - [INPUT] the Q = 0 stars of the candidate operations
 */
lr_partner_set find_field_phonon_partners(utils::mpi_context_t<mpi3::communicator>& mpi, std::unique_ptr<response_stars> group,
                                          nda::array_const_view<ComplexType, 5> V_mskij,
                                          nda::array_const_view<ComplexType, 5> g_mskij);

/// As above on the full-BZ view `thc`, with the parent_response_stars of `parent_ops`
lr_partner_set find_field_phonon_partners(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& thc,
                                          std::vector<utils::symm_op> const& parent_ops,
                                          nda::array_const_view<ComplexType, 5> V_mskij,
                                          nda::array_const_view<ComplexType, 5> g_mskij);

/// What the average of partner_source removed from the source φ, relative to φ.
struct source_symmetry_error {
  double all_k = 0.0;    ///< sqrt(Σ_i ‖g_i⁻¹ φ(i) - φ_avg‖² / Σ_i ‖φ(i)‖²) over every k of the mesh
  double worst_k = 0.0;  ///< max over the representatives k0 of ‖φ(k0) - φ_avg(k0)‖ / ‖φ(k0)‖
  long ik = 0;           ///< the k0 of worst_k
};

/**
 * The source of one partner, φ = Σ_n coefficients(n) ΔV_n (coefficients = partner(α, ·) of a copy α of `irrep`), with the
 * law (χ of the irrep, eta), on the representatives of `H_stars` (stars of set.subgroup_operations(irrep)): every
 * representative takes the average over its star of the members rotated back to it, then over its little group
 * (project_little_group). The average over the whole star removes the part of the source that breaks the symmetry, so
 * that its error enters the response only at second order in the hessian; the matrix at the representative alone would
 * enter at first order.
 *
 * Called by the linear-response drivers for the ΔH0 of one solve. Every node fills its own copy of
 * sOut_skij = (s, slot, nb, nb) and computes the returned error from its own copy of DeltaH0_mskij, which must therefore be
 * the same on every node. Collective on mpi.comm (the little-group average of step 2 reduces across the nodes).
 */
source_symmetry_error partner_source(utils::mpi_context_t<mpi3::communicator>& mpi, lr_partner_set const& set, long irrep,
                                     nda::array_const_view<ComplexType, 1> coefficients, int eta,
                                     response_stars const& H_stars,
                                     nda::array_const_view<ComplexType, 5> DeltaH0_mskij,
                                     math::shm::shared_array<Array_view_4D_t>& sOut_skij);

/// Logs what partner_source removed from the source of partner `partner` (counted from 1), and warns if worst_k exceeds
/// 1e-7. `source` names the input in the warning. Called by the linear-response drivers after partner_source.
void log_source_symmetry_error(source_symmetry_error const& error, long partner, std::string const& source,
                               nda::array<double, 2> const& kpts_crys);

/**
 * A G-invariant sesquilinear form of the user modes (a hessian <ΔV_m|ΔX_n>) from its values between the first partners,
 * blocks[irrep](α, β) = <φ_α|ΔX_β>:  H_mn = Σ_irreps Σ_αβi C(α,i,m)^* blocks(α, β) C(β,i,n). Different irreps do not
 * couple. Called by the linear-response drivers after the last solve.
 */
nda::array<ComplexType, 2> rebuild_form(lr_partner_set const& set, std::vector<nda::array<ComplexType, 2>> const& blocks);

/**
 * The hessian of the user modes from the hessians between the first partners, one block per irrep: every matrix by
 * rebuild_form, with herm_* of the rebuilt ones and Delta_mu_improved = 0. A block may have fewer stationary columns
 * than copies (the leading ones) or none (a plain-only hessian); those entries are zero. Without `stationary` only the
 * plain matrix is built. Called by run_lr_partners and run_lr_efield_calc after the last solve.
 */
lr_hessian_result_t rebuild_hessian(lr_partner_set const& set, std::vector<lr_hessian_result_t> const& blocks, bool stationary);

/// What the partner path reads from a run, besides the solver settings of lr_params. run_lr_efield_calc takes the
/// output options of its phonon modes in the same form (lr_extra_static_modes).
struct lr_partner_options {
  // read by partner_path_ineligible_reason
  bool exchange_static_W = false;   ///< method HSEX
  std::string unperturbed = "checkpoint";
  bool recompute_W = false;
  bool dynamic_source = false, embedding = false, ibc_or_DeltaV = false, qp_static_sigma = false,
       include_xc = false, output_aux_fock = false;
  // read by run_lr_partners
  std::string prefix, input_grp, h0_source;  ///< the ground-state checkpoint, as run_lr
  long input_iter = -1;
  std::string response_div_treatment;        ///< the option; empty: select_response_div_treatment chooses
  std::string div_treatment = "gygi";        ///< unperturbed "mf_dft" only: that of W0, which no checkpoint holds
  bool thc_symmetry = false;                 ///< read by select_response_div_treatment
  bool hessian = false;                      ///< lr_hessian is not "none" (stationary: lr_params::hessian_stationary)
  bool w_irrep_blocks = false;               ///< W blocks of the irreps of H in the ΔW Dyson equation
  bool save_response = true;                 ///< write the per-mode ΔDm, ΔF and ΔΣ
  std::string output;                        ///< the results go to <output>.mbpt.h5, which must exist
  std::string precond_method;                ///< the label of the results; empty: none
  std::optional<long> nbnd_save;             ///< bands of ΔΣ and ΔG kept in the results
  bool replace_lr_results = false;           ///< delete the results of earlier runs before writing (run_phonon)
};

/**
 * Why a run cannot take the partner path, as far as the mean field, the THC and the options show it, or "" if it can.
 * Not covered, since it needs the sources: a common η (lr_partner_set::eta), and η = -1 with a ΔW rung; run_lr_partners
 * returns those.
 *
 * Called by the linear-response drivers before any work, to choose the path or to abort with the reason. Collective (the
 * pivot symmetry of the THC is built on first use).
 *
 * @param thc - [INPUT] the THC of the run; its mean field must be a full-BZ view for the partner path
 * @param Q        - [INPUT] wavevector of the sources, crystal coordinates
 * @param settings - [INPUT] kernel and iter_params of the run
 */
std::string partner_path_ineligible_reason(thc_reader_t& thc, std::array<double, 3> const& Q, lr_params const& settings,
                                           lr_partner_options const& options);

/**
 * T_i · (representative of H -> k') for the coset representatives T_i of one irrep and every k' of the mesh: with
 * k = T_i⁻¹ k' a member of an H star, A0 the matrix of a response of a first partner at the slot of that star and
 * U_X = u_X^H(slot -> k) u_X^{T_i}(k -> k'), X = right (k) or left (k+Q),
 *   (T_i ΔA)(k') = factor · U_left† A0 U_right,   with A0^T for A0 if anti,   factor = χ* (η χ* if anti) of the H member.
 * At Q = 0 the two legs are equal and U_right serves both. Built by make_partner_rotation, read by add_partner_response.
 */
struct partner_rotation_t {
  math::shm::shared_array<Array_view_4D_t> U_right;                ///< (i, k', nb, nb), node-shared
  std::optional<math::shm::shared_array<Array_view_4D_t>> U_left;  ///< as U_right, at Q != 0 only
  /// bytes of the rotation matrices of one node
  double bytes() const { return double((U_right.size() + (U_left ? U_left->size() : 0)) * sizeof(ComplexType)); }
  nda::array<long, 2> slot;                         ///< (i, k'): slot of the H star of k
  nda::array<bool, 2> anti;                         ///< (i, k')
  nda::array<ComplexType, 2> factor;                ///< (i, k')
};

/**
 * The rotation tables of one irrep, from the sewing of the stars of set.group (T_i, k -> k') and of its subgroup H
 * (slot -> k), at the Q of the stars. Called by run_lr_partners while the stars of H exist; the tables outlive them. Collective on
 * node_comm, the communicator that fills and holds U.
 */
partner_rotation_t make_partner_rotation(lr_partner_set const& set, long irrep, response_stars const& H_stars,
                                         boost::mpi3::shared_communicator& node_comm);

/**
 * The part of copy `alpha` of `irrep` in the response of user mode m, added to A_mode:
 *   A_mode(l, k') += Σ_i C(alpha, i, m) (T_i ΔA_alpha)(k'),   terms with C = 0 skipped,
 * from the response ΔA_alpha = A_slots on the slots of H. l runs over the leading axes (τ, spin), flattened. A_mode keeps
 * the leading nbs x nbs band block of the result, nbs = A_mode.extent(3): U†(nbs x nb) A0(nb x nb) U(nb x nbs). The bands
 * of A0 are not cut first, since U mixes the bands of a block that is not closed at k.
 *
 * Called for every partner of a mode by the writer of run_lr_partners. Every rank of node_comm, on which A_mode is shared, adds its
 * own (l, k') and does so for every call with the same shape; the caller zeroes A_mode before and synchronizes after.
 */
void add_partner_response(partner_rotation_t const& rotation, mf::irrep_partners_t const& irrep, long alpha, long m,
                          boost::mpi3::shared_communicator& node_comm, nda::array_const_view<ComplexType, 4> A_slots,
                          nda::array_view<ComplexType, 4> A_mode);

/// Result of run_lr_partners: niter and Δμ per user mode, or the reason why the sources cannot take the partner path
using lr_partner_result = std::variant<std::pair<nda::array<long, 1>, nda::array<ComplexType, 1>>, std::string>;

/**
 * The linear response at Q of the static sources ΔV_m on irrep partners (perturbation_symmetry): find_lr_partners,
 * then for every distinct subgroup H the stars of H, the W operands on them from the parent IBZ q points and one
 * lr_driver, on which partner_source and lr_solve_one solve one partner per copy of each irrep with this H. The hessian
 * of the user modes is rebuild_form of the hessians <φ_α|ΔX_β> of the irreps.
 *
 * Writes to <options.output>.mbpt.h5, in the layout of the full-BZ solve: per mode "linear_response/mode{m}/" (or
 * "linear_response/" for a single mode) with ΔDm, ΔF on all bands, ΔΣ(τ) and ΔG(τ) (if kept) trimmed to nbnd_save, niter
 * and Δμ, and the hessian of the modes. The results of earlier runs are deleted right before, with replace_lr_results.
 *
 * Called by run_lr_calc (and through it run_phonon_calc) after partner_path_ineligible_reason gave no reason. Kept apart
 * from the mode loop of run_lr_calc, which solves every mode on the full-BZ view: state, W operands and response arrays
 * differ. With settings.fix_density at Q = 0, Δμ and its response head are those of the identity irrep, every other irrep has Δμ = 0
 * by symmetry. Returns niter (the largest iteration count of the
 * partners that enter the mode) and Δμ per user mode. If the sources have no common transpose parity, or it is odd with
 * the ΔW rung, returns that reason instead, before anything is loaded or written, and the caller aborts or solves on the
 * full BZ. Collective on mpi->comm.
 *
 * @param thc                - [INPUT] the THC of the full-BZ view
 * @param Q                  - [INPUT] wavevector of the sources in crystal coordinates, a difference of k mesh points
 *                             within 1e-6; the exact difference is used
 * @param settings           - [INPUT] kernel, preconditioner, iter_params, max_iter, tol, fix_density, hessian_stationary,
 *                             save_DeltaG (the per-mode output has ΔG)
 * @param DeltaH0_mskij_root - [INPUT] (nmodes, ns, nk, nb, nb) on every k, root only
 */
lr_partner_result run_lr_partners(
    std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> const& mpi, thc_reader_t& thc, imag_axes_ft::IAFT& ft,
    std::array<double, 3> const& Q, lr_params const& settings, lr_partner_options const& options,
    std::optional<nda::array<ComplexType, 5>> const& DeltaH0_mskij_root);

/// The response of one first partner on the slots of its H, node-shared on the node of the global root.
struct lr_partner_response_t {
  std::optional<math::shm::shared_array<Array_view_4D_t>> DeltaDm_skij, DeltaF_skij;       ///< save_response
  std::optional<math::shm::shared_array<Array_view_5D_t>> DeltaSigma_tskij, DeltaG_tskij;  ///< save_response, Σ kernel; save_DeltaG
  std::optional<math::shm::shared_array<Array_view_5D_t>> DeltaSigma_GdW_tskij;            ///< save_response, split_sigma_terms
  double bytes() const;  ///< of one node
};

/// What the per-mode output needs of one irrep.
struct lr_partner_irrep_output_t {
  mf::irrep_partners_t irrep;
  partner_rotation_t rotation;
  std::vector<lr_partner_response_t> partners;  ///< one per copy α of irrep
};

/// Node-shared copies of the responses held by `ws`, taken right after a partner solve: ΔDm, ΔF, ΔΣ with save_response,
/// ΔG with save_DeltaG. Collective on mpi.node_comm.
lr_partner_response_t keep_partner_response(utils::mpi_context_t<mpi3::communicator>& mpi, lr_slot_workspace& ws,
                                            bool save_response, bool save_DeltaG);

/// Writes the per-mode datasets linear_response/mode{m} of the user modes from the kept partner responses (see the
/// definition)
void write_partner_modes(utils::mpi_context_t<mpi3::communicator>& mpi, nda::array<double, 1> const& q_vec,
                         std::vector<lr_partner_irrep_output_t> const& irrep_outputs, nda::array<long, 1> const& niter,
                         nda::array<ComplexType, 1> const& Delta_mu, lr_params const& settings, lr_partner_options const& options,
                         std::array<long, 4> const& shape);

}  // namespace methods

#endif
