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


#ifndef COQUI_LR_HESSIAN_HPP
#define COQUI_LR_HESSIAN_HPP

#include <algorithm>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>
#include <variant>

#include "nda/nda.hpp"
#include "utilities/mpi_context.h"
#include "utilities/element_partition.hpp"
#include "utilities/Timer.hpp"
#include "numerics/imag_axes_ft/IAFT.hpp"
#include "numerics/shared_array/nda.hpp"
#include "methods/SCF/lr_dyson.hpp"

namespace methods {

/**
 * The one-body sources of one perturbation mode: a static ΔH0 (a view of the caller's node-shared stack, or
 * std::nullopt) and/or a dynamic ΔH(iω) (none, a view, or a shared array filled before use). A mode may carry both. The caller builds one record per mode and
 * hands the same record to the mode's original lr_solve_one (ΔH0 argument, lr_params::DeltaH_wskij) and to
 * lr_hessian_t::evaluate, so the original and the improved solves use the same operands. Which of ΔH0 / ΔH is set must
 * be the same on every rank: evaluate gates collective traces (trace_matsubara) on it.
 */
struct lr_mode_source {
  opt_const_view_4D_t DeltaH0;  ///< static source (ns, n_resp, nb, nb) on the slots of the solve: the IBZ, or with response stars the representatives
  /// Dynamic source ΔH(iω) (nw, ns, nk, nb, nb): none, the caller's view, or a node-shared array shared by several modes,
  /// for which the hessian keeps this mode's ΔH(iω) (store_source) and fills it before each use (source_of_mode)
  std::variant<std::monostate, nda::array_const_view<ComplexType, 5>,
               math::shm::shared_array<nda::array_view<ComplexType, 5>>*> DeltaH;

  bool has_dynamic() const { return DeltaH.index() != 0; }
};

/// The number of mode records that carry a dynamic source ΔH(iω).
inline long count_dynamic_modes(std::span<const lr_mode_source> modes) {
  return std::count_if(modes.begin(), modes.end(), [](auto const& m) { return m.has_dynamic(); });
}

/**
 * Mode-pair matrices of one hessian evaluation. Every entry carries the k-weight
 * and spin factor already, so each is directly comparable with the Python
 * reference implementation.
 */
struct lr_hessian_result_t {
  /// Tr(ΔH0_λ, ΔDm_p) [+ Tr_ω(ΔH_λ, ΔG_p)], the plain estimator, (nmodes, nmodes)
  nda::array<ComplexType, 2> hessian_plain;
  /// static' + M' − M, the stationary one, (nmodes, n) with n = n_stationary_columns of evaluate
  nda::array<ComplexType, 2> hessian_sym;
  nda::array<ComplexType, 2> M;              ///< ⟨K ΔX_λ, ΔX_p⟩, (nmodes, n)
  nda::array<ComplexType, 2> M_prime;        ///< ⟨K ΔX_λ, ΔX'_p⟩, (nmodes, n)
  nda::array<ComplexType, 2> static_prime;   ///< Tr(ΔH0_λ, ΔDm'_p) [+ Tr_ω(ΔH_λ, ΔG'_p)], (nmodes, n)
  /// The three herm_* values are those of the leading n × n block (all modes when n = nmodes).
  double herm_plain = 0.0;   ///< ‖hessian_plain − hessian_plain†‖ / ‖hessian_plain‖
  double herm_sym = 0.0;     ///< ‖hessian_sym − hessian_sym†‖ / ‖hessian_sym‖
  double herm_M = 0.0;       ///< ‖M − M†‖ / ‖M‖  (self-adjointness of K, measured)
  /// Δμ of each of the n extra Dyson solves, as that solve recomputed it. Zero
  /// throughout unless the run is fix_density at q = Γ.
  nda::array<ComplexType, 1> Delta_mu_improved;
};

/// ‖A − A†‖_F / ‖A‖_F, 0 for an all-zero matrix.
double herm_dev(nda::array_const_view<ComplexType, 2> A);

/**
 * Writes the hessian datasets of run_lr over the modes `modes` (rows and columns) to the top-level `linear_response/`
 * group of `file` (an existing .mbpt.h5).
 *
 * Called on the global root only, by run_lr_calc (all modes of its call) and by run_phonon_calc with efield (modes
 * [3, 3 + 3 n_atom) of the hessian that run_lr_efield_calc returns). The datasets are written from views of `r`, and the
 * herm_dev values are measured on the written block. `hessian`, `hessian_call_index` (0..n-1, the index within the
 * written block) and `hessian_herm_dev` are always written; with `stationary` also hessian_sym, hessian_M,
 * hessian_M_prime, hessian_static_prime, Delta_mu_improved, hessian_sym_herm_dev and hessian_M_herm_dev, which needs
 * every column of `modes` stationary in `r` (checked). Without `stationary` the stationary datasets an earlier run
 * left in the file are deleted.
 */
void write_lr_hessian(std::string const& file, lr_hessian_result_t const& r, nda::range modes, bool stationary);

/**
 * @class lr_hessian_t
 * @brief Variationally-stationary (quadratic-error) estimator of the free-energy
 *        hessian.
 *
 * ## 1. The quantity
 *
 * The hessian of the free energy with respect to two perturbations λ, p is
 *
 *   H[λ,p] = Tr(ΔH0_λ, ΔDm_p) + Tr_ω(ΔH_λ, ΔG_p)
 *
 * where the second term is present only for a run with a dynamic one-body source ΔH(iω)
 * (has_dynamic_source); `hessian_plain` is exactly that. It is LINEAR in the error of ΔDm, so a
 * truncated LR solve pollutes it at first order.
 *
 * ## 2. What the LR solve returns, and what it does not satisfy
 *
 * One lr_solve_one gives `(ΔG, ΔDm, ΔF, ΔΣ)`, where with the hessian on ΔF/ΔΣ are
 * K evaluated at the returned ΔDm/ΔG. That set satisfies the kernel relation
 * exactly,
 *
 *   (ΔF, ΔΣ) = K(ΔDm, ΔG)                                        [holds]
 *
 * because lr_solve_one evaluates K once more at the returned ΔDm/ΔG. What it
 * does NOT satisfy is the Dyson equation,
 *
 *   (ΔDm, ΔG) = D[ΔH0 + ΔF + ΔΣ]                                 [fails by the
 *                                                                 truncation error]
 *
 * since the loop stopped on a tolerance rather than at the fixed point. The whole
 * construction below exists to be insensitive, to first order, to exactly that
 * failure.
 *
 * ## 3. The stationary form
 *
 * Write ΔX = (ΔDm, ΔG) and let `ΔX' = (ΔDm', ΔG')` be the Dyson-postprocessed
 * result: ONE more Dyson solve on the potential the returned solution implies,
 *
 *   ΔV = s + ΔF + ΔΣ,        ΔX' = D[ΔV],      s = ΔH0 [+ ΔH(iω)].
 *
 * Then
 *
 *   hessian_sym[λ,p] = static'[λ,p] + M'[λ,p] − M[λ,p]
 *   static'[λ,p] = Tr(ΔH0_λ, ΔDm'_p) + Tr_ω(ΔH_λ, ΔG'_p)  = ⟨s_λ, ΔX'_p⟩
 *   M [λ,p] = Tr(ΔF_λ, ΔDm_p ) + Tr_ω(ΔΣ_λ, ΔG_p )    = ⟨K ΔX_λ, ΔX_p⟩
 *   M'[λ,p] = Tr(ΔF_λ, ΔDm'_p) + Tr_ω(ΔΣ_λ, ΔG'_p)    = ⟨K ΔX_λ, ΔX'_p⟩
 *
 * is stationary about the exact solution, so its error is quadratic: with
 * static' + M' = ⟨ΔV, D ΔV⟩, the diagonal reads E(ΔX) = ⟨ΔV, D ΔV⟩ − ⟨K ΔX, ΔX⟩, and
 * for self-adjoint D and K, δE = 2 Re⟨K δX, D ΔV − ΔX⟩ = 0 at the fixed point ΔX = D ΔV.
 * The source s enters only through ΔV, so a dynamic ΔH(iω) changes `static'` (and
 * `plain`) and leaves M, M' and the form unchanged. The price is
 * the one extra Dyson solve per column p that is wanted stationary (the first
 * `n_stationary_columns` of `evaluate`); the form is entrywise in (λ, p), so the
 * other columns need no extra solve. At convergence ΔX' = ΔX and the correction
 * `M' − M + static' − plain` cancels identically, which is what
 * `evaluate` reports as ‖hessian_sym − hessian_plain‖.
 *
 * ## 4. The two traces, and why the dynamic one carries a conj and a −iω_n
 *
 * Start from the plain frequency trace, which has neither:
 *
 *   Tr[A B] = (1/β) Σ_n Σ_{ij} A_ij(iω_n) B_ji(iω_n).
 *
 * The operands here are RESPONSES at the perturbation wavevector q, and the
 * hessian pairs mode λ against mode p through the (−q) partner of λ. For a real
 * perturbation that partner is the dagger,
 *
 *   A^{−q}(τ) = [A^{q}(τ)]†,      hence   A^{−q}(iω_n) = [A^{q}(−iω_n)]†,
 *
 * the second form being the τ-dagger identity FT[A(τ)†](iω_n) = A(−iω_n)†.
 * Substituting that for the left operand turns the plain trace into
 *
 *   Tr[A^{−q} B^{q}] = (1/β) Σ_n Σ_{ij} conj(A_ji(−iω_n)) B_ji(iω_n),
 *
 * which is what the code evaluates. Two consequences worth naming, because both
 * look like bugs otherwise: the conj and the reflected frequency index come from
 * that substitution, not from an inner-product convention imposed by hand; and NO
 * orbital transpose survives, since summing conj(A_ji) B_ji over all (i,j) is the
 * elementwise Frobenius pairing. So, with `minus_w(n)` the index of −iω_n
 * of the fermionic grid:
 *
 *   Tr  (A,B) = spin · Σ_{s,k} w_k Σ_{ij} conj(A[s,k,i,j]) B[s,k,i,j]
 *   c(iω_n)   = Σ_{s,k,i,j} w_k conj(A[minus_w(n),s,k,i,j]) B[n,s,k,i,j]
 *   Tr_ω(A,B) = spin · (1/β) Σ_n c(iω_n) = −spin · c(τ = β⁻)
 *
 * The single minus sign belongs to the τ = β⁻ form, not to the (1/β) Σ_n one —
 * they are the same number, via (1/β) Σ_n A(iω_n) = −A(τ=β⁻), and `trace_matsubara`
 * evaluates the second by the first.
 *
 * No k → k+q map appears, and should not. At finite q every operand is stored at
 * index k with the SAME leg convention — lr_dyson builds ΔG = G_{k+q} · X · G_k at
 * index k, so ΔH0, ΔF, ΔΣ and ΔG all carry legs (k+q, k). Matching inner legs then
 * forces the pairing to be A^{−q}(k+q) against B^{q}(k), and A^{−q}(k+q) =
 * [A^{q}(k)]† — so both operands are read at the SAME stored index k and there is
 * no shift to apply.
 *
 * The k-sum itself is the driver's convention, not something this contraction
 * establishes: everything is carried on the slots of the solves (the IBZ, or with field
 * stars the representatives with the weight k_weight × star size), and w_k is the weight of k. At finite q the little group of q is smaller than
 * the full point group, so that reduction is the driver's assumption to justify
 * (compute_lr_Nelec makes the same one). Here it only fixes where the weights go:
 * into the right operand, once, at store time.
 *
 * This pairing is the one under which both the bubble P (ω-local) and the kernel
 * K (τ-local) are self-adjoint, which is the same property that makes the
 * estimator second order — hence `herm_M` below is a diagnostic of the estimator
 * and not merely of `M`.
 *
 * A static left operand is n-independent under `minus_w`, so its share of every
 * ⟨ΔΣ,·⟩ collapses onto `Tr` against ΔDm = −ΔG(β⁻). ΔF is therefore never fed
 * through the fermionic FT — a constant is not antiperiodic and has no fermionic
 * representation.
 *
 * ## 5. Distribution
 *
 * Everything is striped over the *global* communicator by a contiguous element
 * slice of the flattened (s,k,i,j) band array, the `utils::part_map` partition the
 * LR driver already uses. Reads are local (both ΔG and ΔΣ are node-replicated shm)
 * and the ω axis of each stored slab is whole, so the IAFT transforms stay
 * rank-local.
 *
 * The collectives are: one all_reduce per mode PAIR inside trace_matsubara (the
 * striped c(iω_n) has to be summed before the FT that closes the ω sum), the
 * reduction of the static accumulators of evaluate() (plain before the stationary loop, the other three at the
 * end), and the shm completions in rebuild_raw_kernel (see its COST NOTE — one per τ point, not one per column).
 * The per-pair reduction is the deliberate cost of `Tr_ω` being a function that
 * returns a number; it is one small collective per (λ, p) pair the loops visit, i.e.
 * n_dyn·nmodes (plain) + 2·n·nmodes (M, M', with Σ) + n·n_dyn (static'), plus one in
 * self_pairing (with Σ), with n the
 * stationary columns and n_dyn the modes carrying ΔH(iω), so a large mode batch pays
 * for it in latency rather than in bytes.
 *
 * ## 6. Hermiticity is measured, never assumed
 *
 * `M` and `hessian_sym` are computed in full, both triangles, and their
 * antihermitian parts are reported. `A^{−q} = [A^{q}]†` in §4 holds for a
 * perturbation with the real-potential TRS structure; a perturbation without it
 * (a random Hermitian test ΔH0, say) breaks the τ-evenness the ΔΠ→ΔW path relies
 * on, and `herm_M` is what detects that. Physical phonon perturbations have the
 * structure, so on those `herm_M` sits at the roundoff floor.
 *
 * ## 7. Storing, then evaluating
 *
 * No trace is taken while the caller's mode loop runs. `store_mode` only packs one
 * mode's five operands into the striped stores; every contraction happens after the
 * loop. It has to be that way round, because a mode's data does not survive the
 * next one: ΔF/ΔΣ and ΔDm/ΔG live in shm windows the next solve overwrites in
 * place. Storing is a copy-out, not a first half of the arithmetic.
 *
 * Evaluation is then all of `evaluate`: a double loop over (λ, p) that takes the plain
 * term from the stores, then one loop over the stationary columns p < n that solves ΔX'_p
 * and takes column p of M, static' and M' against every stored λ, followed by the
 * reduction and the combination.
 *
 * Why the static' and M' traces are inside the p loop rather than in a double loop after it:
 * only the PRIMED right operands force it. ΔDm'_p / ΔG'_p are dropped as soon as mode p
 * is done, so their traces have to be taken while they exist. Keeping them for every
 * mode instead would add a THIRD ω store beside `_Sw` and `_Gw` — +50% on the
 * largest allocation the feature makes. The unprimed M operands are in the stores and
 * could have been contracted at any later point; they ride along in the same loop.
 *
 * ## 8. Entry points
 *
 * The constructor sizes the stores, `store_mode` copies one mode out of the caller's
 * mode loop, `evaluate` computes everything, and `print_timers` reports. A caller
 * whose modes share one array for ΔH(iω) also uses `store_source` / `source_of_mode`.
 * Everything else is private vocabulary — packing, the two traces, the shm rebuild.
 */
class lr_hessian_t {
public:
  using mpi_context_t = utils::mpi_context_t<mpi3::communicator>;
  template<nda::Array Array_base_t>
  using sArray_t = math::shm::shared_array<Array_base_t>;
  using Array_view_4D_t = nda::array_view<ComplexType, 4>;
  using Array_view_5D_t = nda::array_view<ComplexType, 5>;
  using Array_view_6D_t = nda::array_view<ComplexType, 6>;

  /**
   * @param mpi         - [INPUT] MPI context; the stores are striped over mpi->comm
   * @param FT          - [INPUT] IAFT of the run (kept by reference, must outlive this)
   * @param k_weight    - [INPUT] w_k over the IBZ, summing to 1
   * @param spin_factor - [INPUT] 2 for a spin-unpolarized scalar run, 1 otherwise
   * @param nmodes      - [INPUT] perturbations solved in this batch
   * @param has_sigma   - [INPUT] the kernel carries a dynamic ΔΣ, so `Tr_ω` is live
   * @param ns, nk_resp, nbnd - [INPUT] band-array dimensions; nk_resp is the number of slots of the solves (the IBZ,
   *                      or with response stars the star representatives)
   * @param has_dynamic_source  - [INPUT] some solve carries a dynamic one-body source ΔH(iω): the left
   *                      operand of the plain and static' terms gains Tr_ω(ΔH_λ, ΔG_p) and
   *                      Tr_ω(ΔH_λ, ΔG'_p), the ΔH(iω) store is kept (it is used only by the contraction;
   *                      the extra solve takes ΔH(iω) from the mode's lr_mode_source), and ΔG(iω) is stored for
   *                      every kernel, Σ-free ones included.
   * @param plain_only  - [INPUT] set by run_lr(hessian="plain"): compute `hessian_plain`
   *                      only, for a run whose ΔF/ΔΣ are not K of the returned ΔDm/ΔG
   *                      (an order-n run, max_iter = n at tol = 0). It reads ΔH0 and ΔDm,
   *                      so no ΔF/ΔΣ is stored, ΔG and ΔH(iω) only with a
   *                      dynamic source, and `evaluate` runs no extra Dyson solve; the other matrices of
   *                      the result stay empty. `has_sigma` is then irrelevant.
   */
  lr_hessian_t(std::shared_ptr<mpi_context_t> mpi,
                        imag_axes_ft::IAFT const& FT,
                        nda::array<double, 1> const& k_weight,
                        double spin_factor, long nmodes, bool has_sigma,
                        long ns, long nk_resp, long nbnd, bool plain_only = false,
                        bool has_dynamic_source = false);

  lr_hessian_t(lr_hessian_t const&) = delete;
  lr_hessian_t& operator=(lr_hessian_t const&) = delete;

  /**
   * @brief Store mode `p`: transform the dynamic operands to ω once and
   *        stripe-store them, together with the statics.
   *
   * A copy-out, not a stage of the arithmetic: no trace is taken here. It runs in
   * the caller's mode loop because that is the only place mode p's operands exist —
   * ΔF/ΔΣ and ΔDm/ΔG live in shm windows that the next mode's solve overwrites.
   *
   * @param p          - [INPUT] mode index in [0, nmodes)
   * @param sDeltaDm   - [INPUT] ΔDm_p
   * @param sDeltaF    - [INPUT] raw ΔF_p
   * @param sDeltaSigma- [INPUT] raw ΔΣ_p, null for a Σ-free kernel
   * @param sDeltaG    - [INPUT] ΔG_p, null for a Σ-free kernel without a source (never read then)
   */
  void store_mode(long p,
                  sArray_t<Array_view_4D_t> const& sDeltaDm,
                  sArray_t<Array_view_4D_t> const& sDeltaF,
                  sArray_t<Array_view_5D_t> const* sDeltaSigma,
                  sArray_t<Array_view_5D_t> const* sDeltaG);

  /**
   * @brief Keep mode `p`'s dynamic source ΔH_p(iω) as this rank's slice of its elements, so that the caller needs the
   *        node-shared array only for the mode in use.
   *
   * Called by run_lr_efield_calc for each field direction before its solves; evaluate reads the slice as the left
   * operand of mode p. Needs a hessian built with a dynamic source.
   *
   * @param p            - [INPUT] mode index in [0, nmodes)
   * @param DeltaH_wskij - [INPUT] node-shared ΔH_p(iω) (nw, ns, nk, nb, nb), complete on every node
   */
  void store_source(long p, nda::array_const_view<ComplexType, 5> DeltaH_wskij);

  /**
   * @brief The ΔH(iω) mode `p` is to be solved with: the caller's view, or the node-shared array of a gathered source
   *        filled with the ΔH_p(iω) kept by store_source.
   *
   * Called by run_lr_efield_calc before the solve of mode p and by evaluate before the extra Dyson solve of column p.
   * Collective on mpi->comm for a gathered source, whose array must have no reader during the call.
   *
   * @param p    - [INPUT] mode index in [0, nmodes); a gathered source must have been stored
   * @param mode - [IN/OUT] mode p's record; the node-shared array of a gathered source is overwritten on every node
   * @return the view of ΔH_p(iω) (nw, ns, nk, nb, nb), std::nullopt for a mode without a dynamic source
   */
  opt_const_view_5D_t source_of_mode(long p, lr_mode_source const& mode);

  /**
   * @brief Evaluate the hessian: the plain estimator for every mode pair, and the stationary one for the first
   *        `n_stationary_columns` columns (for each, the extra Dyson equation is solved and contracted against
   *        every other mode).
   *
   * The only entry point that computes anything; after the contractions it reduces, applies the prefactors, forms
   * hessian_sym and measures the diagnostics. A stationary column p takes mode p's ΔH0 and ΔH(iω) views from the
   * caller, puts mode p's stored raw ΔF/ΔΣ back into shm and solves ΔX'_p = D[ΔH0_p + ΔF_p + ΔΣ_p].
   *
   * Only the first n = `n_stationary_columns` columns p get the extra Dyson solve and the
   * primed and unprimed-M contractions (the stationary form is entrywise, so a column needs
   * nothing from another one); the columns p >= n get the plain contraction only.
   * hessian_plain is (nmodes, nmodes); hessian_sym, M, M_prime, static_prime are (nmodes, n);
   * herm_plain, herm_sym and herm_M, and ‖H_sym − H_plain‖/‖H_plain‖, are those of the leading
   * n × n block.
   *
   * Every mode must already be stored: λ runs over all of them, so nothing can be
   * contracted until store_mode has seen the last one.
   *
   * `dyson` must be the SAME solver the original solves used — the same operator
   * with the same cached setup — and `fix_density` the flag they were given, so
   * each extra solve recomputes Δμ from its own ΔV and applies the same constrained
   * (still self-adjoint) bubble.
   *
   * The shm arrays are the caller's own mode-loop buffers, free scratch once the
   * last checkpoint dump has run: ΔF/ΔΣ are overwritten with the rebuilt raw
   * values, ΔDm/ΔG with the extra solve's output, and none of it is persisted.
   *
   * The ΔH0 and ΔH(iω) left operands are packed from the per-mode views here; a ΔH(iω) kept by store_source is taken
   * from that store, and gathered into the mode's shared array before the mode's extra solve.
   *
   * Collective on mpi->comm; single-shot (the accumulators are reduced in place),
   * and every rank returns the same matrices.
   *
   * @param dyson      - [IN/OUT] the run's LR Dyson solver
   * @param sDeltaDm   - [OUT] scratch for ΔDm'_p
   * @param sDeltaF    - [OUT] scratch for the rebuilt raw ΔF_p
   * @param sDeltaSigma- [OUT] scratch for the rebuilt raw ΔΣ_p; null if Σ-free
   * @param sDeltaG    - [OUT] scratch for ΔG'_p; null if Σ-free and no source
   * @param modes      - [INPUT] size nmodes; mode m's source record (lr_mode_source): its ΔH0 view (std::nullopt:
   *                     absent) and its ΔH(iω) (none, a view, or a shared array filled before use). ΔH0 is handed to the extra
   *                     solve of mode m and packed as the left operand of mode m; ΔH(iω) likewise (a mode
   *                     without it skips its Tr_ω(ΔH_m, ·) terms and its extra solve takes none). The hessian
   *                     was built with a dynamic source iff at least one record has a ΔH(iω); the presence
   *                     pattern must be the same on every rank (trace_matsubara is collective). A batch mixing
   *                     static-source modes (ΔH0 only) with dynamic-source modes (ΔH(iω) only), as run_lr_efield's
   *                     extra and field modes, needs no zero-padded stack.
   * @param fix_density- [INPUT] the flag the original solves used
   * @param n_stationary_columns - [INPUT] number n of leading columns with the stationary terms, in
   *                     (0, nmodes]; the same on every rank. Ignored by a plain-only hessian.
   */
  lr_hessian_result_t evaluate(
      lr_dyson& dyson,
      sArray_t<Array_view_4D_t>& sDeltaDm,
      sArray_t<Array_view_4D_t>& sDeltaF,
      sArray_t<Array_view_5D_t>* sDeltaSigma,
      sArray_t<Array_view_5D_t>* sDeltaG,
      std::span<const lr_mode_source> modes,
      bool fix_density,
      long n_stationary_columns);

  /// Report (verbosity 2) the whole hessian timing table: the stores, the shm
  /// rebuild, the extra Dyson, the pair contractions and the Matsubara tail.
  void print_timers();

private:
  /**
   * @brief Put the stored raw ΔF_p / ΔΣ_p back into shm, so the extra Dyson solve can be handed
   *        ΔV = ΔH0 + ΔF + ΔΣ.
   *
   * ΔΣ(τ) is rebuilt by a rank-local `w_to_tau` of this rank's ω slab followed by
   * one completion collective per τ point; the τ axis is never split, which is why
   * the partition runs over the (s,k,i,j) elements only.
   *
   * COST NOTE. That is `nt` internode allgathervs per stationary column (~100 at production)
   * (each node rank moving its own slices for nodes of equal size, the node root the node's run for unequal nodes),
   * where a single ΔΣ-wide completion was budgeted.
   * The total bytes are the same and it is a no-op on one node
   * (`complete_node_slices` returns immediately for n_nodes <= 1), so nothing below
   * np ~ 100 on a single node measures it at all: read `LR_HESS_REBUILD` from a
   * genuine multi-node run before quoting an overhead for this feature. A single
   * collective would need the store transposed to (element, τ), which would in turn
   * split the ω axis the IAFT transforms need whole.
   */
  void rebuild_raw_kernel(long p,
                          sArray_t<Array_view_4D_t>& sDeltaF_out,
                          sArray_t<Array_view_5D_t>* sDeltaSigma_out);

  /**
   * @brief Write this rank's element slice of every row of `rows` into the node-shared array `sOut` (nrows rows of
   *        _nF elements) and complete every node's copy.
   *
   * Called by rebuild_raw_kernel (ΔΣ(τ)) and source_of_mode (ΔH(iω)). Collective on mpi->comm; `sOut` must have no
   * reader during the call.
   *
   * @param rows - [INPUT] (nrows, _nloc), this rank's slice of each row
   * @param sOut - [OUTPUT] overwritten on every node
   */
  void complete_rows_in_shm(nda::array<ComplexType, 2> const& rows, sArray_t<Array_view_5D_t>& sOut) const;

  /// Σ_e w_e conj(a_e) b_e over this rank's elements, `b` already weighted.
  ComplexType trace_static_local(nda::array<ComplexType, 1> const& a,
                         nda::array<ComplexType, 1> const& b) const;

  /**
   * @brief Tr_ω(A,B), whole: the ω sum included, so this returns the number the
   *        equation asks for rather than a per-ω accumulator to be finished later.
   *
   *   c(iω_n) = Σ_e conj(A[minus_w(n), e]) B[n, e]        (w_k already folded into B)
   *   Tr_ω(A,B) = (1/β) Σ_n c(iω_n) = −c(τ = β⁻)
   *
   * COLLECTIVE on mpi->comm, unlike trace_static_local — c is striped, so it has to
   * be reduced before the FT, and doing the FT here means the reduction happens per
   * mode PAIR. That is one all_reduce of nw elements per pair the loops visit (see §5) rather than one
   * for all pairs: far fewer bytes, but latency in proportion to the batch, so a large
   * mode batch pays for the clean signature in collective count. The FT itself is
   * nothing either way.
   */
  ComplexType trace_matsubara(nda::array<ComplexType, 2> const& Aw,
                              nda::array<ComplexType, 2> const& Bw) const;

  /// Reduce a striped c(iω_n) and return (1/β) Σ_n c(iω_n) = −c(τ = β⁻)
  /// (imag_axes_ft::matsubara_sum, |ω|-weighted, after the reduction).
  /// Collective; shared by trace_matsubara and self_pairing, which build their
  /// c(iω_n) differently but finish it identically. `c` is consumed.
  ComplexType matsubara_sum(nda::array<ComplexType, 2>& c) const;

  /// Pack this rank's element slice of a node-replicated (nt,ns,nk,nb,nb) array
  /// into `(nt, nloc)` and transform it to `(nw, nloc)`. `weighted` folds in w_k,
  /// which every RIGHT operand carries and no left operand does.
  void pack_to_omega(sArray_t<Array_view_5D_t> const& src,
                     nda::array<ComplexType, 2>& dst_w, bool weighted) const;

  /// Pack this rank's element slice of a node-replicated (nw,ns,nk,nb,nb) array into `(nw, nloc)`,
  /// as it is. Used by evaluate for the source ΔH_λ(iω), the left operand of Tr_ω(ΔH_λ, ΔG_p) for every λ
  /// in evaluate's p loop. pack_to_omega does the same for
  /// τ-grid operands (ΔΣ, ΔG) plus the τ → ω transform; ΔH(iω) is already on the ω grid.
  nda::array<ComplexType, 2> pack_omega(nda::array_const_view<ComplexType, 5> const& src) const;

  /// Pack this rank's element slice of a node-replicated (ns,nk,nb,nb) array.
  nda::array<ComplexType, 1> pack_static(nda::array_const_view<ComplexType, 4> const& src,
                                         bool weighted) const;

  /// ⟨A,A⟩ on the stored ΔΣ of mode 0: real and positive by construction, so its
  /// sign is what a wrong pairing breaks. Collective; a pure diagnostic, kept out
  /// of the assembly so that reads as the equation.
  ComplexType self_pairing() const;

  std::shared_ptr<mpi_context_t> _mpi;
  imag_axes_ft::IAFT const* _FT;
  double _spin_factor;
  long _nmodes;
  bool _plain_only;
  bool _has_sigma;
  bool _has_dynamic_source;   ///< the solves carry a dynamic source ΔH(iω)
  bool _has_Gw;       ///< ΔG(iω) is stored and re-formed per mode: a Σ or a source reads it
  long _nt, _nw, _nk, _nbnd, _nF;
  long _i0 = 0, _i1 = 0, _nloc = 0;

  utils::part_map _pmap;
  /// iω_n → −iω_n permutation of the fermionic grid.
  nda::array<long, 1> _minus_w;
  /// w_k of each of this rank's elements, and the same as a complex multiplier.
  nda::array<ComplexType, 1> _wloc;

  /// Per-mode stores, striped: ω slabs of the *left* (unweighted) and *right*
  /// (w_k-weighted) dynamic operands, and the statics. Folding w_k into the right
  /// operand at store time turns every pair contraction into one flat dotc.
  std::vector<nda::array<ComplexType, 2>> _Sw;    ///< ΔΣ_λ(iω), unweighted
  std::vector<nda::array<ComplexType, 2>> _Gw;    ///< ΔG_p(iω), weighted
  std::vector<nda::array<ComplexType, 2>> _Hw;    ///< ΔH_λ(iω), unweighted (source only)
  std::vector<nda::array<ComplexType, 1>> _dH0;   ///< ΔH0_λ, unweighted
  std::vector<nda::array<ComplexType, 1>> _dF;    ///< ΔF_λ, unweighted
  std::vector<nda::array<ComplexType, 1>> _dDm;  ///< ΔDm_p, weighted

  // Mode-pair accumulators. Each term of the functional is Tr(static) +
  // Tr_ω(dynamic), and the two halves are held apart for one reason: they differ in
  // whether they are already reduced.
  //
  //   *_stat  are RANK-LOCAL partials (trace_static_local), summed over comm once
  //           at the end of evaluate().
  //   *_dyn   are COMPLETE (trace_matsubara reduces internally) and must NOT be
  //           reduced again — doing so would multiply them by the rank count.
  //
  //   H_plain = plain_stat + plain_dyn
  //   H_sym   = static'_stat + static'_dyn + M' − M
  //
  nda::array<ComplexType, 2> _plain_stat;         ///< Tr(ΔH0_λ, ΔDm_p)
  nda::array<ComplexType, 2> _plain_dyn;          ///< Tr_ω(ΔH_λ, ΔG_p)   (source only)
  nda::array<ComplexType, 2> _static_prime_stat;  ///< Tr(ΔH0_λ, ΔDm'_p)
  nda::array<ComplexType, 2> _static_prime_dyn;   ///< Tr_ω(ΔH_λ, ΔG'_p)  (source only)
  nda::array<ComplexType, 2> _M_stat;             ///< Tr(ΔF_λ, ΔDm_p)
  nda::array<ComplexType, 2> _M_dyn;              ///< Tr_ω(ΔΣ_λ, ΔG_p)
  nda::array<ComplexType, 2> _Mp_stat;            ///< Tr(ΔF_λ, ΔDm'_p)
  nda::array<ComplexType, 2> _Mp_dyn;             ///< Tr_ω(ΔΣ_λ, ΔG'_p)
  utils::TimerManager _Timer;
};

} // namespace methods

#endif // COQUI_LR_HESSIAN_HPP
