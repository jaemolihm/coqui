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


#ifndef COQUI_LR_DYSON_HPP
#define COQUI_LR_DYSON_HPP

#include <optional>

#include "utilities/Timer.hpp"
#include "IO/app_loggers.h"

#include "utilities/mpi_context.h"
#include "mean_field/MF.hpp"
#include "numerics/imag_axes_ft/IAFT.hpp"
#include "methods/SCF/simple_dyson.h"
#include "methods/ERI/lr_field_stars.hpp"
#include "utilities/lr_utils.hpp"
#include "utilities/proc_grid_partition.hpp"

namespace methods {
struct lr_field_stars;

/**
 * @brief Processor grid and block size for the ω-side band-basis LR Dyson arrays
 *        (ΔG(iω), and ΔΣ(iω) when GW is active).
 *
 * ΔG = G_{k+q}·X·G_k is evaluated as two local gemms on complete nbnd x nbnd
 * matrices, so a rank cannot work from a partial band block: X is assembled from
 * ΔH0, ΔF, S (+ ΔV_QPGW, ΔΣ) and every one of those has to be whole. The band
 * axes are therefore left undivided whenever possible — ranks that the (ω, k)
 * pools cannot absorb go onto the ω axis, which only needs nw >= nwpools (the
 * split may be uneven; chunk_range handles that).
 *
 * Splitting the band axes is the last resort, taken only when no (ω, k) pool pair
 * covers all the ranks. It costs every rank the full nbnd^3 product per (ω, s, k)
 * of which it keeps one block, and it leaves ΔΣ unusable, so LR-GW rejects it.
 *
 * Greedy ω-then-k pool filling can leave a remainder that neither axis can absorb
 * and spill it onto the bands. Only in that case do we search the factorisations
 * nwpools*nkpools == nproc with nwpools <= nw and nkpools <= nkpts_ibz and take the
 * best.
 *
 * Cost model for the search: a rank owns ceil(nw/nwpools) x ceil(nkpts_ibz/nkpools)
 * of the (ω, k) plane and the Dyson loop is one nbnd^3 pair of gemms per element, so
 * that product is the max per-rank work. The ΔΣ tau->omega transform scales with the
 * same product and reads its input from shared memory, so it does not favour either
 * axis; the metric alone therefore leaves ties (nw=40, nkpts_ibz=64, nproc=960 admits
 * both (15, 64) and (40, 24) at max work 3).
 *
 * Ties go to more k pools. The ΔG(iω) redistribute that follows the Dyson loop targets
 * a grid whose k pools are maximised first, so a source grid that splits k the same way
 * keeps that all-to-all inside one k column; the ω-heavy alternative fans every rank
 * out across all of them for no gain elsewhere.
 *
 * If no factorisation exists either (nproc has a factor exceeding both axes) the
 * band split stands and LR-GW rejects it downstream with a diagnostic.
 *
 * Kept in one place because lr_driver's distribution report has to agree with
 * what solve_lr_dyson_impl actually allocates.
 *
 * @return {pgrid, bsize} over the (w, s, k, i, j) axes.
 */
inline std::pair<std::array<long, 5>, std::array<long, 5>>
lr_dyson_omega_pgrid(long nproc, long nw, long nkpts_ibz, long nbnd) {
  long np = nproc;
  long nwpools = utils::find_proc_grid_max_npools(np, nw, 0.4);
  np /= nwpools;
  long nkpools = utils::find_proc_grid_max_npools(np, nkpts_ibz, 0.4);
  np /= nkpools;

  long np_i = 1, np_j = 1;
  if (np > 1) {
    if (nwpools * np <= nw) {
      nwpools *= np;
    } else {
      np_i = utils::find_proc_grid_min_diff(np, 1, 1);
      np_j = np / np_i;
    }
  }

  if (np_i * np_j > 1) {
    auto ceil_div = [](long a, long b) { return (a + b - 1) / b; };
    long best_w = 0, best_k = 0, best_work = 0;
    for (long a = 1; a <= std::min(nproc, nw); ++a) {
      if (nproc % a != 0) continue;
      long b = nproc / a;
      if (b > nkpts_ibz) continue;
      long work = ceil_div(nw, a) * ceil_div(nkpts_ibz, b);
      // strict <, ascending a: ties keep the smallest nwpools, i.e. the most k pools
      if (best_w == 0 or work < best_work) {
        best_work = work;
        best_w = a;
        best_k = b;
      }
    }
    if (best_w > 0) {
      nwpools = best_w;
      nkpools = best_k;
      np_i = np_j = 1;
    }
  }

  long ibsize = std::min({1024L, nbnd / np_i, nbnd / np_j});
  if (ibsize < 1) ibsize = 1;
  return {{nwpools, 1, nkpools, np_i, np_j}, {1, 1, 1, ibsize, ibsize}};
}

/**
 * Processor grid of the τ-side LR Dyson arrays (ΔG(τ) and its redistribute target)
 * over the (t, s, k, i, j) axes: k pools, then the bands. Shared with lr_driver's
 * distribution report.
 */
inline std::array<long, 5> lr_dyson_tau_pgrid(long nproc, long nkpts_ibz) {
  long nkpools = utils::find_proc_grid_max_npools(nproc, nkpts_ibz, 0.2);
  long np = nproc / nkpools;
  long np_i = utils::find_proc_grid_min_diff(np, 1, 1);
  return {1, 1, nkpools, np_i, np / np_i};
}

/**
 * @class lr_dyson
 * @brief Handler for solving the linear response Dyson equation
 *
 * This class is responsible for solving the linearized Dyson equation:
 *
 *   ΔG(k,iω) = G(k+q,iω) · [ΔH0(k) + ΔF(k) + ΔΣ(k,iω) - Δμ·S(k+q,k)] · G(k,iω)
 *
 * where:
 *   - ΔG(k) represents the (k+q, k) block of the perturbed Green's function
 *   - G(k+q) and G(k) are the unperturbed Green's functions
 *   - ΔH0(k) is the perturbation of the non-interacting Hamiltonian
 *   - ΔF(k), ΔΣ(k) are the linearized Fock and self-energy contributions
 *   - Δμ is the chemical potential shift (for particle conservation at q=0)
 *
 * Note: The ordering follows bra-ket convention: ΔG(k) = ⟨ψ_{k+q}|ΔG|ψ_k⟩
 */
class lr_dyson {
public:
  using mpi_context_t = utils::mpi_context_t<mpi3::communicator>;
  template<nda::Array Array_base_t>
  using sArray_t = math::shm::shared_array<Array_base_t>;
  using Array_view_4D_t = nda::array_view<ComplexType, 4>;
  using Array_view_5D_t = nda::array_view<ComplexType, 5>;
  using dArray_5D_t = memory::darray_t<nda::array<ComplexType, 5>, mpi3::communicator>;

  /**
   * @brief Constructor from existing simple_dyson
   *
   * @param dyson     - [INPUT] Simple Dyson solver (provides MF, FT, H0, S)
   * @param q_vec     - [INPUT] Perturbation wavevector in crystal coordinates (3,)
   */
  lr_dyson(simple_dyson& dyson, nda::array<double, 1> const& q_vec);

  lr_dyson(lr_dyson const&) = delete;
  lr_dyson(lr_dyson &&) = default;
  lr_dyson & operator=(const lr_dyson &) = delete;
  lr_dyson & operator=(lr_dyson &&) = delete;

  ~lr_dyson() {}

  void set_field_stars(lr_field_stars const* stars, bool vector, bool tr_odd) {
    _tr_odd = tr_odd;
    _stars = stars;
    _vector = vector;
  }

  /**
   * @brief Set the unperturbed G(iω) the LR Dyson equation linearizes about, and build what depends on it
   *
   * Must be called before solve_lr_dyson; lr_driver::lr_setup calls it once. It is the only place where the G(iω)
   * of this lr_dyson and its Δμ response (dG/dμ(τ), dDm/dμ, dN/dμ: functions of G(iω) and S alone) change: every call
   * drops the response of the previous G(iω) and, with `with_dmu_response`, rebuilds it from this one. The caller
   * retains ownership and keeps the array unchanged until the last solve_lr_dyson.
   *
   * @param G_wskij           - [INPUT] Pointer to the exact shared G(iω) (nw, ns, nk, nb, nb): the Dyson G(iω) kept by
   *                            simple_dyson::solve_dyson, or the analytic MO G(iω) of update_G_omega, not tau_to_w(G(τ))
   * @param with_dmu_response - [INPUT] build the Δμ response (fix_density at q = 0 only; aborts for q ≠ 0)
   */
  void set_cached_G_omega(const sArray_t<Array_view_5D_t>* G_wskij, bool with_dmu_response,
                          const ibz_G_map_t* ibz_map = nullptr) {
    _cached_G_wskij = G_wskij;
    _ibz_G_map = ibz_map;
    if (G_wskij) {
      const long expected_nk = _ibz_G_map ? _ibz_G_map->nk_ibz : _nkpts_ibz;
      utils::check(G_wskij->shape()[2] == expected_nk,
                   "lr_dyson::set_cached_G_omega: G_wskij nk={} != expected {}",
                   G_wskij->shape()[2], expected_nk);
    }
    // Drop the Δμ response of the previous G(iω)
    _dN_dmu_cached = false;
    _cached_dN_dmu = 0.0;
    _dG_dmu_tskij.reset();
    _sdDm_dmu_skij.reset();
    if (with_dmu_response) build_dmu_response();
  }

  /**
   * @brief Solve full LR Dyson equation
   *
   * Computes: ΔG(k,iω) = G(k+q,iω) · [ΔH0(k) + ΔF(k) + ΔΣ(k,iω) - Δμ·S(k+q,k)] · G(k,iω)
   *
   * Requires: set_cached_G_omega() must have been called first.
   * For fix_density mode at q=0: build_dmu_response() must have been called first.
   *
   * Δμ is not an input: the perturbation is solved at fixed μ (Δμ = 0) unless
   * fix_density=true, in which case Δμ is computed here to enforce ΔN=0
   * (particle conservation) and returned.
   *
   * For q≠0, fix_density is ignored (Δμ contribution vanishes).
   *
   * ΔG(τ) itself is left distributed: the solve retains it until the caller
   * replicates it into shared memory with materialize_DeltaG_tau(), at most
   * once. ΔDm, which most callers actually want, is produced here as usual.
   *
   * @param sDeltaDm_skij     - [OUTPUT] LR density matrix (ns, nk, nb, nb)
   * @param DeltaH0_skij      - [INPUT] Perturbation (ns, nk, nb, nb), a view of node-replicated data; std::nullopt: ΔH0 = 0
   * @param sDeltaF_skij      - [INPUT] LR Fock matrix (ns, nk, nb, nb)
   * @param sDeltaSigma_tskij - [INPUT] LR self-energy (nt, ns, nk, nb, nb), nullptr if not used
   * @param fix_density       - [INPUT] If true, compute Δμ to enforce ΔN=0
   * @param sDeltaVcorr_skij  - [INPUT] static ΔV_QPGW (ns, nk, nb, nb), nullptr if not used.
   *   Added to the frequency-independent one-body term of the RHS (LR-qpGW mode).
   * @param DeltaH_wskij      - [INPUT] dynamic one-body source ΔH(iω) (nw_f, ns, nk, nb, nb), std::nullopt if not used.
   *   View of node-replicated data, read with global (iω, s, k) indices; added to X at every iω like ΔΣ(iω).
   * @return The Δμ used: computed if fix_density=true at q=Γ (complex for a non-Hermitian source), zero otherwise
   */
  template<typename DeltaDm_t, typename DeltaF_t, typename DeltaSigma_t>
  ComplexType solve_lr_dyson(
      DeltaDm_t& sDeltaDm_skij,
      opt_const_view_4D_t DeltaH0_skij,
      const DeltaF_t& sDeltaF_skij,
      const DeltaSigma_t* sDeltaSigma_tskij = nullptr,
      bool fix_density = false,
      const DeltaF_t* sDeltaVcorr_skij = nullptr,
      opt_const_view_5D_t DeltaH_wskij = std::nullopt);

  /**
   * @brief Gather the distributed _dDeltaG_tau_buffer left by the last solve
   *        into the shared-memory array sDeltaG_tskij.
   *
   * Call this before using sDeltaG_tskij for anything — the GW self-energy
   * evaluators, the checkpoint dump. Until it runs, the solve's ΔG(τ) exists
   * only as the distributed buffer and sDeltaG_tskij still holds whatever was
   * there before.
   *
   * The gather is the single most expensive step of the LR Dyson solve (a
   * node-replicating internode all_reduce of the whole nt·ns·nk·nb² array), so
   * the solve does not do it: a Σ-free run that never writes ΔG(τ) skips it
   * entirely, and its buffer is dropped by the next solve.
   *
   * At most once per solve: the gather consumes the buffer, and a second call
   * throws rather than leave its array with a stale ΔG(τ). The call sites are
   * therefore responsible for calling it once.
   *
   * Collective: every rank must call it, or none. In lr_driver every call site
   * depends only on kernel flags and loop state that agree on every rank.
   */
  void materialize_DeltaG_tau(sArray_t<Array_view_5D_t>& sDeltaG_tskij);

  /**
   * @brief ΔDm(Δμ) for a static RHS X = ΔH0 + ΔF, without forming ΔG(τ).
   *
   * ΔDm = −ΔG(τ=β⁻), and ΔG(τ) = Ttw·ΔG(iω), so
   *
   *   ΔDm(k) = Σ_ω c_ω · G_{k+q}(iω) · X(k) · G_k(iω),   c_ω = −Σ_τ T_β(τ)·Ttw(τ,ω),
   *
   * with X = ΔH0 + ΔF. c_ω folds into the alpha of the per-(ω,k) gemm pair and
   * the pair accumulates, so the pass does the same flops as the Dyson loop and
   * skips ΔG(iω), its redistribute, the ω→τ transform and ΔG(τ). The result
   * agrees with solve_lr_dyson to round-off, not bitwise.
   *
   * `sDeltaDm_src`, when given, is a ΔDm(Δμ=0) contribution computed elsewhere
   * (e.g. solve_lr_dyson at fix_density=false with a frozen ΔΣ alone) and added
   * before the Δμ step. With fix_density at
   * q=Γ the Δμ closed form of solve_lr_dyson follows, shifting ΔDm alone.
   *
   * Leaves no ΔG(τ) behind: materialize_DeltaG_tau() after this throws.
   * The (block, ω) pairs of the (s, k) blocks are dealt out to the ranks in contiguous runs, computed from the
   * node-replicated G(iω); the partial sums of a block cut between ranks are added in rank order, and the nodes'
   * blocks are combined by one internode sum. Collective on comm.
   *
   * `DeltaH0_skij` (std::nullopt: ΔH0 = 0) and `DeltaH_wskij` are views of node-replicated data.
   * `DeltaH_wskij`, when given, is a dynamic source ΔH(iω): X(iω) = X + ΔH(iω) inside the ω loop
   * (without it c_ω folds into one X per (s, k), as above).
   *
   * @return the Δμ used, as solve_lr_dyson
   */
  ComplexType solve_lr_dyson_dm_only(sArray_t<Array_view_4D_t>& sDeltaDm_skij,
                                     opt_const_view_4D_t DeltaH0_skij,
                                     const sArray_t<Array_view_4D_t>& sDeltaF_skij,
                                     const sArray_t<Array_view_4D_t>* sDeltaDm_src,
                                     bool fix_density,
                                     opt_const_view_5D_t DeltaH_wskij = std::nullopt);

  /**
   * @brief Compute particle number change from LR density matrix (q=0 only)
   *
   * Computes: ΔN = Tr[S · ΔDm] = Σ_k w_k Tr[S(k) · ΔDm(k)]
   *
   * For q=0, ΔN should be zero at convergence when Δμ is adjusted properly.
   *
   * @throws std::runtime_error if q≠0 (ΔN is not well-defined for q≠0)
   * @param sDeltaDm_skij   - [INPUT] LR density matrix (ns, nk, nb, nb)
   * @return ΔN, the change in particle number (complex for a non-Hermitian ΔDm)
   */
  template<typename DeltaDm_t>
  ComplexType compute_lr_Nelec(const DeltaDm_t& sDeltaDm_skij);


  /// dN/dμ, the density of states at the Fermi level. Valid once
  /// set_cached_G_omega(..., with_dmu_response = true) has run; zero before that.
  double dN_dmu() const { return _cached_dN_dmu; }

  /// Print the LR Dyson timer block (header + total + subclocks) at log level `level`.
  inline void print_timers(int level = 2) {
    app_log(level, "\n  LR_DYSON timers");
    app_log(level, "  ----------------");
    app_log(level, "    LR Dyson eqn:                   {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_DYSON"), _Timer.number_of_calls("LR_DYSON"));
    print_subclocks(level, "    ");
    app_log(level, "");
  }

  /// Print only the component clocks, each line prefixed by `indent`.
  /// Embedded (with deeper indent) in lr_driver's final hierarchical report.
  ///
  /// "Gather ΔG(τ)" is the one line that is not a component of the LR Dyson
  /// total above it: the replication is demand-driven and runs wherever the
  /// first consumer sits (inside the Σ step, or after the SCF loop for the
  /// checkpoint), not inside the solve.
  inline void print_subclocks(int level, const std::string& indent) {
    app_log(level, "{0}  - Alloc (dist arrays):        {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_DYSON_ALLOC"), _Timer.number_of_calls("LR_DYSON_ALLOC"));
    app_log(level, "{0}  - ΔΣ(τ)->ΔΣ(iω):              {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_DYSON_TAU_TO_W"), _Timer.number_of_calls("LR_DYSON_TAU_TO_W"));
    app_log(level, "{0}  - LR Dyson loop:              {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_DYSON_LOOP"), _Timer.number_of_calls("LR_DYSON_LOOP"));
    app_log(level, "{0}  - Redistribute ΔG(iω):        {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_DYSON_REDIST"), _Timer.number_of_calls("LR_DYSON_REDIST"));
    app_log(level, "{0}  - ΔG(iω)->ΔG(τ):              {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_DYSON_G_W_TO_T"), _Timer.number_of_calls("LR_DYSON_G_W_TO_T"));
    app_log(level, "{0}  - Gather ΔG(τ):               {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_DYSON_GATHER"), _Timer.number_of_calls("LR_DYSON_GATHER"));
    app_log(level, "{0}      - set_zero:               {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("GATHER_SHM_ZERO"), _Timer.number_of_calls("GATHER_SHM_ZERO"));
    app_log(level, "{0}      - local assign:           {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("GATHER_SHM_ASSIGN"), _Timer.number_of_calls("GATHER_SHM_ASSIGN"));
    app_log(level, "{0}      - barrier before the exchange (skew):  {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("GATHER_SHM_SKEW"), _Timer.number_of_calls("GATHER_SHM_SKEW"));
    app_log(level, "{0}      - internode exchange:     {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("GATHER_SHM_INTERNODE"), _Timer.number_of_calls("GATHER_SHM_INTERNODE"));
    app_log(level, "{0}      - trailing barrier:       {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("GATHER_SHM_BARRIER"), _Timer.number_of_calls("GATHER_SHM_BARRIER"));
    print_gather_bandwidth(level, indent);
    app_log(level, "{0}  - Compute ΔDm (incl. gather): {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_DYSON_DM"), _Timer.number_of_calls("LR_DYSON_DM"));
    app_log(level, "{0}  - ΔDm-only pass:              {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_DYSON_DM_ONLY"), _Timer.number_of_calls("LR_DYSON_DM_ONLY"));
    app_log(level, "{0}  - Δμ shift (ΔG += Δμ·dG/dμ):   {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_DYSON_DELTAMU"), _Timer.number_of_calls("LR_DYSON_DELTAMU"));
    app_log(level, "{0}  - Compute ΔN:                 {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_DYSON_NELEC"), _Timer.number_of_calls("LR_DYSON_NELEC"));
    app_log(level, "{0}  - Misc (barrier/reset):       {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_DYSON_MISC"), _Timer.number_of_calls("LR_DYSON_MISC"));
  }

  /// Rate implied by the internode exchange of ΔG(τ) in gather_to_shm. For nodes of equal size
  /// it allgathers the tiles, so a node puts ~V(n-1)/n bytes on the wire for a V-byte
  /// array on n nodes (the all_reduce fallback, which zeroes first, puts twice that; the printout says which ran). That is what the rate below is
  /// computed from and what is comparable to the fabric's per-node bandwidth: if it already sits
  /// near line rate there is no headroom left in the exchange itself, and the remaining Gather
  /// cost is elsewhere.
  ///
  /// The second rate adds the trailing barrier. The exchange is split into
  /// per-rank allgathers issued in parallel by the ranks of a node, and they do
  /// not finish together, so that barrier is part of the transfer's critical path
  /// and the (exchange + barrier) rate is the honest end-to-end number; the exchange-
  /// only rate overstates the fabric.
  inline void print_gather_bandwidth(int level, const std::string& indent) {
    int ncalls = _Timer.number_of_calls("GATHER_SHM_INTERNODE");
    if (ncalls == 0 or _gather_bytes == 0) return;
    double t = _Timer.elapsed("GATHER_SHM_INTERNODE") / double(ncalls);
    double t_e2e = t + _Timer.elapsed("GATHER_SHM_BARRIER") / double(ncalls);
    double V_MB = double(_gather_bytes) / (1024.0 * 1024.0);
    long nnodes = _context->internode_comm.size();
    if (nnodes < 2 or t <= 0.0) {
      app_log(level, "{0}      [V = {1:.1f} MB/node, {2:.4f} sec/exchange, {3} node(s)]",
              indent, V_MB, t, nnodes);
      return;
    }
    // the tile allgather (no set_zero) sends (N-1)/N V per node, the all_reduce fallback twice that
    const bool allgather = _Timer.number_of_calls("GATHER_SHM_ZERO") == 0;
    double wire = (allgather ? 1.0 : 2.0) * double(_gather_bytes) * double(nnodes - 1) / double(nnodes);
    app_log(level, "{0}      [V = {1:.1f} MB/node, {2:.4f} sec/exchange, {3} nodes, {5} "
                   "-> {4:.2f} GB/s/node on the wire]",
            indent, V_MB, t, nnodes, wire / t / 1.0e9, allgather ? "tile allgather" : "all_reduce");
    if (t_e2e > 0.0)
      app_log(level, "{0}      [exchange + trailing barrier: {1:.4f} sec "
                     "-> {2:.2f} GB/s/node end to end]",
              indent, t_e2e, wire / t_e2e / 1.0e9);
  }

  // Accessors
  const nda::array<int, 1>& kpq_map() const { return _kpq_map; }
  const nda::array<double, 1>& q_vec() const { return _q_vec; }
  bool is_q_gamma() const { return _is_q_gamma; }

private:
  lr_field_stars const* _stars = nullptr;
  bool _vector = false, _tr_odd = false;
  long n_resp() const;
  /**
   * @brief Build the Δμ response of the LR solution from the cached G(iω) (q=0 only)
   *
   * Builds dG/dμ(τ), dDm/dμ and
   *   dN/dμ = Tr[S · (G·S·G)(τ=β⁻)] = Σ_k w_k Tr[S(k) · G(k)·S(k)·G(k)(τ=β⁻)],
   * the three pieces solve_lr_dyson needs in fix_density mode: Δμ = -ΔN_0/(dN/dμ),
   * and then the axpy that turns the Δμ=0 solution into the solution at Δμ. All
   * three depend only on the unperturbed G and S — not on ΔH0, ΔF or ΔΣ — so one
   * Dyson pass here serves the whole SCF loop.
   *
   * Called only by set_cached_G_omega(..., with_dmu_response = true), right after the G(iω) is set; the only place
   * that allocates the ~ΔG-sized dG/dμ(τ). lr_driver asks for it exactly when `fix_density && is_q_gamma()`, so no
   * other path pays for it.
   *
   * @throws std::runtime_error if q≠0
   */
  void build_dmu_response();

  // Internal implementation of the LR Dyson solve (single pass with given Δμ).
  // Uses _cached_G_wskij for G(iω); caller must ensure cache is populated.
  // ΔDm = -ΔG(τ=β⁻) is produced here rather than in a separate pass: it is a
  // contraction over τ alone, and the distributed τ array this builds leaves the
  // τ and spin axes undivided, so every rank can form its own (k, i, j) block
  // locally instead of re-reading the gathered replica.
  //
  // ΔΣ arrives already on the ω grid: the caller transforms it once per solve.
  //
  // Every solve runs exactly one pass, and its ΔG(τ) goes into
  // _dDeltaG_tau_buffer for materialize_DeltaG_tau() to replicate.
  template<typename DeltaDm_t, typename DeltaF_t>
  void solve_lr_dyson_impl(
      DeltaDm_t& sDeltaDm_skij,
      opt_const_view_4D_t DeltaH0_skij,
      const DeltaF_t& sDeltaF_skij,
      const dArray_5D_t* dDeltaSigma_wskij,
      double Delta_mu,
      const DeltaF_t* sDeltaVcorr_skij,
      opt_const_view_5D_t DeltaH_wskij);

  // Turn the Δμ=0 solution retained by the last pass into the solution at Δμ:
  // ΔG(τ) += Δμ·dG/dμ(τ) on the retained distributed array, ΔDm += Δμ·dDm/dμ on the
  // node-replicated one. Both are local adds; nothing is recomputed.
  void apply_dmu_shift_G(ComplexType Delta_mu);
  template<typename DeltaDm_t>
  void apply_dmu_shift_Dm(DeltaDm_t& sDeltaDm_skij, ComplexType Delta_mu);

  // Steps 2-3 of the fix_density solve for ΔDm, on the Δμ=0 ΔDm the pass left:
  // Δμ from the closed form, then the shift of ΔDm. Returns 0 and touches nothing
  // unless fix_density at q=Γ.
  template<typename DeltaDm_t>
  ComplexType apply_fix_density(DeltaDm_t& sDeltaDm_skij, bool fix_density);


  simple_dyson& _dyson;
  std::shared_ptr<mpi_context_t> _context;

  int _nts;
  int _nw;
  int _ns;
  int _nkpts;
  int _nkpts_ibz;
  int _nbnd;

  nda::array<double, 1> _q_vec;     // Perturbation wavevector (3,)
  nda::array<int, 1> _kpq_map;      // k → k+q index mapping (nkpts,)
  bool _is_q_gamma;                 // True if q is approximately zero

  // Cached G(iω) in shared memory — set via set_cached_G_omega().
  // Non-owning pointer; caller (run_lr_calc) owns the array.
  const sArray_t<Array_view_5D_t>* _cached_G_wskij = nullptr;
  const ibz_G_map_t* _ibz_G_map = nullptr;

  // ΔG(τ) of the last solve, still distributed, awaiting a consumer.
  // Empty once materialize_DeltaG_tau() has replicated it, and reset at the top
  // of every solve so a solve never inherits the previous one's array.
  std::optional<dArray_5D_t> _dDeltaG_tau_buffer;

  // Pack/unpack buffers of the ΔΣ(τ)->ΔΣ(iω) and ΔG(iω) redistributes, kept between solves (see redistribute_staging_t).
  math::nda::redistribute_staging_t<ComplexType> _redistribute_staging;

  // Private partial ΔDm blocks of the node's ranks in solve_lr_dyson_dm_only, 2 slots per node rank (the blocks cut by the
  // boundary of the rank's run of (block, ω) pairs)
  std::optional<math::shm::shared_array<nda::array_view<ComplexType, 3>>> _dm_only_parts;

  // Δμ response of the LR solution. Δμ enters the RHS only through the −Δμ·S
  // term, so ΔG is affine in it:
  //     ΔG(iω; Δμ) = ΔG(iω; 0) + Δμ·dG/dμ(iω),   dG/dμ = −G_{k+q}·S·G_k,
  // and w_to_tau / tau_to_beta / the gather are all linear, so the same relation
  // holds in τ and for ΔDm = −ΔG(β⁻), with dDm/dμ = −(dG/dμ)(β⁻).
  //
  // Both depend only on the reference G(iω) and S, so the fix_density solve
  // builds them once and then adds Δμ·dG/dμ instead of a second Dyson pass.
  // dG/dμ(τ) carries the same layout as the solve's own ΔG(τ) — it is produced by the
  // same kernel — and so is one ΔG-sized distributed array resident for the run.
  //
  // dN/dμ = Tr[S·dDm/dμ] belongs to the same cache: build_dmu_response() fills all
  // three in one pass and set_cached_G_omega() drops all three together, so
  // _dN_dmu_cached is the flag for the whole group, not for dN/dμ alone.
  bool _dN_dmu_cached = false;
  double _cached_dN_dmu = 0.0;
  std::optional<dArray_5D_t> _dG_dmu_tskij;
  std::optional<sArray_t<Array_view_4D_t>> _sdDm_dmu_skij;

  // c_ω = −Σ_τ T_β(τ)·Ttw(τ,ω), the ω weights of ΔDm in the ΔDm-only pass.
  nda::array<ComplexType, 1> _c_beta_w;

  // Bytes of ΔG(τ) replicated per node by the gather; used to report the achieved rate.
  size_t _gather_bytes = 0;

  utils::TimerManager _Timer;
};

/**
 * H(iω) = ΔH0 + ΔF + τ->ω ΔΣ(τ): the total one-body term the Dyson pass of an LR solve sees, on the iω grid.
 *
 * Called by run_lr_efield_calc after each solve whose ΔF and ΔΣ(τ) are those of the final Dyson pass: B of phase A1
 * (ΔH0 = S), v_α of phase X (ΔH0 = v0_α) and, without ΔH0 and without the source, Σ'' of phase X. The two
 * node-shared ΔF, ΔΣ(τ) are what lr_solve_one leaves in its output arrays; nothing else turns them into iω arrays.
 *
 * nk is the number of slots of the solve (the IBZ, or with field stars the star representatives): ΔH0, ΔF, ΔΣ(τ) and H(iω)
 * all have it.
 *
 * @param DeltaH0_skij     - [INPUT] view of node-replicated ΔH0 (ns, nk, nb, nb); std::nullopt: zero
 * @param sDeltaF_skij     - [INPUT] ΔF (ns, nk, nb, nb)
 * @param sDeltaSigma_tskij- [INPUT] ΔΣ(τ) (nt_f, ns, nk, nb, nb); nullptr for a Σ-free kernel
 * @param sH_wskij         - [OUTPUT] H(iω) (nw_f, ns, nk, nb, nb), overwritten
 *
 * Collective on the node communicator; every node fills its own copy.
 */
void lr_total_one_body_perturbation_w(utils::mpi_context_t<mpi3::communicator>& mpi, imag_axes_ft::IAFT const& FT,
                                      opt_const_view_4D_t DeltaH0_skij,
                                      sArray_t<Array_view_4D_t> const& sDeltaF_skij,
                                      sArray_t<Array_view_5D_t> const* sDeltaSigma_tskij,
                                      sArray_t<Array_view_5D_t>& sH_wskij);

} // namespace methods

#endif // COQUI_LR_DYSON_HPP
