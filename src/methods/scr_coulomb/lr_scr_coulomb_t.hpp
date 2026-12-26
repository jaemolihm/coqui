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


#ifndef COQUI_LR_SCR_COULOMB_T_HPP
#define COQUI_LR_SCR_COULOMB_T_HPP

#include <optional>
#include <type_traits>
#include <vector>

#include "configuration.hpp"
#include "nda/nda.hpp"
#include "nda/blas.hpp"
#include "numerics/distributed_array/nda.hpp"

#include "utilities/mpi_context.h"
#include "utilities/Timer.hpp"
#include "utilities/lr_utils.hpp"
#include "methods/scr_coulomb/scr_coulomb_t.h"
#include "IO/app_loggers.h"

#include "numerics/imag_axes_ft/IAFT.hpp"
#include "methods/ERI/detail/concepts.hpp"
#include "methods/ERI/response_stars.hpp"
#include "methods/scr_coulomb/lr_w_irrep.hpp"
#include "methods/scr_coulomb/scr_coulomb_fourier_t.h"
#include "methods/scr_coulomb/wq_tail_balance.hpp"

namespace methods {
namespace solvers {

  /**
   * @brief Linear response screened Coulomb interaction solver.
   *
   * Computes the linearized W Dyson equation:
   *   ΔW_c(q, iω) = (Z(q) + W_c(q, iω)) · ΔΠ(q, iω) · (Z(q) + W_c(q, iω))
   *
   * Main entry point: solve_lr_dyson_W() takes ΔΠ(τ) and W_c(τ), handles
   * the τ↔ω Fourier transforms internally, and returns ΔW_c(τ). Mirrors the
   * interface of scr_coulomb_t::dyson_W_from_Pi_tau().
   *
   * Separated from scr_coulomb_t because the standard class computes W from Π
   * via matrix inversion: W = (I - Z·Π)^{-1}·Z - Z, while the LR version
   * linearizes this to two matrix multiplications.
   */
  class lr_scr_coulomb_t {
  public:
    long n_field_slots() const { return long(_reps().size()); }
    void set_stars(response_stars const& stars) { _stars = &stars; }

    // Concrete LR distributed-array type (host, mpi3); used by the W_full(q+Q)
    // member cache below.
    using dArr4D_concrete_t = memory::darray_t<nda::array<ComplexType, 4>, mpi3::communicator>;

    lr_scr_coulomb_t(const imag_axes_ft::IAFT* ft,
                     nda::array<double, 1> q_pert);

    ~lr_scr_coulomb_t() {}

    /**
     * Build the Q≠Γ Dyson (q+Q) operand W_full(q+Q) into _dW_full_qpQ_wqPQ:
     *   dW_full_qpQ[iw, iq, P, Q] = dW_full_wqPQ[iw, kpq_map(iq), P, Q]
     * via an Alltoallv within the q-pool subgroup. No-op for Q=Γ (the Dyson then
     * reuses W_full(q) for both operands). Called by build_W_full_operands; solve_lr_dyson_W reads the result.
     * Concrete (not templated on the array type) so it can touch the concrete member
     * cache directly; this pins the setup to the concrete LR instantiation, so a future GPU build fails to
     * compile at the definition.
     *
     * @param dW_full_wqPQ - [IN] W_full(iω) on the q-dist distribution (scr_coulomb_fourier_t::ft_buffer_dist), not consumed
     * @param thc          - [IN] THC-ERI handler
     */
    void build_W_full_qpQ(const dArr4D_concrete_t& dW_full_wqPQ, THC_ERI auto& thc);

    /**
     * Build the W_full operands solve_lr_dyson_W reads besides W_full(q) itself: W_full(q+Q) (build_W_full_qpQ),
     * the q-pool communicator of the q-dist layout and, when the q points do not divide evenly over the q pools,
     * the wq_tail_balance_t plan of that layout with the W_full(q) and W_full(q+Q) rows of the lent matrices on
     * their borrowing ranks. Called once
     * per solver, on the caller's W_full(iω), by lr_driver::lr_setup and by lr_gw_W_calc, after which W_full must
     * not change while this solver is used.
     *
     * With tr_pairing the Dyson runs on the representatives of the pairs {q, -(q+Q)} only (utils::make_tr_pair_map):
     * the operands W_full(rep) and W_full(rep+Q) are copied into compact arrays on the q-dist layout of the
     * representatives, and the balance and the lent rows are built on those. Valid for a TR-even static
     * perturbation (ΔΠ(-(q+Q)) = ΔΠ(q)^T) and W(-q) = W(q)^T.
     *
     * With response stars W_full is the compact field W, one q row per representative, and the Dyson runs on it. At Q != 0
     * the caller gives W_full(q+Q) of the same rows on the same layout (star_W_builder writes both).
     *
     * With `blocks` (and no response stars) every rank needs whole matrices. If ft_buffer_dist of the q slots splits them over
     * (P, Q) tiles, W_full(q) and W_full(q+Q) of the slots are copied to a layout with one rank per matrix: contiguous q
     * pools for np <= n_slots, the frequency rectangles of the cache (blocks->frequency_W) for n_slots < np <= nw*n_slots.
     * With more ranks than (iω, q) matrices the products stay dense.
     *
     * @param dW_full_wqPQ - [IN] W_full(iω) on the q-dist distribution (scr_coulomb_fourier_t::ft_buffer_dist), not consumed;
     *                       with response stars in the frequency layout of `blocks`, it must be blocks->frequency_W
     * @param thc          - [IN] THC-ERI handler
     * @param tr_pairing   - [IN] evaluate ΔW on the representatives of the TR pairs only
     * @param blocks       - [IN] a fresh cache, built here once (one cache per lr_driver)
     * @param ranks_per_node - [IN] mpi_context_t::ranks_per_node of the LR communicator, for the q-local τ layouts
     * @param dW_full_qpQ_wqPQ - [IN] response stars at Q != 0 only: W_full(q+Q) of the rows of dW_full_wqPQ, read by the
     *                       solves without a copy, so it must outlive them
     */
    void build_W_full_operands(const dArr4D_concrete_t& dW_full_wqPQ, THC_ERI auto& thc, bool tr_pairing = false,
                               std::shared_ptr<lr_w_irrep_cache> blocks = {},
                               long ranks_per_node = 0,
                               const dArr4D_concrete_t* dW_full_qpQ_wqPQ = nullptr);

    /**
     * Whether build_W_full_operands with irrep blocks (no response stars) copies the W(q) operands of the Dyson to its own
     * layout: ft_buffer_dist of the n_slots q points splits the matrices over (P, Q) tiles, and there are at least as many
     * (iω, q) matrices as ranks. Also read by the memory estimate of lr_driver.
     */
    static bool w_blocks_need_own_layout(long np, long nw, long n_slots) {
      return utils::find_proc_grid_max_npools(np, n_slots, 0.2) < np && np <= nw * n_slots;
    }

    /**
     * LR W Dyson: ΔΠ(τ) → ΔW_c(τ), in-place.
     *
     * Input: dDeltaPi_tqPQ in q-local (τ-dist) distribution.
     * On output: dDeltaPi_tqPQ is overwritten with ΔW_c(τ) in q-local distribution.
     *
     * With response stars, ΔΠ and W_full are both on the representative slots and the Dyson runs on them directly.
     * With tr_pairing (build_W_full_operands) the Dyson runs on the representatives of the pairs {q, -(q+Q)},
     * and ΔW(τ, -(q+Q)) = ΔW(τ, q)^T fills the other q points. Every call checks the pair relation of ΔΠ, or, when ΔΠ
     * comes masked (pi_masked), completes the representatives: ΔΠ(q) = M ⊙ ΔΠ(q) + (M ⊙ ΔΠ(-(q+Q)))^T.
     *
     * @param dDeltaPi_tqPQ   - [IN/OUT] ΔΠ(τ) on input, ΔW_c(τ) on output (τ-dist)
     * @param dW_full_wqPQ    - [IN] W_c(iω) + V on the q-dist distribution
     *                          (scr_coulomb_fourier_t::ft_buffer_dist), not consumed
     * @param thc             - [IN] THC-ERI handler
     * @param pi_masked       - [IN] ΔΠ is the pair-masked M ⊙ ΔΠ of lr_rpa_pi(tr_pairing) (needs tr_pairing operands)
     */
    template<nda::MemoryArrayOfRank<4> local_Array_t, typename communicator_t,
             typename dW_full_t>
    void solve_lr_dyson_W(
        memory::darray_t<local_Array_t, communicator_t>& dDeltaPi_tqPQ,
        const dW_full_t& dW_full_wqPQ,
        THC_ERI auto& thc,
        bool pi_masked = false,
        bool fill_tiles = true);

    /// ΔW on the node-shared τ plane of this node: set if the last solve_lr_dyson_W solved on the node planes and Σ takes
    /// its representatives from them. dDeltaPi_tqPQ then holds ΔW as well only if that solve had fill_tiles.
    std::optional<lr_node_W> plane_dW() const {
      if (!_plane_dW_t0) return std::nullopt;
      auto const& plane = _blocks->tau_plane ? *_blocks->tau_plane : *_blocks->omega_plane;
      return lr_node_W{nda::array_const_view<ComplexType,4>(plane.local()), *_plane_dW_t0};
    }

    /// Time of each rank in the W products (lr_dyson_W_in_place) over all solves, with the hosts. Collective over comm.
    void print_pool_times(boost::mpi3::communicator& comm) {
      if (_Timer.number_of_calls("EVALUATE_LR_W") > 0)
        utils::log_pool_times(comm, "LR W products", _Timer.elapsed("EVALUATE_LR_W"));
    }

    /**
     * LR W Dyson in Matsubara frequency space (in-place).
     * ΔΠ at storage iq holds the (q+Q, iq) Bloch sector; the Dyson formula is
     *   Δ^Q W^{q}(iω) = W_full^{q+Q}(iω) · Δ^Q Π^{q}(iω) · W_full^{q}(iω)
     * where q is the bosonic wavevector of Coulomb interaction and Q is the perturbation wavevector.
     *
     * All operands must be on one distribution, that of the operands of build_W_full_operands —
     * same processor grid and same (P, Q)
     * block size, since each one's SLATE tile map is built from its own block
     * size. On output, dDeltaPi_wqPQ contains ΔW_c(iω).
     *
     * solve_lr_dyson_W supplies the
     * (q+Q) operand from _dW_full_qpQ_wqPQ, the balance with the borrowed rows and
     * the q-pool communicator (all built once in build_W_full_operands); for Q=Γ it passes dW_full_wqPQ
     * and W_borrowed for both, since W_full(q+Q) = W_full(q).
     *
     * @param dDeltaPi_wqPQ    - [IN/OUT] ΔΠ on input, ΔW_c on output
     * @param dW_full_wqPQ     - [IN] W_full(q) = W_c(iω) + V on the q-dist distribution
     * @param dW_full_qpQ_wqPQ - [IN] W_full(q+Q) left operand (== dW_full_wqPQ for Q=Γ)
     * @param balance          - [IN] tail balance of the q-dist layout (wq_tail_balance_t)
     * @param W_borrowed       - [IN] W_full(q) rows of the matrices this rank borrows
     * @param W_qpQ_borrowed   - [IN] W_full(q+Q) rows of the matrices this rank borrows
     * @param pool_comm        - [IN] ranks of this rank's q pool, ordered by rank: the (P, Q) SLATE grid of a matrix
     */
    template<typename dPi_t, typename dW_full_t>
    void lr_dyson_W_in_place(
        dPi_t& dDeltaPi_wqPQ,
        const dW_full_t& dW_full_wqPQ,
        const dW_full_t& dW_full_qpQ_wqPQ,
        const wq_tail_balance_t& balance,
        const nda::array<ComplexType, 3>& W_borrowed,
        const nda::array<ComplexType, 3>& W_qpQ_borrowed,
        mpi3::communicator& pool_comm, ComplexType* shared = nullptr);

  /**
   * Print the LR W Dyson timer block (header + total + subclocks) at log
   * level `level` (2: standard, 3: per-step diagnostics).
   */
  inline void print_timers(int level = 2) {
    app_log(level, "\n  LR_SCR_COULOMB timers");
    app_log(level, "  ----------------------");
    app_log(level, "    Solve LR W Dyson:               {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("SOLVE_LR_DYSON_W"), _Timer.number_of_calls("SOLVE_LR_DYSON_W"));
    print_subclocks(level, "    ");
    app_log(level, "");
  }

  /**
   * Print only the component clocks, each line prefixed by `indent`.
   * Embedded (with deeper indent) in lr_driver's final hierarchical report.
   * The flat FT component clocks (redistribute / gemm / alloc / leak check)
   * come from the member scr_coulomb_fourier_t's internal timers; they only cover
   * solve_lr_dyson_W calls (the one-time setup FTs use their callers' own local
   * scr_coulomb_fourier_t, so they do not pollute them).
   */
  inline void print_subclocks(int level, const std::string& indent) {
    auto& ftT = _scr_fourier.timer();
    if (_blocks) {
      if (_blocks->frequency_W)
        app_log(level, "{}  - LR W frequency exchanges: {:.3f} sec (buffer allocation: {:.3f} sec, redistribute: {:.3f} sec)",
                indent, _Timer.elapsed("LR_W_FREQ_COMM"), _Timer.elapsed("LR_W_FREQ_ALLOC"),
                _Timer.elapsed("LR_W_FREQ_COMM") - _Timer.elapsed("LR_W_FREQ_ALLOC"));
      app_log(level, "{}  - LR W block setup: {:.3f} sec", indent, _Timer.elapsed("LR_W_BLOCK_SETUP"));
      app_log(level, "{}  - LR W basis: {:.3f} sec, block products: {:.3f} sec", indent,
              _Timer.elapsed("LR_W_BASIS"), _Timer.elapsed("LR_W_BLOCK_MULT"));
    }
    app_log(level, "{0}  - LR W FT (τ→ω):              {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_W_FT_TAU_TO_W"), _Timer.number_of_calls("LR_W_FT_TAU_TO_W"));
    app_log(level, "{0}    - node planes: stage copies {1:8.3f} sec, FT gemms {2:8.3f} sec (with node syncs)", indent,
            _Timer.elapsed("LR_W_FT_STAGE"), _Timer.elapsed("LR_W_FT_TRANSFORM"));
    if (_Timer.number_of_calls("LR_W_NODE_WAIT") > 0)
      app_log(level, "{}    - wait for the slowest node before the backward exchange: {:8.3f} sec", indent,
              _Timer.elapsed("LR_W_NODE_WAIT"));
    if (_Timer.number_of_calls("LR_W_NODE_EXCHANGE") > 0)
      app_log(level, "{}    - exchange of the planes between the nodes: {:8.3f} sec  {:4d} calls, {:.2f} GiB left this node, {:.2f} GB/s",
              indent, _Timer.elapsed("LR_W_NODE_EXCHANGE"), _Timer.number_of_calls("LR_W_NODE_EXCHANGE"),
              _exchange_bytes / double(1L << 30), _exchange_bytes / 1e9 / _Timer.elapsed("LR_W_NODE_EXCHANGE"));
    app_log(level, "{0}  - LR W Dyson (iω):            {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("EVALUATE_LR_W"), _Timer.number_of_calls("EVALUATE_LR_W"));
    app_log(level, "{0}  - LR W (q+Q)-operand comm:    {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_W_COMM_QPQ"), _Timer.number_of_calls("LR_W_COMM_QPQ"));
    app_log(level, "{0}  - LR W setup lent W_full rows:{1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_W_COMM_BALANCE"), _Timer.number_of_calls("LR_W_COMM_BALANCE"));
    app_log(level, "{0}  - LR W TR pairs (copy, transpose):{1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_W_TR_PAIR"), _Timer.number_of_calls("LR_W_TR_PAIR"));
    app_log(level, "{0}    - local transposed copy:      {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_W_TR_TRANSPOSE"), _Timer.number_of_calls("LR_W_TR_TRANSPOSE"));
    app_log(level, "{0}    - transpose comm (rank 0):    {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_W_TR_REDIST"), _Timer.number_of_calls("LR_W_TR_REDIST"));
    app_log(level, "{0}  - LR W FT (ω→τ):              {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_W_FT_W_TO_TAU"), _Timer.number_of_calls("LR_W_FT_W_TO_TAU"));
    app_log(level, "{0}    - redistribute (τ→ω, ω→τ): {1:8.3f} sec  {2:4d} calls", indent, ftT.elapsed("FT_REDISTRIBUTE"), ftT.number_of_calls("FT_REDISTRIBUTE"));
  }

  private:
    response_stars const* _stars = nullptr;
    std::vector<long> const& _reps() const {
      static const std::vector<long> empty;
      return _stars ? _stars->q.representatives : (_pairs ? _pairs->reps : empty);
    }

    std::shared_ptr<lr_w_irrep_cache> _blocks;
    utils::TimerManager _Timer;
    // Persistent FT engine: keeps the internal redistribute/gemm/leak-check
    // timers of tau_to_w / w_to_tau accumulating across solve_lr_dyson_W calls
    // (a per-call local instance would lose them before printing).
    imag_axes_ft::IAFT const* _ft;
    scr_coulomb_fourier_t _scr_fourier;
    nda::array<double, 1> _q_pert;     // perturbation wavevector (size 3, crystal coords)
    bool _is_q_gamma;                  // set in constructor; true iff _q_pert ≈ Γ
    bool _kpq_map_initialized = false; // lazy init for _kpq_map (needs THC handle)
    nda::array<int, 1> _kpq_map;       // iq → iq+q_pert (full BZ); only built for Q≠Γ

    // q-shifted W_full(q+Q) for the Q≠Γ Dyson. Built once during setup and reused during
    // LR iterations. Empty for Q=Γ (the operand is then W_full itself) and with response stars (the caller's, _W_qpQ).
    std::optional<dArr4D_concrete_t> _dW_full_qpQ_wqPQ;
    /// The W_full(q+Q) operand of the Dyson at Q != 0: _dW_full_qpQ_wqPQ, or with response stars the caller's
    const dArr4D_concrete_t* _W_qpQ = nullptr;
    // Tail balance of the q-dist layout and the W_full(q), W_full(q+Q) rows of the borrowed matrices
    // (build_W_full_operands); the W_full(q+Q) rows stay empty for Q=Γ.
    std::optional<wq_tail_balance_t> _balance;
    std::optional<mpi3::communicator> _pool_comm;
    long _ranks_per_node = 0;          // mpi_context_t::ranks_per_node of the LR communicator (build_W_full_operands)
    std::optional<long> _plane_dW_t0;  // set iff ΔW of the last solve is read from the τ plane; its first τ (plane_dW)
    double _exchange_bytes = 0;        // bytes of the planes that left this node (LR_W_NODE_EXCHANGE), over all solves
    nda::array<ComplexType, 3> _W_full_borrowed;
    nda::array<ComplexType, 3> _W_full_qpQ_borrowed;

    // TR pairing of the q points (tr_pairing): the pairs. _dW_slots_wqPQ is the copy of W_full(q) on the q slots of the
    // Dyson (the representatives, or all q) when it is not the caller's W_full (tr_pairing, or irrep blocks on q pools;
    // on frequency rectangles it is blocks->frequency_W). The W_full(q+Q) of the slots is _dW_full_qpQ_wqPQ, and the
    // balance, borrowed rows and pool communicator are those of this layout.
    std::optional<utils::tr_pair_map_t> _pairs;
    std::optional<dArr4D_concrete_t> _dW_slots_wqPQ;
    std::vector<long> _partners;               // q points that are not representatives, increasing

    /**
     * Local blocks (t, j, P, Q) of the transposed blocks dSrc(τ, src_q[j])^T on the τ-dist layout of dLayout. One
     * redistribute of a view over the locally transposed blocks, which sit at the transposed origin. dSrc and dLayout
     * share their (t, P, Q) layout; their q axes may differ. Used by _transposed_rep_partners and the completion of a
     * masked ΔΠ.
     */
    template<typename darray_t>
    nda::array<ComplexType, 4> _transposed_q_blocks(const darray_t& dSrc_tqPQ, const darray_t& dLayout_tqPQ,
                                                    std::vector<long> const& src_q);

    /// _transposed_q_blocks for the non-representatives q' = _partners[j]: dRep(τ, rep_index(q'))^T on the layout of dFull
    template<typename darray_t>
    nda::array<ComplexType, 4> _transposed_rep_partners(const darray_t& dRep_tqPQ, const darray_t& dFull_tqPQ);

    /// ΔΠ_rep(τ, r) = M ⊙ ΔΠ(τ, reps[r]) + (M ⊙ ΔΠ(τ, partner(reps[r])))^T from the masked ΔΠ on all q
    template<typename darray_t>
    void _complete_masked_pi_reps(const darray_t& dDeltaPi_masked_tqPQ, darray_t& dDeltaPi_rep_tqPQ);

    /// Fill ΔW(τ, q) on all q from the representatives' ΔW_rep: copy the representatives back, and for every other q
    /// ΔW(τ, q) = ΔW(τ, partner(q))^T
    template<typename darray_t>
    void _expand_tr_pairs(const darray_t& dDeltaW_rep_tqPQ, darray_t& dDeltaW_tqPQ);

    /// Abort unless ΔΠ(τ, q') = ΔΠ(τ, rep(q'))^T for the partners q' to 1e-3 (relative L2): tr_pairing is valid only
    /// for a TR-even static perturbation, and an unsupported source otherwise gives a silently wrong ΔW
    template<typename darray_t>
    void _check_tr_pair_relation(const darray_t& dDeltaPi_rep_tqPQ, const darray_t& dDeltaPi_tqPQ);

    void _init_kpq_map(THC_ERI auto& thc);

    /// Rows `sel` of the q axis of W_full on the q-undivided layout (utils::lr_W_q_local_dist) into dW_out, a
    /// (w, |sel|, P, Q) array on any layout (setup of the compact operands of build_W_full_operands)
    void _select_q_rows(const dArr4D_concrete_t& dW_qloc_wqPQ, std::vector<long> const& sel, dArr4D_concrete_t& dW_out);

    /// The Dyson ΔΠ(τ) → ΔW(τ) on the arrays given: the operands are the member caches built for dW_wqPQ's layout
    template<nda::MemoryArrayOfRank<4> local_Array_t, typename communicator_t, typename dW_full_t>
    void _solve_lr_dyson_W_on(memory::darray_t<local_Array_t, communicator_t>& dDeltaPi_tqPQ,
                              const dW_full_t& dW_wqPQ, THC_ERI auto& thc, bool fill_tiles = true);

  }; // lr_scr_coulomb_t

} // solvers
} // methods

#include "methods/scr_coulomb/lr_scr_coulomb_t.icc"

#endif //COQUI_LR_SCR_COULOMB_T_HPP
