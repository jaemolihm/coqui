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

#include "configuration.hpp"
#include "nda/nda.hpp"
#include "nda/blas.hpp"
#include "numerics/distributed_array/nda.hpp"

#include "utilities/mpi_context.h"
#include "utilities/Timer.hpp"
#include "utilities/lr_utils.hpp"
#include "IO/app_loggers.h"

#include "numerics/imag_axes_ft/IAFT.hpp"
#include "methods/ERI/detail/concepts.hpp"
#include "methods/scr_coulomb/scr_coulomb_fourier_t.h"
#include "methods/scr_coulomb/wq_tail_balance.hpp"
#include "methods/scr_coulomb/ijk_chain.hpp"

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
     * @param dW_full_wqPQ - [IN] W_full(iω) on the q-dist distribution (utils::lr_W_tau_local_dist), not consumed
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
     * @param dW_full_wqPQ - [IN] W_full(iω) on the q-dist distribution (utils::lr_W_tau_local_dist), not consumed
     * @param thc          - [IN] THC-ERI handler
     */
    void build_W_full_operands(const dArr4D_concrete_t& dW_full_wqPQ, THC_ERI auto& thc);

    /**
     * LR W Dyson: ΔΠ(τ) → ΔW_c(τ), in-place.
     *
     * Input: dDeltaPi_tqPQ in q-local (τ-dist) distribution.
     * On output: dDeltaPi_tqPQ is overwritten with ΔW_c(τ) in q-local distribution.
     *
     * @param dDeltaPi_tqPQ   - [IN/OUT] ΔΠ(τ) on input, ΔW_c(τ) on output (τ-dist)
     * @param dW_full_wqPQ    - [IN] W_c(iω) + V on the q-dist distribution
     *                          (utils::lr_W_tau_local_dist), not consumed
     * @param thc             - [IN] THC-ERI handler
     * @param chain           - [IN] optional I/J/K chain: ΔΠ(τ) has the |U| rows chain->t_rows and is transformed to the
     *                          J rows chain->rows_J of ν by chain->F_JU (dW_full_wqPQ then has J rows), and ΔW(ν_J) back
     *                          to the |U| rows by chain->D_UJ
     * @param eps_inv_wq      - [OUT] optional, requires chain: the head of ΔW(ν_J) (J × nqpts, eval_eps_inv_q), for the
     *                          divergence correction, which is linear in ΔW
     */
    template<nda::MemoryArrayOfRank<4> local_Array_t, typename communicator_t,
             typename dW_full_t>
    void solve_lr_dyson_W(
        memory::darray_t<local_Array_t, communicator_t>& dDeltaPi_tqPQ,
        const dW_full_t& dW_full_wqPQ,
        THC_ERI auto& thc,
        const ijk_chain_t* chain = nullptr,
        nda::array<ComplexType, 2>* eps_inv_wq = nullptr);

    /**
     * LR W Dyson in Matsubara frequency space (in-place).
     * ΔΠ at storage iq holds the (q+Q, iq) Bloch sector; the Dyson formula is
     *   Δ^Q W^{q}(iω) = W_full^{q+Q}(iω) · Δ^Q Π^{q}(iω) · W_full^{q}(iω)
     * where q is the bosonic wavevector of Coulomb interaction and Q is the perturbation wavevector.
     *
     * All operands must be on the q-dist distribution (utils::lr_W_tau_local_dist) —
     * same processor grid and same (P, Q)
     * block size, since each one's SLATE tile map is built from its own block
     * size. On output, dDeltaPi_wqPQ contains ΔW_c(iω).
     *
     * Stateless: the W operands are passed in (not read from a member), so the
     * function is a pure function of its arguments. solve_lr_dyson_W supplies the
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
    template<nda::MemoryArray Array_4D_t, typename communicator_t,
             typename dW_full_t>
    void lr_dyson_W_in_place(
        memory::darray_t<Array_4D_t, communicator_t>& dDeltaPi_wqPQ,
        const dW_full_t& dW_full_wqPQ,
        const dW_full_t& dW_full_qpQ_wqPQ,
        const wq_tail_balance_t& balance,
        const nda::array<ComplexType, 3>& W_borrowed,
        const nda::array<ComplexType, 3>& W_qpQ_borrowed,
        mpi3::communicator& pool_comm);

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
    app_log(level, "{0}  - LR W FT (τ→ω):              {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_W_FT_TAU_TO_W"), _Timer.number_of_calls("LR_W_FT_TAU_TO_W"));
    app_log(level, "{0}  - LR W Dyson (iω):            {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("EVALUATE_LR_W"), _Timer.number_of_calls("EVALUATE_LR_W"));
    app_log(level, "{0}  - LR W (q+Q)-operand comm:    {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_W_COMM_QPQ"), _Timer.number_of_calls("LR_W_COMM_QPQ"));
    app_log(level, "{0}  - LR W setup lent W_full rows:{1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_W_COMM_BALANCE"), _Timer.number_of_calls("LR_W_COMM_BALANCE"));
    app_log(level, "{0}  - LR W FT (ω→τ):              {1:8.3f} sec  {2:4d} calls", indent, _Timer.elapsed("LR_W_FT_W_TO_TAU"), _Timer.number_of_calls("LR_W_FT_W_TO_TAU"));
    app_log(level, "{0}    - redistribute (τ→ω, ω→τ): {1:8.3f} sec  {2:4d} calls", indent, ftT.elapsed("FT_REDISTRIBUTE"), ftT.number_of_calls("FT_REDISTRIBUTE"));
  }

  private:
    utils::TimerManager _Timer;
    // Persistent FT engine: keeps the internal redistribute/gemm/leak-check
    // timers of tau_to_w / w_to_tau accumulating across solve_lr_dyson_W calls
    // (a per-call local instance would lose them before printing).
    scr_coulomb_fourier_t _scr_fourier;
    nda::array<double, 1> _q_pert;     // perturbation wavevector (size 3, crystal coords)
    bool _is_q_gamma;                  // set in constructor; true iff _q_pert ≈ Γ
    bool _kpq_map_initialized = false; // lazy init for _kpq_map (needs THC handle)
    nda::array<int, 1> _kpq_map;       // iq → iq+q_pert (full BZ); only built for Q≠Γ

    // q-shifted W_full(q+Q) for the Q≠Γ Dyson. Built once during setup and reused during
    // LR iterations. Empty for Q=Γ (the operand is then W_full itself).
    std::optional<dArr4D_concrete_t> _dW_full_qpQ_wqPQ;
    // Tail balance of the q-dist layout and the W_full(q), W_full(q+Q) rows of the borrowed matrices
    // (build_W_full_operands); the W_full(q+Q) rows stay empty for Q=Γ.
    std::optional<wq_tail_balance_t> _balance;
    std::optional<mpi3::communicator> _pool_comm;
    nda::array<ComplexType, 3> _W_full_borrowed;
    nda::array<ComplexType, 3> _W_full_qpQ_borrowed;

    void _init_kpq_map(THC_ERI auto& thc);

  }; // lr_scr_coulomb_t

} // solvers
} // methods

#include "methods/scr_coulomb/lr_scr_coulomb_t.icc"

#endif //COQUI_LR_SCR_COULOMB_T_HPP
