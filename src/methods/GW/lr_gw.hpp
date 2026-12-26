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


#ifndef COQUI_LR_GW_HPP
#define COQUI_LR_GW_HPP

#include <optional>

#include "nda/nda.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/fft/fft_kR.hpp"
#include "numerics/shared_array/nda.hpp"

#include "utilities/mpi_context.h"
#include "utilities/Timer.hpp"
#include "utilities/kpoint_utils.hpp"

#include "mean_field/MF.hpp"
#include "methods/ERI/detail/concepts.hpp"
#include "methods/HF/pivot_pair_mask.hpp"
#include "methods/HF/thc_solver_comm.hpp"
#include "methods/ERI/response_stars.hpp"
#include "methods/scr_coulomb/lr_w_irrep.hpp"
#include "methods/SCF/lr_ibc.hpp"

namespace methods {

  class thc_reader_t;  // forward declaration

  namespace solvers {
    using namespace memory;

    using sArrv_5D_t = math::shm::shared_array<nda::array_view<ComplexType, 5>>;
    using dArr_4D_t = memory::darray_t<nda::array<ComplexType, 4>, mpi3::communicator>;
    using dArr_5D_t = memory::darray_t<nda::array<ComplexType, 5>, mpi3::communicator>;

    /// W_c(t,R) as Σ term 1 reads it: the dense tiles (t,R,P,Q), or with response stars the real G0 orbits
    struct lr_W_tR {
      dArr_4D_t const* dense = nullptr;
      lr_star_R const* orbits = nullptr;
      lr_W_tR(dArr_4D_t const& W) : dense(&W) {}
      lr_W_tR(lr_star_R const& W) : orbits(&W) {}
    };

    /**
     * Linear response GW self-energy: ΔΣ = -ΔG ⊙ W_c - G ⊙ ΔW.
     *
     * W_c = W - v is the correlation part of the screened interaction
     * (bare Coulomb v subtracted).
     *
     * Two terms:
     *   Term 1 (evaluate_sigma_DeltaG): -ΔG ⊙ W_c using lr_thc_comm
     *     with kpq_map for both primary_to_aux (ΔG) and aux_to_primary (ΔΣ).
     *   Term 2 (evaluate_sigma_DeltaW): -G ⊙ ΔW using lr_thc_comm
     *     with identity kpq_map for primary_to_aux (G is unperturbed)
     *     and _kpq_map for aux_to_primary (ΔΣ has k+q structure).
     *
     * Divergence correction (q→0, 1/q² singularity) via apply_div_correction_DeltaG
     * and apply_div_correction_G:
     *   Term 1 (all q_pert): ΔΣ^div += -madelung * eps_inv_head * S(k+q) · ΔG · S(k)
     *   Term 2 (q_pert=0):   ΔΣ^div += -madelung * Δeps_inv_head * S(k) · G · S(k)
     * Applied inside the evaluate_sigma* calls when the overlap and heads are passed.
     *
     * Naming convention:
     *   q_pert = LR perturbation wavevector (constructor param).
     *   The GW convolution variable (summed over internally) is separate.
     *
     * Requires nkpts == nkpts_ibz (no symmetry).
     */
    class lr_gw {
    public:
      /// Response stars of the solve and the law of its perturbation on them (nullptr: no stars, `character` unused)
      void set_stars(response_stars const* stars, star_character const& character) {
        _stars = stars;
        _character = character;
      }
      void set_ibz_G_map(ibz_G_map_t const* ibz_map) { _ibz_G_map = ibz_map; }

      template<int N>
      using shape_t = std::array<long, N>;

    public:
      /**
       * @param tr_pairing - [INPUT] compute ΔΣ on half of the pivot pairs (P,Q) (pivot_pair_mask_t, L = 4 pieces per
       *   tile interval) and recover the rest from the time-reversal relation
       *   ΔΣ^aux(k)^T = ΔΣ^aux(-k-q_pert) after the node reduction (_recover_pair_masked_sigma). Valid only for a
       *   time-reversal-even perturbation of a non-magnetic nspin = npol = 1 system on a full-BZ mesh, without
       *   DeltaX (IBC) terms. The ΔG of term 1 is checked for this symmetry; the ΔW of term 2 is not, and must be
       *   the one computed with the same tr_pairing.
       */
      lr_gw(nda::array<double, 1> const& q_pert, std::string div = "gygi", bool tr_pairing = false,
            std::string div_response = "");

      ~lr_gw() {}

      /**
       * Both terms fused: ΔΣ = -ΔG ⊙ W_c - G ⊙ ΔW
       *
       * Computes both terms in a single pass over tau, fusing the R→k FFT
       * and aux_to_primary on Sigma (done once per tau instead of twice).
       *
       * @param sDeltaSigma_tskij - [OUTPUT] LR self-energy (nts, ns, nkpts_ibz, nbnd, nbnd)
       * @param DeltaG_tskij      - [INPUT] LR Green's function (nts, ns, nkpts_ibz, nbnd, nbnd)
       * @param dW_tRPQ           - [INPUT] W_c in THC+R-space (lr_W_tR): the dense (nt_half, nR, NP, NP) tiles of
       *   lr_precompute_W_tRPQ, pgrid (tpools, 1, np_P, np_Q), or with response stars the real G0 orbits (lr_star_R)
       * @param G_tskij           - [INPUT] Unperturbed Green's function (nts, ns, nkpts_ibz, nbnd, nbnd)
       * @param dDeltaW_tqPQ      - [INPUT] ΔW in THC+q-space (nt_half, nkpts, NP, NP)
       *   Axis order: (t, q, P, Q) — same τ-dist as dW_tRPQ.
       *   Distribution: pgrid = (tpools, 1, np_P, np_Q).
       * @param thc               - [INPUT] THC-ERI handler
       * @param dG_tsRPQ          - [INPUT] cached G^R(τ) in aux basis from
       *   lr_precompute_G_R_pair (it, s, R, P, Q). Term 2 reads G^R from the
       *   cache and skips the per-τ G Primary→Aux + k→R FT.
       * @param dG_mtau_tsRPQ     - [INPUT] cached G^R(β−τ), same layout
       * @param ibc               - [INPUT] optional DeltaX IBC correction data
       * @param S_skij            - [INPUT] overlap; pass with the heads below to
       *   have the divergence corrections applied here. Omit all three to get the
       *   bare convolution (finite-difference tests).
       * @param eps_inv_head      - [INPUT] ε⁻¹−1 head of W, for the term-1 correction
       * @param delta_eps_inv_head - [INPUT] Δ(ε⁻¹) head of ΔW, for the term-2
       *   correction. Applied only at q_pert = 0.
       */
      void evaluate_sigma(
          sArrv_5D_t& sDeltaSigma_tskij,
          const nda::array_view<ComplexType, 5>& DeltaG_tskij,
          lr_W_tR dW_tRPQ,
          const nda::array_view<ComplexType, 5>& G_tskij,
          dArr_4D_t& dDeltaW_tqPQ,
          thc_reader_t& thc,
          const lr_G_R_cache& dG_tsRPQ,
          const lr_G_R_cache& dG_mtau_tsRPQ,
          const lr_ibc_DeltaX* ibc = nullptr,
          const nda::array_view<ComplexType, 4>* S_skij = nullptr,
          const nda::array<ComplexType, 1>* eps_inv_head = nullptr,
          const nda::array<ComplexType, 1>* delta_eps_inv_head = nullptr,
          const lr_G_R_cache* forward = nullptr,
          const lr_G_R_cache* backward = nullptr, std::optional<lr_node_W> dW_node = {});

      /**
       * Term 1 only: ΔΣ = -ΔG ⊙ W_c (R-space)
       *
       * @param sDeltaSigma_tskij - [OUTPUT] LR self-energy (nts, ns, nkpts_ibz, nbnd, nbnd)
       * @param DeltaG_tskij      - [INPUT] LR Green's function (nts, ns, nkpts_ibz, nbnd, nbnd)
       * @param dW_tRPQ           - [INPUT] W_c in THC+R-space (lr_W_tR): the dense (nt_half, nR, NP, NP) tiles of
       *   lr_precompute_W_tRPQ, pgrid (tpools, 1, np_P, np_Q), or with response stars the real G0 orbits (lr_star_R)
       * @param thc               - [INPUT] THC-ERI handler
       * @param S_skij            - [INPUT] overlap; pass with eps_inv_head to have
       *   the term-1 divergence correction applied here. Omit both for the bare
       *   convolution (finite-difference tests).
       * @param eps_inv_head      - [INPUT] ε⁻¹−1 head of W
       */
      void evaluate_sigma_DeltaG(
          sArrv_5D_t& sDeltaSigma_tskij,
          const nda::array_view<ComplexType, 5>& DeltaG_tskij,
          lr_W_tR dW_tRPQ,
          thc_reader_t& thc,
          const lr_ibc_DeltaX* ibc = nullptr,
          const nda::array_view<ComplexType, 4>* S_skij = nullptr,
          const nda::array<ComplexType, 1>* eps_inv_head = nullptr);

      /**
       * Term 2 only: ΔΣ = -G ⊙ ΔW
       *
       * @param sDeltaSigma_tskij - [OUTPUT] LR self-energy (nts, ns, nkpts_ibz, nbnd, nbnd)
       * @param G_tskij           - [INPUT] Unperturbed Green's function (nts, ns, nkpts_ibz, nbnd, nbnd)
       * @param dDeltaW_tqPQ      - [INPUT] ΔW in THC+q-space (nt_half, nkpts, NP, NP)
       *   Axis order: (t, q, P, Q).
       *   Distribution: pgrid = (tpools, 1, np_P, np_Q).
       * @param thc               - [INPUT] THC-ERI handler
       * @param dG_tsRPQ          - [INPUT] cached G^R(τ) in aux basis (it,s,R,P,Q)
       * @param dG_mtau_tsRPQ     - [INPUT] cached G^R(β−τ), same layout
       * @param S_skij            - [INPUT] overlap; pass with delta_eps_inv_head to
       *   have the term-2 divergence correction applied here (q_pert = 0 only).
       *   Omit both for the bare convolution (finite-difference tests).
       * @param delta_eps_inv_head - [INPUT] Δ(ε⁻¹) head of ΔW
       */
      void evaluate_sigma_DeltaW(
          sArrv_5D_t& sDeltaSigma_tskij,
          const nda::array_view<ComplexType, 5>& G_tskij,
          dArr_4D_t& dDeltaW_tqPQ,
          thc_reader_t& thc,
          const lr_G_R_cache& dG_tsRPQ,
          const lr_G_R_cache& dG_mtau_tsRPQ,
          const nda::array_view<ComplexType, 4>* S_skij = nullptr,
          const nda::array<ComplexType, 1>* delta_eps_inv_head = nullptr);

      /**
       * Divergence correction term 1 (all q_pert):
       *   ΔΣ += -madelung * eps_inv_head(τ) * S(k+q) · ΔG · S(k)
       * Uses _sigma_div_correction with S(k+q)/S(k).
       */
      void apply_div_correction_DeltaG(
          sArrv_5D_t& sDeltaSigma_tskij,
          const nda::array_view<ComplexType, 5>& DeltaG_tskij,
          const nda::array_view<ComplexType, 4>& S_skij,
          thc_reader_t& thc,
          const nda::array<ComplexType, 1>& eps_inv_head);

      /**
       * Divergence correction term 2 (q_pert=0 only):
       *   ΔΣ += -madelung * Δeps_inv_head(τ) * S(k) · G · S(k)
       * Uses _sigma_div_correction, called only for q_pert = 0 so S(k+q) = S(k)
       * on the left and right.
       */
      void apply_div_correction_G(
          sArrv_5D_t& sDeltaSigma_tskij,
          const nda::array_view<ComplexType, 5>& G_tskij,
          const nda::array_view<ComplexType, 4>& S_skij,
          thc_reader_t& thc,
          const nda::array<ComplexType, 1>& delta_eps_inv_head);

    /**
     * With `defer`, evaluate_sigma and evaluate_sigma_DeltaG leave ΔΣ(τ) on the τ slabs of each node (sigma_tau_points; the divergence
     * correction acts on them alone), and the caller completes the array with complete_sigma after its own per-τ steps. Nothing is deferred
     * if the node slabs are not used (the node sums the arrays). Set by lr_driver::apply_kernel_gw before every call.
     */
    void defer_sigma_gather(bool defer) { _defer_gather = defer; }

    /// The τ indices of ΔΣ that this node holds after the last evaluation: its slabs and their reflections if the gather was deferred, else
    /// all nt. Ascending.
    std::vector<long> sigma_tau_points(long nt) const;

    /// Completes a deferred ΔΣ over the nodes (no-op if nothing was deferred). Collective.
    void complete_sigma(sArrv_5D_t& sDeltaSigma_tskij) {
      if (!sigma_gather_deferred()) return;
      _Timer.start("SIGMA_FINAL_REDUCE");
      _complete_sigma_over_nodes(sDeltaSigma_tskij);
      _Timer.stop("SIGMA_FINAL_REDUCE");
    }
    /// true: ΔΣ of the last evaluation holds only sigma_tau_points until complete_sigma
    bool sigma_gather_deferred() const { return _defer_gather and _sigma_node_t_range.has_value(); }

    /// Print the LR Sigma timer block (header + subclocks) at log level `level`.
    inline void print_timers(int level = 2) {
      app_log(level, "\n  LR_GW timers");
      app_log(level, "  -------------");
      print_subclocks(level, "  ");
      app_log(level, "");
    }

    /// Print only this instance's component clocks, each line prefixed by `indent`.
    inline void print_subclocks(int level, const std::string& indent) {
      print_subclocks_all(level, indent, {this});
    }

    /// Print one Σ component table summed over every instance in `solvers`
    /// (nulls ignored), each line prefixed by `indent`. Embedded (with deeper
    /// indent) in lr_driver's final hierarchical report.
    /// The R-space total leads; transpose/div-correction siblings live outside
    /// EVALUATE_SIGMA_R, so the R-space components below sum to that line, not
    /// to the driver's "LR GW Sigma (total)". The deeper-indented block under
    /// Aux->Primary is a breakdown of it, not further terms of that sum.
    ///
    /// A split-output run evaluates ΔΣ term 2 on a second instance; summing them
    /// keeps one Σ table. Static rather than a member, so that a null instance is
    /// simply skipped.
    static void print_subclocks_all(int level, const std::string& indent,
                                    std::initializer_list<lr_gw*> solvers) {
      auto sec = [&](const char* key) {
        double v = 0.0;
        for (auto* o : solvers) if (o) v += o->_Timer.elapsed(key);
        return v;
      };
      auto cnt = [&](const char* key) {
        int v = 0;
        for (auto* o : solvers) if (o) v += o->_Timer.number_of_calls(key);
        return v;
      };
      app_log(level, "{0}  - Sigma R-space (total):      {1:8.3f} sec  {2:4d} calls", indent, sec("EVALUATE_SIGMA_R"), cnt("EVALUATE_SIGMA_R"));
      app_log(level, "{0}  - Alloc:                      {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_ALLOC"), cnt("SIGMA_ALLOC"));
      app_log(level, "{0}  - FT coefficients:            {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_FT_COEFF"), cnt("SIGMA_FT_COEFF"));
      app_log(level, "{0}  - W slice copy:               {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_W_COPY"), cnt("SIGMA_W_COPY"));
      app_log(level, "{0}  - Primary->Aux:               {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_PRIM_TO_AUX"), cnt("SIGMA_PRIM_TO_AUX"));
      app_log(level, "{0}  - FT (k<->R):                 {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_FT_R"), cnt("SIGMA_FT_R"));
      app_log(level, "{0}  - Hadamard product:           {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_HADPROD_R"), cnt("SIGMA_HADPROD_R"));
      app_log(level, "{0}    - P2A ZGEMM lift:           {1:8.3f} sec  {2:4d} calls", indent, sec("P2A_GEMM"), cnt("P2A_GEMM"));
      app_log(level, "{0}    - P2A node syncs:           {1:8.3f} sec  {2:4d} calls", indent, sec("P2A_SYNC"), cnt("P2A_SYNC"));
      app_log(level, "{0}    - P2A slab gather:          {1:8.3f} sec  {2:4d} calls", indent, sec("P2A_GATHER"), cnt("P2A_GATHER"));
      app_log(level, "{0}    - FT pure FFT (k<->R):      {1:8.3f} sec  {2:4d} calls", indent, sec("FIELD_FFT"), cnt("FIELD_FFT"));
      app_log(level, "{0}    - FT dense unpack (inverse):{1:8.3f} sec  {2:4d} calls", indent, sec("FIELD_UNPACK"), cnt("FIELD_UNPACK"));
      app_log(level, "{0}    - FT mirror exchange:       {1:8.3f} sec  {2:4d} calls", indent, sec("FIELD_MIRROR"), cnt("FIELD_MIRROR"));
      app_log(level, "{0}    - FT dW slab sync/copy:     {1:8.3f} sec  {2:4d} calls", indent, sec("FIELD_W_SLAB"), cnt("FIELD_W_SLAB"));
      app_log(level, "{0}    - FT dW q->R gather:        {1:8.3f} sec  {2:4d} calls", indent, sec("FIELD_W_GATHER"), cnt("FIELD_W_GATHER"));
      app_log(level, "{0}  - Aux->Primary:               {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_AUX_TO_PRIM"), cnt("SIGMA_AUX_TO_PRIM"));
      app_log(level, "{0}    - GEMM (contract Q):        {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_A2P_GEMM"), cnt("SIGMA_A2P_GEMM"));
      app_log(level, "{0}    - reduce-scatter over P row:{1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_A2P_YREDUCE"), cnt("SIGMA_A2P_YREDUCE"));
      app_log(level, "{0}    - GEMM (contract P):        {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_A2P_GEMM_P"), cnt("SIGMA_A2P_GEMM_P"));
      app_log(level, "{0}    - node barrier before it:   {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_A2P_WAIT"), cnt("SIGMA_A2P_WAIT"));
      app_log(level, "{0}    - node reduce-scatter+add:  {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_A2P_REDUCE"), cnt("SIGMA_A2P_REDUCE"));
      app_log(level, "{0}  - Final reduce (ΔΣ):          {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_FINAL_REDUCE"), cnt("SIGMA_FINAL_REDUCE"));
      app_log(level, "{0}    - of which wait for the slowest pool: {1:8.3f} sec", indent, sec("SIGMA_FINAL_WAIT"));
      app_log(level, "{0}  - Pair recovery (ΔΣ):        {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_PAIR_RECOVER"), cnt("SIGMA_PAIR_RECOVER"));
      app_log(level, "{0}  - Div correction:             {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_DIV_CORR"), cnt("SIGMA_DIV_CORR"));
    }

    /// Log the per-rank time of Σ's loop over its τ points (up to the wait for the other pools), its FT and its
    /// Aux->Primary part, each with the slowest and fastest host. Called by lr_driver's timer print; collective over comm.
    static void print_pool_times(mpi3::communicator& comm, std::initializer_list<lr_gw*> solvers) {
      auto sec = [&](const char* key) {
        double v = 0.0;
        for (auto* o : solvers) if (o) v += o->_Timer.elapsed(key);
        return v;
      };
      utils::log_pool_times(comm, "LR Sigma pool loop", sec("SIGMA_POOL_LOOP"));
      utils::log_pool_times(comm, "  of it FT (k<->R)", sec("SIGMA_FT_R"));
      utils::log_pool_times(comm, "  of it Aux->Primary", sec("SIGMA_AUX_TO_PRIM"));
    }

    private:
      response_stars const* _stars = nullptr;
      ibz_G_map_t const* _ibz_G_map = nullptr;
      star_character _character;
      std::optional<response_pairs> _spatial;
      nda::array<double, 1> _q_pert;
      std::string _div_treatment;     // "ignore_g0" or a "gygi" variant; the equilibrium head of ΔΣ term 1 (ΔG with W_c)
      std::string _div_response;      // the response head Δε⁻¹ of ΔΣ term 2 (G with ΔW)
      bool _kpq_map_initialized = false;
      nda::array<int, 1> _kpq_map;   // k → k+q_pert mapping (full BZ); identity for q_pert=0
      utils::TimerManager _Timer;

      // Cached per-run setup for _eval_sigma_Rspace, built lazily on the first
      // call by _setup_workspace and reused across SCF iterations (comm split +
      // node split inside make_mpi_context are collective; shm windows are
      // expensive to recreate). The work buffers _dG_skPQ, _dSigma_skPQ and the Y and C arrays
      // of _a2p are kept with response stars only; otherwise each
      // _eval_sigma_Rspace allocates and frees them. The τ-dist is fixed for
      // the solver's lifetime. The guard is keyed on the (do_term1, do_term2)
      // combination, not a bare bool: the term2-only buffers (_fft_q, _sf_qR) are built only when do_term2 is set, so reusing a workspace built
      // for a different term combination would dereference an empty optional.
      // _setup_workspace aborts loudly if asked to reuse under different flags.
      // Member order matters: the darray buffers store a pointer to _tau_comm,
      // and the shm arrays reference _tau_mpi — both must outlive (= be declared
      // before) them.
      using sArr_2D_t = math::shm::shared_array<nda::array_view<ComplexType, 2>>;
      using dArr_loc_4D_t = memory::darray_t<memory::array<HOST_MEMORY, ComplexType, 4>, mpi3::communicator>;
      bool _setup_done = false;
      bool _setup_term1 = false, _setup_term2 = false;
      std::optional<mpi3::communicator> _tau_comm;
      std::optional<utils::mpi_context_t<mpi3::communicator>> _tau_mpi;
      // Set if every τ pool is inside one node, the nodes have equal sizes and the τ points of a node are one range [first, last)
      // of the W τ grid (the range of this rank's node): the node's ΔΣ slabs are then complete once its pools have finished, and
      // _complete_sigma_over_nodes gathers them instead of summing the arrays
      std::optional<std::array<long, 2>> _sigma_node_t_range;
      bool _defer_gather = false;   // true: the caller completes ΔΣ over the nodes (defer_sigma_gather)
      std::optional<math::shm::shared_array<nda::array_view<ComplexType,3>>> _field_slab;
      std::optional<math::shm::shared_array<nda::array_view<ComplexType,3>>> _w_slab;
      std::optional<bool> _dW_tile_is_local;   // response_stars::local_W of the ΔW tiles; unset until the first call that needs it
      std::optional<dArr_loc_4D_t> _dG_skPQ;      // ΔG^{aux}(s,k,P,Q) of term 1, only without response stars
      std::optional<dArr_loc_4D_t> _dSigma_skPQ;   // ΔΣ^{aux}(s,k,P,Q); with response stars on the representative slots of k
      std::optional<sArr_2D_t> _sf_Rk, _sf_kR, _sf_qR;
      // Blocked-FFT k<->R transforms; COQUI_DEBUG_GEMM_FT=1 leaves these
      // empty and uses the gemm path (coefficient matrices above) instead.
      std::optional<math::fft::fft_kR_t> _fft_k, _fft_q;
      // tr_pairing: the active (P,Q) blocks of this rank's tile (built by _setup_workspace) and, per k, the
      // sewing X(-k) = conj(X(k)) T_k and the pairs {k, -k-q_pert} (both built by _setup_workspace)
      bool _tr_pairing = false;
      std::optional<pivot_pair_mask_t> _pair_mask;
      nda::array<ComplexType, 3> _tr_sewing_kij;
      std::vector<char> _tr_sewing_identity;   // T_k = 1 to a relative 1e-13, per k
      utils::tr_pair_map_t _tr_pairs;      // pairs {k, -k-q_pert}
      // Aux→Primary projection of the (P,Q) tile (built at the first τ), and the row groups of the tile it contracts
      std::optional<solvers::thc_solver_comm::two_stage_a2p_t> _a2p;
      std::vector<pivot_pair_mask_t::a2p_group_t> _a2p_groups;

      /// Build _a2p and _a2p_groups at the first τ of _eval_sigma_Rspace (collective on _tau_comm; see the definition).
      void _init_a2p(thc_reader_t& thc, long np_Q, long P_origin, long Q_origin, long NP_loc, long NQ_loc, long nkpts,
                     sArrv_5D_t const& sDeltaSigma_tskij);

      /// Initialize _kpq_map from THC's mean-field k-points (lazy, once)
      void _init_kpq_map(thc_reader_t& thc);

      /**
       * Build the cached per-run workspace (tau subcommunicator, shm windows,
       * FT coefficients / FFT objects) on the first call. PQ grid/block and
       * t_origin are read from dW_ref (term1: t,R,P,Q layout; term2: t,q,P,Q layout).
       */
      void _setup_workspace(thc_reader_t& thc, dArr_4D_t const* dW_ref,
                            bool do_term1, bool do_term2,
                            long ns, long n_resp);

      /**
       * R-space convolution workhorse: ΔΣ = -ΔG⊙W - G⊙ΔW.
       *
       * Handles all three modes via null/non-null pointers:
       *   Term 1 only: DeltaG + dW non-null, G + dDeltaW null
       *   Term 2 only: G + dDeltaW non-null, DeltaG + dW null
       *   Both fused:  all non-null
       *
       * Merges both τ halves (forward + backward) in a single call.
       * Term 1's W is always R-space (t,R,P,Q); term 2's ΔW is always
       * q-space (t,q,P,Q) with per-tau q→R FT. Both share one τ-dist, so a
       * τ-slice of either is one contiguous local block.
       *
       * @param DeltaG_tskij   - [INPUT] LR Green's function (term 1), or nullptr
       * @param dW_tRPQ        - [INPUT] W_c in R-space (lr_W_tR), or nullptr
       * @param G_tskij        - [INPUT] Unperturbed Green's function (term 2), or nullptr
       * @param dDeltaW_tqPQ   - [INPUT] ΔW in q-space (t,q,P,Q), or nullptr
       */
      void _eval_sigma_Rspace(
          sArrv_5D_t& sDeltaSigma_tskij,
          thc_reader_t& thc,
          const nda::array_view<ComplexType, 5>* DeltaG_tskij,
          lr_W_tR const* dW_tRPQ,
          const nda::array_view<ComplexType, 5>* G_tskij,
          dArr_4D_t* dDeltaW_tqPQ,
          const lr_ibc_DeltaX* ibc = nullptr,
          const lr_G_R_cache* dG_tsRPQ = nullptr,
          const lr_G_R_cache* dG_mtau_tsRPQ = nullptr,
          const lr_G_R_cache* forward = nullptr,
          const lr_G_R_cache* backward = nullptr, std::optional<lr_node_W> dW_node = {});

      /**
       * Build the sewing matrices T_k of X(-k) = conj(X(k)) T_k (X the THC collocation matrix, least squares over
       * the pivots; T_k = 1 where the equality holds exactly) and the k maps of the TR pairing. Called once by
       * _setup_workspace when tr_pairing is set. Aborts if the fit residual exceeds 1e-8 (relative L2), i.e. if
       * the band window cuts a degenerate multiplet differently at k and -k.
       */
      void _init_tr_sewing(thc_reader_t& thc);

      /**
       * Abort unless ΔG(k) = conj(T_{k+q}) ΔG(-k-q)^T T_k^T (relative L2 < 1e-4) on two τ slices: the tr_pairing
       * recovery of ΔΣ is valid only for a time-reversal-even ΔG. Called by _eval_sigma_Rspace for term 1 when
       * tr_pairing is set, so the component drivers, which take an arbitrary ΔG, cannot return a silently
       * symmetrized ΔΣ.
       */
      void _check_tr_even_DeltaG(const nda::array_view<ComplexType, 5>& DeltaG_tskij);

      /**
       * Recover the full band-space ΔΣ from the pair-masked one, in place on the node-replicated array (after the
       * node all_reduce): with A(k) = X(k+q)† [M ⊙ ΔΣ^aux(k)] X(k) the masked projection,
       *   ΔΣ(k) = A(k) + conj(T_{k+q}) A(-k-q)^T T_k^T   (T_k of _init_tr_sewing; = A(k) + A(-k-q)^T for T = 1).
       * Split over the node's ranks by (τ, s, pair {k, -k-q}); every node does all of ΔΣ.
       */
      void _recover_pair_masked_sigma(sArrv_5D_t& sDeltaSigma_tskij);

      /**
       * Complete the node-replicated ΔΣ(τ) after every τ pool of a node wrote its slabs (only if _sigma_node_t_range is set): the node holds the
       * forward slabs it_out = [t0, t1) of the first half of the W grid and the reflected slabs nt-1-it_out of those below nt/2, all
       * finished and disjoint from the other nodes' slabs. Rank r of the node allgathers its chunk of these two element ranges with
       * rank r of the other nodes (allgatherv_ranges_in_place), which moves half of what summing the arrays does.
       * Called by every rank at the end of _eval_sigma_Rspace; collective on the internode communicators.
       */
      void _complete_sigma_over_nodes(sArrv_5D_t& sDeltaSigma_tskij);

      /**
       * LR-aware divergence correction: ΔΣ^div = factor · S(k+q) · ΔG · S(k)
       *
       * For q_pert≠0, the left and right overlap matrices use different k:
       *   S_L(k) = S(k+q_pert)
       *   S_R(k) = S(k)
       * At q_pert=0, S_L = S_R = S(k).
       */
      void _sigma_div_correction(
          sArrv_5D_t& sDeltaSigma_tskij,
          const nda::array_view<ComplexType, 5>& DeltaG_tskij,
          const nda::array_view<ComplexType, 4>& S_skij,
          thc_reader_t& thc,
          const nda::array<ComplexType, 1>& eps_inv_head,
          bool is_unpert_G = false);

    }; // lr_gw
  } // solvers
} // methods

#endif //COQUI_LR_GW_HPP
