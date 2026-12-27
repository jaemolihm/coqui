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


#ifndef COQUI_LR_HF_HPP
#define COQUI_LR_HF_HPP

#include <initializer_list>
#include <optional>

#include "utilities/Timer.hpp"
#include "IO/app_loggers.h"

#include "utilities/mpi_context.h"
#include "mean_field/MF.hpp"
#include "numerics/shared_array/nda.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/fft/fft_kR.hpp"
#include "methods/ERI/detail/concepts.hpp"
#include "methods/ERI/response_stars.hpp"
#include "methods/HF/thc_solver_comm.hpp"
#include "methods/SCF/lr_ibc.hpp"
#include "utilities/lr_utils.hpp"

namespace methods {
namespace solvers {

/**
 * @class lr_hf
 * @brief Handler for computing Linear Response Fock matrix from LR density matrix
 *
 * This class computes the LR Fock matrix (ΔF) from the LR density matrix (ΔDm):
 *
 *   ΔF(k) = ΔJ(k) + ΔK(k)
 *
 * where:
 *   - ΔJ: LR Hartree (Coulomb) contribution
 *   - ΔK: LR Exchange contribution
 *
 * For q=0 perturbations, ΔF represents the (k, k) block.
 * For q≠0 perturbations, ΔF represents the (k+q, k) block.
 *
 * The LR Hartree term is:
 *   ΔJ_ij(k) = Σ_k' V(q=0) · ΔDm(k')_ii · δ_{ij}
 *
 * The LR Exchange term is:
 *   ΔK_ij(k) = -Σ_k' V(k-k'+q) · ΔDm_ij(k')
 */
struct lr_hf_U_cache {
  nda::array<ComplexType, 2> Vq_PQ;
  bool Vq_ready = false;
  nda::array<ComplexType, 3> U_bare_RPQ;
  bool U_bare_ready = false;
  nda::array<ComplexType, 3> U_hsex_RPQ;
  bool U_hsex_ready = false;
};

/// Representative-lift workspace of lr_hf: the pair maps of the local (P,Q) tile and the node-shared slab of the representative lift. One driver
/// phase owns one, shared by its two lr_hf objects (operator, preconditioner), which evaluate one after the other and have the same
/// symmetry stars and tile; each evaluation consumes the lifted pairs before it returns.
struct lr_hf_star_cache {
  std::optional<response_pairs> spatial;
  std::optional<math::shm::shared_array<nda::array_view<ComplexType, 3>>> star_slab;
  response_stars const* stars = nullptr;   // stars and tile (P_origin, NP_loc, Q_origin, NQ_loc) that `spatial` was built for
  std::array<long, 4> tile{};
  std::optional<thc_solver_comm::two_stage_a2p_t> a2p;   // Aux->Primary of the compact ΔF_PQ tile at the representatives
};

class lr_hf {
public:
  /// Response stars of the solve and the law of its perturbation on them (nullptr: no stars, `character` unused)
  void set_stars(response_stars const* stars, star_character const& character) {
    _stars = stars;
    _character = character;
  }
  void set_shared_U_cache(lr_hf_U_cache* cache) { _shared_U = cache; }
  /// Optional: share the representative-lift workspace with another lr_hf of the same stars and tile (see lr_hf_star_cache). Not owned.
  void set_shared_star_cache(lr_hf_star_cache* cache) { _shared_star = cache; }

  using mpi_context_t = utils::mpi_context_t<mpi3::communicator>;
  template<nda::Array Array_base_t>
  using sArray_t = math::shm::shared_array<Array_base_t>;
  template<nda::MemoryArray local_Array_t>
  using dArray_t = math::nda::distributed_array<local_Array_t, mpi3::communicator>;
  template<int N>
  using shape_t = std::array<long, N>;
  using Array_view_4D_t = nda::array_view<ComplexType, 4>;

  /**
   * @brief Constructor
   *
   * @param mpi        - [INPUT] MPI context
   * @param MF         - [INPUT] Mean-field object (non-owning pointer, caller manages lifetime)
   * @param q_vec      - [INPUT] Perturbation wavevector in crystal coordinates (3,)
   * @param hf_div_treatment - [INPUT] Divergence treatment of the ground-state HF
   *                   exchange ("gygi" or "ignore_g0"). Gates the Madelung K
   *                   correction exactly as hf_t does, so ΔF matches how the
   *                   unperturbed Fock was built; the caller reads it from the
   *                   checkpoint.
   */
  lr_hf(std::shared_ptr<mpi_context_t> mpi,
        const mf::MF* MF,
        nda::array<double, 1> const& q_vec,
        std::string hf_div_treatment = "gygi");

  lr_hf(lr_hf const&) = delete;
  lr_hf(lr_hf &&) = default;
  lr_hf & operator=(const lr_hf &) = delete;
  lr_hf & operator=(lr_hf &&) = delete;

  ~lr_hf() = default;

  using dArray_4D_t = dArray_t<nda::array<ComplexType, 4>>;
  using dArray_3D_t = dArray_t<nda::array<ComplexType, 3>>;

  /**
   * Static screened-exchange (HSEX) kernel: the exchange channel contracts
   * W(iν=0) = V + W_c(iν=0) in place of the bare V.
   *
   * The q→0 head rides along: the aux-basis arrays carry no G=0 component, so
   * the head enters as a separate Madelung term, and the one W(iν=0) needs is
   * -madelung·ε⁻¹(iν=0) — the same decomposition lr_gw uses, where bare
   * exchange contributes -madelung·1 and Σ_c contributes -madelung·(ε⁻¹-1).
   * `head_factor` carries that ε⁻¹(iν=0).
   */
  struct hsex_kernel_t {
    /// W_c(q, iν=0), (nq, NP, NP) on utils::lr_aux_kernel_pgrid(comm.size()).
    const dArray_3D_t* Wc0_qPQ;
    /// ε⁻¹(iν=0), the scale of the exchange Madelung term.
    double head_factor;
  };

  /**
   * @brief Compute LR Fock matrix from LR density matrix using THC-ERI
   *
   * Computes: ΔF(k) = ΔJ(k) + ΔK(k)
   *
   * The mean field is a full-BZ one. With response stars (set_stars) ΔF and ΔDm hold the k representatives of the stars, in slot
   * order, in place of the IBZ k points.
   *
   * @param sDeltaF_skij     - [OUTPUT] LR Fock matrix (ns, nk_ibz, nb, nb)
   * @param sDeltaDm_skij    - [INPUT] LR density matrix (ns, nk_ibz, nb, nb)
   * @param thc              - [INPUT] THC-ERI handler
   * @param S_skij           - [INPUT] Overlap matrix (ns, nk_ibz, nb, nb)
   * @param compute_hartree  - [INPUT] Whether to compute Hartree term (default: true)
   * @param compute_exchange - [INPUT] Whether to compute Exchange term (default: true)
   * @param DeltaF_PQ_out    - [OUTPUT] If non-null, a replicated copy of ΔF in
   *                           aux (PQ) basis, captured before the band-basis IBC
   *                           correction is added. Consumed by the Python phonon
   *                           post-processors (ΔΔF_ibc T1 term).
   * @param compute_xc       - [INPUT] Add the semilocal xc kernel to the direct
   *                           channel, i.e. use (V + Vxc)(q) in ΔJ. Requires a
   *                           THC carrying Vxc and compute_exchange = false; see
   *                           thc_lr_hf for why it cannot reach ΔK.
   * @param hsex             - [INPUT] Static screened exchange. Non-null replaces
   *                           the exchange kernel V(q) by V(q) + W_c(q, iν=0),
   *                           i.e. ΔK = -ΔDm ⊙ W(iν=0). The direct (ΔJ) channel
   *                           is untouched.
   * @param exclude_hartree_head - [INPUT] Use V̄(q) = V(q) - v(q)/Ω conj(h_P) h_Q
   *                           in ΔJ, i.e. drop the G = 0 term of v(q+G) from the
   *                           Hartree kernel (h = thc.basis_head() at q). The
   *                           removed plane wave is that of the THC's q image
   *                           MF->Qpts(q_ibz_idx), and h is used as stored (zero
   *                           h removes nothing). Exchange and the HSEX kernel keep
   *                           the full V. No-op at q = Γ, where the THC carries no
   *                           G = 0 term. Assumes a bare-Coulomb THC, v(q) = 4π/|q|².
   */
  template<nda::MemoryArray AF_t>
  void evaluate(sArray_t<AF_t>& sDeltaF_skij,
                const sArray_t<AF_t>& sDeltaDm_skij,
                THC_ERI auto& thc,
                const nda::MemoryArrayOfRank<4> auto& S_skij,
                bool compute_hartree = true,
                bool compute_exchange = true,
                const lr_ibc_DeltaX* ibc = nullptr,
                const nda::array_view<ComplexType, 3>* DeltaV_qPQ = nullptr,
                const nda::array<ComplexType, 4>* Dm_skij_unpert = nullptr,
                nda::array<ComplexType, 4>* DeltaF_PQ_out = nullptr,
                bool compute_xc = false,
                const hsex_kernel_t* hsex = nullptr,
                bool exclude_hartree_head = false);

  /// Print the LR HF timer block (header + total + subclocks) at log level `level`.
  inline void print_timers(int level = 2) {
    app_log(level, "\n  LR_HF timers");
    app_log(level, "  ------------");
    app_log(level, "    LR Fock eval:                   {0:8.3f} sec  {1:4d} calls", _Timer.elapsed("LR_HF"), _Timer.number_of_calls("LR_HF"));
    print_subclocks(level, "    ");
    app_log(level, "");
  }

  /// Print only the component clocks, each line prefixed by `indent`.
  /// Embedded (with deeper indent) in lr_driver's final hierarchical report.
  inline void print_subclocks(int level, const std::string& indent) {
    print_subclocks_all(level, indent, {this});
  }

  /// Print one ΔF component table summed over every instance in `solvers`
  /// (nulls ignored), each line prefixed by `indent`.
  ///
  /// A preconditioned run evaluates ΔF on two instances — the operator's and the
  /// preconditioner's — so summing them keeps one table. Static rather than a
  /// member, so that a null instance is simply skipped.
  static void print_subclocks_all(int level, const std::string& indent,
                                  std::initializer_list<lr_hf*> solvers) {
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
    app_log(level, "{0}  - Misc (init/cleanup):        {1:8.3f} sec  {2:4d} calls", indent, sec("MISC"), cnt("MISC"));
    app_log(level, "{0}  - Alloc:                      {1:8.3f} sec  {2:4d} calls", indent, sec("ALLOC"), cnt("ALLOC"));
    app_log(level, "{0}  - Z fetch (U(q)):             {1:8.3f} sec  {2:4d} calls", indent, sec("Z_FETCH"), cnt("Z_FETCH"));
    app_log(level, "{0}  - Primary->Aux:               {1:8.3f} sec  {2:4d} calls", indent, sec("PRIM_TO_AUX"), cnt("PRIM_TO_AUX"));
    app_log(level, "{0}  - U(q)->U(R) FT:              {1:8.3f} sec  {2:4d} calls", indent, sec("UQ_TO_UR"), cnt("UQ_TO_UR"));
    app_log(level, "{0}  - Pair orbit maps:            {1:8.3f} sec  {2:4d} calls", indent, sec("PAIR_ORBITS"), cnt("PAIR_ORBITS"));
    app_log(level, "{0}  - Coulomb (J):                {1:8.3f} sec  {2:4d} calls", indent, sec("COULOMB"), cnt("COULOMB"));
    app_log(level, "{0}  - Exchange (K):               {1:8.3f} sec  {2:4d} calls", indent, sec("EXCHANGE"), cnt("EXCHANGE"));
    app_log(level, "{0}  - k<->R FT (within the above):{1:8.3f} sec  {2:4d} calls", indent, sec("FT_R"), cnt("FT_R"));
    app_log(level, "{0}  - Aux->Primary:               {1:8.3f} sec  {2:4d} calls", indent, sec("AUX_TO_PRIM"), cnt("AUX_TO_PRIM"));
    // The Aux->Primary sub-clocks of the representative lift (A2P_*) and of the dense path (SIGMA_A2P_*): a group is printed if its path ran
    if (cnt("A2P_Y_GEMM") > 0) {
      app_log(level, "{0}    - Y = ΔF_PQ X(Q):           {1:8.3f} sec  {2:4d} calls", indent, sec("A2P_Y_GEMM"), cnt("A2P_Y_GEMM"));
      app_log(level, "{0}    - Y reduce over the P row:  {1:8.3f} sec  {2:4d} calls", indent, sec("A2P_Y_REDUCE"), cnt("A2P_Y_REDUCE"));
      app_log(level, "{0}    - C = X(P)^† Y:             {1:8.3f} sec  {2:4d} calls", indent, sec("A2P_C_GEMM"), cnt("A2P_C_GEMM"));
      app_log(level, "{0}    - C node reduce-scatter+add:{1:8.3f} sec  {2:4d} calls", indent, sec("A2P_C_REDUCE"), cnt("A2P_C_REDUCE"));
    }
    if (cnt("SIGMA_A2P_GEMM") > 0) {
      app_log(level, "{0}    - GEMM:                     {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_A2P_GEMM"), cnt("SIGMA_A2P_GEMM"));
      app_log(level, "{0}    - node reduce-scatter+add:  {1:8.3f} sec  {2:4d} calls", indent, sec("SIGMA_A2P_REDUCE"), cnt("SIGMA_A2P_REDUCE"));
    }
    app_log(level, "{0}  - Final reduce (ΔF):          {1:8.3f} sec  {2:4d} calls", indent, sec("FINAL_REDUCE"), cnt("FINAL_REDUCE"));
    app_log(level, "{0}  - Madelung correction:        {1:8.3f} sec  {2:4d} calls", indent, sec("MADELUNG"), cnt("MADELUNG"));
  }

private:
  response_stars const* _stars = nullptr;
  star_character _character;
  lr_hf_star_cache* _shared_star = nullptr;   // representative-lift workspace shared with the other lr_hf of the driver, required with response stars; non-owning
  std::shared_ptr<mpi_context_t> _mpi;
  const mf::MF* _MF;

  int _nkpts;
  int _nkpts_ibz;
  int _npol;

  nda::array<double, 1> _q_vec;     // Perturbation wavevector (3,)
  nda::array<int, 1> _kpq_map;      // k → k+q index mapping in full BZ (nkpts,)
  bool _is_q_gamma;                 // True if q is approximately zero

  long _q_ibz_idx;                  // IBZ index of perturbation q-vector (for V(q) lookup)
  nda::array<int, 1> _kpq_ibz_map;  // IBZ k → IBZ k+q mapping (nkpts_ibz,)
  nda::array<bool, 1> _kpq_ibz_trev; // Whether k+q reaches its IBZ rep via time-reversal

  std::string _hf_div_treatment;    // "gygi" or "ignore_g0"; gates the Madelung K correction

  // Blocked-FFT k<->R transforms over kpts / Qpts; empty on the gemm path
  // (COQUI_DEBUG_GEMM_FT) and at a single k-point. Members because each
  // caches its FFTW_MEASURE plans across calls.
  std::optional<math::fft::fft_kR_t> _fft_k, _fft_q;
  // k<->R transforms by FFT (_fft_k/_fft_q) rather than by gemm.
  bool _use_fft = false;

  utils::TimerManager _Timer;

  // --- Data cached across evaluate() calls ---------------------------------
  // lr_hf is constructed per (q, THC handler) and lives for the whole LR SCF, so
  // the Coulomb kernel is the same on every call — including its HSEX form, since
  // one instance is only ever handed one `hsex` kernel. Fetching and transforming it
  // once is the trade the ground-state Fock build makes with thc.dZ(..., use_cache), and the
  // caches die with the solver at the end of the run.
  //
  // Filled on first use rather than at construction: lr_hf never holds thc (it is
  // a template parameter of evaluate), and which of the three a run touches
  // depends on the per-call channel flags — V(q) only in the direct channel, U(R)
  // only in the exchange channel, Vxc only when compute_xc.

  bool _Vq_cached = false;
  nda::array<ComplexType, 2> _Vq_PQ;      // V(q)_PQ tile at _q_ibz_idx
  bool _Vxc_q_cached = false;
  nda::array<ComplexType, 2> _Vxc_q_PQ;   // Vxc(q)_PQ tile at _q_ibz_idx
  bool _U_RPQ_cached = false;
  nda::array<ComplexType, 3> _U_RPQ;      // U(R)_PQ, exchange channel
  lr_hf_U_cache* _shared_U = nullptr;     // Optional cross-phase U(R)/V(q) cache (non-owning, zero copy)

  /// Fill `Uq_PQ` with the direct-channel kernel V(q) (+ Vxc(q) when compute_xc,
  /// with the G = 0 term of V removed when exclude_hartree_head) on the
  /// (P_rng, Q_rng) tile, fetching and caching the blocks on first use.
  void build_Uq_PQ(THC_ERI auto& thc, int np_P, int np_Q,
                   nda::range P_rng, nda::range Q_rng, bool compute_xc,
                   bool exclude_hartree_head,
                   nda::array<ComplexType, 2>& Uq_PQ);

  /**
   * @brief Internal THC-based LR-HF implementation
   *
   * @param exclude_hartree_head - [INPUT] see evaluate().
   */
  template<nda::MemoryArray AF_t>
  void thc_lr_hf(const sArray_t<AF_t>& sDeltaDm_skij,
                 sArray_t<AF_t>& sDeltaF_skij,
                 THC_ERI auto& thc,
                 bool compute_hartree,
                 bool compute_exchange,
                 const lr_ibc_DeltaX* ibc = nullptr,
                 const nda::array_view<ComplexType, 3>* DeltaV_qPQ = nullptr,
                 const nda::array<ComplexType, 4>* Dm_skij_unpert = nullptr,
                 nda::array<ComplexType, 4>* DeltaF_PQ_out = nullptr,
                 bool compute_xc = false,
                 const hsex_kernel_t* hsex = nullptr,
                 bool exclude_hartree_head = false);

  /**
   * @brief Hartree-only LR Fock, exploiting that ΔF is diagonal in the THC
   *        auxiliary basis and independent of (s,k).
   *
   * The dense path builds the full ΔDm_PQ(k), Fourier transforms it k→R and
   * transforms a full ΔF_PQ(k) back, but the Hartree channel reads only the P == Q
   * diagonal at R = 0 and writes back an operator that is δ_PQ times a k-independent
   * vector. This routine evaluates that contraction directly:
   *
   *   n_P   = (factor/nk) Σ_(s,k,p) diag_P[ X_p(k+q) ΔDm(k) X_p(k)† ]
   *   ΔJ_P  = Σ_Q [V(q) + Vxc(q)]_PQ n_Q
   *   ΔF_ij(k) = Σ_(p,P) conj(X_p(k+q)_Pi) ΔJ_P X_p(k)_Pj
   *
   * p runs over the npol diagonal polarization blocks, the only ones the direct
   * channel sees; ΔJ_P is common to all of them.
   *
   * The k-average in the first line is what the dense path's k→R transform does at
   * R = 0: k_to_R_coefficients gives f_Rk(0,k) = 1/nk exactly.
   *
   * Numerically equivalent to, but not bit-identical with, the dense path: the P sum
   * is one gemm over the full P range instead of a tiled MPI reduction, and the k sum
   * applies the same weights in a different order.
   *
   * Selected by thc_lr_hf for the Hartree-only case with no IBC and no δV; every other
   * configuration takes the dense branch, which stays the reference implementation. Extending it to IBC (three more row dots, one per DeltaX term) or
   * to δV (one more cached diagonal) is mechanical, and worth doing only if such a
   * configuration ever shows up in a profile.
   *
   * @param exclude_hartree_head - [INPUT] see evaluate().
   */
  template<nda::MemoryArray AF_t>
  void thc_lr_hartree_only(const sArray_t<AF_t>& sDeltaDm_skij,
                           sArray_t<AF_t>& sDeltaF_skij,
                           THC_ERI auto& thc,
                           nda::array<ComplexType, 4>* DeltaF_PQ_out,
                           bool compute_xc,
                           bool exclude_hartree_head);

  /**
   * @brief LR finite-size correction for K based on "PRB 80, 085114(2009)"
   *
   * Computes: ΔDelta_ij = -madelung * S(k+q)_ia * ΔDm_ab * S(k)_bj
   *
   * @param sDeltaF_skij - [OUTPUT] LR Fock matrix (accumulated)
   * @param DeltaDm_skij - [INPUT] LR density matrix
   * @param S_skij       - [INPUT] Overlap matrix
   * @param madelung     - [INPUT] Madelung constant
   */
  template<nda::MemoryArray AF_t>
  void LR_HF_K_correction(sArray_t<AF_t>& sDeltaF_skij,
                          const nda::MemoryArrayOfRank<4> auto& DeltaDm_skij,
                          const nda::MemoryArrayOfRank<4> auto& S_skij,
                          double madelung);

};

} // namespace solvers
} // namespace methods

#endif // COQUI_LR_HF_HPP
