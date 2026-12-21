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


#include "methods/HF/lr_hf.hpp"
#include "methods/HF/lr_thc_comm.hpp"
#include "methods/HF/thc_solver_comm.hpp"
#include "methods/ERI/thc_reader_t.hpp"

#include "nda/nda.hpp"
#include "nda/blas.hpp"
#include "numerics/gemm_guard.hpp"
#include "numerics/shared_array/reduce_representatives.hpp"

#include <numbers>

using thc_reader_t = methods::thc_reader_t;

namespace methods {
namespace solvers {

lr_hf::lr_hf(std::shared_ptr<mpi_context_t> mpi,
             const mf::MF* MF,
             nda::array<double, 1> const& q_vec,
             std::string hf_div_treatment)
    : _mpi(mpi),
      _MF(MF),
      _nkpts(MF->nkpts()),
      _nkpts_ibz(MF->nkpts_ibz()),
      _npol(MF->npol()),
      _q_vec(q_vec),
      _kpq_map(_nkpts),
      _hf_div_treatment(std::move(hf_div_treatment)),
      _Timer() {

  // hf_t coerces because it takes user input; here the value is read back from the
  // checkpoint, already normalized by hf_t. Anything else means the stash was not
  // written by hf_t, and silently defaulting would make ΔF and F disagree on the
  // divergence correction.
  utils::check(_hf_div_treatment == "ignore_g0" or _hf_div_treatment == "gygi",
               "lr_hf: hf_div_treatment must be \"ignore_g0\" or \"gygi\", got \"{}\".",
               _hf_div_treatment);
  utils::check(_nkpts == _nkpts_ibz,
               "lr_hf: symmetry-reduced k-points are not supported (nkpts = {}, "
               "nkpts_ibz = {}).", _nkpts, _nkpts_ibz);

  // Compute k+q mapping
  auto kpts_crys = MF->kpts_crystal();
  utils::calculate_kpq_map(kpts_crys, _q_vec, _kpq_map);

  // Check if q is approximately gamma
  _is_q_gamma = utils::is_q_gamma(_q_vec);

  // Find IBZ index of perturbation q (for V(q) lookup)
  _q_ibz_idx = utils::find_q_ibz_index(kpts_crys, _q_vec, MF->qp_to_ibz());

  // Precompute IBZ k → IBZ k+q mapping (for Madelung correction)
  _kpq_ibz_map.resize(_nkpts_ibz);
  _kpq_ibz_trev.resize(_nkpts_ibz);
  auto ks_to_k = MF->ks_to_k(0);     // IBZ → full BZ (identity symmetry)
  auto kp_to_ibz = MF->kp_to_ibz();   // full BZ → IBZ
  auto kp_trev = MF->kp_trev();       // time-reversal flag per full BZ k
  for (int ik = 0; ik < _nkpts_ibz; ++ik) {
    int ik_full = ks_to_k(ik);
    int ikq_full = _kpq_map(ik_full);
    _kpq_ibz_map(ik) = kp_to_ibz(ikq_full);
    _kpq_ibz_trev(ik) = kp_trev(ikq_full);
  }

  app_log(2, "LR-HF initialized:");
  app_log(2, "  - Perturbation wavevector q = ({:.6f}, {:.6f}, {:.6f})",
          _q_vec(0), _q_vec(1), _q_vec(2));
  app_log(2, "  - q is Gamma point: {}", _is_q_gamma ? "yes" : "no");
  app_log(2, "  - q IBZ index: {}", _q_ibz_idx);

  // k<->R transforms: blocked FFT by default; COQUI_DEBUG_GEMM_FT=1 selects
  // the gemm path with explicit FT coefficients (kept for testing). fft_kR_t
  // aborts on a shifted / non-Monkhorst-Pack mesh and in a build without FFTW.
  _use_fft = (_nkpts != 1 and not utils::debug_gemm_ft());
  if (_use_fft) {
    _fft_k.emplace(MF->kpts(), MF->lattv(), MF->kp_grid());
    _fft_q.emplace(MF->Qpts(), MF->lattv(), MF->kp_grid());
  }
  if (_nkpts != 1)
    app_log(2, "  - k<->R transform: {}", _use_fft ? "FFT" : "gemm (COQUI_DEBUG_GEMM_FT)");

  // Every clock print_subclocks_all reads, including the Aux->Primary sub-clocks
  // that only the dense path starts: elapsed() aborts on an unregistered name.
  for (auto& v : {"LR_HF", "ALLOC", "PRIM_TO_AUX", "COULOMB", "EXCHANGE", "AUX_TO_PRIM",
                  "FINAL_REDUCE", "Z_FETCH", "UQ_TO_UR", "PAIR_ORBITS", "MADELUNG", "MISC", "FT_R",
                  "SIGMA_A2P_ALLOC", "SIGMA_A2P_GEMM", "SIGMA_A2P_REDUCE",
                  "A2P_Y_GEMM", "A2P_Y_REDUCE", "A2P_C_GEMM", "A2P_C_REDUCE"}) {
    _Timer.add(v);
  }
  _mpi->comm.barrier();
}


void lr_hf::build_Uq_PQ(THC_ERI auto& thc, int np_P, int np_Q,
                        nda::range P_rng, nda::range Q_rng, bool compute_xc,
                        bool exclude_hartree_head,
                        nda::array<ComplexType, 2>& Uq_PQ) {
  auto& Vq_buf = _shared_U ? _shared_U->Vq_PQ : _Vq_PQ;
  bool& Vq_ready = _shared_U ? _shared_U->Vq_ready : _Vq_cached;
  if (not Vq_ready) {
    // One (P,Q) tile at the perturbation q, instead of the whole (nq, NP, NP)
    // array redistributed on every call.
    _Timer.start("Z_FETCH");
    Vq_buf = thc.Z(_q_ibz_idx, P_rng, Q_rng, 0, 1, _mpi->comm);
    _Timer.stop("Z_FETCH");
    Vq_ready = true;
  }
  utils::check(Vq_buf.extent(0) == P_rng.size() and Vq_buf.extent(1) == Q_rng.size(),
               "lr_hf: cached V(q) block is ({},{}), expected ({},{}).",
               Vq_buf.extent(0), Vq_buf.extent(1), P_rng.size(), Q_rng.size());

  if (Uq_PQ.shape() != Vq_buf.shape()) Uq_PQ.resize(Vq_buf.shape());
  Uq_PQ() = Vq_buf();

  // Hartree kernel without the G = 0 term of v(q+G) at the THC's q image Q_thc, in this
  // private copy only (the cached V(q) and the exchange path keep the full kernel).
  if (exclude_hartree_head) {
    auto Q_thc = _MF->Qpts(_q_ibz_idx);
    double q2 = Q_thc(0)*Q_thc(0) + Q_thc(1)*Q_thc(1) + Q_thc(2)*Q_thc(2);
    const bool is_gamma = (q2 <= 1e-8);  // the THC has no G = 0 term, so V is already V̄
    if (is_gamma) { // Gamma: nothing to remove
      app_log(2, "  exclude_hartree_head: q = Gamma, the THC Coulomb has no G = 0 term; no-op.");
    } else { // Finite q: name the THC image whose G = 0 term is removed
      app_log(2, "  exclude_hartree_head: q_thc = ({:.6f}, {:.6f}, {:.6f}) a.u., "
              "v(q) = {:.6f}, q_vec = ({:.6f}, {:.6f}, {:.6f}) (crystal).",
              Q_thc(0), Q_thc(1), Q_thc(2), 4.0 * std::numbers::pi / q2,
              _q_vec(0), _q_vec(1), _q_vec(2));
    }
    if (not is_gamma) {
      // Subtract the head (G=G'=0 term) of the bare interaction. thc::intvec_impl
      // (ERI/thc.icc) builds V_PQ(q) = 1/Ω Σ_G Zloc_P(q,G) v(q+G) conj(Zloc_Q(q,G)) and
      // stores h_P = basis_head()(q,P) = conj(Zloc_P(q,G=0)), so the head is
      // v(q)/Ω conj(h_P) h_Q.
      auto h_q = thc.basis_head()(_q_ibz_idx, nda::range::all);
      const double coeff = 4.0 * std::numbers::pi / q2 / _MF->volume();
      for (long iP = 0; iP < P_rng.size(); ++iP) {
        const ComplexType hP_conj = std::conj(h_q(P_rng.first() + iP));
        for (long iQ = 0; iQ < Q_rng.size(); ++iQ)
          Uq_PQ(iP, iQ) -= coeff * hP_conj * h_q(Q_rng.first() + iQ);
      }
    }
  }

  // LR-DFT: the direct channel uses (V + Vxc)(q). Vxc goes into this private copy,
  // read only by the ΔJ gemv — the exchange path works off U(R)_PQ, so the xc
  // kernel structurally cannot reach ΔK. It carries no spin factor of its own: the
  // (ns==1) factor 2 multiplies the density, and QE's dmuxc at nspin_mag=1 is
  // dV_xc/dρ_total, the same structure as v, so it inherits that factor exactly as
  // the Coulomb term does.
  if (compute_xc) {
    if (not _Vxc_q_cached) {
      utils::check(thc.has_Vxc(),
                   "lr_hf: include_xc = true but the THC integrals carry no xc-kernel "
                   "matrix. Rebuild the THC with 'Vxc_file' set (and delete any stale "
                   "THC checkpoint), or set include_xc = false.");
      _Timer.start("Z_FETCH");
      auto dVxc_qPQ = thc.dVxc({1, np_P, np_Q});
      _Timer.stop("Z_FETCH");
      utils::check(dVxc_qPQ.local_range(1).first() == P_rng.first() and
                   dVxc_qPQ.local_range(1).size() == P_rng.size() and
                   dVxc_qPQ.local_range(2).first() == Q_rng.first() and
                   dVxc_qPQ.local_range(2).size() == Q_rng.size(),
                   "lr_hf: Vxc and Coulomb distributions differ.");
      _Vxc_q_PQ = dVxc_qPQ.local()(_q_ibz_idx, nda::ellipsis{});
      _Vxc_q_cached = true;
    }
    Uq_PQ() += _Vxc_q_PQ();
    app_log(2, "  LR-DFT: direct channel uses V(q) + Vxc(q) at q index {}.",
            _q_ibz_idx);
  }
}


template<nda::MemoryArray AF_t>
void lr_hf::evaluate(sArray_t<AF_t>& sDeltaF_skij,
                     const sArray_t<AF_t>& sDeltaDm_skij,
                     THC_ERI auto& thc,
                     const nda::MemoryArrayOfRank<4> auto& S_skij,
                     bool compute_hartree,
                     bool compute_exchange,
                     const lr_ibc_DeltaX* ibc,
                     const nda::array_view<ComplexType, 3>* DeltaV_qPQ,
                     const nda::array<ComplexType, 4>* Dm_skij_unpert,
                     nda::array<ComplexType, 4>* DeltaF_PQ_out,
                     bool compute_xc,
                     const hsex_kernel_t* hsex,
                     bool exclude_hartree_head) {
  _Timer.start("LR_HF");
  app_log(3, "Evaluating LR Fock matrix (ΔF from ΔDm):");
  app_log(3, "  - Compute Hartree (ΔJ): {}", compute_hartree ? "yes" : "no");
  app_log(3, "  - Compute Exchange (ΔK): {}", compute_exchange ? "yes" : "no");
  app_log(3, "  - Static screened exchange: {}", hsex ? "yes" : "no");
  app_log(3, "  - Semilocal xc kernel in ΔJ: {}", compute_xc ? "yes" : "no");
  app_log(3, "  - Hartree kernel without the G = 0 term: {}", exclude_hartree_head ? "yes" : "no");
  app_log(3, "  - DeltaX correction: {}", ibc ? "yes" : "no");
  app_log(3, "  - DeltaV correction: {}", DeltaV_qPQ ? "yes" : "no");

  // If DeltaV is provided, the unperturbed Dm is required to contract against it.
  // Prefer an explicit Dm_skij_unpert; fall back to ibc->Dm_ab if available.
  const nda::array<ComplexType, 4>* Dm_unpert_for_dV = Dm_skij_unpert;
  if (!Dm_unpert_for_dV && ibc) Dm_unpert_for_dV = ibc->Dm_ab;
  utils::check(!DeltaV_qPQ || Dm_unpert_for_dV,
               "lr_hf::evaluate: DeltaV_qPQ provided but no unperturbed Dm "
               "(pass Dm_skij_unpert or an lr_ibc_DeltaX with Dm_ab set).");

  thc_lr_hf(sDeltaDm_skij, sDeltaF_skij, thc, compute_hartree, compute_exchange,
            ibc, DeltaV_qPQ, Dm_unpert_for_dV, DeltaF_PQ_out, compute_xc, hsex,
            exclude_hartree_head);

  // Add LR finite-size correction for exchange. Under HSEX the contracted
  // kernel is W(iν=0), whose q→0 head is ε⁻¹(iν=0) times the bare one — the
  // same split lr_gw applies to Σ_c (-madelung·(ε⁻¹-1)) on top of exchange's
  // -madelung·1.
  if (compute_exchange) {
    _Timer.start("MADELUNG");
    const double head = hsex ? hsex->head_factor : 1.0;
    LR_HF_K_correction(sDeltaF_skij, sDeltaDm_skij.local(), S_skij,
                       _MF->madelung() * head);
    _Timer.stop("MADELUNG");
  }

  _Timer.stop("LR_HF");
  print_timers(3);  // per-step diagnostics only at verbosity >= 3
}


template<nda::MemoryArray AF_t>
void lr_hf::thc_lr_hf(const sArray_t<AF_t>& sDeltaDm_skij,
                      sArray_t<AF_t>& sDeltaF_skij,
                      THC_ERI auto& thc,
                      bool compute_hartree,
                      bool compute_exchange,
                      const lr_ibc_DeltaX* ibc,
                      const nda::array_view<ComplexType, 3>* DeltaV_qPQ,
                      const nda::array<ComplexType, 4>* Dm_skij_unpert,
                      nda::array<ComplexType, 4>* DeltaF_PQ_out,
                      bool compute_xc,
                      const hsex_kernel_t* hsex,
                      bool exclude_hartree_head) {
  // LR version of hf_t::thc_hf_Xqindep (thc_hf.icc).
  // LR differences: uses lr_thc_comm (left X at k+q, right X at k),
  // V(q) at _q_ibz_idx instead of q=0, and _MF->Qpts() for U FT.
  //
  // δV correction (when DeltaV_qPQ is provided):
  //   - Hartree (δJ): δV at Coulomb q=Γ contracts with Dm_unpert at R=0.
  //   - Fock (δK): R-space Hadamard δV(R) ⊙ Dm_unpert(R).
  using local_Array_4D_t = memory::array<HOST_MEMORY, ComplexType, 4>;
  using math::nda::make_distributed_array;

  long NP = thc.Np();
  long ns = sDeltaDm_skij.shape()[0];
  long npol = _MF->npol();
  long nkpts = _MF->nkpts();
  long nkpts_ibz = _MF->nkpts_ibz();
  utils::check(sDeltaDm_skij.shape()[1] == nkpts_ibz, "Shape mismatch: sDeltaDm_skij");
  utils::check(sDeltaF_skij.shape()[1] == nkpts_ibz, "Shape mismatch: sDeltaF_skij");

  _Timer.start("MISC");
  sDeltaF_skij.set_zero();
  _Timer.stop("MISC");
  if (not compute_hartree and not compute_exchange) return;

  // Hartree-only fast path. Dispatched here rather than at the Hartree branch below
  // so that none of the dense path's (P,Q)-distributed arrays or FT buffers are
  // allocated at all. IBC and δV fall through to the dense branch.
  if (compute_hartree and not compute_exchange and
      ibc == nullptr and DeltaV_qPQ == nullptr) {
    thc_lr_hartree_only(sDeltaDm_skij, sDeltaF_skij, thc, DeltaF_PQ_out, compute_xc,
                        exclude_hartree_head);
    return;
  }

  // Extract unperturbed Dm for primary→aux DeltaX correction
  const nda::array<ComplexType, 4>* Dm_unpert = ibc ? ibc->Dm_ab : nullptr;

  // Determine processor grid
  auto kernel_pgrid = utils::lr_aux_kernel_pgrid(_mpi->comm.size());
  long np_P = kernel_pgrid[1];
  long np_Q = kernel_pgrid[2];
  nda::array<long, 1> R_grid = _MF->kp_grid();

  // Dense k<->R coefficients, gemm path only.
  _Timer.start("ALLOC");
  std::optional<math::shm::shared_array<nda::array_view<ComplexType, 2>>> sf_Rk;
  if (nkpts != 1 and not _use_fft) sf_Rk.emplace(*_mpi, std::array<long, 2>{nkpts, nkpts});
  nda::matrix<ComplexType> buffer;
  _Timer.stop("ALLOC");

  // k -> R in place on each (nk, ncols) slice of A_3D, over Qpts if on_q, else kpts.
  auto k_to_R = [&](auto&& A_3D, bool on_q) {
    _Timer.start("FT_R");
    if (_use_fft) {
      // Using FFT
      auto& fft = on_q ? *_fft_q : *_fft_k;
      for (long s = 0; s < A_3D.extent(0); ++s)
        fft.k_to_R(A_3D(s, nda::ellipsis{}), A_3D(s, nda::ellipsis{}));
    } else {
      // Using slow FT via gemm
      if (on_q)
        utils::k_to_R_coefficients(_mpi->comm, nda::range(nkpts), _MF->Qpts(),
                                   _MF->lattv(), R_grid, *sf_Rk);
      else
        utils::k_to_R_coefficients(_mpi->comm, nda::range(nkpts), _MF->kpts(),
                                   _MF->lattv(), R_grid, *sf_Rk);
      auto f_Rk = sf_Rk->local();
      if (buffer.shape() != shape_t<2>{nkpts, A_3D.extent(2)})
        buffer.resize(shape_t<2>{nkpts, A_3D.extent(2)});
      for (long s = 0; s < A_3D.extent(0); ++s) {
        math::detail::gemm_guarded(f_Rk, A_3D(s, nda::ellipsis{}), buffer);
        A_3D(s, nda::ellipsis{}) = buffer;
      }
    }
    _Timer.stop("FT_R");
  };

  app_log(3, "  LR-HF J/K evaluation:");
  app_log(3, "    - processor grid for ΔDm:  (s, k, P, Q) = ({}, {}, {}, {})\n", 1, 1, np_P, np_Q);

  // The field-lift exchange path (ΔF at the field representatives only, via lift_field_pairs and lr_field_pairs::inverse) holds
  // ΔF_PQ at the representatives and needs no dense ΔDm. It is taken if the exchange channel is on (the Hartree-only branch below is
  // dense) at Γ, without IBC, for one spin and one polarization, with symmetry stars that have fewer representatives than k-points.
  // ΔF_PQ is then compact unless the caller asks for the full array (DeltaF_PQ_out).
  const bool field_lift_possible = (compute_exchange and _stars and _fft_k and _is_q_gamma and !ibc and ns == 1 and npol == 1 and
                                    _stars->k.representatives.size() < size_t(nkpts));
  const bool dDeltaF_compact = field_lift_possible and !DeltaF_PQ_out;   // true: dDeltaF_skPQ holds the representatives only
  const long nk_dDeltaF = dDeltaF_compact ? long(_stars->k.representatives.size()) : nkpts_ibz;

  _Timer.start("ALLOC");
  // ΔDm_skPQ is needed at all k-points in 1st-BZ; the field-lift path only uses its (P,Q) tiling, so it gets one k-point
  auto dDeltaDm_skPQ = make_distributed_array<local_Array_4D_t>(_mpi->comm, {1, 1, np_P, np_Q},
                                                                 {ns, field_lift_possible ? 1 : nkpts, NP, NP});
  auto dDeltaF_skPQ = make_distributed_array<local_Array_4D_t>(_mpi->comm, {1, 1, np_P, np_Q},
                                                                {ns, nk_dDeltaF, NP, NP});
  auto NP_loc = dDeltaDm_skPQ.local_shape()[2];
  auto NQ_loc = dDeltaDm_skPQ.local_shape()[3];
  auto P_origin = dDeltaDm_skPQ.origin()[2];
  auto Q_origin = dDeltaDm_skPQ.origin()[3];
  _Timer.stop("ALLOC");

  // Direct-channel kernel V(q) (+ Vxc(q)) on this rank's tile, cached across calls
  nda::range P_rng(P_origin, P_origin + NP_loc);
  nda::range Q_rng(Q_origin, Q_origin + NQ_loc);
  // Read only by the Hartree (ΔJ) gemvs.
  nda::array<ComplexType, 2> Uq_PQ;
  if (compute_hartree) build_Uq_PQ(thc, np_P, np_Q, P_rng, Q_rng, compute_xc, exclude_hartree_head, Uq_PQ);

  // Accumulate diagonal indices of ΔDm for the Hartree term
  nda::array<ComplexType, 1> DeltaDm_QQ(NP, ComplexType(0.0));
  std::vector<std::pair<long, long>> diag_idx;
  for (long iP = 0; iP < NP_loc; ++iP) {
    long P = iP + P_origin;
    for (long iQ = 0; iQ < NQ_loc; ++iQ) {
      long Q = iQ + Q_origin;
      if (P == Q) diag_idx.push_back({iP, iQ});
    }
  }

  // --- DeltaV correction setup ---
  // When DeltaV_qPQ is supplied, also distribute it (same pgrid as dU_qPQ), FT
  // q→R, and precompute the unperturbed Dm in aux+R space. These feed the
  // new δV·Dm terms in both the Hartree (δJ) and Fock (δK) contractions.
  //
  // δJ_μν += 2 δ_μν Σ_{μ'} δV^{q=Γ}_{μμ'} · Dm^{R=0}_{μ'μ'}
  // δK^k_μν += -Σ_R e^{ikR} δV^R_{μν} · Dm^R_{μν}
  //
  // npol > 1 with DeltaV_qPQ is not yet supported.
  utils::check(!DeltaV_qPQ || npol == 1,
               "lr_hf: DeltaV_qPQ correction not yet implemented for npol > 1.");
  utils::check(!DeltaV_qPQ || Dm_skij_unpert,
               "lr_hf::thc_lr_hf: DeltaV_qPQ provided but Dm_skij_unpert is null.");
  if (DeltaV_qPQ) {
    utils::check(DeltaV_qPQ->shape(0) == nkpts && DeltaV_qPQ->shape(1) == NP &&
                 DeltaV_qPQ->shape(2) == NP,
                 "lr_hf: DeltaV_qPQ shape mismatch: expected ({},{},{}), got ({},{},{})",
                 nkpts, NP, NP,
                 DeltaV_qPQ->shape(0), DeltaV_qPQ->shape(1), DeltaV_qPQ->shape(2));
  }

  // Distributed δV in R-space and unperturbed Dm in aux+R space (only allocated if needed)
  std::optional<memory::darray_t<local_Array_4D_t, mpi3::communicator>> opt_dDm_sRPQ_unpert;
  // DeltaV is replicated on all ranks; we only need the local (P, Q) slab to
  // match dU_qPQ's distribution. Fill a local buffer of shape (nkpts, NP_loc, NQ_loc).
  nda::array<ComplexType, 3> DeltaV_RPQ_loc;  // (nkpts, NP_loc, NQ_loc) after q→R FT
  nda::array<ComplexType, 2> DeltaV_qGamma_PQ;  // (NP_loc, NQ_loc) δV^{q=Γ}_PQ

  // Unperturbed Dm_QQ diagonal at R=0 (global NP)
  nda::array<ComplexType, 1> Dm_QQ_unpert(NP, ComplexType(0.0));

  if (DeltaV_qPQ) {
    _Timer.start("ALLOC");
    // (1) Distribute DeltaV locally: copy the (nkpts, P, Q) slab this rank owns.
    DeltaV_RPQ_loc.resize(nkpts, NP_loc, NQ_loc);
    for (long iq = 0; iq < nkpts; ++iq) {
      for (long iP = 0; iP < NP_loc; ++iP) {
        for (long iQ = 0; iQ < NQ_loc; ++iQ) {
          DeltaV_RPQ_loc(iq, iP, iQ) = (*DeltaV_qPQ)(iq, iP + P_origin, iQ + Q_origin);
        }
      }
    }

    // (1b) Load δV^{q=Γ}_PQ for the δV correction to Hartree term
    nda::array<double, 1> q_gamma_vec({0.0, 0.0, 0.0});
    long q_gamma_full_idx = utils::find_q_full_index(_MF->Qpts(), q_gamma_vec);
    DeltaV_qGamma_PQ.resize(NP_loc, NQ_loc);
    DeltaV_qGamma_PQ() = DeltaV_RPQ_loc(q_gamma_full_idx, nda::ellipsis{});

    // (2) FT DeltaV q→R using the same convention as dU_qPQ in the exchange
    //     path (MF->Qpts() grid).  DeltaV_qPQ is full-BZ q-indexed.
    if (nkpts != 1)
      k_to_R(nda::reshape(DeltaV_RPQ_loc, shape_t<3>{1, nkpts, NP_loc * NQ_loc}), true);
    // DeltaV_RPQ_loc now holds δV^R_PQ (used by the Exchange path).

    // (3) Forward-transform unperturbed Dm to aux (q=0), then FT k→R.
    //     Reuses thc_solver_comm::primary_to_aux (no DeltaX correction — we
    //     want the plain equilibrium Dm_PQ).
    opt_dDm_sRPQ_unpert.emplace(make_distributed_array<local_Array_4D_t>(
        _mpi->comm, {1, 1, np_P, np_Q}, {ns, nkpts, NP, NP}));
    auto& dDm_sRPQ_unpert = *opt_dDm_sRPQ_unpert;

    solvers::thc_solver_comm::primary_to_aux(0, 0, *Dm_skij_unpert, dDm_sRPQ_unpert,
                                             thc, _MF->kp_to_ibz(), _MF->kp_trev());
    if (nkpts != 1)
      k_to_R(nda::reshape(dDm_sRPQ_unpert.local(), shape_t<3>{ns, nkpts, NP_loc * NQ_loc}),
             false);

    // (4) Diagonal of Dm_unpert at R=0, with the same spin factor as DeltaDm_QQ
    double factor = (ns == 1 and npol == 1) ? 2.0 : 1.0;
    auto Dm_unpert_sRPQ_loc = dDm_sRPQ_unpert.local();
    for (long is = 0; is < ns; ++is) {
      for (auto idx : diag_idx)
        Dm_QQ_unpert(idx.first + P_origin) +=
            factor * Dm_unpert_sRPQ_loc(is, 0, idx.first, idx.second);
    }
    _mpi->comm.all_reduce_in_place_n(Dm_QQ_unpert.data(), Dm_QQ_unpert.size(), std::plus<>{});
    _Timer.stop("ALLOC");
  }
  // --- end DeltaV correction setup ---

  // Hartree: n_Q += diag_Q ΔDm(R = 0), the spin sum of one polarization block,
  // read from dDeltaDm_skPQ once it holds R = 0 in row 0.
  auto add_DeltaDm_diag = [&]() {
    double factor = (ns == 1 and npol == 1) ? 2.0 : 1.0;
    auto DeltaDm_sRPQ_loc = dDeltaDm_skPQ.local();
    for (long is = 0; is < ns; ++is) {
      for (auto idx : diag_idx)
        DeltaDm_QQ(idx.first + P_origin) += factor * DeltaDm_sRPQ_loc(is, 0, idx.first, idx.second);
    }
  };
  // Hartree: ΔJ_P = Σ_Q U_PQ n_Q (+ δV^{q=Γ}_PQ · Dm_QQ_unpert), added to the
  // diagonal of dDeltaF_skPQ at every (s, k).
  auto add_DeltaJ = [&]() {
    // MAM: communication not optimized
    dDeltaDm_skPQ.communicator()->all_reduce_in_place_n(DeltaDm_QQ.data(), DeltaDm_QQ.size(), std::plus<>{});
    nda::array<ComplexType, 1> DeltaJ_PP(NP, ComplexType(0.0));
    math::detail::gemv_guarded(Uq_PQ, DeltaDm_QQ(Q_rng), DeltaJ_PP(P_rng));
    if (DeltaV_qPQ) {
      math::detail::gemv_guarded(ComplexType(1.0), DeltaV_qGamma_PQ,
                                 Dm_QQ_unpert(Q_rng),
                                 ComplexType(1.0), DeltaJ_PP(P_rng));
    }
    dDeltaDm_skPQ.communicator()->all_reduce_in_place_n(DeltaJ_PP.data(), DeltaJ_PP.size(), std::plus<>{});

    auto DeltaF_skPQ = dDeltaF_skPQ.local();
    for (long is = 0; is < ns; ++is) {
      for (long ik = 0; ik < DeltaF_skPQ.extent(1); ++ik) {
        for (auto idx : diag_idx) {
          DeltaF_skPQ(is, ik, idx.first, idx.second) += DeltaJ_PP(idx.first + P_origin);
        }
      }
    }
  };

  if (compute_hartree and not compute_exchange) {
    // === HARTREE-ONLY PATH ===

    for (auto ip : nda::range(npol)) {

      _Timer.start("PRIM_TO_AUX");
      lr_thc_comm::primary_to_aux<AF_t>(ip, ip, sDeltaDm_skij.local(), dDeltaDm_skPQ, thc,
                                              _MF->kp_to_ibz(), _MF->kp_trev(), _kpq_map,
                                              ibc, Dm_unpert);
      _Timer.stop("PRIM_TO_AUX");

      _Timer.start("COULOMB");
      // Only ΔDm(R = 0) = 1/nk Σ_k ΔDm(k) is read below; it is formed in row 0.
      if (nkpts != 1) {
        auto DeltaDm_3D = nda::reshape(dDeltaDm_skPQ.local(),
                                       shape_t<3>{ns, nkpts, NP_loc * NQ_loc});
        for (int s = 0; s < ns; ++s) {
          auto R0 = DeltaDm_3D(s, 0, nda::range::all);
          for (long ik = 1; ik < nkpts; ++ik) R0 += DeltaDm_3D(s, ik, nda::range::all);
          R0 *= 1.0 / double(nkpts);
        }
      }
      add_DeltaDm_diag();
      _Timer.stop("COULOMB");

    } // ip

    _Timer.start("COULOMB");
    dDeltaF_skPQ.local() = ComplexType(0.0);
    add_DeltaJ();
    _Timer.stop("COULOMB");

    _Timer.start("AUX_TO_PRIM");
    for (auto ip : nda::range(npol))
      lr_thc_comm::aux_to_primary<AF_t>(ip, ip, ComplexType(1.0),
                                              dDeltaF_skPQ, sDeltaF_skij, *sDeltaF_skij.node_comm(), thc,
                                              _MF->ks_to_k(0), _kpq_map, &_Timer);
    _Timer.stop("AUX_TO_PRIM");

    // One reduction over the polarization blocks, which accumulated node-locally.
    _Timer.start("FINAL_REDUCE");
    sDeltaF_skij.all_reduce_parallel();
    _Timer.stop("FINAL_REDUCE");

  } else {
    // === EXCHANGE (+ optional HARTREE) PATH ===

    // U(R)_PQ for exchange: fetch U(q), substitute the HSEX kernel and FT the
    // result q→R once, then keep it. None of the three depends on ΔDm, so all of
    // it is pure setup. `hsex` is fixed for the lifetime of one lr_hf — lr_driver
    // gives the preconditioner its own instance — so the cached U(R) is valid on
    // every call.
    auto& U_buf = _shared_U ? (hsex ? _shared_U->U_hsex_RPQ : _shared_U->U_bare_RPQ) : _U_RPQ;
    bool& U_ready = _shared_U ? (hsex ? _shared_U->U_hsex_ready : _shared_U->U_bare_ready) : _U_RPQ_cached;
    if (not U_ready) {
      auto check_tiling = [&](auto const& dU, const char* name) {
        utils::check(dU.local_range(1).first() == P_rng.first() and
                     dU.local_range(1).size() == P_rng.size() and
                     dU.local_range(2).first() == Q_rng.first() and
                     dU.local_range(2).size() == Q_rng.size(),
                     "lr_hf: the {} (P,Q) tiling differs from ΔDm's. Build it on "
                     "utils::lr_aux_kernel_pgrid(comm.size()).", name);
        utils::check(dU.local_shape()[0] == nkpts,
                     "lr_hf: the exchange q→R transform needs one {} q per k-point "
                     "(got {} q, {} k).", name, dU.local_shape()[0], nkpts);
      };

      _Timer.start("Z_FETCH");
      auto dU_qPQ = thc.dZ({1, np_P, np_Q});
      _Timer.stop("Z_FETCH");
      check_tiling(dU_qPQ, "Coulomb");
      U_buf = dU_qPQ.local();
      // HSEX, applied to this copy only, so the direct (ΔJ) channel keeps the bare
      // V(q), and before the q→R FT, so the Hadamard below contracts the substituted
      // kernel in real space. V + W_c(0) is the object GF2's get_static_W returns.
      if (hsex) {
        auto const& dWc0 = *hsex->Wc0_qPQ;
        check_tiling(dWc0, "W_c(iν=0)");
        U_buf += dWc0.local();
      }

      _Timer.start("UQ_TO_UR");
      if (nkpts != 1)
        k_to_R(nda::reshape(U_buf, shape_t<3>{1, nkpts, NP_loc * NQ_loc}), true);
      _Timer.stop("UQ_TO_UR");
      U_ready = true;
    }
    auto U_RPQ_loc = U_buf();
    auto& field = _shared_field ? *_shared_field : _own_field;
    auto& spatial = field.spatial;
    auto& field_slab = field.field_slab;
    if (_stars && _fft_k) {
      const std::array<long, 4> tile{P_origin, NP_loc, Q_origin, NQ_loc};
      if (!spatial) {
        _Timer.start("PAIR_ORBITS");
        spatial.emplace(*_stars, *_MF, false, *_fft_k, P_origin, NP_loc, Q_origin, NQ_loc);
        field.stars = _stars;
        field.tile = tile;
        _Timer.stop("PAIR_ORBITS");
      }
      utils::check(field.stars == _stars and field.tile == tile, "lr_hf: the shared field-lift workspace was built for other stars or another (P,Q) tile");
    }

    const bool use_field_lift = field_lift_possible;   // true: the call is eligible for the representative lift (spatial is built above)
    if (use_field_lift && !field_slab) {
      const long nr = _stars->k.representatives.size();
      const long width = std::min(nr, long(_mpi->node_comm.size()));
      field_slab.emplace(std::addressof(_mpi->node_comm), std::array<long, 3>{width, thc.Np(), thc.Np()}, false, true);
      app_log(2, "field_ibz: HF representative lift {} / {} k, {} matrices per host", nr, nkpts, width);
    }
    std::vector<long> diag_P;
    if (use_field_lift && compute_hartree) {
      diag_P.reserve(diag_idx.size());
      for (auto [p, q] : diag_idx) diag_P.push_back(p + P_origin);
    }

    // aux_to_primary needs to be called for each {ip,iq} block.
    // You can still use the fact that off diagonal blocks are hermitian with respect
    // to each other, so skip lower diagonal, multiply off diagonal by 2.0,
    // symmetrize at the end
    for (auto ip : nda::range(npol)) {
      for (auto iq : nda::range(ip, npol)) {
        dDeltaF_skPQ.local() = ComplexType(0.0);

        if (use_field_lift) {
          auto& pairs = *spatial;
          _Timer.start("PRIM_TO_AUX");
          lift_field_pairs(*field_slab, *_stars, pairs, *_fft_k, thc, sDeltaDm_skij.local(),
                           pairs.first, P_origin, Q_origin, _vector, _tr_odd, /*transposed=*/false,
                           /*ibz_map=*/nullptr, compute_hartree ? &diag_P : nullptr,
                           compute_hartree ? &DeltaDm_QQ : nullptr);
          _Timer.stop("PRIM_TO_AUX");
          _Timer.start("EXCHANGE");
          _Timer.start("FT_R");
          if (!pairs.cols.empty()) _fft_k->k_to_R_mesh_ordered(pairs.first, pairs.first.extent(1) % 256 == 0);
          _Timer.stop("FT_R");
          const double scale = -1.0 / double(nkpts);
          for (long r = 0; r < nkpts; ++r)
            for (long j = 0; j < long(pairs.cols.size()); ++j)
              pairs.first(r,j) = scale * pairs.first(r,j) * U_RPQ_loc.data()[r*NP_loc*NQ_loc + pairs.cols[j]];
          _Timer.start("FT_R");
          // packed: ΔF_PQ at the representatives, in slot order, if compact; at their k-points otherwise
          pairs.inverse(*_fft_k, dDeltaF_skPQ.local()(0,nda::ellipsis{}), _vector, /*packed=*/dDeltaF_compact);
          _Timer.stop("FT_R");
          _Timer.stop("EXCHANGE");
          if (compute_hartree) {
            _Timer.start("COULOMB");
            add_DeltaJ();
            _Timer.stop("COULOMB");
          }
          _Timer.start("AUX_TO_PRIM");
          if (dDeltaF_compact) {
            // Two-stage projection (as the LR Σ): Y(P,b;k) = Σ_Q ΔF_PQ(k) X(Q,b;k) summed over the Q blocks of the P row, then
            // ΔF_ab(k+q,k) = X(P,a;k+q)^† Y(P,b;k) summed over the P blocks of the node, at the representatives only
            auto& a2p = field.a2p;
            if (!a2p) {
              thc_solver_comm::a2p_k_list_t k_list;
              for (long j = 0; j < long(_stars->k.representatives.size()); ++j) {
                const long k = _stars->k.representatives[j];
                k_list.k_aux.push_back(j);   // slot j of the compact tile
                k_list.k_right.push_back(_MF->ks_to_k(0)(k));
                k_list.k_left.push_back(_kpq_map(_MF->ks_to_k(0)(k)));
                k_list.k_out.push_back(k);
              }
              k_list.nk_out = nkpts_ibz;
              a2p.emplace(_mpi->comm, np_Q, P_origin, Q_origin, NP_loc, ns, sDeltaF_skij.shape()[2], std::move(k_list));
            }
            // the whole local tile is filled by lr_field_pairs::inverse: one row group with one run
            std::vector<pivot_pair_mask_t::a2p_group_t> tile_group{{0, NP_loc, {{0, NQ_loc}}}};
            a2p->project(dDeltaF_skPQ.local(), thc, tile_group, sDeltaF_skij, 0, _Timer,
                         "A2P_Y_GEMM", "A2P_Y_REDUCE", "A2P_C_GEMM", "A2P_C_REDUCE");
          } else {
            // The caller asked for the full ΔF_PQ (DeltaF_PQ_out): the tile holds every k-point
            lr_thc_comm::aux_to_primary<AF_t>(ip, iq, ComplexType(1), dDeltaF_skPQ, sDeltaF_skij,
                *sDeltaF_skij.node_comm(), thc, _MF->ks_to_k(0), _kpq_map, &_Timer,
                &_stars->k.representatives, !_a2p_comm_verified);
            _a2p_comm_verified = true;
          }
          _Timer.stop("AUX_TO_PRIM");
          continue;
        }

        _Timer.start("PRIM_TO_AUX");
        lr_thc_comm::primary_to_aux<AF_t>(ip, iq, sDeltaDm_skij.local(), dDeltaDm_skPQ, thc,
                                                _MF->kp_to_ibz(), _MF->kp_trev(), _kpq_map,
                                                ibc, Dm_unpert);
        _Timer.stop("PRIM_TO_AUX");

        if (spatial) {
          // Γ exchange and HSEX carry the signed character of ΔDm. Only
          // representative k blocks are needed by the backprojection.
          auto& pairs = *spatial;
          auto dm = nda::reshape(dDeltaDm_skPQ.local(), shape_t<2>{nkpts, NP_loc * NQ_loc});
          _Timer.start("EXCHANGE");
          _Timer.start("FT_R");
          pairs.transform(*_fft_k, dm, pairs.first);
          _Timer.stop("FT_R");
          const double scale = -1.0 / double(nkpts);
          for (long r = 0; r < nkpts; ++r)
            for (long j = 0; j < long(pairs.cols.size()); ++j)
              pairs.first(r,j) = scale * pairs.first(r,j) * U_RPQ_loc.data()[r*NP_loc*NQ_loc + pairs.cols[j]];
          _Timer.start("FT_R");
          pairs.inverse(*_fft_k, dDeltaF_skPQ.local()(0,nda::ellipsis{}), _vector);
          _Timer.stop("FT_R");
          _Timer.stop("EXCHANGE");
          if (compute_hartree) {
            // The compact FFT omits some diagonals. Evaluate the R=0
            // coefficient from the full signed k images once per diagonal.
            _Timer.start("COULOMB");
            for (auto [p,q] : diag_idx) {
              ComplexType sum = 0;
              for (long k = 0; k < nkpts; ++k) sum += dm(k, p*NQ_loc + q);
              DeltaDm_QQ(p + P_origin) += (2.0 / nkpts) * sum;
            }
            add_DeltaJ();
            _Timer.stop("COULOMB");
          }
          _Timer.start("AUX_TO_PRIM");
          lr_thc_comm::aux_to_primary<AF_t>(ip, iq, ComplexType(1), dDeltaF_skPQ, sDeltaF_skij,
              *sDeltaF_skij.node_comm(), thc, _MF->ks_to_k(0), _kpq_map, &_Timer,
              &_stars->k.representatives, !_a2p_comm_verified);
          _a2p_comm_verified = true;
          _Timer.stop("AUX_TO_PRIM");
          continue;
        }

        // FT ΔDm from k-space to R-space
        _Timer.start("EXCHANGE");
        if (nkpts != 1)
          k_to_R(nda::reshape(dDeltaDm_skPQ.local(), shape_t<3>{ns, nkpts, NP_loc * NQ_loc}),
                 false);
        _Timer.stop("EXCHANGE");
        // After FT: dDeltaDm_skPQ is now dDeltaDm_sRPQ
        auto& dDeltaDm_sRPQ = dDeltaDm_skPQ;

        // Hartree contribution (diagonal blocks only)
        if (compute_hartree and ip == iq) {
          _Timer.start("COULOMB");
          add_DeltaDm_diag();
          // if npol==1, add Coulomb contribution to F_skPQ here
          if (npol == 1) add_DeltaJ();
          _Timer.stop("COULOMB");
        }

        // Exchange contribution: ΔK(R) = -ΔDm(R) ⊙ U(R) (Hadamard product in real space)
        _Timer.start("EXCHANGE");
        auto had_prod2 = nda::map([](ComplexType x, ComplexType y) { return -1.0 * (x * y); });
        for (long s = 0; s < ns; ++s) {
          auto DeltaK_RPQ = dDeltaDm_sRPQ.local()(s, nda::ellipsis{});
          DeltaK_RPQ = had_prod2(DeltaK_RPQ, U_RPQ_loc);
        }
        // DeltaV correction: ΔK(R) += -Dm_unpert(R) ⊙ δV(R)
        // Only contributes on diagonal polarization blocks (ip == iq).
        if (DeltaV_qPQ && ip == iq) {
          auto Dm_unpert_sRPQ_loc = opt_dDm_sRPQ_unpert->local();
          for (long s = 0; s < ns; ++s) {
            auto DeltaK_RPQ = dDeltaDm_sRPQ.local()(s, nda::ellipsis{});
            auto Dm_unpert_RPQ = Dm_unpert_sRPQ_loc(s, nda::ellipsis{});
            DeltaK_RPQ = DeltaK_RPQ + had_prod2(Dm_unpert_RPQ, DeltaV_RPQ_loc);
          }
        }
        // dDeltaDm_sRPQ now holds ΔK(R)_sRPQ
        auto& dDeltaK_sRPQ = dDeltaDm_sRPQ;

        if (nkpts != 1) {
          // FT ΔK from R-space back to k-space; accumulates onto dDeltaF_skPQ (may contain ΔJ)
          _Timer.start("FT_R");
          auto DeltaK_R_3D = nda::reshape(dDeltaK_sRPQ.local(), shape_t<3>{ns, nkpts, NP_loc * NQ_loc});
          auto DeltaF_k_3D = nda::reshape(dDeltaF_skPQ.local(), shape_t<3>{ns, nkpts_ibz, NP_loc * NQ_loc});
          if (_use_fft) {
            // Using FFT, in place: ΔK(R) is dead after this.
            for (int s = 0; s < ns; ++s) {
              _fft_k->R_to_k(DeltaK_R_3D(s, nda::ellipsis{}), DeltaK_R_3D(s, nda::ellipsis{}));
              DeltaF_k_3D(s, nda::ellipsis{}) += DeltaK_R_3D(s, nda::ellipsis{});
            }
          } else {
            // Using slow FT via gemm
            auto f_kR = sf_Rk->local();
            utils::R_to_k_coefficients(_mpi->comm, nda::range(nkpts), _MF->kpts(),
                                       _MF->lattv(), R_grid, *sf_Rk);
            for (int s = 0; s < ns; ++s) {
              math::detail::gemm_guarded(ComplexType(1.0), f_kR(nda::range(nkpts_ibz), nda::range::all),
                                         DeltaK_R_3D(s, nda::ellipsis{}), ComplexType(1.0), DeltaF_k_3D(s, nda::ellipsis{}));
            }
          }
          _Timer.stop("FT_R");
        } else {
          // Gamma-point only: R=0 only, so ΔK(R=0) = ΔK(k)
          auto DeltaF_loc = dDeltaF_skPQ.local();
          auto DeltaK_loc = dDeltaK_sRPQ.local();
          DeltaF_loc += DeltaK_loc;
        }
        _Timer.stop("EXCHANGE");

        _Timer.start("AUX_TO_PRIM");
        // Factor 2 for ip /= iq because we only compute (1, 0), not (0, 1).
        // After this, we will symmetrize ΔF_ij and ΔF_ji to enforce Hermiticity.
        lr_thc_comm::aux_to_primary<AF_t>(ip, iq, (ip == iq ? ComplexType(1.0) : ComplexType(2.0)),
                                                dDeltaF_skPQ, sDeltaF_skij, *sDeltaF_skij.node_comm(), thc,
                                                _MF->ks_to_k(0), _kpq_map, &_Timer, _stars ? &_stars->k.representatives : nullptr);
        _Timer.stop("AUX_TO_PRIM");
      } // iq
    } // ip

    if (npol > 1) {
      // add Coulomb contribution (summed over polarizations)
      if (compute_hartree) {
        // add Coulomb contribution, Dm_QQ has local contribution of diagonal of Dm summed
        // over spin and polarization
        _Timer.start("COULOMB");
        dDeltaF_skPQ.local() = ComplexType(0.0);
        add_DeltaJ();
        _Timer.stop("COULOMB");

        _Timer.start("AUX_TO_PRIM");
        for (auto ip : nda::range(npol))
          lr_thc_comm::aux_to_primary<AF_t>(ip, ip, ComplexType(1.0),
                                                  dDeltaF_skPQ, sDeltaF_skij, *sDeltaF_skij.node_comm(), thc,
                                                  _MF->ks_to_k(0), _kpq_map, &_Timer);
        _Timer.stop("AUX_TO_PRIM");
      }
    }

    // Every (ip, iq) block above, and the npol > 1 Hartree block, accumulated into
    // sDeltaF_skij node-locally. Reduce once here, before the symmetrization reads
    // the transposed element and before the caller sees ΔF.
    _Timer.start("FINAL_REDUCE");
    // Only the representative k are nonzero (A2P above writes them alone; the caller expands the others), unless npol > 1
    // where the Hartree block above fills every k
    if (_stars && npol == 1) math::shm::reduce_representatives(sDeltaF_skij, _stars->k.representatives);
    else                     sDeltaF_skij.all_reduce_parallel();
    _Timer.stop("FINAL_REDUCE");

    if (npol > 1) {
      // Symmetrize: the (ip, iq) loop only processes upper-triangle blocks (iq >= ip)
      // with a factor of 2 for off-diagonal blocks. Enforce Hermiticity:
      // ΔF_ij = (ΔF_ij + ΔF_ji*) / 2, ΔF_ji = ΔF_ij*.
      auto node_comm = sDeltaF_skij.node_comm();
      node_comm->barrier();

      auto DeltaF = sDeltaF_skij.local();
      for (auto isk : nda::range(DeltaF.extent(0) * DeltaF.extent(1))) {
        if (isk % node_comm->size() != node_comm->rank()) continue;
        auto DeltaF_ij = DeltaF(isk / DeltaF.extent(1), isk % DeltaF.extent(1), nda::ellipsis{});
        for (auto i : nda::range(DeltaF.extent(2))) {
          for (auto j : nda::range(i + 1, DeltaF.extent(3))) {
            DeltaF_ij(i, j) += std::conj(DeltaF_ij(j, i));
            DeltaF_ij(i, j) *= ComplexType(0.5);
            DeltaF_ij(j, i) = std::conj(DeltaF_ij(i, j));
          }
        }
      }
      node_comm->barrier();
    } // npol > 1

  }

  _Timer.start("MISC");
  // Root-only ΔF_PQ for the Python phonon post-processors, gathered rather than
  // replicated: the array is (ns, nkpts_ibz, NP, NP), ~14 GB per rank at NP ~ 3.6k.
  // Captured before the band-basis IBC correction is added to sDeltaF_skij, so this
  // is the pure aux-basis LR Fock (it likewise excludes the Madelung K correction,
  // which lr_hf::evaluate applies in band basis after this routine returns).
  if (DeltaF_PQ_out) {
    // dDeltaF_skPQ is re-zeroed per polarization block, so for npol > 1 it holds only
    // the last block at this point, not the full ΔF.
    utils::check(npol == 1,
                 "lr_hf: the aux-basis ΔF_PQ output is implemented for npol = 1 only "
                 "(npol = {}). Set output_aux_fock = false.", npol);
    if (_mpi->comm.rank() == 0)
      *DeltaF_PQ_out = nda::array<ComplexType, 4>(dDeltaF_skPQ.global_shape());
    math::nda::gather(0, dDeltaF_skPQ, DeltaF_PQ_out);
  }

  // Add precomputed IBC correction for aux→primary (DeltaX terms on unperturbed F_PQ).
  // Added once here — covers all (ip,iq) pairs since V_HF_PQ includes the full sum.
  if (ibc && ibc->DeltaF_ibc_skij.size() > 0) {
    if (_mpi->node_comm.root()) {
      sDeltaF_skij.local() += ibc->DeltaF_ibc_skij;
    }
    sDeltaF_skij.node_sync();
  }

  dDeltaDm_skPQ.reset();
  _mpi->comm.barrier();
  _Timer.stop("MISC");
}


template<nda::MemoryArray AF_t>
void lr_hf::thc_lr_hartree_only(const sArray_t<AF_t>& sDeltaDm_skij,
                                sArray_t<AF_t>& sDeltaF_skij,
                                THC_ERI auto& thc,
                                nda::array<ComplexType, 4>* DeltaF_PQ_out,
                                bool compute_xc,
                                bool exclude_hartree_head) {
  long NP = thc.Np();
  long ns = sDeltaDm_skij.shape()[0];
  long npol = _npol;
  long nkpts = _MF->nkpts();
  long nkpts_ibz = _MF->nkpts_ibz();

  int np = _mpi->comm.size();
  int np_P = utils::find_proc_grid_min_diff(np, 1, 1);
  int np_Q = np / np_P;

  app_log(3, "  LR-HF J evaluation (diagonal Hartree kernel):");
  app_log(3, "    - processor grid for V(q): (P, Q) = ({}, {})\n", np_P, np_Q);

  // Direct-channel kernel on the same (P,Q) tiling the dense path uses. Only the
  // one q block the Hartree channel contracts is ever fetched. The tile comes from
  // make_distributed_array rather than a hand-rolled block rule, so it cannot drift
  // from the distribution the dense path builds.
  using local_Array_2D_t = memory::array<HOST_MEMORY, ComplexType, 2>;
  auto dPQ = math::nda::make_distributed_array<local_Array_2D_t>(
      _mpi->comm, {np_P, np_Q}, {NP, NP});
  nda::range P_rng(dPQ.origin()[0], dPQ.origin()[0] + dPQ.local_shape()[0]);
  nda::range Q_rng(dPQ.origin()[1], dPQ.origin()[1] + dPQ.local_shape()[1]);
  nda::array<ComplexType, 2> Uq_PQ;
  build_Uq_PQ(thc, np_P, np_Q, P_rng, Q_rng, compute_xc, exclude_hartree_head, Uq_PQ);

  // (1) aux-basis density diagonal, averaged over the full BZ and summed over the
  //     diagonal polarization blocks — the only ones the direct channel sees.
  //     n_P = (factor/nk) Σ_(s,k,p) diag_P[ X_p(k+q) ΔDm(k) X_p(k)† ]
  _Timer.start("PRIM_TO_AUX");
  nda::array<ComplexType, 1> DeltaDm_QQ(NP, ComplexType(0.0));
  // Strided (s,k) split: with more ranks than blocks the surplus ranks get an empty
  // range, hence the clamp of the first index.
  long nsk = ns * nkpts;
  nda::range sk_rng(std::min<long>(_mpi->comm.rank(), nsk), nsk, np);
  for (auto ip : nda::range(npol))
    lr_thc_comm::primary_to_aux_diagonal(ip, ip, sDeltaDm_skij.local(), sk_rng,
                                         nda::range(0, NP), DeltaDm_QQ, thc,
                                         _MF->kp_to_ibz(), _MF->kp_trev(), _kpq_map);
  _Timer.stop("PRIM_TO_AUX");

  _Timer.start("COULOMB");
  _mpi->comm.all_reduce_in_place_n(DeltaDm_QQ.data(), DeltaDm_QQ.size(), std::plus<>{});
  double factor = (ns == 1 and npol == 1) ? 2.0 : 1.0;
  DeltaDm_QQ *= ComplexType(factor / double(nkpts));

  // (2) ΔJ_P = Σ_Q [V(q) + Vxc(q)]_PQ n_Q
  nda::array<ComplexType, 1> DeltaJ_PP(NP, ComplexType(0.0));
  math::detail::gemv_guarded(Uq_PQ, DeltaDm_QQ(Q_rng), DeltaJ_PP(P_rng));
  _mpi->comm.all_reduce_in_place_n(DeltaJ_PP.data(), DeltaJ_PP.size(), std::plus<>{});
  _Timer.stop("COULOMB");

  // (3) ΔF_ij(k) = Σ_(p,P) conj(X_p(k+q)_Pi) ΔJ_P X_p(k)_Pj, one (s,k) block per rank.
  //     Each block is written by exactly one rank — the polarization blocks accumulate
  //     on the same one — so the closing reduction sums a value with zeros and
  //     all_reduce_parallel is bit-identical to all_reduce.
  _Timer.start("AUX_TO_PRIM");
  auto& F_comm = *sDeltaF_skij.communicator();
  sDeltaF_skij.node_sync();
  auto DeltaF_loc = sDeltaF_skij.local();
  long nsk_ibz = ns * nkpts_ibz;
  nda::range sk_ibz_rng(std::min<long>(F_comm.rank(), nsk_ibz), nsk_ibz, F_comm.size());
  for (auto ip : nda::range(npol))
    lr_thc_comm::aux_to_primary_diagonal(ip, ip, ComplexType(1.0), DeltaJ_PP, DeltaF_loc,
                                         sk_ibz_rng, thc, _MF->ks_to_k(0), _kpq_map);
  sDeltaF_skij.node_sync();
  _Timer.stop("AUX_TO_PRIM");

  _Timer.start("FINAL_REDUCE");
  sDeltaF_skij.all_reduce_parallel();
  _Timer.stop("FINAL_REDUCE");

  // Root-only ΔF_PQ for the Python phonon post-processors. Built directly from the
  // diagonal instead of gathering a distributed (ns, nk_ibz, NP, NP) array. Restricted
  // to npol = 1 so that output_aux_fock has one contract on both branches, even though
  // ΔJ_P is polarization-independent and would be complete here for any npol.
  _Timer.start("MISC");
  if (DeltaF_PQ_out) {
    utils::check(npol == 1,
                 "lr_hf: the aux-basis ΔF_PQ output is implemented for npol = 1 only "
                 "(npol = {}). Set output_aux_fock = false.", npol);
  }
  if (DeltaF_PQ_out and _mpi->comm.rank() == 0) {
    *DeltaF_PQ_out = nda::array<ComplexType, 4>({ns, nkpts_ibz, NP, NP});
    (*DeltaF_PQ_out)() = ComplexType(0.0);
    for (long is = 0; is < ns; ++is)
      for (long ik = 0; ik < nkpts_ibz; ++ik)
        for (long P = 0; P < NP; ++P)
          (*DeltaF_PQ_out)(is, ik, P, P) = DeltaJ_PP(P);
  }
  _mpi->comm.barrier();
  _Timer.stop("MISC");
}


/**
 * LR finite-size correction for K based on "PRB 80, 085114(2009)"
 *
 * Computes: ΔDelta_ij(k) = -madelung * S(k+q)_ia * ΔDm_ab(k) * S(k)_bj
 *
 * For q=0: S(k+q) = S(k), recovering the original formula.
 */
template<nda::MemoryArray AF_t>
void lr_hf::LR_HF_K_correction(sArray_t<AF_t>& sDeltaF_skij,
                                const nda::MemoryArrayOfRank<4> auto& DeltaDm_skij,
                                const nda::MemoryArrayOfRank<4> auto& S_skij,
                                double madelung) {
  if (_hf_div_treatment == "ignore_g0") {
    app_log(3, "  No finite-size correction to the non-local HF exchange potential.");
    return;
  }
  app_log(3, "  LR finite-size correction (Madelung = {:.6f})", madelung);

  decltype(nda::range::all) all;
  long ns = DeltaDm_skij.extent(0);
  long nkpts_ibz = DeltaDm_skij.extent(1);
  long nbnd = DeltaDm_skij.extent(2);

  // Node-redundant on purpose, as lr_gw::_sigma_div_correction: every node computes
  // all (s,k) blocks over its own ranks and adds them in place, which costs a few
  // gemms per rank instead of an internode reduction of the whole array.
  auto node_comm = sDeltaF_skij.node_comm();
  int node_rank = node_comm->rank();
  int node_size = node_comm->size();
  nda::matrix<ComplexType> buffer(nbnd, nbnd);
  auto DeltaF_loc = sDeltaF_skij.local();
  sDeltaF_skij.node_sync();
  // The field driver expands exchange and its head together, also under HSEX.
  const long nout = _stars ? long(_stars->k.representatives.size()) : nkpts_ibz;
  for (long i = node_rank; i < ns * nout; i += node_size) {
    long is = i / nout;
    long ik = _stars ? _stars->k.representatives[i % nout] : i % nout;
    // ΔDelta_ij(k) = -madelung * S(k+q)_ia * ΔDm_ab(k) * S(k)_bj
    auto DeltaDm_sk = DeltaDm_skij(is, ik, all, all);
    auto S_k = S_skij(is, ik, all, all);               // S at k (right)

    // S at k+q (left): may need complex conjugation if reached via time-reversal
    int ikq_ibz = _kpq_ibz_map(ik);
    auto S_kq_raw = S_skij(is, ikq_ibz, all, all);

    if (_kpq_ibz_trev(ik)) {
      nda::matrix<ComplexType> S_kq = nda::conj(S_kq_raw);
      nda::blas::gemm(ComplexType(-1.0 * madelung), S_kq, DeltaDm_sk, ComplexType(0.0), buffer);
    } else {
      nda::blas::gemm(ComplexType(-1.0 * madelung), S_kq_raw, DeltaDm_sk, ComplexType(0.0), buffer);
    }
    auto DeltaF_sk = DeltaF_loc(is, ik, all, all);
    nda::blas::gemm(ComplexType(1.0), buffer, S_k, ComplexType(1.0), DeltaF_sk);
  }
  sDeltaF_skij.node_sync();
  sDeltaF_skij.communicator()->barrier();
}


// Template instantiations
using Arr4D = nda::array<ComplexType, 4>;
using Arrv4D = nda::array_view<ComplexType, 4>;

template void lr_hf::evaluate(sArray_t<Arrv4D>&,
                               const sArray_t<Arrv4D>&,
                               thc_reader_t&,
                               Arr4D const&,
                               bool, bool,
                               const lr_ibc_DeltaX*,
                               const nda::array_view<ComplexType, 3>*,
                               const nda::array<ComplexType, 4>*,
                               nda::array<ComplexType, 4>*,
                               bool,
                               const lr_hf::hsex_kernel_t*,
                               bool);

template void lr_hf::evaluate(sArray_t<Arrv4D>&,
                               const sArray_t<Arrv4D>&,
                               thc_reader_t&,
                               Arrv4D const&,
                               bool, bool,
                               const lr_ibc_DeltaX*,
                               const nda::array_view<ComplexType, 3>*,
                               const nda::array<ComplexType, 4>*,
                               nda::array<ComplexType, 4>*,
                               bool,
                               const lr_hf::hsex_kernel_t*,
                               bool);

} // namespace solvers
} // namespace methods
