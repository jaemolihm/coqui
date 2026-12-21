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


#include <array>
#include <cmath>

#include "methods/SCF/lr_dyson.hpp"
#include "methods/ERI/lr_field_stars.hpp"
#include "numerics/shared_array/reduce_representatives.hpp"
#include "nda/nda.hpp"
#include "nda/blas.hpp"
#include "itertools/itertools.hpp"

namespace methods {

lr_dyson::lr_dyson(simple_dyson& dyson, nda::array<double, 1> const& q_vec)
    : _dyson(dyson),
      _context(dyson.mpi()),
      _nts(dyson.FT()->nt_f()),
      _nw(dyson.FT()->nw_f()),
      _ns(dyson.MF()->nspin()),
      _nkpts(dyson.MF()->nkpts()),
      _nkpts_ibz(dyson.MF()->nkpts_ibz()),
      _nbnd(dyson.MF()->nbnd()),
      _q_vec(q_vec),
      _kpq_map(_nkpts),
      _Timer() {

  // c_ω = −Σ_τ T_β(τ)·Ttw(τ,ω): ω→τ followed by τ→β⁻, so ΔDm = Σ_ω c_ω ΔG(iω).
  {
    auto Ttw = _dyson.FT()->Ttw_ff_w_weighted();
    auto Tb = _dyson.FT()->T_beta_t_ff();
    _c_beta_w = nda::array<ComplexType, 1>(_nw);
    for (long n = 0; n < _nw; ++n) {
      ComplexType c(0.0);
      for (long t = 0; t < _nts; ++t) c += Tb(t) * Ttw(t, n);
      _c_beta_w(n) = -c;
    }
  }

  // Compute k+q mapping
  auto kpts_crys = dyson.MF()->kpts_crystal();
  utils::calculate_kpq_map(kpts_crys, _q_vec, _kpq_map);

  // Check if q is approximately gamma
  _is_q_gamma = utils::is_q_gamma(_q_vec);

  app_log(2, "LR Dyson equation initialized:");
  app_log(2, "  - Perturbation wavevector q = ({:.6f}, {:.6f}, {:.6f})",
          _q_vec(0), _q_vec(1), _q_vec(2));
  app_log(2, "  - q is Gamma point: {}", _is_q_gamma ? "yes" : "no");

  for (auto& v : {"LR_DYSON", "LR_DYSON_TAU_TO_W", "LR_DYSON_LOOP", "LR_DYSON_GATHER",
                  "LR_DYSON_ALLOC", "LR_DYSON_REDIST", "LR_DYSON_G_W_TO_T",
                  "LR_DYSON_DM", "LR_DYSON_NELEC", "LR_DYSON_DELTAMU", "LR_DYSON_MISC",
                  "LR_DYSON_DM_ONLY", "LR_DYSON_EXPAND",
                  "GATHER_SHM_ZERO", "GATHER_SHM_ASSIGN", "GATHER_SHM_SKEW",
                  "GATHER_SHM_REDUCE", "GATHER_SHM_BARRIER"}) {
    _Timer.add(v);
  }
  _context->comm.barrier();
}


long lr_dyson::n_resp() const {
  return _stars ? long(_stars->k.representatives.size()) : _nkpts_ibz;
}

template<typename DeltaDm_t, typename DeltaF_t, typename DeltaSigma_t>
ComplexType lr_dyson::solve_lr_dyson(
    DeltaDm_t& sDeltaDm_skij,
    opt_const_view_4D_t DeltaH0_skij,
    const DeltaF_t& sDeltaF_skij,
    const DeltaSigma_t* sDeltaSigma_tskij,
    bool fix_density,
    const DeltaF_t* sDeltaVcorr_skij,
    opt_const_view_5D_t DeltaH_wskij) {

  utils::check(_cached_G_wskij != nullptr,
               "solve_lr_dyson: cached G(iω) not set. Call set_cached_G_omega() first.");

  _Timer.start("LR_DYSON");

  // A ΔG(τ) nobody gathered before this solve is dead by definition. Dropped
  // before anything is allocated, so the in-solve memory peak is unchanged.
  _dDeltaG_tau_buffer.reset();

  // Processor grid of the ω-side arrays. A pure function of the sizes, so
  // solve_lr_dyson_impl derives the same one and the two agree by construction.
  const long nresp = n_resp();
  auto [w_pgrid, w_bsize] =
      lr_dyson_omega_pgrid(_context->comm.size(), _nw, nresp, _nbnd);

  // ΔΣ(τ) → ΔΣ(iω) is done here rather than inside solve_lr_dyson_impl, keeping
  // the transform and its clock out of the Dyson pass proper.
  // A local rather than a member — ΔΣ changes every SCF iteration.
  std::optional<dArray_5D_t> opt_dDeltaSigma_wskij;
  if (sDeltaSigma_tskij) {
    _Timer.start("LR_DYSON_TAU_TO_W");
    // ΔΣ leakage diagnostics gated at verbosity >= 3.
    opt_dDeltaSigma_wskij.emplace(
        distributed_tau_to_w(_context->comm, *sDeltaSigma_tskij, *_dyson.FT(), w_pgrid, w_bsize,
                             __app_verbosity__ >= 3, &_redistribute_staging));
    _Timer.stop("LR_DYSON_TAU_TO_W");
  }
  const dArray_5D_t* dDeltaSigma_wskij =
      opt_dDeltaSigma_wskij ? &(*opt_dDeltaSigma_wskij) : nullptr;

  // At q≠0 the Δμ·S term vanishes and Δμ is meaningless.
  if (!_is_q_gamma and fix_density)
    app_log(3, "solve_lr_dyson: fix_density ignored for q≠0 (Δμ term vanishes)");

  // The perturbation is solved at fixed μ, so the Dyson pass always runs at
  // Δμ = 0; only fix_density at q=0 shifts off it, in three steps:
  // 1. the single Dyson pass below, giving ΔG(0) and ΔN(0)
  // 2. Δμ = -ΔN(0) / (dN/dμ), with dN/dμ from the cached Δμ response
  // 3. ΔG(Δμ) = ΔG(0) + Δμ·dG/dμ and ΔDm(Δμ) = ΔDm(0) + Δμ·dDm/dμ
  //
  // Δμ reaches the RHS only through the −Δμ·S term, so ΔG is affine in it and
  // dG/dμ is a function of the reference G(iω) and S alone — the same statement
  // the closed form in step 2 rests on. build_dmu_response() builds that response
  // once, before the SCF loop, which makes step 3 a local axpy (exact in exact
  // arithmetic) rather than a second Dyson pass.
  //
  // There is therefore one Dyson pass in every mode, always at Δμ = 0; only
  // steps 2-3 are conditional.
  solve_lr_dyson_impl(sDeltaDm_skij, DeltaH0_skij, sDeltaF_skij,
                      dDeltaSigma_wskij, /*Delta_mu=*/0.0,
                      sDeltaVcorr_skij, DeltaH_wskij);

  const ComplexType Delta_mu = apply_fix_density(sDeltaDm_skij, fix_density);
  if (Delta_mu != ComplexType(0.0)) apply_dmu_shift_G(Delta_mu);

  _Timer.stop("LR_DYSON");
  print_timers(3);  // per-step diagnostics only at verbosity >= 3

  return Delta_mu;
}


template<typename DeltaDm_t, typename DeltaF_t>
void lr_dyson::solve_lr_dyson_impl(
    DeltaDm_t& sDeltaDm_skij,
    opt_const_view_4D_t DeltaH0_skij,
    const DeltaF_t& sDeltaF_skij,
    const dArray_5D_t* dDeltaSigma_wskij,
    double Delta_mu,
    const DeltaF_t* sDeltaVcorr_skij,
    opt_const_view_5D_t DeltaH_wskij) {

  using math::nda::make_distributed_array;
  using Array_5D_t = nda::array<ComplexType, 5>;
  using Array_4D_t = nda::array<ComplexType, 4>;

  app_log(3, "Solving LR Dyson equation:");
  if (dDeltaSigma_wskij) {
    app_log(3, "  ΔG(k,iω) = G(k+q,iω) · [ΔH0(k) + ΔF(k) + ΔΣ(k,iω) - Δμ·S(k+q,k)] · G(k,iω)");
  } else {
    app_log(3, "  ΔG(k,iω) = G(k+q,iω) · [ΔH0(k) + ΔF(k) - Δμ·S(k+q,k)] · G(k,iω)");
  }
  app_log(3, "  Δμ = {:.6e}", Delta_mu);

  // Cached G(iω) in shared memory — all (iω, k) points accessible to all ranks
  auto G_w = _cached_G_wskij->local();

  // Processor grid for ΔG (and ΔΣ if present)
  const long nresp = n_resp();
  auto [w_pgrid, w_bsize] =
      lr_dyson_omega_pgrid(_context->comm.size(), _nw, nresp, _nbnd);

  _Timer.start("LR_DYSON_ALLOC");
  auto dDeltaG_wskij = make_distributed_array<Array_5D_t>(_context->comm, w_pgrid,
                                                          {_nw, _ns, nresp, _nbnd, _nbnd}, w_bsize);
  _Timer.stop("LR_DYSON_ALLOC");

  // Loop bounds from the output distributed array. lr_dyson_omega_pgrid keeps
  // the band axes undivided whenever the ω axis has room, but in the fallback
  // each rank owns only the (i_rng, j_rng) block of ΔG.
  auto [nw_loc, ns_loc, nk_loc, ni_loc, nj_loc] = dDeltaG_wskij.local_shape();
  auto [w_org, s_org, k_org, i_org, j_org] = dDeltaG_wskij.origin();
  auto i_rng = dDeltaG_wskij.local_range(3);
  auto j_rng = dDeltaG_wskij.local_range(4);

  // ΔG = G_{k+q}·X·G_k couples every band, so X must be the full nbnd × nbnd
  // matrix. ΔH0, ΔF, S and ΔV_QPGW live in shared memory and are always whole,
  // but ΔΣ(iω) is distributed on w_pgrid: in the band-split fallback no rank
  // holds all of it and the product cannot be formed.
  utils::check(dDeltaSigma_wskij == nullptr or w_pgrid[3]*w_pgrid[4] == 1,
               "solve_lr_dyson_impl: ΔΣ is distributed over the band axes "
               "(pgrid (w,s,k,i,j) = ({},{},{},{},{})), which the ΔG = G·X·G "
               "product does not support. This happens only when nw = {} is too "
               "small to absorb the ranks the (ω, k) pools left over; run LR-GW "
               "on fewer ranks, or with a finer imaginary-frequency grid.",
               w_pgrid[0], w_pgrid[1], w_pgrid[2], w_pgrid[3], w_pgrid[4], _nw);

  auto DeltaG_w_loc = dDeltaG_wskij.local();
  auto DeltaF_loc = sDeltaF_skij.local();
  auto S_loc = _dyson.sS_skij().local();
  // Optional static ΔV_QPGW (LR-qpGW): frequency-independent one-body term.
  bool has_Vcorr = (sDeltaVcorr_skij != nullptr);
  // Optional dynamic source ΔH(iω), node-replicated: read with global (iω, s, k) indices.
  bool has_DeltaH0 = DeltaH0_skij.has_value();
  bool has_DeltaH_w = DeltaH_wskij.has_value();

  // Temporary matrices
  nda::matrix<ComplexType> X_ij(_nbnd, _nbnd);
  nda::matrix<ComplexType> tmp(_nbnd, _nbnd);
  nda::matrix<ComplexType> DeltaG_ij(_nbnd, _nbnd);

  // LR Dyson loop — G is read from shared memory with global indices
  _Timer.start("LR_DYSON_LOOP");
  for (long n = 0; n < nw_loc; ++n) {
    for (long s = 0; s < ns_loc; ++s) {
      for (long k = 0; k < nk_loc; ++k) {
        long iw = n + w_org;
        long slot = k + k_org;
        long ik = _stars ? _stars->k.representatives[slot] : slot;
        long is = s + s_org;
        long ikq = _kpq_map(ik);

        const long ik_g = _ibz_G_map ? _ibz_G_map->kp_to_ibz(ik) : ik;
        const bool tr_k = _ibz_G_map && _ibz_G_map->kp_trev(ik);
        const long ikq_g = _ibz_G_map ? _ibz_G_map->kp_to_ibz(ikq) : ikq;
        const bool tr_kq = _ibz_G_map && _ibz_G_map->kp_trev(ikq);
        auto G_k = G_w(iw, is, ik_g, nda::range::all, nda::range::all);
        auto G_kq = G_w(iw, is, ikq_g, nda::range::all, nda::range::all);
        auto DeltaF_k = DeltaF_loc(is, ik, nda::range::all, nda::range::all);

        // Build X = ΔH0 + ΔF [+ ΔΣ] [+ ΔV_QPGW] [+ ΔH(iω)] - Δμ·S
        auto S_k = S_loc(is, ik, nda::range::all, nda::range::all);
        if (has_DeltaH0) { // ΔH0 given
          X_ij = (*DeltaH0_skij)(is, ik, nda::range::all, nda::range::all) + DeltaF_k - Delta_mu * S_k;
        } else { // ΔH0 = 0
          X_ij = DeltaF_k - Delta_mu * S_k;
        }
        if (dDeltaSigma_wskij) {
          auto DeltaSigma_w_loc = dDeltaSigma_wskij->local();
          auto DeltaSigma_k = DeltaSigma_w_loc(n, s, k, nda::range::all, nda::range::all);
          X_ij += DeltaSigma_k;
        }
        if (has_Vcorr) {
          X_ij += sDeltaVcorr_skij->local()(is, ik, nda::range::all, nda::range::all);
        }
        if (has_DeltaH_w) {
          const long k_H = (_stars && DeltaH_wskij->extent(2) == nresp) ? slot : ik;
          X_ij += (*DeltaH_wskij)(iw, is, k_H, nda::range::all, nda::range::all);
        }

        // ΔG = G_{k+q} @ X @ G_k
        if (tr_k) nda::blas::gemm(ComplexType(1.0), X_ij, nda::transpose(G_k), ComplexType(0.0), tmp);
        else      nda::blas::gemm(ComplexType(1.0), X_ij, G_k, ComplexType(0.0), tmp);
        if (tr_kq) nda::blas::gemm(ComplexType(1.0), nda::transpose(G_kq), tmp, ComplexType(0.0), DeltaG_ij);
        else       nda::blas::gemm(ComplexType(1.0), G_kq, tmp, ComplexType(0.0), DeltaG_ij);

        DeltaG_w_loc(n, s, k, nda::ellipsis{}) = DeltaG_ij(i_rng, j_rng);
      }
    }
  }
  _Timer.stop("LR_DYSON_LOOP");

  _Timer.start("LR_DYSON_MISC");
  _context->comm.barrier();
  _Timer.stop("LR_DYSON_MISC");

  // Convert ΔG(w) -> ΔG(tau)
  {
    auto t_pgrid = lr_dyson_tau_pgrid(_context->comm.size(), nresp);
    long nkpools = t_pgrid[2], np_i = t_pgrid[3], np_j = t_pgrid[4];

    _Timer.start("LR_DYSON_ALLOC");
    auto dDeltaG_wskij_tmp = make_distributed_array<Array_5D_t>(_context->comm,
        t_pgrid, {_nw, _ns, nresp, _nbnd, _nbnd});
    _Timer.stop("LR_DYSON_ALLOC");

    _Timer.start("LR_DYSON_REDIST");
    math::nda::redistribute(dDeltaG_wskij, dDeltaG_wskij_tmp, ComplexType(1.0), ComplexType(0.0), &_redistribute_staging);
    _Timer.stop("LR_DYSON_REDIST");

    _Timer.start("LR_DYSON_MISC");
    dDeltaG_wskij.reset();
    _Timer.stop("LR_DYSON_MISC");

    _Timer.start("LR_DYSON_ALLOC");
    auto dDeltaG_tskij = make_distributed_array<Array_5D_t>(_context->comm,
        t_pgrid, {_nts, _ns, nresp, _nbnd, _nbnd});
    _Timer.stop("LR_DYSON_ALLOC");

    auto DeltaGt_loc = dDeltaG_tskij.local();
    auto DeltaGw_loc = dDeltaG_wskij_tmp.local();
    _Timer.start("LR_DYSON_G_W_TO_T");
    _dyson.FT()->w_to_tau_w_weighted(DeltaGw_loc, DeltaGt_loc, imag_axes_ft::fermion);
    _Timer.stop("LR_DYSON_G_W_TO_T");

    _Timer.start("LR_DYSON_MISC");
    dDeltaG_wskij_tmp.reset();
    _Timer.stop("LR_DYSON_MISC");

    // ΔDm = -ΔG(τ=β⁻), formed on the distributed τ array before it is replicated.
    // tau_to_beta contracts the leading τ axis only and the pgrid above leaves τ
    // and spin whole, so each rank evaluates exactly its own (k, i, j) block; the
    // 4-D pgrid below reproduces the same rank->block map, so the two line up.
    _Timer.start("LR_DYSON_DM");
    {
      auto dDeltaDm_skij = make_distributed_array<Array_4D_t>(_context->comm,
          {1, nkpools, np_i, np_j}, {_ns, nresp, _nbnd, _nbnd});

      // The rank->block map has to agree on (s, k, i, j) or tau_to_beta writes this
      // rank's τ contraction into someone else's block: sizes still match, the
      // gather still reduces disjoint blocks, and ΔDm comes out silently wrong.
      // Enforced rather than assumed, since it rests on make_distributed_array
      // treating a leading pgrid axis of 1 as a no-op.
      {
        auto g_org = dDeltaG_tskij.origin();
        auto g_lsh = dDeltaG_tskij.local_shape();
        auto d_org = dDeltaDm_skij.origin();
        auto d_lsh = dDeltaDm_skij.local_shape();
        for (int r = 0; r < 4; ++r)
          utils::check(g_org[r + 1] == d_org[r] and g_lsh[r + 1] == d_lsh[r],
                       "solve_lr_dyson_impl: ΔG(τ) and ΔDm disagree on axis {} — "
                       "origin {} vs {}, local shape {} vs {}. The 5-D grid "
                       "(1,1,{},{},{}) and the 4-D grid (1,{},{},{}) must map every "
                       "rank onto the same (s, k, i, j) block.",
                       r, g_org[r + 1], d_org[r], g_lsh[r + 1], d_lsh[r],
                       nkpools, np_i, np_j, nkpools, np_i, np_j);
      }

      _dyson.FT()->tau_to_beta(dDeltaG_tskij.local(), dDeltaDm_skij.local());
      dDeltaDm_skij.local() *= -1.0;

      if (_stars && nresp < _nkpts_ibz) {
        sDeltaDm_skij.set_zero();
        auto dm_dst = sDeltaDm_skij.local();
        auto dm_src = dDeltaDm_skij.local();
        auto [ds_org, dk_org, di_org, dj_org] = dDeltaDm_skij.origin();
        auto [ds_loc, dk_loc, di_loc, dj_loc] = dDeltaDm_skij.local_shape();
        auto di_rng = nda::range(di_org, di_org + di_loc);
        auto dj_rng = nda::range(dj_org, dj_org + dj_loc);
        for (long s = 0; s < ds_loc; ++s)
          for (long k = 0; k < dk_loc; ++k) {
            long ik = _stars->k.representatives[k + dk_org];
            dm_dst(s + ds_org, ik, di_rng, dj_rng) = dm_src(s, k, nda::range::all, nda::range::all);
          }
        math::shm::reduce_representatives(sDeltaDm_skij, _stars->k.representatives);   // only the representatives are nonzero
        _Timer.start("LR_DYSON_EXPAND");
        _stars->expand(*_context, sDeltaDm_skij, _vector, _tr_odd);
        _Timer.stop("LR_DYSON_EXPAND");
      } else {
        math::nda::gather_to_shm(dDeltaDm_skij, sDeltaDm_skij);
        if (_stars) {
          _Timer.start("LR_DYSON_EXPAND");
          _stars->expand(*_context, sDeltaDm_skij, _vector, _tr_odd);
          _Timer.stop("LR_DYSON_EXPAND");
        }
      }
    }
    _Timer.stop("LR_DYSON_DM");

    // Handed over distributed; materialize_DeltaG_tau() replicates it into the
    // caller's shared array if and when something reads it.
    _dDeltaG_tau_buffer.emplace(std::move(dDeltaG_tskij));

    _gather_bytes = sizeof(ComplexType) * _nts * _ns * nresp * _nbnd * _nbnd;
  }

  _Timer.start("LR_DYSON_MISC");
  _context->comm.barrier();
  _Timer.stop("LR_DYSON_MISC");
}


template<typename DeltaDm_t>
ComplexType lr_dyson::apply_fix_density(DeltaDm_t& sDeltaDm_skij, bool fix_density) {
  if (!(fix_density and _is_q_gamma)) return ComplexType(0.0);
  utils::check(_dN_dmu_cached and _dG_dmu_tskij and _sdDm_dmu_skij,
               "lr_dyson: fix_density=true but the Δμ response is not cached. "
               "Pass with_dmu_response = true to set_cached_G_omega() before the SCF loop.");
  app_log(3, "lr_dyson: fix_density mode (computing Δμ to enforce ΔN=0)");
  const double dN_dmu = _cached_dN_dmu;

  _Timer.start("LR_DYSON_NELEC");
  const ComplexType DeltaN_0 = compute_lr_Nelec(sDeltaDm_skij);
  _Timer.stop("LR_DYSON_NELEC");

  if (std::abs(dN_dmu) < 1e-15) {
    // Δμ stays 0, which leaves ΔDm untouched, so ΔN(Δμ=0) is already the final
    // ΔN — and it is exactly the density error the warning is about.
    app_log(1, "[WARNING] lr_dyson: dN/dμ ≈ 0, cannot compute Δμ. Using Δμ=0.");
    app_log(3, "  Final ΔN = {:.6e} {:+.6e}i (density not restored)", DeltaN_0.real(), DeltaN_0.imag());
    return ComplexType(0.0);
  }

  // Closed-form solution: Δμ = -ΔN(0) / (dN/dμ), complex because ΔN(0) is complex for a
  // non-Hermitian source (dN/dμ is real). The LR Dyson equation is linear in Δμ, so this is exact.
  const ComplexType Delta_mu = -DeltaN_0 / dN_dmu;
  app_log(3, "  ΔN(Δμ=0) = {:.6e} {:+.6e}i, dN/dμ = {:.6e}", DeltaN_0.real(), DeltaN_0.imag(), dN_dmu);
  app_log(3, "  Computed Δμ = {:.6e} {:+.6e}i", Delta_mu.real(), Delta_mu.imag());

  // Step 3 for ΔDm, as a local axpy on the Δμ=0 solution:
  //   ΔDm(Δμ) = ΔDm(0) + Δμ·(dDm/dμ)
  // solve_lr_dyson shifts the retained ΔG(τ) the same way (apply_dmu_shift_G).
  apply_dmu_shift_Dm(sDeltaDm_skij, Delta_mu);

  // Verify ΔN ≈ 0
  _Timer.start("LR_DYSON_NELEC");
  const ComplexType DeltaN_final = compute_lr_Nelec(sDeltaDm_skij);
  _Timer.stop("LR_DYSON_NELEC");
  app_log(3, "  Final ΔN = {:.6e} {:+.6e}i (should be ~0)", DeltaN_final.real(), DeltaN_final.imag());
  return Delta_mu;
}


void lr_dyson::apply_dmu_shift_G(ComplexType Delta_mu) {
  // dG/dμ(τ) came out of solve_lr_dyson_impl, so its grid is derived from the same
  // (comm.size(), nkpts_ibz, nbnd) as the ΔG(τ) sitting in _dDeltaG_tau_buffer
  // and the two blocks coincide.

  _Timer.start("LR_DYSON_DELTAMU");
  _dDeltaG_tau_buffer->local() += Delta_mu * _dG_dmu_tskij->local();
  _Timer.stop("LR_DYSON_DELTAMU");
}


template<typename DeltaDm_t>
void lr_dyson::apply_dmu_shift_Dm(DeltaDm_t& sDeltaDm_skij, ComplexType Delta_mu) {
  // ΔDm and dDm/dμ are both node-replicated, so the add runs once per node.
  sDeltaDm_skij.node_sync();
  if (_context->node_comm.root())
    sDeltaDm_skij.local() += Delta_mu * _sdDm_dmu_skij->local();
  sDeltaDm_skij.node_sync();
}

ComplexType lr_dyson::solve_lr_dyson_dm_only(sArray_t<Array_view_4D_t>& sDeltaDm_skij,
                                             opt_const_view_4D_t DeltaH0_skij,
                                             const sArray_t<Array_view_4D_t>& sDeltaF_skij,
                                             const sArray_t<Array_view_4D_t>* sDeltaDm_src,
                                             bool fix_density,
                                             opt_const_view_5D_t DeltaH_wskij) {
  utils::check(_cached_G_wskij != nullptr,
               "lr_dyson: cached G(iω) not set. Call set_cached_G_omega() first.");
  _Timer.start("LR_DYSON");
  _Timer.start("LR_DYSON_DM_ONLY");
  // A ΔG(τ) left by an earlier full pass belongs to a different ΔDm.
  _dDeltaG_tau_buffer.reset();

  // The (block, ω) pairs are dealt out to the ranks in contiguous runs, so every rank has work when there are fewer
  // blocks than ranks. Every block of the run is accumulated in the private matrix `part`; a block whose ω sum lies in
  // one rank is then copied to this node's copy of ΔDm, and the (at most two) blocks cut by the run boundaries are
  // handed to the node and combined below.
  // The blocks computed on other nodes stay zero until the sum over the nodes.
  sDeltaDm_skij.set_zero();
  auto G_w = _cached_G_wskij->local();
  auto DeltaDm = sDeltaDm_skij.local();
  nda::matrix<ComplexType> X(_nbnd, _nbnd);
  nda::matrix<ComplexType> X_w(_nbnd, _nbnd);
  nda::matrix<ComplexType> XG(_nbnd, _nbnd);
  nda::matrix<ComplexType> part(_nbnd, _nbnd);
  const long blocks = _stars ? long(_stars->k.representatives.size()) : _ns * _nkpts_ibz;
  const long node_size = _context->node_comm.size();
  if (!_dm_only_parts)
    _dm_only_parts.emplace(*_context, std::array<long, 3>{2 * node_size, _nbnd, _nbnd}, /*zero_init=*/false);
  auto parts = _dm_only_parts->local();
  // Block of each private partial of this rank (-1: none); gathered over the node afterwards
  std::array<long, 2> part_block = {-1, -1};
  auto [u0, u1] = itertools::chunk_range(0, blocks * _nw, long(_context->comm.size()), long(_context->comm.rank()));
  for (long b = u0 / _nw; u0 < u1 and b * _nw < u1; ++b) {
    const long iw0 = std::max(u0, b * _nw) - b * _nw, iw1 = std::min(u1, (b + 1) * _nw) - b * _nw;
    const bool whole = (iw0 == 0 and iw1 == _nw);   // this rank owns the whole ω sum of the block
    const long s = b / _nkpts_ibz;
    const long ik = _stars ? _stars->k.representatives[b] : b % _nkpts_ibz;
    const long ikq = _kpq_map(ik);
    // ΔDm(k) is accumulated in a private matrix; the source ΔDm enters once per block, with the run that holds ω index 0
    if (iw0 == 0 and sDeltaDm_src) part = sDeltaDm_src->local()(s, ik, nda::range::all, nda::range::all);
    else part = ComplexType(0.0);
    X = sDeltaF_skij.local()(s, ik, nda::range::all, nda::range::all);
    if (DeltaH0_skij) X += (*DeltaH0_skij)(s, ik, nda::range::all, nda::range::all);
    // ΔDm(k) += c_ω · G_{k+q}(iω) · X(k) · G_k(iω)
    const long ik_g = _ibz_G_map ? _ibz_G_map->kp_to_ibz(ik) : ik;
    const bool tr_k = _ibz_G_map && _ibz_G_map->kp_trev(ik);
    const long ikq_g = _ibz_G_map ? _ibz_G_map->kp_to_ibz(ikq) : ikq;
    const bool tr_kq = _ibz_G_map && _ibz_G_map->kp_trev(ikq);
    for (long iw = iw0; iw < iw1; ++iw) {
      auto G_k = G_w(iw, s, ik_g, nda::range::all, nda::range::all);
      auto G_kq = G_w(iw, s, ikq_g, nda::range::all, nda::range::all);
      if (DeltaH_wskij) {
        // With a dynamic source, X(iω) = X + ΔH(iω)
        const long k_H = (_stars && DeltaH_wskij->extent(2) == long(_stars->k.representatives.size())) ? b : ik;
        X_w = X + (*DeltaH_wskij)(iw, s, k_H, nda::range::all, nda::range::all);
        if (tr_k) nda::blas::gemm(_c_beta_w(iw), X_w, nda::transpose(G_k), ComplexType(0.0), XG);
        else      nda::blas::gemm(_c_beta_w(iw), X_w, G_k, ComplexType(0.0), XG);
      } else {
        // Static X only: one X per (s, k)
        if (tr_k) nda::blas::gemm(_c_beta_w(iw), X, nda::transpose(G_k), ComplexType(0.0), XG);
        else      nda::blas::gemm(_c_beta_w(iw), X, G_k, ComplexType(0.0), XG);
      }
      if (tr_kq) nda::blas::gemm(ComplexType(1.0), nda::transpose(G_kq), XG, ComplexType(1.0), part);
      else       nda::blas::gemm(ComplexType(1.0), G_kq, XG, ComplexType(1.0), part);
    }
    if (whole) {
      // Sole owner of the block's ω sum: ΔDm(k) is final in this node's copy
      DeltaDm(s, ik, nda::range::all, nda::range::all) = part;
    } else {
      // Hand the private partial to the node: slot 0 is the run's first block, slot 1 its last
      const int slot = (b == u0 / _nw) ? 0 : 1;
      parts(2 * _context->node_comm.rank() + slot, nda::ellipsis{}) = part;
      part_block[slot] = b;
    }
  }
  // Add the partials of each cut block, in slot order, to this node's copy of ΔDm: the node ranks share the work by block
  _dm_only_parts->node_sync();
  std::vector<long> node_part_block(2 * node_size);
  _context->node_comm.all_gather_n(part_block.data(), 2, node_part_block.data());
  {
    long n_seen = 0;
    for (long slot = 0; slot < 2 * node_size; ++slot) {
      const long b = node_part_block[slot];
      if (b < 0 or std::find(node_part_block.begin(), node_part_block.begin() + slot, b) != node_part_block.begin() + slot) continue;
      if (n_seen++ % node_size != _context->node_comm.rank()) continue;
      const long s = b / _nkpts_ibz;
      const long ik = _stars ? _stars->k.representatives[b] : b % _nkpts_ibz;
      auto DeltaDm_k = DeltaDm(s, ik, nda::range::all, nda::range::all);
      for (long t = slot; t < 2 * node_size; ++t)
        if (node_part_block[t] == b) DeltaDm_k += parts(t, nda::ellipsis{});
    }
  }
  if (_stars) {
    // Only the representatives are nonzero; the others are rebuilt by expand
    math::shm::reduce_representatives(sDeltaDm_skij, _stars->k.representatives);
    _Timer.start("LR_DYSON_EXPAND");
    _stars->expand(*_context, sDeltaDm_skij, _vector, _tr_odd);
    _Timer.stop("LR_DYSON_EXPAND");
  } else sDeltaDm_skij.all_reduce_parallel();
  _Timer.stop("LR_DYSON_DM_ONLY");

  const ComplexType Delta_mu = apply_fix_density(sDeltaDm_skij, fix_density);

  _Timer.stop("LR_DYSON");
  print_timers(3);
  return Delta_mu;
}


void lr_dyson::materialize_DeltaG_tau(sArray_t<Array_view_5D_t>& sDeltaG_tskij) {
  // Once per solve: the gather consumes the buffer, so a second call throws
  // instead of leaving its array with a stale ΔG(τ).
  utils::check(bool(_dDeltaG_tau_buffer),
               "lr_dyson::materialize_DeltaG_tau: no ΔG(τ) to replicate. Either "
               "solve_lr_dyson() has not run since the last call, or ΔG(τ) was "
               "already replicated.");

  _Timer.start("LR_DYSON_GATHER");
  math::nda::gather_to_shm(*_dDeltaG_tau_buffer, sDeltaG_tskij, &_Timer);
  _Timer.stop("LR_DYSON_GATHER");

  _dDeltaG_tau_buffer.reset();
}


template<typename DeltaDm_t>
ComplexType lr_dyson::compute_lr_Nelec(const DeltaDm_t& sDeltaDm_skij) {
  // ΔN = Tr[S · ΔDm] = Σ_k w_k Tr[S(k) · ΔDm(k)]
  utils::check(_is_q_gamma,
               "compute_lr_Nelec: ΔN is not well-defined for q≠0. "
               "This function should only be called for q=0 perturbations.");

  auto k_weight = _dyson.MF()->k_weight();
  auto S_loc = _dyson.sS_skij().local();
  auto DeltaDm_loc = sDeltaDm_skij.local();

  // Spin factor: for unpolarized calculations (ns=1, npol=1), count each electron twice
  double spin_factor = (_ns == 1 && _dyson.MF()->npol() == 1) ? 2.0 : 1.0;

  ComplexType DeltaN(0.0);

  // (s, k) is distributed over the whole communicator — ΔDm and S are both shared
  // per node, so any rank can evaluate any item.
  int rank = _context->comm.rank();
  int size = _context->comm.size();
  nda::matrix<ComplexType> buffer(_nbnd, _nbnd);
  for (int i = rank; i < _ns * _nkpts_ibz; i += size) {
    int is = i / _nkpts_ibz;
    int ik = i % _nkpts_ibz;
    auto S_k = S_loc(is, ik, nda::range::all, nda::range::all);
    auto DeltaDm_k = DeltaDm_loc(is, ik, nda::range::all, nda::range::all);

    // Tr[S · ΔDm] via matrix multiply and trace
    nda::blas::gemm(ComplexType(1.0), S_k, DeltaDm_k, ComplexType(0.0), buffer);
    DeltaN += k_weight(ik) * nda::trace(buffer);
  }

  DeltaN = _context->comm.all_reduce_value(DeltaN);
  // after the reduce, so it multiplies the total exactly once
  DeltaN *= spin_factor;

  app_log(3, "compute_lr_Nelec: ΔN = {:.6e} {:+.6e}i", DeltaN.real(), DeltaN.imag());
  return DeltaN;
}


void lr_dyson::build_dmu_response() {
  // Builds the whole Δμ-response cache: dG/dμ(τ), dDm/dμ and dN/dμ. They all
  // come from one Dyson pass, so they are produced together and never separately.
  //
  // ΔG(k,iω) = G_{k+q}·[ΔH0 + ΔF + ΔΣ + ΔV_QPGW − Δμ·S]·G_k is affine in Δμ:
  //   ΔG(Δμ) = ΔG(0) + Δμ·dG/dμ,   dG/dμ(k,iω) = −G_{k+q}(iω)·S(k)·G_k(iω),
  // and w_to_tau / tau_to_beta are linear, so ΔDm = −ΔG(β⁻) obeys the same
  // relation with dDm/dμ = −(dG/dμ)(β⁻). fix_density therefore needs one Dyson
  // pass and an axpy, not two passes.
  //
  // dG/dμ is built by the Dyson kernel itself, with a zero one-body perturbation,
  // no ΔΣ/ΔV_QPGW and Δμ = 1 ⇒ X = −S. Then ΔG(0) = 0 and the pass returns
  // exactly ΔG(Δμ=1) = dG/dμ and ΔDm(Δμ=1) = dDm/dμ, with no post-hoc sign to
  // get wrong, and laid out the way the real solve lays out its ΔG(τ) by
  // construction.
  utils::check(_is_q_gamma,
               "build_dmu_response: the Δμ response is not meaningful for q≠0. "
               "This should only be called for q=0 perturbations.");
  utils::check(_cached_G_wskij != nullptr,
               "build_dmu_response: cached G(iω) not set. "
               "Call set_cached_G_omega() first.");

  auto sZero_skij = math::shm::make_shared_array<Array_view_4D_t>(
      *_context, {_ns, _nkpts_ibz, _nbnd, _nbnd});
  auto sdDm_dmu_skij = math::shm::make_shared_array<Array_view_4D_t>(
      *_context, {_ns, _nkpts_ibz, _nbnd, _nbnd});

  app_log(3, "build_dmu_response: building dG/dμ(τ) = ∂ΔG(τ)/∂Δμ");
  solve_lr_dyson_impl(sdDm_dmu_skij, /*DeltaH0_skij=*/std::nullopt, sZero_skij,
                      /*opt_dDeltaSigma_wskij=*/nullptr, /*Delta_mu=*/1.0,
                      static_cast<const sArray_t<Array_view_4D_t>*>(nullptr),
                      /*DeltaH_wskij=*/std::nullopt);

  utils::check(bool(_dDeltaG_tau_buffer),
               "build_dmu_response: the Dyson pass retained no ΔG(τ).");
  _dG_dmu_tskij.emplace(std::move(*_dDeltaG_tau_buffer));
  _dDeltaG_tau_buffer.reset();
  _sdDm_dmu_skij.emplace(std::move(sdDm_dmu_skij));

  // N = Tr[S·Dm] summed over k with the spin factor, so differentiating at fixed
  // everything-else gives dN/dμ = spin·Σ_k w_k Tr[S(k)·(dDm/dμ)(k)] — exactly
  // compute_lr_Nelec of the response matrix. Taking it from the response rather
  // than from a separate (G·S·G)(β⁻) loop keeps one definition of dN/dμ, and it
  // is the one the Δμ = -ΔN(0)/(dN/dμ) closed form must be consistent with for
  // the axpy to land on ΔN = 0.
  // dN/dμ is a property of the unperturbed state (the response to the Hermitian source -S), so real;
  // compute_lr_Nelec returns a complex number for the ΔN of a non-Hermitian source.
  _cached_dN_dmu = std::real(compute_lr_Nelec(*_sdDm_dmu_skij));
  _dN_dmu_cached = true;
  app_log(2, "build_dmu_response: dN/dμ = {:.12e} (cached)", _cached_dN_dmu);

  // This ran one full Dyson pass through the shared sub-clocks. It happens once,
  // before any solve, and lr_driver already bills it to LR_DRIVER_SETUP_DELTAMU,
  // so clear them here and leave the LR Dyson report counting SCF-loop work only.
  _Timer.reset();
}


// Template instantiations
template ComplexType lr_dyson::solve_lr_dyson(
    sArray_t<Array_view_4D_t>&,
    opt_const_view_4D_t,
    const sArray_t<Array_view_4D_t>&,
    const sArray_t<Array_view_5D_t>*,
    bool,
    const sArray_t<Array_view_4D_t>*,
    opt_const_view_5D_t);

template ComplexType lr_dyson::compute_lr_Nelec(
    const sArray_t<Array_view_4D_t>&);

void lr_total_one_body_perturbation_w(utils::mpi_context_t<mpi3::communicator>& mpi, imag_axes_ft::IAFT const& FT,
                                      opt_const_view_4D_t DeltaH0_skij,
                                      sArray_t<Array_view_4D_t> const& sDeltaF_skij,
                                      sArray_t<Array_view_5D_t> const* sDeltaSigma_tskij,
                                      sArray_t<Array_view_5D_t>& sH_wskij,
                                      lr_field_stars const* stars) {
  decltype(nda::range::all) all;
  auto [nw, ns, nk, nb, nb2] = sH_wskij.shape();
  if (sDeltaSigma_tskij) {
    // 1.1 Make ΔΣ(τ) written by other ranks visible, and H(iω) free to be overwritten (earlier readers are done)
    utils::check(sDeltaSigma_tskij->shape() == std::array<long, 5>{FT.nt_f(), ns, nk, nb, nb2} and
                     sH_wskij.shape() == std::array<long, 5>{FT.nw_f(), ns, nk, nb, nb2},
                 "lr_total_one_body_perturbation_w: ΔΣ(tau) must be (nt_f, ns, nk, nb, nb) and H(iw) (nw_f, ns, nk, nb, nb) of the same IAFT.");
    sDeltaSigma_tskij->node_comm()->barrier();
    sH_wskij.node_sync();
    // 1.2 H(iω)_sk = FT.tau_to_w ΔΣ(τ)_sk, for the (s,k) strided over this node's ranks
    nda::array<ComplexType, 3> H_t(FT.nt_f(), nb, nb2), H_w(FT.nw_f(), nb, nb2);
    for (long sk = mpi.node_comm.rank(); sk < ns * nk; sk += mpi.node_comm.size()) {
      long is = sk / nk, ik = sk % nk;
      H_t = sDeltaSigma_tskij->local()(all, is, ik, all, all);
      FT.tau_to_w(H_t, H_w, imag_axes_ft::fermion);
      sH_wskij.local()(all, is, ik, all, all) = H_w;
    }
    sH_wskij.node_sync();
  } else {
    // 1.1 Σ-free kernel: H(iω) = 0
    sH_wskij.set_zero();
  }
  // 2. H(iω) += ΔH0 + ΔF at every iω, for the (s,k) strided over this node's ranks
  const bool compact = (stars && nk == long(stars->k.representatives.size()) && nk < sDeltaF_skij.shape()[1]);
  nda::matrix<ComplexType> one_body(nb, nb2);
  for (long sk = mpi.node_comm.rank(); sk < ns * nk; sk += mpi.node_comm.size()) {
    long is = sk / nk, slot = sk % nk;
    long ik = compact ? stars->k.representatives[slot] : slot;
    one_body = sDeltaF_skij.local()(is, ik, all, all);
    if (DeltaH0_skij) one_body += (*DeltaH0_skij)(is, ik, all, all);
    for (long n = 0; n < nw; ++n) sH_wskij.local()(n, is, slot, all, all) += one_body;
  }
  // 3. Publish H(iω) to the node
  sH_wskij.node_sync();
}

} // namespace methods
