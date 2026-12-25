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


#include <algorithm>
#include <cstdlib>
#include <limits>
#include <optional>

#include "scf_common.hpp"
#include "hamiltonian/one_body_hamiltonian.hpp"
#include "mean_field/MF.hpp"
#include "mean_field/mf_utils.hpp"
#include "utilities/mpi_context.h"
#include "utilities/element_partition.hpp"
#include "utilities/h5_flat_slice.hpp"
#include "methods/tools/chkpt_utils.h"
#include "simple_dyson.h"
#include "numerics/iter_scf/commutator_residual.hpp"

namespace methods {

double compute_Nelec(double mu, const nda::array<ComplexType, 4> &spectra,
                     const mf::MF &mf, const imag_axes_ft::IAFT &FT, mpi3::communicator &comm) {
  auto [_nw, _ns, nkpts, _nbnd] = spectra.shape();
  nda::array<ComplexType, 2> Xw(_nw, _ns);
  Xw() = 0.0;
  nda::array<ComplexType, 2> Xt(FT.nt_f(), _ns);
  nda::array<ComplexType, 1> nelecs(_ns);
  auto k_weight = mf.k_weight();
  double scl = (_ns == 1 and mf.npol() == 1 ? -2.0 : -1.0); 

  // 1. Xw(n, s) = sum_{k, b < nbnd_k(k)} w_k / (iw_n + mu - e_{nskb}); the frequencies are striped over comm, each rank
  //    holds zero rows elsewhere and the sum over ranks completes Xw (adding exact zeros)
  auto [n_begin, n_end] = itertools::chunk_range(0, long(_nw), long(comm.size()), long(comm.rank()));
  for (long n = n_begin; n < n_end; ++n) {
    long wn = FT.wn_mesh()(n);
    ComplexType omega_mu = FT.omega(wn) + mu;
    for (size_t is = 0; is < _ns; ++is) {
      for (size_t ik = 0; ik < nkpts; ++ik) {
        size_t nb_k = mf.nbnd_k(ik);
        for (size_t ib = 0; ib < nb_k; ++ib) {
          Xw(n, is) += k_weight(ik) / (omega_mu - spectra(n, is, ik, ib));
        }
      }
    }
  }

  comm.all_reduce_in_place_n(Xw.data(), Xw.size(), std::plus<>{});
  // 2. Xw -> Xt -> n_elec
  FT.w_to_tau_w_weighted(Xw, Xt, imag_axes_ft::fermion);
  FT.tau_to_beta(Xt, nelecs);

  ComplexType nelec = scl*std::accumulate(nelecs.begin(),nelecs.end(),ComplexType(0.0));
  if (std::abs(nelec.imag()) / mf.nelec() >= 1e3*FT.eps()) {
    app_log(1, "[WARNING] nelec.imag()/nelec_target = {}", nelec.imag() / mf.nelec());
  }

  // 3. The mu search branches on the result and the reduce above is collective: every rank must take the same branches,
  //    so every rank returns the value of rank 0
  double nelec_root = nelec.real();
  comm.broadcast_n(&nelec_root, 1, 0);
  return nelec_root;
}

template<typename X_t, nda::ArrayOfRank<1> Array1D>
auto eval_hf_energy(const X_t &sDm_skij, const X_t &sF_skij, const X_t &sH0_skij,
                    Array1D &k_weight, bool F_has_H0)
  -> std::tuple<double, double> {
  auto [ns, nkpts, nbnd, nbnd2] = sDm_skij.shape();
  // HF energy = Tr[Dm*H0] + 0.5*Tr[Dm*F] + e_nuc
  nda::matrix<ComplexType> buffer(nbnd, nbnd);
  ComplexType e_1e(0.0, 0.0);
  ComplexType e_hf(0.0, 0.0);
  for (size_t is = 0; is < ns; ++is) {
    for (size_t ik = 0; ik < nkpts; ++ik) {
      nda::matrix_const_view<ComplexType> Dm_ij =
          sDm_skij.local()(is, ik, nda::ellipsis{});
      nda::matrix_const_view<ComplexType> F_ij =
          sF_skij.local()(is, ik, nda::ellipsis{});
      nda::matrix_const_view<ComplexType> H0_ij =
          sH0_skij.local()(is, ik, nda::ellipsis{});

      buffer = Dm_ij * H0_ij;
      auto diag_H0 = nda::diagonal(buffer);
      e_1e += k_weight(ik) * nda::sum(diag_H0);

      buffer = (F_has_H0)? 0.5 * Dm_ij * (F_ij - H0_ij) : 0.5 * Dm_ij * F_ij;
      auto diag_F = nda::diagonal(buffer);
      e_hf += k_weight(ik) * nda::sum(diag_F);
    }
  }
  // MAM: need to know npol here, scale only when npol==1 and ns==1
  RealType spin_factor = (ns == 2) ? 1.0 : 2.0;
  e_1e *= spin_factor;
  e_hf *= spin_factor;
  // TODO CNY: _MF->e_nuc() is missing
  if (e_1e.imag() / e_1e.real() >= 1e-8) {
    app_log(1, "[WARNING] e_1e.imag()/e_1e.real() = {}, e_1e.imag() = {}, e_1e.real() = {}",
            e_1e.imag()/e_1e.real(), e_1e.imag(), e_1e.real());
  }
  if (e_hf.imag() / e_hf.real() >= 1e-8) {
    app_log(1, "[WARNING] e_hf.imag()/e_hf.real() = {}, e_hf.imag() = {}, e_hf.real() = {}",
            e_hf.imag()/e_hf.real(), e_hf.imag(), e_hf.real());
  }
  return std::make_tuple(e_1e.real(), e_hf.real());
}

template<typename comm_t, typename X_t, nda::ArrayOfRank<1> Array1D>
double eval_corr_energy(comm_t& comm, const imag_axes_ft::IAFT &FT,
                        const X_t & G_shm, const X_t & Sigma_shm,
                        Array1D &k_weight) {
  decltype(nda::range::all) all;
  int nw = FT.nw_f();
  auto [nts, ns, nkpts, nbnd, nbnd2] = G_shm.shape();
  nda::array<ComplexType, 2> SigmaG_ws(nw, ns);
  SigmaG_ws() = ComplexType(0.0);

  int size = comm.size();
  int rank = comm.rank();
  comm.barrier();
  // 1. SigmaG(iw, s) = sum_k w_k sum_ij Sigma_ij(k) G_ji(k). The items are (s, k, range of i), so that all ranks work also if ns*nk < size:
  //    nparts ranges of i per (s, k)
  const long nsk = long(ns) * long(nkpts);
  const long nparts = std::min<long>(nbnd, (size + nsk - 1) / nsk);
  for (long item = rank; item < nsk * nparts; item += size) {
    const long sk = item / nparts, is = sk / nkpts, ik = sk % nkpts;
    auto [i0, i1] = itertools::chunk_range(0, long(nbnd), nparts, item % nparts);
    const long ni = i1 - i0;
    // 2. Sigma_ij(tau) and Gt_ij(tau) = G_ji(tau) of the range, both (tau, i, j)
    nda::array<ComplexType, 3> Sigma_t = Sigma_shm.local()(all, is, ik, nda::range(i0, i1), all);
    nda::array<ComplexType, 3> G_t(nts, ni, nbnd);
    auto G = G_shm.local();
    for (long it = 0; it < long(nts); ++it)
      for (long j = 0; j < long(nbnd); ++j)
        for (long i = 0; i < ni; ++i) G_t(it, i, j) = G(it, is, ik, j, i0 + i);
    nda::array<ComplexType, 3> Sigma_w(nw, ni, nbnd), G_w(nw, ni, nbnd);
    FT.tau_to_w(Sigma_t, Sigma_w, imag_axes_ft::fermion);
    FT.tau_to_w(G_t, G_w, imag_axes_ft::fermion);
    auto Sigma_w_2D = nda::reshape(Sigma_w, std::array<long, 2>{nw, ni * nbnd});
    auto G_w_2D = nda::reshape(G_w, std::array<long, 2>{nw, ni * nbnd});
    for (long iw = 0; iw < nw; ++iw)
      SigmaG_ws(iw, is) += k_weight(ik) * nda::blas::dot(Sigma_w_2D(iw, all), G_w_2D(iw, all));
  }
  comm.all_reduce_in_place_n(SigmaG_ws.data(), SigmaG_ws.size(),
                             std::plus<>{});

  nda::array<ComplexType, 2> SigmaG_ts(nts, ns);
  nda::array<ComplexType, 1> SigmaG_beta_s(ns);
  FT.w_to_tau(SigmaG_ws, SigmaG_ts, imag_axes_ft::fermion);
  FT.tau_to_beta(SigmaG_ts, SigmaG_beta_s);

  // MAM: need to know npol here, scale only when npol==1 and ns==1
  RealType spin_factor = (ns == 2) ? 1.0 : 2.0;
  ComplexType e_corr = (-0.5 * spin_factor) * nda::sum(SigmaG_beta_s);
  if (e_corr.imag() / e_corr.real() >= 1e2*FT.eps()) {
    app_log(1, "[WARNING] e_corr.imag()/e_corr.real() = {}, e_corr.imag() = {}, e_corr.real() = {}",
            e_corr.imag()/e_corr.real(), e_corr.imag(), e_corr.real());
  }
  return e_corr.real();
}

template<typename comm_t, typename dyson_type, typename X_t, typename Xt_t>
auto eval_thermodynamic_properties(comm_t& comm, dyson_type &dyson, 
                                   const X_t &sF_skij, const Xt_t &sSigma_tskij, 
                                   const std::vector<double> &elec_energies, double Phi_dynamical, 
                                   double mu, bool F_has_H0) 
  -> thermodynamics_t {
  decltype(nda::range::all) all;

  auto MF = dyson.MF();
  auto FT = dyson.FT();

  auto npol = MF->npol();
  auto k_weight = MF->k_weight();

  auto beta = FT->beta();
  auto nt = FT->nt_f();
  auto nw = FT->nw_f();
  auto [ns, nkpts_ibz, nbnd, nbnd2] = sF_skij.shape();

  RealType spin_factor = (npol == 1 and ns == 1) ? 2.0 : 1.0;

  ComplexType Phi = elec_energies[1] + Phi_dynamical;
  ComplexType tr_Sigma_G = 2 * (elec_energies[1] + elec_energies[2]);

  int size = comm.size();
  int rank = comm.rank();

  // Evaluate Tr ln(-G0) in the (F, S) eigenbasis.
  ComplexType tr_ln_G0(0.0, 0.0);
  if (rank < ns * nkpts_ibz) {

    nda::matrix<ComplexType> F(nbnd, nbnd);
    nda::matrix<ComplexType> S_ij(nbnd, nbnd);
    for (size_t sk = rank; sk < ns * nkpts_ibz; sk += size) {
      size_t is = sk / nkpts_ibz;
      size_t ik = sk % nkpts_ibz;
      size_t nb_k = MF->nbnd_k(ik);
      // eigenvalues of the active block [0, nb_k): S is singular on the padding
      auto active = nda::range(nb_k);
      auto F_active = F(active, active);
      auto S_active = S_ij(active, active);
      if (F_has_H0) {
        F_active = sF_skij.local()(is, ik, active, active);
      } else {
        F_active = sF_skij.local()(is, ik, active, active) + dyson.sH0_skij().local()(is, ik, active, active);
      }
      S_active = dyson.sS_skij().local()(is, ik, active, active);
      auto eigenvalues = nda::linalg::eigenvalues(F_active, S_active);
      ComplexType buffer(0.0, 0.0);
      for (size_t ibnd = 0; ibnd < nb_k; ++ibnd) {
        if (eigenvalues(ibnd) - mu > 0) {
          buffer += std::log(1.0 + std::exp(-beta * (eigenvalues(ibnd) - mu)));
        } else {
          buffer += std::log(1.0 + std::exp(beta * (eigenvalues(ibnd) - mu)));
          buffer -= (eigenvalues(ibnd) - mu) * beta;
        }
      }
      tr_ln_G0 += buffer * k_weight(ik);
    }
  }
  comm.all_reduce_in_place_n(&tr_ln_G0, 1, std::plus<>{});
  tr_ln_G0 *= spin_factor / beta;

  auto tr_ln_1_minus_G0_Sigma_w = nda::array<ComplexType, 2>::zeros({nw, 1});
  size_t n_wsk = nw * ns * nkpts_ibz;
  // Diagnostic for the |det(1 - G0 Sigma)| evaluation. 
  double min_U_diag_abs = std::numeric_limits<double>::max();
  double max_U_diag_abs = 0.0;
  
  if (rank < n_wsk) {
    auto I = nda::eye<ComplexType>(nbnd);
    nda::array<ComplexType, 3> Sigma_t_ij(nt, nbnd, nbnd);
    // Buffer allocations
    //   buffer_a: Sigma_w_ij -> one_minus_G0_Sigma_w
    //   buffer_b: F
    //   buffer_c: G0_inv    -> gemm/LU buffer
    nda::matrix<ComplexType> buffer_a(nbnd, nbnd);
    nda::matrix<ComplexType> buffer_b(nbnd, nbnd);
    nda::matrix<ComplexType> buffer_c(nbnd, nbnd);
    nda::matrix<ComplexType, nda::F_layout> G0_Sigma_w_F_layout(nbnd, nbnd);
    nda::array<int, 1> ipiv(nbnd);
    auto& Sigma_w_ij            = buffer_a;
    auto& one_minus_G0_Sigma_w = buffer_a;
    auto& F                    = buffer_b;
    auto& G0_inv               = buffer_c;

    for (size_t wsk = rank; wsk < n_wsk; wsk += size) {
      size_t n  = wsk / (ns * nkpts_ibz);
      size_t sk = wsk % (ns * nkpts_ibz);
      size_t is = sk / nkpts_ibz;
      size_t ik = sk % nkpts_ibz;

      auto wn = FT->wn_mesh()(n);
      ComplexType omega_mu = FT->omega(wn) + mu;

      // tau_to_w reshapes (hence requires a contiguous input), so copy the
      // (nt, nbnd, nbnd) slice for this (is, ik) into the contiguous scratch
      // buffer before transforming frequency n.
      Sigma_t_ij = sSigma_tskij.local()(all, is, ik, all, all);
      FT->tau_to_w(Sigma_t_ij, Sigma_w_ij, imag_axes_ft::fermion, n);

      if (F_has_H0) {
        F = sF_skij.local()(is, ik, all, all);
      } else {
        F = sF_skij.local()(is, ik, all, all) + dyson.sH0_skij().local()(is, ik, all, all);
      }
      // calculate G_0 \Sigma by solving G_0^{-1} X = \Sigma
      G0_inv = omega_mu * dyson.sS_skij().local()(is, ik, all, all) - F;
      // unit diagonal on the padded block [nb_k, nbnd) keeps G0_inv non-singular
      for (size_t i = MF->nbnd_k(ik); i < nbnd; ++i) G0_inv(i, i) = ComplexType(1.0);
      // nda tensor branch requires F_layout. 
      G0_Sigma_w_F_layout = Sigma_w_ij;
      nda::lapack::getrf(G0_inv, ipiv);
      nda::lapack::getrs(G0_inv, G0_Sigma_w_F_layout, ipiv);
      one_minus_G0_Sigma_w = I - G0_Sigma_w_F_layout;
      // JHL: Is (1-G_0\Sigma) hermitian?
      nda::blas::gemm(1.0, nda::conj(nda::transpose(one_minus_G0_Sigma_w)), one_minus_G0_Sigma_w, 0.0, buffer_c);
      nda::lapack::getrf(buffer_c, ipiv);
      for (size_t ibnd = 0; ibnd < nbnd; ++ibnd) {
        // Due to the pivoting in getrf, diagonals of U are not necessarily real, the determinant 
        // is therefore the product of the absolute values of diagonal elements of U. 
        double U_diag_abs = std::abs(buffer_c(ibnd, ibnd));
        min_U_diag_abs = std::min(min_U_diag_abs, U_diag_abs);
        max_U_diag_abs = std::max(max_U_diag_abs, U_diag_abs);
        tr_ln_1_minus_G0_Sigma_w(n, 0) += std::log(U_diag_abs) * 0.5 * k_weight(ik);
      }
    }
  }
  comm.all_reduce_in_place_n(tr_ln_1_minus_G0_Sigma_w.data(),
                             tr_ln_1_minus_G0_Sigma_w.size(), std::plus<>{});

  // Checking min/max |U(i,i)| as a proxy to see whether 1-G0S is singular or not. 
  comm.all_reduce_in_place_n(&min_U_diag_abs, 1, mpi3::min<>{});
  comm.all_reduce_in_place_n(&max_U_diag_abs, 1, mpi3::max<>{});
  constexpr double rcond_thresh = 1e-12;
  if (min_U_diag_abs < rcond_thresh * max_U_diag_abs) {
    app_log(1, "[WARNING] eval_thermodynamic_properties: (1-G0*Sigma) is (near-)singular "
               "(min/max |U(i,i)| of (1-G0*Sigma)^dag (1-G0*Sigma) = {} < {}); "
               "Tr ln(1-G0*Sigma) is unreliable.",
            min_U_diag_abs / max_U_diag_abs, rcond_thresh);
  }

  auto tr_ln_1_minus_G0_Sigma_t = nda::array<ComplexType, 2>::zeros({nt, 1});
  FT->w_to_tau(tr_ln_1_minus_G0_Sigma_w, tr_ln_1_minus_G0_Sigma_t, imag_axes_ft::fermion);

  auto tr_ln_1_minus_G0_Sigma_beta = nda::array<ComplexType, 1>::zeros({1});
  FT->tau_to_beta(tr_ln_1_minus_G0_Sigma_t, tr_ln_1_minus_G0_Sigma_beta);
  tr_ln_1_minus_G0_Sigma_beta(0) *= -1 * spin_factor;

  ComplexType grand_potential = Phi - tr_Sigma_G - tr_ln_G0 - tr_ln_1_minus_G0_Sigma_beta(0);

  app_log(1, "\n");
  app_log(1, "Grand potential contributions");
  app_log(1, "--------------------");
  app_log(1, "  Luttinger-Ward:                  {:>20.12f} a.u.", Phi.real());
  app_log(1, "  tr G*Sigma:                      {:>20.12f} a.u.", -tr_Sigma_G.real());
  app_log(1, "  tr ln(-G0):                      {:>20.12f} a.u.", -tr_ln_G0.real());
  app_log(1, "  tr ln(1-G0*Sigma):               {:>20.12f} a.u.", -tr_ln_1_minus_G0_Sigma_beta(0).real());
  app_log(1, "  total grand potential:           {:>20.12f} a.u.", grand_potential.real());
  app_log(1, "\n");

  // Sanity check for the imaginary-time Fourier-transform accuracy: the input
  // to w_to_tau is real, so a non-negligible imaginary part in the result is FT
  // noise. The threshold is therefore tied to the FT accuracy.
  if (std::abs(tr_ln_1_minus_G0_Sigma_beta(0).imag()) >= 1e2 * FT->eps()) {
    app_log(1, "[WARNING] Abs (Tr ln(1-G0*Sigma).imag()) = {},\n", tr_ln_1_minus_G0_Sigma_beta(0).imag());
    app_log(1, "          (Tr ln(1-G0*Sigma)).imag() = {},\n", tr_ln_1_minus_G0_Sigma_beta(0).imag());
  }

  // evaluate n_electron on-the-fly here. 
  nda::array<ComplexType, 4> spectra(FT->nw_f(), MF->nspin(), MF->nkpts_ibz(), MF->nbnd());
  dyson.compute_eigenspectra(sF_skij, sSigma_tskij, spectra);
  double n_electron = compute_Nelec(mu, spectra, *MF, *FT, dyson.mpi()->comm);
  double helmholtz_free_energy = grand_potential.real() + mu * n_electron;
  double entropy = (elec_energies[3] - helmholtz_free_energy) * beta;

  app_log(1, "\n");
  app_log(1, "Electron thermodynamic properties");
  app_log(1, "--------------------");
  app_log(1, "  energy:                          {:>20.12f} a.u.", elec_energies[3]);
  app_log(1, "  grand potential:                 {:>20.12f} a.u.", grand_potential.real());
  app_log(1, "  Helmholtz free energy:           {:>20.12f} a.u.", helmholtz_free_energy);
  app_log(1, "  beta:                            {:>20.12f} a.u.", beta);
  app_log(1, "  entropy:                         {:>20.12f} a.u.", entropy);
  app_log(1, "  chemical potential:              {:>20.12f} a.u.", mu);
  app_log(1, "  number of electrons:             {:>20.12f}", n_electron);
  app_log(1, "\n");

  return thermodynamics_t{grand_potential.real(), helmholtz_free_energy, 
                          entropy, n_electron};
}

template<typename dyson_type, typename X_t, typename Xt_t>
void update_G(dyson_type &dyson, const mf::MF &mf, const imag_axes_ft::IAFT &FT, X_t & Dm, Xt_t &G,
              const X_t & F, const Xt_t &Sigma, double &mu, bool const_mu, sArray_t<Array_view_5D_t>* G_w) {
  app_log(2, "* Solving Green's function:");
  if(!const_mu) {
    dyson.Timer().start("UPDATE_MU");
    mu = update_mu(mu, dyson, mf, FT, F, Sigma);
    dyson.Timer().stop("UPDATE_MU");
  }
  dyson.solve_dyson(Dm, G, F, Sigma, mu, G_w);
}

namespace detail {
// For an augmented basis mf.eigval() is only diag(H_KS); the eigenvalues of the
// Dyson pencil are the spectrum the run actually samples. Report the two against
// each other, since the IAFT grid is sized from eigval (see log_spectrum_vs_wmax).
inline void log_augmented_spectrum(const mf::MF &mf,
                                   nda::array<ComplexType, 4> const& spectra) {
  if (not mf.is_augmented()) return;
  double ef = mf.efermi(), max_abs_E = 0.0;
  for (long i = 0; i < spectra.size(); ++i)
    max_abs_E = std::max(max_abs_E, std::abs(spectra.data()[i].real() - ef));
  mf::log_spectrum_vs_wmax(mf, max_abs_E, "Dyson eigenspectrum");
}
} // detail

template<typename dyson_type, typename X_t, typename Xt_t>
double update_mu_bisection(double old_mu, dyson_type& dyson, const mf::MF &mf,
                           const imag_axes_ft::IAFT &FT,
                           const X_t&F, const Xt_t&Sigma) {
  double nel_target = mf.nelec();
  double delta = 0.2;
  nda::array<ComplexType, 4> FpSigma_spectra(FT.nw_f(), mf.nspin(), mf.nkpts_ibz(), mf.nbnd());
  dyson.Timer().start("EIGENSPECTRA");
  dyson.compute_eigenspectra(F, Sigma, FpSigma_spectra);
  dyson.Timer().stop("EIGENSPECTRA");
  detail::log_augmented_spectrum(mf, FpSigma_spectra);
  auto eval_f = [&](double mu) {
    return compute_Nelec(mu, FpSigma_spectra, mf, FT, dyson.mpi()->comm) - nel_target;
  };

  double nel_old = compute_Nelec(old_mu, FpSigma_spectra, mf, FT, dyson.mpi()->comm);
  app_log(2, "Initial chemical potential (mu) = {}, nelec = {}", old_mu, nel_old);

  auto [mu, f_mu] = detail::update_mu_bisection_impl(old_mu, dyson.mu_tol(), delta, eval_f);
  double nel = f_mu + nel_target;
  app_log(1, "Chemical potential found (mu) = {} a.u.", mu);
  app_log(1, "Number of electrons per unit cell = {}", nel);
  return mu;
}

template<typename dyson_type, typename X_t, typename Xt_t>
double update_mu_midpoint(double old_mu, dyson_type& dyson, const mf::MF &mf,
                          const imag_axes_ft::IAFT &FT, const X_t&F,
                          const Xt_t&Sigma) {
  double nel_target = mf.nelec();
  double tol = dyson.mu_tol();
  double delta = 0.2;

  nda::array<ComplexType, 4> FpSigma_spectra(
      FT.nw_f(), mf.nspin(), mf.nkpts_ibz(), mf.nbnd());
  dyson.Timer().start("EIGENSPECTRA");
  dyson.compute_eigenspectra(F, Sigma, FpSigma_spectra);
  dyson.Timer().stop("EIGENSPECTRA");
  detail::log_augmented_spectrum(mf, FpSigma_spectra);

  auto eval_f = [&](double mu) {
    return compute_Nelec(mu, FpSigma_spectra, mf, FT, dyson.mpi()->comm) - nel_target;
  };

  double f_old = eval_f(old_mu);
  app_log(2, "Initial chemical potential (mu) = {}, nelec - target = {}",
          old_mu, f_old);

  auto [mu, f_mu, mu_left, mu_right] =
      detail::update_mu_midpoint_impl(old_mu, tol, delta, eval_f);
  double nel = f_mu + nel_target;
  app_log(1, "Chemical potential bounds found (mu_left, mu_right) = ({}, {}) a.u.",
          mu_left, mu_right);
  app_log(1, "Chemical potential found (mu) = {} a.u.", mu);
  app_log(1, "Number of electrons per unit cell = {}", nel);
  return mu;
}

template<typename dyson_type, typename X_t, typename Xt_t>
double update_mu(double old_mu, dyson_type& dyson, const mf::MF &mf,
                 const imag_axes_ft::IAFT &FT,
                 const X_t&F, const Xt_t&Sigma) {
  utils::check(dyson.mu_update_alg() == "bisection" or dyson.mu_update_alg() == "midpoint",
               "scf_common.cpp::update_mu: unknown mu update algorithm {}.", dyson.mu_update_alg());
  if (dyson.fixed_mu()) {
    double mu = *dyson.fixed_mu();
    nda::array<ComplexType, 4> FpSigma_spectra(FT.nw_f(), mf.nspin(), mf.nkpts_ibz(), mf.nbnd());
    dyson.compute_eigenspectra(F, Sigma, FpSigma_spectra);
    app_log(1, "Chemical potential fixed (mu) = {} a.u.", mu);
    app_log(1, "Number of electrons per unit cell = {}", compute_Nelec(mu, FpSigma_spectra, mf, FT, dyson.mpi()->comm));
    return mu;
  }
  if (dyson.mu_update_alg() == "bisection") {
    return update_mu_bisection(old_mu, dyson, mf, FT, F, Sigma);
  } else {
    return update_mu_midpoint(old_mu, dyson, mf, FT, F, Sigma);
  }
}

// For restart calculations or DMFT calculations, read the previous F and Sigma to be used for
// mixing from history. (In DMFT embedding, they are not available because every dmft_embed call
// starts from a fresh mixing state and mixes against the checkpoint iteration its caller selects:
// the GW result or a previous embedding iteration.) Read the group datasets[0]/iter{iteration-1}
// from checkpoint file h5_prefix + ".mbpt.h5".
void read_prev_state_from_checkpoint(iter_scf::mixing_state& mix_state, std::string h5_prefix,
                                     std::array<std::string,3> const& datasets, long iteration) {
  // This rank's element ranges of the flattened F and Sigma; a dataset missing from the
  // checkpoint (Sigma of an HF run) leaves its slice at zero
  auto [F_start, F_end] = mix_state.layout.F_startend();
  auto [S_start, S_end] = mix_state.layout.S_startend();
  mix_state.prev_vec.F = nda::zeros<ComplexType>(F_end - F_start);
  mix_state.prev_vec.S = nda::zeros<ComplexType>(S_end - S_start);
  // Every rank opens the file read-only; this runs once per run (once per dmft_embed call)
  std::string filename = h5_prefix + ".mbpt.h5";
  h5::file file(filename, 'r');
  h5::group grp(file);
  std::string grp_name = datasets[0]+"/iter"+std::to_string(iteration-1);
  utils::check(grp.has_subgroup(grp_name),
               "read_prev_state_from_checkpoint: {} does not exist in {}.", grp_name, filename);
  auto it_grp = grp.open_group(grp_name);
  // Read only this rank's slices (h5 hyperslabs), never the full arrays. Without Sigma
  // (S_size_total() == 0) datasets[2] is not read.
  if (it_grp.has_dataset(datasets[1]))
    utils::h5_read_flat_range<4>(it_grp, datasets[1], mix_state.F_shape, F_start, F_end,
                                 mix_state.prev_vec.F.data());
  if (mix_state.layout.S_size_total() > 0 and it_grp.has_dataset(datasets[2]))
    utils::h5_read_flat_range<5>(it_grp, datasets[2], mix_state.S_shape, S_start, S_end,
                                 mix_state.prev_vec.S.data());
  mix_state.has_prev = true;
}

template<typename comm_t, typename X_t>
auto mix_step(utils::mpi_context_t<comm_t> &context, iter_scf::mixing_state& mix_state,
              std::string const& h5_prefix, std::array<std::string,3> const& datasets,
              long iteration, X_t &sF_skij, iter_scf::hist_vec const* residual_vec,
              sArray_t<Array_view_5D_t> *sSigma_tskij)
  -> std::tuple<double, double> {
  // No previous accepted state in memory (restart, dmft_embed): read it from the checkpoint
  if (not mix_state.has_prev) read_prev_state_from_checkpoint(mix_state, h5_prefix, datasets, iteration);
  // Mix this rank's slices in place, after every rank's writes to the windows are visible
  std::array<double, 2> conv;
  sF_skij.node_sync();
  if (sSigma_tskij) { // F and Sigma
    sSigma_tskij->node_sync();
    conv = mix_state.step(context.comm, sF_skij.local(), sSigma_tskij->local(), residual_vec);
  } else { // F only
    conv = mix_state.step(context.comm, sF_skij.local(), residual_vec);
  }
  // Each rank wrote only its slices: fill every node's windows with the slices of the other ranks
  utils::complete_shared_slices(context, mix_state.layout.pmap(), sF_skij);
  if (sSigma_tskij) utils::complete_shared_slices(context, mix_state.layout.pmap(), *sSigma_tskij);
  return std::make_tuple(conv[0], conv[1]);  // convergence error of F and Sigma
}

template<typename comm_t, typename X_t>
void init_mixing_state(utils::mpi_context_t<comm_t> &context, iter_scf::iter_scf_t& iter_solver,
                       iter_scf::mixing_state& mix_state, X_t &sF_skij,
                       sArray_t<Array_view_5D_t> *sSigma_tskij) {
  // DIIS parameters of iter_solver (none for damping). min_subsp = 2: with one stored entry
  // the coefficient is c = 1 and the step would return that trial unmixed, so DIIS starts at
  // two entries (as the SCF DIIS did before). The first step stores none (needs_residual()
  // is false at steps() == 0).
  std::optional<iter_scf::diis_mixer::config> cfg;
  if (auto* dp = iter_solver.diis())
    cfg = iter_scf::diis_mixer::config{dp->mixing, dp->max_subsp_size, dp->warmup_iter,
                                         /*min_subsp=*/2, /*log_level=*/2,
                                         dp->restart_cond, dp->restart_stall};
  // Cut this rank's slices of the flattened F and Sigma (no Sigma: zero shape)
  std::array<long, 5> S_shape{};
  if (sSigma_tskij) S_shape = sSigma_tskij->shape();
  mix_state.init(context, sF_skij.shape(), S_shape, iter_solver.mixing(), cfg);
  app_log(2, "Mixing: element-sliced state active ({} parts over {} node(s), "
             "slice sizes F {} / Sigma {})",
          mix_state.layout.pmap().nparts, context.internode_comm.size(), mix_state.layout.F_len(), mix_state.layout.S_len());
}

// The DIIS residual of the Dyson SCF, the commutator C_t = [G, G_0^{-1} - Sigma] in tau
// (iter_scf::dyson_commutator), for the trial (F, Sigma) and the G, mu of the previous
// iteration. Called by solve_iterative at every DIIS step that stores an entry. Every node
// computes the whole commutator into its own node-shared window, striped over (s,k) across the
// ranks of the node (distinct blocks per rank, no reduce): G, F, Sigma are the same on every
// node, so no internode sum is needed, only a node_sync. The node-local residual pays off when
// ns*nk <= node size, since then every (s,k) block is computed by a distinct rank of each node.
template<typename MPI_Context_t, typename X_t, typename Xt_t>
auto compute_dyson_commutator_residual(MPI_Context_t &context, const imag_axes_ft::IAFT *FT,
                            const Xt_t& sG_tskij, X_t &sF_skij, Xt_t &sSigma_tskij, double mu,
                            const X_t& sS_skij, const X_t& sH0_skij) {
  // 1. Node-shared output, striped and without a zeroing pass (the pages of the new /dev/shm files read as zero; step 2 writes every block)
  auto [nt, ns, nk, nao, nao2] = sSigma_tskij.shape();
  math::shm::shared_array<Array_view_5D_t> sC_t(std::addressof(context.comm), std::addressof(context.internode_comm),
                                                std::addressof(context.node_comm), {nt, ns, nk, nao, nao2},
                                                /*zero_init=*/false, /*striped=*/true);
  sC_t.node_sync();
  // 2. C_t of every (s,k), striped over the ranks of this node
  iter_scf::dyson_commutator(
      context.node_comm, sC_t.local(), FT,
      sG_tskij.local(), sF_skij.local(), sSigma_tskij.local(), mu,
      sS_skij.local(), sH0_skij.local());
  // 3. Complete the window
  iter_scf::diis_timers::com_dist_fence.start();
  sC_t.node_sync();
  iter_scf::diis_timers::com_dist_fence.stop();
  return sC_t;
}

template<typename comm_t, typename X_t, typename Xt_t>
auto solve_iterative(utils::mpi_context_t<comm_t> &context, iter_scf::iter_scf_t& iter_solver,
                     long iteration, std::string h5_prefix,
                     X_t &sF_skij, Xt_t &sSigma_tskij, const imag_axes_ft::IAFT *FT,
                     std::array<std::string,3> datasets,
                     const Xt_t* sG_tskij, double mu,
                     const X_t* sS_skij, const X_t* sH0_skij)
  -> std::tuple<double, double> {
  double conv_F = 0;
  double conv_Sigma = 0;
  auto& mix_state = iter_solver.state();
  if (iteration == 1) { // Iteration 1: no mixing; the change from the MF, and the state becomes prev_vec
    // Change of F from the MF (scf/iter0) and max|Sigma|
    if (context.node_comm.root()) {
      auto F_mf = nda::make_regular(sF_skij.local());
      h5::file file(h5_prefix+".mbpt.h5", 'r');
      h5::group grp(file);
      if (grp.has_subgroup("scf/iter0")) {
        auto mf_grp = grp.open_group("scf/iter0");
        if (mf_grp.has_dataset("F_skij")) {
          nda::h5_read(mf_grp, "F_skij", F_mf);
        } else if (mf_grp.has_dataset("Heff_skij")) {
          // checkpoint from a qp scf
          nda::h5_read(mf_grp, "Heff_skij", F_mf);
          nda::array<ComplexType, 4> H0(F_mf.shape());
          auto sys_grp = grp.open_group("system");
          nda::h5_read(sys_grp, "H0_skij", H0);
          F_mf -= H0;
        }
      }
      F_mf -= sF_skij.local();
      auto Fmax_iter = max_element(F_mf.data(), F_mf.data()+F_mf.size(),
                                   [](auto a, auto b) { return std::abs(a) < std::abs(b); });
      conv_F =  std::abs((*Fmax_iter));
    }
    // max|Sigma| over the piece of this rank of the node-replicated array; the maximum over all ranks is taken below
    auto [S0, S1] = itertools::chunk_range(0, long(sSigma_tskij.local().size()), long(context.node_comm.size()), long(context.node_comm.rank()));
    if (S1 > S0) {
      auto Sigma_max_iter = max_element(sSigma_tskij.local().data() + S0, sSigma_tskij.local().data() + S1,
                                        [](auto a, auto b) { return std::abs(a) < std::abs(b); });
      conv_Sigma =  std::abs((*Sigma_max_iter));
    }
    // The convergence decisions of the caller (loop exit, final checkpoint) must agree on every rank: take the maximum over
    // all ranks, as the mixing of later iterations does (conv_F is nonzero on the node roots only)
    context.comm.all_reduce_in_place_n(&conv_F, 1, boost::mpi3::max<>{});
    context.comm.all_reduce_in_place_n(&conv_Sigma, 1, boost::mpi3::max<>{});
    // Every rank captures its slices of the iteration-1 state. No mixing is applied
    // at iteration 1, so this state is also the accepted previous state of the
    // first mixing.
    init_mixing_state(context, iter_solver, mix_state, sF_skij, &sSigma_tskij);
    mix_state.layout.store_slice(mix_state.prev_vec, sF_skij.local(), sSigma_tskij.local());
    mix_state.has_prev = true;
    context.comm.barrier();
  } else { // Later iterations: mix the trial (F, Sigma) with the previous accepted state
    iter_solver.metadata_log();
    // Restart: no mixing state yet; mix_step reads the previous state from the checkpoint
    if (not mix_state.initialized())
      init_mixing_state(context, iter_solver, mix_state, sF_skij, &sSigma_tskij);
    // Commutator residual of the trial, for the DIIS steps that store an entry
    std::optional<iter_scf::hist_vec> residual_vec;
    if (mix_state.needs_residual()) {
      utils::check(sG_tskij and sS_skij and sH0_skij,
                   "solve_iterative: the DIIS commutator residual needs G, S and H0.");
      auto sC_t = compute_dyson_commutator_residual(context, FT, *sG_tskij, sF_skij, sSigma_tskij, mu,
                                         *sS_skij, *sH0_skij);
      residual_vec.emplace();
      residual_vec->S = mix_state.layout.S_view_slice(sC_t.local()); // only the Sigma block of the commutator is non-zero
    }
    std::optional<iter_scf::diis_timers::ScopeLog> breakdown_log;
    if (iter_solver.iter_alg() == iter_scf::DIIS) breakdown_log.emplace();
    std::tie(conv_F, conv_Sigma) = mix_step(
        context, mix_state, h5_prefix, datasets, iteration, sF_skij,
        residual_vec ? &*residual_vec : nullptr, &sSigma_tskij);
    context.comm.barrier();
  }
  return std::make_tuple(conv_F, conv_Sigma);
}

template<typename dyson_type>
void write_mf_data(mf::MF &mf,
                   const imag_axes_ft::IAFT &ft, dyson_type &dyson,
                   std::string output) {
  auto mpi = mf.mpi();
  sArray_t<Array_view_4D_t> sF_skij(math::shm::make_shared_array<Array_view_4D_t>(
      *mpi, {mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()}));
  sArray_t<Array_view_4D_t> sDm_skij(math::shm::make_shared_array<Array_view_4D_t>(
      *mpi, {mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()}));
  sArray_t<Array_view_5D_t> G_shm(math::shm::make_shared_array<Array_view_5D_t>(
      *mpi, {ft.nt_f(), mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()}));
  sArray_t<Array_view_5D_t> Sigma_shm(math::shm::make_shared_array<Array_view_5D_t>(
      *mpi, {ft.nt_f(), mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()}));
  hamilt::set_fock(mf, dyson.PSP(), sF_skij, true, &dyson.sH0_skij());
  double mu = 0.0;

  // init Green's function. By default, we update mu as well.
  update_G(dyson, mf, ft, sDm_skij, G_shm, sF_skij, Sigma_shm, mu, false);

  chkpt::write_metadata(mpi->comm, mf, ft, dyson.sH0_skij(), dyson.sS_skij(), output);
  chkpt::dump_scf(mpi->comm, 0, sDm_skij, G_shm, sF_skij, Sigma_shm, mu, output);
}

template<typename MPI_Context_t>
auto read_greens_function(MPI_Context_t &context, mf::MF *mf,
                          std::string filename, long scf_iter, std::string scf_grp)
-> sArray_t<Array_view_5D_t> {
  using math::shm::make_shared_array;

  h5::file file(filename, 'r');
  h5::group grp(file);

  nda::array<double, 1> tau_mesh;
  auto iaft_grp = h5::group(file).open_group("imaginary_fourier_transform");
  auto tau_grp = iaft_grp.open_group("tau_mesh");
  nda::h5_read(tau_grp, "fermion", tau_mesh);
  int nts = tau_mesh.shape(0);
  int ns = mf->nspin();
  int nkpts_ibz = mf->nkpts_ibz();
  int nbnd = mf->nbnd();

  auto sG_tskij = make_shared_array<Array_view_5D_t>(context.comm, context.internode_comm,
                                                     context.node_comm, {nts, ns, nkpts_ibz, nbnd, nbnd});

  auto iter_grp = h5::group(file).open_group(scf_grp+"/iter"+std::to_string(scf_iter));
  if (iter_grp.has_dataset("G_tskij")) {
    // it's a Dyson type calculation -> read Green's function
    sG_tskij.node_sync();
    if (context.node_comm.root()) {
      auto Gloc = sG_tskij.local();
      nda::h5_read(iter_grp, "G_tskij", Gloc);
    }
    sG_tskij.node_sync();
  } else if (iter_grp.has_dataset("F_skij")) {
    // Dyson checkpoint with G omitted: chkpt_slim writes G only on the final
    // iteration, so a run killed mid-loop leaves intermediate groups G-less.
    utils::check(false,
        "read_greens_function: {}/iter{} is a Dyson checkpoint without G_tskij "
        "(chkpt_slim intermediate iteration). Request the final complete iteration "
        "or rerun with chkpt_slim disabled.", scf_grp, scf_iter);
  } else {
    // it's a qp type calculation -> construct the Green's function on-the-fly
    auto ft = imag_axes_ft::read_iaft(filename, false);
    auto sMO_skia = make_shared_array<Array_view_4D_t>(
        context.comm, context.internode_comm, context.node_comm, {ns, nkpts_ibz, nbnd, nbnd});
    auto sE_ska = make_shared_array<Array_view_3D_t>(
        context.comm, context.internode_comm, context.node_comm, {ns, nkpts_ibz, nbnd});
    double mu;

    sMO_skia.node_sync();
    if (context.node_comm.root()) {
      auto MO_loc = sMO_skia.local();
      auto E_loc = sE_ska.local();
      nda::h5_read(iter_grp, "MO_skia", MO_loc);
      nda::h5_read(iter_grp, "E_ska", E_loc);
    }
    sMO_skia.node_sync();
    h5::h5_read(iter_grp, "mu", mu);

    update_G(sG_tskij, sMO_skia, sE_ska, mu, ft);
  }
  context.comm.barrier();
  return sG_tskij;
}


template auto eval_hf_energy(const sArray_t<Array_view_4D_t>&, const sArray_t<Array_view_4D_t>&, const sArray_t<Array_view_4D_t>&,
                             nda::array_contiguous_const_view<double, 1>&, bool)
    -> std::tuple<double, double>;

template double eval_corr_energy(mpi3::communicator& comm, const imag_axes_ft::IAFT &,
                                 const sArray_t<Array_view_5D_t> &, const sArray_t<Array_view_5D_t> &,
                                 nda::array_contiguous_const_view<double, 1>&);

template auto eval_thermodynamic_properties(mpi3::communicator&, simple_dyson&, const sArray_t<Array_view_4D_t>&, 
                                            const sArray_t<Array_view_5D_t>&, const std::vector<double>&, 
                                            double, double, bool)
    -> thermodynamics_t;

template void update_G(simple_dyson &, const mf::MF &, const imag_axes_ft::IAFT &,
                       sArray_t<Array_view_4D_t> & Dm, sArray_t<Array_view_5D_t> &G,
                       const sArray_t<Array_view_4D_t> & F, const sArray_t<Array_view_5D_t> &Sigma, double&,
                       bool, sArray_t<Array_view_5D_t>*);

template double update_mu(double, simple_dyson&, const mf::MF &, const imag_axes_ft::IAFT &,
                          const sArray_t<Array_view_4D_t>&, const sArray_t<Array_view_5D_t>&);

template auto solve_iterative(utils::mpi_context_t<mpi3::communicator>&, iter_scf::iter_scf_t&, long, std::string,
                              sArray_t<Array_view_4D_t>&, sArray_t<Array_view_5D_t>&, const imag_axes_ft::IAFT*,
                              std::array<std::string,3>,
                              const sArray_t<Array_view_5D_t>*, double,
                              const sArray_t<Array_view_4D_t>*, const sArray_t<Array_view_4D_t>*)
         -> std::tuple<double, double>;

template void init_mixing_state(utils::mpi_context_t<mpi3::communicator>&, iter_scf::iter_scf_t&,
                                iter_scf::mixing_state&, sArray_t<Array_view_4D_t>&,
                                sArray_t<Array_view_5D_t>*);

template auto mix_step(utils::mpi_context_t<mpi3::communicator>&, iter_scf::mixing_state&,
                       std::string const&, std::array<std::string,3> const&, long,
                       sArray_t<Array_view_4D_t>&, iter_scf::hist_vec const*,
                       sArray_t<Array_view_5D_t>*)
         -> std::tuple<double, double>;

template void write_mf_data(mf::MF&, const imag_axes_ft::IAFT&, simple_dyson&,
                            std::string);
template auto read_greens_function(utils::mpi_context_t<>&, mf::MF*, std::string, long, std::string)
    -> sArray_t<Array_view_5D_t>;
} // methods
