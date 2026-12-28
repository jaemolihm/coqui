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


#ifndef COQUI_MADELUNG_UTILS_HPP
#define COQUI_MADELUNG_UTILS_HPP

#include <cmath>
#include <limits>
#include <numbers>

#include "IO/app_loggers.h"
#include "utilities/check.hpp"
#include "nda/nda.hpp"
#include "nda/blas.hpp"

namespace utils
{
/*
 * Routines to calculate Madelung constant
 */

auto estimate_ewald_params(int ndim, 
                           [[maybe_unused]] nda::ArrayOfRank<2> auto const& lattv, 
                           nda::ArrayOfRank<2> auto const& recv, 
                           nda::ArrayOfRank<1> auto const& fft_mesh, 
                           double prec=1e-8)
  -> std::tuple<double, double> {
  double alpha = 0.0, r_cut = 0.0;
  if( ndim == 2 ) { 
    double Gmax = std::min( fft_mesh(0)/2 * std::sqrt(recv(0,0)*recv(0,0) + recv(0,1)*recv(0,1)),
                            fft_mesh(1)/2 * std::sqrt(recv(1,0)*recv(1,0) + recv(1,1)*recv(1,1)) ); 
    // this is approximate right now, using the fact that exp(-x*x) > erfc(x)
    double log_prec = std::log(prec / (4*M_PI*std::pow(Gmax+1e-100, 2)) );
    //double log_prec = std::log(prec * std::pow(Gmax+1e-100, 2) / (4*M_PI) );
    alpha = std::sqrt( -std::pow(Gmax, 2) / (4*log_prec) ) + 1e-100;
    r_cut = std::sqrt( -std::log(prec) / (alpha*alpha) );
  } else if( ndim == 3 ) {
    double Gmax = fft_mesh(0)/2 * std::sqrt(recv(0,0)*recv(0,0) + recv(0,1)*recv(0,1) + recv(0,2)*recv(0,2));
    for (long d = 1; d < 3; ++d) {
      double Gmax_tmp = fft_mesh(d)/2 * std::sqrt(recv(d,0)*recv(d,0) + recv(d,1)*recv(d,1) + recv(d,2)*recv(d,2));
      Gmax = std::min(Gmax, Gmax_tmp);
    }
    double log_prec = std::log(prec / (4*M_PI*std::pow(Gmax+1e-100, 2)) );
    //double log_prec = std::log(prec * std::pow(Gmax+1e-100, 2) / (4*M_PI) );
    alpha = std::sqrt( -std::pow(Gmax, 2) / (4*log_prec) ) + 1e-100;
    r_cut = std::sqrt( -std::log(prec) / (alpha*alpha) );
  } else {
    APP_ABORT(" Error in estimate_ewald_params: Invalid ndim:{}",ndim);
  }

  return std::make_tuple(alpha, r_cut);
}


template<nda::ArrayOfRank<2> MatA, nda::ArrayOfRank<2> MatB, nda::ArrayOfRank<1> Vec_MP, nda::ArrayOfRank<1> Vec_fft>
double madelung(MatA const& lattv, MatB const& recv, Vec_MP const& mp_mesh, Vec_fft const& fft_mesh, double prec=1e-8) {

  int ndim = lattv.extent(0);
  utils::check( ndim == 2 or ndim == 3, "madelung: Only 2 or 3 dimensions allowed");
  utils::check( lattv.shape() == std::array<long,2>{ndim,ndim}, "madelung: lattv shape mismatch");
  utils::check( recv.shape() == std::array<long,2>{ndim,ndim}, "madelung: recv shape mismatch");
  utils::check( mp_mesh.size() == ndim, "madelung: mp_mesh size mismatch");
  utils::check( fft_mesh.size() == ndim, "madelung: fft_mesh size mismatch");

  // scale to the supercell
  nda::array<double, 2> lattv_sc(ndim,ndim);
  nda::array<double, 2> recv_sc(ndim,ndim);
  nda::array<int, 1> fft_mesh_sc(ndim);
  for (long d = 0; d < ndim; ++d) {
    lattv_sc(d,nda::range::all) = lattv(d,nda::range::all) * mp_mesh(d);
    recv_sc(d,nda::range::all) = recv(d,nda::range::all) / mp_mesh(d);
    fft_mesh_sc(d) = fft_mesh(d) * mp_mesh(d);
  }

  double volume = 0.0;
  if( ndim == 2 ) 
    volume = std::abs(lattv_sc(0,0) * lattv_sc(1,1) - lattv_sc(1,0) * lattv_sc(0,1));
  else if( ndim == 3 ) 
    volume = std::abs(lattv_sc(0,0) * ( lattv_sc(1,1)*lattv_sc(2,2) - lattv_sc(1,2)*lattv_sc(2,1) ) -
                           lattv_sc(0,1) * ( lattv_sc(1,0)*lattv_sc(2,2) - lattv_sc(1,2)*lattv_sc(2,0) ) +
                           lattv_sc(0,2) * ( lattv_sc(1,0)*lattv_sc(2,1) - lattv_sc(1,1)*lattv_sc(2,0) ));

  auto [alpha, rcut] = estimate_ewald_params(ndim, lattv_sc, recv_sc, fft_mesh_sc, prec);

  // constant term
  double vlr_r0 = 0.5 * (2*alpha) / std::sqrt(M_PI);
  double vsr_k0 = ( ndim == 2 ? std::sqrt(M_PI) / (volume*alpha)  : 0.5 * M_PI / (volume*alpha*alpha) );

  // long-range contribution
  double e_lr = 0.0;
  nda::array<double, 1> G(ndim);
  for (long i = -fft_mesh_sc(0)/2; i < fft_mesh_sc(0)/2; ++i) {
    for (long j = -fft_mesh_sc(1)/2; j < fft_mesh_sc(1)/2; ++j) {
      if(ndim == 2) {
        if (i == 0 and j == 0) {
          continue;
        }
        G() = i*recv_sc(0,nda::range::all) + j*recv_sc(1,nda::range::all); 
        double absG = std::sqrt(nda::blas::dot(G, G));
        e_lr += 0.5 * (2*M_PI / absG) * std::erfc(absG / (2*alpha) );
      } else if( ndim == 3) {
        for (long k = -fft_mesh_sc(2)/2; k < fft_mesh_sc(2)/2; ++k) {
          if (i == 0 and j == 0 and k == 0) {
            continue;
          }
          G() = i*recv_sc(0,nda::range::all) + j*recv_sc(1,nda::range::all) + k*recv_sc(2,nda::range::all);
          double absG2 = nda::blas::dot(G, G);
          //app_log(2, "absG2 = {}", absG2);
          e_lr += 0.5 * (4*M_PI / absG2) * std::exp(-absG2 / (4*alpha*alpha) );
        }
      }
    }
  }
  e_lr /= volume;

  // short-range contribution
  double e_sr = 0.0;
  // TODO better estimation is needed
  int nimg = 8;
  nda::array<double, 1> R(ndim);
  for (long i = -nimg; i < nimg; ++i) {
    for (long j = -nimg; j < nimg; ++j) {
      if(ndim == 2) {
        if (i == 0 and j == 0) {
          continue;
        }
        R = i*lattv_sc(0,nda::range::all) + j*lattv_sc(1,nda::range::all); 
        double absR = std::sqrt(nda::blas::dot(R, R) );
        e_sr += 0.5 * std::erfc(alpha*absR) / absR;
      } else if( ndim == 3) {
        for (long k = -nimg; k < nimg; ++k) {
          if (i == 0 and j == 0 and k == 0) {
            continue;
          }
          R = i*lattv_sc(0,nda::range::all) + j*lattv_sc(1,nda::range::all) + k*lattv_sc(2,nda::range::all);
          double absR = std::sqrt(nda::blas::dot(R, R) );
          e_sr += 0.5 * std::erfc(alpha*absR) / absR;
        }
      }
    }
  }

  app_log(4, "Madelung constant: ");
  app_log(4, "  - ndim = {}", ndim);
  app_log(4, "  - alpha = {}", alpha);
  app_log(4, "  - contributions: {}, {}, {}", -(vlr_r0+vsr_k0), e_lr, e_sr);

  return e_sr + e_lr - (vlr_r0+vsr_k0);
}


/**
 * Madelung constant of a screened (Yukawa) interaction on the supercell of a q mesh,
 *   M(kappa^2) = 4 pi / (V kappa^2) - sum_{L != 0} exp(-kappa |L|) / |L|,
 * with V and L the volume and lattice vectors of the supercell N_d a_d. It is what the sum over the mesh misses of the
 * integral of 4 pi / (q^2 + kappa^2); M(0) is MF::madelung(). Called for the q = 0 term of W with a screened head
 * (div_treatment "yukawa", methods/scr_coulomb/screened_head.hpp), at one kappa^2 = a_0 / eps_inf per frequency and fit
 * direction. madelung() has no screening, so it cannot give these.
 *
 * @param kappa2    - [INPUT] kappa^2 >= 0 (bohr^-2)
 * @param lattice   - [INPUT] lattice vectors of the unit cell as rows (bohr), 3 x 3
 * @param mesh      - [INPUT] q-mesh divisions N_d
 * @return M(kappa^2) in Hartree
 */
inline double yukawa_madelung(double kappa2, nda::matrix<double> const& lattice, nda::array<int, 1> const& mesh) {
  utils::check(lattice.extent(0) == 3 and lattice.extent(1) == 3 and mesh.size() == 3,
               "yukawa_madelung: needs a three-dimensional lattice and mesh");
  utils::check(kappa2 >= 0.0, "yukawa_madelung: kappa^2 = {} < 0", kappa2);

  // 1. supercell A_d = N_d a_d, its volume, and the reciprocal vectors B_d, A_c . B_d = 2 pi delta_cd
  nda::matrix<double> A(3, 3), B(3, 3);
  for (long d = 0; d < 3; ++d) A(d, nda::range::all) = double(mesh(d)) * lattice(d, nda::range::all);
  auto cross = [&](long i, long j, long c) {
    long c1 = (c + 1) % 3, c2 = (c + 2) % 3;
    return A(i, c1) * A(j, c2) - A(i, c2) * A(j, c1);
  };
  double det = 0.0;
  for (long c = 0; c < 3; ++c) det += A(0, c) * cross(1, 2, c);
  double volume = std::abs(det);
  for (long d = 0; d < 3; ++d)
    for (long c = 0; c < 3; ++c) B(d, c) = 2.0 * std::numbers::pi * cross((d + 1) % 3, (d + 2) % 3, c) / det;
  auto row_norm = [](nda::matrix<double> const& M, long d) {
    return std::sqrt(M(d, 0) * M(d, 0) + M(d, 1) * M(d, 1) + M(d, 2) * M(d, 2));
  };

  // 2. kappa |L| > 40 for every L != 0: the lattice sum is below exp(-40), M = 4 pi / (V kappa^2)
  double kappa = std::sqrt(kappa2);
  double L_min = std::numeric_limits<double>::max();
  for (long i = -2; i <= 2; ++i)
    for (long j = -2; j <= 2; ++j)
      for (long k = -2; k <= 2; ++k) {
        if (i == 0 and j == 0 and k == 0) continue;
        double r2 = 0.0;
        for (long c = 0; c < 3; ++c) r2 += std::pow(i * A(0, c) + j * A(1, c) + k * A(2, c), 2);
        L_min = std::min(L_min, std::sqrt(r2));
      }
  if (kappa * L_min > 40.0) return 4.0 * std::numbers::pi / (volume * kappa2);

  // Ewald splitting with eta = sqrt(pi) / V^{1/3}, |L| <= 6 / eta and |g| <= 12 eta
  double eta = std::sqrt(std::numbers::pi) / std::cbrt(volume);
  double r_max = 6.0 / eta, g_max = 12.0 * eta;
  // sum of f(|n_0 V_0 + n_1 V_1 + n_2 V_2|) over the integer vectors n != 0 with that length <= cut; W: dual vectors of V
  auto lattice_sum = [&](nda::matrix<double> const& V, nda::matrix<double> const& W, double cut, auto&& f) {
    std::array<long, 3> n_max;
    for (long d = 0; d < 3; ++d) n_max[d] = long(std::ceil(cut * row_norm(W, d) / (2.0 * std::numbers::pi)));
    double sum = 0.0;
    for (long i = -n_max[0]; i <= n_max[0]; ++i)
      for (long j = -n_max[1]; j <= n_max[1]; ++j)
        for (long k = -n_max[2]; k <= n_max[2]; ++k) {
          if (i == 0 and j == 0 and k == 0) continue;
          double r2 = 0.0;
          for (long c = 0; c < 3; ++c) r2 += std::pow(i * V(0, c) + j * V(1, c) + k * V(2, c), 2);
          if (r2 <= cut * cut) sum += f(std::sqrt(r2));
        }
    return sum;
  };

  // 3. short range: sum_{L != 0} [e^{kappa L} erfc(eta L + kappa/2eta) + e^{-kappa L} erfc(eta L - kappa/2eta)] / 2L
  double short_range = lattice_sum(A, B, r_max, [&](double L) {
    double plus = std::erfc(eta * L + kappa / (2.0 * eta));
    if (plus > 0.0) plus *= std::exp(kappa * L);
    return (plus + std::exp(-kappa * L) * std::erfc(eta * L - kappa / (2.0 * eta))) / (2.0 * L);
  });

  // 4. long range: (4 pi / V) sum_{g != 0} e^{-(g^2 + kappa^2) / 4 eta^2} / (g^2 + kappa^2)
  double long_range = 4.0 * std::numbers::pi / volume * lattice_sum(B, A, g_max, [&](double g) {
    return std::exp(-(g * g + kappa2) / (4.0 * eta * eta)) / (g * g + kappa2);
  });

  // 5. the g = 0 term joined with 4 pi / (V kappa^2): (4 pi / V) (1 - e^{-x}) / kappa^2, x = kappa^2 / 4 eta^2
  double x = kappa2 / (4.0 * eta * eta);
  double g_zero = std::numbers::pi / (volume * eta * eta) * (x > 1e-12 ? -std::expm1(-x) / x : 1.0);

  // 6. the L = 0 term of the long range part, removed from the lattice sum
  double self = 2.0 * eta / std::sqrt(std::numbers::pi) * std::exp(-x) - kappa * std::erfc(kappa / (2.0 * eta));

  return g_zero - short_range - long_range + self;
}

}


#endif //COQUI_MADELUNG_UTILS_HPP
