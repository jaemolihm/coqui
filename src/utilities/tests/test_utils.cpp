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


#undef NDEBUG

#include <complex>

#include "catch2/catch.hpp"

#include "configuration.hpp"
#include "IO/AppAbort.hpp"
#include "IO/app_loggers.h"

#include "nda/nda.hpp"
#include "utilities/test_common.hpp"
#include "utilities/Timer.hpp"
#include "utilities/interpolation_utils.hpp"
#include "utilities/functions.hpp"
#include "utilities/madelung_utils.hpp"

namespace bdft_tests
{

using utils::VALUE_EQUAL;

TEST_CASE("interpolation", "[utilities]")
{
  // not really checking anything right now, just making sure they run without errors
  {
    std::vector<nda::array<double,2>> kp(4);
    kp[0] = nda::array<double,2>{ {0.0,0.0,0.0}, {0.5,0.0,0.0} };
    kp[1] = nda::array<double,2>{ {0.5,0.0,0.0}, {0.5,0.5,0.0} };
    kp[2] = nda::array<double,2>{ {0.5,0.5,0.0}, {0.5,0.5,0.5} };
    kp[3] = nda::array<double,2>{ {0.5,0.5,0.5}, {0.0,0.0,0.0} };
    nda::array<double,2> recv = {{0.0,6.0,8.0},{4.0,0.0,8.0},{4.0,6.0,0.0}};
    std::vector<std::string> id = {"K","G","G","M","M","R","R","G"};
    auto [kpath,idx] = utils::generate_kpath(recv,kp,id,10);
  }

  {
    nda::array<double,2> recv = {{0.0,6.0,8.0},{4.0,0.0,8.0},{4.0,6.0,0.0}};
    nda::array<long,1> mesh = {4,4,4};
    auto ws = utils::WS_rgrid(recv,mesh);
  }
}

TEST_CASE("chol_no_diagonal_above_cut", "[utilities]")
{
  // utils::chol<false> on a block whose diagonals are all below the cut: it keeps the largest one (index 1)
  // and returns L with L L^dagger = A(piv,piv), i.e. L = sqrt(0.09) = 0.3.
  nda::array<ComplexType,2> A = {{0.04, 0.0, 0.0}, {0.01, 0.09, 0.0}, {0.0, 0.02, 0.01}};
  nda::array<int,1> piv(4);
  auto L = utils::chol<false>(A, piv, 1.0);

  REQUIRE(piv(3) == 1);
  REQUIRE(piv(0) == 1);
  REQUIRE(L.shape(0) == 1);
  REQUIRE(std::abs(L(0,0) * std::conj(L(0,0)) - 0.09) < 1e-14);
}

TEST_CASE("yukawa_madelung", "[utilities]")
{
  // cubic, face-centred cubic and hexagonal cells with uneven meshes (rows: lattice vectors, bohr)
  struct cell_t { nda::matrix<double> lattice; nda::array<int, 1> mesh; };
  std::vector<cell_t> cells = {
      {{{7.3, 0.0, 0.0}, {0.0, 7.3, 0.0}, {0.0, 0.0, 7.3}}, {4, 3, 2}},
      {{{0.0, 3.8, 3.8}, {3.8, 0.0, 3.8}, {3.8, 3.8, 0.0}}, {3, 3, 2}},
      {{{4.6, 0.0, 0.0}, {-2.3, 2.3 * std::sqrt(3.0), 0.0}, {0.0, 0.0, 8.4}}, {5, 5, 2}}};
  for (auto const& [lattice, mesh] : cells) {
    nda::matrix<double> recv = nda::transpose(nda::inverse(lattice));
    recv() *= 2.0 * std::numbers::pi;
    // M(0) is the Madelung constant of the mean field, -2 utils::madelung
    nda::array<int, 1> fft_mesh = {40, 40, 40};
    double M0 = -2.0 * utils::madelung(lattice, recv, mesh, fft_mesh, 1e-12);
    double M0_yukawa = utils::yukawa_madelung(0.0, lattice, mesh);
    INFO("M(0) = " << M0_yukawa << ", madelung " << M0);
    CHECK(std::abs(M0_yukawa - M0) < 1e-10);
    // M(kappa^2) = M(0) - kappa + O(kappa^2)
    CHECK(std::abs(utils::yukawa_madelung(1e-14, lattice, mesh) - M0_yukawa + 1e-7) < 1e-10);

    // against the direct sum M = 4 pi / (V kappa^2) - sum_{L != 0} exp(-kappa L) / L, which converges fast for kappa L_min >= 1.5
    double V = std::abs(nda::determinant(lattice)) * mesh(0) * mesh(1) * mesh(2);
    double L_shortest = std::numeric_limits<double>::max();   // shortest supercell lattice vector N_d a_d
    for (long d = 0; d < 3; ++d)
      L_shortest = std::min(L_shortest, mesh(d) * std::sqrt(lattice(d, 0) * lattice(d, 0) + lattice(d, 1) * lattice(d, 1) +
                                                            lattice(d, 2) * lattice(d, 2)));
    for (double kappa_L : {1.5, 3.0, 8.0, 20.0}) {
      double kappa = kappa_L / L_shortest;
      // terms with kappa L > 40 are below 1e-17; |n_d| <= L |b_d| / (2 pi N_d)
      std::array<long, 3> n_max{};
      for (long d = 0; d < 3; ++d)
        n_max[d] = long(40.0 / kappa * std::sqrt(recv(d, 0) * recv(d, 0) + recv(d, 1) * recv(d, 1) + recv(d, 2) * recv(d, 2)) /
                        (2.0 * std::numbers::pi * mesh(d))) + 1;
      double sum = 0.0;
      for (long i = -n_max[0]; i <= n_max[0]; ++i)
        for (long j = -n_max[1]; j <= n_max[1]; ++j)
          for (long k = -n_max[2]; k <= n_max[2]; ++k) {
            if (i == 0 and j == 0 and k == 0) continue;
            double R2 = 0.0;
            for (long c = 0; c < 3; ++c) {
              double x = i * mesh(0) * lattice(0, c) + j * mesh(1) * lattice(1, c) + k * mesh(2) * lattice(2, c);
              R2 += x * x;
            }
            sum += std::exp(-kappa * std::sqrt(R2)) / std::sqrt(R2);
          }
      double direct = 4.0 * std::numbers::pi / (V * kappa * kappa) - sum;
      INFO("kappa L = " << kappa_L << ": " << utils::yukawa_madelung(kappa * kappa, lattice, mesh) << ", direct sum " << direct);
      CHECK(std::abs(utils::yukawa_madelung(kappa * kappa, lattice, mesh) - direct) < 1e-10);
    }

    // kappa L >> 1: only the cell of the origin is left, M = 4 pi / (V kappa^2)
    double kappa2 = 5.0 * std::pow(2.0 * std::numbers::pi / L_shortest, 2);
    CHECK(std::abs(utils::yukawa_madelung(kappa2, lattice, mesh) * V * kappa2 / (4.0 * std::numbers::pi) - 1.0) < 1e-4);
  }

  // SrVO3 (cubic, volume 382.709358895878 bohr^3): Madelung constants of its 8^3 and 12^3 meshes
  double a = std::cbrt(382.709358895878);
  nda::matrix<double> cubic = {{a, 0.0, 0.0}, {0.0, a, 0.0}, {0.0, 0.0, a}};
  CHECK(std::abs(utils::yukawa_madelung(0.0, cubic, nda::array<int, 1>{8, 8, 8}) - 0.0488493203190852) < 1e-9);
  CHECK(std::abs(utils::yukawa_madelung(0.0, cubic, nda::array<int, 1>{12, 12, 12}) - 0.0325662138858691) < 1e-9);
}

}
