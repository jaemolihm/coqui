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

#ifndef COQUI_TEST_STAR_MOCK_HPP
#define COQUI_TEST_STAR_MOCK_HPP

// Mean field and THC with the members that the response stars read, on a synthetic n x n x 1 pivot grid and k mesh.
// Used by test_pivot_symmetry.cpp (star law of the kernels) and SCF/tests/test_lr_partners.cpp.

#include <cmath>
#include <random>
#include <vector>

#include <nda/nda.hpp>

#include "configuration.hpp"
#include "utilities/mpi_context.h"
#include "utilities/test_common.hpp"
#include "utilities/symmetry.hpp"

namespace bdft_tests {

// C4v group of the square lattice in crystal coordinates (C4^k and C4^k times the mirror swapping the two axes), no translation.
inline std::vector<utils::symm_op> c4v_symm_list() {
  std::vector<utils::symm_op> symm_list(8);
  double R1[3][3] = {{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}, Mx[3][3] = {{0, 1, 0}, {1, 0, 0}, {0, 0, 1}};
  double Rk[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (long k = 0; k < 4; ++k) {
    double RM[3][3];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) RM[a][b] = Rk[a][0] * Mx[0][b] + Rk[a][1] * Mx[1][b] + Rk[a][2] * Mx[2][b];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) {
        symm_list[k].R(a, b) = Rk[a][b]; symm_list[k].Rinv(a, b) = Rk[b][a];
        symm_list[4 + k].R(a, b) = RM[a][b]; symm_list[4 + k].Rinv(a, b) = RM[b][a];
      }
    symm_list[k].ft = 0.0; symm_list[4 + k].ft = 0.0;
    double next[3][3];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) next[a][b] = R1[a][0] * Rk[0][b] + R1[a][1] * Rk[1][b] + R1[a][2] * Rk[2][b];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) Rk[a][b] = next[a][b];
  }
  return symm_list;
}

struct star_mock_mf {
  nda::array<double, 2> kpts;       // crystal
  nda::array<long, 1> grid;
  long nb;
  long nbnd() const { return nb; }
  long nbnd_k(long) const { return nb; }
  long nspin() const { return 1; }
  long nkpts() const { return kpts.extent(0); }
  nda::array<double, 2> const& kpts_crystal() const { return kpts; }
  nda::array<double, 2> const& Qpts() const { return kpts; }
  nda::array<long, 1> const& kp_grid() const { return grid; }
};
// found by argument-dependent lookup: the mock q points are crystal already
inline nda::array<double, 2> qpts_to_crystal(star_mock_mf const&, nda::array<double, 2> const& q) { return q; }

struct star_mock_grid {
  nda::array<long, 1> m;
  nda::array<long, 1> const& mesh() const { return m; }
};
struct star_mock_thc {
  decltype(utils::make_unit_test_mpi_context()) context;
  std::shared_ptr<star_mock_mf> mf;
  mutable nda::array<ComplexType, 3> orb;   // (nk, Np, nb)
  nda::array<long, 1> points;
  star_mock_grid g;
  auto& mpi() const { return context; }
  auto& MF() const { return mf; }
  long Np() const { return points.size(); }
  nda::array<long, 1> const& ri() const { return points; }
  star_mock_grid const& rho_g() const { return g; }
  nda::array_view<ComplexType, 2> X(long, long, long k) const { return orb(k, nda::ellipsis{}); }
};

// C3 group of the hexagonal lattice in crystal coordinates
inline std::vector<utils::symm_op> c3_symm_list() {
  std::vector<utils::symm_op> ops(3);
  double R[3][3][3] = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, {{0, -1, 0}, {1, -1, 0}, {0, 0, 1}}, {{-1, 1, 0}, {-1, 0, 0}, {0, 0, 1}}};
  for (int g = 0; g < 3; ++g) {
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) { ops[g].R(a, b) = R[g][a][b]; ops[g].Rinv(a, b) = R[(3 - g) % 3][a][b]; }
    ops[g].ft = 0.0;
  }
  return ops;
}

// random n x n unitary (modified Gram-Schmidt)
inline nda::array<ComplexType, 2> random_unitary(long n, std::mt19937& gen) {
  std::normal_distribution<double> dist;
  nda::array<ComplexType, 2> u(n, n);
  for (auto& x : u) x = ComplexType(dist(gen), dist(gen));
  for (long j = 0; j < n; ++j) {
    for (long i = 0; i < j; ++i) {
      ComplexType o = 0.0;
      for (long r = 0; r < n; ++r) o += std::conj(u(r, i)) * u(r, j);
      for (long r = 0; r < n; ++r) u(r, j) -= o * u(r, i);
    }
    double norm = 0.0;
    for (long r = 0; r < n; ++r) norm += std::norm(u(r, j));
    for (long r = 0; r < n; ++r) u(r, j) /= std::sqrt(norm);
  }
  return u;
}

}  // namespace bdft_tests

#endif
