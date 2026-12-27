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

#ifndef COQUI_LR_SOURCE_CASE_HPP
#define COQUI_LR_SOURCE_CASE_HPP

#include <numbers>
#include <random>

#include "methods/ERI/tests/star_mock.hpp"
#include "nda/blas.hpp"
#include "utilities/test_common.hpp"

namespace bdft_tests {

using methods::response_stars;

// The n x n x 1 mesh with a group of the lattice that keeps Q (a mesh point, crystal coordinates; Γ by default), the pivots
// on all grid points and random unitary orbitals (nbnd = Np), so that every sewing fit is exact. A kernel of wavevector Q
// obeys B(x+R, y+R) = e^{iQ·R} B(x, y) for lattice vectors R.
struct source_case {
  std::mt19937 gen{17};  // draws the orbitals, then the kernels
  star_mock_thc thc;
  std::vector<utils::symm_op> ops;
  long n;
  std::array<double, 3> Q;

  source_case(std::vector<utils::symm_op> const& ops_, long n_, std::array<double, 3> const& Q_ = {0., 0., 0.})
      : thc(make_star_mock_thc(n_, 1, gen)), ops(ops_), n(n_), Q(Q_) {}

  // e^{i2πQ·L/n} of the translation L = (l0, l1) in grid points, a multiple of the n grid points of the unit cell
  ComplexType phase_Q(long l0, long l1) const {
    return std::exp(ComplexType(0.0, 2.0 * std::numbers::pi * (Q[0] * double(l0) + Q[1] * double(l1)) / double(n)));
  }

  // A kernel B(x, y) of wavevector Q with B(x, y) = eta B(y, x): x on the unit cell, y = y0 + n R
  nda::array<ComplexType, 3> random_kernel(int eta) {
    const long np = n * n, nk = n * n;
    const auto B0 = random_pair_kernel(thc, Q, gen);
    nda::array<ComplexType, 3> B(nk, np, np);
    for (long P = 0; P < np; ++P)
      for (long Q_ = 0; Q_ < np; ++Q_)
        for (long R = 0; R < nk; ++R) {
          const std::array<long, 3> x{P / n, P % n, 0}, y{Q_ / n + n * (R / n), Q_ % n + n * (R % n), 0};
          B(R, P, Q_) = B0(x, y) + double(eta) * B0(y, x);
        }
    return B;
  }

  // (g B)(x, y) = B(g⁻¹x, g⁻¹y): the image of the kernel under operation g, on real-space points only
  nda::array<ComplexType, 3> rotated(nda::array<ComplexType, 3> const& B, long g) const {
    const long np = n * n;
    nda::array<ComplexType, 3> out(B.shape());
    auto const& Rinv = ops[g].Rinv;
    auto image = [&](long x0, long x1) {
      return std::array<long, 2>{std::lround(Rinv(0, 0) * x0 + Rinv(0, 1) * x1), std::lround(Rinv(1, 0) * x0 + Rinv(1, 1) * x1)};
    };
    auto mod = [&](long a) { return ((a % n) + n) % n; };
    for (long P = 0; P < np; ++P)
      for (long Q = 0; Q < np; ++Q)
        for (long R = 0; R < np; ++R) {
          const auto x = image(P / n, P % n), y = image(Q / n + n * (R / n), Q % n + n * (R % n));
          // translate the pair so that x is in the unit cell; y is periodic in the n x n supercell, y = y0 + n R
          const ComplexType phase = phase_Q(x[0] - mod(x[0]), x[1] - mod(x[1]));
          auto periodic = [&](long a) { return ((a % (n * n)) + n * n) % (n * n); };
          const long z0 = periodic(y[0] - (x[0] - mod(x[0]))), z1 = periodic(y[1] - (x[1] - mod(x[1])));
          out(R, P, Q) = phase * B((z0 / n) * n + z1 / n, mod(x[0]) * n + mod(x[1]), (z0 % n) * n + z1 % n);
        }
    return out;
  }

  // Band matrices V(k) = X(k+Q)† V_PQ(k) X(k) with V_PQ(k) = Σ_R e^{ik·R} V(x, y0 + n R)
  nda::array<ComplexType, 3> bands(nda::array<ComplexType, 3> const& B) const {
    return kernel_to_bands(thc, Q, kernel_to_k(thc, B));
  }

  // Sources V_m = g_m B for the operations g_m in `members` (a subgroup): S V_m = V_{S∘g_m}, the regular representation
  nda::array<ComplexType, 5> orbit_sources(std::vector<long> const& members, int eta) {
    const auto B = random_kernel(eta);
    nda::array<ComplexType, 5> V(long(members.size()), 1, n * n, n * n, n * n);
    for (long m = 0; m < long(members.size()); ++m)
      V(m, 0, nda::ellipsis{}) = bands(rotated(B, members[m]));
    return V;
  }

  std::unique_ptr<response_stars> stars(std::vector<utils::symm_op> const& group) {
    return std::make_unique<response_stars>(thc, group, Q);
  }
};

}  // namespace bdft_tests

#endif  // COQUI_LR_SOURCE_CASE_HPP
