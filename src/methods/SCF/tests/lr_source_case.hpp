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
  star_mock_thc thc;
  std::vector<utils::symm_op> ops;
  long n;
  std::array<double, 3> Q;
  std::mt19937 gen{17};

  source_case(std::vector<utils::symm_op> const& ops_, long n_, std::array<double, 3> const& Q_ = {0., 0., 0.})
      : thc{utils::make_unit_test_mpi_context(), std::make_shared<star_mock_mf>(), {}, {}, {}}, ops(ops_), n(n_), Q(Q_) {
    const long np = n * n;
    thc.mf->grid = nda::array<long, 1>{n, n, 1};
    thc.mf->nb = np;
    thc.mf->kpts = nda::array<double, 2>::zeros({np, 3});
    thc.orb = nda::array<ComplexType, 3>(np, np, np);
    thc.points = nda::array<long, 1>(np);
    thc.g.m = thc.mf->grid;
    for (long k = 0; k < np; ++k) {
      thc.mf->kpts(k, 0) = double(k / n) / n;
      thc.mf->kpts(k, 1) = double(k % n) / n;
      thc.orb(k, nda::ellipsis{}) = random_unitary(np, gen);
      thc.points(k) = k;
    }
  }

  // e^{i2πQ·L/n} of the translation L = (l0, l1) in grid points, a multiple of the n grid points of the unit cell
  ComplexType phase_Q(long l0, long l1) const {
    return std::exp(ComplexType(0.0, 2.0 * std::numbers::pi * (Q[0] * double(l0) + Q[1] * double(l1)) / double(n)));
  }

  // index of k+Q
  long kpq(long k) const {
    const long a = k / n + std::lround(Q[0] * double(n)), b = k % n + std::lround(Q[1] * double(n));
    return (((a % n) + n) % n) * n + (((b % n) + n) % n);
  }

  // A kernel B(x, y) of wavevector Q with B(x, y) = eta B(y, x): x on the unit cell, y = y0 + n R
  nda::array<ComplexType, 3> random_kernel(int eta) {
    const long np = n * n, nk = n * n;
    const double tpi = 2.0 * std::numbers::pi;
    std::normal_distribution<double> dist;
    nda::array<ComplexType, 2> u(nk, np), v(nk, np);
    for (auto& a : u) a = ComplexType(dist(gen), dist(gen));
    for (auto& a : v) a = ComplexType(dist(gen), dist(gen));
    auto cell = [&](long a, long b) { return (((a % n) + n) % n) * n + (((b % n) + n) % n); };
    auto psi = [&](nda::array<ComplexType, 2> const& f, long k, std::array<long, 2> x) {
      const double phase = tpi * (thc.mf->kpts(k, 0) * double(x[0]) + thc.mf->kpts(k, 1) * double(x[1])) / double(n);
      return std::exp(ComplexType(0.0, phase)) * f(k, cell(x[0], x[1]));
    };
    auto B0 = [&](std::array<long, 2> x, std::array<long, 2> y) {
      ComplexType s = 0.0;
      for (long k = 0; k < nk; ++k) s += psi(u, kpq(k), x) * std::conj(psi(v, k, y));
      return s;
    };
    nda::array<ComplexType, 3> B(nk, np, np);
    for (long P = 0; P < np; ++P)
      for (long Q_ = 0; Q_ < np; ++Q_)
        for (long R = 0; R < nk; ++R) {
          const std::array<long, 2> x{P / n, P % n}, y{Q_ / n + n * (R / n), Q_ % n + n * (R % n)};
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

  // Band matrices V(k) = X(k+Q)† V_PQ(k) X(k) with V(k) = Σ_R e^{ik·R} V(x, y0 + n R)
  nda::array<ComplexType, 3> bands(nda::array<ComplexType, 3> const& B) const {
    const long np = n * n;
    const double tpi = 2.0 * std::numbers::pi;
    nda::array<ComplexType, 3> M(np, np, np);
    nda::array<ComplexType, 2> A(np, np), tmp(np, np);
    for (long k = 0; k < np; ++k) {
      A() = ComplexType(0.0);
      for (long R = 0; R < np; ++R) {
        const double phase = tpi * (thc.mf->kpts(k, 0) * double(R / n) + thc.mf->kpts(k, 1) * double(R % n));
        A += std::exp(ComplexType(0.0, phase)) * B(R, nda::ellipsis{});
      }
      nda::blas::gemm(ComplexType(1), A, thc.orb(k, nda::ellipsis{}), ComplexType(0), tmp);
      nda::blas::gemm(ComplexType(1), nda::dagger(thc.orb(kpq(k), nda::ellipsis{})), tmp, ComplexType(0), M(k, nda::ellipsis{}));
    }
    return M;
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
    return std::make_unique<response_stars>(thc.context->comm, thc, group, Q);
  }

  // index of S_a∘S_b (R_ab = R_a R_b)
  long product(long a, long b) const {
    for (long c = 0; c < long(ops.size()); ++c) {
      double miss = 0;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          double v = 0;
          for (int l = 0; l < 3; ++l) v += ops[a].R(i, l) * ops[b].R(l, j);
          miss += std::abs(v - ops[c].R(i, j));
        }
      if (miss < 1e-8) return c;
    }
    return -1;
  }
};

}  // namespace bdft_tests

#endif  // COQUI_LR_SOURCE_CASE_HPP
