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

#include <algorithm>
#include <array>
#include <cmath>
#include <random>

#include "catch2/catch.hpp"
#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"
#include "nda/nda.hpp"
#include "nda/lapack.hpp"
#include "nda/blas.hpp"

#include "configuration.hpp"
#include "numerics/imag_axes_ft/row_interpolation.hpp"
#include "methods/scr_coulomb/ijk_chain.hpp"

namespace bdft_tests {

namespace {

// n x M matrix with singular values 10^{-0.7 k}: left vectors random unitary (seeded, identical on every rank)
nda::matrix<ComplexType> make_decaying_matrix(long n, long M) {
  std::mt19937 gen(12345);
  std::normal_distribution<double> d(0.0, 1.0);
  nda::matrix<ComplexType, nda::F_layout> A(n, n), B(M, n);
  for (long i = 0; i < n; ++i)
    for (long j = 0; j < n; ++j) A(i, j) = ComplexType(d(gen), d(gen));
  for (long i = 0; i < M; ++i)
    for (long j = 0; j < n; ++j) B(i, j) = ComplexType(d(gen), d(gen));
  nda::vector<ComplexType> tau(n);
  nda::lapack::geqrf(A, tau);
  nda::lapack::gqr(A, tau);  // A: unitary n x n
  nda::lapack::geqrf(B, tau);
  nda::lapack::gqr(B, tau);  // B: M x n, orthonormal columns
  nda::matrix<ComplexType> X(n, M);
  X() = ComplexType(0.0);
  for (long k = 0; k < n; ++k) {
    double sk = std::pow(10.0, -0.7 * k);
    for (long i = 0; i < n; ++i)
      for (long j = 0; j < M; ++j) X(i, j) += A(i, k) * sk * std::conj(B(j, k));
  }
  return X;
}

double vnorm(nda::vector<ComplexType> const& v) {
  double a = 0.0;
  for (long i = 0; i < v.size(); ++i) a += std::norm(v(i));
  return std::sqrt(a);
}

}  // namespace

// TSQR left basis of column blocks spread over the ranks vs the serial SVD of the whole matrix: singular values
// (relative to s_0) and the leading singular vectors up to a phase, at 8 ranks with fewer columns than rows per rank
// and with every column on rank 0.
TEST_CASE("row_interpolation_tsqr", "[iaft][row_interpolation]") {
  auto world = boost::mpi3::environment::get_world_instance();
  const long n = 20, M = 150, r = 8;
  auto X = make_decaying_matrix(n, M);

  nda::matrix<ComplexType, nda::F_layout> Xs(X), U_ref(n, n), Vt(M, M);
  nda::vector<double> s_ref(n);
  nda::lapack::gesvd(Xs, s_ref, U_ref, Vt);

  for (int all_on_root = 0; all_on_root < 2; ++all_on_root) {
    long m_r = all_on_root ? (world.rank() == 0 ? M : 0) : M / world.size() + (world.rank() < M % world.size() ? 1 : 0);
    long c0 = all_on_root ? 0 : (M / world.size()) * world.rank() + std::min<long>(world.rank(), M % world.size());
    nda::matrix<ComplexType> X_r(n, m_r);
    for (long i = 0; i < n; ++i)
      for (long j = 0; j < m_r; ++j) X_r(i, j) = X(i, c0 + j);
    auto [U, s] = imag_axes_ft::tsqr_left_basis(world, nda::array_const_view<ComplexType, 2>(X_r));
    for (long k = 0; k < n; ++k) REQUIRE(std::abs(s(k) - s_ref(k)) <= 1e-12 * s_ref(0));
    for (long k = 0; k < r; ++k) {
      ComplexType ov = 0.0;
      for (long i = 0; i < n; ++i) ov += std::conj(U_ref(i, k)) * U(i, k);
      REQUIRE(std::abs(std::abs(ov) - 1.0) <= 1e-10);
    }
  }
}

// Interpolant E = U_r (U_r[rows])^{-1} of the pivoted rows: x(grid) = E x(rows) for x in the span of U_r (1e-12 relative),
// and the pivoted QR keeps the row of largest norm of U_r.
TEST_CASE("row_interpolation_rows", "[iaft][row_interpolation]") {
  const long n = 20, r = 6;
  auto X = make_decaying_matrix(n, 200);
  nda::matrix<ComplexType, nda::F_layout> Xs(X), U(n, n), Vt(200, 200);
  nda::vector<double> s(n);
  nda::lapack::gesvd(Xs, s, U, Vt);
  nda::matrix<ComplexType> Uc(U);

  auto rows = imag_axes_ft::pivoted_rows(Uc, r);
  REQUIRE(long(rows.size()) == r);
  REQUIRE(std::is_sorted(rows.begin(), rows.end()));
  long imax = 0;
  double nmax = 0.0;
  for (long i = 0; i < n; ++i) {
    double nrm = 0.0;
    for (long j = 0; j < r; ++j) nrm += std::norm(Uc(i, j));
    if (nrm > nmax) { nmax = nrm; imax = i; }
  }
  REQUIRE(std::find(rows.begin(), rows.end(), imax) != rows.end());

  double cond = 0.0;
  auto E = imag_axes_ft::row_interpolant(Uc, rows, &cond);
  REQUIRE(cond >= 1.0);
  // x = U_r c, a random combination
  std::mt19937 gen(7);
  std::normal_distribution<double> d(0.0, 1.0);
  nda::vector<ComplexType> c(r), x(n), xr(r), xi(n);
  for (long k = 0; k < r; ++k) c(k) = ComplexType(d(gen), d(gen));
  for (long i = 0; i < n; ++i) {
    x(i) = 0.0;
    for (long k = 0; k < r; ++k) x(i) += Uc(i, k) * c(k);
  }
  for (long k = 0; k < r; ++k) xr(k) = x(rows[k]);
  for (long i = 0; i < n; ++i) {
    xi(i) = 0.0;
    for (long k = 0; k < r; ++k) xi(i) += E(i, k) * xr(k);
  }
  REQUIRE(vnorm(nda::vector<ComplexType>(xi - x)) <= 1e-12 * vnorm(x));
  // the sampled rows are reproduced exactly
  for (long k = 0; k < r; ++k) REQUIRE(std::abs(xi(rows[k]) - x(rows[k])) <= 1e-12 * vnorm(x));
}

// balance_rows_over_pools: a permutation of U in pool blocks whose busiest pool takes no more I rows and K passes
// than the ascending split of U (GaP 15/15/30-like: |U| = 17 rows, 15 in I, 3 pools of 6/6/5 rows)
TEST_CASE("row_interpolation_pool_balance", "[iaft][row_interpolation]") {
  std::mt19937 g(11);
  for (auto [nU, nI_tot, npools] : {std::array<long, 3>{17, 15, 3}, {25, 21, 3}, {22, 19, 2}, {10, 4, 8}, {7, 7, 1}}) {
    std::vector<long> U(nU);
    std::vector<char> in_I(nU, 0);
    std::vector<int> passes(nU);
    for (long r = 0; r < nU; ++r) U[r] = 2 * r + 1;
    for (long r = 0; r < nI_tot; ++r) in_I[r] = 1;
    std::shuffle(in_I.begin(), in_I.end(), g);
    for (long r = 0; r < nU; ++r) passes[r] = long(g() % 3);
    auto out = methods::solvers::balance_rows_over_pools(U, in_I, passes, npools);
    // a permutation of U
    auto sorted_out = out;
    std::sort(sorted_out.begin(), sorted_out.end());
    REQUIRE(sorted_out == U);
    auto loads = [&](std::vector<long> const& order) {
      long mI = 0, mP = 0, s = 0;
      for (long gp = 0; gp < npools; ++gp) {
        long n = nU / npools + (gp < nU % npools ? 1 : 0), nI = 0, nP = 0;
        for (long k = s; k < s + n; ++k) {
          long r = (order[k] - 1) / 2;
          nI += in_I[r];
          nP += passes[r];
        }
        s += n;
        mI = std::max(mI, nI);
        mP = std::max(mP, nP);
      }
      return std::make_pair(mI, mP);
    };
    auto [mI0, mP0] = loads(U);
    auto [mI1, mP1] = loads(out);
    CHECK(mI1 + mP1 <= mI0 + mP0);
    // within one unit of the even share
    CHECK(mI1 <= (nI_tot + npools - 1) / npools + 1);
  }
}

// balance_rows_over_pools vs the ascending split of U on 20000 random small cases: max I rows + max K passes of the
// busiest pools is never larger (a swap search from the greedy start alone ends above it on 3 of these cases)
TEST_CASE("row_interpolation_pool_balance_random", "[iaft][row_interpolation]") {
  std::mt19937 g(7);
  long n_worse = 0;
  for (int trial = 0; trial < 20000; ++trial) {
    long nU = 2 + long(g() % 30);
    long npools = 2 + long(g() % std::min<long>(nU - 1, 8));
    std::vector<long> U(nU);
    std::vector<char> in_I(nU);
    std::vector<int> passes(nU);
    for (long r = 0; r < nU; ++r) {
      U[r] = r;
      in_I[r] = (g() % 4 != 0);
      passes[r] = in_I[r] ? int(g() % 3) : int(1 + g() % 2);  // a row of U is in I or serves a pass
    }
    auto out = methods::solvers::balance_rows_over_pools(U, in_I, passes, npools);
    auto sorted_out = out;
    std::sort(sorted_out.begin(), sorted_out.end());
    REQUIRE(sorted_out == U);
    auto max_loads = [&](std::vector<long> const& order) {
      long mI = 0, mP = 0, s = 0;
      for (long gp = 0; gp < npools; ++gp) {
        long n = nU / npools + (gp < nU % npools ? 1 : 0), nI = 0, nP = 0;
        for (long k = s; k < s + n; ++k) {
          nI += in_I[order[k]];
          nP += passes[order[k]];
        }
        s += n;
        mI = std::max(mI, nI);
        mP = std::max(mP, nP);
      }
      return mI + mP;
    };
    if (max_loads(out) > max_loads(U)) ++n_worse;
  }
  REQUIRE(n_worse == 0);
}

}  // namespace bdft_tests
