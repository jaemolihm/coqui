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

#ifndef COQUI_ROW_INTERPOLATION_HPP
#define COQUI_ROW_INTERPOLATION_HPP

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "nda/nda.hpp"
#include "nda/lapack.hpp"
#include "nda/blas.hpp"

#include "configuration.hpp"
#include "utilities/check.hpp"
#include "numerics/nda_functions.hpp"

/**
 * Row interpolation of a quantity sampled on an ordered grid (τ or ν points): a basis of the grid axis trained on
 * ground-state data, the rows to sample (pivoted QR) and the interpolant that rebuilds every grid point from the
 * sampled ones. Used by the I/J/K chain of the LR-GW kernel (methods/scr_coulomb/ijk_chain.hpp).
 */
namespace imag_axes_ft {

/**
 * Left singular vectors U (n × n) and singular values s of the matrix X = [X_1 X_2 ...] (n grid points × all columns),
 * where each rank of `comm` holds its own columns X_r (n × m_r, m_r = 0 allowed).
 *
 * Called by the I/J/K chain setup, once per basis (W_c(ν), Π(τ), Σ(τ)). It is a tall-skinny QR instead of a Gram
 * matrix because the Gram eigenvalues of these data reach round-off at the modes the chain needs.
 * Steps: 1. X_r^T = Q_r R_r in column blocks (R_r is n × n, zero rows if m_r < n), 2. the R_r are gathered on root
 * into one (nproc n) × n stack, 3. root: stack = Q R, SVD of R^T = U s W^H (X = R^T Q^T), 4. U and s are broadcast.
 * Collective over comm.
 */
template <typename comm_t>
std::pair<nda::matrix<ComplexType>, nda::vector<double>> tsqr_left_basis(
    comm_t& comm, nda::array_const_view<ComplexType, 2> X_r) {
  long n = X_r.extent(0);
  long m_r = X_r.extent(1);
  long nproc = comm.size();
  using F_matrix = nda::matrix<ComplexType, nda::F_layout>;

  // 1. Local R_r of X_r^T by blocked QR: R_new = qr([R_old; X_blk^T]); the block bounds the work matrix
  long blk = std::max(4 * n, 65536L);
  F_matrix R_loc(n, n);
  R_loc() = ComplexType(0.0);
  for (long j0 = 0; j0 < m_r; j0 += blk) {
    long b = std::min(blk, m_r - j0);
    F_matrix A(n + b, n);
    A(nda::range(0, n), nda::range::all) = R_loc;
    for (long i = 0; i < n; ++i)
      for (long j = 0; j < b; ++j) A(n + j, i) = X_r(i, j0 + j);
    nda::vector<ComplexType> tau(n);
    int info = nda::lapack::geqrf(A, tau);
    utils::check(info == 0, "tsqr_left_basis: geqrf failed, info = {}", info);
    R_loc() = ComplexType(0.0);
    for (long i = 0; i < n; ++i)
      for (long j = i; j < n; ++j) R_loc(i, j) = A(i, j);
  }

  // 2. Stack of every rank's R_r, gathered on root only (nproc n² values there, n² elsewhere)
  nda::array<ComplexType, 2> R_c(n, n);
  for (long i = 0; i < n; ++i)
    for (long j = 0; j < n; ++j) R_c(i, j) = R_loc(i, j);
  nda::array<ComplexType, 3> stack(comm.rank() == 0 ? nproc : 0, n, n);
  if (nproc > 1) comm.gather_n(R_c.data(), n * n, stack.data(), 0);
  else stack(0, nda::ellipsis{}) = R_c;

  // 3. Root: stack = Q R, SVD of R^T
  nda::matrix<ComplexType> U(n, n);
  nda::vector<double> s(n);
  U() = ComplexType(0.0);
  s() = 0.0;
  if (comm.rank() == 0) {
    F_matrix S(nproc * n, n);
    for (long r = 0; r < nproc; ++r)
      for (long i = 0; i < n; ++i)
        for (long j = 0; j < n; ++j) S(r * n + i, j) = stack(r, i, j);
    nda::vector<ComplexType> tau(n);
    int info = nda::lapack::geqrf(S, tau);
    utils::check(info == 0, "tsqr_left_basis: geqrf of the stacked R failed, info = {}", info);
    F_matrix Rt(n, n), U_f(n, n), Vt(n, n);
    Rt() = ComplexType(0.0);
    for (long i = 0; i < n; ++i)
      for (long j = i; j < n; ++j) Rt(j, i) = S(i, j);  // R^T
    info = nda::lapack::gesvd(Rt, s, U_f, Vt);
    utils::check(info == 0, "tsqr_left_basis: gesvd failed, info = {}", info);
    for (long i = 0; i < n; ++i)
      for (long j = 0; j < n; ++j) U(i, j) = U_f(i, j);
  }

  // 4. Same U and s on every rank
  if (nproc > 1) {
    comm.broadcast_n(U.data(), U.size(), 0);
    comm.broadcast_n(s.data(), s.size(), 0);
  }
  return {std::move(U), std::move(s)};
}

/**
 * The r rows to sample: the pivots of a column-pivoted QR of U[:, :r]^T, sorted.
 *
 * Called by the I/J/K chain setup after tsqr_left_basis. Pivoted QR picks the rows that keep U[rows, :r] best
 * conditioned (the row_interpolant is then well posed).
 */
inline std::vector<long> pivoted_rows(nda::matrix_const_view<ComplexType> U, long r) {
  long n = U.extent(0);
  utils::check(r >= 1 and r <= n and r <= U.extent(1), "pivoted_rows: r = {} outside [1, {}]", r, n);
  nda::matrix<ComplexType, nda::F_layout> A(r, n);
  for (long j = 0; j < r; ++j)
    for (long i = 0; i < n; ++i) A(j, i) = U(i, j);
  nda::array<int, 1> ipiv(n);
  ipiv() = 0;
  nda::vector<ComplexType> tau(r);
  int info = nda::lapack::geqp3(A, ipiv, tau);
  utils::check(info == 0, "pivoted_rows: geqp3 failed, info = {}", info);
  std::vector<long> rows(r);
  for (long i = 0; i < r; ++i) rows[i] = ipiv(i);  // nda::lapack::geqp3 returns 0-based pivots
  std::sort(rows.begin(), rows.end());
  return rows;
}

/**
 * Interpolant E = U_r (U_r[rows])^{-1} (n × r), U_r = U[:, :r], r = rows.size(): x(grid) = E x(rows) for every x in the
 * span of U_r. `cond`, if given, is the condition number of U_r[rows].
 *
 * Called by the I/J/K chain setup; the rows come from pivoted_rows.
 */
inline nda::matrix<ComplexType> row_interpolant(nda::matrix_const_view<ComplexType> U, std::vector<long> const& rows,
                                                double* cond = nullptr) {
  long n = U.extent(0);
  long r = rows.size();
  nda::matrix<ComplexType, nda::F_layout> B(r, r);
  for (long i = 0; i < r; ++i)
    for (long j = 0; j < r; ++j) B(i, j) = U(rows[i], j);
  if (cond) {
    nda::matrix<ComplexType, nda::F_layout> Bc(B), Uc(r, r), Vt(r, r);
    nda::vector<double> sv(r);
    int info = nda::lapack::gesvd(Bc, sv, Uc, Vt);
    utils::check(info == 0, "row_interpolant: gesvd failed, info = {}", info);
    *cond = sv(0) / sv(r - 1);
  }
  nda::array<int, 1> ipiv(r);
  int info = nda::lapack::getrf(B, ipiv);
  utils::check(info == 0, "row_interpolant: getrf failed, info = {} (U[rows] is singular)", info);
  info = nda::lapack::getri(B, ipiv);
  utils::check(info == 0, "row_interpolant: getri failed, info = {}", info);
  nda::matrix<ComplexType> Binv(r, r), L(n, r), E(n, r);
  for (long i = 0; i < r; ++i)
    for (long j = 0; j < r; ++j) Binv(i, j) = B(i, j);
  for (long i = 0; i < n; ++i)
    for (long j = 0; j < r; ++j) L(i, j) = U(i, j);
  nda::blas::gemm(L, Binv, E);
  return E;
}

} // namespace imag_axes_ft

#endif // COQUI_ROW_INTERPOLATION_HPP
