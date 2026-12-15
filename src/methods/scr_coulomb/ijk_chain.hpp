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

#ifndef COQUI_IJK_CHAIN_HPP
#define COQUI_IJK_CHAIN_HPP

#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

#include "configuration.hpp"
#include "nda/nda.hpp"

namespace methods {
namespace solvers {

/**
 * Row sets and interpolation matrices of the I/J/K chain of the LR-GW kernel (experimental, approximate derivative).
 *
 * Built once per W build from ground-state data only (lr_run_inputs.cpp, build_ijk_chain), read by lr_rpa_pi,
 * lr_scr_coulomb_t and lr_gw. The three steps sample the kernel on a subset of its grid:
 *   I: ΔΠ at the half-τ rows `rows_I`; ΔΠ(ν_J) = Twt[J,:] C_Π ΔΠ(τ_I)           (`F_JU`)
 *   J: the ΔW sandwich at the half-ν rows `rows_J`; ΔW(τ) = Ttw C_W ΔW(ν_J)      (`D_UJ`, `M_head_tJ`)
 *   K: ΔΣ at the fermion-τ rows `rows_K`; ΔΣ(τ) = C_Σ ΔΣ(τ_K)                  (`C_Sigma_tK`)
 * A step whose count is the full extent is not sampled (identity interpolant).
 *
 * Every τ-side array of the kernel (ΔΠ, ΔW(τ), W_c(t,R,P,Q), the G^R cache) carries only the half-τ rows
 * U = I ∪ K_b (`t_rows`), K_b = {min(t, nt_f-1-t) : t in rows_K}: its global τ extent is |U| and its local row r is
 * half-τ index t_rows[r]. The τ pools take contiguous blocks of the rows
 * of U, so `t_rows` is ordered by balance_rows_over_pools (not ascending): every pool gets about the same number of
 * I rows (ΔΠ) and of K passes (ΔΣ). ΔW(ν) on W_full's slot carries the J rows.
 */
struct ijk_chain_t {
  long I = 0, J = 0, K = 0;                 ///< requested counts
  long nt_half = 0, nw_half = 0, nt_f = 0;  ///< full extents of the three axes
  std::vector<long> rows_I, rows_J, rows_K; ///< sorted half-τ, half-ν and fermion-τ indices
  std::vector<long> t_rows;                 ///< U: half-τ rows carried by the τ-side arrays, ordered by pool block
  std::vector<char> Pi_row;                 ///< (|U|) 1 if row r of U is in I (ΔΠ is computed there)
  std::vector<char> Sigma_out;              ///< (nt_f) 1 if fermion τ is in K (ΔΣ is computed there)
  nda::matrix<ComplexType> F_JU;            ///< J × |U|: ΔΠ(τ_U) → ΔΠ(ν_J); zero columns on U \ I
  nda::matrix<ComplexType> D_UJ;            ///< |U| × J: ΔW(ν_J) → ΔW(τ_U)
  nda::matrix<ComplexType> M_head_tJ;       ///< nt_half × J: ΔW(ν_J) → ΔW(τ) on every half τ (divergence head)
  nda::matrix<ComplexType> C_Sigma_tK;      ///< nt_f × K: ΔΣ(τ_K) → ΔΣ(τ); empty if K == nt_f

  long n_rows() const { return long(t_rows.size()); }
  bool sigma_interpolated() const { return K < nt_f; }
};

/**
 * Order the rows of U so that every τ pool gets an equal share of the sampled work.
 *
 * Called by build_ijk_chain (lr_run_inputs.cpp) once per chain. The τ-side arrays tile their |U| rows into `npools`
 * contiguous blocks (itertools::chunk_range: the first |U| % npools pools take one more row), and the time of ΔΠ is set
 * by the pool with the most I rows and that of ΔΣ by the pool with the most K passes (a row of U serves the passes
 * `passes[r]` ∈ {0, 1, 2}); with U sorted the pools get unequal shares (GaP 15/15/30: I rows [4, 6, 5]). Nothing else
 * depends on the order of U, so the rows are redistributed over the blocks: pairwise swaps between pools while
 * (max I rows + max passes, sum of squared pool loads) decreases, from two starts (a greedy assignment of the rows with
 * the most passes first, and the ascending split), keeping the better; so the busiest pool is never worse than with
 * U sorted. Deterministic, so every rank gets the same order. Rows inside a pool stay ascending.
 *
 * @param U       sorted half-τ rows
 * @param in_I    in_I[r] = 1 if U[r] is in I
 * @param passes  passes[r] = number of ΔΣ passes the row serves
 * @param npools  number of τ pools of the τ-side tiling
 * @return U permuted into pool blocks
 */
inline std::vector<long> balance_rows_over_pools(std::vector<long> const& U, std::vector<char> const& in_I,
                                                 std::vector<int> const& passes, long npools) {
  long nU = U.size();
  if (npools <= 1 or nU <= 1) return U;
  std::vector<long> cap(npools);
  for (long g = 0; g < npools; ++g) cap[g] = nU / npools + (g < nU % npools ? 1 : 0);
  // objective of an assignment pool_of: (max_g nI + max_g nP, sum_g nI² + nP²), smaller is better
  struct assignment_t {
    std::vector<long> pool_of, nI, nP;
    std::pair<long, long> objective() const {
      long mI = 0, mP = 0, sq = 0;
      for (size_t g = 0; g < nI.size(); ++g) {
        mI = std::max(mI, nI[g]);
        mP = std::max(mP, nP[g]);
        sq += nI[g] * nI[g] + nP[g] * nP[g];
      }
      return {mI + mP, sq};
    }
  };
  auto make_assignment = [&](std::vector<long> pool_of) {
    assignment_t A{std::move(pool_of), std::vector<long>(npools, 0), std::vector<long>(npools, 0)};
    for (long r = 0; r < nU; ++r) {
      A.nI[A.pool_of[r]] += in_I[r];
      A.nP[A.pool_of[r]] += passes[r];
    }
    return A;
  };
  // pairwise swaps between pools while the objective decreases
  auto improve = [&](assignment_t& A) {
    bool improved = true;
    while (improved) {
      improved = false;
      for (long a = 0; a < nU; ++a)
        for (long b = a + 1; b < nU; ++b) {
          long ga = A.pool_of[a], gb = A.pool_of[b];
          if (ga == gb) continue;
          auto before = A.objective();
          A.nI[ga] += in_I[b] - in_I[a]; A.nI[gb] += in_I[a] - in_I[b];
          A.nP[ga] += passes[b] - passes[a]; A.nP[gb] += passes[a] - passes[b];
          if (A.objective() < before) {
            std::swap(A.pool_of[a], A.pool_of[b]);
            improved = true;
          } else {
            A.nI[ga] -= in_I[b] - in_I[a]; A.nI[gb] -= in_I[a] - in_I[b];
            A.nP[ga] -= passes[b] - passes[a]; A.nP[gb] -= passes[a] - passes[b];
          }
        }
    }
  };
  // 1. greedy start: rows with the most passes (then I rows) first, each to the pool with room and the least load
  std::vector<long> order(nU), pool_of(nU, -1), load(npools, 0), fill(npools, 0);
  std::iota(order.begin(), order.end(), 0L);
  std::stable_sort(order.begin(), order.end(), [&](long a, long b) {
    return std::make_pair(passes[a], long(in_I[a])) > std::make_pair(passes[b], long(in_I[b]));
  });
  for (long r : order) {
    long best = -1;
    for (long g = 0; g < npools; ++g) {
      if (fill[g] == cap[g]) continue;
      if (best < 0 or load[g] < load[best]) best = g;
    }
    pool_of[r] = best;
    ++fill[best];
    load[best] += in_I[r] + passes[r];
  }
  auto A = make_assignment(pool_of);
  improve(A);
  // 2. ascending start: the contiguous blocks of sorted U, so the result is never worse than the ascending split
  for (long g = 0, r = 0; g < npools; ++g)
    for (long n = 0; n < cap[g]; ++n, ++r) pool_of[r] = g;
  auto B = make_assignment(pool_of);
  improve(B);
  if (B.objective() < A.objective()) A = std::move(B);
  // 3. pool blocks in order, ascending inside a pool
  std::vector<long> out;
  out.reserve(nU);
  for (long g = 0; g < npools; ++g)
    for (long r = 0; r < nU; ++r)
      if (A.pool_of[r] == g) out.push_back(U[r]);
  return out;
}

}  // namespace solvers
}  // namespace methods

#endif  // COQUI_IJK_CHAIN_HPP
