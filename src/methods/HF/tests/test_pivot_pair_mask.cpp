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
#include <vector>

#include "catch2/catch.hpp"

#include "methods/HF/pivot_pair_mask.hpp"

using methods::solvers::make_pivot_pair_mask;
using methods::solvers::pivot_pair_mask_t;

// make_pivot_pair_mask on non-square, uneven P x Q tile grids (the masks of all tiles assembled into one Np x Np
// matrix): M + M^T = 1 entrywise, every entry belongs to exactly one tile, the diagonal sub-blocks carry weight 1/2,
// the runs list the same entries as the row groups, and every tile keeps at most 1/2 + 1/(2L) of its entries
// plus one piece row of slack
TEST_CASE("make_pivot_pair_mask", "[methods][hf][pivot_mask]") {
  const long Np = 37;
  const std::vector<std::vector<long>> row_cuts = {{0, 37}, {0, 10, 23, 37}, {0, 19, 37}, {0, 5, 6, 20, 37}};
  const std::vector<std::vector<long>> col_cuts = {{0, 37}, {0, 19, 37}, {0, 10, 23, 37}, {0, 37}};
  for (std::size_t g = 0; g < row_cuts.size(); ++g) {
    // every rank of the pool sees the union of both axes' tile boundaries
    std::vector<long> cuts = row_cuts[g];
    cuts.insert(cuts.end(), col_cuts[g].begin(), col_cuts[g].end());
    for (int L : {1, 2, 4, 8}) {
      std::vector<double> M(Np * Np, -1.0);
      for (std::size_t ip = 0; ip + 1 < row_cuts[g].size(); ++ip)
        for (std::size_t iq = 0; iq + 1 < col_cuts[g].size(); ++iq) {
          long P0 = row_cuts[g][ip], NP = row_cuts[g][ip + 1] - P0;
          long Q0 = col_cuts[g][iq], NQ = col_cuts[g][iq + 1] - Q0;
          auto mask = make_pivot_pair_mask(Np, P0, NP, Q0, NQ, cuts, L);
          std::vector<double> loc(NP * NQ, 0.0), from_runs(NP * NQ, 0.0);
          for (auto const& grp : mask.groups)
            for (auto const& b : grp.blocks)
              for (long p = grp.P0; p < grp.P1; ++p)
                for (long q = b.Q0; q < b.Q1; ++q) loc[p * NQ + q] = b.weight;
          for (auto const& r : mask.runs)
            for (long c = r.c0; c < r.c0 + r.len; ++c) from_runs[c] = r.weight;
          REQUIRE(loc == from_runs);
          long n_active = 0;
          for (long p = 0; p < NP; ++p)
            for (long q = 0; q < NQ; ++q) {
              REQUIRE(M[(P0 + p) * Np + Q0 + q] == -1.0);
              M[(P0 + p) * Np + Q0 + q] = loc[p * NQ + q];
              n_active += loc[p * NQ + q] > 0.0;
            }
          REQUIRE(n_active == mask.n_active());
          // balance: half of the tile plus the diagonal pieces (at most 1/L of the tile, weight 1/2 counted as active)
          REQUIRE(double(n_active) <= (0.5 + 1.0 / L) * NP * NQ + 1.0);
        }
      for (long P = 0; P < Np; ++P)
        for (long Q = 0; Q < Np; ++Q) {
          REQUIRE(M[P * Np + Q] >= 0.0);
          REQUIRE(M[P * Np + Q] + M[Q * Np + P] == 1.0);
        }
    }
  }
}

// make_pivot_pair_mask on a rank without a tile (NP_loc = 0): no groups and no runs; the origins are stored
TEST_CASE("make_pivot_pair_mask empty tile", "[methods][hf][pivot_mask]") {
  auto mask = make_pivot_pair_mask(37, 10, 0, 23, 14, {0, 10, 23, 37}, 4);
  REQUIRE(mask.groups.empty());
  REQUIRE(mask.runs.empty());
  REQUIRE(mask.n_active() == 0);
  REQUIRE(mask.P_origin == 10);
  REQUIRE(mask.Q_origin == 23);
}
