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

#ifndef COQUI_PIVOT_PAIR_MASK_HPP
#define COQUI_PIVOT_PAIR_MASK_HPP

#include <algorithm>
#include <array>
#include <vector>

#include "utilities/check.hpp"

namespace methods {
namespace solvers {

/**
 * Entry weights M(P,Q) of the pivot-pair mask with M(P,Q) + M(Q,P) = 1 on every (P,Q), restricted to the (P,Q)
 * tile of one rank, for the two-point aux-space responses with ΔA(k)^T = ΔA(-k-Q) (time-reversal-even perturbation).
 * Computing only the entries with M ≠ 0 and adding the transposed partner entries from -k-Q gives the whole ΔA:
 *   ΔA(k) = M ⊙ ΔA(k) + (M ⊙ ΔA(-k-Q))^T.
 *
 * The tile is described in its own local coordinates as row groups: a row group is a range of local rows P in
 * [P0, P1) with the column blocks [Q0, Q1) (local columns) of weight 1 or 1/2 that are active on those rows.
 * `runs` is the same set as runs of the flattened local (P,Q) column index c = P*NQ_loc + Q: one run per
 * (row, block), for the k<->R FFTs and the Hadamard products that act on the flattened columns.
 */
struct pivot_pair_mask_t {
  struct block_t {
    long Q0, Q1;    // local column range
    double weight;  // 1, or 1/2 on a piece that meets its own transpose (diagonal sub-block)
  };
  struct row_group_t {
    long P0, P1;                  // local row range
    std::vector<block_t> blocks;  // active column blocks, increasing Q0
  };
  struct run_t {
    long c0, len;   // first flattened local column and number of columns
    double weight;
  };
  long NP_loc = 0, NQ_loc = 0;      // extent of the tile
  long P_origin = 0, Q_origin = 0;  // global index of its first row and column
  std::vector<row_group_t> groups;
  std::vector<run_t> runs;   // (flattened-column order: increasing row, then increasing Q0)

  /// Row group of the tile in the form read by thc_solver_comm::two_stage_a2p_t: rows [row0, row0 + nrow) with the runs [c0, c1) of local columns
  struct a2p_group_t {
    long row0, nrow;
    std::vector<std::array<long, 2>> runs;
  };
  /// The groups of the tile as a2p_group_t (the weights are not carried: they are applied where the aux tile is filled)
  std::vector<a2p_group_t> a2p_groups() const {
    std::vector<a2p_group_t> out;
    for (auto const& g : groups) {
      a2p_group_t a{g.P0, g.P1 - g.P0, {}};
      for (auto const& b : g.blocks) a.runs.push_back({b.Q0, b.Q1});
      out.push_back(std::move(a));
    }
    return out;
  }

  /// Number of entries of the tile that are computed (weight counted as 1)
  long n_active() const {
    long n = 0;
    for (auto const& g : groups)
      for (auto const& b : g.blocks) n += (g.P1 - g.P0) * (b.Q1 - b.Q0);
    return n;
  }
};

/**
 * Pivot-pair mask of the (P,Q) tile P_origin + [0, NP_loc) x Q_origin + [0, NQ_loc): a global checkerboard of
 * sub-blocks. Called by lr_gw (once per run, on every rank) for the ΔΣ pair reduction.
 *
 * The pivot axis [0, Np) is cut at `tile_cuts` (the union of the P- and Q-tile boundaries of every rank of the
 * pool, so that each piece lies inside one tile on both axes) and each interval is subdivided into at most L
 * pieces. With a, b the global indices of the row and column pieces,
 *   M = 1 if (a < b and a + b even) or (a > b and a + b odd),   M = 0 for the other a ≠ b,   M = 1/2 if a = b,
 * hence M + M^T = 1 entrywise on any grid, balanced to within one piece per row (each rank keeps about
 * 1/2 + 1/(2L) of its tile).
 *
 * @param Np         - [INPUT] number of pivots
 * @param P_origin   - [INPUT] first global row of the tile
 * @param NP_loc     - [INPUT] number of rows of the tile (0 for a rank without a tile)
 * @param Q_origin   - [INPUT] first global column of the tile
 * @param NQ_loc     - [INPUT] number of columns of the tile
 * @param tile_cuts  - [INPUT] interval boundaries of the pivot axis, any order, duplicates allowed; 0 and Np are added
 * @param L          - [INPUT] pieces per interval (>= 1)
 */
inline pivot_pair_mask_t make_pivot_pair_mask(long Np, long P_origin, long NP_loc, long Q_origin, long NQ_loc,
                                              std::vector<long> tile_cuts, int L) {
  utils::check(L >= 1, "make_pivot_pair_mask: L must be >= 1, got {}", L);
  utils::check(P_origin >= 0 and P_origin + NP_loc <= Np and Q_origin >= 0 and Q_origin + NQ_loc <= Np,
               "make_pivot_pair_mask: tile outside [0, {}): rows [{}, {}), columns [{}, {})",
               Np, P_origin, P_origin + NP_loc, Q_origin, Q_origin + NQ_loc);
  // 1. cut set: the tile boundaries plus the ends, sorted
  tile_cuts.push_back(0);
  tile_cuts.push_back(Np);
  std::sort(tile_cuts.begin(), tile_cuts.end());
  tile_cuts.erase(std::unique(tile_cuts.begin(), tile_cuts.end()), tile_cuts.end());
  // 2. pieces: piece_start[i] is the first pivot of piece i; each interval is cut into min(L, length) equal parts
  std::vector<long> piece_start;
  for (std::size_t i = 0; i + 1 < tile_cuts.size(); ++i) {
    long c0 = tile_cuts[i], len = tile_cuts[i + 1] - tile_cuts[i];
    long parts = std::min<long>(L, len);
    for (long j = 0; j < parts; ++j) piece_start.push_back(c0 + j * len / parts);
  }
  piece_start.push_back(Np);
  long npieces = long(piece_start.size()) - 1;
  // 3. the pieces of the tile's rows and columns; every piece lies inside one tile
  auto pieces_in = [&](long origin, long n_loc) {
    std::vector<long> idx;
    for (long i = 0; i < npieces; ++i)
      if (piece_start[i] >= origin and piece_start[i + 1] <= origin + n_loc) idx.push_back(i);
    return idx;
  };
  auto row_pieces = pieces_in(P_origin, NP_loc);
  auto col_pieces = pieces_in(Q_origin, NQ_loc);
  // a tile boundary missing from tile_cuts would leave a piece straddling it: the pieces must tile the rows and columns
  auto covered = [&](std::vector<long> const& idx) {
    long n = 0;
    for (long i : idx) n += piece_start[i + 1] - piece_start[i];
    return n;
  };
  utils::check(covered(row_pieces) == NP_loc and covered(col_pieces) == NQ_loc,
               "make_pivot_pair_mask: tile_cuts do not contain the tile boundaries");
  // 4. weights of the sub-blocks of the checkerboard
  pivot_pair_mask_t mask;
  mask.NP_loc = NP_loc;
  mask.NQ_loc = NQ_loc;
  mask.P_origin = P_origin;
  mask.Q_origin = Q_origin;
  for (long a : row_pieces) {
    pivot_pair_mask_t::row_group_t g{piece_start[a] - P_origin, piece_start[a + 1] - P_origin, {}};
    for (long b : col_pieces) {
      double w = (a == b) ? 0.5 : (((a < b) == ((a + b) % 2 == 0)) ? 1.0 : 0.0);
      if (w == 0.0) continue;
      g.blocks.push_back({piece_start[b] - Q_origin, piece_start[b + 1] - Q_origin, w});
    }
    if (g.blocks.empty()) continue;
    for (long p = g.P0; p < g.P1; ++p)
      for (auto const& b : g.blocks) mask.runs.push_back({p * NQ_loc + b.Q0, b.Q1 - b.Q0, b.weight});
    mask.groups.push_back(std::move(g));
  }
  return mask;
}

} // solvers
} // methods

#endif
