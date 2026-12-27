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


#ifndef UTILITIES_LR_UTILS_HPP
#define UTILITIES_LR_UTILS_HPP

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "IO/app_loggers.h"
#include "utilities/check.hpp"
#include "utilities/kpoint_utils.hpp"
#include "utilities/mpi_context.h"
#include "utilities/proc_grid_partition.hpp"
#include "utilities/element_partition.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "mpi3/communicator.hpp"
#include "nda/nda.hpp"
#include "nda/blas.hpp"

namespace utils {

/**
 * @brief Compute k+q mapping for linear response calculations
 *
 * Given a k-point grid and a perturbation wavevector q, compute the mapping
 * kpq_map[ik] = ik' where k[ik] + q = k[ik'] (mod G).
 *
 * @param kpts_crys   - [INPUT] k-points in crystal coordinates (nkpts, 3)
 * @param q_vec       - [INPUT] perturbation wavevector in crystal coordinates (3,)
 * @param kpq_map     - [OUTPUT] k → k+q index mapping (nkpts,)
 * @param threshold   - [INPUT] tolerance for k-point matching
 */
inline void calculate_kpq_map(nda::ArrayOfRank<2> auto const& kpts_crys,
                              nda::ArrayOfRank<1> auto const& q_vec,
                              nda::ArrayOfRank<1> auto&& kpq_map,
                              double threshold = 1e-6) {
  long nkpts = kpts_crys.shape(0);
  utils::check(kpts_crys.shape(1) == 3, "calculate_kpq_map: kpts_crys.shape(1) != 3");
  utils::check(q_vec.shape(0) == 3, "calculate_kpq_map: q_vec.shape(0) != 3");
  utils::check(kpq_map.shape(0) == nkpts, "calculate_kpq_map: kpq_map size mismatch");

  for (long ik = 0; ik < nkpts; ++ik) {
    kpq_map(ik) = find_kpoint(kpts_crys, kpts_crys(ik, 0) + q_vec(0),
                              kpts_crys(ik, 1) + q_vec(1), kpts_crys(ik, 2) + q_vec(2),
                              threshold);
    utils::check(kpq_map(ik) >= 0,
                 "calculate_kpq_map: Could not find k+q for ik={}, k=({}, {}, {}), q=({}, {}, {})",
                 ik, kpts_crys(ik, 0), kpts_crys(ik, 1), kpts_crys(ik, 2),
                 q_vec(0), q_vec(1), q_vec(2));
  }
}

/// Fill the k -> k+q map of the mean field `mf` if `kpq_map` is still empty. Called by the LR solvers (lr_rpa_pi, lr_gw,
/// lr_scr_coulomb_t), which get the mean field with their first THC handle.
inline void ensure_kpq_map(nda::array<int, 1>& kpq_map, auto const& mf, nda::array<double, 1> const& q_vec) {
  if (kpq_map.size() != 0) return;
  kpq_map.resize(mf.nkpts());
  calculate_kpq_map(mf.kpts_crystal(), q_vec, kpq_map);
}

/**
 * @brief Check if q is approximately zero (Gamma point)
 *
 * @param q_vec       - [INPUT] perturbation wavevector in crystal coordinates (3,)
 * @param threshold   - [INPUT] tolerance
 * @return true if q is approximately zero, false otherwise
 */
inline bool is_q_gamma(nda::ArrayOfRank<1> auto const& q_vec, double threshold = 1e-6) {
  return wrapped_norm2(q_vec(0), q_vec(1), q_vec(2)) < threshold * threshold;
}

/**
 * @brief Find IBZ index of a given q-vector
 *
 * Searches k-points (k-grid == q-grid) for the one matching q_vec (mod G),
 * then maps to IBZ via qp_to_ibz.
 *
 * @param kpts_crys   - [INPUT] k-points in crystal coordinates (nkpts, 3)
 * @param q_vec       - [INPUT] perturbation wavevector in crystal coordinates (3,)
 * @param qp_to_ibz   - [INPUT] full BZ q-point → IBZ q-point mapping (nkpts,)
 * @param threshold   - [INPUT] tolerance for k-point matching
 * @return IBZ index of q_vec
 */
inline long find_q_ibz_index(nda::ArrayOfRank<2> auto const& kpts_crys,
                             nda::ArrayOfRank<1> auto const& q_vec,
                             nda::ArrayOfRank<1> auto const& qp_to_ibz,
                             double threshold = 1e-6) {
  long nkpts = kpts_crys.shape(0);
  utils::check(kpts_crys.shape(1) == 3, "find_q_ibz_index: kpts_crys.shape(1) != 3");
  utils::check(q_vec.shape(0) == 3, "find_q_ibz_index: q_vec.shape(0) != 3");
  utils::check(qp_to_ibz.shape(0) == nkpts, "find_q_ibz_index: qp_to_ibz size mismatch");

  long ik = find_kpoint(kpts_crys, q_vec(0), q_vec(1), q_vec(2), threshold);
  utils::check(ik >= 0, "find_q_ibz_index: Could not find q=({}, {}, {}) in k-point grid",
               q_vec(0), q_vec(1), q_vec(2));
  return qp_to_ibz(ik);
}

/**
 * @brief Find full-BZ index of a given q-vector
 *
 * Searches a full-BZ q-grid for the entry matching q_vec (mod G).
 * Mirrors find_q_ibz_index but returns the raw full-BZ index (no IBZ folding).
 *
 * @param qpts_crys   - [INPUT] q-points in crystal coordinates (nkpts, 3)
 * @param q_vec       - [INPUT] target q-vector in crystal coordinates (3,)
 * @param threshold   - [INPUT] tolerance for q-point matching
 * @return full-BZ index of q_vec
 */
inline long find_q_full_index(nda::ArrayOfRank<2> auto const& qpts_crys,
                              nda::ArrayOfRank<1> auto const& q_vec,
                              double threshold = 1e-6) {
  utils::check(qpts_crys.shape(1) == 3, "find_q_full_index: qpts_crys.shape(1) != 3");
  utils::check(q_vec.shape(0) == 3, "find_q_full_index: q_vec.shape(0) != 3");

  long ik = find_kpoint(qpts_crys, q_vec(0), q_vec(1), q_vec(2), threshold);
  utils::check(ik >= 0, "find_q_full_index: Could not find q=({}, {}, {}) in q-point grid",
               q_vec(0), q_vec(1), q_vec(2));
  return ik;
}

/**
 * @brief Log the min, median and max over the ranks of a time, each with its host, and the mean per host.
 *
 * Called once per solve from the timer print of the LR kernels, with the time a rank spent in its loop over its own τ
 * points: the slowest host sets how long the other pools wait. Collective over `comm`.
 *
 * @param name    - [INPUT] what was timed
 * @param seconds - [INPUT] this rank's time
 */
inline void log_pool_times(boost::mpi3::communicator& comm, std::string const& name, double seconds) {
  struct sample_t { double seconds; char host[MPI_MAX_PROCESSOR_NAME]; };
  // 1. Gather (seconds, host) of every rank on the root
  sample_t mine{seconds, {}};
  int len = 0;
  MPI_Get_processor_name(mine.host, &len);
  std::vector<sample_t> all(comm.root() ? comm.size() : 0);
  MPI_Gather(&mine, sizeof(sample_t), MPI_BYTE, all.data(), sizeof(sample_t), MPI_BYTE, 0, comm.get());
  if (not comm.root()) return;
  // 2. Min, median and max over the ranks
  std::sort(all.begin(), all.end(), [](auto const& a, auto const& b) { return a.seconds < b.seconds; });
  auto const& lo = all.front(), &med = all[all.size() / 2], &hi = all.back();
  app_log(2, "  {}: per rank min {:.3f} s ({}), median {:.3f} s ({}), max {:.3f} s ({})",
          name, lo.seconds, lo.host, med.seconds, med.host, hi.seconds, hi.host);
  // 3. Mean over the ranks of each host
  std::map<std::string, std::pair<double, long>> hosts;
  for (auto const& s : all) { auto& h = hosts[s.host]; h.first += s.seconds; ++h.second; }
  std::string line;
  for (auto const& [host, h] : hosts) line += fmt::format(" {} {:.3f} s;", host, h.first / double(h.second));
  app_log(2, "  {}: mean per host:{}", name, line);
}

/**
 * @brief τ range [first, last) whose complete (q, P, Q) tiles the ranks of this node hold.
 *
 * Empty (on every rank) if a τ pool spans nodes, if the nodes differ in size, or if the pools of some node do not hold one
 * contiguous range; {0, 0} on a node without τ points. Called by lr_gw (gather of ΔΣ over the nodes) and by the LR W
 * solve (the τ plane of a node). Collective over mpi.comm.
 *
 * @param t_origin     - [INPUT] first τ of this rank's tile
 * @param nt_loc       - [INPUT] number of τ of this rank's tile
 * @param pool_in_node - [INPUT] true if every τ pool is inside one node (same on every rank)
 */
template<typename mpi_t>
std::optional<std::array<long, 2>> node_tau_range(mpi_t& mpi, long t_origin, long nt_loc, bool pool_in_node) {
  // 1. The ranges [t_origin, t_origin + nt_loc) of the node's ranks, sorted; one contiguous range?
  std::array<long, 2> mine = {t_origin, t_origin + nt_loc};
  std::vector<std::array<long, 2>> all(mpi.node_comm.size());
  MPI_Allgather(mine.data(), 2, MPI_LONG, all.data(), 2, MPI_LONG, mpi.node_comm.get());
  std::sort(all.begin(), all.end());
  std::array<long, 2> range = {0, 0};
  bool contiguous = true;
  for (auto const& [t0, t1] : all) {
    if (t1 == t0) continue;
    if (range[1] == range[0]) range = {t0, t1};
    else if (t0 > range[1]) contiguous = false;
    else range[1] = std::max(range[1], t1);
  }
  // 2. Equal node sizes: min of {size, -size} is {smallest, -largest}
  std::array<long, 2> nsize = {long(mpi.node_comm.size()), -long(mpi.node_comm.size())};
  mpi.comm.all_reduce_in_place_n(nsize.data(), 2, boost::mpi3::min<>{});
  long ok = pool_in_node and contiguous and nsize[0] == -nsize[1];
  mpi.comm.all_reduce_in_place_n(&ok, 1, boost::mpi3::min<>{});
  if (not ok) return std::nullopt;
  return range;
}

/// q-local distribution: pgrid = {tpools, 1, np_P, np_Q}
/// q-axis is local (undivided). Distributes over τ and PQ. Rank r of the communicator has the τ-pool coordinate
/// r / (np_P np_Q), so a τ pool is a block of consecutive ranks; with consecutive ranks on a node (block placement)
/// a pool of size dividing the ranks per node lies inside one node. `rpn` is mpi_context_t::ranks_per_node of the
/// communicator (0: unknown or not block placed, which keeps the idle-slot rule alone).
inline auto lr_W_q_local_dist(long nproc, long nt, long NP, long rpn = 0)
    -> std::tuple<std::array<long,4>, std::array<long,4>>
{
  // τ pools: among the divisors of nproc from tpools_max/2 to tpools_max, the number with the fewest idle τ slots
  // (the busiest pool takes ceil(nt/i) points, so i*ceil(nt/i) - nt slots idle); ties go to more pools.
  // E.g. nt = 41, nproc = 96: 8 pools idle 7 slots (6 points on the busiest), 6 pools idle 1 (7 points).
  // On several nodes (uniform nodes, nproc a multiple of the ranks per node) only pool counts whose pool size divides
  // the ranks per node qualify, so that a τ pool is inside one node; if none does, all of them qualify.
  // E.g. nt = 41, 5 nodes of 96: 6 pools (80 ranks each, across nodes) are replaced by 5 pools (one node each).
  const long tpools_max = find_proc_grid_max_npools(nproc, nt, 0.2);
  auto idle_slots = [nt](long i) { return i * ((nt + i - 1) / i) - nt; };
  auto pick_tpools = [&](bool node_local_only) {
    long best = 0;
    for (long i = tpools_max; 2 * i >= tpools_max; --i) {
      if (nproc % i != 0 or (node_local_only and rpn % (nproc / i) != 0)) continue;
      if (best == 0 or idle_slots(i) < idle_slots(best)) best = i;
    }
    return best;
  };
  const bool multi_node = rpn > 0 and nproc > rpn and nproc % rpn == 0;
  long tpools = multi_node ? pick_tpools(true) : 0;  // true if some pool count puts every pool inside one node
  if (tpools == 0) tpools = pick_tpools(false);
  long np_PQ = nproc / tpools;
  long np_P = find_proc_grid_min_diff(np_PQ, 1, 1);
  long np_Q = np_PQ / np_P;

  std::array<long, 4> pgrid = {tpools, 1, np_P, np_Q};
  // Per-dimension block sizes: each rank gets 1 SLATE tile per PQ dimension.
  // This ensures the block distribution is recognized as 2D cyclic by SLATE.
  long P_bs = std::max(NP / std::max(np_P, 1L), 1L);
  long Q_bs = std::max(NP / std::max(np_Q, 1L), 1L);
  std::array<long, 4> bsize = {1, 1, P_bs, Q_bs};

  return {pgrid, bsize};
}

/// lr_W_q_local_dist of the PH-symmetric half of a fermionic τ axis with `nt_f` points: the tiling of W_c(t,R,P,Q)
/// (lr_W_operands::dW_tRPQ). The build and the cache check (build_lr_W_operands, lr_W_cache_mismatch) use this one.
inline auto lr_W_tRPQ_dist(long nproc, long nt_f, long NP, long rpn = 0)
{
  long nt_half = (nt_f + 1) / 2;
  return lr_W_q_local_dist(nproc, nt_half, NP, rpn);
}

/// Aux-basis kernel distribution: pgrid = {1, np_P, np_Q} over (q, P, Q), q
/// undivided. The tiling lr_hf's exchange path fetches the Coulomb kernel on;
/// any kernel meant to be added to it (the static screened W of HSEX) has to be
/// built on the same one.
inline auto lr_aux_kernel_pgrid(long nproc) -> std::array<long, 3>
{
  long np_P = find_proc_grid_min_diff(nproc, 1, 1);
  return {1, np_P, nproc / np_P};
}

/// Validate that a distributed 4D array follows the lr_W_q_local_dist pattern:
/// pgrid[1] == 1 (q undivided).
template<typename darray_t>
void check_W_q_local_dist(const darray_t& d, const std::string& caller) {
  auto pgrid = d.grid();
  check(pgrid[1] == 1,
        "{}: expected q-local dist (pgrid[1]==1), got pgrid=({},{},{},{})",
        caller, pgrid[0], pgrid[1], pgrid[2], pgrid[3]);
}

/**
 * Transpose first two axes of a distributed 4D array: (A, B, P, Q) → (B, A, P, Q).
 *
 * Requires one of the first two axes to be undivided (pgrid=1), which allows
 * a purely local reorder with no MPI communication.
 * All LR call sites satisfy this precondition (τ-dist has pgrid[1]==1).
 */
template<typename Array_4D_t, typename communicator_t>
auto transpose_axes_01(
    memory::darray_t<Array_4D_t, communicator_t>& d_in,
    communicator_t& comm) {
  auto [g0, g1, g2, g3] = d_in.grid();
  auto [s0, s1, s2, s3] = d_in.global_shape();
  auto [b0, b1, b2, b3] = d_in.block_size();

  check(g0 == 1 || g1 == 1,
      "transpose_axes_01: one of the first two axes must be undivided "
      "(pgrid[0]={}, pgrid[1]={})", g0, g1);

  // output block = the input's block with axes 0 and 1 swapped (keeps an orbit-aligned (P, Q) block of
  // pivot_permutation; for a chunk layout it is the block make_distributed_array gives the swapped grid)
  auto [o0, o1, o2, o3] = d_in.origin();
  auto [l0, l1, l2, l3] = d_in.local_shape();
  memory::darray_t<Array_4D_t, communicator_t> d_out(
      std::addressof(comm), {g1, g0, g2, g3}, {s1, s0, s2, s3}, {l1, l0, l2, l3}, {o1, o0, o2, o3}, {b1, b0, b2, b3});

  auto in_loc = d_in.local();
  auto out_loc = d_out.local();
  long n0 = d_in.local_shape()[0];
  long n1 = d_in.local_shape()[1];
  check(d_out.local_shape()[0] == n1 && d_out.local_shape()[1] == n0,
      "transpose_axes_01: output local shape ({},{}) != expected ({},{})",
      d_out.local_shape()[0], d_out.local_shape()[1], n1, n0);
  for (long i01 = 0; i01 < n0 * n1; ++i01) {
    long i0 = i01 / n1;
    long i1 = i01 % n1;
    out_loc(i1, i0, nda::ellipsis{}) = in_loc(i0, i1, nda::ellipsis{});
  }
  comm.barrier();
  return d_out;
}

} // namespace utils

#endif // UTILITIES_LR_UTILS_HPP
