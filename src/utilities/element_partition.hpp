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


#ifndef UTILITIES_ELEMENT_PARTITION_HPP
#define UTILITIES_ELEMENT_PARTITION_HPP

#include <algorithm>
#include <cmath>
#include <tuple>
#include <utility>
#include <vector>

#include "configuration.hpp"
#include "utilities/check.hpp"
#include "IO/app_loggers.h"

#include "mpi3/communicator.hpp"
#include "nda/nda.hpp"
#include "nda/blas.hpp"

/**
 * Element-wise partitioning of a node-replicated array across the ranks of a
 * global communicator, with node-major part numbering.
 *
 * `proc_grid_partition.hpp` partitions the process grid; this partitions the
 * *elements* of an array over the ranks of an existing communicator, so that a
 * quantity derived from a node-replicated array (an iterative-solver history, a
 * "previous iterate" copy, a norm) is stored and computed once globally instead
 * of once per node. Users: iter_scf::hist_vec_layout (the mixing of
 * the Dyson SCF, the qp SCF, dmft_embed and the LR driver) and lr_hessian_t.
 */
namespace utils {

/**
 * @brief Partition identity of this rank in a global element-striping of a
 *        node-replicated array.
 *
 * The elements of a flattened node-replicated array are cut into `nparts` =
 * comm.size() contiguous parts, one per rank.
 *
 * Parts are numbered by (node index, rank-within-node) rather than by global
 * rank: global ranks are not guaranteed to be numbered contiguously by node,
 * and each node owning one *contiguous* run of parts is what lets the
 * completion step be one allgatherv per node rank (a single one over the node roots for nodes of unequal size).
 */
struct part_map {
  long part_idx   = 0;  ///< this rank's part, in [0, nparts)
  long nparts     = 1;  ///< == comm.size()
  /// First part and number of parts of the node of every member of this rank's internode communicator, in its rank order (the
  /// internode communicator of node rank r holds rank r of every node, ordered by global rank, so its order can differ from
  /// the node order of the part numbering).
  std::vector<long> peer_first, peer_count;
  /// true if every node has the same number of ranks, so that rank r of every node is in one internode communicator
  bool equal_nodes = true;

  /// Contiguous [i0, i1) slice of [0, n) owned by part `idx` of `np`.
  /// Deterministic and identical on every rank.
  static std::pair<long, long> slice(long n, long np, long idx) {
    const long chunk = (n + np - 1) / np;
    const long i0 = std::min(idx * chunk, n);
    const long i1 = std::min(i0 + chunk, n);
    return {i0, i1};
  }

  /// This rank's slice of [0, n).
  std::pair<long, long> my_slice(long n) const { return slice(n, nparts, part_idx); }
};

/**
 * @brief Build the part_map for `mpi`. Collective on mpi.comm.
 *
 * Node roots all-gather their node_comm size over internode_comm and
 * exclusive-scan it; the result is broadcast within each node. Every rank then
 * all-gathers the first part and the part count of the node of each member of its own internode communicator.
 */
template<typename MPI_Context_t>
part_map make_part_map(MPI_Context_t& mpi) {
  part_map pmap;
  pmap.nparts = mpi.comm.size();
  long node_count = mpi.node_comm.size();   // number of parts owned by this rank's node

  // 1. Part numbering and node sizes, from the node roots (the order of their internode communicator)
  long node_first = 0;   // first part owned by this rank's node
  long n_nodes = 0;
  int equal_nodes = 1;   // true if every node has the same number of ranks
  if (mpi.node_comm.root()) {
    n_nodes = mpi.internode_comm.size();
    std::vector<long> sizes(n_nodes, 0);
    long my_size = node_count;
    mpi.internode_comm.all_gather_n(&my_size, 1, sizes.data());
    long total = 0;
    for (long j = 0; j < n_nodes; ++j) {
      if (j == mpi.internode_comm.rank()) node_first = total;
      total += sizes[j];
      if (sizes[j] != sizes[0]) equal_nodes = 0;
    }
    check(total == pmap.nparts, "make_part_map: per-node sizes sum to {} != comm.size() {}", total, pmap.nparts);
  }
  mpi.node_comm.broadcast_n(&node_first, 1, 0);
  mpi.node_comm.broadcast_n(&n_nodes, 1, 0);
  mpi.node_comm.broadcast_n(&equal_nodes, 1, 0);
  pmap.equal_nodes = equal_nodes;
  // The completion of nodes of equal size relies on the internode communicator of every node rank holding one rank of every node
  check(not equal_nodes or mpi.internode_comm.size() == n_nodes,
        "make_part_map: internode communicator has {} ranks for {} nodes of equal size", mpi.internode_comm.size(), n_nodes);
  if (not equal_nodes)
    app_log(2, "make_part_map: nodes of unequal size, the node root alone completes the node-shared slices");

  pmap.part_idx = node_first + mpi.node_comm.rank();
  check(pmap.part_idx >= 0 && pmap.part_idx < pmap.nparts,
        "make_part_map: part_idx {} outside [0, {})", pmap.part_idx, pmap.nparts);

  // 2. The nodes of this rank's internode communicator, in its rank order
  pmap.peer_first.resize(mpi.internode_comm.size());
  pmap.peer_count.resize(mpi.internode_comm.size());
  mpi.internode_comm.all_gather_n(&node_first, 1, pmap.peer_first.data());
  mpi.internode_comm.all_gather_n(&node_count, 1, pmap.peer_count.data());
  return pmap;
}

/**
 * @brief In-place allgatherv over `inter` of the element ranges [lo[k], hi[k]) of data[0, n), where member k of `inter` holds
 *        range k (and every member holds the whole array otherwise). The range core of complete_node_slices; also called for
 *        the node's τ slabs of the LR ΔΣ (lr_gw). Collective on `inter`.
 *
 * Chunked because MPI counts are `int`; without it the LR ΔΣ (10 GB in one call) silently truncates.
 * MPI_IN_PLACE (rather than mpi3's all_gatherv_n) because the send region is this rank's range *of the receive buffer*,
 * which a non-in-place allgatherv may not alias.
 */
inline void allgatherv_ranges_in_place(boost::mpi3::communicator& inter, ComplexType* data, long n,
                                       std::vector<long> const& lo, std::vector<long> const& hi) {
  const long n_peers = inter.size();
  const long max_chunk = 1000000000L;  // < 2^31, so counts/displs fit in int
  std::vector<int> counts(n_peers), displs(n_peers);
  for (long c0 = 0; c0 < n; c0 += max_chunk) {
    const long c1 = std::min(c0 + max_chunk, n);
    for (long k = 0; k < n_peers; ++k) {
      const long a = std::max(lo[k], c0);
      const long b = std::min(hi[k], c1);
      counts[k] = (int)std::max(0L, b - a);
      displs[k] = (counts[k] > 0) ? (int)(a - c0) : 0;
    }
    check(MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_CXX_DOUBLE_COMPLEX, data + c0, counts.data(), displs.data(),
                         MPI_CXX_DOUBLE_COMPLEX, inter.handle()) == MPI_SUCCESS,
          "allgatherv_ranges_in_place: MPI_Allgatherv failed");
  }
}

/**
 * @brief Complete the node-replicated array data[0, n) after every rank wrote only its own part_map slice.
 *        Called by every rank of the node, between the node syncs of complete_shared_slices and, directly, by
 *        lr_hessian_t::complete_rows_in_shm; collective on the internode communicators.
 *
 * Nodes of equal size: rank r of the node does an in-place allgatherv of its own slices over its internode communicator, which holds
 * rank r of every node, so all node ranks move data between the nodes at once. Nodes of unequal size: the internode communicator of
 * rank r > 0 does not reach every node, so the node root alone does the allgatherv of the whole run of parts of its node.
 * The allgatherv itself is allgatherv_ranges_in_place.
 */
template<typename MPI_Context_t>
void complete_node_slices(MPI_Context_t& mpi, part_map const& pmap, ComplexType* data, long n) {
  auto& inter = mpi.internode_comm;
  const long n_peers = inter.size();
  const bool own_slices = pmap.equal_nodes;   // true: every node rank moves its own slices; false: the node root moves the node's run
  if (n_peers <= 1 || n <= 0 || (not own_slices and not mpi.node_comm.root())) return;
  check((long)pmap.peer_first.size() == n_peers, "complete_node_slices: part_map does not belong to this context");

  // 1. Elements [lo[k], hi[k]) that member k of the internode communicator holds
  std::vector<long> lo(n_peers), hi(n_peers);
  for (long k = 0; k < n_peers; ++k) {
    if (own_slices) {
      std::tie(lo[k], hi[k]) = part_map::slice(n, pmap.nparts, pmap.peer_first[k] + mpi.node_comm.rank());
    } else {
      lo[k] = part_map::slice(n, pmap.nparts, pmap.peer_first[k]).first;
      hi[k] = part_map::slice(n, pmap.nparts, pmap.peer_first[k] + pmap.peer_count[k]).first;
    }
  }

  // 2. In-place allgatherv of the ranges
  allgatherv_ranges_in_place(inter, data, n, lo, hi);
}

/**
 * @brief Complete node-replicated shared arrays after every rank of mpi.comm wrote
 *        only its own part_map slice of each. Collective on mpi.comm.
 *
 * The LR solver stripes its element-wise updates of the shared ΔF/ΔΣ/ΔV_QPGW
 * arrays over all ranks: each rank writes only its part_map slice, directly into
 * the node's shared-memory window. Afterwards each node's copy is valid only on
 * the slices of that node's own ranks, while the next step (Dyson solve, kernel
 * apply) reads the whole array on every rank. This wraps complete_node_slices
 * with the window synchronization it needs: fence + node barrier so the transferring
 * ranks see their peers' writes, the allgatherv between the nodes, then fence + barrier so
 * the node ranks see what was received.
 *
 * The completed array is exact when the update is elementwise with coefficients identical
 * on every rank, and every producer of the arrays ends in an internode all_reduce, so that
 * no node holds a private variant of the input.
 *
 * Used by the mixing (iter_scf::hist_vec_layout, scf_common.cpp and
 * lr_driver.cpp) and lr_hessian_t::complete_rows_in_shm.
 */
template<typename MPI_Context_t, typename... sArr_t>
void complete_shared_slices(MPI_Context_t& mpi, part_map const& pmap, sArr_t&... arrs) {
  (arrs.node_sync(), ...);
  mpi.node_comm.barrier();
  (complete_node_slices(mpi, pmap, arrs.local().data(), arrs.local().size()), ...);
  (arrs.node_sync(), ...);
  mpi.comm.barrier();
}

/**
 * @brief Frobenius norm and successive-iterate difference norm from pre-sliced
 *        1D views, reduced over `comm`.
 *
 * The caller has already cut both arrays down to this rank's part_map slice (the
 * "previous iterate" is only stored as that slice), so there is nothing left to
 * re-slice here. The union of the slices covers the array exactly once, so the
 * all_reduce gives the full norm on every rank.
 *
 * @param comm         - [INPUT] communicator the slices are striped over
 * @param a            - [INPUT] this rank's slice of the current array
 * @param b            - [INPUT] this rank's slice of the previous array
 * @param compute_diff - [INPUT] whether to also compute ||a - b||_F
 * @return {||A||_F, ||A - A_prev||_F}
 */
template<typename Comm, typename ArrA, typename ArrB>
std::pair<double, double> striped_norm(Comm& comm, ArrA const& a, ArrB const& b,
                                       bool compute_diff) {
  if (compute_diff) {
    check(a.size() == b.size(),
          "striped_norm: slice sizes differ ({} vs {})", a.size(), b.size());
  }
  double n2 = 0.0, d2 = 0.0;
  if (a.size() > 0) {
    n2 = std::real(nda::blas::dotc(a, a));
    if (compute_diff) {
      d2 = nda::sum(nda::map([](auto x, auto y) {
        double d = std::abs(x - y);
        return d * d;
      })(a, b));
    }
  }
  double acc[2] = {n2, d2};
  comm.all_reduce_in_place_n(acc, 2, std::plus<>{});
  return {std::sqrt(acc[0]), std::sqrt(acc[1])};
}

/**
 * @brief striped_norm of arrays on the slots of field stars: slot j counts weight[j]^2 times.
 *
 * The flattened arrays are (ns, n_slot, nb, nb) (or with a leading time axis), so the element g = first + i of
 * the flattened full array belongs to slot (g / nb2) % weight.size(), nb2 = nb². `first` is the position of this rank's
 * slice in the full array. An empty `weight` is the plain striped_norm. Called for the ΔF and ΔDm norms of the LR
 * driver and for the full-BZ norm of ΔDm of run_lr_efield_calc.
 *
 * @return {||A||, ||A - A_prev||} over the full BZ
 */
template<typename Comm, typename ArrA, typename ArrB>
std::pair<double, double> striped_norm_slots(Comm& comm, ArrA const& a, ArrB const& b, bool compute_diff,
                                             long first, long nb2, std::vector<double> const& weight) {
  if (weight.empty()) return striped_norm(comm, a, b, compute_diff);
  if (compute_diff)
    check(a.size() == b.size(), "striped_norm_slots: slice sizes differ ({} vs {})", a.size(), b.size());
  double acc[2] = {0.0, 0.0};
  for (long i = 0; i < long(a.size()); ++i) {
    const double w = weight[((first + i) / nb2) % weight.size()];
    acc[0] += w * w * std::norm(a(i));
    if (compute_diff) acc[1] += w * w * std::norm(a(i) - b(i));
  }
  comm.all_reduce_in_place_n(acc, 2, std::plus<>{});
  return {std::sqrt(acc[0]), std::sqrt(acc[1])};
}

} // namespace utils

#endif // UTILITIES_ELEMENT_PARTITION_HPP
