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


#ifndef COQUI_REDUCE_REPRESENTATIVES_HPP
#define COQUI_REDUCE_REPRESENTATIVES_HPP

#include <algorithm>
#include <vector>
#include "numerics/shared_array/nda.hpp"

namespace math::shm {

/**
 * Sum a node-replicated shared array over the nodes on its representative k slots only. The array has the k axis third
 * from the end, (..., nk, nb, nb2): ΔΣ(t,s,k,a,b), ΔF and ΔDm (s,k,a,b). The caller wrote the representative slots
 * `reps` of every leading index (field A2P, the ΔDm of the representatives) and left the others at zero; those others are
 * not reduced and are rebuilt from the representatives by field_stars::expand, which every caller applies next (the
 * LR driver after the head correction of ΔΣ, right after lr_hf::evaluate for ΔF, inside lr_dyson for ΔDm).
 * Called by lr_gw (ΔΣ, with its idle A2P scratch as `work`), lr_hf (ΔF) and lr_dyson (ΔDm) when field stars are set.
 * As in shared_array::all_reduce_parallel, local rank r reduces with rank r of every other host, here on a share of the
 * (leading, representative) rows. `work` holds at least one row (nb·nb2 values); the overload without it allocates one.
 * Falls back to all_reduce_parallel on one host, if every k is a representative or for a row above the MPI count limit.
 * Fails closed if an internode group misses a host.
 */
template<class shared_t, class work_t>
void reduce_representatives(shared_t& a, std::vector<long> const& reps, work_t& work) {
  auto& node = *a.node_comm();
  auto& world = *a.communicator();
  auto& inter = *a.internode_comm();
  auto shape = a.shape();
  constexpr int R = int(std::tuple_size_v<decltype(shape)>);
  const long nk = shape[R - 3], block = shape[R - 2] * shape[R - 1], nr = reps.size();
  long nlead = 1;
  for (int d = 0; d < R - 3; ++d) nlead *= shape[d];
  if (node.size() == world.size() || nr == nk || block > 1000000000L) {
    a.all_reduce_parallel();
    return;
  }
  const long width = world.all_reduce_value(long(node.size()), boost::mpi3::min<>{});
  const long hosts = world.all_reduce_value(long(node.root() ? 1 : 0), std::plus<>{});
  const long rows_fit = world.all_reduce_value(std::min(long(work.size()) / block, 1000000000L / block), boost::mpi3::min<>{});
  utils::check(nr > 0 && block > 0 && long(work.size()) >= block && (node.rank() >= width || inter.size() == hosts),
               "Invalid representative reduction layout");
  a.node_sync();
  if (node.rank() < width) {
    // 1. This rank's share of the rows (leading index, representative), at most the scratch capacity at a time
    auto [lo,hi] = itertools::chunk_range(0, nlead*nr, width, node.rank());
    const long capacity = rows_fit;   // the smallest scratch of any rank, so that every host makes the same number of reductions
    auto data = a.local();
    auto row = [&](long j) { return data.data() + ((j/nr)*nk + reps[j%nr])*block; };
    for (long start = lo; start < hi; start += capacity) {
      // 2. Gather the rows, sum them over the hosts, and write them back
      long count = std::min(capacity, long(hi)-start);
      for (long j = 0; j < count; ++j)
        std::copy_n(row(start+j), block, work.data()+j*block);
      inter.all_reduce_in_place_n(work.data(), count*block, std::plus<>{});
      for (long j = 0; j < count; ++j)
        std::copy_n(work.data()+j*block, block, row(start+j));
    }
  }
  a.node_sync();
}

/// reduce_representatives with its own scratch of one rank's share of the rows (capped at 1e9 values).
template<class shared_t>
void reduce_representatives(shared_t& a, std::vector<long> const& reps) {
  auto shape = a.shape();
  constexpr int R = int(std::tuple_size_v<decltype(shape)>);
  const long block = shape[R - 2] * shape[R - 1];
  long nlead = 1;
  for (int d = 0; d < R - 3; ++d) nlead *= shape[d];
  const long width = std::max<long>(1, a.node_comm()->size());
  const long rows = std::min((nlead * long(reps.size()) + width - 1) / width, 1000000000L / std::max<long>(block, 1));
  std::vector<typename std::decay_t<shared_t>::value_type> work(std::max<long>(rows, 1) * block);
  reduce_representatives(a, reps, work);
}

} // namespace math::shm
#endif
