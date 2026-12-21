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
 * Sum a node-replicated shared array a(s,k,i,j) over the nodes on its representative k slots `reps` only. The caller wrote the
 * representative slots and the other k slots are left as they are: they are not reduced, so a caller that needs them rebuilds them
 * from the representatives. It saves the reduction traffic of the k slots that a rebuild overwrites anyway.
 * As in shared_array::all_reduce_parallel, local rank r reduces with rank r of every other host, here on a share of the
 * (s, representative) rows; each rank gathers its share into its own scratch, sums it over the hosts and writes it back.
 * Falls back to all_reduce_parallel on one host, if every k is a representative, or for a row above the MPI count limit.
 */
template<class shared_t>
void reduce_representatives(shared_t& a, std::vector<long> const& reps) {
  auto& node = *a.node_comm();
  auto& world = *a.communicator();
  auto& inter = *a.internode_comm();
  auto shape = a.shape();
  static_assert(std::tuple_size_v<decltype(shape)> == 4, "reduce_representatives: the array is (s,k,i,j)");
  const long ns = shape[0], nk = shape[1], block = shape[2] * shape[3], nr = reps.size();
  constexpr long max_count = 1000000000L;   // MPI counts are int
  if (node.size() == world.size() || nr == nk || block > max_count) {
    a.all_reduce_parallel();
    return;
  }
  utils::check(nr > 0 && block > 0, "reduce_representatives: no representatives");
  // 1. The ranks 0..width-1 of every host reduce, the same number on all hosts, so that the inter-host groups are complete
  const long width = world.all_reduce_value(long(node.size()), boost::mpi3::min<>{});
  // 2. The same scratch size on every rank (the largest share), so that all ranks make the same number of reductions
  const long rows = ns * nr, rows_share = (rows + width - 1) / width, capacity = std::min(rows_share, max_count / block);
  std::vector<typename std::decay_t<shared_t>::value_type> work(capacity * block);
  a.node_sync();
  if (node.rank() < width) {
    auto [lo,hi] = itertools::chunk_range(0, rows, width, node.rank());
    auto data = a.local();
    auto row = [&](long j) { return data.data() + ((j/nr)*nk + reps[j%nr])*block; };
    for (long start = 0; start < rows_share; start += capacity) {
      // 3. Gather this chunk of rows (possibly none on this rank), sum it over the hosts, and write it back
      const long first = std::min<long>(lo + start, hi), count = std::min<long>(capacity, hi - first);
      for (long j = 0; j < count; ++j)
        std::copy_n(row(first+j), block, work.data()+j*block);
      if (count > 0) inter.all_reduce_in_place_n(work.data(), count*block, std::plus<>{});   // count is the same on every host of this inter group
      for (long j = 0; j < count; ++j)
        std::copy_n(work.data()+j*block, block, row(first+j));
    }
  }
  a.node_sync();
}

} // namespace math::shm
#endif
