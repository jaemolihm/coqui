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


#ifndef COQUI_LR_SIGMA_REDUCE_HPP
#define COQUI_LR_SIGMA_REDUCE_HPP

#include <algorithm>
#include <vector>
#include "numerics/shared_array/nda.hpp"

namespace methods::solvers {

// Field A2P writes only representative k; the LR driver reconstructs the
// others after the head correction. Reuse the now idle A2P scratch. As in
// shared_array::all_reduce_parallel, local rank r reduces with rank r of
// every other host. Fail closed if an internode group misses a host.
inline void reduce_field_sigma(auto& sigma, std::vector<long> const& reps, auto& work) {
  auto& node = *sigma.node_comm();
  auto& world = *sigma.communicator();
  auto& inter = *sigma.internode_comm();
  auto [nt,ns,nk,nb,nb2] = sigma.shape();
  const long nr = reps.size(), block = nb*nb2;
  if (node.size() == world.size() || nr == nk || block > 1000000000L) {
    sigma.all_reduce_parallel();
    return;
  }
  const long width = world.all_reduce_value(long(node.size()), boost::mpi3::min<>{});
  const long hosts = world.all_reduce_value(long(node.root() ? 1 : 0), std::plus<>{});
  utils::check(nr > 0 && block > 0 && work.extent(0) > 0 && work.extent(1) == nb && work.extent(2) == nb2 &&
               (node.rank() >= width || inter.size() == hosts), "Invalid field Sigma reduction layout");
  sigma.node_sync();
  if (node.rank() < width) {
    auto [lo,hi] = itertools::chunk_range(0, nt*ns*nr, width, node.rank());
    const long capacity = std::min(long(work.extent(0)), 1000000000L/block);
    auto data = sigma.local();
    auto row = [&](long j) { return data.data() + ((j/nr)*nk + reps[j%nr])*block; };
    for (long start = lo; start < hi; start += capacity) {
      long count = std::min(capacity, long(hi)-start);
      for (long j = 0; j < count; ++j)
        std::copy_n(row(start+j), block, work.data()+j*block);
      inter.all_reduce_in_place_n(work.data(), count*block, std::plus<>{});
      for (long j = 0; j < count; ++j)
        std::copy_n(work.data()+j*block, block, row(start+j));
    }
  }
  sigma.node_sync();
}

} // namespace methods::solvers
#endif
