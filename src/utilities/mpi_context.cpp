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



#include "configuration.hpp"
#include "utilities/check.hpp"
#include <cstdlib>
#include <string>
#include "utilities/mpi_context.h"
#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"
#include "mpi3/shared_communicator.hpp"
#if defined(ENABLE_NCCL)
#include "mpi3/nccl/communicator.hpp"
#endif

namespace mpi3 = boost::mpi3;
namespace utils {

long block_ranks_per_node(mpi3::communicator& comm, mpi3::communicator& node_comm) {
  // 1. first[i] = comm rank of the first rank of the node of rank i; the node is block placed if comm.rank() = first + node rank
  long first = comm.rank();
  node_comm.broadcast_n(&first, 1, 0);
  // 2. stats = {max size, -min size, 1 if some rank is not first + node rank}, reduced over comm
  long stats[3] = {node_comm.size(), -node_comm.size(), comm.rank() != first + node_comm.rank()};
  comm.all_reduce_in_place_n(stats, 3, mpi3::max<>{});
  if (stats[2]) return -1;  // ranks of a node are not consecutive (e.g. --map-by node)
  // 3. uniform nodes: every node holds the same number of ranks (consecutive blocks of one size tile the communicator)
  return stats[0] == -stats[1] ? stats[0] : 0;
}

mpi_context_t<mpi3::communicator> make_mpi_context() {
  using mpi3::communicator;
  using mpi3::shared_communicator;
  utils::check(boost::mpi3::initialized(), "Uninitialized MPI3.");
  auto world = mpi3::environment::get_world_instance();
  auto node_comm = world.split_shared();
  auto internode_comm = world.split(node_comm.rank(), world.rank());
  const long ranks_per_node = block_ranks_per_node(world, node_comm);
#if defined(ENABLE_NCCL)
  mpi3::nccl::communicator dev_comm(world);
  mpi_context_t<communicator,shared_communicator,mpi3::nccl::communicator> ctx(std::move(world),std::move(node_comm),std::move(internode_comm),std::move(dev_comm));
#else
  mpi_context_t<communicator,shared_communicator> ctx(std::move(world),std::move(node_comm),std::move(internode_comm));
#endif
  ctx.ranks_per_node = ranks_per_node;
  return ctx;
};

mpi_context_t<mpi3::communicator> make_mpi_context(mpi3::communicator& comm) {
  using mpi3::communicator;
  using mpi3::shared_communicator;
  utils::check(boost::mpi3::initialized(), "Uninitialized MPI3.");
  mpi3::communicator comm_copy(comm); 
  auto node_comm = comm.split_shared();
  auto internode_comm = comm.split(node_comm.rank(), comm.rank());
  const long ranks_per_node = block_ranks_per_node(comm, node_comm);
#if defined(ENABLE_NCCL)
  mpi3::nccl::communicator dev_comm(comm);
  mpi_context_t<communicator,shared_communicator,mpi3::nccl::communicator> ctx(std::move(comm_copy),std::move(node_comm),std::move(internode_comm),std::move(dev_comm));
#else
  mpi_context_t<communicator,shared_communicator> ctx(std::move(comm_copy),std::move(node_comm),std::move(internode_comm));
#endif
  ctx.ranks_per_node = ranks_per_node;
  return ctx;
};

}
