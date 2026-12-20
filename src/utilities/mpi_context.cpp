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

// The value lives in the environment of the process, not in a static: the python modules each carry their own copy of
// this file, and the value set by the MpiHandler of one must be read by the LR code of another.
long world_ranks_per_node() {
  char const* value = std::getenv("COQUI_WORLD_RANKS_PER_NODE");
  return value ? std::atol(value) : 0;
}

mpi_context_t<mpi3::communicator> make_mpi_context() {
  using mpi3::communicator;
  using mpi3::shared_communicator;
  utils::check(boost::mpi3::initialized(), "Uninitialized MPI3.");
  auto world = mpi3::environment::get_world_instance();
  auto node_comm = world.split_shared();
  auto internode_comm = world.split(node_comm.rank(), world.rank());
  // Uniform nodes (every node holds node_comm.size() ranks): the ranks per node, else 0
  long node_size[2] = {node_comm.size(), -node_comm.size()};
  world.all_reduce_in_place_n(node_size, 2, mpi3::max<>{});
  const long ranks_per_node = (node_size[0] == -node_size[1] && world.size() % node_size[0] == 0) ? node_size[0] : 0;
  setenv("COQUI_WORLD_RANKS_PER_NODE", std::to_string(ranks_per_node).c_str(), 1);
#if defined(ENABLE_NCCL)
  mpi3::nccl::communicator dev_comm(world);
  return mpi_context_t<communicator,shared_communicator,mpi3::nccl::communicator>(std::move(world),std::move(node_comm),std::move(internode_comm),std::move(dev_comm));
#else
  return mpi_context_t<communicator,shared_communicator>(std::move(world),std::move(node_comm),std::move(internode_comm));
#endif
};

mpi_context_t<mpi3::communicator> make_mpi_context(mpi3::communicator& comm) {
  using mpi3::communicator;
  using mpi3::shared_communicator;
  utils::check(boost::mpi3::initialized(), "Uninitialized MPI3.");
  mpi3::communicator comm_copy(comm); 
  auto node_comm = comm.split_shared();
  auto internode_comm = comm.split(node_comm.rank(), comm.rank());
#if defined(ENABLE_NCCL)
  mpi3::nccl::communicator dev_comm(comm);
  return mpi_context_t<communicator,shared_communicator,mpi3::nccl::communicator>(std::move(comm_copy),std::move(node_comm),std::move(internode_comm),std::move(dev_comm));
#else
  return mpi_context_t<communicator,shared_communicator>(std::move(comm_copy),std::move(node_comm),std::move(internode_comm));
#endif
};

}
