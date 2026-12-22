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

#include "catch2/catch.hpp"

#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"

#include "configuration.hpp"
#include "IO/AppAbort.hpp"
#include "IO/app_loggers.h"
#include "utilities/proc_grid_partition.hpp"

#include "nda/nda.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/shared_array/nda.hpp"
#include "utilities/test_common.hpp"

#include <chrono>
#include <cstring>
#include <memory>
#include <filesystem>
#include <sys/mman.h>
#include <thread>
#include <vector>
#include <string>
#include <unistd.h>

namespace bdft_tests
{

namespace mpi3 = boost::mpi3;
using namespace math::shm;
using namespace math::nda;
template <int Rank> using shape_t = std::array<long, Rank>;

TEST_CASE("distributed_shared_nda", "[math]") {
  auto world = mpi3::environment::get_world_instance();
  auto node_comm = world.split_shared();
  // Setup internode communicator
  int node_size = node_comm.size();
  int color = world.rank()%node_size;
  int key   = world.rank()/node_size;
  auto internode_comm = world.split(color, key);

  using Array_view_base_t = nda::array_view<ComplexType, 3>;

  int n_nodes = internode_comm.size();
  int node_rank = internode_comm.rank();
  shape_t<3> grid = {n_nodes, 1, 1};
  shape_t<3> gshape = {39, 2, 2};

  auto array = make_distributed_shared_array<Array_view_base_t>(world, internode_comm, node_comm,
                                                                grid, gshape);
  app_log(2, "Global shape = ({}, {}, {})", array.global_shape()[0], array.global_shape()[1], array.global_shape()[2]);
  world.barrier();
  std::cout << "At node " << node_rank << ", local shape = (" << array.local_shape()[0] <<
  ", " << array.local_shape()[1] << ", " << array.local_shape()[2] << ")" << std::endl;
  std::cout << "At node " << node_rank << ", local origin = (" << array.origin()[0] <<
  ", " << array.origin()[1] << ", " << array.origin()[2] << ")" << std::endl;

  int rank = array.node_comm()->rank();
  int group_size = array.node_comm()->size();
  auto array_loc = array.local();
  nda::matrix<ComplexType> eye(2, 2);
  eye() = 2.0;
  int t_offset = array.origin()[0];
  for (int it = rank; it < array.local_shape()[0]; it += group_size) {
    int t = it + t_offset;
    nda::matrix_view<ComplexType> array_t = array_loc(t, nda::range::all, nda::range::all);
    array_t += 2.0;
  }
  array.node_sync();
}

/**
 * gather_to_shm replicates a distributed array into one shared-memory copy per node,
 * by an allgather of the tiles over the internode communicators for nodes of equal size, else by an internode reduction of
 * disjoint blocks (shared_array::all_reduce_parallel), which is split across the ranks of a node. The interesting behaviour
 * only appears with more than one node.
 *
 * A single test machine is one node, so carve it into synthetic "nodes" by splitting
 * the shared communicator — shared memory still works within each subset. The ragged
 * section is the important one: chunking by the *local* node size would leave the
 * chunks above the smallest node's rank count unreduced, silently losing data.
 */
TEST_CASE("gather_to_shm_synthetic_nodes", "[math]") {
  auto world = mpi3::environment::get_world_instance();
  auto phys_node = world.split_shared();
  if (phys_node.size() != world.size()) return;  // needs all ranks on one machine
  if (world.size() < 4) return;

  using Array_t = nda::array<ComplexType, 3>;
  using Array_view_t = nda::array_view<ComplexType, 3>;
  shape_t<3> gshape = {17, 3, 5};   // deliberately not divisible by the rank count

  // Reference: element (i,j,k) carries a unique value, so a dropped or double-counted
  // block cannot cancel out.
  Array_t ref(gshape);
  for (long i = 0; i < gshape[0]; ++i)
    for (long j = 0; j < gshape[1]; ++j)
      for (long k = 0; k < gshape[2]; ++k)
        ref(i, j, k) = ComplexType(1.0 + i * 100 + j * 10 + k, 0.5 - i);

  auto run = [&](int nfake, int split_at, const std::string& tag) {
    // split_at < 0 => even split into nfake groups; otherwise two ragged groups
    int color = (split_at < 0) ? (world.rank() * nfake) / world.size()
                               : ((world.rank() < split_at) ? 0 : 1);
    auto fake_node = phys_node.split(color, world.rank());
    auto fake_internode = world.split(fake_node.rank(), world.rank());

    auto dA = make_distributed_array<Array_t>(world, {world.size(), 1, 1}, gshape);
    auto i_rng = dA.local_range(0);
    if (i_rng.size() > 0)
      dA.local() = ref(i_rng, nda::range::all, nda::range::all);

    auto sA = shared_array<Array_view_t>(std::addressof(world),
                                         std::addressof(fake_internode),
                                         std::addressof(fake_node), gshape);
    utils::TimerManager timer;
    for (auto c : {"GATHER_SHM_ZERO", "GATHER_SHM_ASSIGN", "GATHER_SHM_SKEW", "GATHER_SHM_INTERNODE", "GATHER_SHM_BARRIER"}) timer.add(c);
    gather_to_shm(dA, sA, &timer);
    // The tiles are allgathered (no set_zero) if the fake nodes have equal sizes and there is more than one
    long nsz[2] = {long(fake_node.size()), -long(fake_node.size())};
    world.all_reduce_in_place_n(nsz, 2, boost::mpi3::min<>{});
    const bool equal_nodes = nsz[0] == -nsz[1] and world.size() > nsz[0];
    REQUIRE(timer.number_of_calls("GATHER_SHM_ZERO") == (equal_nodes ? 0 : 1));

    // The allgather alone, with a window that fits one row (15 elements) of every peer but gives 2 rows per step: the tiles of
    // 2-3 rows (17 rows over the ranks) take 1-2 steps, the last one short
    if (equal_nodes) {
      auto sA2 = shared_array<Array_view_t>(std::addressof(world), std::addressof(fake_internode), std::addressof(fake_node), gshape);
      std::vector<nda::range> rng_v = {dA.local_range(0), dA.local_range(1), dA.local_range(2)};
      auto sA2_loc = sA2.local();
      if (dA.local().size() > 0) sA2_loc(rng_v[0], rng_v[1], rng_v[2]) = dA.local();
      sA2.node_sync();
      detail::allgather_tiles_over_nodes(sA2, rng_v, 15 * long(fake_internode.size()) * 2);   // 2 rows per step
      sA2.node_sync();
      double e2 = 0.0;
      if (fake_node.root()) {
        Array_t diff2(sA2.local() - ref);
        e2 = nda::frobenius_norm(nda::reshape(diff2, std::array<long, 2>{gshape[0], gshape[1] * gshape[2]}));
      }
      e2 = world.all_reduce_value(e2, boost::mpi3::max<>{});
      REQUIRE(e2 < 1e-14);
    }

    double err = 0.0;
    if (fake_node.root()) {
      // frobenius_norm is rank-2 only; flatten the trailing axes of the difference.
      Array_t diff(sA.local() - ref);
      err = nda::frobenius_norm(
          nda::reshape(diff, std::array<long, 2>{gshape[0], gshape[1] * gshape[2]}));
    }
    err = world.all_reduce_value(err, boost::mpi3::max<>{});
    app_log(2, "gather_to_shm [{}]: nodes = {}, ranks/node = {}, max err = {:.3e}",
            tag, fake_internode.size(), fake_node.size(), err);
    REQUIRE(err < 1e-14);
  };

  run(2, -1, "even, 2 nodes");
  if (world.size() >= 8) run(4, -1, "even, 4 nodes");
  // Ragged: group 0 gets one more rank than group 1, so the smallest node bounds nchunks.
  run(2, world.size() / 2 + 1, "ragged");
  run(2, world.size() - 1, "ragged, 1-rank node");
}

/**
 * internode_sum_in_place vs the sum in group rank order of the gathered inputs, on synthetic nodes of 1 to 5 groups
 * (even and ragged: the inter group of a node rank missing on a smaller node has fewer members).
 * The result equals the reference bit for bit (the addition order is part of the contract), so a reversed order
 * differs for 3 or more nodes; all members of a group hold the same bits.
 */
TEST_CASE("internode_sum_in_place_synthetic_nodes", "[math]") {
  auto world = mpi3::environment::get_world_instance();
  auto phys_node = world.split_shared();
  if (phys_node.size() != world.size()) return;  // needs all ranks on one machine

  struct case_t { long n, window; };
  // n < group size, n = 0, a window that does not divide n, n spanning several windows, and the default window
  std::vector<case_t> cases = {{0, 5}, {1, 5}, {2, 5}, {7, 5}, {1000, 5}, {1003, 64}, {5000, 1L << 21}};
  for (int nnodes = 1; nnodes <= std::min<int>(5, world.size()); ++nnodes) {
    auto fake_node = phys_node.split((world.rank() * nnodes) / world.size(), world.rank());
    auto inter = world.split(fake_node.rank(), world.rank());
    const long p = inter.size();
    for (auto const& cs : cases) {
      std::vector<ComplexType> x(cs.n), ref;
      for (long e = 0; e < cs.n; ++e)
        x[e] = ComplexType(std::sin(0.37 * e + 1.1 * world.rank()), std::cos(0.91 * e - 0.7 * world.rank()));
      // Reference: gather the inputs of the group and add them in group rank order, ((x_0 + x_1) + x_2) + ...
      std::vector<ComplexType> all(p * cs.n);
      inter.all_gather_n(x.data(), cs.n, all.data());
      ref.assign(all.begin(), all.begin() + cs.n);
      for (long j = 1; j < p; ++j)
        for (long e = 0; e < cs.n; ++e) ref[e] += all[j * cs.n + e];
      internode_sum_in_place(inter, x.data(), cs.n, cs.window);
      double err = 0.0;
      for (long e = 0; e < cs.n; ++e) err += std::norm(x[e] - ref[e]);
      // Every member of the group holds the bits of group rank 0
      std::vector<ComplexType> first = x;
      inter.broadcast_n(first.data(), cs.n, 0);
      bool same = std::equal(x.begin(), x.end(), first.begin());
      app_log(2, "internode_sum_in_place: {} nodes, group of {}, n = {}, window = {}: |x - ref| = {:.2e}, same bits = {}",
              nnodes, p, cs.n, cs.window, err, same);
      REQUIRE(same);
      REQUIRE(err == 0.0);
    }
  }
}

/**
 * gather_to_shm(dA, sA, nullptr, transpose_last_two = true) vs the plain gather followed by a host transpose of
 * the last two axes: bitwise equal, for window and striped targets, on the processor grids of the reader's dXa {1, nkpool, nx, ny} and on ragged fake nodes.
 */
TEST_CASE("gather_to_shm_transpose_last_two", "[math]") {
  auto world = mpi3::environment::get_world_instance();
  auto phys_node = world.split_shared();
  if (phys_node.size() != world.size() or world.size() < 4) {
    WARN("gather_to_shm_transpose_last_two not run: needs >= 4 ranks on one machine");
    return;
  }

  using Array_t = nda::array<ComplexType, 4>;
  using Array_view_t = nda::array_view<ComplexType, 4>;
  // (s, k, a, u), not divisible by the rank count; a != u so that a tile with the last two axes not swapped has the wrong extent
  shape_t<4> gshape = {2, 5, 7, 6};
  shape_t<4> tshape = {2, 5, 6, 7};   // (s, k, u, a)

  Array_t ref(gshape);
  for (long s = 0; s < gshape[0]; ++s)
    for (long k = 0; k < gshape[1]; ++k)
      for (long a = 0; a < gshape[2]; ++a)
        for (long u = 0; u < gshape[3]; ++u)
          ref(s, k, a, u) = ComplexType(1.0 + s + 10 * k + 100 * a + 1000 * u, 0.25 - a * u);

  auto run = [&](int nfake, int split_at, shape_t<4> grid, bool striped, const std::string& tag) {
    int color = (split_at < 0) ? (world.rank() * nfake) / world.size()
                               : ((world.rank() < split_at) ? 0 : 1);
    auto fake_node = phys_node.split(color, world.rank());
    auto fake_internode = world.split(fake_node.rank(), world.rank());

    auto dA = make_distributed_array<Array_t>(world, grid, gshape);
    if (dA.local().size() > 0)
      dA.local() = ref(dA.local_range(0), dA.local_range(1), dA.local_range(2), dA.local_range(3));

    // Reference: plain gather, then transpose on the node root
    auto sA = shared_array<Array_view_t>(std::addressof(world), std::addressof(fake_internode),
                                         std::addressof(fake_node), gshape);
    gather_to_shm(dA, sA);
    // Transposing gather into a window or a striped array
    auto sT = shared_array<Array_view_t>(std::addressof(world), std::addressof(fake_internode),
                                         std::addressof(fake_node), tshape, /*zero_init=*/false, striped);
    utils::TimerManager timer;
    for (auto c : {"GATHER_SHM_ZERO", "GATHER_SHM_ASSIGN", "GATHER_SHM_SKEW", "GATHER_SHM_INTERNODE", "GATHER_SHM_BARRIER"}) timer.add(c);
    gather_to_shm(dA, sT, &timer, /*transpose_last_two=*/true);
    // The tiles are allgathered (no set_zero) if the fake nodes have equal sizes and there is more than one
    long nsz[2] = {long(fake_node.size()), -long(fake_node.size())};
    world.all_reduce_in_place_n(nsz, 2, boost::mpi3::min<>{});
    REQUIRE(timer.number_of_calls("GATHER_SHM_ZERO") == ((nsz[0] == -nsz[1] and world.size() > nsz[0]) ? 0 : 1));
    double err = 0.0, err_ref = 0.0;
    if (fake_node.root()) {
      auto A = sA.local();
      auto T = sT.local();
      for (long s = 0; s < gshape[0]; ++s)
        for (long k = 0; k < gshape[1]; ++k)
          for (long a = 0; a < gshape[2]; ++a)
            for (long u = 0; u < gshape[3]; ++u) {
              err += (T(s, k, u, a) != A(s, k, a, u)) ? 1.0 : 0.0;
              err_ref += (A(s, k, a, u) != ref(s, k, a, u)) ? 1.0 : 0.0;
            }
    }
    err = world.all_reduce_value(err, std::plus<>{});
    err_ref = world.all_reduce_value(err_ref, std::plus<>{});
    app_log(2, "gather_to_shm transpose_last_two [{}]: mismatches = {}, plain gather mismatches = {}", tag, err, err_ref);
    REQUIRE(err_ref == 0.0);
    REQUIRE(err == 0.0);
  };

  long np = world.size();
  for (bool striped : {false, true}) {
    std::string st = striped ? "striped" : "window";
    run(1, -1, {1, 1, np, 1}, striped, st + ", a over ranks, 1 node");
    run(2, -1, {1, 1, 1, np}, striped, st + ", u over ranks, 2 nodes");
    run(2, -1, {1, np, 1, 1}, striped, st + ", k over ranks, 2 nodes");
    if (np % 2 == 0)
      run(2, np / 2 + 1, {1, 1, 2, np / 2}, striped, st + ", (2, np/2) grid, ragged");
  }
}

/**
 * reduce_scatter_add writes each node rank's stripe of the node sum into the window;
 * all_reduce_parallel then sums the nodes. Same synthetic-node carving as above.
 * Integer-valued data, so every comparison is exact.
 */
TEST_CASE("reduce_scatter_add_synthetic_nodes", "[math]") {
  auto world = mpi3::environment::get_world_instance();
  auto phys_node = world.split_shared();
  if (phys_node.size() != world.size() or world.size() < 4) {
    WARN("reduce_scatter_add_synthetic_nodes not run: needs >= 4 ranks, all on one "
         "machine (got " << world.size() << " ranks, " << phys_node.size() << " on this one)");
    return;
  }

  auto run = [&](int nfake, int split_at, const std::string& tag) {
    int color = (split_at < 0) ? (world.rank() * nfake) / world.size()
                               : ((world.rank() < split_at) ? 0 : 1);
    auto fake_node = phys_node.split(color, world.rank());
    auto fake_internode = world.split(fake_node.rank(), world.rank());

    // Per-rank partial of call `c`: distinct in (call, rank, index), exact in double.
    auto part = [](int c, int r, long i) {
      return ComplexType(double(r + 1 + 3 * i + 1000 * c), double((i % 7) - r - 5 * c));
    };

    struct case_t { long W, offset, n, chunk; };
    std::vector<case_t> cases = {
        {1300, 0, 1234, 1L << 22},   // n not divisible by any comm size here
        {12, 5, 3, 1L << 22},        // n < comm size: some stripes are empty
        {1100, 7, 1000, 64},         // several chunks, n % chunk != 0
        {10, 4, 0, 1L << 22},        // empty range
    };
    const ComplexType scl0(2.0, -1.0), scl1(-3.0, 0.0);

    for (auto const& cs : cases) {
      auto sA = shared_array<nda::array_view<ComplexType, 1>>(
          std::addressof(world), std::addressof(fake_internode), std::addressof(fake_node),
          {cs.W});
      // Two accumulating calls, then one internode reduction.
      for (int c = 0; c < 2; ++c) {
        std::vector<ComplexType> buf(cs.n);
        for (long i = 0; i < cs.n; ++i) buf[i] = part(c, world.rank(), i);
        reduce_scatter_add(sA, fake_node, buf.data(), cs.offset, cs.n, (c == 0 ? scl0 : scl1), cs.chunk);
      }
      sA.all_reduce_parallel();

      // Closed form: element offset+i = Σ_c scl_c Σ_r part(c, r, i) over every world
      // rank r (the nodes' sums add up in all_reduce_parallel); zero elsewhere.
      long nbad = 0;
      auto A = sA.local();
      for (long j = 0; j < cs.W; ++j) {
        ComplexType ref(0.0);
        long i = j - cs.offset;
        if (i >= 0 and i < cs.n) {
          for (int c = 0; c < 2; ++c) {
            ComplexType s(0.0);
            for (int r = 0; r < world.size(); ++r) s += part(c, r, i);
            ref += (c == 0 ? scl0 : scl1) * s;
          }
        }
        if (A(j) != ref) ++nbad;
      }
      nbad = world.all_reduce_value(nbad, std::plus<>{});
      app_log(2, "reduce_scatter_add [{}]: nodes = {}, W = {}, offset = {}, n = {}, "
              "chunk = {}, mismatches = {}", tag, fake_internode.size(), cs.W, cs.offset,
              cs.n, cs.chunk, nbad);
      REQUIRE(nbad == 0);
    }

    // double-valued window
    {
      long W = 1301, n = 1297;
      auto sD = shared_array<nda::array_view<double, 1>>(
          std::addressof(world), std::addressof(fake_internode), std::addressof(fake_node), {W});
      std::vector<double> buf(n);
      for (long i = 0; i < n; ++i) buf[i] = double(world.rank() + 2 * i);
      reduce_scatter_add(sD, buf.data(), 4, n, 3.0, 100);
      sD.all_reduce_parallel();
      long nbad = 0;
      auto D = sD.local();
      long np = world.size();
      for (long j = 0; j < W; ++j) {
        long i = j - 4;
        double ref = (i >= 0 and i < n) ? 3.0 * double(np * (np - 1) / 2 + np * 2 * i) : 0.0;
        if (D(j) != ref) ++nbad;
      }
      nbad = world.all_reduce_value(nbad, std::plus<>{});
      REQUIRE(nbad == 0);
    }

    // Two pools, each reduce-scattering over its own node split into its own range,
    // as the τ pools of lr_gw do: a pool's node partials meet in all_reduce_parallel.
    {
      int pool = world.rank() % 2;
      auto pool_node = fake_node.split(pool, fake_node.rank());
      long n = 1009, W = 2 * n + 3;
      auto sP = shared_array<nda::array_view<ComplexType, 1>>(
          std::addressof(world), std::addressof(fake_internode), std::addressof(fake_node), {W});
      std::vector<ComplexType> buf(n);
      for (long i = 0; i < n; ++i) buf[i] = part(pool, world.rank(), i);
      reduce_scatter_add(sP, pool_node, buf.data(), 1 + pool * n, n, scl0, 64);
      sP.all_reduce_parallel();
      long nbad = 0;
      auto P = sP.local();
      for (long j = 0; j < W; ++j) {
        ComplexType ref(0.0);
        long p = (j - 1) / n, i = (j - 1) % n;
        if (j >= 1 and p < 2) {
          for (int r = p; r < world.size(); r += 2) ref += part(int(p), r, i);
          ref *= scl0;
        }
        if (P(j) != ref) ++nbad;
      }
      nbad = world.all_reduce_value(nbad, std::plus<>{});
      app_log(2, "reduce_scatter_add pools [{}]: mismatches = {}", tag, nbad);
      REQUIRE(nbad == 0);
    }
  };

  run(2, -1, "even, 2 nodes");
  if (world.size() >= 8) run(4, -1, "even, 4 nodes");
  run(2, world.size() / 2 + 1, "ragged");
  run(2, world.size() - 1, "ragged, 1-rank node");
  run(world.size(), -1, "1 rank per node");
}

// Striped /dev/shm array (shared_array striped=true): every rank writes rank-tagged values into its own
// element slice (element-granular, so slice boundaries fall inside the page-granular stripes), and after
// node_sync every rank compares every element with the value its owner wrote. Also checks that no file of
// the array is left in /dev/shm after construction and that a copy keeps the data.
TEST_CASE("striped_shared_array", "[math]") {
  auto world = mpi3::environment::get_world_instance();
  auto node_comm = world.split_shared();
  if (node_comm.size() < 4) {
    WARN("striped_shared_array not run: needs >= 4 ranks on one node (got " << node_comm.size() << ")");
    return;
  }
  // Only files of this node's root process count, so a concurrent CoQuí job on the node cannot disturb the test
  long root_pid = long(getpid());
  node_comm.broadcast_n(&root_pid, 1, 0);
  const std::string prefix = "coqui_stripe_" + std::to_string(root_pid) + "_";
  auto count_stripe_files = [&] {
    long n = 0;
    for (auto const& e : std::filesystem::directory_iterator("/dev/shm"))
      if (e.path().filename().string().rfind(prefix, 0) == 0) ++n;
    return n;
  };
  auto value = [](int owner, long i) { return ComplexType(double(owner + 1) + 1000.0 * i, -double(i % 13)); };

  // 100003 * 7 * 3 elements of 16 B (stripes of a few MB, prime extents)
  const long n0 = 100003, n1 = 7, n2 = 3, size = n0 * n1 * n2;
  using array_t = shared_array<nda::array_view<ComplexType, 3>>;
  array_t A(std::addressof(node_comm), {n0, n1, n2}, false, true);
  node_comm.barrier();
  REQUIRE(count_stripe_files() == 0);

  const int np = node_comm.size();
  auto check_all = [&](array_t& X) {
    long nbad = 0;
    auto flat = ::nda::reshape(X.local(), std::array<long, 1>{size});
    for (int r = 0; r < np; ++r) {
      auto [b, e] = itertools::chunk_range(0, size, np, r);
      for (long i = b; i < e; ++i) if (flat(i) != value(r, i)) ++nbad;
    }
    return nbad;
  };
  {
    auto [b, e] = itertools::chunk_range(0, size, np, node_comm.rank());
    auto flat = ::nda::reshape(A.local(), std::array<long, 1>{size});
    for (long i = b; i < e; ++i) flat(i) = value(node_comm.rank(), i);
  }
  A.node_sync();
  REQUIRE(check_all(A) == 0);

  array_t B(A);
  node_comm.barrier();
  REQUIRE(count_stripe_files() == 0);
  REQUIRE(check_all(B) == 0);

  // Move assignment releases the old storage of the target (collectively) and keeps the data of the source
  array_t C(std::addressof(node_comm), {n0, n1, n2}, false, true);
  C = std::move(B);
  node_comm.barrier();
  REQUIRE(check_all(C) == 0);
  // Copy assignment releases the old storage and reallocates
  C = A;
  node_comm.barrier();
  REQUIRE(check_all(C) == 0);
  REQUIRE(count_stripe_files() == 0);
}

// Release of a striped range (striped_shm_t destructor): (a) the pages of every stripe are freed by the
// Release of a striped range (striped_shm_t destructor). A second mapping of every stripe (mremap with old
// size 0) keeps the pages alive after the release unmaps the range, so mincore on it shows what was punched.
//  - One-rank node: the release punches the only stripe.
//  - >= 2 ranks: (a) every stripe is punched, none left resident;
//    (b) no stripe is punched before the barrier: rank 1 enters the release 1 s after the others and must
//        still read every rank's data intact.
TEST_CASE("striped_shm_release", "[math]") {
  auto world = mpi3::environment::get_world_instance();

  // A node with one rank: the release barrier is trivial and the rank punches the only stripe
  {
    auto self = world.split(world.rank());
    auto self_node = self.split_shared();
    REQUIRE(self_node.size() == 1);
    const size_t page = size_t(sysconf(_SC_PAGESIZE));
    const size_t nbytes = 17 * page + 5;
    auto mem = std::make_unique<striped_shm_t>(self_node, nbytes);
    std::memset(mem->data(), 1, nbytes);
    const size_t len = 18 * page;
    void* d = ::mremap(mem->data(), 0, len, MREMAP_MAYMOVE);
    REQUIRE(d != MAP_FAILED);
    std::vector<unsigned char> vec(18);
    REQUIRE(::mincore(d, len, vec.data()) == 0);
    for (auto v : vec) REQUIRE((v & 1) == 1);
    mem.reset();
    REQUIRE(::mincore(d, len, vec.data()) == 0);
    for (auto v : vec) REQUIRE((v & 1) == 0);
    ::munmap(d, len);
  }

  auto node_comm = world.split_shared();
  if (node_comm.size() < 4) {
    WARN("striped_shm_release not run: needs >= 4 ranks on one node (got " << node_comm.size() << ")");
    return;
  }
  const int np = node_comm.size(), rank = node_comm.rank();
  const size_t page = size_t(sysconf(_SC_PAGESIZE));
  const size_t nbytes = 5 * np * page * 7 + 123;  // last stripe short, not page aligned
  auto mem = std::make_unique<striped_shm_t>(node_comm, nbytes);
  const size_t stripe = mem->stripe_bytes();
  const size_t nstripes = (nbytes + stripe - 1) / stripe;
  char* base = static_cast<char*>(mem->data());
  auto fill = [&](int owner) { return char(1 + owner); };
  {
    size_t b = std::min(nbytes, size_t(rank) * stripe), e = std::min(nbytes, b + stripe);
    std::memset(base + b, fill(rank), e - b);
  }
  node_comm.barrier();

  // A second mapping of every stripe (mremap with old size 0 duplicates a shared mapping) keeps the pages
  // alive after the release unmaps the range: mincore on the duplicate then shows whether they were punched.
  auto resident_pages = [&](char* a, size_t len) {
    std::vector<unsigned char> vec(len / page);
    REQUIRE(::mincore(a, len, vec.data()) == 0);
    size_t n = 0;
    for (auto v : vec) n += (v & 1);
    return n;
  };
  std::vector<char*> dup;
  std::vector<size_t> dup_len;
  for (size_t i = 0; i < nstripes; ++i) {
    size_t len = (std::min(stripe, nbytes - i * stripe) + page - 1) / page * page;
    void* d = ::mremap(base + i * stripe, 0, len, MREMAP_MAYMOVE);
    REQUIRE(d != MAP_FAILED);
    dup.push_back(static_cast<char*>(d));
    dup_len.push_back(len);
    REQUIRE(resident_pages(dup.back(), len) == len / page);  // all pages present before the release
  }

  node_comm.barrier();  // every rank has checked its duplicates before any rank releases

  // rank 1 releases late and reads everything while the others wait in the release barrier
  long nbad = 0;
  if (rank == 1) {
    std::this_thread::sleep_for(std::chrono::seconds(1));
    for (size_t i = 0; i < nbytes; ++i)
      if (base[i] != fill(int(i / stripe))) ++nbad;
  }
  mem.reset();
  node_comm.barrier();
  REQUIRE(nbad == 0);

  // every stripe has been punched, by the rank that owns it or another one
  for (size_t i = 0; i < nstripes; ++i) {
    REQUIRE(resident_pages(dup[i], dup_len[i]) == 0);
    ::munmap(dup[i], dup_len[i]);
  }
}

// Pre-faulting of a striped range (striped_shm_t constructor, madvise MADV_POPULATE_WRITE, kernel >= 5.14): right after
// construction, before any write, every page of the range is in the page cache (mincore on the shared mapping) and reads
// zero. Any node size, last stripe short and not page aligned.
TEST_CASE("striped_shm_prefault", "[math]") {
  auto world = mpi3::environment::get_world_instance();
  auto node_comm = world.split_shared();
  const int np = node_comm.size();
  const size_t page = size_t(sysconf(_SC_PAGESIZE));
  const size_t nbytes = 5 * np * page * 7 + 123;
  striped_shm_t mem(node_comm, nbytes);
  char* base = static_cast<char*>(mem.data());
  node_comm.barrier();   // every rank has populated its stripe
  const size_t npages = (nbytes + page - 1) / page;
  std::vector<unsigned char> vec(npages);
  REQUIRE(::mincore(base, npages * page, vec.data()) == 0);
  for (auto v : vec) REQUIRE((v & 1) == 1);
  long nonzero = 0;
  for (size_t i = 0; i < nbytes; ++i) nonzero += (base[i] != 0);
  REQUIRE(nonzero == 0);
}

// make_shared_array(ctxt, shape, striped): the flag selects the storage (no MPI window if striped), and the array keeps
// the values every rank wrote into its element slice once node_sync has run (the call that replaces win().fence()).
TEST_CASE("make_shared_array_striped_flag", "[math]") {
  auto& mpi = utils::make_unit_test_mpi_context();
  for (bool striped : {false, true}) {
    auto A = make_shared_array<nda::array_view<ComplexType, 2>>(*mpi, {1013, 7}, striped);
    REQUIRE(A.is_striped() == striped);
    const long size = A.size(), np = mpi->node_comm.size();
    auto flat = ::nda::reshape(A.local(), std::array<long, 1>{size});
    auto [b, e] = itertools::chunk_range(0, size, np, mpi->node_comm.rank());
    for (long i = b; i < e; ++i) flat(i) = ComplexType(double(i), -double(mpi->node_comm.rank()));
    A.node_sync();
    long nbad = 0;
    for (int r = 0; r < np; ++r) {
      auto [rb, re] = itertools::chunk_range(0, size, np, r);
      for (long i = rb; i < re; ++i) if (flat(i) != ComplexType(double(i), -double(r))) ++nbad;
    }
    REQUIRE(nbad == 0);
  }
}

} // bdft_tests
