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

#include <optional>
#include <vector>

#include "catch2/catch.hpp"

#include "configuration.hpp"
#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"
#include "mpi3/shared_communicator.hpp"

#include "nda/nda.hpp"
#include "nda/h5.hpp"
#include "h5/h5.hpp"

#include "IO/app_loggers.h"
#include "utilities/mpi_context.h"
#include "utilities/element_partition.hpp"
#include "utilities/h5_flat_slice.hpp"
#include "numerics/shared_array/nda.hpp"
#include "numerics/imag_axes_ft/IAFT.hpp"
#include "numerics/iter_scf/iter_scf_utils.hpp"
#include "numerics/iter_scf/commutator_residual.hpp"

/**
 * The mixing slices the flattened (F, Sigma) arrays over the *global*
 * comm, so a node holds valid data only for its own contiguous element run and the
 * node-shared windows have to be completed by an allgatherv over the internode communicators (every node rank for nodes of equal
 * size, the node root for unequal nodes).
 * Neither half of that can be exercised on one node.
 *
 * A test machine is one node, so carve it into synthetic "nodes" exactly as
 * gather_to_shm_synthetic_nodes does (shared memory still works within each
 * subset). The ragged splits are the interesting ones: the part_map node-offset
 * scan is what handles nodes of different sizes, and a wrong scan shows up as a
 * node writing (or reading back) the wrong element run. The interleaved layout (nodes whose global ranks alternate) checks the
 * peer order of part_map::peer_first / peer_count, which differs from the node order for node ranks > 0.
 */
namespace bdft_tests {

namespace mpi3 = boost::mpi3;
using Array_view_1D_t = nda::array_view<ComplexType, 1>;
using Array_view_4D_t = nda::array_view<ComplexType, 4>;
using Array_view_5D_t = nda::array_view<ComplexType, 5>;
template<int N> using shape_t = std::array<long, N>;

namespace {

// Deterministic, element-unique values, so a misplaced element cannot cancel.
ComplexType val(long flat, long iter, double phase) {
  return ComplexType(1.0 + 0.5 * double(flat) + 3.0 * double(iter),
                     phase - 0.25 * double(flat));
}

template<typename SArr>
void fill_flat(SArr& sA, long iter, double phase) {
  auto loc = sA.local();
  const long n = loc.size();
  auto flat = nda::reshape(loc, shape_t<1>{n});
  sA.win().fence();
  if (sA.node_comm()->root())
    for (long i = 0; i < n; ++i) flat(i) = val(i, iter, phase);
  sA.win().fence();
}

// Calls f(ctx, tag) for the node layouts: even 2 / 4 nodes, ragged, a 1-rank node,
// one node. A test machine is one node, so each is carved out of it as fake nodes;
// returns false (after a WARN) when the ranks span machines or are fewer than 4,
// where nothing can be checked.
template<typename F>
bool for_each_synthetic_layout(std::string const& test, F&& f) {
  auto world = mpi3::environment::get_world_instance();
  auto phys_node = world.split_shared();
  // The fake-node split needs every rank on one machine, and at least 4 of them
  // for an even and a ragged layout to differ. CTEST_NPROC defaults to 1, so say
  // out loud when nothing was checked -- a silent return reads as a pass.
  if (phys_node.size() != world.size()) {
    WARN(test << " skipped: ranks span " << world.size() / phys_node.size()
              << " machines; needs one");
    return false;
  }
  if (world.size() < 4) {
    WARN(test << " skipped: " << world.size() << " rank(s), needs >= 4 (build with -DCTEST_NPROC=8)");
    return false;
  }
  // split_at < 0: nfake even nodes of consecutive ranks. interleaved: the nodes {rank % 4 in (0, 3)} and {rank % 4 in (1, 2)}; the
  // internode communicator of node rank 1 (global ranks 2, 3, ...) orders the two nodes the other way round than that of node rank 0
  auto run = [&](int nfake, int split_at, const std::string& tag, bool interleaved = false) {
    const int color = interleaved ? int(world.rank() % 4 == 0 or world.rank() % 4 == 3 ? 0 : 1)
                    : (split_at < 0) ? int((world.rank() * nfake) / world.size())
                                     : ((world.rank() < split_at) ? 0 : 1);
    auto fake_node = phys_node.split(color, world.rank());
    auto fake_internode = world.split(fake_node.rank(), world.rank());
    auto comm_copy = world;
    utils::mpi_context_t<mpi3::communicator> ctx(
        std::move(comm_copy), std::move(fake_node), std::move(fake_internode));
    f(ctx, tag);
  };
  run(2, -1, "even, 2 nodes");
  if (world.size() >= 8) run(4, -1, "even, 4 nodes");
  run(2, world.size() / 2 + 1, "ragged");
  run(2, world.size() - 1, "ragged, 1-rank node");
  run(2, -1, "interleaved nodes", true);
  run(1, -1, "single node");
  return true;
}

template<typename Ctx, typename Shape>
auto make_shared(Ctx& ctx, Shape const& shape) {
  constexpr int R = std::tuple_size_v<Shape>;
  return math::shm::shared_array<nda::array_view<ComplexType, R>>(
      std::addressof(ctx.comm), std::addressof(ctx.internode_comm),
      std::addressof(ctx.node_comm), shape);
}

} // namespace

// iter_scf::mixing_state: the damping steps against out = mixing*new + (1-mixing)*prev
// bit for bit (every layout), the extrapolation steps against agreement of every rank on
// the completed window (zero spread), with a DIIS of 3 entries and 2 warmup steps.
TEST_CASE("mixing_state_synthetic_nodes", "[methods_scf]") {
  const shape_t<4> Fshape = {1, 3, 5, 5};      // |F|     = 75
  const shape_t<5> Sshape = {7, 1, 3, 5, 5};   // |Sigma| = 525
  const double mixing = 0.4;

  for_each_synthetic_layout("mixing_state_synthetic_nodes", [&](auto& ctx, std::string const& tag) {
    auto sF = make_shared(ctx, Fshape);
    auto sS = make_shared(ctx, Sshape);
    auto sC = make_shared(ctx, Sshape);
    const long nF = sF.local().size();
    const long nS = sS.local().size();

    auto complete_and_check_spread = [&](long iter) {
      // (a) Every rank on every node must see exactly the same completed array.
      auto max_spread = [&](auto& sA, long n) {
        nda::array<ComplexType, 1> ref(n);
        auto flat = nda::reshape(sA.local(), shape_t<1>{n});
        for (long i = 0; i < n; ++i) ref(i) = flat(i);
        ctx.comm.broadcast_n(ref.data(), n, 0);
        double e = 0.0;
        for (long i = 0; i < n; ++i) e = std::max(e, std::abs(flat(i) - ref(i)));
        return ctx.comm.all_reduce_value(e, mpi3::max<>{});
      };
      const double spread_F = max_spread(sF, nF);
      const double spread_S = max_spread(sS, nS);
      app_log(2, "mixing_state [{}] iter {}: nodes = {}, cross-rank spread F {:.1e} / Sigma {:.1e}",
              tag, iter, ctx.internode_comm.size(), spread_F, spread_S);
      REQUIRE(spread_F == 0.0);
      REQUIRE(spread_S == 0.0);
    };

    // DIIS (max_subsp 3, warmup 2, min_subsp 2) with the previous accepted state of iteration 0.
    iter_scf::mixing_state mix;
    mix.init(ctx, Fshape, Sshape, mixing,
             iter_scf::diis_mixer::config{mixing, 3, 2, 2, 2});
    fill_flat(sF, 0, 0.0);
    fill_flat(sS, 0, 1.0);
    mix.layout.store_slice(mix.prev_vec, sF.local(), sS.local());
    mix.has_prev = true;

    // Previous accepted state, tracked independently for the damping check.
    nda::array<ComplexType, 1> prevF(nF), prevS(nS);
    for (long i = 0; i < nF; ++i) prevF(i) = val(i, 0, 0.0);
    for (long i = 0; i < nS; ++i) prevS(i) = val(i, 0, 1.0);

    for (long iter = 1; iter <= 5; ++iter) {
      fill_flat(sF, iter, 0.0);
      fill_flat(sS, iter, 1.0);
      fill_flat(sC, iter, 2.0);
      const bool warmup = (iter <= 2);

      std::optional<iter_scf::hist_vec> residual_vec;
      if (mix.needs_residual()) {
        residual_vec.emplace();
        residual_vec->S = mix.layout.S_view_slice(sC.local());
      }

      sF.win().fence();
      sS.win().fence();
      mix.step(ctx.comm, sF.local(), sS.local(), residual_vec ? &*residual_vec : nullptr);
      sF.win().fence();
      sS.win().fence();
      utils::complete_shared_slices(ctx, mix.layout.pmap(), sF, sS);
      complete_and_check_spread(iter);

      // (b) While damping, the arithmetic is elementwise and therefore
      // partition-independent: check it bit-for-bit.
      auto fF = nda::reshape(sF.local(), shape_t<1>{nF});
      auto fS = nda::reshape(sS.local(), shape_t<1>{nS});
      if (warmup) {
        double eF = 0.0, eS = 0.0;
        for (long i = 0; i < nF; ++i)
          eF = std::max(eF, std::abs(fF(i) - (mixing * val(i, iter, 0.0) + (1.0 - mixing) * prevF(i))));
        for (long i = 0; i < nS; ++i)
          eS = std::max(eS, std::abs(fS(i) - (mixing * val(i, iter, 1.0) + (1.0 - mixing) * prevS(i))));
        REQUIRE(ctx.comm.all_reduce_value(eF, mpi3::max<>{}) == 0.0);
        REQUIRE(ctx.comm.all_reduce_value(eS, mpi3::max<>{}) == 0.0);
      }
      // The accepted state is whatever the engine wrote back, damped or not.
      for (long i = 0; i < nF; ++i) prevF(i) = fF(i);
      for (long i = 0; i < nS; ++i) prevS(i) = fS(i);
    }

    // Damping alone (the Dyson-SCF damping) vs out = mixing*new + (1-mixing)*prev,
    // bit for bit, with prev from memory after iteration 0 was captured.
    iter_scf::mixing_state damp;
    damp.init(ctx, Fshape, Sshape, mixing, std::nullopt);
    fill_flat(sF, 0, 0.0);
    fill_flat(sS, 0, 1.0);
    damp.layout.store_slice(damp.prev_vec, sF.local(), sS.local());
    damp.has_prev = true;
    for (long i = 0; i < nF; ++i) prevF(i) = val(i, 0, 0.0);
    for (long i = 0; i < nS; ++i) prevS(i) = val(i, 0, 1.0);
    for (long iter = 1; iter <= 3; ++iter) {
      fill_flat(sF, iter, 0.0);
      fill_flat(sS, iter, 1.0);
      sF.win().fence();
      sS.win().fence();
      damp.step(ctx.comm, sF.local(), sS.local(), nullptr);
      sF.win().fence();
      sS.win().fence();
      utils::complete_shared_slices(ctx, damp.layout.pmap(), sF, sS);
      auto fF = nda::reshape(sF.local(), shape_t<1>{nF});
      auto fS = nda::reshape(sS.local(), shape_t<1>{nS});
      double eF = 0.0, eS = 0.0;
      for (long i = 0; i < nF; ++i) {
        prevF(i) = mixing * val(i, iter, 0.0) + (1.0 - mixing) * prevF(i);
        eF = std::max(eF, std::abs(fF(i) - prevF(i)));
      }
      for (long i = 0; i < nS; ++i) {
        prevS(i) = mixing * val(i, iter, 1.0) + (1.0 - mixing) * prevS(i);
        eS = std::max(eS, std::abs(fS(i) - prevS(i)));
      }
      app_log(2, "damping [{}] iter {}: max err F {:.1e} / Sigma {:.1e}", tag, iter, eF, eS);
      REQUIRE(ctx.comm.all_reduce_value(eF, mpi3::max<>{}) == 0.0);
      REQUIRE(ctx.comm.all_reduce_value(eS, mpi3::max<>{}) == 0.0);
    }
  });
}

// iter_scf::mixing_state with an F-only layout (S_size_total = 0, the qp SCF) and a supplied residual,
// DIIS of 3 entries, 1 warmup step: the damping steps against mixing*new + (1-mixing)*prev bit
// for bit, the extrapolation steps against a dense reference on the full vectors (the
// residual overlap B and the coefficients from compute_diis_coefs_c1, the newest entry
// first) to round-off, and the agreement of every rank on the completed window.
TEST_CASE("mixing_state_f_only_synthetic_nodes", "[methods_scf]") {
  const shape_t<4> Fshape = {1, 3, 5, 5};      // |F| = 75
  const double mixing = 0.4;
  auto residual_val = [](long i, long iter) {
    return ComplexType(std::sin(0.37 * double(i) * double(iter + 1) + double(iter)),
                       std::cos(0.91 * double(i) + 1.3 * double(iter)));
  };

  for_each_synthetic_layout("mixing_state_f_only_synthetic_nodes", [&](auto& ctx, std::string const& tag) {
    INFO(tag);
    auto sF = make_shared(ctx, Fshape);
    const long nF = sF.local().size();

    // No Sigma: zero S shape, and the F-only overloads of store_slice and step
    iter_scf::mixing_state mix;
    mix.init(ctx, Fshape, {}, mixing, iter_scf::diis_mixer::config{mixing, 3, 1, 2, 2});
    fill_flat(sF, 0, 0.0);
    mix.layout.store_slice(mix.prev_vec, sF.local());
    mix.has_prev = true;

    // Dense reference: previous accepted state, the stored entries (oldest first).
    nda::array<ComplexType, 1> prev(nF);
    for (long i = 0; i < nF; ++i) prev(i) = val(i, 0, 0.0);
    std::vector<nda::array<ComplexType, 1>> xs, rs;

    for (long iter = 1; iter <= 6; ++iter) {
      fill_flat(sF, iter, 0.0);
      nda::array<ComplexType, 1> trial(nF), res(nF);
      for (long i = 0; i < nF; ++i) {
        trial(i) = val(i, iter, 0.0);
        res(i) = residual_val(i, iter);
      }

      // DIIS extrapolates from two stored entries; the first step stores none (needs_residual() is false
      // at steps() == 0).
      std::optional<iter_scf::hist_vec> residual_vec;
      if (mix.needs_residual()) {
        residual_vec.emplace();
        residual_vec->F = mix.layout.F_view_slice(res);
        xs.push_back(trial);
        rs.push_back(res);
        if (xs.size() > 3) { xs.erase(xs.begin()); rs.erase(rs.begin()); }
      }
      sF.win().fence();
      mix.step(ctx.comm, sF.local(), residual_vec ? &*residual_vec : nullptr);
      sF.win().fence();
      utils::complete_shared_slices(ctx, mix.layout.pmap(), sF);

      nda::array<ComplexType, 1> expected(nF);
      bool extrapolates = (iter > 1 and xs.size() >= 2);
      if (not extrapolates) {
        for (long i = 0; i < nF; ++i) expected(i) = mixing * trial(i) + (1.0 - mixing) * prev(i);
      } else {
        const long n = xs.size();
        nda::matrix<ComplexType> B(n, n);
        for (long a = 0; a < n; ++a)
          for (long b = 0; b < n; ++b) B(a, b) = nda::blas::dotc(rs[a], rs[b]);
        auto C = iter_scf::compute_diis_coefs_c1(B, 2);
        REQUIRE(C.has_value());
        expected() = ComplexType{0};
        for (long k = n - 1; k >= 0; --k) expected += (*C)(k) * xs[k];
      }

      auto fF = nda::reshape(sF.local(), shape_t<1>{nF});
      // Every rank holds the same completed window.
      nda::array<ComplexType, 1> root(nF);
      for (long i = 0; i < nF; ++i) root(i) = fF(i);
      ctx.comm.broadcast_n(root.data(), nF, 0);
      double spread = 0.0, err = 0.0, scale = 0.0;
      for (long i = 0; i < nF; ++i) {
        spread = std::max(spread, std::abs(fF(i) - root(i)));
        err = std::max(err, std::abs(fF(i) - expected(i)));
        scale = std::max(scale, std::abs(expected(i)));
      }
      REQUIRE(ctx.comm.all_reduce_value(spread, mpi3::max<>{}) == 0.0);
      if (not extrapolates) REQUIRE(ctx.comm.all_reduce_value(err, mpi3::max<>{}) == 0.0);
      else REQUIRE(ctx.comm.all_reduce_value(err, mpi3::max<>{}) <= 1e-12 * scale);
      app_log(2, "mixing_state F only [{}] iter {}: {} err {:.1e}", tag, iter,
              extrapolates ? "DIIS" : "damping", err);
      for (long i = 0; i < nF; ++i) prev(i) = fF(i);
    }
  });
}

// iter_scf::heff_commutator against H D S - S D H formed with nda::matmul, bit for bit, on random
// Hermitian H, D, S (ns = 2, nk = 3, nao = 4), written into a node-shared window by the (s,k)-striped
// node ranks: every rank of every synthetic node must see the full window.
TEST_CASE("heff_commutator_synthetic_nodes", "[methods_scf]") {
  const shape_t<4> shape = {2, 3, 4, 4};
  // Hermitian matrix per (s,k), element-unique and seed-dependent
  auto hermitian = [&](double seed) {
    nda::array<ComplexType, 4> A(shape);
    for (long s = 0; s < 2; ++s)
      for (long k = 0; k < 3; ++k)
        for (long i = 0; i < 4; ++i)
          for (long j = 0; j < 4; ++j)
            A(s, k, i, j) = ComplexType(std::sin(seed + 1.7 * s + 0.9 * k + 0.37 * i - 0.61 * j + 0.13 * i * j),
                                        std::cos(seed + 0.4 * s - 1.1 * k + 0.83 * i + 0.29 * j));
    nda::array<ComplexType, 4> Hm(shape);
    for (long s = 0; s < 2; ++s)
      for (long k = 0; k < 3; ++k)
        for (long i = 0; i < 4; ++i)
          for (long j = 0; j < 4; ++j)
            Hm(s, k, i, j) = A(s, k, i, j) + std::conj(A(s, k, j, i));
    return Hm;
  };
  auto Href = hermitian(0.3), Dref = hermitian(1.1), Sref = hermitian(2.9);
  decltype(nda::range::all) all;
  nda::array<ComplexType, 4> Cref(shape);
  for (long s = 0; s < 2; ++s)
    for (long k = 0; k < 3; ++k) {
      auto H = nda::matrix<ComplexType>(Href(s, k, all, all));
      auto D = nda::matrix<ComplexType>(Dref(s, k, all, all));
      auto S = nda::matrix<ComplexType>(Sref(s, k, all, all));
      Cref(s, k, all, all) = nda::matrix<ComplexType>(nda::matmul(nda::matmul(H, D), S)
                                                      - nda::matmul(nda::matmul(S, D), H));
    }

  for_each_synthetic_layout("heff_commutator_synthetic_nodes", [&](auto& ctx, std::string const& tag) {
    INFO(tag);
    auto sH = make_shared(ctx, shape), sD = make_shared(ctx, shape), sS = make_shared(ctx, shape);
    auto sC = make_shared(ctx, shape);
    for (auto* p : {&sH, &sD, &sS, &sC}) p->win().fence();
    if (ctx.node_comm.root()) {
      sH.local() = Href; sD.local() = Dref; sS.local() = Sref;
      sC.local() = ComplexType(-777.0); // poison: every block must be overwritten
    }
    for (auto* p : {&sH, &sD, &sS, &sC}) p->win().fence();
    iter_scf::heff_commutator(ctx.node_comm, sC.local(), sH.local(), sD.local(), sS.local());
    sC.win().fence();
    double err = 0.0;
    for (long s = 0; s < 2; ++s)
      for (long k = 0; k < 3; ++k)
        for (long i = 0; i < 4; ++i)
          for (long j = 0; j < 4; ++j)
            err = std::max(err, std::abs(sC.local()(s, k, i, j) - Cref(s, k, i, j)));
    REQUIRE(ctx.comm.all_reduce_value(err, mpi3::max<>{}) == 0.0);
  });
}

// iter_scf::hist_vec_layout on the synthetic layouts: the slices tile [0, n) exactly
// once, store_slice() then writing the slices into a poisoned window and completing it
// reproduces the reference on every rank bit for bit, and F_range() / S_range() address the
// concatenation [F; S] of the slices. Cases: F and Sigma of ordinary sizes, F alone
// (S_size_total = 0, with an empty array standing in for Sigma), and a Sigma of 3 elements over
// >= 4 ranks (empty trailing slices).
TEST_CASE("hist_vec_layout_round_trip", "[methods_scf]") {
  struct sizes_t { shape_t<4> F; shape_t<5> S; bool has_S; std::string name; };
  const std::vector<sizes_t> cases = {
    {{1, 3, 5, 5}, {7, 1, 3, 5, 5}, true, "F 75 / S 525"},
    {{1, 3, 5, 5}, {0, 0, 0, 0, 0}, false, "F only"},
    {{1, 3, 5, 5}, {3, 1, 1, 1, 1}, true, "S of 3 elements"},
  };

  for_each_synthetic_layout("hist_vec_layout_round_trip", [&](auto& ctx, std::string const& tag) {
    for (auto const& c : cases) {
      INFO(tag << ", " << c.name);
      auto sF = make_shared(ctx, c.F);
      nda::array<ComplexType, 4> refF(c.F);
      nda::array<ComplexType, 5> refS(c.has_S ? c.S : shape_t<5>{0, 0, 0, 0, 0});
      const long nF = refF.size(), nS = refS.size();
      for (long i = 0; i < nF; ++i) nda::reshape(refF, shape_t<1>{nF})(i) = val(i, 1, 0.0);
      for (long i = 0; i < nS; ++i) nda::reshape(refS, shape_t<1>{nS})(i) = val(i, 1, 1.0);

      const iter_scf::hist_vec_layout layout(utils::make_part_map(ctx), nF, nS);

      // The slices tile [0, n): gather every part's range, indexed by part.
      const long np = layout.pmap().nparts;
      nda::array<long, 1> ranges(4 * np);
      ranges() = 0;
      ranges(4 * layout.pmap().part_idx + 0) = layout.F_startend().first;
      ranges(4 * layout.pmap().part_idx + 1) = layout.F_startend().second;
      ranges(4 * layout.pmap().part_idx + 2) = layout.S_startend().first;
      ranges(4 * layout.pmap().part_idx + 3) = layout.S_startend().second;
      ctx.comm.all_reduce_in_place_n(ranges.data(), 4 * np, std::plus<>{});
      REQUIRE(ranges(0) == 0);
      REQUIRE(ranges(2) == 0);
      REQUIRE(ranges(4 * (np - 1) + 1) == nF);
      REQUIRE(ranges(4 * (np - 1) + 3) == nS);
      for (long p = 0; p + 1 < np; ++p) {
        REQUIRE(ranges(4 * (p + 1) + 0) == ranges(4 * p + 1));
        REQUIRE(ranges(4 * (p + 1) + 2) == ranges(4 * p + 3));
      }
      REQUIRE(layout.F_len() == layout.F_startend().second - layout.F_startend().first);
      REQUIRE(layout.S_len() == layout.S_startend().second - layout.S_startend().first);

      // store_slice(), then write the slices into poisoned windows and complete them.
      iter_scf::hist_vec v_vec;
      layout.store_slice(v_vec, refF, refS);
      REQUIRE(v_vec.F.size() == layout.F_len());
      REQUIRE(v_vec.S.size() == layout.S_len());
      auto check_window = [&](auto& sA, auto const& ref, auto slice_of, auto const& vslice) {
        sA.win().fence();
        if (sA.node_comm()->root()) sA.local() = ComplexType(-7.0, -7.0);
        sA.win().fence();
        slice_of(sA.local()) = vslice;
        utils::complete_shared_slices(ctx, layout.pmap(), sA);
        auto got = nda::reshape(sA.local(), shape_t<1>{ref.size()});
        auto exp = nda::reshape(ref, shape_t<1>{ref.size()});
        double e = 0.0;
        for (long i = 0; i < ref.size(); ++i) e = std::max(e, std::abs(got(i) - exp(i)));
        REQUIRE(ctx.comm.all_reduce_value(e, mpi3::max<>{}) == 0.0);
      };
      check_window(sF, refF, [&](auto&& A) { return layout.F_view_slice(A); }, v_vec.F);
      if (c.has_S) {
        auto sS = make_shared(ctx, c.S);
        check_window(sS, refS, [&](auto&& A) { return layout.S_view_slice(A); }, v_vec.S);
      }

      // F_range() / S_range() address the concatenation [F; S] of this rank's slices.
      nda::array<ComplexType, 1> cat(layout.F_len() + layout.S_len());
      cat(layout.F_range()) = v_vec.F;
      cat(layout.S_range()) = v_vec.S;
      REQUIRE(nda::sum(nda::abs(cat(layout.F_range()) - v_vec.F)) == 0.0);
      REQUIRE(nda::sum(nda::abs(cat(layout.S_range()) - v_vec.S)) == 0.0);
      REQUIRE(layout.F_range().size() == layout.F_len());
      REQUIRE(layout.S_range().size() == layout.S_len());
    }
  });
}

namespace {

double l2(nda::array<ComplexType, 1> const& d) { return std::sqrt(std::real(nda::blas::dotc(d, d))); }

// g(x) = M x + b on x = (F, S), F of 4 and S of 8 elements, M a complex contraction.
struct affine_map {
  static constexpr long nF = 4, nS = 8;
  nda::array<ComplexType, 2> M;
  nda::array<ComplexType, 1> b;
  affine_map() : M(nF + nS, nF + nS), b(nF + nS) {
    const long n = nF + nS;
    for (long i = 0; i < n; ++i) {
      b(i) = val(i, 0, 0.3);
      for (long j = 0; j < n; ++j)
        M(i, j) = (0.6 / double(n)) * ComplexType(std::sin(1.3 * i + 0.7 * j), std::cos(0.9 * i - 1.1 * j));
    }
  }
  nda::array<ComplexType, 1> apply(nda::array<ComplexType, 1> const& x) const {
    nda::array<ComplexType, 1> g = b;
    for (long i = 0; i < nF + nS; ++i)
      for (long j = 0; j < nF + nS; ++j) g(i) += M(i, j) * x(j);
    return g;
  }
  // The fixed point, from (I - M) x = b by Gaussian elimination with partial pivoting.
  nda::array<ComplexType, 1> solution() const {
    const long n = nF + nS;
    nda::array<ComplexType, 2> A(n, n);
    nda::array<ComplexType, 1> r = b;
    for (long i = 0; i < n; ++i)
      for (long j = 0; j < n; ++j) A(i, j) = (i == j ? 1.0 : 0.0) - M(i, j);
    for (long c = 0; c < n; ++c) {
      long piv = c;
      for (long i = c + 1; i < n; ++i)
        if (std::abs(A(i, c)) > std::abs(A(piv, c))) piv = i;
      for (long j = 0; j < n; ++j) std::swap(A(c, j), A(piv, j));
      std::swap(r(c), r(piv));
      for (long i = c + 1; i < n; ++i) {
        const ComplexType f = A(i, c) / A(c, c);
        for (long j = c; j < n; ++j) A(i, j) -= f * A(c, j);
        r(i) -= f * r(c);
      }
    }
    nda::array<ComplexType, 1> x(n);
    for (long i = n - 1; i >= 0; --i) {
      ComplexType t = r(i);
      for (long j = i + 1; j < n; ++j) t -= A(i, j) * x(j);
      x(i) = t / A(i, i);
    }
    return x;
  }
};

// Runs `nsteps` DIIS steps on g from x = 0 with `diis`, on the full arrays F, S (views the
// slicing cuts): load(g_F, g_S) sets them to g(x) on every rank, complete() completes them
// after each step; returns the final x. gs_residual: the residual has an empty F block and (g(x) - x) on S (the Dyson-SCF
// commutator layout), else g(x) - x on both blocks (the LR layout).
template<typename Comm, typename FV, typename SV, typename Load, typename Complete>
nda::array<ComplexType, 1> run_affine(Comm& comm, iter_scf::hist_vec_layout const& layout,
                                      iter_scf::diis_mixer& diis, affine_map const& P,
                                      FV F, SV S, Load&& load, Complete&& complete,
                                      bool gs_residual, int nsteps) {
  const long n = P.nF + P.nS;
  nda::array<ComplexType, 1> x(n);
  x() = 0;
  iter_scf::hist_vec prev_vec;
  for (int it = 0; it < nsteps; ++it) {
    auto g = P.apply(x);
    load(g(nda::range(0, P.nF)), g(nda::range(P.nF, n)));
    nda::array<ComplexType, 4> xF(shape_t<4>{1, 1, 2, 2});
    nda::array<ComplexType, 5> xS(shape_t<5>{2, 1, 2, 2, 1});
    nda::reshape(xF, shape_t<1>{P.nF}) = x(nda::range(0, P.nF));
    nda::reshape(xS, shape_t<1>{P.nS}) = x(nda::range(P.nF, n));
    layout.store_slice(prev_vec, xF, xS);
    iter_scf::hist_vec res_vec;
    if (not gs_residual) res_vec.F = layout.F_view_slice(F) - prev_vec.F;  // empty F block for the Dyson-SCF residual
    res_vec.S = layout.S_view_slice(S) - prev_vec.S;
    diis.push(comm, layout, F, S, res_vec);
    diis.mix(layout, F, S, prev_vec);
    complete();
    for (long i = 0; i < P.nF; ++i) x(i) = nda::reshape(F, shape_t<1>{P.nF})(i);
    for (long i = 0; i < P.nS; ++i) x(P.nF + i) = nda::reshape(S, shape_t<1>{P.nS})(i);
  }
  return x;
}

} // namespace

// diis_mixer on the affine map g(x) = M x + b, with the layout-independent solve as
// reference: (a) the LR residual g(x) - x on both blocks converges to the solution of
// (I - M) x = b in <= 20 steps on every synthetic layout; (b) the Dyson-SCF residual (empty F
// block) on every layout agrees with a single-rank run of the same engine, so the
// all_reduce of B and the completion are layout independent; reset() followed by a rerun
// reproduces a fresh engine bit for bit.
TEST_CASE("diis_mixer_affine_fixed_point", "[methods_scf]") {
  const affine_map P;
  const auto x_star = P.solution();
  auto world = mpi3::environment::get_world_instance();

  // Single-rank reference of the Dyson-SCF layout.
  auto self = world.split(world.rank(), 0);
  utils::part_map pmap1;
  pmap1.nparts = 1;
  const iter_scf::hist_vec_layout layout1(pmap1, P.nF, P.nS);
  nda::array<ComplexType, 4> F1(shape_t<4>{1, 1, 2, 2});
  nda::array<ComplexType, 5> S1(shape_t<5>{2, 1, 2, 2, 1});
  iter_scf::diis_mixer::config gs_cfg{1.0, 20, 0, 2, 2};
  iter_scf::diis_mixer::config lr_cfg{1.0, 20, 0, 3, 2};
  iter_scf::diis_mixer ref_diis(gs_cfg);
  auto load1 = [&](auto const& gF, auto const& gS) {
    nda::reshape(F1, shape_t<1>{P.nF}) = gF;
    nda::reshape(S1, shape_t<1>{P.nS}) = gS;
  };
  const auto x_ref = run_affine(self, layout1, ref_diis, P, F1(), S1(), load1, [] {}, true, 20);

  // reset() then a rerun equals a fresh engine, bit for bit.
  {
    iter_scf::diis_mixer diis(lr_cfg);
    auto x1 = run_affine(self, layout1, diis, P, F1(), S1(), load1, [] {}, false, 20);
    REQUIRE(diis.size() == 20);
    diis.reset();
    REQUIRE(diis.size() == 0);
    REQUIRE(diis.steps() == 0);
    auto x2 = run_affine(self, layout1, diis, P, F1(), S1(), load1, [] {}, false, 20);
    REQUIRE(nda::sum(nda::abs(x1 - x2)) == 0.0);
    REQUIRE(l2(x1 - x_star) < 1e-10);
  }

  for_each_synthetic_layout("diis_mixer_affine_fixed_point", [&](auto& ctx, std::string const& tag) {
    INFO(tag);
    auto sF = make_shared(ctx, shape_t<4>{1, 1, 2, 2});
    auto sS = make_shared(ctx, shape_t<5>{2, 1, 2, 2, 1});
    const iter_scf::hist_vec_layout layout(utils::make_part_map(ctx), P.nF, P.nS);
    auto complete = [&] { utils::complete_shared_slices(ctx, layout.pmap(), sF, sS); };
    // The node root loads g(x); the fences order the load before every rank's in-place mixing.
    auto load = [&](auto const& gF, auto const& gS) {
      sF.win().fence();
      sS.win().fence();
      if (sF.node_comm()->root()) {
        nda::reshape(sF.local(), shape_t<1>{P.nF}) = gF;
        nda::reshape(sS.local(), shape_t<1>{P.nS}) = gS;
      }
      sF.win().fence();
      sS.win().fence();
    };

    for (bool gs : {false, true}) {
      iter_scf::diis_mixer diis(gs ? gs_cfg : lr_cfg);
      auto x = run_affine(ctx.comm, layout, diis, P, sF.local(), sS.local(), load, complete, gs, 20);
      const double err_star = l2(x - x_star);
      const double err_ref = l2(x - x_ref);
      app_log(2, "diis_mixer [{}] {}: |x - x*| = {:.2e}, |x - x_single_rank| = {:.2e}",
              tag, gs ? "Dyson-SCF residual" : "LR residual", err_star, err_ref);
      if (not gs) REQUIRE(err_star < 1e-10);
      else REQUIRE(err_ref < 1e-13);
    }
  });
}

// compute_diis_coefs_c1 returns no coefficients when they do not exist, and diis_mixer then
// damps; a subspace that can never reach min_subsp never stores an entry and always damps.
TEST_CASE("diis_mixer_fallback_to_damping", "[methods_scf]") {
  auto world = mpi3::environment::get_world_instance();
  auto self = world.split(world.rank(), 0);

  // Coefficients: orthonormal residuals give 1/2 each, at any norm; B = 0 (vanishing
  // residuals) and a non-finite B give none.
  nda::matrix<ComplexType> B(2, 2);
  B() = 0;
  B(0, 0) = 1.0;
  B(1, 1) = 1.0;
  auto C = iter_scf::compute_diis_coefs_c1(B);
  REQUIRE(C.has_value());
  REQUIRE(std::abs((*C)(0) - 0.5) < 1e-14);
  REQUIRE(std::abs((*C)(1) - 0.5) < 1e-14);
  // The same residuals with norm 1e8 (||r||^2 = 1e16): the rule is scale-free, so the
  // coefficients still exist and are the same.
  B(0, 0) = B(1, 1) = 1e16;
  auto Cbig = iter_scf::compute_diis_coefs_c1(B);
  REQUIRE(Cbig.has_value());
  REQUIRE(std::abs((*Cbig)(0) - 0.5) < 1e-14);
  REQUIRE(std::abs((*Cbig)(1) - 0.5) < 1e-14);
  B() = 0;
  REQUIRE(not iter_scf::compute_diis_coefs_c1(B).has_value());
  B(0, 0) = B(1, 1) = std::nan("");
  REQUIRE(not iter_scf::compute_diis_coefs_c1(B).has_value());

  utils::part_map pmap1;
  pmap1.nparts = 1;
  const iter_scf::hist_vec_layout layout(pmap1, 5, 7);
  nda::array<ComplexType, 1> F(5), S(7), Fn(5), Sn(7);
  for (long i = 0; i < 5; ++i) { F(i) = val(i, 0, 0.0); Fn(i) = val(i, 1, 0.0); }
  for (long i = 0; i < 7; ++i) { S(i) = val(i, 0, 1.0); Sn(i) = val(i, 1, 1.0); }
  iter_scf::hist_vec prev_vec;
  layout.store_slice(prev_vec, F, S);
  const double m = 0.3;
  auto check_damped = [&](nda::array<ComplexType, 1>& Fx, nda::array<ComplexType, 1>& Sx) {
    double e = 0.0;
    for (long i = 0; i < 5; ++i) e = std::max(e, std::abs(Fx(i) - (m * Fn(i) + (1.0 - m) * F(i))));
    for (long i = 0; i < 7; ++i) e = std::max(e, std::abs(Sx(i) - (m * Sn(i) + (1.0 - m) * S(i))));
    REQUIRE(e == 0.0);
  };

  // Zero residuals: B = 0, so the extrapolation is skipped and the step damps.
  {
    iter_scf::diis_mixer diis({m, 5, 0, 2, 2});
    iter_scf::hist_vec zero_vec{nda::array<ComplexType, 1>(5), nda::array<ComplexType, 1>(7)};
    zero_vec.F() = 0;
    zero_vec.S() = 0;
    diis.push(self, layout, Fn, Sn, zero_vec);
    diis.push(self, layout, Fn, Sn, zero_vec);
    REQUIRE(diis.size() == 2);
    auto Fx = Fn, Sx = Sn;
    REQUIRE(not diis.mix(layout, Fx, Sx, prev_vec));
    check_damped(Fx, Sx);
  }
  // max_subsp 1 < min_subsp 2: no entry is stored and every step damps.
  {
    iter_scf::diis_mixer diis({m, 1, 0, 2, 2});
    REQUIRE(not diis.active());
    iter_scf::hist_vec res_vec{Fn - F, Sn - S};
    diis.push(self, layout, Fn, Sn, res_vec);
    diis.push(self, layout, Fn, Sn, res_vec);
    REQUIRE(diis.size() == 0);
    auto Fx = Fn, Sx = Sn;
    REQUIRE(not diis.mix(layout, Fx, Sx, prev_vec));
    check_damped(Fx, Sx);
  }

  // The mixing engine of an inactive DIIS (max_subsp 1 < min_subsp 2) never asks for a
  // residual and damps without one.
  for_each_synthetic_layout("mixing_inactive_diis", [&](auto& ctx, std::string const& tag) {
    INFO(tag);
    auto sF = make_shared(ctx, shape_t<4>{1, 1, 2, 2});
    auto sS = make_shared(ctx, shape_t<5>{2, 1, 2, 2, 1});
    const long nF = sF.local().size(), nS = sS.local().size();
    iter_scf::mixing_state mix;
    mix.init(ctx, shape_t<4>{1, 1, 2, 2}, shape_t<5>{2, 1, 2, 2, 1}, m,
             iter_scf::diis_mixer::config{m, 1, 0, 2, 2});
    auto fill = [&](long iter) {
      sF.win().fence();
      sS.win().fence();
      if (sF.node_comm()->root()) {
        for (long i = 0; i < nF; ++i) nda::reshape(sF.local(), shape_t<1>{nF})(i) = val(i, iter, 0.0);
        for (long i = 0; i < nS; ++i) nda::reshape(sS.local(), shape_t<1>{nS})(i) = val(i, iter, 1.0);
      }
      sF.win().fence();
      sS.win().fence();
    };
    fill(0);
    mix.layout.store_slice(mix.prev_vec, sF.local(), sS.local());
    mix.has_prev = true;
    for (long iter = 1; iter <= 3; ++iter) {
      REQUIRE(not mix.needs_residual());
      fill(iter);
      mix.step(ctx.comm, sF.local(), sS.local(), nullptr);
      sF.win().fence();
      sS.win().fence();
      utils::complete_shared_slices(ctx, mix.layout.pmap(), sF, sS);
      auto fF = nda::reshape(sF.local(), shape_t<1>{nF});
      // Step 1 is the damped state m*new + (1-m)*prev.
      double e = 0.0;
      if (iter == 1)
        for (long i = 0; i < nF; ++i)
          e = std::max(e, std::abs(fF(i) - (m * val(i, 1, 0.0) + (1.0 - m) * val(i, 0, 0.0))));
      REQUIRE(ctx.comm.all_reduce_value(e, mpi3::max<>{}) == 0.0);
    }
  });
}

// diis_mixer restart (config::restart_cond): residuals r_k = u + eps w_k of cond(Jacobi-scaled B)
// far above restart_cond make mix() keep only the newest entry and damp against prev_vec, and the
// history then grows again (also from a not yet full buffer and from a wrapped, evicted one); residuals
// of cond below restart_cond give results bit-identical to restart_cond = 0; with restart_stall > 0 a collinear
// history whose residual still decreases is not restarted; every rank decides alike.
TEST_CASE("diis_mixer_restart_on_collinear_residuals", "[methods_scf]") {
  constexpr long nF = 12, nS = 14;
  const double m = 0.3, kappa = 1e4;
  // Full F, S of trial k, and its residual: u + w_k with w_k of size eps (collinear), or an
  // independent vector of O(1) size (well conditioned).
  auto trial = [&](long k, nda::array<ComplexType, 1>& F, nda::array<ComplexType, 1>& S) {
    F.resize(nF);
    S.resize(nS);
    for (long i = 0; i < nF; ++i) F(i) = ComplexType(std::sin(0.7 * i + 1.9 * k), std::cos(0.3 * i - 0.8 * k));
    for (long i = 0; i < nS; ++i) S(i) = ComplexType(std::cos(0.5 * i + 1.1 * k), std::sin(0.9 * i + 0.4 * k));
  };
  auto residual = [&](long k, double eps, nda::array<ComplexType, 1>& RF, nda::array<ComplexType, 1>& RS) {
    RF.resize(nF);
    RS.resize(nS);
    for (long i = 0; i < nF; ++i)
      RF(i) = ComplexType(1.0 + 0.1 * i, 0.5) + eps * ComplexType(std::sin(1.3 * i + 2.1 * k + 0.4), std::cos(0.9 * i + 1.7 * k));
    for (long i = 0; i < nS; ++i)
      RS(i) = ComplexType(0.2 * i - 1.0, 1.0) + eps * ComplexType(std::cos(1.1 * i + 2.3 * k), std::sin(0.6 * i + 1.9 * k + 0.2));
  };
  // Pure-math cond of the residuals of k = 0..n-1: B_ij = <r_i|r_j>, through compute_diis_coefs_c1
  auto cond_of = [&](long n, double eps) {
    std::vector<nda::array<ComplexType, 1>> rF(n), rS(n);
    for (long k = 0; k < n; ++k) residual(k, eps, rF[k], rS[k]);
    nda::matrix<ComplexType> B(n, n);
    for (long i = 0; i < n; ++i)
      for (long j = 0; j < n; ++j) B(i, j) = nda::blas::dotc(rF[i], rF[j]) + nda::blas::dotc(rS[i], rS[j]);
    double cond = 0.0;
    iter_scf::compute_diis_coefs_c1(B, 2, &cond);
    return cond;
  };
  REQUIRE(cond_of(3, 1e-4) > 1e3 * kappa);
  REQUIRE(cond_of(3, 1.0e2) < kappa);

  auto world = mpi3::environment::get_world_instance();
  auto self = world.split(world.rank(), 0);
  utils::part_map pmap1;
  pmap1.nparts = 1;
  const iter_scf::hist_vec_layout layout1(pmap1, nF, nS);
  nda::array<ComplexType, 1> F0, S0;
  trial(-1, F0, S0);
  iter_scf::hist_vec prev_vec;
  layout1.store_slice(prev_vec, F0, S0);

  // Pushes trial k with its residual; returns the trial for the following mix().
  auto push = [&](auto& comm, auto const& layout, iter_scf::diis_mixer& diis, long k, double eps,
                  nda::array<ComplexType, 1>& F, nda::array<ComplexType, 1>& S) {
    trial(k, F, S);
    nda::array<ComplexType, 1> RF, RS;
    residual(k, eps, RF, RS);
    iter_scf::hist_vec res_vec;
    layout.store_slice(res_vec, RF, RS);
    diis.push(comm, layout, F, S, res_vec);
  };
  // The step is the damping m*trial + (1-m)*prev, bit for bit
  auto is_damped = [&](nda::array<ComplexType, 1> const& Fx, nda::array<ComplexType, 1> const& Sx,
                       nda::array<ComplexType, 1> const& Ft, nda::array<ComplexType, 1> const& St) {
    double e = 0.0;
    for (long i = 0; i < nF; ++i) e = std::max(e, std::abs(Fx(i) - (m * Ft(i) + (1.0 - m) * F0(i))));
    for (long i = 0; i < nS; ++i) e = std::max(e, std::abs(Sx(i) - (m * St(i) + (1.0 - m) * S0(i))));
    return e == 0.0;
  };

  // (a) Collinear residuals. max_subsp 5: the restart fires with 3 of 5 slots in use (head 0, newest
  // in slot 2), then the history refills past the buffer (eviction, wrap) with well-conditioned residuals.
  // max_subsp 3 with 5 pushes: two evictions, so head = 2 and the newest entry sits in slot 1; the
  // restart must swap it into slot 0. After the restart the history equals that of a mixer fed only the
  // newest (trial, residual): the refill steps agree bit for bit with such a reference mixer.
  for (size_t max_subsp : {5ul, 3ul}) {
    INFO("max_subsp = " << max_subsp);
    iter_scf::diis_mixer diis({m, max_subsp, 0, 2, 2, kappa});
    iter_scf::diis_mixer control({m, max_subsp, 0, 2, 2});  // restart_cond = 0: never restarts
    nda::array<ComplexType, 1> F, S, Fc, Sc;
    const long n_collinear = (max_subsp == 5) ? 3 : 5;
    for (long k = 0; k < n_collinear; ++k) {
      push(self, layout1, diis, k, 1e-4, F, S);
      push(self, layout1, control, k, 1e-4, Fc, Sc);
    }
    REQUIRE(diis.size() == std::min<size_t>(n_collinear, max_subsp));
    auto Fx = F, Sx = S, Fcx = Fc, Scx = Sc;
    // Restarted: not extrapolated, one entry, damped; the control extrapolates with all its entries
    REQUIRE(not diis.mix(layout1, Fx, Sx, prev_vec));
    REQUIRE(diis.size() == 1);
    REQUIRE(is_damped(Fx, Sx, F, S));
    REQUIRE(control.mix(layout1, Fcx, Scx, prev_vec));
    REQUIRE(control.size() == std::min<size_t>(n_collinear, max_subsp));
    // The newest trial survived the restart
    REQUIRE(nda::sum(nda::abs(nda::array<ComplexType, 1>(diis.newest_trial().F - F))) == 0.0);

    // Reference: a fresh mixer holding only the newest (trial, residual) of the collinear phase
    iter_scf::diis_mixer ref({m, max_subsp, 0, 2, 2, kappa});
    nda::array<ComplexType, 1> Fr, Sr;
    push(self, layout1, ref, n_collinear - 1, 1e-4, Fr, Sr);
    // Refill with independent residuals beyond the buffer size: no abort, depth grows to max_subsp,
    // and every step equals the reference's (the kept residual and B(0,0) are the newest entry's)
    for (long k = n_collinear; k < n_collinear + long(max_subsp) + 2; ++k) {
      push(self, layout1, diis, k, 1.0e2, F, S);
      push(self, layout1, ref, k, 1.0e2, Fr, Sr);
      REQUIRE(diis.size() == std::min<size_t>(k - n_collinear + 2, max_subsp));
      Fx = F; Sx = S;
      auto Frx = Fr, Srx = Sr;
      REQUIRE(diis.mix(layout1, Fx, Sx, prev_vec));
      REQUIRE(ref.mix(layout1, Frx, Srx, prev_vec));
      REQUIRE(nda::sum(nda::abs(nda::array<ComplexType, 1>(Fx - Frx))) == 0.0);
      REQUIRE(nda::sum(nda::abs(nda::array<ComplexType, 1>(Sx - Srx))) == 0.0);
    }
  }

  // (a') An exactly singular Jacobi-scaled B (r_0 = u, r_1 = r_2 = 0 exactly: B~ = diag(1, 0, 0), cond = inf) restarts
  // when the stall gate is off (restart_stall = 0, the config default, used here): not extrapolated, one entry (the
  // newest trial, with its zero residual), damped. The history equals that of a reference mixer fed only
  // (trial 2, r_2 = 0): after one more push both give the same step bit for bit. (With restart_stall = 0.9 the
  // exactly-zero newest residual has ratio 0 and does not restart.)
  {
    nda::matrix<ComplexType> Bsing(3, 3);
    Bsing() = 0;
    Bsing(0, 0) = 1.0;
    double cond = 0.0;
    iter_scf::compute_diis_coefs_c1(Bsing, 2, &cond);
    REQUIRE(std::isinf(cond));
    iter_scf::diis_mixer diis({m, 5, 0, 2, 2, kappa}), ref({m, 5, 0, 2, 2, kappa});
    nda::array<ComplexType, 1> F, S, Fr, Sr;
    auto push_zero_residual = [&](iter_scf::diis_mixer& d, long k, nda::array<ComplexType, 1>& Fk,
                                  nda::array<ComplexType, 1>& Sk) {
      trial(k, Fk, Sk);
      nda::array<ComplexType, 1> RF(nF), RS(nS);
      residual(0, 0.0, RF, RS);  // r_0 = u
      if (k >= 1) { RF() = 0; RS() = 0; }  // r_1 = r_2 = 0
      iter_scf::hist_vec res_vec;
      layout1.store_slice(res_vec, RF, RS);
      d.push(self, layout1, Fk, Sk, res_vec);
    };
    for (long k = 0; k < 3; ++k) push_zero_residual(diis, k, F, S);
    auto Fx = F, Sx = S;
    REQUIRE(not diis.mix(layout1, Fx, Sx, prev_vec));
    REQUIRE(diis.size() == 1);
    REQUIRE(is_damped(Fx, Sx, F, S));
    REQUIRE(nda::sum(nda::abs(nda::array<ComplexType, 1>(diis.newest_trial().F - F))) == 0.0);
    push_zero_residual(ref, 2, Fr, Sr);
    REQUIRE(nda::sum(nda::abs(nda::array<ComplexType, 1>(ref.newest_trial().F - diis.newest_trial().F))) == 0.0);
    push(self, layout1, diis, 3, 1.0e2, F, S);
    push(self, layout1, ref, 3, 1.0e2, Fr, Sr);
    auto Fy = F, Sy = S, Fry = Fr, Sry = Sr;
    REQUIRE(diis.mix(layout1, Fy, Sy, prev_vec) == ref.mix(layout1, Fry, Sry, prev_vec));
    REQUIRE(nda::sum(nda::abs(nda::array<ComplexType, 1>(Fy - Fry))) == 0.0);
    REQUIRE(nda::sum(nda::abs(nda::array<ComplexType, 1>(Sy - Sry))) == 0.0);
  }

  // (d), (e) Stall gate (config::restart_stall = 0.9) on a collinear history (cond > kappa) of 3 entries; only the
  // newest pair decides. (d) residual scales (0.5, 1, 0.5): |r_2| = 0.5 |r_1| < 0.9 |r_1| (but |r_2| = |r_0|), so there
  // is no restart and the step equals that of the restart-free mixer bit for bit. (e) scales (1, 0.5, 0.5):
  // |r_2| = |r_1| stalled (but |r_2| < |r_0|), so the restart fires (one entry, damped step).
  for (auto scales : {std::array<double, 3>{0.5, 1.0, 0.5}, std::array<double, 3>{1.0, 0.5, 0.5}}) {
    const bool decreasing = scales[2] < scales[1];
    INFO("newest residual " << (decreasing ? "decreases" : "stalls"));
    iter_scf::diis_mixer gated({m, 5, 0, 2, 2, kappa, 0.9}), control({m, 5, 0, 2, 2});
    nda::array<ComplexType, 1> F, S;
    for (auto* d : {&gated, &control}) {
      for (long k = 0; k < 3; ++k) {
        trial(k, F, S);
        nda::array<ComplexType, 1> RF, RS;
        residual(k, 1e-4, RF, RS);
        RF *= scales[k];
        RS *= scales[k];
        iter_scf::hist_vec res_vec;
        layout1.store_slice(res_vec, RF, RS);
        d->push(self, layout1, F, S, res_vec);
      }
    }
    auto Fa = F, Sa = S, Fb = F, Sb = S;
    const bool xa = gated.mix(layout1, Fa, Sa, prev_vec), xb = control.mix(layout1, Fb, Sb, prev_vec);
    REQUIRE(xb);  // the restart-free mixer extrapolates
    if (decreasing) {  // (d) no restart
      REQUIRE(xa);
      REQUIRE(gated.size() == 3);
      REQUIRE(nda::sum(nda::abs(nda::array<ComplexType, 1>(Fa - Fb))) == 0.0);
      REQUIRE(nda::sum(nda::abs(nda::array<ComplexType, 1>(Sa - Sb))) == 0.0);
    } else {  // (e) restart
      REQUIRE(not xa);
      REQUIRE(gated.size() == 1);
      REQUIRE(is_damped(Fa, Sa, F, S));
    }
  }

  // (d') One slow linear mode, residuals 0.95^k (u + eps w_k) (cond > kappa at every step, ratio 0.95 >= 0.9 stalled):
  // a restart needs 3 entries, so the 2-entry step after a restart extrapolates and there are never two consecutive
  // restarts: the entry counts at the restarts are 3, 3, 3, ... and the steps with 2 entries extrapolate.
  {
    iter_scf::diis_mixer gated({m, 5, 0, 2, 2, kappa, 0.9});
    nda::array<ComplexType, 1> F, S;
    int n_restarts = 0;
    bool previous_restarted = false;
    for (long k = 0; k < 9; ++k) {
      trial(k, F, S);
      nda::array<ComplexType, 1> RF, RS;
      residual(k, 1e-4, RF, RS);
      RF *= std::pow(0.95, double(k));
      RS *= std::pow(0.95, double(k));
      iter_scf::hist_vec res_vec;
      layout1.store_slice(res_vec, RF, RS);
      gated.push(self, layout1, F, S, res_vec);
      if (gated.size() < 2) continue;  // the first push
      const size_t n_before = gated.size();
      auto Fx = F, Sx = S;
      const bool extrapolated = gated.mix(layout1, Fx, Sx, prev_vec);
      const bool restarted = gated.size() == 1;
      INFO("step " << k << ", entries " << n_before);
      REQUIRE(not (restarted and previous_restarted));
      if (n_before == 2) REQUIRE(extrapolated);
      if (restarted) { REQUIRE(n_before == 3); ++n_restarts; }
      previous_restarted = restarted;
    }
    REQUIRE(n_restarts == 4);  // at k = 2, 4, 6, 8
  }

  // (b) Residuals of cond < kappa: bit-identical steps with and without the restart option
  {
    iter_scf::diis_mixer with({m, 4, 1, 2, 2, kappa}), without({m, 4, 1, 2, 2});
    nda::array<ComplexType, 1> F, S;
    for (long k = 0; k < 7; ++k) {
      push(self, layout1, with, k, 1.0e2, F, S);
      push(self, layout1, without, k, 1.0e2, F, S);
      auto Fa = F, Sa = S, Fb = F, Sb = S;
      const bool xa = with.mix(layout1, Fa, Sa, prev_vec), xb = without.mix(layout1, Fb, Sb, prev_vec);
      REQUIRE(xa == xb);
      REQUIRE(with.size() == without.size());
      REQUIRE(nda::sum(nda::abs(nda::array<ComplexType, 1>(Fa - Fb))) == 0.0);
      REQUIRE(nda::sum(nda::abs(nda::array<ComplexType, 1>(Sa - Sb))) == 0.0);
      if (k >= 2) REQUIRE(xa);
    }
  }

  auto prev_slices = [&](iter_scf::hist_vec_layout const& layout) {
    iter_scf::hist_vec v;
    layout.store_slice(v, F0, S0);
    return v;
  };

  // (c) Every rank takes the same decision (history size and step), on the node layouts
  for_each_synthetic_layout("diis_mixer_restart", [&](auto& ctx, std::string const& tag) {
    INFO(tag);
    const iter_scf::hist_vec_layout layout(utils::make_part_map(ctx), nF, nS);
    iter_scf::diis_mixer diis({m, 5, 0, 2, 2, kappa});
    nda::array<ComplexType, 1> F, S;
    for (long k = 0; k < 3; ++k) push(ctx.comm, layout, diis, k, 1e-4, F, S);
    auto Fx = F, Sx = S;
    const bool extrapolated = diis.mix(layout, Fx, Sx, prev_slices(layout));
    REQUIRE(not extrapolated);
    const long n = diis.size();
    REQUIRE(ctx.comm.all_reduce_value(n, mpi3::min<>{}) == 1);
    REQUIRE(ctx.comm.all_reduce_value(n, mpi3::max<>{}) == 1);
    // This rank's slice of the step is the damping of its slice of the trial
    auto Fs = layout.F_view_slice(Fx), Ss = layout.S_view_slice(Sx);
    auto Ft = layout.F_view_slice(F), St = layout.S_view_slice(S);
    auto F0s = layout.F_view_slice(F0), S0s = layout.S_view_slice(S0);
    double e = 0.0;
    for (long i = 0; i < Fs.size(); ++i) e = std::max(e, std::abs(Fs(i) - (m * Ft(i) + (1.0 - m) * F0s(i))));
    for (long i = 0; i < Ss.size(); ++i) e = std::max(e, std::abs(Ss(i) - (m * St(i) + (1.0 - m) * S0s(i))));
    REQUIRE(ctx.comm.all_reduce_value(e, mpi3::max<>{}) == 0.0);
  });
}

/**
 * The DIIS restart edge stages the previous accepted (F, Sigma) from the
 * checkpoint. Each rank reads only the flat element range it owns, which is not
 * a rectangular hyperslab -- h5_read_flat_range decomposes it into up to
 * 2*rank-1 of them. This path is only reached on a restart, so nothing else in
 * the suite covers it; the decomposition is where an off-by-one would hide.
 */
TEST_CASE("h5_read_flat_range", "[methods_scf]") {
  auto world = mpi3::environment::get_world_instance();
  const std::string fname = "h5_flat_slice_test.h5";

  auto check = [&](auto shp, const std::string& tag) {
    constexpr int R = std::tuple_size_v<decltype(shp)>;
    nda::array<ComplexType, R> ref(shp);
    long n = ref.size();
    {
      auto flat = nda::reshape(ref, shape_t<1>{n});
      for (long i = 0; i < n; ++i) flat(i) = ComplexType(1.0 + double(i), -0.5 * double(i));
    }
    if (world.root()) {
      h5::file file(fname, 'w');
      h5::group grp(file);
      nda::h5_write(grp, "A", ref, false);
    }
    world.barrier();

    auto flatref = nda::reshape(ref, shape_t<1>{n});
    h5::file file(fname, 'r');
    h5::group grp(file);
    // Whole array, single elements at both ends, ranges straddling every axis
    // boundary, an empty range, and the ceil-div slices of an 8-part partition.
    std::vector<std::pair<long, long>> ranges = {
      {0, n}, {0, 1}, {n - 1, n}, {1, n - 1}, {0, 0}, {n / 3, n / 3},
      {3, 5}, {1, n / 2 + 3}, {n / 2 - 1, n - 2}, {n - 7, n}
    };
    for (long part = 0; part < 8; ++part)
      ranges.push_back(utils::part_map::slice(n, 8, part));

    for (auto [i0, i1] : ranges) {
      nda::array<ComplexType, 1> out(std::max(1l, i1 - i0));
      out() = ComplexType(-7.0, -7.0);  // poison, so a skipped block shows up
      utils::h5_read_flat_range<R>(grp, "A", shp, i0, i1, out.data());
      double err = 0.0;
      for (long i = 0; i < i1 - i0; ++i) err = std::max(err, std::abs(out(i) - flatref(i0 + i)));
      if (err != 0.0)
        app_log(1, "h5_read_flat_range [{}]: range [{}, {}) err = {:.3e}", tag, i0, i1, err);
      REQUIRE(err == 0.0);
    }
    world.barrier();
    if (world.root()) std::remove(fname.c_str());
    world.barrier();
  };

  // Sigma-like (5D) and F-like (4D) shapes, no extent dividing the others.
  check(shape_t<5>{3, 2, 5, 4, 7}, "5D");
  check(shape_t<4>{2, 3, 5, 5}, "4D");
  check(shape_t<1>{13}, "1D");
}

} // bdft_tests
