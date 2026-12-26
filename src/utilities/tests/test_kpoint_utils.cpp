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

#include <algorithm>
#include <array>
#include <numeric>
#include <random>

#include "catch2/catch.hpp"

#include "configuration.hpp"
#include "mpi3/environment.hpp"
#include "utilities/kpoint_utils.hpp"

namespace {

// Gamma-centred n0 x n1 x n2 grid in crystal coordinates, i-major, optionally folded to [-0.5, 0.5) and shifted.
nda::array<double, 2> make_grid(std::array<long, 3> n, bool fold = false, std::array<double, 3> shift = {0, 0, 0}) {
  nda::array<double, 2> k(n[0] * n[1] * n[2], 3);
  long p = 0;
  for (long a = 0; a < n[0]; ++a)
    for (long b = 0; b < n[1]; ++b)
      for (long c = 0; c < n[2]; ++c, ++p) {
        std::array<long, 3> i = {a, b, c};
        for (int d = 0; d < 3; ++d) {
          double x = (double(i[d]) + shift[d]) / double(n[d]);
          if (fold and x >= 0.5) x -= 1.0;
          k(p, d) = x;
        }
      }
  return k;
}

nda::array<double, 2> permute(nda::array<double, 2> const& k, unsigned seed) {
  std::vector<long> order(k.shape()[0]);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), std::mt19937(seed));
  nda::array<double, 2> out(k.shape());
  for (long p = 0; p < long(order.size()); ++p) out(p, nda::range::all) = k(order[p], nda::range::all);
  return out;
}

// fast (if it applies) and brute-force tables, compared exactly; returns whether the fast path applied
bool compare(std::array<long, 3> N, nda::array<double, 2> const& kpts, nda::array<double, 2> const& Qpts) {
  auto world = boost::mpi3::environment::get_world_instance();
  long nk = kpts.shape()[0];
  nda::array<int, 2> qk_fast(nk, nk), qk_ref(nk, nk), qk_main(nk, nk);
  nda::array<int, 1> qm_fast(nk), qm_ref(nk), qm_main(nk);
  nda::array<double, 2> bg = nda::eye<double>(3);
  nda::array<long, 1> grid = {N[0], N[1], N[2]};
  utils::calculate_Qpt_maps_bruteforce(world, kpts, Qpts, qk_ref, qm_ref);
  utils::calculate_Qpt_maps(world, bg, grid, kpts, Qpts, qk_main, qm_main);
  REQUIRE(qk_main == qk_ref);
  REQUIRE(qm_main == qm_ref);
  bool fast = utils::calculate_Qpt_maps_regular_grid(grid, kpts, Qpts, qk_fast, qm_fast);
  if (fast) {
    REQUIRE(qk_fast == qk_ref);
    REQUIRE(qm_fast == qm_ref);
  }
  return fast;
}

} // namespace

TEST_CASE("Qpt_maps_regular_grid", "[utilities][kpoint]") {
  SECTION("Gamma-centred odd, even, non-cubic") {
    for (auto n : std::vector<std::array<long, 3>>{{3, 3, 3}, {4, 4, 4}, {4, 3, 2}, {1, 1, 5}, {2, 1, 1}, {1, 1, 1}}) {
      auto k = make_grid(n);
      REQUIRE(compare(n, k, k));
      auto kf = make_grid(n, true);
      REQUIRE(compare(n, kf, kf));
    }
  }
  SECTION("32x32x1") {
    auto k = make_grid({32, 32, 1});
    REQUIRE(compare({32, 32, 1}, k, k));
  }
  SECTION("2x2x2 with coordinates -0.5 - 6e-16") {
    const double h = -0.5000000000000006;
    nda::array<double, 2> k = {{0, 0, 0}, {0, 0, h}, {0, h, 0}, {0, h, h},
                               {h, 0, 0}, {h, 0, h}, {h, h, 0}, {h, h, h}};
    REQUIRE(compare({2, 2, 2}, k, k));
  }
  SECTION("permuted k and Q orders") {
    auto k = make_grid({4, 3, 2}, true);
    REQUIRE(compare({4, 3, 2}, permute(k, 1), permute(k, 2)));
  }
  SECTION("fallback: grid dimensions do not match the points") {
    auto k = make_grid({4, 2, 2});
    for (auto N : std::vector<std::array<long, 3>>{{2, 4, 2}, {4, 4, 1}, {8, 2, 1}, {4, 2, 1}, {0, 0, 0}, {-4, -2, 2}})
      REQUIRE_FALSE(compare(N, k, k));
  }
  SECTION("fallback: shifted grid, Q Gamma-centred") {
    REQUIRE_FALSE(compare({4, 4, 2}, make_grid({4, 4, 2}, false, {0.5, 0.5, 0.5}), make_grid({4, 4, 2})));
  }
  SECTION("fallback: grid point off by more than the tolerance") {
    auto k = make_grid({3, 3, 1});
    k(4, 0) += 1e-6;   // still within the brute-force match tolerance
    REQUIRE_FALSE(compare({3, 3, 1}, k, make_grid({3, 3, 1})));
  }
  SECTION("fast path rejects incomplete or duplicated lists") {
    nda::array<int, 2> qk(6, 6);
    nda::array<int, 1> qm(6);
    auto k = make_grid({3, 2, 1});
    auto kdup = nda::array<double, 2>(k);
    kdup(5, nda::range::all) = k(4, nda::range::all);
    REQUIRE_FALSE(utils::calculate_Qpt_maps_regular_grid(nda::array<long, 1>{3, 2, 1}, kdup, k, qk, qm));
    auto k4 = make_grid({4, 1, 1});
    nda::array<double, 2> kinc = k4(nda::range(0, 3), nda::range::all);   // 3 of the 4 points
    nda::array<int, 2> qk3(3, 3);
    nda::array<int, 1> qm3(3);
    REQUIRE_FALSE(utils::calculate_Qpt_maps_regular_grid(nda::array<long, 1>{4, 1, 1}, kinc, kinc, qk3, qm3));
    REQUIRE_FALSE(utils::calculate_Qpt_maps_regular_grid(nda::array<long, 1>{3, 1, 1}, kinc, kinc, qk3, qm3));
  }
}

// generate_and_check_qgrid (q list of a k mesh without Gamma) against the k differences of that mesh: q point 0 is q = 0, qk_to_k2(0, k) = k,
// every k difference is in the q list.
TEST_CASE("qgrid_without_gamma", "[utilities][kpoint]") {
  auto world = boost::mpi3::environment::get_world_instance();
  for (auto n : std::vector<std::array<long, 3>>{{2, 4, 4}, {3, 6, 6}, {4, 3, 2}, {1, 1, 5}}) {
    const long nk = n[0] * n[1] * n[2];
    auto k = make_grid(n, false, {0.5, 0, 0});
    nda::array<int, 1> dim = {int(n[0]), int(n[1]), int(n[2])};
    nda::array<double, 2> q(nk, 3);
    utils::generate_and_check_qgrid(dim, q);
    REQUIRE((q(0, 0) == 0.0 and q(0, 1) == 0.0 and q(0, 2) == 0.0));

    nda::array<int, 2> qk(nk, nk);
    nda::array<int, 1> qm(nk);
    utils::calculate_Qpt_maps_bruteforce(world, k, q, qk, qm);   // aborts if a k difference is not in q
    for (long ik = 0; ik < nk; ++ik) REQUIRE(qk(0, ik) == ik);
  }
}

// symmetries_keep_mesh on the 48 operations of the cubic group (signed permutations C of the cartesian axes), written as symm_op
// in the crystal coordinates of a cell: on the cell a1 = (1,0,0), a2 = (-1/2,1/2,0), a3 = (-1/2,0,1/2) all of them keep the mesh
// m x 2m x 2m shifted by (1/2,0,0); on the primitive fcc cell only 12 keep the mesh N^3 shifted by (1/2,1/2,1/2). On a shifted
// mesh that is cubic in the reciprocal axes, the three-fold permutation moves the shift to another axis.
TEST_CASE("symmetries_keep_mesh", "[utilities][kpoint]") {
  struct op_t { nda::stack_array<double, 3, 3> R; };
  // the 48 operations for the cell with the lattice vectors of the rows of A: x' = M x for the crystal k, R = M^T
  auto cubic_ops = [](nda::array<double, 2> const& A) {
    nda::matrix<double> Am = nda::matrix<double>(A);   // x = A k_cart / 2 pi, so M = A C A^{-1}
    nda::matrix<double> Ainv = Am;
    nda::inverse3_in_place(Ainv);
    std::vector<op_t> ops;
    std::array<int, 3> perm = {0, 1, 2};
    do {
      for (int signs = 0; signs < 8; ++signs) {
        nda::matrix<double> C(3, 3);
        C() = 0.0;
        for (int a = 0; a < 3; ++a) C(a, perm[a]) = (signs >> a) % 2 ? -1.0 : 1.0;
        nda::matrix<double> M = Am * nda::matrix<double>(C * Ainv);
        op_t op;
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) op.R(a, b) = M(b, a);
        ops.push_back(op);
      }
    } while (std::next_permutation(perm.begin(), perm.end()));
    return ops;
  };
  auto count = [](std::vector<op_t> const& ops, nda::array<long, 1> const& grid, std::array<long, 3> s) {
    long n = 0;
    for (auto const& op : ops) n += utils::symmetries_keep_mesh(std::vector<op_t>{op}, grid, s);
    return n;
  };

  auto cubic_cell = cubic_ops({{1.0, 0.0, 0.0}, {-0.5, 0.5, 0.0}, {-0.5, 0.0, 0.5}});
  for (long m : {2, 3, 4}) {
    nda::array<long, 1> grid = {m, 2 * m, 2 * m};
    REQUIRE(count(cubic_cell, grid, {1, 0, 0}) == 48);
    REQUIRE(utils::symmetries_keep_mesh(cubic_cell, grid, {1, 0, 0}));
  }
  auto fcc = cubic_ops({{0.0, 0.5, 0.5}, {0.5, 0.0, 0.5}, {0.5, 0.5, 0.0}});
  REQUIRE(count(fcc, {4, 4, 4}, {0, 0, 0}) == 48);
  REQUIRE(count(fcc, {4, 4, 4}, {1, 1, 1}) == 12);
  REQUIRE(not utils::symmetries_keep_mesh(fcc, nda::array<long, 1>{4, 4, 4}, {1, 1, 1}));
  auto sc = cubic_ops({{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}});
  REQUIRE(count(sc, {4, 4, 4}, {1, 1, 1}) == 48);
  REQUIRE(count(sc, {4, 4, 4}, {1, 0, 0}) == 16);   // the operations that keep the x axis
}

// make_tr_pair_map on a permuted 4x4x4 mesh against a direct count: partner is the involution q -> -(q+Q), the fixed
// points (2q = -Q mod 1) are their own representatives, and every other q has exactly one representative
TEST_CASE("make_tr_pair_map", "[utilities][kpoint]") {
  auto k = permute(make_grid({4, 4, 4}, true), 7);
  const long nk = k.shape(0);
  // Q, number of fixed points: Gamma 8 (the TRIM points), (1/4,0,0) none, (1/2,0,0) 8 (q_x = +-1/4, q_y, q_z in {0,1/2})
  for (auto [Q, nfixed] : {std::pair<std::array<double, 3>, long>{{0, 0, 0}, 8},
                           {{0.25, 0, 0}, 0}, {{0.5, 0, 0}, 8}}) {
    nda::array<double, 1> q_vec = {Q[0], Q[1], Q[2]};
    auto pairs = utils::make_tr_pair_map(k, q_vec);
    long nfixed_found = 0;
    for (long iq = 0; iq < nk; ++iq) {
      long p = pairs.partner(iq);
      REQUIRE(utils::wrapped_norm2(k(iq, 0) + k(p, 0) + Q[0], k(iq, 1) + k(p, 1) + Q[1], k(iq, 2) + k(p, 2) + Q[2]) < 1e-12);
      REQUIRE(pairs.partner(p) == iq);
      if (p == iq) ++nfixed_found;
      // the representative of the pair is the smaller index, and rep_index points at it
      REQUIRE(pairs.reps[pairs.rep_index(iq)] == std::min(iq, p));
    }
    REQUIRE(nfixed_found == nfixed);
    REQUIRE(long(pairs.reps.size()) == nfixed + (nk - nfixed) / 2);
    REQUIRE(std::is_sorted(pairs.reps.begin(), pairs.reps.end()));
    REQUIRE(long(pairs.partners.size()) == nk - long(pairs.reps.size()));
  }
}
