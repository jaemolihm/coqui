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

// Space group operations with fractional translations, on the 6 operations of P3_121 (screw axis: R != R^-1 and
// t = 1/3 != -t, so a wrong sign of t or R in place of R^-1 changes the result). Exact integer arithmetic on grid
// indices unless a tolerance is given.

#include <array>
#include <random>
#include <set>
#include <vector>

#include "catch2/catch.hpp"

#include "configuration.hpp"
#include "mpi3/environment.hpp"
#include "utilities/symmetry.hpp"

namespace {

// P3_121, 3a sites (x,0,1/3), (0,x,2/3), (-x,-x,0): r -> R r + t in crystal coordinates. The list holds ft = -t, as
// the QE and CoQui files do. ft_sign = -1 writes +t into ft instead (the negative control of the convention).
std::vector<utils::symm_op> p3121_ops(double ft_sign = 1.0) {
  struct op_t { std::array<int, 9> R; double t_z; };
  const std::array<op_t, 6> ops = {op_t{{1, 0, 0, 0, 1, 0, 0, 0, 1}, 0.0},
                                   op_t{{0, -1, 0, 1, -1, 0, 0, 0, 1}, 1.0 / 3.0},
                                   op_t{{-1, 1, 0, -1, 0, 0, 0, 0, 1}, 2.0 / 3.0},
                                   op_t{{0, 1, 0, 1, 0, 0, 0, 0, -1}, 0.0},
                                   op_t{{1, -1, 0, 0, -1, 0, 0, 0, -1}, 2.0 / 3.0},
                                   op_t{{-1, 0, 0, -1, 1, 0, 0, 0, -1}, 1.0 / 3.0}};
  std::vector<utils::symm_op> list;
  for (auto const& op : ops) {
    nda::stack_array<double, 3, 3> R;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) R(i, j) = op.R[3 * i + j];
    nda::stack_array<double, 3> ft;
    ft() = 0.0;
    ft(2) = -ft_sign * op.t_z;
    utils::append_symm_op(list, R, ft);
  }
  return list;
}

nda::array<long, 1> all_points(nda::array<long, 1> const& mesh) {
  nda::array<long, 1> r(mesh(0) * mesh(1) * mesh(2));
  for (long n = 0; n < r.size(); ++n) r(n) = n;
  return r;
}

// True if every operation maps the set of the three atoms (x = 1/4, on the mesh) onto itself.
bool maps_atoms_onto_atoms(std::vector<utils::symm_op> const& ops) {
  nda::array<long, 1> mesh{12, 12, 12};
  auto index = [](long a, long b, long c) { return (a * 12 + b) * 12 + c; };
  const std::set<long> atoms = {index(3, 0, 4), index(0, 3, 8), index(9, 9, 0)};
  for (auto const& S : ops) {
    nda::array<long, 1> r(3);
    long p = 0;
    for (long a : atoms) r(p++) = a;
    utils::transform_r(S, mesh, r);
    if (std::set<long>(r.begin(), r.end()) != atoms) return false;
  }
  return true;
}

} // namespace

// append_symm_op + transform_r against the crystal: r -> R r - ft maps the atoms of P3_121 onto atoms, +ft does not
// (negative control), and t = 0 does not.
TEST_CASE("symmetry_translation_convention", "[utilities][symmetry]") {
  auto ops = p3121_ops();
  REQUIRE(ops.size() == 6);
  REQUIRE(utils::has_translation(ops));
  REQUIRE(maps_atoms_onto_atoms(ops));
  REQUIRE_FALSE(maps_atoms_onto_atoms(p3121_ops(-1.0)));
  for (auto& S : ops) S.ft() = 0.0;
  REQUIRE_FALSE(utils::has_translation(ops));
  REQUIRE_FALSE(maps_atoms_onto_atoms(ops));
}

// append_symm_op rounds ft to k/12 (a QE ft with a position error of 4e-7) and keeps the identity first
TEST_CASE("symmetry_append_symm_op", "[utilities][symmetry]") {
  nda::stack_array<double, 3, 3> E, C2;
  E() = 0.0;
  C2() = 0.0;
  for (int i = 0; i < 3; ++i) { E(i, i) = 1.0; C2(i, i) = (i == 2 ? 1.0 : -1.0); }
  nda::stack_array<double, 3> ft{0.0, 0.0, -0.3333337}, zero{0.0, 0.0, 0.0};
  std::vector<utils::symm_op> ops;
  REQUIRE_FALSE(utils::append_symm_op(ops, C2, ft));
  REQUIRE(utils::append_symm_op(ops, E, zero));
  REQUIRE(ops.size() == 2);
  REQUIRE(ops[0].R(0, 0) == 1.0);
  REQUIRE(ops[1].ft(2) == -4.0 / 12.0);
  REQUIRE(ops[1].translation()(2) == 4.0 / 12.0);
}

// inverse(S) undoes S on every grid point, and S_a S_b equals the operation of the product table modulo the lattice.
// Fails for {R^-1, R, ft} as inverse.
TEST_CASE("symmetry_inverse_and_products", "[utilities][symmetry]") {
  auto ops = p3121_ops();
  nda::array<long, 1> mesh{12, 12, 12};
  auto r0 = all_points(mesh);
  auto product = utils::symm_product_table(ops);
  for (long a = 0; a < 6; ++a) {
    nda::array<long, 1> r(r0);
    utils::transform_r(ops[a], mesh, r);
    utils::transform_r(utils::inverse(ops[a]), mesh, r);
    REQUIRE(r == r0);
    for (long b = 0; b < 6; ++b) {
      nda::array<long, 1> ab(r0), c(r0);
      utils::transform_r(ops[b], mesh, ab);
      utils::transform_r(ops[a], mesh, ab);
      utils::transform_r(ops[product(a, b)], mesh, c);
      REQUIRE(ab == c);
    }
  }
}

// partition_irreducible_r_grid with screw operations (its own closure and order checks abort on failure), and the orbit
// of a general grid point has 6 members
TEST_CASE("symmetry_r_grid_partition", "[utilities][symmetry]") {
  auto& world = boost::mpi3::environment::get_world_instance();
  auto ops = p3121_ops();
  nda::array<long, 1> mesh{12, 12, 12};
  auto sets = utils::partition_irreducible_r_grid(world, mesh, ops, nda::array<long, 1>());
  long n = 0;
  for (auto const& s : sets) n += s.size();
  REQUIRE(n == 12 * 12 * 12);
  std::set<long> orbit;
  for (auto const& S : ops) {
    nda::array<long, 1> r{(1 * 12 + 2) * 12 + 5};
    utils::transform_r(S, mesh, r);
    orbit.insert(r(0));
  }
  REQUIRE(orbit.size() == 6);
}

// generate_consistent_fft_mesh raises the mesh until mesh_i t_i is an integer, for the operations and their inverses
TEST_CASE("symmetry_fft_mesh_translations", "[utilities][symmetry]") {
  auto ops = p3121_ops();
  for (bool inverse : {false, true}) {
    auto mesh = utils::generate_consistent_fft_mesh(nda::array<long, 1>{10, 10, 10}, ops, 1e-6, "test", inverse);
    for (auto const& S : ops) {
      auto t = (inverse ? utils::inverse(S) : S).translation();
      for (int i = 0; i < 3; ++i) REQUIRE(std::abs(mesh(i) * t(i) - std::round(mesh(i) * t(i))) < 1e-10);
    }
    REQUIRE(mesh == nda::array<long, 1>{10, 10, 12});
  }
}

// transform_k2g + translation_phases, as the orbital readers use them: for random coefficients u(G) on a G sphere,
// the coefficients moved to G_out = sg (G R^-1) and multiplied by the phase (before the final conjugation of a
// time-reversal point) give u(S^-1 r), resp. conj(u(S^-1 r)), at every point of a 12^3 mesh. Direct sums; 1e-12 is
// their round-off. Without the phase the defect is O(1) for the operations with a translation.
TEST_CASE("symmetry_plane_wave_phase", "[utilities][symmetry]") {
  auto ops = p3121_ops();
  nda::stack_array<long, 3> mesh{12, 12, 12};
  auto index = [](long m0, long m1, long m2) { return (((m0 + 12) % 12) * 12 + (m1 + 12) % 12) * 12 + (m2 + 12) % 12; };
  std::vector<std::array<long, 3>> G;
  for (long a = -2; a <= 2; ++a)
    for (long b = -2; b <= 2; ++b)
      for (long c = -2; c <= 2; ++c) G.push_back({a, b, c});
  long ng = G.size();
  std::mt19937 gen(3);
  std::uniform_real_distribution<double> dis(-1.0, 1.0);
  nda::array<ComplexType, 1> u(ng);
  for (long i = 0; i < ng; ++i) u(i) = ComplexType(dis(gen), dis(gen)) / std::sqrt(double(ng));
  auto signed_m = [](long n) {
    std::array<long, 3> m = {n / 144, (n / 12) % 12, n % 12};
    for (auto& v : m) if (v > 6) v -= 12;
    return m;
  };
  auto value = [&](nda::array<long, 1> const& g, nda::array<ComplexType, 1> const& c, long r) {
    auto rr = signed_m(r);
    ComplexType s = 0.0;
    for (long i = 0; i < ng; ++i) {
      auto m = signed_m(g(i));
      double ph = 2.0 * M_PI * double(m[0] * rr[0] + m[1] * rr[1] + m[2] * rr[2]) / 12.0;
      s += c(i) * ComplexType(std::cos(ph), std::sin(ph));
    }
    return s;
  };
  nda::array<long, 1> g0(ng);
  for (long i = 0; i < ng; ++i) g0(i) = index(G[i][0], G[i][1], G[i][2]);
  nda::stack_array<double, 3> Gs{0.0, 0.0, 0.0};
  for (auto const& S : ops) {
    for (bool trev : {false, true}) {
      nda::array<long, 1> g(g0), Sinv_r(12 * 12 * 12);
      utils::transform_k2g(trev, S, Gs, mesh, g);
      nda::array<ComplexType, 1> X(ng), c(ng), c_nophase(ng);
      utils::translation_phases(S.translation(), mesh, g, X);
      for (long i = 0; i < ng; ++i) {
        ComplexType x = trev ? std::conj(X(i)) : X(i);
        c(i) = u(i) * x;
        c_nophase(i) = u(i);
        if (trev) { c(i) = std::conj(c(i)); c_nophase(i) = std::conj(c_nophase(i)); }
      }
      for (long r = 0; r < Sinv_r.size(); ++r) Sinv_r(r) = r;
      utils::transform_r(utils::inverse(S), mesh, Sinv_r);
      double err = 0.0, err_nophase = 0.0;
      for (long r = 0; r < Sinv_r.size(); r += 17) {
        ComplexType ref = value(g0, u, Sinv_r(r));
        if (trev) ref = std::conj(ref);
        err = std::max(err, std::abs(value(g, c, r) - ref));
        err_nophase = std::max(err_nophase, std::abs(value(g, c_nophase, r) - ref));
      }
      INFO("error " << err << ", without the phase " << err_nophase);
      CHECK(err < 1e-12);
      if (utils::has_translation(S)) CHECK(err_nophase > 0.1);
    }
  }
}
