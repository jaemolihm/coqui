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
#include <map>
#include <random>
#include <set>
#include <vector>

#include "catch2/catch.hpp"

#include "configuration.hpp"
#include "mpi3/environment.hpp"
#include "utilities/symmetry.hpp"
#include "utilities/tests/p3121_ops.hpp"

namespace {

using utils::test::p3121_ops;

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

// generate_consistent_fft_mesh of a list in which every operation couples one pair of axes (x<->y, y<->z): each pass applies
// every operation, so (10,12,14) becomes (14,14,14) within the pass limit
TEST_CASE("symmetry_fft_mesh_coupled_pairs", "[utilities][symmetry]") {
  std::vector<utils::symm_op> ops;
  for (auto const& perm : {std::array<int, 3>{1, 0, 2}, std::array<int, 3>{0, 2, 1}}) {
    nda::stack_array<double, 3, 3> R;
    nda::stack_array<double, 3> ft;
    R() = 0.0;
    ft() = 0.0;
    for (int i = 0; i < 3; ++i) R(i, perm[i]) = 1.0;
    utils::append_symm_op(ops, R, ft);
  }
  auto mesh = utils::generate_consistent_fft_mesh(nda::array<long, 1>{10, 12, 14}, ops, 1e-6, "test");
  REQUIRE(mesh == nda::array<long, 1>{14, 14, 14});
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

namespace {

// The parts of grids::truncated_g_grid and mf::bz_symm that rotate_orbitals_to_symmetry_image reads, on a given set of
// plane waves of a 12^3 mesh
struct mock_grid {
  nda::stack_array<long, 3> m{12, 12, 12};
  nda::array<long, 1> g2f, f2g;
  auto const& mesh() const { return m; }
  auto const& gv_to_fft() const { return g2f; }
  auto const& fft_to_gv() const { return f2g; }
  long size() const { return g2f.size(); }
};
struct mock_bz {
  nda::array<int, 1> kp_symm;
  nda::array<bool, 1> kp_trev;
};

} // namespace

// rotate_orbitals_to_symmetry_image, D(s,k) = <u_k2 rotated back by s|u_k> with k2 = k R_s^-1: orbitals at
// k = (0,0,1/4) span the little group {E, C3, C3^2} (screws, t = 1/3, 2/3); the orbitals at -k are those of a stored
// operation with t = 1/3 (a 2-fold) or of time reversal. D of every operation is unitary to 1e-12 (round-off), D = 1
// for the stored one. Fails without the factor exp(-2 pi i G2.(t_s - t_s0)).
TEST_CASE("symmetry_dmatrix_phase", "[utilities][symmetry]") {
  auto ops = p3121_ops();
  auto g_index = [](std::array<long, 3> g) {
    return ((((g[0] % 12) + 12) % 12) * 12 + ((g[1] % 12) + 12) % 12) * 12 + ((g[2] % 12) + 12) % 12;
  };
  auto times_Rinv = [&](std::array<long, 3> g, utils::symm_op const& S) {
    std::array<long, 3> o{0, 0, 0};
    for (int j = 0; j < 3; ++j)
      for (int i = 0; i < 3; ++i) o[j] += std::lround(double(g[i]) * S.Rinv(i, j));
    return o;
  };
  // 1. plane waves closed under the operations and G -> -G
  std::set<std::array<long, 3>> set;
  for (long a = -1; a <= 1; ++a)
    for (long b = -1; b <= 1; ++b)
      for (long c = -1; c <= 1; ++c)
        for (auto const& S : ops) {
          auto o = times_Rinv({a, b, c}, S);
          set.insert(o);
          set.insert({-o[0], -o[1], -o[2]});
        }
  std::vector<std::array<long, 3>> G(set.begin(), set.end());
  long ng = G.size();
  mock_grid grid;
  grid.g2f = nda::array<long, 1>(ng);
  grid.f2g = nda::array<long, 1>(12 * 12 * 12);
  grid.f2g() = -1;
  std::map<std::array<long, 3>, long> pos;
  for (long i = 0; i < ng; ++i) {
    grid.g2f(i) = g_index(G[i]);
    grid.f2g(grid.g2f(i)) = i;
    pos[G[i]] = i;
  }
  // u_{S k}(G R^-1) = exp(-2 pi i (G R^-1).t) u_k(G)
  auto rotate = [&](nda::array<ComplexType, 2> const& u, utils::symm_op const& S) {
    nda::array<ComplexType, 2> v(u.shape(0), ng);
    for (long i = 0; i < ng; ++i) {
      auto o = times_Rinv(G[i], S);
      double ph = -2.0 * M_PI * (o[0] * S.translation()(0) + o[1] * S.translation()(1) + o[2] * S.translation()(2));
      v(nda::range::all, pos.at(o)) = ComplexType(std::cos(ph), std::sin(ph)) * u(nda::range::all, i);
    }
    return v;
  };
  // 2. orthonormal orbitals of k spanning the images of a random u under the magnetic little group of k: C3^n u, and
  // conj(S u) with its coefficients at -G for the three 2-folds S (S k = -k)
  std::mt19937 gen(5);
  std::uniform_real_distribution<double> dis(-1.0, 1.0);
  nda::array<ComplexType, 2> u(1, ng);
  for (long i = 0; i < ng; ++i) u(0, i) = ComplexType(dis(gen), dis(gen));
  nda::array<ComplexType, 2> psi0(6, ng);
  for (long a = 0; a < 3; ++a) psi0(a, nda::range::all) = rotate(u, ops[a])(0, nda::range::all);
  for (long a = 3; a < 6; ++a) {
    auto v = rotate(u, ops[a]);
    for (long i = 0; i < ng; ++i) psi0(a, pos.at({-G[i][0], -G[i][1], -G[i][2]})) = std::conj(v(0, i));
  }
  for (long a = 0; a < 6; ++a) {
    for (long b = 0; b < a; ++b) {
      ComplexType s = 0.0;
      for (long i = 0; i < ng; ++i) s += std::conj(psi0(b, i)) * psi0(a, i);
      for (long i = 0; i < ng; ++i) psi0(a, i) -= s * psi0(b, i);
    }
    double n = 0.0;
    for (long i = 0; i < ng; ++i) n += std::norm(psi0(a, i));
    for (long i = 0; i < ng; ++i) psi0(a, i) /= std::sqrt(n);
  }
  nda::array<double, 2> kpts{{0.0, 0.0, 0.25}, {0.0, 0.0, -0.25}};
  memory::unified_array<long, 1> Gout(ng);
  auto dmat = [&](mock_bz const& bz, int is, int k2) {
    nda::array<ComplexType, 2> psi1(6, ng), D(6, 6);
    utils::rotate_orbitals_to_symmetry_image(bz, ops, kpts, &grid, 0, is, k2, psi0, psi1, Gout);
    D() = ComplexType(0.0);
    for (long a = 0; a < 6; ++a)
      for (long b = 0; b < 6; ++b)
        for (long i = 0; i < ng; ++i) D(a, b) += psi1(a, i) * psi0(b, i);
    return D;
  };
  // 3. little group (k2 = k): D(E) = 1, D(C3) and D(C3^2) unitary
  mock_bz bz_little{nda::array<int, 1>{0, 0}, nda::array<bool, 1>{false, false}};
  for (int is = 0; is < 3; ++is) {
    auto D = dmat(bz_little, is, 0);
    REQUIRE(utils::max_unitary_deviation(D) < 1e-12);
  }
  // 4. k2 = -k, stored with a 2-fold s0 = 4 (t = 2/3 along c) or as the time-reversal image
  for (int s0 : {4, 5, 0}) {
    bool trev = (s0 == 0);
    mock_bz bz{nda::array<int, 1>{0, s0}, nda::array<bool, 1>{false, trev}};
    for (int is = 3; is < 6; ++is) {
      auto D = dmat(bz, is, 1);
      INFO("s0 " << s0 << " s " << is << " |D D^+ - 1| " << utils::max_unitary_deviation(D));
      CHECK(utils::max_unitary_deviation(D) < 1e-12);
      if (is == s0) {
        for (long a = 0; a < 6; ++a)
          for (long b = 0; b < 6; ++b) CHECK(std::abs(D(a, b) - ComplexType(a == b ? 1.0 : 0.0)) < 1e-12);
      }
    }
  }
}

// R = [[1,1,0],[0,-1,0],[0,0,1]] couples axes 0 and 1. With r_i = n_i/mesh_i the image of a grid point has
// n'_i = sum_j R_ij (mesh_i/mesh_j) n_j, so the mesh is compatible iff R_ij mesh_i/mesh_j is an integer: (20,10,4) is,
// (10,20,4) is not. transform_r against the direct rotation of r = n/mesh. Exact integers.
TEST_CASE("symmetry_coupled_axes_mesh", "[utilities][symmetry]") {
  utils::symm_op S;
  S.R() = 0.0;
  S.R(0, 0) = 1.0; S.R(0, 1) = 1.0; S.R(1, 1) = -1.0; S.R(2, 2) = 1.0;
  S.Rinv = S.R;   // R R = 1
  S.ft() = 0.0;
  const nda::array<long, 1> good{20, 10, 4}, bad{10, 20, 4};
  REQUIRE_FALSE(utils::is_rotation_compatible_with_fft_mesh(bad, S.R));
  REQUIRE(utils::is_rotation_compatible_with_fft_mesh(good, S.R));
  auto raised = utils::generate_consistent_fft_mesh(bad, std::vector<utils::symm_op>{S}, 1e-6, "test");
  REQUIRE(utils::is_rotation_compatible_with_fft_mesh(raised, S.R));
  auto kept = utils::generate_consistent_fft_mesh(good, std::vector<utils::symm_op>{S}, 1e-6, "test");
  REQUIRE(kept == good);
  auto r = all_points(good);
  utils::transform_r(S, good, r);
  long N0 = good(0), N1 = good(1), N2 = good(2), nbad = 0;
  for (long n = 0; n < N0 * N1 * N2; ++n) {
    std::array<double, 3> x = {double(n / (N1 * N2)) / N0, double((n / N2) % N1) / N1, double(n % N2) / N2};
    std::array<long, 3> m{};
    for (int i = 0; i < 3; ++i) {
      double y = (S.R(i, 0) * x[0] + S.R(i, 1) * x[1] + S.R(i, 2) * x[2]) * double(good(i));
      REQUIRE(std::abs(y - std::round(y)) < 1e-9);
      m[i] = ((std::llround(y) % good(i)) + good(i)) % good(i);
    }
    nbad += (r(n) != (m[0] * N1 + m[1]) * N2 + m[2]);
  }
  REQUIRE(nbad == 0);
}

// An operation of order 4 with R != R^-1 (C4 on the axes y, z, and x + y): the axis x couples to y only, so N_0 = 20,
// N_1 = N_2 = 10 is compatible and N_0 = 10, N_1 = N_2 = 20 is not. In real space transform_r maps the mesh onto S r; in
// reciprocal space transform_k2g (G -> G R^-1) must give the plane wave of G at S^-1 r: exp(2 pi i G_out.r) =
// exp(2 pi i G.S^-1 r) on every grid point, for the G of a box (exact up to round-off, 1e-9).
TEST_CASE("symmetry_coupled_axes_mesh_order_four", "[utilities][symmetry]") {
  utils::symm_op S;
  S.R() = 0.0;
  S.Rinv() = 0.0;
  S.R(0, 0) = 1.0; S.R(0, 1) = 1.0; S.R(1, 2) = -1.0; S.R(2, 1) = 1.0;
  S.Rinv(0, 0) = 1.0; S.Rinv(0, 2) = -1.0; S.Rinv(1, 2) = 1.0; S.Rinv(2, 1) = -1.0;
  S.ft() = 0.0;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double x = 0.0;
      for (int k = 0; k < 3; ++k) x += S.R(i, k) * S.Rinv(k, j);
      REQUIRE(x == (i == j ? 1.0 : 0.0));
    }
  REQUIRE(S.R(2, 1) != S.Rinv(2, 1));
  const nda::array<long, 1> good{20, 10, 10}, bad{10, 20, 20};
  REQUIRE_FALSE(utils::is_rotation_compatible_with_fft_mesh(bad, S.R));
  auto raised = utils::generate_consistent_fft_mesh(bad, std::vector<utils::symm_op>{S}, 1e-6, "test");
  REQUIRE(utils::is_rotation_compatible_with_fft_mesh(raised, S.R));
  REQUIRE(utils::is_rotation_compatible_with_fft_mesh(raised, S.Rinv));
  REQUIRE(utils::generate_consistent_fft_mesh(good, std::vector<utils::symm_op>{S}, 1e-6, "test") == good);

  const long N0 = good(0), N1 = good(1), N2 = good(2), nnr = N0 * N1 * N2;
  auto point = [&](long n) {
    return std::array<double, 3>{double(n / (N1 * N2)) / N0, double((n / N2) % N1) / N1, double(n % N2) / N2};
  };
  auto rinv = all_points(good);
  utils::transform_r(utils::inverse(S), good, rinv);   // index of S^-1 r
  const double tpi = 2.0 * 3.14159265358979323846;
  long nG = 0;
  double worst = 0.0;
  for (long g0 = -2; g0 <= 2; ++g0)
    for (long g1 = -2; g1 <= 2; ++g1)
      for (long g2 = -2; g2 <= 2; ++g2) {
        const std::array<long, 3> G{g0, g1, g2};
        nda::array<long, 1> k{((((g0 + N0) % N0) * N1 + (g1 + N1) % N1) * N2) + (g2 + N2) % N2};
        nda::array<double, 1> Gs = {0.0, 0.0, 0.0};
        utils::transform_k2g(false, S, Gs, good, k);
        const std::array<long, 3> out{k(0) / (N1 * N2), (k(0) / N2) % N1, k(0) % N2};
        for (long n = 0; n < nnr; ++n) {
          auto x = point(n), y = point(rinv(n));
          double a = 0.0, b = 0.0;
          for (int i = 0; i < 3; ++i) {
            a += double(out[i]) * x[i];
            b += double(G[i]) * y[i];
          }
          worst = std::max(worst, std::abs(std::exp(ComplexType(0.0, tpi * a)) - std::exp(ComplexType(0.0, tpi * b))));
        }
        ++nG;
      }
  REQUIRE(nG == 125);
  REQUIRE(worst < 1e-9);
}
