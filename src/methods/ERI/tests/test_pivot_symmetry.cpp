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

#include <chrono>
#include <iostream>
#include <numbers>
#include <random>
#include <set>

#include "utilities/test_common.hpp"
#include "utilities/mpi_context.h"
#include "mean_field/MF.hpp"
#include "mean_field/default_MF.hpp"
#include "grids/g_grids.hpp"
#include "methods/ERI/pivot_symmetry.hpp"
#include "methods/ERI/response_stars.hpp"
#include "utilities/test_common.hpp"
#include "methods/ERI/little_group_basis.hpp"
#include "methods/ERI/lr_w_leg.hpp"
#include "numerics/fft/nda.hpp"
#include "numerics/fft/fft_kR.hpp"
#include "methods/tests/test_common.hpp"
#include "methods/ERI/tests/star_mock.hpp"
#include "utilities/tests/p3121_ops.hpp"

namespace bdft_tests {
using namespace methods;

// C4 rotation group in crystal coordinates of a square lattice: R^g with R = [[0,-1],[1,0]], Rinv = R^T, no translation.
static std::vector<utils::symm_op> c4_symm_list() {
  std::vector<utils::symm_op> symm_list(4);
  double Rg[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (long g = 0; g < 4; ++g) {
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) { symm_list[g].R(a, b) = Rg[a][b]; symm_list[g].Rinv(a, b) = Rg[b][a]; }
    symm_list[g].ft = 0.0;
    // Rg <- R1 Rg with R1 = [[0,-1,0],[1,0,0],[0,0,1]]
    double next[3][3] = {{-Rg[1][0], -Rg[1][1], -Rg[1][2]}, {Rg[0][0], Rg[0][1], Rg[0][2]}, {Rg[2][0], Rg[2][1], Rg[2][2]}};
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) Rg[a][b] = next[a][b];
  }
  return symm_list;
}

// make_pair_orbit_maps on the 16 pivots of a 4x4x1 mesh under the C4 rotation group (grid
// coordinates (a, b) -> Rinv^T (a, b), the same set of maps as Rinv (a, b) of the group): for every pair (P, Q) the operation pair_op maps it onto its representative reps[pair_rep],
// the representative is the smallest pair of the orbit, and the number of representatives is the Burnside count
// (1/4) sum_g |Fix_g|^2 = (16^2 + 2^2 + 4^2 + 2^2) / 4 = 70.
TEST_CASE("pair_orbit_maps_c4", "[pivot_symmetry]") {
  const long n = 4, Np = n * n, nsym = 4;
  // 1. C4 operations
  auto symm_list = c4_symm_list();
  // 2. pivots = every mesh point (a, b, 0), operation permutations from Rinv^T r
  pivot_symmetry_t ps;
  ps.mesh = nda::array<long, 1>{n, n, 1};
  ps.pivots = nda::array<long, 1>(Np);
  for (long P = 0; P < Np; ++P) ps.pivots(P) = P;
  ps.op_perm = nda::array<long, 2>(nsym, Np);
  for (long g = 0; g < nsym; ++g)
    for (long P = 0; P < Np; ++P) {
      long a = P / n, b = P % n;
      long ia = 0, ib = 0;
      for (int c = 0; c < 3; ++c) {
        double y = symm_list[g].Rinv(0, c) * a + symm_list[g].Rinv(1, c) * b;
        long yi = ((std::llround(y) % n) + n) % n;
        if (c == 0) ia = yi; else if (c == 1) ib = yi;
      }
      ps.op_perm(g, P) = ia * n + ib;
    }
  nda::array<double, 2> x_crys = {{0.25, 0.0, 0.0}, {0.5, 0.25, 0.0}};
  nda::array<long, 1> kp_grid{n, n, 1};

  auto m = make_pair_orbit_maps(ps, symm_list, x_crys, kp_grid, 0, Np, 0, Np);

  // 3. every pair maps onto its representative, which is the smallest key of its orbit
  REQUIRE(m.reps.size() == 70);
  for (long P = 0; P < Np; ++P)
    for (long Q = 0; Q < Np; ++Q) {
      int g = m.pair_op(P, Q);
      auto [rP, rQ] = m.reps[m.pair_rep(P, Q)];
      REQUIRE(ps.op_perm(g, P) == rP);
      REQUIRE(ps.op_perm(g, Q) == rQ);
      for (long h = 0; h < nsym; ++h)
        REQUIRE(rP * Np + rQ <= ps.op_perm(h, P) * Np + ps.op_perm(h, Q));
    }
}

// The n x n mesh of pivots (a, b, 0) with the permutation pi_g(P) = index of Rinv_g r_P of every operation of symm_list.
static pivot_symmetry_t square_mesh_pivots(long n, std::vector<utils::symm_op> const& symm_list) {
  long Np = n * n, nsym = symm_list.size();
  pivot_symmetry_t ps;
  ps.mesh = nda::array<long, 1>{n, n, 1};
  ps.pivots = nda::array<long, 1>(Np);
  for (long P = 0; P < Np; ++P) ps.pivots(P) = P;
  ps.op_perm = nda::array<long, 2>(nsym, Np);
  for (long g = 0; g < nsym; ++g)
    for (long P = 0; P < Np; ++P) {
      long a = P / n, b = P % n, ia = 0, ib = 0;
      for (int c = 0; c < 3; ++c) {
        double y = symm_list[g].Rinv(c, 0) * a + symm_list[g].Rinv(c, 1) * b;   // Rinv r_P, as pivot_images
        long yi = ((std::llround(y) % n) + n) % n;
        if (c == 0) ia = yi; else if (c == 1) ib = yi;
      }
      ps.op_perm(g, P) = ia * n + ib;
    }
  return ps;
}

// Compare split-tile representatives with a direct enumeration of the local
// intersection of each C4 orbit. A non-square cut crosses many orbit boundaries.
TEST_CASE("response_pairs_split_tile", "[pivot_symmetry]") {
  auto ops = c4_symm_list();
  auto ps = square_mesh_pivots(4, ops);
  nda::array<double,2> pts = {{0.25,0.,0.}, {0.5,0.25,0.}};
  nda::array<long,1> grid{4,4,1};
  auto m = make_pair_orbit_maps(ps, ops, pts, grid, 1, 12, 3, 9, {}, true);
  for (long p = 1; p < 13; ++p)
    for (long q = 3; q < 12; ++q) {
      long best = p * 16 + q;
      for (long g = 0; g < 4; ++g) {
        auto a = ps.op_perm(g,p), b = ps.op_perm(g,q);
        if (a >= 1 && a < 13 && b >= 3 && b < 12) best = std::min(best, 16*a + b);
      }
      auto [i,j] = m.reps[m.pair_rep(p-1,q-3)];
      REQUIRE((i+1)*16 + j+3 == best);
    }
}

// mirror_pair_selected on all pivot pairs of a 4x4x1 mesh under C4 and under C4 with the reflections, against a direct
// enumeration of the orbits: exactly one of (P,Q), (Q,P) is computed, both if one orbit holds them, and the images of a pair
// under the group agree.
TEST_CASE("mirror_pair_rule", "[pivot_symmetry]") {
  auto c4 = c4_symm_list();
  auto ps = square_mesh_pivots(4, c4);
  const long Np = 16;
  // C4v: the permutations of C4 and their products with the reflection (a, b) -> (b, a)
  nda::array<long, 2> c4v(8, Np);
  for (long g = 0; g < 4; ++g)
    for (long P = 0; P < Np; ++P) {
      c4v(g, P) = ps.op_perm(g, P);
      c4v(g + 4, P) = ps.op_perm(g, (P % 4) * 4 + P / 4);
    }
  for (auto const& perm : {ps.op_perm, c4v}) {
    long both = 0;
    for (long P = 0; P < Np; ++P)
      for (long Q = 0; Q < Np; ++Q) {
        bool same_orbit = false;
        for (long g = 0; g < perm.extent(0); ++g) same_orbit = same_orbit || (perm(g, P) == Q && perm(g, Q) == P);
        const bool sel = mirror_pair_selected(perm, P, Q), mirror = mirror_pair_selected(perm, Q, P);
        REQUIRE((same_orbit ? sel && mirror : sel != mirror));
        both += sel && mirror;
        for (long g = 0; g < perm.extent(0); ++g) REQUIRE(mirror_pair_selected(perm, perm(g, P), perm(g, Q)) == sel);
      }
    REQUIRE(both >= Np);
    REQUIRE(both < Np * Np / 2);
  }
}

// Compare the theta tables of make_pair_orbit_maps on a tile with the matching slice of the full build, exactly: the phases are evaluated
// only at the pivots of the tile and their images. (make_little_group_projector: exact theta check in the blockwise little-group projection test.)
TEST_CASE("pair_orbit_phases_tile_equals_full_slice", "[pivot_symmetry]") {
  auto ops = c4_symm_list();
  auto ps = square_mesh_pivots(4, ops);
  nda::array<double,2> pts = {{0.25,0.,0.}, {0.5,0.25,0.}, {0.5,0.,0.}, {0.,0.,0.}};
  nda::array<long,1> grid{4,4,1};
  long P0 = 1, NP = 11, Q0 = 3, NQ = 6;
  auto full = make_pair_orbit_maps(ps, ops, pts, grid, 0, 16, 0, 16);
  auto tile = make_pair_orbit_maps(ps, ops, pts, grid, P0, NP, Q0, NQ, {}, true);
  long nbad = 0;
  for (long g = 0; g < 4; ++g)
    for (long ix = 0; ix < 4; ++ix) {
      for (long iP = 0; iP < NP; ++iP) nbad += tile.theta_P(g, ix, iP) != full.theta_P(g, ix, P0 + iP);
      for (long iQ = 0; iQ < NQ; ++iQ) nbad += tile.theta_Q_conj(g, ix, iQ) != full.theta_Q_conj(g, ix, Q0 + iQ);
    }
  REQUIRE(nbad == 0);
}

// Compare stars of a z-reflection with hand-enumerated fixed points and one
// doublet reached by the reflection. A fixed point counts once, including at the zone boundary.
TEST_CASE("mesh_stars_reflection", "[pivot_symmetry]") {
  auto ops = c4_symm_list();
  ops.resize(2);
  ops[1] = ops[0];
  ops[1].R(2,2) = ops[1].Rinv(2,2) = -1;
  nda::array<double,2> pts = {{0.,0.,0.},{0.,0.,0.25},{0.,0.,0.50},{0.,0.,0.75}};
  mesh_stars stars(pts, ops, {0., 0., 0.}, {}, false);
  REQUIRE(stars.representatives.size() == 3);
  REQUIRE(stars.target.size() == 6);
  REQUIRE(stars.target[4] == 0);
  REQUIRE(stars.target[5] == 2);
  REQUIRE(stars.operation[4] == 1);
  REQUIRE(stars.rep(3) == 1);
  REQUIRE(stars.operation[3] == 1);
  REQUIRE(stars.star_size[1] == 2);
  REQUIRE(stars.star_size[2] == 1);
  REQUIRE(stars.star_size[3] == 0);
}

// Compare pure TR stars to explicit ±k pairs. Fixed points are counted once
// but their antiunitary stabilizer is still checked, even for operation zero.
TEST_CASE("mesh_stars_time_reversal", "[pivot_symmetry]") {
  auto ops = c4_symm_list();
  ops.resize(1);
  nda::array<double,2> pts = {{0.,0.,0.},{0.,0.,0.25},{0.,0.,0.50},{0.,0.,0.75}};
  mesh_stars spatial(pts, ops, {0., 0., 0.}, {}, false);
  mesh_stars magnetic(pts, ops, {0., 0., 0.});
  REQUIRE(spatial.representatives.size() == 4);
  REQUIRE(magnetic.representatives.size() == 3);
  REQUIRE(magnetic.rep(3) == 1);
  REQUIRE(magnetic.anti[3]);
  REQUIRE(magnetic.star_size[1] == 2);
  REQUIRE(magnetic.target.size() == 6);
  REQUIRE(magnetic.anti[4]);
  REQUIRE(magnetic.target[4] == 0);
  REQUIRE(magnetic.anti[5]);
  REQUIRE(magnetic.target[5] == 2);
}

// Compare physical-to-compact q slots against a mesh in which the first
// doublet precedes the final representative, for spatial and magnetic stars.
TEST_CASE("mesh_stars_compact_W", "[pivot_symmetry]") {
  auto ops = c4_symm_list();
  ops.resize(2);
  ops[1] = ops[0];
  ops[1].R(2,2) = ops[1].Rinv(2,2) = -1;
  nda::array<double,2> pts = {{0.,0.,0.},{0.,0.,0.25},{0.,0.,0.75},{0.,0.,0.50}};
  mesh_stars spatial(pts, ops, {0., 0., 0.}, {}, false);
  ops.resize(1);
  mesh_stars magnetic(pts, ops, {0., 0., 0.});
  const std::vector<long> slots{0,1,1,2};
  REQUIRE(spatial.slot == slots);
  REQUIRE(magnetic.slot == slots);
  REQUIRE(spatial.operation[2] == 1);
  REQUIRE(magnetic.anti[2]);
  for (long i = 0; i < 4; ++i) {
    REQUIRE(spatial.representatives[spatial.slot[i]] == spatial.rep(i));
    REQUIRE(magnetic.representatives[magnetic.slot[i]] == magnetic.rep(i));
  }
}

// ---- Response stars at Q != 0 with complex characters -------------------------------------------------------------------
// Synthetic kernels on the full n x n x 1 pivot grid of an n x n x 1 k mesh, built on real-space points without use of the
// star law (docs prototype check_star_law_q.py):
//   A(r+R, r'+R) = e^{iQ·R} A(r,r'),  A(S r, S r') = chi(S)^* A(r,r') for S in H (SQ = Q+G),  A(r,r') = eta A(r',r),
//   A(k)_{PQ} = Σ_R e^{ik·R} A(r_P, r_Q+R) = [X(k+Q) M(k) X(k)^†]_{PQ}.
// The orbitals X(k) are random unitary (nbnd = Np), so M(k) = X(k+Q)^† A(k) X(k) and every sewing fit is exact.

// Mean field and THC with the members that response_stars, response_pairs and lift_response_pairs read
struct star_case {
  star_mock_thc thc;
  std::vector<utils::symm_op> ops;
  std::array<double, 3> Q;
  star_character character;
  nda::array<ComplexType, 3> A;   // (k, P, Q) dense kernel
  nda::array<ComplexType, 3> M;   // (k, n, m) its band matrices
};

// chi(ops[g]) = exp(2 pi i j g / |H|) for the cyclic group ops = {S^g}. real: A(r,r') is replaced by its real part, so that
// A(-k) = A(k)^* (at Q = 0, j = 0, eta = 1 the law of the unperturbed G: A(k) Hermitian, A(R) real). n3: points of the third
// direction of the pivot grid and k mesh (the ops act in the first two).
static star_case make_star_case(std::vector<utils::symm_op> const& ops, long n, std::array<double, 3> const& Q, long j, int eta,
                                bool real = false, long n3 = 1) {
  const long np = n * n * n3, nk = n * n * n3, ng = ops.size();
  const double tpi = 2.0 * std::numbers::pi;
  std::mt19937 gen(11);
  std::normal_distribution<double> dist;
  auto mf = std::make_shared<star_mock_mf>();
  mf->grid = nda::array<long, 1>{n, n, n3};
  mf->nb = np;
  mf->kpts = nda::array<double, 2>(nk, 3);
  for (long k = 0; k < nk; ++k) {
    mf->kpts(k, 0) = double(k / (n * n3)) / n;
    mf->kpts(k, 1) = double(k / n3 % n) / n;
    mf->kpts(k, 2) = double(k % n3) / n3;
  }
  auto points = nda::array<long, 1>(np);
  for (long P = 0; P < np; ++P) points(P) = P;
  nda::array<ComplexType, 3> orb(nk, np, np);
  for (long k = 0; k < nk; ++k) orb(k, nda::ellipsis{}) = random_unitary(np, gen);
  star_case c{{utils::make_unit_test_mpi_context(), mf, orb, points, {mf->grid}}, ops, Q, {}, {}, {}};
  c.character.eta = eta;
  for (long g = 0; g < ng; ++g) c.character.chi.push_back(std::exp(ComplexType(0.0, tpi * double(j * g) / double(ng))));

  // 1. periodic parts of the Bloch functions of momenta k+Q (u) and k (v)
  nda::array<ComplexType, 2> u(nk, np), v(nk, np);
  for (auto& x : u) x = ComplexType(dist(gen), dist(gen));
  for (auto& x : v) x = ComplexType(dist(gen), dist(gen));
  auto wrap = [](long a, long m) { return ((a % m) + m) % m; };
  auto cell = [&](std::array<long, 3> x) { return (wrap(x[0], n) * n + wrap(x[1], n)) * n3 + wrap(x[2], n3); };
  auto psi = [&](nda::array<ComplexType, 2> const& f, long k, std::array<double, 3> const& shift, std::array<long, 3> x) {
    const double phase = tpi * ((c.thc.mf->kpts(k, 0) + shift[0]) * double(x[0]) / double(n) +
                                (c.thc.mf->kpts(k, 1) + shift[1]) * double(x[1]) / double(n) +
                                (c.thc.mf->kpts(k, 2) + shift[2]) * double(x[2]) / double(n3));
    return std::exp(ComplexType(0.0, phase)) * f(k, cell(x));
  };
  // grid point S x, S = ops[g] acting on crystal coordinates
  auto rotate = [&](long g, std::array<long, 3> x) {
    auto const& R = ops[g].R;
    auto const t = ops[g].translation();
    return std::array<long, 3>{std::lround(R(0, 0) * x[0] + R(0, 1) * x[1] + double(n) * t(0)),
                               std::lround(R(1, 0) * x[0] + R(1, 1) * x[1] + double(n) * t(1)),
                               x[2] + std::lround(double(n3) * t(2))};
  };
  // Σ_k psi_{k+Q}(x) psi_k(y)^*
  auto A0 = [&](std::array<long, 3> x, std::array<long, 3> y) {
    ComplexType s = 0.0;
    for (long k = 0; k < nk; ++k) s += psi(u, k, Q, x) * std::conj(psi(v, k, {0., 0., 0.}, y));
    return s;
  };
  // 2. A(r_P, r_Q' + R) as the group average, then A(k) = Σ_R e^{ik·R} A(R)
  c.A = nda::array<ComplexType, 3>::zeros({nk, np, np});
  for (long P = 0; P < np; ++P)
    for (long Qp = 0; Qp < np; ++Qp)
      for (long R = 0; R < nk; ++R) {
        const std::array<long, 3> cells{R / (n * n3), R / n3 % n, R % n3};
        const std::array<long, 3> x{P / (n * n3), P / n3 % n, P % n3},
            y{Qp / (n * n3) + n * cells[0], Qp / n3 % n + n * cells[1], Qp % n3 + n3 * cells[2]};
        ComplexType a = 0.0;
        for (long g = 0; g < ng; ++g)
          a += c.character.chi[g] * (A0(rotate(g, x), rotate(g, y)) + double(eta) * A0(rotate(g, y), rotate(g, x)));
        a /= double(ng);
        if (real) a = a.real();
        for (long k = 0; k < nk; ++k)
          c.A(k, P, Qp) += std::exp(ComplexType(0.0, tpi * (c.thc.mf->kpts(k, 0) * double(cells[0]) +
                                                           c.thc.mf->kpts(k, 1) * double(cells[1]) +
                                                           c.thc.mf->kpts(k, 2) * double(cells[2])))) * a;
      }
  // 3. M(k) = X(k+Q)^† A(k) X(k)
  c.M = nda::array<ComplexType, 3>(nk, np, np);
  nda::array<long, 1> kpq(nk);
  utils::calculate_kpq_map(c.thc.mf->kpts, nda::array<double, 1>{Q[0], Q[1], Q[2]}, kpq);
  nda::array<ComplexType, 2> tmp(np, np);
  for (long k = 0; k < nk; ++k) {
    nda::blas::gemm(ComplexType(1), c.A(k, nda::ellipsis{}), c.thc.orb(k, nda::ellipsis{}), ComplexType(0), tmp);
    nda::blas::gemm(ComplexType(1), nda::dagger(c.thc.orb(kpq(k), nda::ellipsis{})), tmp, ComplexType(0), c.M(k, nda::ellipsis{}));
  }
  return c;
}

// The (group, mesh, Q, chi, eta) cases: C4 at Q = 0 and M = (1/2,1/2) (SQ = Q+G), C3 at Q = 0 and K = (1/3,1/3); every
// character (complex ones included) and eta = ±1. At M and K, G != 0 and e^{iQ·L_P} != 1 for some (S, P).
static void for_star_cases(auto const& f) {
  struct mesh_case { std::vector<utils::symm_op> ops; long n; std::array<double, 3> Q; };
  for (auto const& m : {mesh_case{c4_symm_list(), 4, {0., 0., 0.}}, mesh_case{c4_symm_list(), 4, {0.5, 0.5, 0.}},
                        mesh_case{c3_symm_list(), 3, {0., 0., 0.}}, mesh_case{c3_symm_list(), 3, {1. / 3., 1. / 3., 0.}}})
    for (long j = 0; j < long(m.ops.size()); ++j)
      for (int eta : {1, -1}) {
        auto c = make_star_case(m.ops, m.n, m.Q, j, eta);
        const std::string name = "|H| " + std::to_string(m.ops.size()) + " Q " + std::to_string(m.Q[0]) + " j " + std::to_string(j) +
                                 " eta " + std::to_string(eta);
        f(c, name);
      }
}

// phase_Q(g,P) of response_stars against e^{iQ·L_P}, L_P = floor(R^-1 (r_P - t)) from the pivot coordinates r_P in
// [0,1), for operations with a translation: P3_121 (t_z = 1/3, 2/3) at reciprocal lattice vectors Q (the phases are
// ones), and its C3 screws at Q = (0,0,1/3) and (1/3,1/3,0), which they keep. The phase e^{iy·r_P}/e^{iQ·r_π(P)} of
// the point Q differs by e^{iy·t}, y = Q + G.
TEST_CASE("response_stars_phase_Q_translation", "[pivot_symmetry]") {
  const auto p3121 = utils::test::p3121_ops();
  const std::vector<utils::symm_op> c3(p3121.begin(), p3121.begin() + 3);
  struct phase_case { std::vector<utils::symm_op> ops; std::array<double, 3> Q; };
  const long n = 3, n3 = 3;
  for (auto const& m : {phase_case{p3121, {0., 0., 1.}}, phase_case{p3121, {1., -1., 1.}},
                        phase_case{c3, {0., 0., 1. / 3.}}, phase_case{c3, {1. / 3., 1. / 3., 0.}}}) {
    auto c = make_star_case(m.ops, n, {0., 0., 0.}, 0, 1, /*real=*/false, n3);
    response_stars stars(c.thc.context->comm, c.thc, m.ops, m.Q);
    double error = 0.0;
    for (long g = 0; g < long(m.ops.size()); ++g) {
      auto const t = m.ops[g].translation();
      for (long P = 0; P < n * n * n3; ++P) {
        const std::array<double, 3> r = {double(P / (n * n3)) / n, double(P / n3 % n) / n, double(P % n3) / n3};
        double QL = 0.0;
        for (int a = 0; a < 3; ++a) {
          double x = 0.0;
          for (int b = 0; b < 3; ++b) x += m.ops[g].Rinv(a, b) * (r[b] - t(b));
          QL += m.Q[a] * std::floor(x + 1e-8);
        }
        error = std::max(error, std::abs(stars.phase_Q(g, P) - std::exp(ComplexType(0.0, 2.0 * std::numbers::pi * QL))));
      }
    }
    app_log(2, "response_stars_phase_Q_translation: Q = ({}, {}, {}), max error {:.3e}", m.Q[0], m.Q[1], m.Q[2], error);
    CHECK(error < 1e-12);
  }
}

// Compare the members of the stars at Q != 0 with their defining map: k_i = k_rep Rinv (unitary) or -k_rep Rinv - Q
// (transpose member) modulo G; the star sizes add up to the mesh and every (op, transpose) with k_i = k is listed once.
TEST_CASE("mesh_stars_finite_Q", "[pivot_symmetry]") {
  auto ops = c3_symm_list();
  nda::array<double, 2> pts(9, 3);
  for (long k = 0; k < 9; ++k) { pts(k, 0) = double(k / 3) / 3; pts(k, 1) = double(k % 3) / 3; pts(k, 2) = 0; }
  const std::array<double, 3> Q{1. / 3., 1. / 3., 0.};
  mesh_stars stars(pts, ops, Q);
  auto maps = [&](long from, long g, bool anti, long to) {
    for (int a = 0; a < 3; ++a) {
      double y = 0;
      for (int b = 0; b < 3; ++b) y += pts(from, b) * ops[g].Rinv(b, a);
      if (anti) y = -y - Q[a];
      if (std::abs(y - pts(to, a) - std::round(y - pts(to, a))) > 1e-8) return false;
    }
    return true;
  };
  for (long i = 0; i < long(stars.target.size()); ++i)
    REQUIRE(maps(stars.rep(stars.target[i]), stars.operation[i], stars.anti[i], stars.target[i]));
  double total = 0;
  for (long k : stars.representatives) {
    total += stars.star_size[k];
    long nstab = 0, nlisted = 0;
    for (long g = 0; g < 3; ++g)
      for (bool anti : {false, true}) nstab += maps(k, g, anti, k);
    for (long i = 9; i < long(stars.target.size()); ++i) nlisted += (stars.target[i] == k);
    REQUIRE(nlisted == nstab - 1);
  }
  REQUIRE(std::abs(total - 9) < 1e-12);
}

// Compare response_stars::rotate (left and right sewing, through defect) with the band matrices M(k) of the dense kernel on
// every member and stabilizer, and project_little_group: it leaves M on the representatives unchanged and turns random
// matrices into invariant ones (defect of the projection of its own output).
TEST_CASE("response_stars_star_law", "[pivot_symmetry]") {
  double worst_member = 0, worst_keep = 0, worst_idem = 0;
  for_star_cases([&](star_case& c, std::string const& name) {
    auto& mpi = *c.thc.context;
    response_stars stars(mpi.comm, c.thc, c.ops, c.Q);
    const long nk = stars.k.rep.size(), nr = stars.k.representatives.size(), nb = c.thc.Np();
    nda::array<ComplexType, 4> full(1, nk, nb, nb);
    full(0, nda::ellipsis{}) = c.M;
    const double d = stars.defect(mpi.comm, full, c.character);
    auto slots = math::shm::make_shared_array<nda::array_view<ComplexType, 3>>(mpi, {nr, nb, nb});
    if (mpi.node_comm.root())
      for (long s = 0; s < nr; ++s) slots.local()(s, nda::ellipsis{}) = c.M(stars.k.representatives[s], nda::ellipsis{});
    slots.node_sync();
    const double keep = stars.project_little_group(mpi, slots, c.character);
    slots.node_sync();
    if (mpi.node_comm.root()) {
      std::mt19937 gen(3);
      std::normal_distribution<double> dist;
      for (auto& x : slots.local()) x = ComplexType(dist(gen), dist(gen));
    }
    slots.node_sync();
    stars.project_little_group(mpi, slots, c.character);
    const double idem = stars.project_little_group(mpi, slots, c.character);
    app_log(2, "response_stars_star_law {}: members {:.3e}, projection of M {:.3e}, of a projected random {:.3e}", name, d, keep, idem);
    worst_member = std::max(worst_member, d);
    worst_keep = std::max(worst_keep, keep);
    worst_idem = std::max(worst_idem, idem);
  });
  app_log(1, "response_stars_star_law: worst members {:.3e}, projection {:.3e}, idempotency {:.3e}", worst_member, worst_keep, worst_idem);
  REQUIRE(worst_member < 1e-12);
  REQUIRE(worst_keep < 1e-12);
  REQUIRE(worst_idem < 1e-12);
}

// Compare rotate_back(rotate(X)) with the random band matrix X on every member and stabilizer of the k stars: rotate_back
// inverts rotate for complex characters, eta = ±1, transpose members and, at Q != 0, the two different sewing matrices.
TEST_CASE("response_stars_rotate_back", "[pivot_symmetry]") {
  double worst = 0;
  for_star_cases([&](star_case& c, std::string const&) {
    response_stars stars(c.thc.context->comm, c.thc, c.ops, c.Q);
    const long nb = c.thc.Np();
    std::mt19937 gen(5);
    std::normal_distribution<double> dist;
    nda::array<ComplexType, 2> x(nb, nb), member(nb, nb), back(nb, nb), tmp(nb, nb);
    for (long i = 0; i < long(stars.k.target.size()); ++i) {
      for (auto& v : x) v = ComplexType(dist(gen), dist(gen));
      stars.rotate(i, c.character, x, member, tmp);
      stars.rotate_back(i, c.character, member, back, tmp);
      back -= x;
      worst = std::max(worst, nda::frobenius_norm(back) / nda::frobenius_norm(x));
    }
  });
  app_log(1, "response_stars_rotate_back: worst {:.3e}", worst);
  REQUIRE(worst < 1e-12);
}

// Compare, on a (P,Q) tile that does not start at pivot 0: lift_response_pairs from the band matrices on the representatives
// with the dense kernel A(k) at the pair columns of every k (and its accumulated diagonal with 2/nk Σ_k A(k)_PP);
// response_pairs::gather_star_members with the q-mesh lists (the ΔW of the LR Σ) from A at the q representatives, stored
// as the whole matrix and inside a larger array with another first pivot pair and row stride, with A(q) at the pair
// columns of every q; and response_pairs::inverse from the dense kernel at the pair columns with the full tile of A at
// the representatives. Last, inverse with the mirror exchange over all ranks, one tile each of an uneven (P,Q) grid with an
// empty first row (ranks without columns that still receive or send), against the dense kernel on the tile.
TEST_CASE("response_pairs_star_law", "[pivot_symmetry]") {
  double worst_lift = 0, worst_gather = 0, worst_diag = 0, worst_inverse = 0, worst_mirror = 0;
  long no_columns = 0;   // cases in which rank 0 of the second tile layout only receives
  for_star_cases([&](star_case& c, std::string const& name) {
    auto& mpi = *c.thc.context;
    response_stars stars(mpi.comm, c.thc, c.ops, c.Q);
    const long nk = stars.k.rep.size(), nr = stars.k.representatives.size(), np = c.thc.Np(), n = c.thc.mf->grid(0);
    const long p0 = 2, nP = np - 2, q0 = 1, nQ = np - 3;
    nda::array<double, 2> lattv = {{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}};
    nda::array<double, 2> kcart = (2.0 * std::numbers::pi) * c.thc.mf->kpts;
    math::fft::fft_kR_t fft(kcart, lattv, c.thc.mf->grid);
    response_pairs pairs(stars, *c.thc.mf, false, p0, nP, q0, nQ);
    const long nc = pairs.cols.size();
    REQUIRE(nk == n * n);
    // 1. lift of M on the representatives
    nda::array<ComplexType, 4> input(1, nr, np, np);
    for (long s = 0; s < nr; ++s) input(0, s, nda::ellipsis{}) = c.M(stars.k.representatives[s], nda::ellipsis{});
    math::shm::shared_array<nda::array_view<ComplexType, 3>> slab(std::addressof(mpi.node_comm),
        std::array<long, 3>{std::min(nr, long(mpi.node_comm.size())), np, np}, false, true);
    nda::array<ComplexType, 2> out(nk, nc);
    std::vector<long> diag_P;
    for (long P = 0; P < np; ++P) diag_P.push_back(P);
    nda::array<ComplexType, 1> diag = nda::array<ComplexType, 1>::zeros({np});
    lift_response_pairs(slab, stars, pairs, fft, c.thc, input, out, p0, q0, c.character, &diag_P, &diag);
    double num = 0, den = 0, num_d = 0, den_d = 0;
    for (long k = 0; k < nk; ++k)
      for (long j = 0; j < nc; ++j) {
        const ComplexType ref = c.A(k, p0 + pairs.cols[j] / nQ, q0 + pairs.cols[j] % nQ);
        num += std::norm(out(fft.mesh_slot(k), j) - ref);
        den += std::norm(ref);
      }
    // the kernel trace over k vanishes for a character that is not invariant: the error is relative to ‖A‖
    for (long P = 0; P < np; ++P) {
      ComplexType ref = 0.0;
      for (long k = 0; k < nk; ++k) ref += 2.0 * c.A(k, P, P) / double(nk);
      num_d += std::norm(diag(P) - ref);
    }
    for (auto const& x : c.A) den_d += std::norm(x);
    // 2. the q-mesh gather (the mock q points are the k points); element 0 of the stored matrix is the pivot pair (a0, b0)
    double gather = 0;
    for (auto [a0, b0, stride] : {std::array<long, 3>{0, 0, np}, std::array<long, 3>{-1, -2, np + 3}}) {
      response_pairs::star_lists lists;
      pairs.prepare_lists(lists, stars.q, stars, p0, q0, a0, b0, stride);
      nda::array<ComplexType, 1> matrix((np - a0) * stride);
      nda::array<ComplexType, 2> rows(nk, nc);
      for (long s = 0; s < long(stars.q.representatives.size()); ++s) {
        matrix() = ComplexType(1e3);
        for (long P = 0; P < np; ++P)
          for (long Qp = 0; Qp < np; ++Qp) matrix((P - a0) * stride + Qp - b0) = c.A(stars.q.representatives[s], P, Qp);
        pairs.gather_star_members(stars, stars.q, stars.piv.q_phase, lists, s, c.character, fft, matrix.data(), rows);
      }
      double num_w = 0;
      for (long q = 0; q < nk; ++q)
        for (long j = 0; j < nc; ++j)
          num_w += std::norm(rows(fft.mesh_slot(q), j) - c.A(q, p0 + pairs.cols[j] / nQ, q0 + pairs.cols[j] % nQ));
      gather = std::max(gather, std::sqrt(num_w / den));
    }
    // 3. inverse: pairs.first holds A(R) at the pair columns
    for (long k = 0; k < nk; ++k)
      for (long j = 0; j < nc; ++j) pairs.first(fft.mesh_slot(k), j) = c.A(k, p0 + pairs.cols[j] / nQ, q0 + pairs.cols[j] % nQ);
    fft.k_to_R_mesh_ordered(pairs.first);
    pairs.first *= 1.0 / double(nk);
    nda::array<ComplexType, 2> tile(nr, nP * nQ);
    pairs.inverse(fft, tile, c.character, /*packed=*/true);
    double num_i = 0, den_i = 0;
    for (long s = 0; s < nr; ++s)
      for (long p = 0; p < nP; ++p)
        for (long q = 0; q < nQ; ++q) {
          const ComplexType ref = c.A(stars.k.representatives[s], p0 + p, q0 + q);
          num_i += std::norm(tile(s, p * nQ + q) - ref);
          den_i += std::norm(ref);
        }
    // 4. the mirror exchange, one tile of the pivot pairs per rank; `half` without columns on a tile of unselected pairs
    double num_m = 0;
    auto mirrored = [&](long mp0, long mnP, long mq0, long mnQ) {
      response_pairs half(stars, *c.thc.mf, false, mp0, mnP, mq0, mnQ, std::addressof(mpi.comm));
      const long nh = half.cols.size();
      for (long k = 0; k < nk; ++k)
        for (long j = 0; j < nh; ++j) half.first(fft.mesh_slot(k), j) = c.A(k, mp0 + half.cols[j] / mnQ, mq0 + half.cols[j] % mnQ);
      if (nh) {
        fft.k_to_R_mesh_ordered(half.first);
        half.first *= 1.0 / double(nk);
      }
      nda::array<ComplexType, 2> mtile(nr, mnP * mnQ);
      mtile = ComplexType(1e3);
      half.inverse(fft, mtile, c.character, /*packed=*/true);
      double num_t = 0;
      for (long s = 0; s < nr; ++s)
        for (long p = 0; p < mnP; ++p)
          for (long q = 0; q < mnQ; ++q)
            num_t += std::norm(mtile(s, p * mnQ + q) - c.A(stars.k.representatives[s], mp0 + p, mq0 + q));
      mpi.comm.all_reduce_in_place_n(&num_t, 1, std::plus<>{});
      num_m += num_t;
      return nh;
    };
    const long nranks = mpi.comm.size(), rank = mpi.comm.rank();
    {
      // a gp x gq grid, row chunk 0 empty if gp > 1
      long gp = 1;
      for (long d = 2; d * d <= nranks; ++d)
        if (nranks % d == 0) gp = d;
      if (gp == 1) gp = nranks;
      const long gq = nranks / gp, ip = rank / gq, iq = rank % gq;
      auto cut_p = [&](long i) { return gp == 1 ? i * np : (i == 0 ? 0 : np * (i - 1) * i / (gp * (gp - 1))); };
      const auto [mq0, mq1] = itertools::chunk_range(0, np, gq, iq);
      mirrored(cut_p(ip), cut_p(ip + 1) - cut_p(ip), mq0, mq1 - mq0);
    }
    if (nranks >= 4) {
      // rank 0 holds one unselected pair (0, u) only, ranks 1 and 2 the rest of row 0, the others the rows below
      long u = 1;
      while (u < np - 1 && mirror_pair_selected(stars.piv.op_perm, 0, u)) ++u;
      const auto [r0, r1] = itertools::chunk_range(1, np, nranks - 3, std::max(rank - 3, 0l));
      const long nh = rank == 0 ? mirrored(0, 1, u, 1)
                    : rank == 1 ? mirrored(0, 1, 0, u)
                    : rank == 2 ? mirrored(0, 1, u + 1, np - u - 1)
                                : mirrored(r0, r1 - r0, 0, np);
      if (!mirror_pair_selected(stars.piv.op_perm, 0, u)) {
        REQUIRE((rank != 0 || nh == 0));
        ++no_columns;
      }
    }
    double den_m = 0;
    for (long s = 0; s < nr; ++s)
      for (long p = 0; p < np; ++p)
        for (long q = 0; q < np; ++q) den_m += std::norm(c.A(stars.k.representatives[s], p, q));
    worst_mirror = std::max(worst_mirror, std::sqrt(num_m / den_m));
    const double lift = std::sqrt(num / den), dg = std::sqrt(num_d / den_d), inv = std::sqrt(num_i / den_i);
    app_log(2, "response_pairs_star_law {}: {} / {} columns, lift {:.3e}, q gather {:.3e}, diagonal {:.3e}, inverse {:.3e}",
            name, nc, nP * nQ, lift, gather, dg, inv);
    worst_gather = std::max(worst_gather, gather);
    worst_lift = std::max(worst_lift, lift);
    worst_diag = std::max(worst_diag, dg);
    worst_inverse = std::max(worst_inverse, inv);
  });
  app_log(1, "response_pairs_star_law: worst lift {:.3e}, q gather {:.3e}, diagonal {:.3e}, inverse {:.3e}, mirror {:.3e}",
          worst_lift, worst_gather, worst_diag, worst_inverse, worst_mirror);
  REQUIRE(worst_mirror < 1e-12);
  if (utils::make_unit_test_mpi_context()->comm.size() >= 4) REQUIRE(no_columns > 0);
  REQUIRE(worst_lift < 1e-12);
  REQUIRE(worst_gather < 1e-12);
  REQUIRE(worst_diag < 1e-12);
  REQUIRE(worst_inverse < 1e-12);
}

// Reference projection onto the pair law of the little group of every point x (the sum over H_x, one pass per operation):
//   M(x)_{PQ} <- 1/|H_x| sum_{h in H_x} theta_{h,x}(P) conj(theta_{h,x}(Q)) M(x)_{pi_h P, pi_h Q},
//   H_x = {h : R_h^T x = x + G0}, theta_{h,x}(P) = exp(i x.r_P) / exp(i y.r_{pi_h P}), y = R_h^T x (unwrapped).
static void project_little_group_full(nda::array<ComplexType, 3>& M, pivot_symmetry_t const& ps,
                                      std::vector<utils::symm_op> const& symm_list, nda::array<double, 2> const& x_crys) {
  long nx = M.extent(0), Np = M.extent(1);
  nda::array<ComplexType, 1> ph_x(Np), ph_y(Np);
  nda::array<ComplexType, 2> acc(Np, Np);
  nda::array<double, 1> y(3);
  for (long ix = 0; ix < nx; ++ix) {
    utils::rspace_phase_factor(x_crys(ix, nda::range::all), ps.mesh, ps.pivots, ph_x);
    acc() = ComplexType(0.0);
    long nh = 0;
    for (long g = 0; g < long(symm_list.size()); ++g) {
      bool in_little_group = true;
      for (int a = 0; a < 3; ++a) {
        y(a) = symm_list[g].R(0, a) * x_crys(ix, 0) + symm_list[g].R(1, a) * x_crys(ix, 1) + symm_list[g].R(2, a) * x_crys(ix, 2);
        double d = y(a) - x_crys(ix, a);
        if (std::abs(d - std::round(d)) > 1e-6) in_little_group = false;
      }
      if (not in_little_group) continue;
      utils::rspace_phase_factor(y, ps.mesh, ps.pivots, ph_y);
      for (long P = 0; P < Np; ++P)
        for (long Q = 0; Q < Np; ++Q)
          acc(P, Q) += ph_x(P) / ph_y(ps.op_perm(g, P)) * std::conj(ph_x(Q) / ph_y(ps.op_perm(g, Q))) * M(ix, ps.op_perm(g, P), ps.op_perm(g, Q));
      ++nh;
    }
    for (long P = 0; P < Np; ++P)
      for (long Q = 0; Q < Np; ++Q) M(ix, P, Q) = acc(P, Q) / double(nh);
  }
}

static double frob(nda::array<ComplexType, 3> const& A) {
  double s2 = 0; for (long i = 0; i < A.size(); ++i) s2 += std::norm(A.data()[i]); return std::sqrt(s2);
}

// Compare, on the pair columns of stars of a subgroup H at Q != 0 (a tile that does not start at pivot 0), the lift of a
// Q = 0 invariant kernel with the stars of the full group (input on their representatives: the unperturbed G of the LR G^R
// pair) with the dense kernel A(k) at every k.
TEST_CASE("response_pairs_parent_lift", "[pivot_symmetry]") {
  struct lift_case { std::vector<utils::symm_op> parent, H; long n; std::array<double, 3> Q; };
  const auto c4 = c4_symm_list(), c3 = c3_symm_list();
  double worst = 0;
  for (auto const& m : {lift_case{c4, c4, 4, {0.5, 0.5, 0.}}, lift_case{c4, {c4[0], c4[2]}, 4, {0.5, 0., 0.}},
                        lift_case{c4, {c4[0]}, 4, {0.25, 0., 0.}}, lift_case{c3, c3, 3, {1. / 3., 1. / 3., 0.}}}) {
    auto c = make_star_case(m.parent, m.n, {0., 0., 0.}, 0, 1);
    auto& mpi = *c.thc.context;
    response_stars parent(mpi.comm, c.thc, m.parent, {0., 0., 0.});
    response_stars stars(mpi.comm, c.thc, m.H, m.Q);
    const long nk = parent.k.rep.size(), nr = parent.k.representatives.size(), np = c.thc.Np();
    const long p0 = 2, nP = np - 2, q0 = 1, nQ = np - 3;
    nda::array<double, 2> lattv = {{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}};
    nda::array<double, 2> kcart = (2.0 * std::numbers::pi) * c.thc.mf->kpts;
    math::fft::fft_kR_t fft(kcart, lattv, c.thc.mf->grid);
    response_pairs pairs(stars, *c.thc.mf, false, p0, nP, q0, nQ);
    const long nc = pairs.cols.size();
    nda::array<ComplexType, 4> input(1, nr, np, np);
    for (long s = 0; s < nr; ++s) input(0, s, nda::ellipsis{}) = c.M(parent.k.representatives[s], nda::ellipsis{});
    math::shm::shared_array<nda::array_view<ComplexType, 3>> slab(std::addressof(mpi.node_comm),
        std::array<long, 3>{std::min(nr, long(mpi.node_comm.size())), np, np}, false, true);
    nda::array<ComplexType, 2> out(nk, nc);
    lift_response_pairs(slab, parent, pairs, fft, c.thc, input, out, p0, q0, parent.invariant_character());
    double num = 0, den = 0;
    for (long k = 0; k < nk; ++k)
      for (long j = 0; j < nc; ++j) {
        const ComplexType ref = c.A(k, p0 + pairs.cols[j] / nQ, q0 + pairs.cols[j] % nQ);
        num += std::norm(out(fft.mesh_slot(k), j) - ref);
        den += std::norm(ref);
      }
    const double err = std::sqrt(num / den);
    app_log(2, "response_pairs_parent_lift |H| {} Q {}: {} pair columns, error {:.3e}", m.H.size(), m.Q[0], nc, err);
    worst = std::max(worst, err);
  }
  app_log(1, "response_pairs_parent_lift: worst {:.3e}", worst);
  REQUIRE(worst < 1e-12);
}

// Compare, on the pair columns of stars of a subgroup H (a tile that does not start at pivot 0), G^R(R) of a real invariant
// kernel read by pair_orbit_reader from the real parts of the G0 orbit columns (lift and k -> R of the G0 representatives)
// with the complex k -> R transform of the lift on the H columns. The shifts L_Q - L_P are nonzero for some columns, so a
// wrong sign of the shift fails. The last cases have translations: C4 about the point (1/4, 0, 0) (t = c - R c) and a
// glide plane {m_x | (0, 1/2, 0)}, where L_P contains -R^-1 t and dropping t aborts.
TEST_CASE("pair_orbit_reader_real_space", "[pivot_symmetry][pair_orbit_reader]") {
  struct lift_case { std::vector<utils::symm_op> parent, H; long n; std::array<double, 3> Q; long n3 = 1; };
  const auto c4 = c4_symm_list(), c3 = c3_symm_list();
  auto c4_shifted = c4;
  for (auto& S : c4_shifted)
    for (int a = 0; a < 3; ++a) S.ft(a) = 0.25 * S.R(a, 0) - (a == 0 ? 0.25 : 0.0);
  nda::stack_array<double, 3, 3> mx;
  mx() = 0.0;
  mx(0, 0) = -1.0;
  mx(1, 1) = 1.0;
  mx(2, 2) = 1.0;
  const std::vector<utils::symm_op> glide = {c4[0], {mx, mx, {0.0, -0.5, 0.0}}};
  double worst = 0, worst_imag = 0;
  for (auto const& m : {lift_case{c4, c4, 4, {0.5, 0.5, 0.}}, lift_case{c4, {c4[0], c4[2]}, 4, {0.5, 0., 0.}},
                        lift_case{c4, {c4[0]}, 4, {0.25, 0., 0.}}, lift_case{c3, {c3[0]}, 3, {0., 0., 0.}},
                        lift_case{c4, {c4[0], c4[2]}, 4, {0.5, 0., 0.}, 3},   // 4 x 4 x 3 mesh
                        lift_case{c4_shifted, {c4_shifted[0]}, 4, {0., 0., 0.}}, lift_case{glide, {glide[0]}, 4, {0., 0., 0.}},
                        lift_case{glide, glide, 4, {0., 0., 0.}}}) {
    auto c = make_star_case(m.parent, m.n, {0., 0., 0.}, 0, 1, /*real=*/true, m.n3);
    auto& mpi = *c.thc.context;
    response_stars parent(mpi.comm, c.thc, m.parent, {0., 0., 0.});
    response_stars stars(mpi.comm, c.thc, m.H, m.Q);
    const long nk = parent.k.rep.size(), nr = parent.k.representatives.size(), np = c.thc.Np();
    const long p0 = 2, nP = np - 2, q0 = 1, nQ = np - 3;
    nda::array<double, 2> lattv = {{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}};
    nda::array<double, 2> kcart = (2.0 * std::numbers::pi) * c.thc.mf->kpts;
    math::fft::fft_kR_t fft(kcart, lattv, c.thc.mf->grid);
    nda::array<ComplexType, 4> input(1, nr, np, np);
    for (long s = 0; s < nr; ++s) input(0, s, nda::ellipsis{}) = c.M(parent.k.representatives[s], nda::ellipsis{});
    math::shm::shared_array<nda::array_view<ComplexType, 3>> slab(std::addressof(mpi.node_comm),
        std::array<long, 3>{std::min(nr, long(mpi.node_comm.size())), np, np}, false, true);
    // G(R) at the columns of `pairs`
    auto lift = [&](response_pairs& pairs) {
      nda::array<ComplexType, 2> out(nk, long(pairs.cols.size()));
      lift_response_pairs(slab, parent, pairs, fft, c.thc, input, out, p0, q0, parent.invariant_character());
      fft.k_to_R_mesh_ordered(out);
      out *= 1.0 / double(nk);
      return out;
    };
    response_pairs columns(stars, *c.thc.mf, false, p0, nP, q0, nQ), orbits(parent, *c.thc.mf, false, p0, nP, q0, nQ);
    auto reader = std::make_shared<pair_orbit_reader const>(parent, stars, *c.thc.mf, p0, nP, q0, nQ);
    // the reader's columns: the H columns with the mirror selection
    std::vector<long> selected;
    for (long c : columns.cols)
      if (mirror_pair_selected(stars.piv.op_perm, p0 + c / nQ, q0 + c % nQ)) selected.push_back(c);
    REQUIRE(reader->cols == selected);
    REQUIRE(reader->orbits == orbits.map.reps);
    const long nc = reader->cols.size();
    lr_star_R stored{nda::array<double, 3>(1, nk, long(orbits.cols.size())), reader};
    std::array<double, 2> defect{};
    take_real_R(lift(orbits), stored.values.data(), defect);
    auto ref = lift(columns);
    std::vector<double> row(nc);
    double num = 0, den = 0;
    for (long R = 0; R < nk; ++R) {
      stored.row(0, R, row.data());
      for (long j = 0; j < nc; ++j) {
        const long c = std::find(columns.cols.begin(), columns.cols.end(), reader->cols[j]) - columns.cols.begin();
        num += std::norm(row[j] - ref(R, c));
        den += std::norm(ref(R, c));
      }
    }
    const double err = std::sqrt(num / den);
    app_log(2, "pair_orbit_reader_real_space |G0| {} |H| {}: {} columns from {} orbits, {} tables, error {:.3e}, |Im|/|M| {:.3e}",
            m.parent.size(), m.H.size(), nc, orbits.cols.size(), reader->source_R.extent(0), err, defect[0] / defect[1]);
    // at H = G0 every column is its own orbit, for a proper subgroup several columns share one
    const long nH = columns.cols.size();   // columns of H before the mirror selection
    REQUIRE((m.H.size() == m.parent.size() ? long(orbits.cols.size()) == nH : long(orbits.cols.size()) < nH));
    worst = std::max(worst, err);
    worst_imag = std::max(worst_imag, defect[0] / defect[1]);
  }
  INFO("worst error " << worst << ", |Im|/|M| " << worst_imag);
  CHECK(worst < 1e-12);
  REQUIRE(worst_imag < 1e-12);
}

// project_little_group (orbit tables) on the 16 pivots of a 4x4x1 mesh under the C4 group at the points x = (1/2, 1/2, 0) (little group:
// all four operations, two of them with an umklapp, R^T x = x + G0) and x = (1/4, 0, 0) (little group: the identity only). For a
// random matrix M: (1) the projection is invariant under every T_g M = theta_P conj(theta_Q) M[pi_g P, pi_g Q] of the little group
// (the unwrapped y = R_g^T x), (2) projecting twice changes nothing, (3) the identity matrix is unchanged, (4) at the point with the
// trivial little group M is unchanged. Compared in the L2 norm, relative to the norm of the projected matrix.
TEST_CASE("project_little_group_c4", "[pivot_symmetry]") {
  const long n = 4, Np = n * n;
  auto symm_list = c4_symm_list();
  auto ps = square_mesh_pivots(n, symm_list);
  nda::array<double, 2> x_crys = {{0.5, 0.5, 0.0}, {0.25, 0.0, 0.0}};
  auto proj = make_little_group_projector(ps, symm_list, x_crys, 0, Np, 0, Np);
  nda::array<ComplexType, 3> M0(2, Np, Np), M(2, Np, Np);
  for (long ix = 0; ix < 2; ++ix)
    for (long P = 0; P < Np; ++P)
      for (long Q = 0; Q < Np; ++Q)
        M0(ix, P, Q) = ComplexType{std::sin(0.37 * P + 1.1 * Q + ix), std::cos(0.91 * P * Q + 0.3 * ix)};
  auto norm = [](auto const& A) { double s2 = 0; for (long i = 0; i < A.size(); ++i) s2 += std::norm(A.data()[i]); return std::sqrt(s2); };
  M = M0;
  project_little_group(M, proj);
  double S = norm(M);
  REQUIRE(S > 1e-3);
  // (1) invariance under g = 1 (C4) and g = 2 (C2) and g = 3 at x = (1/2, 1/2, 0): T_g M = M with theta from y = R_g^T x
  const double pi = 3.14159265358979323846;
  for (long g : {1, 2, 3}) {
    nda::array<double, 1> y{0.0, 0.0, 0.0};
    for (int a = 0; a < 3; ++a)
      y(a) = symm_list[g].R(0, a) * 0.5 + symm_list[g].R(1, a) * 0.5 + symm_list[g].R(2, a) * 0.0;
    double err = 0;
    for (long P = 0; P < Np; ++P)
      for (long Q = 0; Q < Np; ++Q) {
        auto th = [&](long R) {
          long a = R / n, b = R % n, gR = ps.op_perm(g, R), ga = gR / n, gb = gR % n;
          return std::exp(ComplexType{0.0, 2 * pi * (0.5 * a + 0.5 * b - y(0) * ga - y(1) * gb) / n});
        };
        err += std::norm(M(0, P, Q) - th(P) * std::conj(th(Q)) * M(0, ps.op_perm(g, P), ps.op_perm(g, Q)));
      }
    REQUIRE(std::sqrt(err) / S < 1e-14);
  }
  // (2) idempotent
  nda::array<ComplexType, 3> M2(M);
  project_little_group(M2, proj);
  REQUIRE(norm(nda::array<ComplexType, 3>(M2 - M)) / S < 1e-14);
  // (3) identity unchanged at the point with the little group of order 4
  nda::array<ComplexType, 3> I(2, Np, Np);
  I() = ComplexType(0.0);
  for (long ix = 0; ix < 2; ++ix) for (long P = 0; P < Np; ++P) I(ix, P, P) = 1.0;
  nda::array<ComplexType, 3> I2(I);
  project_little_group(I2, proj);
  REQUIRE(norm(nda::array<ComplexType, 3>(I2 - I)) / norm(I) < 1e-14);
  // (4) trivial little group: unchanged
  nda::array<ComplexType, 2> M_1(M(1, nda::ellipsis{})), M0_1(M0(1, nda::ellipsis{}));
  REQUIRE(norm(nda::array<ComplexType, 2>(M_1 - M0_1)) / norm(M0_1) < 1e-14);
}

// project_little_group (orbit tables) against project_little_group_full (the sum over the little group) on a random matrix, on the
// C4 and C4v groups of the 4x4x1 mesh at points with every kind of little group: x = Gamma, (1/2, 1/2, 0) (umklapp phases), (1/2, 0, 0),
// (1/4, 0, 0), (1/4, 1/4, 0) (C4v: the mirror only) and (1/4, -1/2, 0) (umklapp, trivial or mirror group). Pairs with a stabilizer
// whose pair phase is not 1 (S_c = 0) must come out zero in both; the check counts them. Relative L2 error of the difference.
TEST_CASE("project_little_group_orbit_vs_full", "[pivot_symmetry]") {
  const long n = 4, Np = n * n;
  nda::array<double, 2> x_crys = {{0.0, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.5, 0.0, 0.0}, {0.25, 0.0, 0.0}, {0.25, 0.25, 0.0}, {0.25, -0.5, 0.0}};
  long nx = x_crys.extent(0);
  for (auto const& symm_list : {c4_symm_list(), c4v_symm_list()}) {
    auto ps = square_mesh_pivots(n, symm_list);
    nda::array<ComplexType, 3> M0(nx, Np, Np);
    for (long ix = 0; ix < nx; ++ix)
      for (long P = 0; P < Np; ++P)
        for (long Q = 0; Q < Np; ++Q)
          M0(ix, P, Q) = ComplexType{std::sin(0.37 * P + 1.1 * Q + ix), std::cos(0.91 * P * Q + 0.3 * ix)};
    nda::array<ComplexType, 3> Mf(M0), Mo(M0);
    project_little_group_full(Mf, ps, symm_list, x_crys);
    // the whole (P, Q) block is one closed block here
    auto proj = make_little_group_projector(ps, symm_list, x_crys, 0, Np, 0, Np);
    project_little_group(Mo, proj);
    double S = frob(Mf);
    REQUIRE(S > 1e-3);
    REQUIRE(frob(nda::array<ComplexType, 3>(Mo - Mf)) / S < 1e-13);
    // pairs whose projection vanishes by the stabilizer phase exist (otherwise the test does not reach that branch)
    long nzero = 0;
    for (long i = 0; i < Mf.size(); ++i) if (std::abs(Mf.data()[i]) < 1e-14) ++nzero;
    REQUIRE(nzero > 0);
    // a matrix that obeys the law is unchanged
    nda::array<ComplexType, 3> Mp(Mf);
    project_little_group(Mp, proj);
    REQUIRE(frob(nda::array<ComplexType, 3>(Mp - Mf)) / S < 1e-13);
  }
}

// detail::fill_pivot_maps on the 16 pivots of a 4x4x1 mesh under the C4 group against the physical law, for a point whose
// stored coordinate is the image of its IBZ point only up to a reciprocal lattice vector: x_ibz = (1/4, 1/2, 0), op = C4,
// y = Rinv^T x_ibz = (-1/2, 1/4, 0), stored k = y + G0 = (1/2, 1/4, 0) (G0 = (1,0,0)), and the same point stored as k = y.
// For a random periodic u on the mesh and psi_ibz(r) = exp(2 pi i x_ibz.r) u(r), the collocation vectors X_ibz(P) = psi_ibz(r_P)
// and X_k(P) = psi_ibz(Rinv r_P) (Rinv r_P not wrapped into the cell) must obey X_k(P) = phase(P) X_ibz(perm(P)) to round-off.
TEST_CASE("fill_pivot_maps_umklapp_c4", "[pivot_symmetry]") {
  const long n = 4, Np = n * n;
  // 1. group, pivots (every mesh point), IBZ point and the operation C4 (index 1)
  auto symm_list = c4_symm_list();
  nda::array<long, 1> mesh{n, n, 1}, pivots(Np);
  std::vector<std::pair<long, long>> sorted_pivots(Np);
  for (long P = 0; P < Np; ++P) { pivots(P) = P; sorted_pivots[P] = {P, P}; }
  nda::array<int, 1> i_ibz{0, 0}, op{0, 1};
  nda::array<bool, 1> skip{false, false};
  const double pi = 3.14159265358979323846;
  // 2. random periodic u on the mesh
  std::vector<ComplexType> u(Np);
  for (long P = 0; P < Np; ++P) u[P] = ComplexType{std::sin(1.3 * P + 0.4), std::cos(0.7 * P * P + 0.2)};

  for (bool umklapp : {true, false}) {
    nda::array<double, 2> pts = {{0.25, 0.5, 0.0}, {umklapp ? 0.5 : -0.5, 0.25, 0.0}};
    nda::array<long, 2> perm(2, Np);
    nda::array<ComplexType, 2> phase(2, Np);
    detail::fill_pivot_maps(pts, i_ibz, op, skip, symm_list, pivots, mesh, sorted_pivots, perm, phase, "k");
    // 3. X_k(P) = phase(P) X_ibz(perm(P)) with Rinv r_P = (b, -a)/n
    for (long P = 0; P < Np; ++P) {
      long a = P / n, b = P % n;
      long ia = b, ib = (n - a) % n;
      REQUIRE(perm(1, P) == ia * n + ib);
      ComplexType X_k = std::exp(ComplexType{0.0, 2 * pi * (0.25 * b - 0.5 * a) / n}) * u[ia * n + ib];
      ComplexType X_ibz = std::exp(ComplexType{0.0, 2 * pi * (0.25 * ia + 0.5 * ib) / n}) * u[ia * n + ib];
      REQUIRE(std::abs(X_k - phase(1, P) * X_ibz) < 1e-14);
    }
  }
}

// detail::closed_block_starts joins the pivots over EVERY operation of op_perm, not only over the operations that a stored k or q point
// uses (the pair orbits and the irrep tiles use all of them). Two operations on 6 pivots: g0 = (0 1)(2)(3)(4 5), g1 = (1 2)(0)(3)(4)(5)
// (a stored k or q may use only g0): with g0 alone the blocks start at 0, 2, 3, 4; with both the pivots 0, 1, 2 form one block, so the
// blocks start at 0, 3, 4. The test fails if block_start is built from a subset of the operations.
TEST_CASE("closed_block_starts_all_operations", "[pivot_symmetry]") {
  nda::array<long, 2> op_perm = {{1, 0, 2, 3, 5, 4}, {0, 2, 1, 3, 4, 5}};
  using V = std::vector<long>;
  REQUIRE(detail::closed_block_starts(op_perm) == V{0, 3, 4});
  // negative control: the first operation alone gives the finer blocks
  nda::array<long, 2> g0_only = {{1, 0, 2, 3, 5, 4}};
  REQUIRE(detail::closed_block_starts(g0_only) == V{0, 2, 3, 4});
}

// pivot_symmetry_t of the 16 pivots of a 4x4x1 mesh (every mesh point) under the C4 group: pivot P = (a, b, 0) goes to Rinv (a, b)
// (op_perm(g, P) = index of Rinv_g r_P, as make_pivot_symmetry).
static pivot_symmetry_t c4_pivot_symmetry(std::vector<utils::symm_op> const& symm_list) {
  const long n = 4, Np = n * n, nsym = symm_list.size();
  pivot_symmetry_t ps;
  ps.mesh = nda::array<long, 1>{n, n, 1};
  ps.pivots = nda::array<long, 1>(Np);
  for (long P = 0; P < Np; ++P) ps.pivots(P) = P;
  ps.op_perm = nda::array<long, 2>(nsym, Np);
  for (long g = 0; g < nsym; ++g)
    for (long P = 0; P < Np; ++P) {
      long a = P / n, b = P % n;
      long ia = 0, ib = 0;
      for (int c = 0; c < 3; ++c) {
        double y = symm_list[g].Rinv(c, 0) * a + symm_list[g].Rinv(c, 1) * b;   // (Rinv r)_c
        long yi = ((std::llround(y) % n) + n) % n;
        if (c == 0) ia = yi; else if (c == 1) ib = yi;
      }
      ps.op_perm(g, P) = ia * n + ib;
    }
  return ps;
}

// (1/|H|) sum_g D_g M D_g^H of a matrix over the pivots: (D M D^H)_{PQ} = theta_P conj(theta_Q) M_{pi P, pi Q}.
static nda::array<ComplexType, 2> little_group_average(little_group_rep_t const& rep, nda::array<ComplexType, 2> const& M) {
  long Np = M.extent(0);
  nda::array<ComplexType, 2> out = nda::zeros<ComplexType>(Np, Np);
  for (long k = 0; k < rep.size(); ++k)
    for (long P = 0; P < Np; ++P)
      for (long Q = 0; Q < Np; ++Q)
        out(P, Q) += rep.theta[k](P) * std::conj(rep.theta[k](Q)) * M(rep.perm[k](P), rep.perm[k](Q)) / double(rep.size());
  return out;
}

static nda::array<ComplexType, 2> random_hermitian(long n, unsigned seed) {
  std::mt19937 gen(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  nda::array<ComplexType, 2> R(n, n), M(n, n);
  for (long i = 0; i < n; ++i)
    for (long j = 0; j < n; ++j) R(i, j) = ComplexType(nd(gen), nd(gen));
  for (long i = 0; i < n; ++i)
    for (long j = 0; j < n; ++j) M(i, j) = 0.5 * (R(i, j) + std::conj(R(j, i)));
  return M;
}

// An H_x-invariant matrix from the physical law, independent of make_little_group_rep: M = sum_u sum_{g in H_x} X_{g,u} X_{g,u}^H
// with X_{g,u}(P) = psi_u(Rinv_g r_P), psi_u(r) = exp(2 pi i x.r) u(r) a Bloch function of the point x (u random and periodic on the
// n x n mesh), Rinv_g r_P not wrapped into the cell; H_x = {g : Rinv_g^T x = x mod 1} (an element may map x to x + G).
// magnetic: adds the terms of the antiunitary elements gT (Rinv_g^T x = -x mod 1), X = conj(X_{g,u}), which are Bloch functions of x
// too (the unwrapped Rinv_g r_P makes conj(X) periodic up to exp(2 pi i x.r)); M is then invariant under the magnetic little group.
static nda::array<ComplexType, 2> physical_symmetric_matrix(std::vector<utils::symm_op> const& symm_list, std::array<double, 3> x,
                                                           long n, long n_u, unsigned seed, bool magnetic = false) {
  const long Np = n * n;
  const double pi = 3.14159265358979323846;
  std::mt19937 gen(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  nda::array<ComplexType, 2> M = nda::zeros<ComplexType>(Np, Np);
  for (long iu = 0; iu < n_u; ++iu) {
    std::vector<ComplexType> u(Np);
    for (auto& v : u) v = ComplexType(nd(gen), nd(gen));
    for (auto const& op : symm_list)
      for (int sign : {1, -1}) {
        if (sign < 0 and not magnetic) continue;
        // sign = +1: g in H_x; sign = -1: gT with Rinv_g^T x = -x mod 1
        bool in_group = true;
        for (int c = 0; c < 3; ++c) {
          double y = op.Rinv(0, c) * x[0] + op.Rinv(1, c) * x[1] + op.Rinv(2, c) * x[2];
          if (std::abs(y - sign * x[c] - std::round(y - sign * x[c])) > 1e-9) in_group = false;
        }
        if (not in_group) continue;
        std::vector<ComplexType> X(Np);
        for (long P = 0; P < Np; ++P) {
          long a = P / n, b = P % n;
          double r0 = op.Rinv(0, 0) * a + op.Rinv(0, 1) * b, r1 = op.Rinv(1, 0) * a + op.Rinv(1, 1) * b;   // n * (Rinv r_P), unwrapped
          long ia = ((std::llround(r0) % n) + n) % n, ib = ((std::llround(r1) % n) + n) % n;
          X[P] = std::exp(ComplexType{0.0, 2 * pi * (x[0] * r0 + x[1] * r1) / n}) * u[ia * n + ib];
          if (sign < 0) X[P] = std::conj(X[P]);
        }
        for (long P = 0; P < Np; ++P)
          for (long Q = 0; Q < Np; ++Q) M(P, Q) += X[P] * std::conj(X[Q]);
      }
  }
  return M;
}

// D_a conj(M) D_a^H of the first antiunitary element of the representation: (P, Q) = theta_a(P) conj(theta_a(Q)) conj(M(pi_a P, pi_a Q))
static nda::array<ComplexType, 2> antiunitary_image(little_group_rep_t const& rep, nda::array<ComplexType, 2> const& M) {
  long Np = M.extent(0);
  nda::array<ComplexType, 2> out(Np, Np);
  for (long P = 0; P < Np; ++P)
    for (long Q = 0; Q < Np; ++Q)
      out(P, Q) = rep.anti_theta(P) * std::conj(rep.anti_theta(Q)) * std::conj(M(rep.anti_perm(P), rep.anti_perm(Q)));
  return out;
}

// Blocks of the magnetic-group average of M in a flat store (offsets z_block_offset): to_irrep_block_magnetic for the irreps that are
// solved, conj of the partner for lg_pair_conj (which to_irrep_block_magnetic leaves at zero).
static std::vector<ComplexType> magnetic_blocks_flat(nda::array<ComplexType, 2> const& M, little_group_basis_t const& basis, bool average_rows) {
  std::vector<ComplexType> flat(basis.block_elements()), T;
  for (long i = 0; i < basis.n_irrep(); ++i) {
    long m = basis.irrep_mult[i];
    nda::array_view<ComplexType, 2> Bi({m, m}, flat.data() + basis.z_block_offset[i]);
    to_irrep_block_magnetic(i, M, basis, Bi, T, average_rows);
  }
  for (long i = 0; i < basis.n_irrep(); ++i)
    if (basis.irrep_kind[i] == lg_pair_conj) {
      long m = basis.irrep_mult[i];
      for (long e = 0; e < m * m; ++e) flat[basis.z_block_offset[i] + e] = std::conj(flat[basis.z_block_offset[basis.irrep_partner[i]] + e]);
    }
  return flat;
}

// B_i of every irrep (row 0 of each irrep) as a flat store with the offsets basis.z_block_offset
static std::vector<ComplexType> to_irrep_blocks_flat(nda::array<ComplexType, 2> const& M, little_group_basis_t const& basis) {
  std::vector<ComplexType> flat(basis.block_elements()), T;
  for (long i = 0; i < basis.n_irrep(); ++i) {
    long m = basis.irrep_mult[i];
    nda::array_view<ComplexType, 2> Bi({m, m}, flat.data() + basis.z_block_offset[i]);
    to_irrep_block(i, M, basis, Bi, T);
  }
  return flat;
}

// M = sum_{i,b} F_{i,b} B_i F_{i,b}^H from the flat store of to_irrep_blocks_flat
static nda::array<ComplexType, 2> from_irrep_blocks_flat(std::vector<ComplexType> const& flat, little_group_basis_t const& basis) {
  nda::array<ComplexType, 2> M = nda::zeros<ComplexType>(basis.Np, basis.Np);
  std::vector<ComplexType> Y;
  for (long i = 0; i < basis.n_irrep(); ++i) {
    long m = basis.irrep_mult[i];
    nda::array_view<ComplexType, 2> Bi({m, m}, const_cast<ComplexType*>(flat.data()) + basis.z_block_offset[i]);
    from_irrep_block_add(i, Bi, basis, M, Y);
  }
  return M;
}

// project_little_group of a projector built with `magnetic` (nspin = npol = 1) against the explicit magnetic-group average on a random matrix,
// on the C4 and C4v fixtures of the 4x4x1 mesh, at points with an antiunitary element and a nontrivial or trivial H_x (x = Gamma,
// (1/2, 1/2, 0) and (1/2, 0, 0) with umklapp elements, (1/4, 1/4, 0): mirror and C2, (1/4, 0, 0): H_x = {identity} with one antiunitary
// element), and at x = (0.1, 0.3, 0) without any:
//   P_M M = 1/(|H_x| + |A_x|) (sum_h T_h M + sum_a A_a M), T_h M = theta_h(P) conj(theta_h(Q)) M(pi_h P, pi_h Q),
//   A_a M = theta_a(P) conj(theta_a(Q)) conj(M(pi_a P, pi_a Q)), a over all operations g with R_g^T x = -x mod G (unwrapped y),
// summed over every operation, not through a coset representative. Checks (relative L2 to ||P_M M||):
//   (1) orbit-table projector vs the explicit sum <= 1e-13; (2) idempotent; (3) the matrix of physical_symmetric_matrix(magnetic) built
//   from the Bloch-function law is unchanged (<= 1e-13); (4) a physical matrix of the unitary group alone is moved (> 1e-3) at points with an
//   antiunitary element, and the unitary projection of a random matrix differs from the magnetic one by > 1e-2 there (without the
//   antiunitary step these fail).
TEST_CASE("project_little_group_magnetic", "[pivot_symmetry]") {
  const long n = 4, Np = n * n;
  std::vector<std::array<double, 3>> xs = {{0.0, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.5, 0.0, 0.0}, {0.25, 0.25, 0.0}, {0.25, 0.0, 0.0}, {0.1, 0.3, 0.0}};
  long nx = xs.size(), n_anti_points = 0;
  nda::array<double, 2> x_crys(nx, 3);
  for (long ix = 0; ix < nx; ++ix) for (int a = 0; a < 3; ++a) x_crys(ix, a) = xs[ix][a];
  for (auto const& symm_list : {c4_symm_list(), c4v_symm_list()}) {
    auto ps = square_mesh_pivots(n, symm_list);
    nda::array<ComplexType, 3> M0(nx, Np, Np);
    for (long ix = 0; ix < nx; ++ix)
      for (long P = 0; P < Np; ++P)
        for (long Q = 0; Q < Np; ++Q)
          M0(ix, P, Q) = ComplexType{std::sin(0.37 * P + 1.1 * Q + ix), std::cos(0.91 * P * Q + 0.3 * ix)};
    // 1. explicit sum over the unitary and the antiunitary operations
    nda::array<ComplexType, 3> Mf(nx, Np, Np);
    std::vector<int> has_anti(nx, 0);
    nda::array<ComplexType, 1> ph_x(Np), ph_y(Np);
    nda::array<double, 1> y(3);
    for (long ix = 0; ix < nx; ++ix) {
      utils::rspace_phase_factor(x_crys(ix, nda::range::all), ps.mesh, ps.pivots, ph_x);
      nda::array<ComplexType, 2> acc = nda::zeros<ComplexType>(Np, Np);
      long nterms = 0;
      for (long g = 0; g < long(symm_list.size()); ++g) {
        bool in_H = true, in_A = true;
        for (int a = 0; a < 3; ++a) {
          y(a) = symm_list[g].R(0, a) * x_crys(ix, 0) + symm_list[g].R(1, a) * x_crys(ix, 1) + symm_list[g].R(2, a) * x_crys(ix, 2);
          double d = y(a) - x_crys(ix, a), e = y(a) + x_crys(ix, a);
          if (std::abs(d - std::round(d)) > 1e-6) in_H = false;
          if (std::abs(e - std::round(e)) > 1e-6) in_A = false;
        }
        if (not in_H and not in_A) continue;
        utils::rspace_phase_factor(y, ps.mesh, ps.pivots, ph_y);
        for (int kind : {0, 1}) {   // 0: unitary element g, 1: antiunitary element g T
          if ((kind == 0 and not in_H) or (kind == 1 and not in_A)) continue;
          if (kind == 1) has_anti[ix] = 1;
          for (long P = 0; P < Np; ++P)
            for (long Q = 0; Q < Np; ++Q) {
              ComplexType v = M0(ix, ps.op_perm(g, P), ps.op_perm(g, Q));
              ComplexType ph = ph_x(P) / ph_y(ps.op_perm(g, P)) * std::conj(ph_x(Q) / ph_y(ps.op_perm(g, Q)));
              acc(P, Q) += ph * (kind == 1 ? std::conj(v) : v);
            }
          ++nterms;
        }
      }
      for (long P = 0; P < Np; ++P) for (long Q = 0; Q < Np; ++Q) Mf(ix, P, Q) = acc(P, Q) / double(nterms);
    }
    // 2. orbit-table projectors: magnetic and unitary
    auto proj_m = make_little_group_projector(ps, symm_list, x_crys, 0, Np, 0, Np, true);
    auto proj_u = make_little_group_projector(ps, symm_list, x_crys, 0, Np, 0, Np);
    nda::array<ComplexType, 3> Mo(M0), Mu(M0);
    project_little_group(Mo, proj_m);
    project_little_group(Mu, proj_u);
    double S = frob(Mf);
    REQUIRE(S > 1e-3);
    REQUIRE(frob(nda::array<ComplexType, 3>(Mo - Mf)) / S < 1e-13);
    // (2) idempotent
    nda::array<ComplexType, 3> Mp(Mo);
    project_little_group(Mp, proj_m);
    REQUIRE(frob(nda::array<ComplexType, 3>(Mp - Mo)) / S < 1e-13);
    // (3), (4) the physical matrix of the magnetic group, and that of the unitary group alone
    for (long ix = 0; ix < nx; ++ix) {
      REQUIRE(bool(proj_m.has_anti[ix]) == bool(has_anti[ix]));
      nda::array<double, 2> x1(1, 3);
      for (int a = 0; a < 3; ++a) x1(0, a) = xs[ix][a];
      auto px = make_little_group_projector(ps, symm_list, x1, 0, Np, 0, Np, true);
      for (bool magnetic : {true, false}) {
        nda::array<ComplexType, 2> Mphys = physical_symmetric_matrix(symm_list, xs[ix], n, 3, 7 + ix, magnetic);
        nda::array<ComplexType, 3> A(1, Np, Np);
        A(0, nda::ellipsis{}) = Mphys;
        project_little_group(A, px);
        nda::array<ComplexType, 2> Ax(A(0, nda::ellipsis{}));
        double rel = nda::frobenius_norm(Ax - Mphys) / nda::frobenius_norm(Mphys);
        if (magnetic) REQUIRE(rel <= 1e-13);
        else if (has_anti[ix]) REQUIRE(rel > 1e-3);   // an H_x-symmetric matrix is moved by the antiunitary average
      }
      if (has_anti[ix]) {
        ++n_anti_points;
        double d = 0, s = 0;
        for (long P = 0; P < Np; ++P) for (long Q = 0; Q < Np; ++Q) { d += std::norm(Mo(ix, P, Q) - Mu(ix, P, Q)); s += std::norm(Mo(ix, P, Q)); }
        REQUIRE(std::sqrt(d / s) > 1e-2);
      }
    }
  }
  REQUIRE(n_anti_points >= 10);
}

// project_little_group of a projector built with `magnetic` on a sub-block (P_origin, NP, Q_origin, NQ) of the pivots, against the same
// projection of the whole matrix (compared on the block): the pivots are relabelled orbit by orbit under the operations, and the block
// rows and columns are cut at an orbit boundary (a union of closed orbits), so the entries of a block are mapped only into the block.
// Checks the local permutations anti_perm_*, shifted by P_origin / Q_origin, against the global theta tables (relative L2 <= 1e-13 on
// every block (first/second part) x (first/second part), at every point with and without an antiunitary element, C4 and C4v).
TEST_CASE("project_little_group_magnetic_subblock", "[pivot_symmetry]") {
  const long n = 4, Np = n * n;
  std::vector<std::array<double, 3>> xs = {{0.0, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.5, 0.0, 0.0}, {0.25, 0.25, 0.0}, {0.25, 0.0, 0.0}, {0.1, 0.3, 0.0}};
  long nx = xs.size();
  nda::array<double, 2> x_crys(nx, 3);
  for (long ix = 0; ix < nx; ++ix) for (int a = 0; a < 3; ++a) x_crys(ix, a) = xs[ix][a];
  for (auto const& symm_list : {c4_symm_list(), c4v_symm_list()}) {
    auto ps0 = square_mesh_pivots(n, symm_list);
    long nsym = symm_list.size();
    // 1. relabel the pivots orbit by orbit: order[new] = old; split = first orbit boundary at or after Np / 2
    std::vector<long> order, new_of(Np, -1), boundaries;
    for (long P = 0; P < Np; ++P) {
      if (new_of[P] >= 0) continue;
      for (long g = 0; g < nsym; ++g) {
        long Pg = ps0.op_perm(g, P);
        if (new_of[Pg] < 0) { new_of[Pg] = long(order.size()); order.push_back(Pg); }
      }
      boundaries.push_back(long(order.size()));
    }
    long split = 0;
    for (long b : boundaries) if (b >= Np / 2) { split = b; break; }
    REQUIRE((split > 0 and split < Np));
    pivot_symmetry_t ps = ps0;
    for (long Pn = 0; Pn < Np; ++Pn) ps.pivots(Pn) = ps0.pivots(order[Pn]);
    for (long g = 0; g < nsym; ++g)
      for (long Pn = 0; Pn < Np; ++Pn) ps.op_perm(g, Pn) = new_of[ps0.op_perm(g, order[Pn])];
    // 2. projection of the whole matrix, and of each block
    nda::array<ComplexType, 3> M0(nx, Np, Np);
    for (long ix = 0; ix < nx; ++ix)
      for (long P = 0; P < Np; ++P)
        for (long Q = 0; Q < Np; ++Q)
          M0(ix, P, Q) = ComplexType{std::sin(0.37 * P + 1.1 * Q + ix), std::cos(0.91 * P * Q + 0.3 * ix)};
    nda::array<ComplexType, 3> Mfull(M0);
    project_little_group(Mfull, make_little_group_projector(ps, symm_list, x_crys, 0, Np, 0, Np, true));
    long starts[2] = {0, split}, len[2] = {split, Np - split};
    for (int bp = 0; bp < 2; ++bp)
      for (int bq = 0; bq < 2; ++bq) {
        long NP = len[bp], NQ = len[bq];
        nda::array<ComplexType, 3> Mb(nx, NP, NQ);
        for (long ix = 0; ix < nx; ++ix)
          for (long P = 0; P < NP; ++P) for (long Q = 0; Q < NQ; ++Q) Mb(ix, P, Q) = M0(ix, starts[bp] + P, starts[bq] + Q);
        auto proj_b = make_little_group_projector(ps, symm_list, x_crys, starts[bp], NP, starts[bq], NQ, true);
        // theta of the block equals the slice of the full tables, exactly
        auto proj_f = make_little_group_projector(ps, symm_list, x_crys, 0, Np, 0, Np, true);
        for (long ix = 0; ix < nx; ++ix)
          for (long g = 0; g < nsym; ++g) {
            for (long P = 0; P < NP; ++P) REQUIRE(proj_b.theta_P(ix, g, P) == proj_f.theta_P(ix, g, starts[bp] + P));
            for (long Q = 0; Q < NQ; ++Q) REQUIRE(proj_b.theta_Q_conj(ix, g, Q) == proj_f.theta_Q_conj(ix, g, starts[bq] + Q));
          }
        project_little_group(Mb, proj_b);
        double d = 0, s = 0;
        for (long ix = 0; ix < nx; ++ix)
          for (long P = 0; P < NP; ++P)
            for (long Q = 0; Q < NQ; ++Q) {
              d += std::norm(Mb(ix, P, Q) - Mfull(ix, starts[bp] + P, starts[bq] + Q));
              s += std::norm(Mfull(ix, starts[bp] + P, starts[bq] + Q));
            }
        REQUIRE(s > 1e-3);
        REQUIRE(std::sqrt(d / s) <= 1e-13);
      }
  }
}

struct lg_case_t { std::array<double, 3> x; long nH; bool d2; };   // d2: the group of x has an irrep of dimension 2

// make_little_group_basis on the 16 pivots of a 4x4x1 mesh under C4 and under C4v (which has a 2-dimensional irrep E, so the rows
// b > 0 of a basis and the Schur average are exercised), at points with every kind of little group, some with an umklapp element:
//   - the matrix of physical_symmetric_matrix (built from the Bloch-function law, not from make_little_group_rep) is invariant under
//     every D_g of the representation: D_g M D_g^H = M (<= 1e-13 relative), so theta is the physical phase;
//   - {D_g} is a representation (closure defect <= 1e-14); sum_i d_i m_i = Np, sum_i d_i^2 <= |H| (an irrep absent from the pivot space does not occur);
//   - that matrix is block-diagonal with equal copies: every irrep row gives the same block (<= 1e-13) and the blocks reproduce it
//     (<= 1e-13 relative); a random Hermitian matrix is not (> 0.1 for |H| > 1: the check has teeth);
//   - to_irrep_block_average of a random Hermitian M reproduces its H_x-average (1/|H|) sum_g D_g M D_g^H (<= 1e-13 relative; the
//     single row 0 does not for d_i > 1: > 1e-3).
TEST_CASE("little_group_basis", "[pivot_symmetry]") {
  const long n = 4, Np = n * n;
  struct group_t { std::vector<utils::symm_op> list; std::vector<lg_case_t> cases; };
  std::vector<group_t> groups = {
      {c4_symm_list(), {{{0.0, 0.0, 0.0}, 4, false}, {{0.5, 0.0, 0.0}, 2, false}, {{0.5, 0.5, 0.0}, 4, false}, {{0.25, 0.0, 0.0}, 1, false}}},
      {c4v_symm_list(), {{{0.0, 0.0, 0.0}, 8, true}, {{0.5, 0.0, 0.0}, 4, false}, {{0.5, 0.5, 0.0}, 8, true},
                         {{0.25, 0.25, 0.0}, 2, false}, {{0.25, 0.0, 0.0}, 2, false}}}};
  bool d2_seen = false;
  for (auto& grp : groups)
    for (auto const& c : grp.cases) {
      auto ps = c4_pivot_symmetry(grp.list);
      nda::array<double, 1> x = {c.x[0], c.x[1], c.x[2]};
      auto rep = make_little_group_rep(ps, grp.list, x);
      REQUIRE(rep.size() == c.nH);
      // 1. representation
      REQUIRE(little_group_closure(rep).defect <= 1e-14);
      // 2. basis: sum_i d_i m_i = Np, sum_i d_i^2 = |H|
      auto basis = make_little_group_basis(ps, grp.list, x);
      long ncol = 0, sum_d2 = 0;
      for (long i = 0; i < basis.n_irrep(); ++i) { ncol += basis.irrep_dim[i] * basis.irrep_mult[i]; sum_d2 += basis.irrep_dim[i] * basis.irrep_dim[i]; }
      REQUIRE(ncol == Np);
      // irreps absent from the pivot space do not occur: C4v at Gamma has no A2 on this mesh (multiplicity (16 + 2 + 4 + 2 - 4 - 4 - 8 - 8) / 8 = 0)
      REQUIRE(sum_d2 <= c.nH);
      if (grp.list.size() == 4) REQUIRE(sum_d2 == c.nH);
      if (c.nH == 8 and c.x[0] == 0.0) REQUIRE(sum_d2 == 7);
      REQUIRE(basis.trivial() == (c.nH == 1 and rep.n_anti == 0));
      if (c.d2) { REQUIRE(basis.max_mult() > 0); REQUIRE(*std::max_element(basis.irrep_dim.begin(), basis.irrep_dim.end()) == 2); d2_seen = true; }
      // 3. the physical H_x-invariant matrix: invariant under every D_g, block-diagonal with equal copies
      auto Ms = physical_symmetric_matrix(grp.list, c.x, n, 6, 11);
      auto Ms_avg = little_group_average(rep, Ms);
      REQUIRE(nda::frobenius_norm(Ms_avg - Ms) <= 1e-13 * nda::frobenius_norm(Ms));
      auto flat = to_irrep_blocks_flat(Ms, basis);
      REQUIRE(nda::frobenius_norm(from_irrep_blocks_flat(flat, basis) - Ms) <= 1e-13 * nda::frobenius_norm(Ms));
      std::vector<ComplexType> T;
      for (long i = 0; i < basis.n_irrep(); ++i) {
        long m = basis.irrep_mult[i];
        nda::array<ComplexType, 2> B0(m, m), Br(m, m);
        to_irrep_block(i, Ms, basis, B0, T, 0);
        for (long r = 1; r < basis.irrep_dim[i]; ++r) {
          to_irrep_block(i, Ms, basis, Br, T, r);
          REQUIRE(nda::frobenius_norm(Br - B0) <= 1e-13 * nda::frobenius_norm(B0));
        }
      }
      // 4. a generic matrix is not block-diagonal; its average blocks are the blocks of its H_x-average
      auto M = random_hermitian(Np, 11);
      auto flatM = to_irrep_blocks_flat(M, basis);
      if (c.nH > 1) REQUIRE(nda::frobenius_norm(from_irrep_blocks_flat(flatM, basis) - M) > 0.1 * nda::frobenius_norm(M));
      std::vector<ComplexType> flat_avg(basis.block_elements());
      for (long i = 0; i < basis.n_irrep(); ++i) {
        long m = basis.irrep_mult[i];
        nda::array_view<ComplexType, 2> Bi({m, m}, flat_avg.data() + basis.z_block_offset[i]);
        to_irrep_block_average(i, M, basis, Bi, T);
      }
      auto M_avg = little_group_average(rep, M);
      REQUIRE(nda::frobenius_norm(from_irrep_blocks_flat(flat_avg, basis) - M_avg) <= 1e-13 * nda::frobenius_norm(M_avg));
      if (c.d2) REQUIRE(nda::frobenius_norm(from_irrep_blocks_flat(flatM, basis) - M_avg) > 1e-3 * nda::frobenius_norm(M_avg));
    }
  REQUIRE(d2_seen);
}

// average_little_group_columns and average_little_group_vector, the average of V(q) and of the head vectors in the ISDF build, on the
// 16 pivots of the little_group_basis test, at points with and without time-reversal and umklapp elements:
//   - the matrix of physical_symmetric_matrix (Bloch-function law, magnetic) is unchanged (<= 1e-13 relative);
//   - a random Hermitian matrix becomes invariant under H_x (little_group_average) and under the antiunitary element (antiunitary_image)
//     (<= 1e-13 relative; before the average it is not, > 0.1); columns evaluated in two ranges give an exactly Hermitian matrix;
//   - the vector sum_{g: y = x} X_g + sum_{gT: y = -x} conj(X_g), X_g(P) = psi(Rinv_g r_P) (Bloch-function law) is unchanged by the vector
//     average with umklapp = false (<= 1e-13 relative) but not by the one with umklapp elements (> 0.1); a random vector is not (> 0.1).
TEST_CASE("little_group_fit_average", "[pivot_symmetry]") {
  const long n = 4, Np = n * n;
  const double pi = 3.14159265358979323846;
  long n_umklapp = 0, n_anti = 0;
  for (auto const& list : {c4_symm_list(), c4v_symm_list()})
    for (auto const& xc : std::vector<std::array<double, 3>>{{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.25, 0.0}, {0.25, 0.0, 0.0}}) {
      auto ps = c4_pivot_symmetry(list);
      nda::array<double, 1> x = {xc[0], xc[1], xc[2]};
      auto rep = make_little_group_rep(ps, list, x), rep0 = make_little_group_rep(ps, list, x, false);
      n_umklapp += (rep0.size() < rep.size());
      n_anti += (rep0.n_anti > 0);
      auto average = [&](nda::array<ComplexType, 2> const& M) {
        nda::array<ComplexType, 2> A(Np, Np);
        double diff = 0.0, norm = 0.0;
        for (auto rg : {nda::range(0, 5), nda::range(5, Np)}) {
          auto [d, m] = average_little_group_columns(rep, M, rg, A(nda::range::all, rg));
          diff += d; norm += m;
        }
        return std::make_pair(A, std::sqrt(diff / norm));
      };
      // 1. matrices
      auto Ms = physical_symmetric_matrix(list, xc, n, 6, 11, true);
      for (long P = 0; P < Np; ++P)
        for (long Q = 0; Q <= P; ++Q) Ms(Q, P) = (P == Q ? ComplexType(Ms(P, P).real()) : std::conj(Ms(P, Q)));
      REQUIRE(average(Ms).second <= 1e-13);
      auto M = random_hermitian(Np, 5);
      auto [A, change] = average(M);
      if (rep.size() + rep.n_anti > 1) REQUIRE(change > 0.1);
      REQUIRE(nda::frobenius_norm(little_group_average(rep, A) - A) <= 1e-13 * nda::frobenius_norm(A));
      if (rep.n_anti > 0) REQUIRE(nda::frobenius_norm(antiunitary_image(rep, A) - A) <= 1e-13 * nda::frobenius_norm(A));
      for (long P = 0; P < Np; ++P)
        for (long Q = 0; Q < Np; ++Q) REQUIRE(A(P, Q) == std::conj(A(Q, P)));
      // 2. vectors
      std::mt19937 gen(3);
      std::normal_distribution<double> nd(0.0, 1.0);
      std::vector<ComplexType> u(Np);
      for (auto& c : u) c = ComplexType(nd(gen), nd(gen));
      nda::array<ComplexType, 1> v = nda::zeros<ComplexType>(Np), r(Np);
      for (auto& c : r) c = ComplexType(nd(gen), nd(gen));
      for (auto const& op : list)
        for (int sign : {1, -1}) {
          double e = 0.0;
          for (int c = 0; c < 3; ++c) e += std::abs(op.R(0, c) * xc[0] + op.R(1, c) * xc[1] + op.R(2, c) * xc[2] - sign * xc[c]);
          if (e > 1e-9) continue;
          for (long P = 0; P < Np; ++P) {
            double r0 = op.Rinv(0, 0) * (P / n) + op.Rinv(0, 1) * (P % n), r1 = op.Rinv(1, 0) * (P / n) + op.Rinv(1, 1) * (P % n);
            long ia = ((std::llround(r0) % n) + n) % n, ib = ((std::llround(r1) % n) + n) % n;
            // R_g^T x = sign x, so psi of the point sign x: psi(Rinv_g r) is a Bloch function of x after conj for sign = -1
            ComplexType X = std::exp(ComplexType{0.0, 2 * pi * (xc[0] * r0 + xc[1] * r1) / n}) * u[ia * n + ib];
            v(P) += (sign > 0 ? X : std::conj(X));
          }
        }
      auto v_umklapp = v;
      double dv = average_little_group_vector(rep0, v), dr = average_little_group_vector(rep0, r);
      REQUIRE(dv <= 1e-13);
      if (rep0.size() < rep.size()) REQUIRE(average_little_group_vector(rep, v_umklapp) > 0.1);
      if (rep0.size() + rep0.n_anti > 1) REQUIRE(dr > 0.1);
    }
  REQUIRE(n_umklapp > 0);
  REQUIRE(n_anti > 0);
}

// broadcast_little_group_basis from a root other than 0, as scr_coulomb_t::build_w_irrep_cache does with the basis of IBZ q built on rank
// q mod nranks: the basis built on rank (case index) mod nranks and broadcast from it equals the basis built on this rank, field by field
// (exact), at the points of the little_group_basis test (including |H| = 1 and 2-dimensional irreps). On one rank every root is 0.
TEST_CASE("little_group_basis_broadcast_root", "[pivot_symmetry]") {
  auto& mpi = utils::make_unit_test_mpi_context();
  auto& comm = mpi->comm;
  auto ps_list = c4v_symm_list();
  auto ps = c4_pivot_symmetry(ps_list);
  std::vector<std::array<double, 3>> points = {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.25, 0.0}, {0.25, 0.0, 0.0}};
  long n_mismatch = 0;
  for (size_t k = 0; k < points.size(); ++k) {
    nda::array<double, 1> x = {points[k][0], points[k][1], points[k][2]};
    const int root = int(k % comm.size());
    auto expected = make_little_group_basis(ps, ps_list, x);
    little_group_basis_t B;
    if (comm.rank() == root) B = make_little_group_basis(ps, ps_list, x);
    broadcast_little_group_basis(comm, B, root);
    const bool same = B.Np == expected.Np && B.n_H == expected.n_H && B.n_anti == expected.n_anti && B.n_orbits == expected.n_orbits &&
                      B.irrep_dim == expected.irrep_dim && B.irrep_mult == expected.irrep_mult && B.irrep_kind == expected.irrep_kind &&
                      B.irrep_partner == expected.irrep_partner && B.col0 == expected.col0 && B.z_block_offset == expected.z_block_offset &&
                      B.col_ptr == expected.col_ptr && B.row == expected.row && B.val == expected.val;
    if (!same) ++n_mismatch;
  }
  comm.all_reduce_in_place_n(&n_mismatch, 1, std::plus<>{});
  REQUIRE(n_mismatch == 0);
}

// lr_w_leg (magnetic average of W, left and right apply) against the dense W_l X W_r on an unrestricted complex X, with W_l at x_l and W_r
// at x_r built from the Bloch-function law with the antiunitary terms (physical_symmetric_matrix, magnetic), left != right, on the 4 x 4 and
// 8 x 8 meshes of C4 and C4v at the points of the basis tests (all kinds of irrep; |H| = 1 with an antiunitary element, a blocked leg with
// real blocks only; irreps with the same dimensions in the unitary and magnetic group). <= 1e-13 relative in the L2 norm; the setup defect
// <= 1e-12. Negative controls: (1) at a point with an antiunitary element a matrix symmetric under H_x only (no antiunitary terms) is not
// invariant under A_0: its leg is rejected (defect > 1e-7, dense) because the blocks are the magnetic average; (2) a random matrix is
// rejected at every point with a nontrivial group. Both paths of the orbit-block transforms (blocks of <= 4 and > 4 pivots) occur.
TEST_CASE("lr_w_leg", "[pivot_symmetry]") {
  std::vector<std::pair<std::vector<utils::symm_op>, std::vector<std::array<double, 3>>>> groups = {
      {c4_symm_list(), {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.0, 0.0}, {0.1, 0.3, 0.0}}},
      {c4v_symm_list(), {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.25, 0.0}, {0.25, 0.0, 0.0}}}};
  utils::TimerManager timer;
  timer.add("LR_W_BASIS");
  timer.add("LR_W_BLOCK_MULT");
  long n_real_leg = 0, n_c1_anti = 0, n_pair_leg = 0, n_rejected = 0, n_cases = 0, n_small_block = 0, n_big_block = 0;
  std::vector<ComplexType> tmp, work;
  for (long n : {4L, 8L})
    for (auto& [list, xs] : groups) {
      const long Np = n * n;
      auto ps = square_mesh_pivots(n, list);
      for (size_t ix = 0; ix < xs.size(); ++ix) {
        auto xl = xs[ix], xr = xs[(ix + 1) % xs.size()];
        nda::array<double, 1> l = {xl[0], xl[1], xl[2]}, r = {xr[0], xr[1], xr[2]};
        auto left = make_little_group_basis(ps, list, l);
        auto right = make_little_group_basis(ps, list, r);
        nda::array<ComplexType, 2> L = physical_symmetric_matrix(list, xl, n, 6, 17, true);
        nda::array<ComplexType, 2> R = physical_symmetric_matrix(list, xr, n, 6, 23, true);
        nda::array<ComplexType, 2> X = random_hermitian(Np, 1) + ComplexType(0, 1) * random_hermitian(Np, 2);
        nda::array<ComplexType, 2> T(Np, Np), Y(Np, Np), ref(Np, Np), Xw(Np, Np), Z(Np, Np);
        nda::blas::gemm(ComplexType(1), L, X, ComplexType(0), Y);
        nda::blas::gemm(ComplexType(1), Y, R, ComplexType(0), ref);
        solvers::lr_w_leg a, b;
        REQUIRE(a.setup(left, L, tmp, T) < 1e-12);
        REQUIRE(b.setup(right, R, tmp, T) < 1e-12);
        REQUIRE((a.basis != nullptr) == (not left.trivial()));
        REQUIRE((b.basis != nullptr) == (not right.trivial()));
        // dense W X W for a trivial basis
        Xw = X;
        if (a.basis) a.apply<false>(Xw, Y, T, work, timer); else nda::blas::gemm(ComplexType(1), L, X, ComplexType(0), Y);
        if (b.basis) b.apply<true>(Y, Z, T, work, timer); else nda::blas::gemm(ComplexType(1), Y, R, ComplexType(0), Z);
        REQUIRE(nda::frobenius_norm(Z - ref) < 1e-13 * nda::frobenius_norm(ref));
        ++n_cases;
        for (auto const* bs : {&left, &right}) {
          if (bs->n_H == 1 and bs->n_anti > 0) ++n_c1_anti;
          for (long g = 0; g < bs->plan.n_blocks(); ++g) (bs->plan.rows_ptr[g + 1] - bs->plan.rows_ptr[g] <= 4 ? n_small_block : n_big_block)++;
          for (long i = 0; i < bs->n_irrep(); ++i) {
            if (bs->irrep_kind[i] == lg_real) ++n_real_leg;
            if (bs->irrep_kind[i] == lg_pair_conj) ++n_pair_leg;
          }
        }
        // negative controls
        solvers::lr_w_leg bad;
        if (left.n_anti > 0 and not left.trivial()) {
          nda::array<ComplexType, 2> Lh = physical_symmetric_matrix(list, xl, n, 6, 17, false);
          REQUIRE(bad.setup(left, Lh, tmp, T) > 1e-7);
          REQUIRE(bad.basis == nullptr);
          ++n_rejected;
        }
        if (not left.trivial()) {
          solvers::lr_w_leg invalid;
          REQUIRE(invalid.setup(left, random_hermitian(Np, 41), tmp, T) > 1e-7);
          REQUIRE(invalid.basis == nullptr);
        }
      }
    }
  REQUIRE(n_cases >= 20);
  REQUIRE(n_real_leg > 0);      // the dgemm path of lg_real blocks is exercised
  REQUIRE(n_pair_leg > 0);      // the conjugate-partner blocks are exercised
  REQUIRE(n_c1_anti > 0);       // |H| = 1 with an antiunitary element is a blocked leg
  REQUIRE(n_rejected > 0);
  REQUIRE(n_small_block > 0);   // register path of lr_block_map (orbit blocks of at most 4 pivots)
  REQUIRE(n_big_block > 0);     // gather + zgemm path (blocks of more than 4 pivots)
}

// make_little_group_basis with the antiunitary elements (gT, Rinv_g^T x = -x mod 1) on the C4 and C4v fixtures, at points with an
// antiunitary element and a trivial (C1) or nontrivial little group, one of them with an umklapp element (x = (1/2, 0, 0): y = x, not -x),
// and one without antiunitary elements (x = (0.1, 0.3, 0)). Compared: the matrix of physical_symmetric_matrix(magnetic) built from the
// Bloch-function law (not from make_little_group_rep) with the representation:
//   - invariant under every D_g and under D_a conj(.) D_a^H (<= 1e-13 relative), A_0^2 an element of the little group (<= 1e-14);
//   - block-diagonal with equal copies; the blocks of lg_real irreps are real (<= 1e-13), those of a conjugate pair are conjugate
//     (<= 1e-13); an H_x-symmetric matrix without the antiunitary terms has complex blocks in some real irrep with m > 1
//     (the reality has teeth);
//   - the blocks reproduce the matrix (<= 1e-13 relative); a random Hermitian M gives the magnetic average
//     (1/2) (P_H M + D_a conj(P_H M) D_a^H) (<= 1e-13 relative);
//   - sum_i d_i m_i = Np, partners of a pair have equal d and m, cost_ratio <= the unitary ratio; at least one real irrep and, for the C4
//     point group at Gamma, one conjugate pair (E+, E-) occur across the cases.
TEST_CASE("little_group_basis_antiunitary", "[pivot_symmetry]") {
  const long n = 4, Np = n * n;
  struct group_t { std::vector<utils::symm_op> list; std::vector<std::array<double, 3>> xs; };
  std::vector<group_t> groups = {{c4_symm_list(), {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.0, 0.0}, {0.1, 0.3, 0.0}}},
                                 {c4v_symm_list(), {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.25, 0.0}, {0.25, 0.0, 0.0}}}};
  long n_real = 0, n_pair = 0, n_anti_cases = 0, n_complex_without_A = 0;
  for (auto& grp : groups)
    for (auto const& xa : grp.xs) {
      auto ps = c4_pivot_symmetry(grp.list);
      nda::array<double, 1> x = {xa[0], xa[1], xa[2]};
      auto rep = make_little_group_rep(ps, grp.list, x);
      auto basis = make_little_group_basis(ps, grp.list, x);
      REQUIRE(basis.n_anti == rep.n_anti);
      REQUIRE(little_group_antiunitary_square_defect(rep) <= 1e-14);
      long ncol = 0;
      for (long i = 0; i < basis.n_irrep(); ++i) {
        ncol += basis.irrep_dim[i] * basis.irrep_mult[i];
        long p = basis.irrep_partner[i];
        REQUIRE(basis.irrep_dim[p] == basis.irrep_dim[i]);
        REQUIRE(basis.irrep_mult[p] == basis.irrep_mult[i]);
        if (basis.irrep_kind[i] == lg_pair_first) { REQUIRE(basis.irrep_kind[p] == lg_pair_conj); REQUIRE(p > i); ++n_pair; }
        if (basis.irrep_kind[i] == lg_real) ++n_real;
        if (rep.n_anti == 0) REQUIRE(basis.irrep_kind[i] == lg_complex);
      }
      REQUIRE(ncol == Np);
      if (rep.n_anti == 0) { REQUIRE(basis.trivial() == (rep.size() == 1)); continue; }
      ++n_anti_cases;
      REQUIRE(not basis.trivial());
      REQUIRE(basis.cost_ratio() <= 1.0 + 1e-12);
      // 1. a magnetic-group-invariant matrix is invariant under D_g and A_0
      auto Mm = physical_symmetric_matrix(grp.list, xa, n, 6, 11, true);
      double nM = nda::frobenius_norm(Mm);
      REQUIRE(nda::frobenius_norm(little_group_average(rep, Mm) - Mm) <= 1e-13 * nM);
      REQUIRE(nda::frobenius_norm(antiunitary_image(rep, Mm) - Mm) <= 1e-13 * nM);
      // 2. blocks: equal copies, real for lg_real, conjugate for a pair, and they reproduce the matrix
      std::vector<ComplexType> T;
      for (long i = 0; i < basis.n_irrep(); ++i) {
        long m = basis.irrep_mult[i];
        nda::array<ComplexType, 2> B0(m, m), Br(m, m), Bp(m, m);
        to_irrep_block(i, Mm, basis, B0, T, 0);
        double nB = nda::frobenius_norm(B0);
        for (long r = 1; r < basis.irrep_dim[i]; ++r) {
          to_irrep_block(i, Mm, basis, Br, T, r);
          REQUIRE(nda::frobenius_norm(Br - B0) <= 1e-13 * nB);
        }
        if (basis.irrep_kind[i] == lg_real) {
          REQUIRE(nda::frobenius_norm(nda::imag(B0)) <= 1e-13 * nB);
          // without the antiunitary terms the same block is complex
          auto Mh = physical_symmetric_matrix(grp.list, xa, n, 6, 11, false);
          nda::array<ComplexType, 2> Bh(m, m);
          to_irrep_block(i, Mh, basis, Bh, T, 0);
          if (nda::frobenius_norm(nda::imag(Bh)) > 1e-3 * nda::frobenius_norm(Bh)) ++n_complex_without_A;
        }
        if (basis.irrep_kind[i] == lg_pair_first) {
          to_irrep_block(basis.irrep_partner[i], Mm, basis, Bp, T, 0);
          REQUIRE(nda::frobenius_norm(Bp - nda::conj(B0)) <= 1e-13 * nB);
        }
      }
      auto flat = magnetic_blocks_flat(Mm, basis, false);
      REQUIRE(nda::frobenius_norm(from_irrep_blocks_flat(flat, basis) - Mm) <= 1e-13 * nM);
      // 3. a random Hermitian M: blocks of the magnetic average (Schur average over the rows, real part / pair average)
      auto M = random_hermitian(Np, 13);
      auto Mh = little_group_average(rep, M);
      nda::array<ComplexType, 2> M_mag = 0.5 * (Mh + antiunitary_image(rep, Mh));
      auto flatM = magnetic_blocks_flat(M, basis, true);
      REQUIRE(nda::frobenius_norm(from_irrep_blocks_flat(flatM, basis) - M_mag) <= 1e-13 * nda::frobenius_norm(M_mag));
    }
  REQUIRE(n_anti_cases >= 7);
  REQUIRE(n_real > 0);
  REQUIRE(n_pair > 0);
  REQUIRE(n_complex_without_A > 0);   // a real irrep with m > 1 has complex blocks for an H_x-symmetric matrix without the A terms
}

// The unwrapped y of the antiunitary phase theta_a(P) = exp(i x.r_P) / exp(i y.r_{pi_a P}): at x = (1/2, 0, 0) the identity is
// antiunitary with y = x = -x + (1, 0, 0). The law of the physical matrix holds for y = x (A_0 = K) and fails for y = -x
// (D_a = diag(exp(i x.r_P) / exp(-i x.r_P))): the check has teeth for the unwrapped y.
TEST_CASE("antiunitary_phase_unwrapped_y", "[pivot_symmetry]") {
  const long n = 4, Np = n * n;
  auto list = c4_symm_list();
  auto ps = c4_pivot_symmetry(list);
  std::array<double, 3> xa = {0.5, 0.0, 0.0};
  nda::array<double, 1> x = {0.5, 0.0, 0.0};
  auto rep = make_little_group_rep(ps, list, x);
  REQUIRE(rep.n_anti > 0);
  auto Mm = physical_symmetric_matrix(list, xa, n, 6, 11, true);
  REQUIRE(nda::frobenius_norm(antiunitary_image(rep, Mm) - Mm) <= 1e-13 * nda::frobenius_norm(Mm));
  // y = -x: theta(P) = exp(i x.r_P) / exp(-i x.r_{pi P}) with pi the permutation of the same element
  nda::array<double, 1> mx = {-0.5, 0.0, 0.0};
  nda::array<ComplexType, 1> ph_x(Np), ph_y(Np);
  utils::rspace_phase_factor(x, ps.mesh, ps.pivots, ph_x);
  utils::rspace_phase_factor(mx, ps.mesh, ps.pivots, ph_y);
  auto rep_wrong = rep;
  for (long P = 0; P < Np; ++P) rep_wrong.anti_theta(P) = ph_x(P) / ph_y(rep.anti_perm(P));
  REQUIRE(nda::frobenius_norm(antiunitary_image(rep_wrong, Mm) - Mm) > 0.1 * nda::frobenius_norm(Mm));
}

/**
 * B_i = F_{i,0}^H M F_{i,0} of every irrep (row 0) from the whole Np x Np matrix M, into the flat store `blocks` (the same blocks as
 * to_irrep_block(i, M, b, ., ., 0), in one pass over M, to_irrep_blocks_first_row_tile on the whole matrix). M must be contiguous along its
 * second index.
 */
static void to_irrep_blocks_first_row(nda::ArrayOfRank<2> auto const& M, little_group_basis_t const& b, ComplexType* blocks,
                                      std::vector<ComplexType>& T) {
  long Np = b.Np;
  utils::check(M.extent(0) == Np and M.extent(1) == Np and M.indexmap().strides()[1] == 1,
               "to_irrep_blocks_first_row: matrix of shape ({}, {}) with column stride {} for Np = {}", M.extent(0), M.extent(1),
               M.indexmap().strides()[1], Np);
  to_irrep_blocks_first_row_tile(&M(0, 0), M.indexmap().strides()[0], 0, Np, 0, Np, b, blocks, T);
}

// to_irrep_blocks_first_row, solve_W_irrep_store and from_irrep_blocks on the C4 and C4v fixtures (unitary and antiunitary elements) against the dense formula
// W_c = Z (I - Pi Z)^{-1} - Z with an explicit inverse, for a Pi <= 0 and Z > 0 invariant under the magnetic little group, built from the
// Bloch-function law (the Z blocks come from to_irrep_block_magnetic); tolerance 1e-12 (round-off of a 16 x 16 solve). Includes the real
// block path (lg_real), the conjugate pair (lg_pair_conj) and the C1 point with one antiunitary element (x = (1/4, 0, 0)).
TEST_CASE("dyson_W_irrep_blocks", "[pivot_symmetry]") {
  const long n = 4, Np = n * n;
  std::vector<std::pair<std::vector<utils::symm_op>, std::vector<std::array<double, 3>>>> groups = {
      {c4_symm_list(), {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.0, 0.0}, {0.1, 0.3, 0.0}}},
      {c4v_symm_list(), {{0.0, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.25, 0.0}, {0.25, 0.0, 0.0}}}};
  for (auto& [list, xs] : groups)
    for (auto const& xa : xs) {
      auto ps = c4_pivot_symmetry(list);
      nda::array<double, 1> x = {xa[0], xa[1], xa[2]};
      auto basis = make_little_group_basis(ps, list, x);
      // 1. magnetic-group-symmetric Pi <= 0 and Z > 0
      nda::array<ComplexType, 2> Pi = -1.0 * physical_symmetric_matrix(list, xa, n, 6, 3, true) / double(Np);
      nda::array<ComplexType, 2> Z = physical_symmetric_matrix(list, xa, n, 6, 5, true) / double(Np);
      for (long p = 0; p < Np; ++p) Z(p, p) += 1.0;
      // 2. dense reference with an explicit inverse
      nda::matrix<ComplexType> A = nda::eye<ComplexType>(Np) - nda::matmul(Pi, Z);
      nda::matrix<ComplexType> W_ref = nda::matmul(Z, nda::inverse(A)) - Z;
      // 3. block solve
      std::vector<ComplexType> Zflat;
      if (basis.trivial()) Zflat.assign(Z.data(), Z.data() + Np * Np);
      else Zflat = magnetic_blocks_flat(Z, basis, true);
      nda::array<ComplexType, 2> W = Pi;
      w_irrep_workspace_t ws;
      std::vector<ComplexType> store, T;
      if (basis.trivial()) store.assign(Pi.data(), Pi.data() + Np * Np);
      else { store.resize(basis.block_elements()); to_irrep_blocks_first_row(Pi, basis, store.data(), T); }
      REQUIRE(solve_W_irrep_store(basis, Zflat.data(), store.data(), ws) == 0);
      if (basis.trivial()) std::copy(store.begin(), store.end(), W.data());
      else from_irrep_blocks(store.data(), basis, W, T);
      REQUIRE(nda::frobenius_norm(W - W_ref) <= 1e-12 * nda::frobenius_norm(W_ref));
    }
}

// to_irrep_blocks_first_row and from_irrep_blocks (one pass over the matrix, dense axpy per block of the plan) against the scalar sparse
// loops they replace, to_irrep_block with r = 0 and from_irrep_block_add per irrep, on a random (not symmetric) Hermitian M and random
// blocks, so that every entry of the transform is exercised, on 4x4 and 8x8 meshes under C4 and C4v at the points of the basis tests
// (all kinds of irrep, complex / real / conjugate pair; |H| = 1 with an antiunitary element). <= 1e-13 relative in the L2 norm. Also the
// plan: its blocks partition the pivots, hold as many columns as pivots, and F_g is unitary (<= 1e-13).
TEST_CASE("irrep_transforms_dense", "[pivot_symmetry]") {
  std::vector<std::pair<std::vector<utils::symm_op>, std::vector<std::array<double, 3>>>> groups = {
      {c4_symm_list(), {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.0, 0.0}, {0.1, 0.3, 0.0}}},
      {c4v_symm_list(), {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.25, 0.0}, {0.25, 0.0, 0.0}}}};
  long n_checked = 0;
  for (long n : {4L, 8L})
    for (auto& [list, xs] : groups)
      for (auto const& xa : xs) {
        long Np = n * n;
        auto ps = square_mesh_pivots(n, list);
        nda::array<double, 1> x = {xa[0], xa[1], xa[2]};
        auto basis = make_little_group_basis(ps, list, x);
        if (basis.trivial()) continue;
        ++n_checked;
        auto const& pl = basis.plan;
        // 1. plan: partition of the pivots, unitary F_g
        REQUIRE(pl.rows_ptr.back() == Np);
        REQUIRE(pl.cols_ptr.back() == Np);
        std::vector<int> seen(Np, 0);
        for (long r : pl.rows) ++seen[r];
        for (long P = 0; P < Np; ++P) REQUIRE(seen[P] == 1);
        for (long g = 0; g < pl.n_blocks(); ++g) {
          long s = pl.rows_ptr[g + 1] - pl.rows_ptr[g];
          nda::array_view<ComplexType, 2> Fg({s, s}, const_cast<ComplexType*>(pl.F.data()) + pl.F_offset[g]);   // Fg(p, t)
          nda::array<ComplexType, 2> G = nda::matmul(nda::dagger(Fg), Fg);
          REQUIRE(nda::frobenius_norm(G - nda::eye<ComplexType>(s)) <= 1e-13 * std::sqrt(double(s)));
        }
        // 2. to: the blocks of a random matrix
        auto M = random_hermitian(Np, 17 + n);
        std::vector<ComplexType> T, blocks_new(basis.block_elements()), blocks_old = to_irrep_blocks_flat(M, basis);
        to_irrep_blocks_first_row(M, basis, blocks_new.data(), T);
        double d = 0.0, nrm = 0.0;
        for (long e = 0; e < basis.block_elements(); ++e) { d += std::norm(blocks_new[e] - blocks_old[e]); nrm += std::norm(blocks_old[e]); }
        REQUIRE(std::sqrt(d) <= 1e-13 * std::sqrt(nrm));
        // 3. from: random blocks
        std::mt19937 gen(5 + n);
        std::normal_distribution<double> nd(0.0, 1.0);
        for (auto& v : blocks_new) v = ComplexType(nd(gen), nd(gen));
        auto M_old = from_irrep_blocks_flat(blocks_new, basis);
        nda::array<ComplexType, 2> M_new(Np, Np);
        M_new = ComplexType(7.0, 7.0);   // overwritten
        from_irrep_blocks(blocks_new.data(), basis, M_new, T);
        REQUIRE(nda::frobenius_norm(M_new - M_old) <= 1e-13 * nda::frobenius_norm(M_old));
      }
  REQUIRE(n_checked >= 12);
}

// square_mesh_pivots with the pivots relabelled orbit by orbit of symm_list (block_start = first label of each orbit), the closed pivot
// blocks at which the tau-side (P, Q) tiles of pivot_permutation are cut.
static pivot_symmetry_t orbit_ordered_mesh_pivots(long n, std::vector<utils::symm_op> const& symm_list) {
  auto ps = square_mesh_pivots(n, symm_list);
  long Np = n * n, nsym = symm_list.size();
  std::vector<long> order, label(Np, -1);
  ps.block_start.clear();
  for (long P0 = 0; P0 < Np; ++P0) {
    if (label[P0] >= 0) continue;
    ps.block_start.push_back(long(order.size()));
    std::vector<long> stack = {P0};
    label[P0] = 0;
    while (not stack.empty()) {
      long P = stack.back(); stack.pop_back();
      order.push_back(P);
      for (long g = 0; g < nsym; ++g) {
        long Q = ps.op_perm(g, P);
        if (label[Q] < 0) { label[Q] = 0; stack.push_back(Q); }
      }
    }
  }
  for (long L = 0; L < Np; ++L) label[order[L]] = L;
  auto op_perm = ps.op_perm;
  for (long L = 0; L < Np; ++L) ps.pivots(L) = order[L];
  for (long g = 0; g < nsym; ++g)
    for (long L = 0; L < Np; ++L) ps.op_perm(g, L) = label[op_perm(g, order[L])];
  return ps;
}

// The tile transforms of dyson_W_tau_irreps (to_irrep_blocks_first_row_tile, from_irrep_blocks_tile, irrep_tile_entry_lists) against the
// whole-matrix transforms of the scalar loops (to_irrep_block with r = 0, from_irrep_block_add), on a random Hermitian M and random blocks, with
// the P and Q axes cut at closed pivot blocks (pivot_block_cuts) into 1 x 1, 2 x 3, 3 x 2 and 4 x 4 tiles, for C4 and C4v at the points of
// the basis tests, trivial bases included (the tile is then the dense tile). The entry lists of the tiles partition the entries of the blocks
// (each position once), the entries of the tiles equal the reference blocks, and the tiles of the expansion, made from a store that holds the
// entries of the tile only (NaN elsewhere), equal the tiles of the reference matrix. <= 1e-13 relative in the L2 norm.
TEST_CASE("irrep_tile_transforms", "[pivot_symmetry]") {
  std::vector<std::pair<std::vector<utils::symm_op>, std::vector<std::array<double, 3>>>> groups = {
      {c4_symm_list(), {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.0, 0.0}, {0.1, 0.3, 0.0}}},
      {c4v_symm_list(), {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.25, 0.0}, {0.25, 0.0, 0.0}}}};
  long n_checked = 0, n_tiled = 0;
  for (long n : {4L, 8L})
    for (auto& [list, xs] : groups)
      for (auto const& xa : xs) {
        long Np = n * n;
        auto ps = orbit_ordered_mesh_pivots(n, list);
        nda::array<double, 1> x = {xa[0], xa[1], xa[2]};
        auto basis = make_little_group_basis(ps, list, x);
        ++n_checked;
        long n_entries = basis.trivial() ? Np * Np : basis.block_elements();
        auto M = random_hermitian(Np, 31 + n);
        std::vector<ComplexType> blocks_ref, blocks_rand;
        nda::array<ComplexType, 2> M_ref(Np, Np);
        if (not basis.trivial()) {
          blocks_ref = to_irrep_blocks_flat(M, basis);
          std::mt19937 gen(9 + n);
          std::normal_distribution<double> nd(0.0, 1.0);
          blocks_rand.resize(n_entries);
          for (auto& v : blocks_rand) v = ComplexType(nd(gen), nd(gen));
          M_ref = from_irrep_blocks_flat(blocks_rand, basis);
        }
        for (auto [np_P, np_Q] : std::vector<std::pair<long, long>>{{1, 1}, {2, 3}, {3, 2}, {4, 4}}) {
          if (long(ps.block_start.size()) < std::max(np_P, np_Q)) continue;
          ++n_tiled;
          auto P_cuts = pivot_block_cuts(ps.block_start, Np, np_P), Q_cuts = pivot_block_cuts(ps.block_start, Np, np_Q);
          auto chunk_of = [](std::vector<long> const& cuts, long p) { return long(std::upper_bound(cuts.begin(), cuts.end(), p) - cuts.begin()) - 1; };
          auto lists = irrep_tile_entry_lists(basis, np_P * np_Q, [&](long P, long Q) { return chunk_of(P_cuts, P) * np_Q + chunk_of(Q_cuts, Q); });
          // 1. the lists partition the positions
          std::vector<int> seen(n_entries, 0);
          for (auto const& l : lists) for (int e : l) ++seen[e];
          for (long e = 0; e < n_entries; ++e) REQUIRE(seen[e] == 1);
          nda::array<ComplexType, 2> M_new(Np, Np);
          double d_to = 0.0, n_to = 0.0;
          for (long iP = 0; iP < np_P; ++iP)
            for (long iQ = 0; iQ < np_Q; ++iQ) {
              long P0 = P_cuts[iP], NP = P_cuts[iP + 1] - P_cuts[iP], Q0 = Q_cuts[iQ], NQ = Q_cuts[iQ + 1] - Q_cuts[iQ];
              auto const& pos = lists[iP * np_Q + iQ];
              nda::array<ComplexType, 2> tile = M(nda::range(P0, P0 + NP), nda::range(Q0, Q0 + NQ));
              std::vector<ComplexType> store(n_entries, ComplexType(std::nan(""), std::nan("")));
              if (basis.trivial()) {
                // 2. dense tile: the entries are the tile, row-major
                REQUIRE(long(pos.size()) == NP * NQ);
                for (long a = 0; a < NP; ++a) for (long c = 0; c < NQ; ++c) REQUIRE(pos[a * NQ + c] == (P0 + a) * Np + Q0 + c);
                continue;
              }
              // 2. to: the entries of the tile against the reference blocks
              std::vector<ComplexType> T, got(n_entries);
              to_irrep_blocks_first_row_tile(tile.data(), NQ, P0, NP, Q0, NQ, basis, got.data(), T);
              for (int e : pos) { d_to += std::norm(got[e] - blocks_ref[e]); n_to += std::norm(blocks_ref[e]); }
              // 3. from: the tile of the expansion from the entries of the tile only
              for (int e : pos) store[e] = blocks_rand[e];
              nda::array<ComplexType, 2> out(NP, NQ);
              out = ComplexType(7.0, 7.0);   // overwritten
              std::vector<ComplexType> Rv;
              from_irrep_blocks_tile(store.data(), basis, out.data(), NQ, P0, NP, Q0, NQ, Rv);
              nda::array<ComplexType, 2> ref_tile = M_ref(nda::range(P0, P0 + NP), nda::range(Q0, Q0 + NQ));
              REQUIRE(nda::frobenius_norm(out - ref_tile) <= 1e-13 * nda::frobenius_norm(M_ref));
            }
          if (not basis.trivial()) REQUIRE(std::sqrt(d_to) <= 1e-13 * std::sqrt(n_to));
        }
      }
  REQUIRE(n_checked >= 20);
  REQUIRE(n_tiled >= 40);
}

// Unordered pair orbits (pair_orbit_selection_t, make_pair_orbit_maps / unpack_pair_orbits / project_little_group with the selection)
// on the 8x8x1 mesh with C4 and C4v, orbit-ordered pivots, tiles cut at closed blocks (2 x 2 and 3 x 2 grids):
//   (1) every unordered pair of closed blocks is selected in exactly one orientation, the diagonal blocks stay whole; the selection is
//       reproducible (a second call gives the same one: every rank must obtain it alone);
//   (2) the representatives of the folded maps are the selected ones of the unfolded maps, and their number is
//       (unfolded - diagonal-block orbits) / 2 + diagonal-block orbits summed over the tiles; no tile gets more than the unfolded maximum;
//   (3) unpack_pair_orbits writes the selected pairs (equal to the unfolded unpack of the same representatives) and leaves the others
//       untouched (a sentinel);
//   (4) project_little_group with the mask equals the unmasked projection on the selected pairs and leaves the others untouched.
TEST_CASE("pair_orbits_unordered", "[pivot_symmetry]") {
  const long n = 8, Np = n * n;
  std::vector<std::array<double, 3>> xs = {{0.25, 0.0, 0.0}, {0.125, 0.25, 0.0}, {0.5, 0.5, 0.0}, {0.0, 0.0, 0.0}};
  long nx = xs.size();
  nda::array<double, 2> x_crys(nx, 3);
  for (long ix = 0; ix < nx; ++ix) for (int a = 0; a < 3; ++a) x_crys(ix, a) = xs[ix][a];
  nda::array<long, 1> kp_grid{n, n, 1};
  long n_checked = 0;
  for (auto const& list : {c4_symm_list(), c4v_symm_list()})
    for (auto [np_P, np_Q] : std::vector<std::pair<long, long>>{{2, 2}, {3, 2}}) {
      auto ps = orbit_ordered_mesh_pivots(n, list);
      REQUIRE(long(ps.block_start.size()) >= std::max(np_P, np_Q));
      auto P_cuts = pivot_block_cuts(ps.block_start, Np, np_P), Q_cuts = pivot_block_cuts(ps.block_start, Np, np_Q);
      auto sel = make_pair_orbit_selection(ps, P_cuts, Q_cuts);
      auto sel2 = make_pair_orbit_selection(ps, P_cuts, Q_cuts);
      long nb = sel.n_blocks();
      REQUIRE(nb == long(ps.block_start.size()));
      // 1. orientation
      for (long o = 0; o < nb; ++o) {
        REQUIRE(sel.selected(o, o));
        for (long o2 = 0; o2 < nb; ++o2) {
          REQUIRE(sel.selected(o, o2) == sel2.selected(o, o2));
          if (o != o2) REQUIRE(sel.selected(o, o2) != sel.selected(o2, o));
        }
      }
      long n_unf = 0, n_fold = 0, n_diag = 0, max_unf = 0, max_fold = 0;
      for (long iP = 0; iP < np_P; ++iP)
        for (long iQ = 0; iQ < np_Q; ++iQ) {
          long P0 = P_cuts[iP], NP = P_cuts[iP + 1] - P0, Q0 = Q_cuts[iQ], NQ = Q_cuts[iQ + 1] - Q0;
          auto mu = make_pair_orbit_maps(ps, list, x_crys, kp_grid, P0, NP, Q0, NQ);
          auto mf = make_pair_orbit_maps(ps, list, x_crys, kp_grid, P0, NP, Q0, NQ, sel.local_mask(P0, NP, Q0, NQ));
          // 2. representatives
          std::set<std::pair<long, long>> unf_selected;
          for (auto [a, c] : mu.reps) {
            if (sel(P0 + a, Q0 + c)) unf_selected.insert({a, c});
            if (sel.block_of[P0 + a] == sel.block_of[Q0 + c]) ++n_diag;
          }
          REQUIRE(unf_selected == std::set<std::pair<long, long>>(mf.reps.begin(), mf.reps.end()));
          n_unf += mu.reps.size(); n_fold += mf.reps.size();
          max_unf = std::max<long>(max_unf, mu.reps.size()); max_fold = std::max<long>(max_fold, mf.reps.size());
          // 3. unpack: the same value for the same representative pair at the same mesh row
          nda::array<ComplexType, 2> rep_u(n * n, mu.reps.size()), rep_f(n * n, mf.reps.size());
          auto val = [&](long row, long a, long c) { return ComplexType(std::sin(1.0 + 3.1 * row + 0.37 * (P0 + a) + 0.011 * (Q0 + c) * (Q0 + c)), std::cos(0.7 * row + 1.3 * (P0 + a) * (Q0 + c))); };
          for (size_t col = 0; col < mu.reps.size(); ++col) for (long row = 0; row < n * n; ++row) rep_u(row, col) = val(row, mu.reps[col].first, mu.reps[col].second);
          for (size_t col = 0; col < mf.reps.size(); ++col) for (long row = 0; row < n * n; ++row) rep_f(row, col) = val(row, mf.reps[col].first, mf.reps[col].second);
          nda::array<ComplexType, 3> out_u(nx, NP, NQ), out_f(nx, NP, NQ);
          out_f = ComplexType(77.0, -3.0);   // sentinel of the pairs that are not written
          unpack_pair_orbits(rep_u, out_u, mu);
          unpack_pair_orbits(rep_f, out_f, mf);
          for (long ix = 0; ix < nx; ++ix)
            for (long a = 0; a < NP; ++a)
              for (long c = 0; c < NQ; ++c) {
                if (sel(P0 + a, Q0 + c)) REQUIRE(out_f(ix, a, c) == out_u(ix, a, c));
                else REQUIRE(out_f(ix, a, c) == ComplexType(77.0, -3.0));
              }
          // 4. projection with the mask
          for (bool magnetic : {false, true}) {
            auto proj = make_little_group_projector(ps, list, x_crys, P0, NP, Q0, NQ, magnetic);
            std::mt19937 gen(5 + iP * 7 + iQ);
            std::normal_distribution<double> nd(0.0, 1.0);
            nda::array<ComplexType, 3> M(nx, NP, NQ);
            for (long i = 0; i < M.size(); ++i) M.data()[i] = ComplexType(nd(gen), nd(gen));
            nda::array<ComplexType, 3> M_full(M), M_mask(M);
            project_little_group(M_full, proj);
            project_little_group(M_mask, proj, &mf.selected);
            for (long ix = 0; ix < nx; ++ix)
              for (long a = 0; a < NP; ++a)
                for (long c = 0; c < NQ; ++c) {
                  if (sel(P0 + a, Q0 + c)) REQUIRE(M_mask(ix, a, c) == M_full(ix, a, c));
                  else REQUIRE(M_mask(ix, a, c) == M(ix, a, c));
                }
          }
          ++n_checked;
        }
      // 2. counts: every unordered orbit once, the diagonal-block orbits whole
      REQUIRE(2 * (n_fold - n_diag) == n_unf - n_diag);
      REQUIRE(max_fold <= max_unf);
    }
  REQUIRE(n_checked >= 10);
}

// Half-spectrum path of the real pair orbits (half_spectrum_rows, permute_pivot_pairs, fft_kR_t::half_to_real / real_to_half,
// real_to_half_read_rows, unpack_pair_orbits with slot_row) against the complex path (all mesh rows, k_to_R_mesh_ordered /
// R_to_k_mesh_ordered, unpack_pair_orbits), on the 8x8x3 k mesh (n2 = 3: slots with m2 = 2 are not in the half spectrum, and most
// slots are not TRIM, so a wrong -s or a missing conj changes the result), C4, unordered orbits, identity pivot maps:
//   (1) k -> R: G(k) with G(-k) = conj G(k) permuted to the half rows and transformed by half_to_real equals the real part of the
//       c2c transform of the permuted full rows, whose imaginary part is round-off; the half rows of the points s instead of -s differ;
//   (2) R -> k: for a real X(R) on the representative columns, unpack_pair_orbits of the r2c output with the read map equals the unpack
//       of the c2c transform, on the selected pairs and the sentinel of the others; a read map without the conjugation differs.
TEST_CASE("pair_orbits_real_half_spectrum", "[pivot_symmetry]") {
  const long n = 8, nz = 3, Np = n * n, nk = n * n * nz;
  const double tpi = 2.0 * M_PI;
  auto symm_list = c4_symm_list();
  auto ps = orbit_ordered_mesh_pivots(n, symm_list);
  auto cuts = pivot_block_cuts(ps.block_start, Np, 1);
  auto sel = make_pair_orbit_selection(ps, cuts, cuts);
  nda::array<long, 1> kp_grid{n, n, nz};
  nda::array<double, 2> x_crys = {{0.25, 0.125, 1.0 / 3.0}, {0.5, 0.5, 0.0}, {0.0, 0.0, 2.0 / 3.0}};
  const long nx = x_crys.extent(0);
  auto m = make_pair_orbit_maps(ps, symm_list, x_crys, kp_grid, 0, Np, 0, Np, sel.local_mask(0, Np, 0, Np));
  const long nrep = m.reps.size();

  nda::array<double, 2> kpts(nk, 3);
  for (long p = 0; p < nk; ++p) {
    kpts(p, 0) = tpi * double(p / (n * nz)) / n;
    kpts(p, 1) = tpi * double((p / nz) % n) / n;
    kpts(p, 2) = tpi * double(p % nz) / nz;
  }
  math::fft::fft_kR_t fft(kpts, nda::eye<double>(3), kp_grid);
  const long nkh = fft.nkpts_half();
  auto rel = [](auto const& a, auto const& b) {   // ||a - b|| / ||b|| over the elements (a, b contiguous arrays of one shape)
    double d = 0.0, nb = 0.0;
    for (long i = 0; i < b.size(); ++i) { d += std::norm(a.data()[i] - b.data()[i]); nb += std::norm(b.data()[i]); }
    return std::sqrt(d / nb);
  };
  auto norm_of = [](auto const& a) { double s = 0.0; for (long i = 0; i < a.size(); ++i) s += std::norm(a.data()[i]); return std::sqrt(s); };
  std::mt19937 gen(17);
  std::normal_distribution<double> nd(0.0, 1.0);

  // 1. k -> R
  {
    // G(s) with G(-s) = conj G(s) at every pivot pair; identity maps with one map row per mesh slot
    nda::array<ComplexType, 3> G(nk, Np, Np);
    for (long s = 0; s < nk; ++s) {
      long ms = fft.minus_slot(s);
      if (ms < s) continue;
      for (long P = 0; P < Np; ++P)
        for (long Q = 0; Q < Np; ++Q) {
          ComplexType v(nd(gen), s == ms ? 0.0 : nd(gen));
          G(s, P, Q) = v;
          G(ms, P, Q) = std::conj(v);
        }
    }
    local_pivot_maps_t maps{nda::array<long, 2>(nk, Np), nda::array<long, 2>(nk, Np), nda::array<ComplexType, 2>(nk, Np),
                            nda::array<ComplexType, 2>(nk, Np)};
    for (long s = 0; s < nk; ++s)
      for (long P = 0; P < Np; ++P) { maps.perm_P(s, P) = P; maps.perm_Q(s, P) = P; maps.phase_P(s, P) = 1.0; maps.phase_Q_conj(s, P) = 1.0; }
    std::vector<pivot_row_t> rows;
    for (long s = 0; s < nk; ++s) rows.push_back({s, s, s, false});
    nda::array<ComplexType, 2> G_full(nk, nrep), G_half(nkh, nrep), G_half_wrong(nkh, nrep);
    permute_pivot_pairs(G, G_full, maps, m, rows);
    permute_pivot_pairs(G, G_half, maps, m, half_spectrum_rows(rows, fft));
    for (auto r : rows) {   // the point s itself at its half row, not -s
      r.out_row = fft.half_row(r.out_row);
      if (r.out_row >= 0) permute_pivot_pairs(G, G_half_wrong, maps, m, std::vector<pivot_row_t>{r});
    }
    fft.k_to_R_mesh_ordered(G_full);
    nda::array<double, 2> R_re(nk, nrep), R_wrong(nk, nrep), G_full_re(nk, nrep), G_full_im(nk, nrep);
    fft.half_to_real(G_half, R_re);
    fft.half_to_real(G_half_wrong, R_wrong);
    for (long p = 0; p < nk; ++p)
      for (long c = 0; c < nrep; ++c) { G_full_re(p, c) = G_full(p, c).real(); G_full_im(p, c) = G_full(p, c).imag(); }
    REQUIRE(norm_of(G_full_im) <= 1e-13 * norm_of(G_full_re));   // premise: R space is real
    REQUIRE(rel(R_re, G_full_re) < 1e-13);
    REQUIRE(rel(R_wrong, G_full_re) > 1e-2);
  }

  // 2. R -> k
  {
    nda::array<double, 2> X_R(nk, nrep);
    for (long i = 0; i < X_R.size(); ++i) X_R.data()[i] = nd(gen);
    nda::array<ComplexType, 2> X_k(nk, nrep), H(nkh, nrep);
    for (long p = 0; p < nk; ++p) for (long c = 0; c < nrep; ++c) X_k(p, c) = X_R(p, c);
    fft.R_to_k_mesh_ordered(X_k);   // sum_R e^{+ik.R} X(R)
    fft.real_to_half(X_R, H);
    auto read_rows = fft.real_to_half_read_rows();
    auto no_conj = read_rows;
    for (auto& r : no_conj) r.second = false;
    const ComplexType sentinel(77.0, -3.0);
    nda::array<ComplexType, 3> out_c(nx, Np, Np), out_r(nx, Np, Np), out_wrong(nx, Np, Np);
    out_c = sentinel; out_r = sentinel; out_wrong = sentinel;
    unpack_pair_orbits(X_k, out_c, m);
    unpack_pair_orbits(H, out_r, m, &read_rows);
    unpack_pair_orbits(H, out_wrong, m, &no_conj);
    REQUIRE(rel(out_r, out_c) < 1e-13);
    REQUIRE(rel(out_wrong, out_c) > 1e-2);
  }
}

// The unordered-orbit transforms of dyson_W_tau_irreps (irrep_tile_entry_lists with the selection, to_irrep_blocks_first_row_tile and
// from_irrep_blocks_tile with the selection, fill_hermitian_irrep_blocks) on a random Hermitian M, C4 and C4v at the points of
// irrep_tile_transforms (trivial bases, lg_real, pair and d = 2 irreps included), tiles cut at closed blocks (2 x 3, 3 x 2, 4 x 4):
//   (1) the half lists are a subset of the full lists, equal to the entries of selected block pairs, and every unselected entry's transpose
//       (j, k) <-> (k, j) is in the half lists (the fill is complete);
//   (2) the entries of the half lists computed from tiles whose unselected block pairs are NaN equal the reference blocks, and the blocks of
//       a store holding the half entries only, after fill_hermitian_irrep_blocks, equal the reference blocks (the whole dense matrix for
//       a trivial basis) <= 1e-13 relative;
//   (3) from_irrep_blocks_tile with the selection from a store of the half entries (the rest 0) gives the reference tile on the selected
//       block pairs and exactly 0 on the others.
TEST_CASE("irrep_tiles_unordered", "[pivot_symmetry]") {
  // the mirror group {E, x -> -x} has no inversion: a generic point has a trivial basis (dense matrices), (0, 0.3, 0) a real two-block one
  std::vector<utils::symm_op> mirror_list(2);
  for (long g = 0; g < 2; ++g) {
    for (int a = 0; a < 3; ++a)
      for (int c = 0; c < 3; ++c) mirror_list[g].R(a, c) = mirror_list[g].Rinv(a, c) = (a == c ? (g == 1 and a == 0 ? -1.0 : 1.0) : 0.0);
    mirror_list[g].ft = 0.0;
  }
  std::vector<std::pair<std::vector<utils::symm_op>, std::vector<std::array<double, 3>>>> groups = {
      {c4_symm_list(), {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.0, 0.0}, {0.1, 0.3, 0.0}}},
      {c4v_symm_list(), {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.25, 0.0}, {0.25, 0.0, 0.0}}},
      {mirror_list, {{0.1, 0.3, 0.0}, {0.0, 0.3, 0.0}}}};
  long n_checked = 0, n_tiled = 0, n_trivial = 0;
  for (long n : {4L, 8L})
    for (auto& [list, xs] : groups)
      for (auto const& xa : xs) {
        long Np = n * n;
        auto ps = orbit_ordered_mesh_pivots(n, list);
        nda::array<double, 1> x = {xa[0], xa[1], xa[2]};
        auto basis = make_little_group_basis(ps, list, x);
        ++n_checked;
        long n_entries = basis.trivial() ? Np * Np : basis.block_elements();
        auto M = random_hermitian(Np, 31 + n);
        std::vector<ComplexType> blocks_ref, blocks_rand;
        nda::array<ComplexType, 2> M_ref(Np, Np);
        if (not basis.trivial()) {
          blocks_ref = to_irrep_blocks_flat(M, basis);
          std::mt19937 gen(9 + n);
          std::normal_distribution<double> nd(0.0, 1.0);
          blocks_rand.resize(n_entries);
          for (auto& v : blocks_rand) v = ComplexType(nd(gen), nd(gen));
          M_ref = from_irrep_blocks_flat(blocks_rand, basis);
        } else {
          ++n_trivial;
        }
        for (auto [np_P, np_Q] : std::vector<std::pair<long, long>>{{2, 3}, {3, 2}, {4, 4}}) {
          if (long(ps.block_start.size()) < std::max(np_P, np_Q)) continue;
          ++n_tiled;
          auto P_cuts = pivot_block_cuts(ps.block_start, Np, np_P), Q_cuts = pivot_block_cuts(ps.block_start, Np, np_Q);
          auto sel = make_pair_orbit_selection(ps, P_cuts, Q_cuts);
          auto chunk_of = [](std::vector<long> const& cuts, long p) { return long(std::upper_bound(cuts.begin(), cuts.end(), p) - cuts.begin()) - 1; };
          auto tile_of = [&](long P, long Q) { return chunk_of(P_cuts, P) * np_Q + chunk_of(Q_cuts, Q); };
          auto lists_all = irrep_tile_entry_lists(basis, np_P * np_Q, tile_of);
          auto lists = irrep_tile_entry_lists(basis, np_P * np_Q, tile_of, [&](long P, long Q) { return sel(P, Q); });
          // 1. the half lists are the entries of the selected block pairs; their transposes cover the rest
          std::vector<int> in_half(n_entries, 0);
          for (auto const& l : lists) for (int e : l) ++in_half[e];
          long n_half = 0, n_all = 0;
          for (auto const& l : lists_all) n_all += l.size();
          for (long e = 0; e < n_entries; ++e) { REQUIRE(in_half[e] <= 1); n_half += in_half[e]; }
          REQUIRE(n_half < n_all);
          REQUIRE(n_half >= n_all / 2);
          // 2. blocks from tiles with NaN in the unselected block pairs, filled
          std::vector<ComplexType> store(n_entries, ComplexType(0.0));
          std::vector<ComplexType> T;
          nda::array<ComplexType, 2> out_all(Np, Np);
          out_all = ComplexType(7.0, 7.0);
          for (long iP = 0; iP < np_P; ++iP)
            for (long iQ = 0; iQ < np_Q; ++iQ) {
              long P0 = P_cuts[iP], NP = P_cuts[iP + 1] - P0, Q0 = Q_cuts[iQ], NQ = Q_cuts[iQ + 1] - Q0;
              auto const& pos = lists[iP * np_Q + iQ];
              nda::array<ComplexType, 2> tile = M(nda::range(P0, P0 + NP), nda::range(Q0, Q0 + NQ));
              for (long a = 0; a < NP; ++a) for (long c = 0; c < NQ; ++c) if (not sel(P0 + a, Q0 + c)) tile(a, c) = ComplexType(std::nan(""), std::nan(""));
              if (basis.trivial()) {
                for (int e : pos) store[e] = tile((e / Np) - P0, (e % Np) - Q0);
                continue;
              }
              std::vector<ComplexType> got(n_entries, ComplexType(0.0));
              to_irrep_blocks_first_row_tile(tile.data(), NQ, P0, NP, Q0, NQ, basis, got.data(), T, &sel);
              for (int e : pos) store[e] = got[e];
              // 3. expansion from the half entries of the tile
              std::vector<ComplexType> half(n_entries, ComplexType(0.0)), Rv;
              for (int e : pos) half[e] = blocks_rand[e];
              nda::array<ComplexType, 2> out(NP, NQ);
              out = ComplexType(7.0, 7.0);   // overwritten
              from_irrep_blocks_tile(half.data(), basis, out.data(), NQ, P0, NP, Q0, NQ, Rv, &sel);
              for (long a = 0; a < NP; ++a)
                for (long c = 0; c < NQ; ++c) {
                  if (sel(P0 + a, Q0 + c)) REQUIRE(std::abs(out(a, c) - M_ref(P0 + a, Q0 + c)) <= 1e-13 * nda::frobenius_norm(M_ref));
                  else REQUIRE(out(a, c) == ComplexType(0.0));
                }
            }
          // 2. (cont.) the filled blocks equal the reference
          fill_hermitian_irrep_blocks(basis, store.data(), sel);
          if (basis.trivial()) {
            for (long p = 0; p < Np; ++p) for (long q = 0; q < Np; ++q) REQUIRE(std::abs(store[p * Np + q] - M(p, q)) <= 1e-13 * nda::frobenius_norm(M));
          } else {
            double d = 0.0, nrm = 0.0;
            for (long e = 0; e < n_entries; ++e) { d += std::norm(store[e] - blocks_ref[e]); nrm += std::norm(blocks_ref[e]); }
            REQUIRE(std::sqrt(d) <= 1e-13 * std::sqrt(nrm));
          }
        }
      }
  REQUIRE(n_checked >= 20);
  REQUIRE(n_tiled >= 40);
  REQUIRE(n_trivial >= 1);
}

// Timing of the irrep transforms (scalar sparse loops vs the dense block passes) in units of one dense Dyson step
// (dyson_W_serial of the whole matrix), C4v and C4 on a 32 x 32 mesh (Np = 1024): prints t_old, t_new, t_dense and
// t_new / t_dense / (val.size() / Np), the per-entry constant of the cost model of wq_weighted_balance_t. Not run by default.
TEST_CASE("irrep_transforms_timing", "[.bench]") {
  auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  const long n = 32, Np = n * n;
  std::vector<std::pair<std::vector<utils::symm_op>, std::vector<std::array<double, 3>>>> groups = {
      {c4_symm_list(), {{0.0, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.0, 0.0}}},
      {c4v_symm_list(), {{0.0, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.25, 0.0}, {0.25, 0.0, 0.0}}}};
  for (auto& [list, xs] : groups)
    for (auto const& xa : xs) {
      auto ps = square_mesh_pivots(n, list);
      nda::array<double, 1> x = {xa[0], xa[1], xa[2]};
      auto basis = make_little_group_basis(ps, list, x);
      auto M = random_hermitian(Np, 3);
      std::vector<ComplexType> T, blocks(basis.block_elements());
      nda::array<ComplexType, 2> Mo(Np, Np), Z = random_hermitian(Np, 5), A(Np, Np), X(Np, Np);
      const int nrep = 5;
      double t_old = 1e30, t_new = 1e30, t_dense = 1e30;
      for (int r = 0; r < nrep; ++r) {
        double t0 = now();
        for (long i = 0; i < basis.n_irrep(); ++i) {
          long m = basis.irrep_mult[i];
          nda::array_view<ComplexType, 2> Bi({m, m}, blocks.data() + basis.z_block_offset[i]);
          to_irrep_block(i, M, basis, Bi, T, 0);
        }
        Mo = ComplexType(0);
        for (long i = 0; i < basis.n_irrep(); ++i) {
          long m = basis.irrep_mult[i];
          nda::array_view<ComplexType, 2> Bi({m, m}, blocks.data() + basis.z_block_offset[i]);
          from_irrep_block_add(i, Bi, basis, Mo, T);
        }
        t_old = std::min(t_old, now() - t0);
        t0 = now();
        to_irrep_blocks_first_row(M, basis, blocks.data(), T);
        from_irrep_blocks(blocks.data(), basis, Mo, T);
        t_new = std::min(t_new, now() - t0);
        t0 = now();
        nda::array<ComplexType, 2> P = 0.001 * M;
        dyson_W_serial(P, Z, A, X);
        t_dense = std::min(t_dense, now() - t0);
      }
      std::cout << fmt::format("n_H {} n_anti {}: nnz/Np {:.2f} (blocks {}): t_old {:.4f} s, t_new {:.4f} s, dense Dyson {:.4f} s, "
                               "constant t_new / t_dense / (nnz / Np) = {:.5f}\n",
                               basis.n_H, basis.n_anti, double(basis.val.size()) / double(Np), basis.plan.n_blocks(), t_old, t_new, t_dense,
                               t_new / t_dense / (double(basis.val.size()) / double(Np)));
    }
}


// B-T1: fft_grid_rotation_map (I2 of the ISDF pivot symmetry) for every operation of a mean field. For random
// coefficients f_G on the density G-grid, scatter_S f puts f_G at the G-vector rotated by transform_k2g(S) (as the ISDF
// build does for a k-point outside the IBZ, with the phases translation_phases of a fractional translation), and a
// direct sum f_S(r) = sum_G f_G exp(2 pi i n_S(G).r/N) must equal the
// sum of the unrotated coefficients at M(r): max |f_S(r) - f_0(M(r))| / max|f_0| <= 1e-13 over 300 random grid points
// (direct sums of ~1e3 terms). The map of the inverse operation (the mutation) must fail by O(1) for the operations
// that are not their own inverse, so the test fixes which of S and S^-1 the map uses.
static void check_fft_grid_rotation_map(std::string const& name, std::vector<utils::symm_op> const& symm_list,
                                        nda::stack_array<long, 3> const& mesh, nda::array<long, 1> const& g0) {
  long NX = mesh(0), NY = mesh(1), NZ = mesh(2), nnr = NX * NY * NZ, nG = g0.size();
  auto signed_index = [&](long n) {
    std::array<long, 3> m;
    m[2] = n % NZ; if (m[2] > NZ / 2) m[2] -= NZ;
    long n_ = n / NZ;
    m[1] = n_ % NY; if (m[1] > NY / 2) m[1] -= NY;
    m[0] = n_ / NY; if (m[0] > NX / 2) m[0] -= NX;
    return m;
  };
  // 1. random coefficients and random grid points
  std::mt19937 gen(7);
  std::uniform_real_distribution<double> dis(-1.0, 1.0);
  std::uniform_int_distribution<long> pick(0, nnr - 1);
  nda::array<ComplexType, 1> f(nG);
  for (long i = 0; i < nG; ++i) f(i) = ComplexType(dis(gen), dis(gen));
  std::vector<long> pts(300);
  for (auto& r : pts) r = pick(gen);
  // direct sum sum_G f_G exp(2 pi i n(G).r/N) at grid point r, with the G-vector of coefficient i at linear index g(i)
  auto dft = [&](nda::array<long, 1> const& g, long r, nda::array<ComplexType, 1> const& c) {
    auto rr = signed_index(r);
    long r0 = rr[0], r1 = rr[1], r2 = rr[2];
    ComplexType sum = 0.0;
    for (long i = 0; i < nG; ++i) {
      auto n = signed_index(g(i));
      double ph = 2.0 * M_PI * (double(n[0] * r0) / NX + double(n[1] * r1) / NY + double(n[2] * r2) / NZ);
      sum += c(i) * f(i) * ComplexType(std::cos(ph), std::sin(ph));
    }
    return sum;
  };
  nda::array<ComplexType, 1> one(nG);
  one() = ComplexType(1.0);
  double fmax = 0.0;
  for (long r : pts) fmax = std::max(fmax, std::abs(dft(g0, r, one)));
  // 2. every operation: scatter_S, and the grid map of S and (mutation) of S^-1
  long n_mutation_fails = 0;
  nda::array<double, 1> Gs = {0.0, 0.0, 0.0};
  for (auto const& S : symm_list) {
    nda::array<long, 1> g_rot(g0);
    utils::transform_k2g(false, S, Gs, mesh, g_rot);
    // scatter_S f: the coefficients at the rotated G with the phase of the fractional translation
    nda::array<ComplexType, 1> ph(nG);
    utils::translation_phases(S.translation(), mesh, g_rot, ph);
    nda::array<long, 1> M(nnr), M_inv(nnr);
    methods::fft_grid_rotation_map(S, mesh, M);
    methods::fft_grid_rotation_map(utils::inverse(S), mesh, M_inv);
    double err = 0.0, err_inv = 0.0;
    for (long r : pts) {
      ComplexType lhs = dft(g_rot, r, ph);
      err = std::max(err, std::abs(lhs - dft(g0, M(r), one)));
      err_inv = std::max(err_inv, std::abs(lhs - dft(g0, M_inv(r), one)));
    }
    INFO("err " << err / fmax);
    REQUIRE(err <= 1e-13 * fmax);
    if (err_inv > 1e-3 * fmax) ++n_mutation_fails;
  }
  app_log(0, "fft_grid_rotation_map {}: {} operations, mutation (S^-1) fails for {}", name, symm_list.size(), n_mutation_fails);
  REQUIRE(n_mutation_fails > 0);
}

// The operations and the truncated G grid of a mean field
static void check_fft_grid_rotation_map(std::string const& mf_name) {
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, mf_name);
  grids::truncated_g_grid grid(0.3 * mf.ecutrho(), mf.fft_grid_dim(), mf.recv());
  nda::array<long, 1> g0(grid.size());
  for (long i = 0; i < grid.size(); ++i) g0(i) = grid.gv_to_fft(i);
  check_fft_grid_rotation_map(mf_name, mf.symm_list(), grid.mesh(), g0);
}

// pivot_symmetry_defect, the check of X(k)_{P,a} = k_phase(k,P) X(k_ibz)_{k_perm(k,P),a} that the ISDF build with
// isdf_pivot_symmetry aborts on (relative tolerance 1e-10 of max|X|). Si 333, pivots closed under the space group. X is random at
// the IBZ k-points and rotated into the other explicit k by the maps of make_pivot_symmetry: the defect is round-off (<= 1e-14
// of max|X|). Adding 0.5 to one element X(k,P,a) of a non-IBZ k gives a defect of 0.5; a wrong permutation (the element of
// another pivot written in its place) gives 3.2 (measured); both exceed the tolerance by 8 orders of magnitude.
TEST_CASE("pivot_symmetry_defect_rejects_corruption", "[pivot_symmetry]") {
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, "qe_si333_sym");
  grids::truncated_g_grid grid(0.3 * mf.ecutrho(), mf.fft_grid_dim(), mf.recv());
  nda::array<long, 1> mesh(3);
  for (int a = 0; a < 3; ++a) mesh(a) = grid.mesh(a);
  long nnr = mesh(0) * mesh(1) * mesh(2);
  // 1. closed pivots from a few random grid points, and their maps
  std::mt19937 gen(11);
  std::uniform_int_distribution<long> pick(0, nnr - 1);
  nda::array<long, 1> seed(6);
  for (auto& r : seed) r = pick(gen);
  auto pivots = methods::close_pivots_under_symmetry(mf, seed, mesh);
  auto ps = methods::make_pivot_symmetry(mf, pivots, mesh);
  long Np = pivots.size(), nk = mf.nkpts(), nibz = mf.nkpts_ibz(), nexpl = nk - mf.nkpts_trev_pairs(), na = 3;
  // 2. X obeying the relation
  std::normal_distribution<double> nd(0.0, 1.0);
  nda::array<ComplexType, 3> X(nk, Np, na);
  X() = ComplexType(0.0);
  for (long k = 0; k < nibz; ++k)
    for (long P = 0; P < Np; ++P)
      for (long a = 0; a < na; ++a) X(k, P, a) = ComplexType(nd(gen), nd(gen));
  nda::array<long, 1> ks(nexpl - nibz), k_ibz(nk), P_list(Np);
  for (long k = nibz; k < nexpl; ++k) {
    ks(k - nibz) = k;
    for (long P = 0; P < Np; ++P)
      for (long a = 0; a < na; ++a)
        X(k, P, a) = ps.k_phase(k, P) * X(mf.kp_to_ibz(k), ps.k_perm(k, P), a);
  }
  for (long k = 0; k < nk; ++k) k_ibz(k) = mf.kp_to_ibz(k);
  for (long P = 0; P < Np; ++P) P_list(P) = P;
  REQUIRE(ks.size() > 0);
  auto defect = [&]() {
    return methods::pivot_symmetry_defect(ps, ks, k_ibz, P_list, na, [&](long k, long P, long a) { return X(k, P, a); });
  };
  auto [d0, x0] = defect();
  app_log(0, "pivot_symmetry_defect: Np = {}, clean: defect {:.2e}, max|X| {:.2e}", Np, d0, x0);
  REQUIRE(x0 > 0.1);
  REQUIRE(d0 <= 1e-14 * x0);
  // 3. one corrupted element
  X(ks(ks.size() - 1), 2, 1) += ComplexType(0.5, 0.0);
  auto [d1, x1] = defect();
  app_log(0, "pivot_symmetry_defect: corrupted element: defect {:.2e}, max|X| {:.2e}", d1, x1);
  REQUIRE(d1 > 0.4);
  REQUIRE(d1 > 1e-10 * x1);
  X(ks(ks.size() - 1), 2, 1) -= ComplexType(0.5, 0.0);
  // 4. a wrong permutation: the element of another pivot in the place of P = 2
  long Pw = (ps.k_perm(ks(0), 2) + 1) % Np;
  X(ks(0), 2, 0) = ps.k_phase(ks(0), 2) * X(mf.kp_to_ibz(ks(0)), Pw, 0);
  auto [d2, x2] = defect();
  app_log(0, "pivot_symmetry_defect: wrong permutation: defect {:.2e}, max|X| {:.2e}", d2, x2);
  REQUIRE(d2 > 1.0);
  REQUIRE(d2 > 1e-10 * x2);
}

TEST_CASE("fft_grid_rotation_map_si333", "[pivot_symmetry]") { check_fft_grid_rotation_map("qe_si333_sym"); }
TEST_CASE("fft_grid_rotation_map_lih222", "[pivot_symmetry]") { check_fft_grid_rotation_map("qe_lih222_sym"); }
// The same with screw axes (the 6 operations of P3_121 written by hand, t = 1/3 and 2/3 along c, R != R^-1), on the
// G-vectors of a box closed under them: the scattered coefficients need the phase exp(-2 pi i G.t) and M = S^-1 r.
TEST_CASE("fft_grid_rotation_map_p3121", "[pivot_symmetry]") {
  auto symm_list = utils::test::p3121_ops();
  nda::stack_array<long, 3> mesh{12, 12, 12};
  std::set<long> g;
  for (long a = -1; a <= 1; ++a)
    for (long b = -1; b <= 1; ++b)
      for (long c = -1; c <= 1; ++c) {
        nda::array<long, 1> n{((((a + 12) % 12) * 12 + (b + 12) % 12) * 12 + (c + 12) % 12)};
        nda::array<double, 1> Gs = {0.0, 0.0, 0.0};
        for (auto const& S : symm_list) {
          nda::array<long, 1> n_rot(n);
          utils::transform_k2g(false, S, Gs, mesh, n_rot);
          g.insert(n_rot(0));
        }
      }
  nda::array<long, 1> g0(g.size());
  std::copy(g.begin(), g.end(), g0.begin());
  check_fft_grid_rotation_map("P3_121", symm_list, mesh, g0);
}

// ---------------------------------------------------------------------------------------------------------------------
// Operations with fractional translations: at a zone-boundary q the D_g multiply up to one phase (projective
// representation). The groups are written by hand and the pivots are all points of an N x N x N mesh.

// Group generated by the given operations (R, t), t modulo the lattice.
static std::vector<utils::symm_op> generated_group(std::vector<std::pair<std::array<int, 9>, std::array<double, 3>>> ops) {
  auto wrap = [](double t) { double w = t - std::floor(t + 1e-6); return std::abs(w) < 1e-6 ? 0.0 : w; };
  std::vector<std::pair<std::array<int, 9>, std::array<double, 3>>> group = {{{1, 0, 0, 0, 1, 0, 0, 0, 1}, {0.0, 0.0, 0.0}}};
  for (size_t a = 0; a < group.size(); ++a)
    for (auto const& [R2, t2] : ops) {
      auto const [R1, t1] = group[a];
      std::array<int, 9> R{};
      std::array<double, 3> t{};
      for (int i = 0; i < 3; ++i) {
        t[i] = t1[i];
        for (int k = 0; k < 3; ++k) {
          t[i] += R1[3 * i + k] * t2[k];
          for (int j = 0; j < 3; ++j) R[3 * i + j] += R1[3 * i + k] * R2[3 * k + j];
        }
        t[i] = wrap(t[i]);
      }
      bool found = false;
      for (auto const& g : group) found = found or g.first == R;
      if (not found) group.push_back({R, t});
    }
  std::vector<utils::symm_op> list;
  for (auto const& [R, t] : group) {
    nda::stack_array<double, 3, 3> Rm;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) Rm(i, j) = R[3 * i + j];
    utils::append_symm_op(list, Rm, nda::stack_array<double, 3>{-t[0], -t[1], -t[2]});
  }
  return list;
}

// Fd-3m of diamond in the crystal coordinates of the fcc cell of QE (ibrav = 2), atoms at 0 and (1/4,1/4,1/4):
// three generators of O_h; the operations outside T_d carry t = (1/4,1/4,1/4).
static std::vector<utils::symm_op> diamond_symm_list() {
  // C4 about z, C3 about (111) and the inversion, in crystal coordinates
  return generated_group({{{1, 1, 1, 0, 0, -1, -1, 0, 0}, {0.25, 0.25, 0.25}},
                          {{0, 0, 1, 0, 1, 0, -1, -1, -1}, {0.0, 0.0, 0.0}},
                          {{-1, 0, 0, 0, -1, 0, 0, 0, -1}, {0.25, 0.25, 0.25}}});
}

// every operation maps each atom onto an atom modulo the lattice
static bool maps_crystal(std::vector<utils::symm_op> const& ops, std::vector<std::array<double, 3>> const& atoms) {
  for (auto const& op : ops) {
    auto t = op.translation();
    for (auto const& a : atoms) {
      bool found = false;
      for (auto const& b : atoms) {
        bool same = true;
        for (int i = 0; i < 3; ++i) {
          double d = op.R(i, 0) * a[0] + op.R(i, 1) * a[1] + op.R(i, 2) * a[2] + t(i) - b[i];
          same = same and std::abs(d - std::round(d)) < 1e-6;
        }
        found = found or same;
      }
      if (not found) return false;
    }
  }
  return true;
}

// P6_3mc of wurtzite, atoms at (1/3,2/3,0), (2/3,1/3,1/2): C3, the screw C2z and a mirror.
static std::vector<utils::symm_op> wurtzite_symm_list() {
  return generated_group({{{0, -1, 0, 1, -1, 0, 0, 0, 1}, {0.0, 0.0, 0.0}},
                          {{-1, 0, 0, 0, -1, 0, 0, 0, 1}, {0.0, 0.0, 0.5}},
                          {{0, -1, 0, -1, 0, 0, 0, 0, 1}, {0.0, 0.0, 0.0}}});
}

// every point of the N x N x N mesh as a pivot, with the permutations of pivot_permutations
static pivot_symmetry_t cube_mesh_pivots(long n, std::vector<utils::symm_op> const& symm_list) {
  pivot_symmetry_t ps;
  ps.mesh = nda::array<long, 1>{n, n, n};
  ps.pivots = nda::array<long, 1>(n * n * n);
  for (long P = 0; P < n * n * n; ++P) ps.pivots(P) = P;
  ps.op_perm = detail::pivot_permutations(symm_list, ps.pivots, ps.mesh, detail::sorted_pivot_list(ps.pivots));
  return ps;
}

// M = sum_u sum_g X_{g,u} X_{g,u}^H over the elements g of the little group of x, X_{g,u}(P) = psi_u(S_g^-1 r_P) with
// psi_u a random Bloch function of x, and, for the antiunitary elements (R_g^T x = -x), conj(X_{g,u}): invariant under
// the magnetic little group by the action on functions alone, independent of make_little_group_rep.
static nda::array<ComplexType, 2> bloch_symmetric_matrix(std::vector<utils::symm_op> const& symm_list,
                                                         std::array<double, 3> x, long n, long n_u, unsigned seed) {
  const long Np = n * n * n;
  const double pi = 3.14159265358979323846;
  std::mt19937 gen(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  nda::array<ComplexType, 2> M = nda::zeros<ComplexType>(Np, Np);
  for (long iu = 0; iu < n_u; ++iu) {
    std::vector<ComplexType> u(Np);
    for (auto& v : u) v = ComplexType(nd(gen), nd(gen));
    for (auto const& op : symm_list)
      for (int sign : {1, -1}) {
        bool in_group = true;
        for (int c = 0; c < 3; ++c) {
          double y = op.R(0, c) * x[0] + op.R(1, c) * x[1] + op.R(2, c) * x[2] - sign * x[c];
          if (std::abs(y - std::round(y)) > 1e-9) in_group = false;
        }
        if (not in_group) continue;
        auto t = op.translation();
        std::vector<ComplexType> X(Np);
        for (long P = 0; P < Np; ++P) {
          std::array<double, 3> r = {double(P / (n * n)), double((P / n) % n), double(P % n)}, s{};
          // s = R^-1 (r - t) in units of 1/n, unwrapped
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) s[i] += op.Rinv(i, j) * (r[j] - n * t(j));
          long i0 = ((std::llround(s[0]) % n) + n) % n, i1 = ((std::llround(s[1]) % n) + n) % n,
               i2 = ((std::llround(s[2]) % n) + n) % n;
          X[P] = std::exp(ComplexType{0.0, 2 * pi * (x[0] * s[0] + x[1] * s[1] + x[2] * s[2]) / n}) * u[(i0 * n + i1) * n + i2];
          if (sign < 0) X[P] = std::conj(X[P]);
        }
        for (long P = 0; P < Np; ++P)
          for (long Q = 0; Q < Np; ++Q) M(P, Q) += X[P] * std::conj(X[Q]);
      }
  }
  return M;
}

// largest |c - 1| over the elements g, h with D_g D_h = c D_k, c the phase at the first pivot: 0 for a true representation
// (from D_g alone, without rep.product_phase)
static double largest_factor(little_group_rep_t const& rep) {
  double worst = 0.0;
  long nH = rep.size(), Np = rep.perm[0].size();
  for (long g = 0; g < nH; ++g)
    for (long h = 0; h < nH; ++h)
      for (long k = 0; k < nH; ++k) {
        bool same = true;
        for (long P = 0; P < Np and same; ++P) same = rep.perm[h](rep.perm[g](P)) == rep.perm[k](P);
        if (same) worst = std::max(worst, std::abs(rep.theta[g](0) * rep.theta[h](rep.perm[g](0)) / rep.theta[k](0) - 1.0));
      }
  return worst;
}

// make_little_group_basis for projective representations (operations with fractional translations at zone-boundary q),
// against a matrix built from Bloch functions (bloch_symmetric_matrix): the basis is unitary, the matrix is
// block diagonal with equal copies, its blocks reproduce it, real blocks of real irreps are real and paired blocks are
// conjugates (all 1e-12, round-off). D_g D_h = c D_k with c != 1 needs (R_g^T x - x).t_h not an integer:
//   - diamond (O_h) at X: c != 1, |H| = 16 and only 2-dimensional irreps; at L: c != 1, |H| = 12; at Gamma: c = 1;
//   - wurtzite (C_6v) at a general in-plane point with kz = 1/2: A_0^2 = -1, the block stays complex;
//   - a 2_1 screw at x = (0,0,1/2): c = 1, D_g = +-i, so A_0 D_g = -D_g A_0;
//   - wurtzite at (0,0,1/2): every operation leaves x unchanged, c = 1;
//   - P3_121 (3_1 screw, pivots of a 6x6x6 mesh) at (0,0,1/2): c = exp(+-2 pi i/3), |H| = 6.
// Negative controls: a D_g with the phase of one pivot changed is neither closed nor has A_0^2 in the group; a D_g times a
// constant phase e^{0.3i} is not closed (symmorphic and P3_121 alike: the phase c of a product is exp(-2 pi i G_g.t_h),
// not read off the product).
TEST_CASE("little_group_basis_projective", "[pivot_symmetry]") {
  auto diamond = diamond_symm_list();
  auto wurtzite = wurtzite_symm_list();
  auto screw = generated_group({{{-1, 0, 0, 0, -1, 0, 0, 0, 1}, {0.0, 0.0, 0.5}}});
  REQUIRE(diamond.size() == 48);
  REQUIRE(wurtzite.size() == 12);
  REQUIRE(screw.size() == 2);
  REQUIRE(maps_crystal(diamond, {{0.0, 0.0, 0.0}, {0.25, 0.25, 0.25}}));
  REQUIRE(maps_crystal(wurtzite, {{1.0 / 3.0, 2.0 / 3.0, 0.0}, {2.0 / 3.0, 1.0 / 3.0, 0.5}}));
  auto p3121 = utils::test::p3121_ops();
  struct case_t { std::string name; std::vector<utils::symm_op> const& ops; std::array<double, 3> x; long nH; bool factor; long n = 4; };
  std::vector<case_t> cases = {{"diamond X", diamond, {0.5, 0.0, 0.5}, 16, true},
                               {"diamond L", diamond, {0.5, 0.5, 0.5}, 12, true},
                               {"diamond Gamma", diamond, {0.0, 0.0, 0.0}, 48, false},
                               {"wurtzite kz=1/2", wurtzite, {0.1, 0.27, 0.5}, 1, false},
                               {"wurtzite (0,0,1/2)", wurtzite, {0.0, 0.0, 0.5}, 12, false},
                               {"2_1 screw", screw, {0.0, 0.0, 0.5}, 2, false},
                               {"P3_121 (0,0,1/2)", p3121, {0.0, 0.0, 0.5}, 6, true, 6}};
  int n_square_controls = 0;
  for (auto const& c : cases) {
    const long n = c.n, Np = n * n * n;
    auto ps = cube_mesh_pivots(n, c.ops);
    nda::array<double, 1> x = {c.x[0], c.x[1], c.x[2]};
    auto rep = make_little_group_rep(ps, c.ops, x);
    REQUIRE(rep.size() == c.nH);
    double factor = largest_factor(rep);
    if (c.factor)
      REQUIRE(factor > 1.0);
    else
      REQUIRE(factor < 1e-12);
    double closure = little_group_closure(rep).defect, square = little_group_antiunitary_square_defect(rep);
    auto basis = make_little_group_basis(ps, c.ops, x);
    auto M = bloch_symmetric_matrix(c.ops, c.x, n, 4, 17);
    double M_norm = nda::frobenius_norm(M);
    REQUIRE(M_norm > 0.0);
    // 1. U^H U = 1
    nda::array<ComplexType, 2> U = nda::zeros<ComplexType>(Np, Np);
    for (long col = 0; col < Np; ++col)
      for (long e = basis.col_ptr[col]; e < basis.col_ptr[col + 1]; ++e) U(basis.row[e], col) = basis.val[e];
    double unit = 0.0;
    for (long a = 0; a < Np; ++a)
      for (long b = 0; b < Np; ++b) {
        ComplexType s = 0.0;
        for (long P = 0; P < Np; ++P) s += std::conj(U(P, a)) * U(P, b);
        unit = std::max(unit, std::abs(s - (a == b ? 1.0 : 0.0)));
      }
    REQUIRE(unit <= 1e-11);
    // 2. blocks: every row the same, the matrix is rebuilt, reality of the blocks by the kind of the irrep
    auto flat = to_irrep_blocks_flat(M, basis);
    double rebuilt = nda::frobenius_norm(from_irrep_blocks_flat(flat, basis) - M) / M_norm;
    double rows = 0.0, reality = 0.0;
    long max_dim = 0, n_real = 0, n_pair = 0, n_complex = 0;
    std::vector<ComplexType> T;
    for (long i = 0; i < basis.n_irrep(); ++i) {
      long m = basis.irrep_mult[i], p = basis.irrep_partner[i];
      nda::array<ComplexType, 2> B0(m, m), Br(m, m);
      to_irrep_block(i, M, basis, B0, T, 0);
      for (long r = 1; r < basis.irrep_dim[i]; ++r) {
        to_irrep_block(i, M, basis, Br, T, r);
        rows = std::max(rows, nda::frobenius_norm(Br - B0) / M_norm);
      }
      max_dim = std::max(max_dim, basis.irrep_dim[i]);
      if (basis.irrep_kind[i] == lg_real) {
        ++n_real;
        for (long a = 0; a < m; ++a)
          for (long b = 0; b < m; ++b) reality = std::max(reality, std::abs(B0(a, b).imag()) / M_norm);
      } else if (basis.irrep_kind[i] == lg_pair_first) {
        ++n_pair;
        nda::array<ComplexType, 2> Bp(m, m);
        to_irrep_block(p, M, basis, Bp, T, 0);
        reality = std::max(reality, nda::frobenius_norm(Bp - nda::conj(B0)) / M_norm);
      } else if (basis.irrep_kind[i] == lg_complex)
        ++n_complex;
    }
    app_log(0, "little_group_basis_projective {}: |H| {}, {} irreps (max dim {}, real {}, pairs {}, complex {}), factor {:.2f}, "
               "closure {:.1e}, A0^2 {:.1e}, unitarity {:.1e}, rows {:.1e}, rebuild {:.1e}, reality {:.1e}",
            c.name, rep.size(), basis.n_irrep(), max_dim, n_real, n_pair, n_complex, factor, closure, square, unit, rows, rebuilt, reality);
    REQUIRE(closure <= 1e-12);
    REQUIRE(square <= 1e-12);
    REQUIRE(rows <= 1e-12);
    REQUIRE(rebuilt <= 1e-12);
    REQUIRE(reality <= 1e-12);
    if (c.name == "diamond X") {
      for (long i = 0; i < basis.n_irrep(); ++i) REQUIRE(basis.irrep_dim[i] == 2);
      REQUIRE(basis.n_irrep() == 4);
    }
    // diamond has the inversion: every block is real
    if (c.name.rfind("diamond", 0) == 0) REQUIRE(n_real == basis.n_irrep());
    if (c.name == "wurtzite kz=1/2") {
      REQUIRE(rep.n_anti == 1);
      // A_0^2 = -D_identity
      for (long P = 0; P < Np; ++P)
        REQUIRE(std::abs(rep.anti_theta(P) * std::conj(rep.anti_theta(rep.anti_perm(P))) + 1.0) < 1e-12);
      REQUIRE(basis.irrep_kind[0] == lg_complex);
    }
    if (c.name == "2_1 screw") {
      // A_0 D_g = -D_g A_0 for the screw g
      REQUIRE(rep.n_anti > 0);
      for (long P = 0; P < Np; ++P) {
        long Pa = rep.anti_perm(P), Pg = rep.perm[1](P);
        REQUIRE(rep.perm[1](Pa) == rep.anti_perm(Pg));
        REQUIRE(std::abs(rep.anti_theta(P) * std::conj(rep.theta[1](Pa)) + rep.theta[1](P) * rep.anti_theta(Pg)) < 1e-12);
      }
    }
    // 3. negative control: one element times a constant phase
    if (rep.size() > 1) {
      auto shifted = rep;
      shifted.theta[1] = nda::make_regular(std::exp(ComplexType(0.0, 0.3)) * rep.theta[1]);
      REQUIRE(little_group_closure(shifted).defect > 0.1);
    }
    // 4. negative control: the phase of one pivot of one element changed
    if (rep.size() > 1) {
      auto bad = rep;
      bad.theta[1] = rep.theta[1];
      bad.theta[1](Np - 1) *= std::exp(ComplexType{0.0, 0.3});
      REQUIRE(little_group_closure(bad).defect > 0.1);
    }
    // the phase of a pivot fixed by A_0 drops out of A_0^2: change one that A_0 moves
    for (long P = 0; rep.n_anti > 0 and P < Np; ++P)
      if (rep.anti_perm(P) != P) {
        auto bad = rep;
        bad.anti_theta = rep.anti_theta;
        bad.anti_theta(P) *= std::exp(ComplexType{0.0, 0.3});
        REQUIRE(little_group_antiunitary_square_defect(bad) > 0.1);
        ++n_square_controls;
        break;
      }
  }
  REQUIRE(n_square_controls > 0);
}

}
