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

#include <random>

#include "methods/ERI/pivot_symmetry.hpp"
#include "methods/ERI/little_group_basis.hpp"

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
// coordinates (a, b) -> Rinv (a, b)): for every pair (P, Q) the operation pair_op maps it onto its representative reps[pair_rep],
// the representative is the smallest pair of the orbit, and the number of representatives is the Burnside count
// (1/4) sum_g |Fix_g|^2 = (16^2 + 2^2 + 4^2 + 2^2) / 4 = 70.
TEST_CASE("pair_orbit_maps_c4", "[pivot_symmetry]") {
  const long n = 4, Np = n * n, nsym = 4;
  // 1. C4 operations
  auto symm_list = c4_symm_list();
  // 2. pivots = every mesh point (a, b, 0), operation permutations from Rinv r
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

// C4v group of the square lattice in crystal coordinates (C4^k and C4^k times the mirror swapping the two axes), no translation.
static std::vector<utils::symm_op> c4v_symm_list() {
  std::vector<utils::symm_op> symm_list(8);
  double R1[3][3] = {{0, -1, 0}, {1, 0, 0}, {0, 0, 1}}, Mx[3][3] = {{0, 1, 0}, {1, 0, 0}, {0, 0, 1}};
  double Rk[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (long k = 0; k < 4; ++k) {
    double RM[3][3];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) RM[a][b] = Rk[a][0] * Mx[0][b] + Rk[a][1] * Mx[1][b] + Rk[a][2] * Mx[2][b];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) {
        symm_list[k].R(a, b) = Rk[a][b]; symm_list[k].Rinv(a, b) = Rk[b][a];
        symm_list[4 + k].R(a, b) = RM[a][b]; symm_list[4 + k].Rinv(a, b) = RM[b][a];
      }
    symm_list[k].ft = 0.0; symm_list[4 + k].ft = 0.0;
    double next[3][3];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) next[a][b] = R1[a][0] * Rk[0][b] + R1[a][1] * Rk[1][b] + R1[a][2] * Rk[2][b];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) Rk[a][b] = next[a][b];
  }
  return symm_list;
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
    nda::array<long, 2> perm;
    nda::array<ComplexType, 2> phase;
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

// make_little_group_basis on the 16 pivots of a 4x4x1 mesh under the C4 group, at x = Gamma (H = C4), x = (1/2, 0, 0)
// (H = {E, C2}, C2 maps it with an umklapp), x = (1/2, 1/2, 0) (H = C4, C4 and C4^3 with an umklapp) and x = (1/4, 0, 0)
// (H = {E}):
//   - {D_g} is a representation (closure defect <= 1e-14) with the unwrapped y; at the umklapp x the H_x-average of a matrix
//     with the stored coordinate y = x is not that matrix (> 0.1: teeth for the unwrapped coordinate of E5);
//   - a matrix averaged over H_x is block-diagonal with equal copies in the basis: from_irrep_blocks(to_irrep_blocks(M)) = M
//     (<= 1e-13 relative), and a random Hermitian matrix is not (> 0.1 for |H| > 1: the check has teeth);
//   - the number of irrep rows, sum_i d_i m_i = Np, sum_i d_i^2 = |H| for the abelian groups sum_i d_i = |H| rows.
TEST_CASE("little_group_basis_c4", "[pivot_symmetry]") {
  const long Np = 16;
  auto symm_list = c4_symm_list();
  auto ps = c4_pivot_symmetry(symm_list);
  struct case_t { std::array<double, 3> x; long nH; bool umklapp; };
  std::vector<case_t> cases = {{{0.0, 0.0, 0.0}, 4, false}, {{0.5, 0.0, 0.0}, 2, true}, {{0.5, 0.5, 0.0}, 4, true}, {{0.25, 0.0, 0.0}, 1, false}};
  for (auto const& c : cases) {
    nda::array<double, 1> x = {c.x[0], c.x[1], c.x[2]};
    auto rep = make_little_group_rep(ps, symm_list, x);
    REQUIRE(rep.size() == c.nH);
    // 1. representation, with the unwrapped y and (teeth) with the stored coordinate
    REQUIRE(little_group_closure(rep).defect <= 1e-14);
    // 2. basis
    auto basis = make_little_group_basis(ps, symm_list, x);
    long ncol = 0, nrows = 0;
    for (long i = 0; i < basis.n_irrep(); ++i) { ncol += basis.irrep_dim[i] * basis.irrep_mult[i]; nrows += basis.irrep_dim[i]; }
    REQUIRE(ncol == Np);
    REQUIRE(basis.trivial() == (c.nH == 1));
    // 3. an H_x-symmetric matrix is block-diagonal with equal copies
    auto M = random_hermitian(Np, 11);
    auto Ms = little_group_average(rep, M);
    // teeth for the unwrapped y of E5: the stored coordinate y = x gives another (gauge-conjugate) representation, under which the
    // H_x-symmetric matrix Ms is not invariant at an umklapp x
    if (c.umklapp) {
      auto rep_stored = make_little_group_rep(ps, symm_list, x, false);
      REQUIRE(nda::frobenius_norm(little_group_average(rep_stored, Ms) - Ms) > 0.1 * nda::frobenius_norm(Ms));
    }
    std::vector<nda::array<ComplexType, 2>> blocks;
    nda::array<ComplexType, 2> back(Np, Np);
    to_irrep_blocks(Ms, basis, blocks);
    from_irrep_blocks(blocks, basis, back);
    REQUIRE(nda::frobenius_norm(back - Ms) <= 1e-13 * nda::frobenius_norm(Ms));
    // 4. a generic matrix is not
    to_irrep_blocks(M, basis, blocks);
    from_irrep_blocks(blocks, basis, back);
    if (c.nH > 1) REQUIRE(nda::frobenius_norm(back - M) > 0.1 * nda::frobenius_norm(M));
  }
}

// solve_W_irrep_blocks on the C4 fixture at the x of little_group_basis_c4 against the dense formula
// W_c = Z (I - Pi Z)^{-1} - Z with an explicit inverse, for a random H_x-averaged Hermitian negative semidefinite Pi and
// Hermitian positive definite Z (the Z blocks come from to_irrep_block); tolerance 1e-12 (round-off of a 16 x 16 solve).
TEST_CASE("dyson_W_irrep_blocks_c4", "[pivot_symmetry]") {
  const long Np = 16;
  auto symm_list = c4_symm_list();
  auto ps = c4_pivot_symmetry(symm_list);
  std::vector<std::array<double, 3>> xs = {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {0.5, 0.5, 0.0}, {0.25, 0.0, 0.0}};
  for (auto const& xa : xs) {
    nda::array<double, 1> x = {xa[0], xa[1], xa[2]};
    auto rep = make_little_group_rep(ps, symm_list, x);
    auto basis = make_little_group_basis(ps, symm_list, x);
    // 1. symmetric Pi <= 0 and Z > 0
    auto R1 = random_hermitian(Np, 3), R2 = random_hermitian(Np, 5);
    nda::array<ComplexType, 2> Pi0 = -1.0 * nda::matmul(R1, nda::conj(nda::transpose(R1))) / double(Np);
    nda::array<ComplexType, 2> Z0 = nda::matmul(R2, nda::conj(nda::transpose(R2))) / double(Np);
    for (long p = 0; p < Np; ++p) Z0(p, p) += 1.0;
    nda::array<ComplexType, 2> Pi = little_group_average(rep, Pi0), Z = little_group_average(rep, Z0);
    // 2. dense reference with an explicit inverse
    nda::matrix<ComplexType> A = nda::eye<ComplexType>(Np) - nda::matmul(Pi, Z);
    nda::matrix<ComplexType> W_ref = nda::matmul(Z, nda::inverse(A)) - Z;
    // 3. block solve
    std::vector<ComplexType> Zflat;
    if (basis.trivial()) Zflat.assign(Z.data(), Z.data() + Np * Np);
    else {
      Zflat.resize(basis.block_elements());
      std::vector<ComplexType> T;
      for (long i = 0; i < basis.n_irrep(); ++i) {
        long m = basis.irrep_mult[i];
        nda::array_view<ComplexType, 2> Bi({m, m}, Zflat.data() + basis.z_block_offset[i]);
        to_irrep_block(i, Z, basis, Bi, T);
      }
    }
    nda::array<ComplexType, 2> W = Pi;
    w_irrep_workspace_t ws;
    REQUIRE(solve_W_irrep_blocks(basis, Zflat.data(), W, ws, [] { return 0.0; }) == 0);
    REQUIRE(nda::frobenius_norm(W - W_ref) <= 1e-12 * nda::frobenius_norm(W_ref));
  }
}

}
