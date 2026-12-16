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

#include "methods/ERI/pivot_symmetry.hpp"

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

}
