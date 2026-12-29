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

#include "utilities/test_common.hpp"
#include "utilities/mpi_context.h"
#include "mean_field/default_MF.hpp"
#include "methods/GW/g0_div_utils.hpp"
#include "methods/scr_coulomb/screened_head.hpp"
#include "numerics/imag_axes_ft/IAFT.hpp"

namespace g0_div_utils_tests {

  using methods::solvers::div_utils;

  constexpr double two_pi = 2.0 * 3.14159265358979;

  // Cubic lattice (lattv = identity) with a 4x4x4 q-grid, crystal coordinates in [-0.5, 0.25]^3.
  // Q_bz: the full-BZ q-points (cartesian), with the IBZ representatives first as in the mean-field objects.
  // The IBZ is that of the cubic point group + time reversal: q ~ q' if the sorted |coordinates| agree.
  // Q_ibz: the representatives, the first member of each class in the loop order below (so that the IBZ
  // misses some of the +-b axes). bz_to_ibz: full -> IBZ index.
  struct cubic_q4_t {
    nda::array<double, 2> Q_bz, Q_ibz;
    nda::array<int, 1> bz_to_ibz;
    nda::array<double, 2> lattv = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

    cubic_q4_t() {
      std::vector<std::array<double, 3>> pts, keys, reps;
      std::vector<int> cls;
      for (int k = 1; k >= -2; --k) for (int j = 1; j >= -2; --j) for (int i = 1; i >= -2; --i) {
        std::array<double, 3> c = {i / 4.0, j / 4.0, k / 4.0};
        std::array<double, 3> key = {std::abs(c[0]), std::abs(c[1]), std::abs(c[2])};
        std::sort(key.begin(), key.end());
        auto it = std::find(keys.begin(), keys.end(), key);
        if (it == keys.end()) { keys.push_back(key); reps.push_back(c); it = keys.end() - 1; }
        pts.push_back(c);
        cls.push_back(int(it - keys.begin()));
      }
      long nbz = pts.size(), nibz = reps.size();
      // order: representatives first, then the other points
      std::vector<int> order;
      for (long n = 0; n < nibz; ++n)
        order.push_back(int(std::find(pts.begin(), pts.end(), reps[n]) - pts.begin()));
      for (long n = 0; n < nbz; ++n)
        if (std::find(order.begin(), order.end(), int(n)) == order.end()) order.push_back(int(n));
      Q_bz = nda::array<double, 2>(nbz, 3);
      bz_to_ibz = nda::array<int, 1>(nbz);
      Q_ibz = nda::array<double, 2>(nibz, 3);
      for (long n = 0; n < nbz; ++n) {
        for (int d = 0; d < 3; ++d) Q_bz(n, d) = two_pi * pts[order[n]][d];
        bz_to_ibz(n) = cls[order[n]];
      }
      for (long n = 0; n < nibz; ++n)
        for (int d = 0; d < 3; ++d) Q_ibz(n, d) = Q_bz(n, d);
    }
  };

  // head(q) = a_w + b_w |q|^2 + c_w |q|^4 per frequency w, evaluated at the cartesian q-points Q
  nda::array<ComplexType, 2> make_head(nda::array<double, 2> const& Q, double quad) {
    long niw = 3;
    nda::array<ComplexType, 2> eps(niw, Q.shape(0));
    for (long w = 0; w < niw; ++w)
      for (long iq = 0; iq < Q.shape(0); ++iq) {
        double q2 = Q(iq,0)*Q(iq,0) + Q(iq,1)*Q(iq,1) + Q(iq,2)*Q(iq,2);
        eps(w, iq) = ComplexType(-0.8 + 0.1*w, 0.05*w) + ComplexType(0.3 - 0.07*w, 0.02) * q2 + quad * q2 * q2;
      }
    return eps;
  }

  TEST_CASE("gygi_head_cubic_ibz_vs_full_bz", "[methods_gw][div_utils]") {
    // div_utils::extrapolate_gygi_q0 on the IBZ q-set (direction search on the full-BZ list, values from
    // qp_to_ibz columns) vs on the full-BZ q-set, for a head that is linear in |q|^2 (both must return the
    // q=0 value, exactly up to round-off) and quadratic in |q|^2 (both must agree).
    // Negative control: searching the axis points only among the IBZ points (only +b3 {0.25, 0.5}) gives
    // a different value.
    cubic_q4_t g;
    auto eps_bz  = make_head(g.Q_bz, 0.0);
    auto eps_ibz = make_head(g.Q_ibz, 0.0);
    nda::array<int, 1> identity(g.Q_bz.shape(0));
    for (int i = 0; i < identity.shape(0); ++i) identity(i) = i;
    nda::array<int, 1> ibz_identity(g.Q_ibz.shape(0));
    for (int i = 0; i < ibz_identity.shape(0); ++i) ibz_identity(i) = i;

    auto head_bz  = div_utils::extrapolate_gygi_q0(eps_bz, g.Q_bz, g.lattv, identity, 10, false);
    auto head_ibz = div_utils::extrapolate_gygi_q0(eps_ibz, g.Q_bz, g.lattv, g.bz_to_ibz, 10, false);
    auto head_ibz_only = div_utils::extrapolate_gygi_q0(eps_ibz, g.Q_ibz, g.lattv, ibz_identity, 10, false);

    nda::array<ComplexType, 1> exact(3);
    for (int w = 0; w < 3; ++w) exact(w) = ComplexType(-0.8 + 0.1*w, 0.05*w);
    double err_bz = nda::norm(head_bz - exact), err_ibz = nda::norm(head_ibz - exact);
    double diff = nda::norm(head_bz - head_ibz);
    double err_ibz_only = nda::norm(head_ibz_only - exact);
    INFO("linear: |full-BZ - exact| = " << err_bz << ", |IBZ - exact| = " << err_ibz << ", |IBZ - full-BZ| = " << diff
         << ", negative control |IBZ-only search - exact| = " << err_ibz_only);
    CHECK(err_bz < 1e-11);
    CHECK(err_ibz < 1e-11);
    CHECK(diff < 1e-11);
    CHECK(err_ibz_only > 1e-3);

    auto eps2_bz  = make_head(g.Q_bz, 0.2);
    auto eps2_ibz = make_head(g.Q_ibz, 0.2);
    auto head2_bz  = div_utils::extrapolate_gygi_q0(eps2_bz, g.Q_bz, g.lattv, identity, 10, false);
    auto head2_ibz = div_utils::extrapolate_gygi_q0(eps2_ibz, g.Q_bz, g.lattv, g.bz_to_ibz, 10, false);
    double diff2 = nda::norm(head2_bz - head2_ibz);
    INFO("quadratic: |IBZ - full-BZ| = " << diff2);
    CHECK(diff2 < 1e-11);
  }

  TEST_CASE("gygi_head_boundary_sort_order", "[methods_gw][div_utils]") {
    // Near-boundary images share the original axis fit's 0.5 key. An image at +1 is positive only.
    cubic_q4_t g;
    nda::array<double, 2> q = {{0.5000007 * two_pi, 0, 0}, {-0.5 * two_pi, 0, 0}, {two_pi, 0, 0}};
    auto lists = div_utils::find_n_closest_per_direction(q, g.lattv, 3);
    CHECK(lists[0] == std::vector<int>({0, 1, 2}));
    CHECK(lists[1] == std::vector<int>({0, 1}));
  }

  TEST_CASE("gygi_head_boundary_point_both_sides", "[methods_gw][div_utils]") {
    // div_utils::find_n_closest_per_direction on the full 4x4x4 grid vs the expected axis lists:
    // +bi and -bi both hold {0.25, 0.5} (the zone-boundary point is in both lists: eps_inv_00(-q) = eps_inv_00(q), |-q|^2 = |q|^2).
    cubic_q4_t g;
    auto lists = div_utils::find_n_closest_per_direction(g.Q_bz, g.lattv, 11);
    for (int dir = 0; dir < 6; ++dir) {
      std::vector<double> coords;
      for (int iq : lists[dir]) {
        double q2 = g.Q_bz(iq,0)*g.Q_bz(iq,0) + g.Q_bz(iq,1)*g.Q_bz(iq,1) + g.Q_bz(iq,2)*g.Q_bz(iq,2);
        coords.push_back(std::sqrt(q2) / two_pi);
      }
      INFO("direction " << dir << " has " << coords.size() << " points");
      REQUIRE(coords.size() == 2);
      CHECK(coords[0] == Approx(0.25));
      CHECK(coords[1] == Approx(0.5));
    }
  }

  TEST_CASE("gygi_head_two_dim_skips_b3", "[methods_gw][div_utils]") {
    // div_utils::extrapolate_gygi_q0 with two_dim=true vs the q=0 value of a head that is linear in |q|^2
    // in the xy directions and carries a constant offset 5 on the b3 axis: only the b1, b2 directions enter.
    cubic_q4_t g;
    auto eps = make_head(g.Q_bz, 0.0);
    for (int iq = 0; iq < g.Q_bz.shape(0); ++iq) {
      bool on_b3 = std::abs(g.Q_bz(iq,0)) < 1e-10 and std::abs(g.Q_bz(iq,1)) < 1e-10;
      if (on_b3) for (int w = 0; w < 3; ++w) eps(w, iq) += 5.0;
    }
    nda::array<int, 1> identity(g.Q_bz.shape(0));
    for (int i = 0; i < identity.shape(0); ++i) identity(i) = i;
    auto head2d = div_utils::extrapolate_gygi_q0(eps, g.Q_bz, g.lattv, identity, 10, true);
    auto head3d = div_utils::extrapolate_gygi_q0(eps, g.Q_bz, g.lattv, identity, 10, false);
    nda::array<ComplexType, 1> exact(3);
    for (int w = 0; w < 3; ++w) exact(w) = ComplexType(-0.8 + 0.1*w, 0.05*w);
    INFO("|2D - exact| = " << nda::norm(head2d - exact) << ", |3D - exact| = " << nda::norm(head3d - exact));
    CHECK(nda::norm(head2d - exact) < 1e-11);
    CHECK(std::abs(head3d(0) - exact(0) - ComplexType(5.0 * 2.0 / 6.0)) < 1e-11);
  }

  TEST_CASE("gygi_head_lih223_ibz_vs_full_bz", "[methods_gw][div_utils]") {
    // div_utils::extrapolate_eps_inv_q0("gygi") on the IBZ q-set of qe_lih223_sym vs the full-BZ q-set of
    // qe_lih223, vs the average over the six directions +-b1, +-b2, +-b3 of the head at the axis point of each
    // direction (0.5 on b1 and b2 on both sides, 1/3 on b3), computed from the lattice vectors. Both fixtures
    // have one axis point per direction, so the extrapolation returns that value.
    auto& mpi = utils::make_unit_test_mpi_context();
    auto mf_sym = mf::default_MF(mpi, "qe_lih223_sym", mf::h5_input_type);
    auto mf_full = mf::default_MF(mpi, "qe_lih223", mf::h5_input_type);

    auto head_of = [](auto const& Qpts_ibz) {
      nda::array<double, 2> Q(Qpts_ibz);
      return make_head(Q, 0.0);
    };
    auto head_sym = div_utils::extrapolate_eps_inv_q0(head_of(mf_sym.Qpts_ibz()), mf_sym, "gygi");
    auto head_full = div_utils::extrapolate_eps_inv_q0(head_of(mf_full.Qpts_ibz()), mf_full, "gygi");

    // expected: q = 2 pi lattv^{-1} c (crystal c = lattv q / 2 pi)
    nda::matrix<double> L(mf_full.lattv());
    auto Linv = nda::inverse(L);
    auto q2_of = [&](double c0, double c1, double c2) {
      nda::array<double, 1> c = {c0, c1, c2};
      nda::array<double, 1> q(3);
      nda::blas::gemv(two_pi, Linv, c, 0.0, q);
      return q(0)*q(0) + q(1)*q(1) + q(2)*q(2);
    };
    double q2_b1 = q2_of(0.5, 0, 0), q2_b2 = q2_of(0, 0.5, 0), q2_b3 = q2_of(0, 0, 1.0/3.0);
    nda::array<ComplexType, 1> exact(3);
    for (int w = 0; w < 3; ++w) {
      auto f = [&](double q2) { return ComplexType(-0.8 + 0.1*w, 0.05*w) + ComplexType(0.3 - 0.07*w, 0.02) * q2; };
      exact(w) = (2.0 * f(q2_b1) + 2.0 * f(q2_b2) + 2.0 * f(q2_b3)) / 6.0;
    }
    INFO("|IBZ - exact| = " << nda::norm(head_sym - exact) << ", |full-BZ - exact| = " << nda::norm(head_full - exact)
         << ", |IBZ - full-BZ| = " << nda::norm(head_sym - head_full));
    CHECK(nda::norm(head_sym - exact) < 1e-11);
    CHECK(nda::norm(head_full - exact) < 1e-11);
    CHECK(nda::norm(head_sym - head_full) < 1e-11);
  }

  TEST_CASE("gygi_average_counts_full_bz_multiplicity", "[methods_gw][div_utils]") {
    // div_utils::extrapolate_eps_inv_q0("gygi_average") on the IBZ q-set of the _sym fixtures with a head equal
    // to the IBZ column index (constant in each star), vs a brute-force mean over the smallest-|q| points of the
    // full-BZ list Qpts() of the IBZ column of each point (each star weighted by its multiplicity).
    // All three fixtures have one star at the smallest |q|, so this checks the column mapping, not the weighting.
    auto& mpi = utils::make_unit_test_mpi_context();
    for (std::string name : {"qe_lih222_sym", "qe_lih223_sym", "qe_si333_sym"}) {
    auto mf = mf::default_MF(mpi, name, mf::h5_input_type);
    long nibz = mf.nqpts_ibz();
    nda::array<ComplexType, 2> eps(3, nibz);
    for (int w = 0; w < 3; ++w) for (long i = 0; i < nibz; ++i) eps(w, i) = ComplexType(double(i) + w, 0.5 * w);
    auto head = div_utils::extrapolate_eps_inv_q0(eps, mf, "gygi_average");

    auto Q = mf.Qpts();
    auto norm_of = [&](long iq) { return std::sqrt(Q(iq,0)*Q(iq,0) + Q(iq,1)*Q(iq,1) + Q(iq,2)*Q(iq,2)); };
    double qmin = 1e300;
    for (long iq = 0; iq < mf.nqpts(); ++iq) if (norm_of(iq) > 1e-10) qmin = std::min(qmin, norm_of(iq));
    double sum = 0; long n = 0, nstar_min = 0;
    nda::array<int, 1> seen(nibz); seen() = 0;
    for (long iq = 0; iq < mf.nqpts(); ++iq) {
      if (norm_of(iq) > 1e-10 and std::abs(norm_of(iq) - qmin) < 1e-10) {
        int i = mf.qp_to_ibz(iq);
        sum += i; ++n;
        if (!seen(i)) { seen(i) = 1; ++nstar_min; }
      }
    }
    INFO("smallest-|q|: " << n << " full-BZ points in " << nstar_min << " stars; head(0) = " << head(0));
    CHECK(std::abs(head(0) - ComplexType(sum / n)) < 1e-12);
    CHECK(std::abs(head(1) - head(0) - ComplexType(1.0, 0.5)) < 1e-12);
    }
  }

  // Full-BZ q mesh of a lattice: cartesian q = sum_j c_j b_j, c_j = i_j / N_j for i_j in (-N_j/2, N_j/2], with the
  // reciprocal vectors b_j = 2 pi (a_k x a_l) / V of the rows a_j of lattv.
  struct lattice_mesh_t {
    nda::array<double, 2> lattv, B, Q_bz;
    lattice_mesh_t(nda::array<double, 2> const& a, std::array<int, 3> N) : lattv(a), B(3, 3) {
      auto cross = [&](int i, int j, int d) {
        return a(i, (d+1)%3) * a(j, (d+2)%3) - a(i, (d+2)%3) * a(j, (d+1)%3);
      };
      double vol = 0.0;
      for (int d = 0; d < 3; ++d) vol += a(0, d) * cross(1, 2, d);
      for (int i = 0; i < 3; ++i) for (int d = 0; d < 3; ++d) B(i, d) = two_pi * cross((i+1)%3, (i+2)%3, d) / vol;
      std::vector<std::array<double, 3>> c;
      for (int i = -N[0]/2 + 1; i <= N[0]/2; ++i) for (int j = -N[1]/2 + 1; j <= N[1]/2; ++j)
        for (int k = -N[2]/2 + 1; k <= N[2]/2; ++k) c.push_back({double(i)/N[0], double(j)/N[1], double(k)/N[2]});
      Q_bz = nda::array<double, 2>(c.size(), 3);
      for (size_t n = 0; n < c.size(); ++n)
        for (int d = 0; d < 3; ++d) Q_bz(n, d) = c[n][0]*B(0, d) + c[n][1]*B(1, d) + c[n][2]*B(2, d);
    }
  };

  TEST_CASE("gygi_head_closed_direction_sets", "[methods_gw][div_utils]") {
    // div_utils::head_fit_directions(closed=true) vs the expected number of directions per lattice
    // (6 axes where they are already invariant; fcc adds +-(1,1,1) -> 8; bcc the 12 <110>; hexagonal +-(1,-1,0) -> 8;
    // 4x4x2 tetragonal and 4x4x2 orthorhombic stay at 6), and closed=false vs the six signed axes.
    double s3 = std::sqrt(3.0);
    std::vector<std::tuple<std::string, nda::array<double, 2>, std::array<int, 3>, size_t>> cases = {
      {"sc",   nda::array<double, 2>{{1,0,0},{0,1,0},{0,0,1}},             {4,4,4}, 6},
      {"fcc",  nda::array<double, 2>{{0,.5,.5},{.5,0,.5},{.5,.5,0}},       {4,4,4}, 8},
      {"bcc",  nda::array<double, 2>{{-.5,.5,.5},{.5,-.5,.5},{.5,.5,-.5}}, {4,4,4}, 12},
      {"hex",  nda::array<double, 2>{{1,0,0},{-.5,s3/2,0},{0,0,1.6}},      {4,4,4}, 8},
      {"tet",  nda::array<double, 2>{{1,0,0},{0,1,0},{0,0,1.5}},           {4,4,2}, 6},
      {"orth", nda::array<double, 2>{{1,0,0},{0,1.3,0},{0,0,1.7}},         {4,4,2}, 6},
    };
    for (auto& [name, a, N, ndir] : cases) {
      lattice_mesh_t g(a, N);
      auto closed = div_utils::head_fit_directions(g.Q_bz, g.lattv, true);
      auto axes = div_utils::head_fit_directions(g.Q_bz, g.lattv, false);
      INFO(name << ": " << closed.size() << " closed directions");
      CHECK(closed.size() == ndir);
      if (name == "hex") {
        // The 60-degree reciprocal basis makes b1 - b2 the third in-plane axis.
        CHECK(std::find(closed.begin(), closed.end(), std::array<int, 3>{1, -1, 0}) != closed.end());
      }
      CHECK(axes.size() == 6);
      // every signed axis is in the closed set, and the set is invariant under n -> -n
      for (auto const& n : axes) CHECK(std::find(closed.begin(), closed.end(), n) != closed.end());
      for (auto const& n : closed) {
        std::array<int, 3> m = {-n[0], -n[1], -n[2]};
        CHECK(std::find(closed.begin(), closed.end(), m) != closed.end());
      }
    }
    // fcc: the closed set contains +-(1,1,1)
    lattice_mesh_t fcc(nda::array<double, 2>{{0,.5,.5},{.5,0,.5},{.5,.5,0}}, {4,4,4});
    auto d = div_utils::head_fit_directions(fcc.Q_bz, fcc.lattv, true);
    CHECK(std::find(d.begin(), d.end(), std::array<int, 3>{1, 1, 1}) != d.end());
    CHECK(std::find(d.begin(), d.end(), std::array<int, 3>{-1, -1, -1}) != d.end());
  }

  TEST_CASE("gygi_head_closed_cubic_invariance", "[methods_gw][div_utils]") {
    // div_utils::head_fit_directions(closed=true) vs the 48 cubic operations (signed permutations of x,y,z) applied to
    // the cartesian vectors sum_i n_i b_i of the directions of fcc, bcc and sc: every image is in the set.
    std::vector<nda::array<double, 2>> lattices = {
      nda::array<double, 2>{{0,.5,.5},{.5,0,.5},{.5,.5,0}},
      nda::array<double, 2>{{-.5,.5,.5},{.5,-.5,.5},{.5,.5,-.5}},
      nda::array<double, 2>{{1,0,0},{0,1,0},{0,0,1}}};
    for (auto const& a : lattices) {
      lattice_mesh_t g(a, {4,4,4});
      auto dirs = div_utils::head_fit_directions(g.Q_bz, g.lattv, true);
      auto cart = [&](std::array<int, 3> const& n) {
        std::array<double, 3> v;
        for (int d = 0; d < 3; ++d) v[d] = n[0]*g.B(0, d) + n[1]*g.B(1, d) + n[2]*g.B(2, d);
        return v;
      };
      int perm[3] = {0, 1, 2};
      long nmiss = 0;
      do {
        for (int sx : {1, -1}) for (int sy : {1, -1}) for (int sz : {1, -1}) {
          double sgn[3] = {double(sx), double(sy), double(sz)};
          for (auto const& n : dirs) {
            auto v = cart(n);
            std::array<double, 3> w = {sgn[0]*v[perm[0]], sgn[1]*v[perm[1]], sgn[2]*v[perm[2]]};
            bool found = false;
            for (auto const& m : dirs) {
              auto u = cart(m);
              if (std::abs(u[0]-w[0]) + std::abs(u[1]-w[1]) + std::abs(u[2]-w[2]) < 1e-9) found = true;
            }
            if (not found) ++nmiss;
          }
        }
      } while (std::next_permutation(perm, perm + 3));
      INFO(dirs.size() << " directions, " << nmiss << " images outside the set");
      CHECK(nmiss == 0);
    }
  }

  TEST_CASE("gygi_head_closed_t2_response", "[methods_gw][div_utils]") {
    // div_utils::extrapolate_gygi_q0 on the fcc 4x4x4 mesh for a T2 head, eps(q) = a + c (qx qy/|q|^2)(1 + 0.3|q|^2),
    // the form of the change of the head under a T2 perturbation (the field or a Gamma phonon): vs its q=0 value a.
    // The six signed axes are three of the four <111> lines, qx qy/|q|^2 = -1/3, -1/3, +1/3 on them, so the average
    // is a - c/9; the closed set holds all four lines and gives a. The old number is checked first.
    lattice_mesh_t g(nda::array<double, 2>{{0,.5,.5},{.5,0,.5},{.5,.5,0}}, {4,4,4});
    long nq = g.Q_bz.shape(0);
    double c = 0.7;
    nda::array<ComplexType, 2> eps(3, nq);
    nda::array<int, 1> identity(nq);
    for (long iq = 0; iq < nq; ++iq) {
      identity(iq) = iq;
      double q2 = g.Q_bz(iq,0)*g.Q_bz(iq,0) + g.Q_bz(iq,1)*g.Q_bz(iq,1) + g.Q_bz(iq,2)*g.Q_bz(iq,2);
      for (int w = 0; w < 3; ++w) {
        double t2 = (q2 > 1e-12) ? g.Q_bz(iq,0)*g.Q_bz(iq,1)/q2 : 0.0;
        eps(w, iq) = ComplexType(-0.8 + 0.1*w, 0.05*w) + c * t2 * (1.0 + 0.3*q2) + 0.2 * q2;
      }
    }
    nda::array<ComplexType, 1> exact(3);
    for (int w = 0; w < 3; ++w) exact(w) = ComplexType(-0.8 + 0.1*w, 0.05*w);
    auto head_axes   = div_utils::extrapolate_gygi_q0(eps, g.Q_bz, g.lattv, identity, 10, false);
    auto head_closed = div_utils::extrapolate_gygi_q0(eps, g.Q_bz, g.lattv, identity, 10, false, true);
    INFO("|axes - exact| = " << nda::norm(head_axes - exact) << " (c/9 sqrt(3) = " << c/9.0*std::sqrt(3.0)
         << "), |closed - exact| = " << nda::norm(head_closed - exact));
    CHECK(std::abs(nda::norm(head_axes - exact) - c/9.0*std::sqrt(3.0)) < 1e-11);
    CHECK(nda::norm(head_closed - exact) < 1e-11);
  }

  // eps(q) = eps_inf + a_0/q^2 + c q^2 on the q mesh Q: eps^-1 - 1 of nw frequencies
  nda::array<ComplexType, 2> make_screened_eps_inv(nda::array<double, 2> const& Q, nda::array<double, 1> const& eps_inf,
                                                   nda::array<double, 1> const& a0, double c) {
    nda::array<ComplexType, 2> eps_inv(a0.size(), Q.shape(0));
    for (long w = 0; w < a0.size(); ++w)
      for (long iq = 0; iq < Q.shape(0); ++iq) {
        double q2 = Q(iq,0)*Q(iq,0) + Q(iq,1)*Q(iq,1) + Q(iq,2)*Q(iq,2);
        eps_inv(w, iq) = (q2 > 1e-12) ? 1.0 / (eps_inf(w) + a0(w) / q2 + c * q2) - 1.0 : 0.0;
      }
    return eps_inv;
  }

  // F of screened_head_factor_on_mesh on the cubic 4x4x4 mesh of cubic_q4_t
  nda::array<double, 1> screened_factor(cubic_q4_t const& g, nda::array<double, 1> const& a0,
                                        nda::array<ComplexType, 2> const& eps_inv, nda::array<double, 1> const& omega,
                                        double wmax, double M, nda::array<double, 1>* eps_inf_out = nullptr) {
    nda::array<int, 1> identity(g.Q_bz.shape(0));
    for (int i = 0; i < identity.shape(0); ++i) identity(i) = i;
    methods::MBState::screened_head_t head;
    head.a_0_w = a0;
    methods::solvers::screened_head_factor_on_mesh(head, eps_inv, omega, wmax, g.Q_bz, nda::matrix<double>(g.lattv), identity,
                                                   nda::array<int, 1>{4, 4, 4}, M, "yukawa");
    if (eps_inf_out) *eps_inf_out = head.eps_infty_w;
    return head.factor_w;
  }

  TEST_CASE("screened_head_factor", "[methods_gw][div_utils]") {
    // screened_head_factor_on_mesh for a made-up eps(q) = eps_inf + a_0/q^2 + c q^2 (two points per direction, so the
    // fit in q^2 is exact) against F = M(a_0'/eps_inf)/eps_inf with a_0' = a_0 wmax^2/(w^2 + wmax^2)
    cubic_q4_t g;
    nda::matrix<double> lattv(g.lattv);
    const nda::array<int, 1> mesh = {4, 4, 4};
    const double M = utils::yukawa_madelung(0.0, lattv, mesh), wmax = 3.0;
    const double N_q = 64.0;
    nda::array<double, 1> omega = {0.0, 0.5, 2.0, 7.0}, eps_inf = {5.0, 3.0, 1.5, 1.01}, a0 = {0.7, 0.2, 0.03, 0.0};
    auto eps_inv = make_screened_eps_inv(g.Q_bz, eps_inf, a0, 0.02);
    nda::array<double, 1> eps_inf_found;
    auto F = screened_factor(g, a0, eps_inv, omega, wmax, M, &eps_inf_found);
    for (long n = 0; n < 4; ++n) {
      double a0_reg = a0(n) * wmax * wmax / (omega(n) * omega(n) + wmax * wmax);
      double exact = utils::yukawa_madelung(a0_reg / eps_inf(n), lattv, mesh) / eps_inf(n);
      INFO("w = " << omega(n) << ": F = " << F(n) << ", exact " << exact << ", eps_inf " << eps_inf_found(n));
      CHECK(std::abs(eps_inf_found(n) - eps_inf(n)) < 1e-8);
      CHECK(std::abs(F(n) - exact) < 1e-8);
    }
    // F(a_0 = 0) is M / eps_inf, and the unregulated a_0 would give another F at w > 0
    CHECK(std::abs(F(3) - M / eps_inf(3)) < 1e-12);
    CHECK(std::abs(F(2) - utils::yukawa_madelung(a0(2) / eps_inf(2), lattv, mesh) / eps_inf(2)) > 1e-4);

    // F is continuous through eps_inf = 0, where it is 4 pi / (N_q Omega a_0'); a_0 < 0 is taken as 0
    nda::array<double, 1> omega2 = {0.0, 0.0, 0.0}, eps_small = {1e-6, -1e-6, 5.0}, a02 = {0.7, 0.7, -0.3};
    auto eps_inv2 = make_screened_eps_inv(g.Q_bz, eps_small, a02, 0.0);
    // the third row: eps(q) = 5 - 0.3/q^2 has eps_inf = 5, and a_0 < 0 is dropped from the fit and from F
    for (long iq = 0; iq < g.Q_bz.shape(0); ++iq) eps_inv2(2, iq) = 1.0 / 5.0 - 1.0;
    auto F2 = screened_factor(g, a02, eps_inv2, omega2, wmax, M);
    double limit = 4.0 * std::numbers::pi / (N_q * 1.0 * 0.7);
    INFO("F(eps_inf = +-1e-6) = " << F2(0) << " " << F2(1) << ", limit " << limit << ", F(a_0 < 0) = " << F2(2));
    CHECK(std::abs(F2(0) / limit - 1.0) < 1e-4);
    CHECK(std::abs(F2(1) / limit - 1.0) < 1e-12);
    CHECK(std::abs(F2(2) - M / 5.0) < 1e-12);

    // M = 0 (models): F = 0
    auto F0 = screened_factor(g, a0, eps_inv, omega, wmax, 0.0);
    CHECK(nda::max_element(nda::abs(F0)) == 0.0);
  }

  TEST_CASE("screened_head_identity_complex", "[methods_gw][div_utils]") {
    // W_q = Wbar + 4 pi w w^H / (Omega (a_0 + q^2)) with v = vbar + 4 pi h h^H / (Omega q^2) for complex h, complex Hermitian
    // Pi < 0 and vbar > 0: p, w and a_0 by apply_at_q0 and make_screened_head, as the dense Dyson step builds them. The mean
    // fields of the tests have a real h and Pi at q = 0, where a wrong conjugate or a transposed block is not seen.
    auto& mpi = utils::make_unit_test_mpi_context();
    using math::nda::make_distributed_array;
    const long n = 32;
    const double volume = 250.0;
    nda::matrix<ComplexType> A(n, n), B(n, n);
    nda::array<ComplexType, 2> h_row(1, n);
    // the same numbers on every rank
    for (long i = 0; i < n; ++i) {
      h_row(0, i) = ComplexType(std::sin(1.3 * i + 0.4), std::cos(0.7 * i * i + 0.1));
      for (long j = 0; j < n; ++j) {
        A(i, j) = ComplexType(std::sin(0.9 * i + 2.3 * j * j + 0.2), std::cos(1.7 * i * i + 0.5 * j)) / double(n);
        B(i, j) = ComplexType(std::cos(2.1 * i + 0.3 * j * j), std::sin(0.4 * i * i + 1.9 * j + 1.0)) / double(n);
      }
    }
    nda::matrix<ComplexType> Pi = -1.0 * (A * nda::dagger(A)), vbar = B * nda::dagger(B);
    auto one_minus = [&](nda::matrix<ComplexType> const& v) {
      nda::matrix<ComplexType> M = -1.0 * (v * Pi);
      for (long i = 0; i < n; ++i) M(i, i) += 1.0;
      return nda::matrix<ComplexType>(nda::inverse(M) * v);
    };
    nda::matrix<ComplexType> Wbar = one_minus(vbar);

    auto distributed = [&](nda::matrix<ComplexType> const& M) {
      auto dM = make_distributed_array<nda::array<ComplexType, 4>>(mpi->comm, {1, 1, mpi->comm.size(), 1}, {1, 1, n, n});
      for (long i = 0; i < dM.local_shape()[2]; ++i)
        for (long j = 0; j < dM.local_shape()[3]; ++j)
          dM.local()(0, 0, i, j) = M(dM.origin()[2] + i, dM.origin()[3] + j);
      return dM;
    };
    auto p_wP = methods::solvers::apply_at_q0(distributed(Pi), h_row);
    nda::array<ComplexType, 2> w_wP = methods::solvers::apply_at_q0(distributed(vbar), p_wP);
    w_wP += methods::solvers::apply_at_q0(distributed(nda::matrix<ComplexType>(Wbar - vbar)), p_wP);
    w_wP += h_row;
    auto head = methods::solvers::make_screened_head(nda::array<ComplexType, 1>{h_row(0, nda::range::all)}, p_wP, w_wP, volume);
    REQUIRE(head.a_0_w(0) > 0.0);

    for (double q2 : {0.1 * head.a_0_w(0), 3.0 * head.a_0_w(0)}) {
      nda::matrix<ComplexType> v = vbar;
      for (long i = 0; i < n; ++i)
        for (long j = 0; j < n; ++j) v(i, j) += 4.0 * std::numbers::pi / (volume * q2) * h_row(0, i) * std::conj(h_row(0, j));
      nda::matrix<ComplexType> difference = one_minus(v) - Wbar, expected(n, n);
      for (long i = 0; i < n; ++i)
        for (long j = 0; j < n; ++j)
          expected(i, j) = 4.0 * std::numbers::pi / (volume * (head.a_0_w(0) + q2)) * head.w_wP(0, i) * std::conj(head.w_wP(0, j));
      double error = nda::frobenius_norm(nda::make_regular(difference - expected)) / nda::frobenius_norm(expected);
      app_log(0, "q^2 = {:.3e}, a_0 = {:.3e}: W_q - Wbar against the head, {:.3e}", q2, head.a_0_w(0), error);
      CHECK(error < 1e-10);
    }
  }

  TEST_CASE("screened_head_factor_gygi_limit", "[methods_gw][div_utils]") {
    // a_0 = 0 and one point per direction (2x2x2): M (eps^-1 - 1) of "gygi" is F - M
    nda::array<double, 2> Q(8, 3);
    nda::array<int, 1> identity(8);
    for (int iq = 0; iq < 8; ++iq) {
      identity(iq) = iq;
      for (int d = 0; d < 3; ++d) Q(iq, d) = -two_pi * 0.5 * ((iq >> d) & 1);
    }
    nda::matrix<double> lattv = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    const nda::array<int, 1> mesh = {2, 2, 2};
    const double M = utils::yukawa_madelung(0.0, lattv, mesh);
    nda::array<ComplexType, 2> eps_inv(2, 8);
    for (long w = 0; w < 2; ++w)
      for (long iq = 0; iq < 8; ++iq) eps_inv(w, iq) = -0.8 + 0.1 * double(w) + 0.07 * double(iq % 5);
    methods::MBState::screened_head_t head;
    head.a_0_w = nda::array<double, 1>::zeros({2});
    methods::solvers::screened_head_factor_on_mesh(head, eps_inv, nda::array<double, 1>{0.0, 1.0}, 3.0, Q, lattv, identity, mesh,
                                                   M, "yukawa");
    auto head_gygi = div_utils::extrapolate_gygi_q0(eps_inv, Q, lattv, identity, 10, false);
    for (long w = 0; w < 2; ++w) {
      INFO("F - M = " << head.factor_w(w) - M << ", M (eps^-1 - 1) = " << M * head_gygi(w).real());
      CHECK(std::abs(head.factor_w(w) - M - M * head_gygi(w).real()) < 1e-12);
    }
  }

  TEST_CASE("screened_head_factor_tail", "[methods_gw][div_utils]") {
    // D(iw) = F(iw) - M for a Pi that does not conserve charge, a_0 ~ 1/w^2: D on the DLR nodes, transformed to tau and
    // back to frequencies between the nodes, against D evaluated there. Without the regulator D has a 1/w tail.
    const double beta = 100.0, wmax = 3.0, M = 0.2;
    imag_axes_ft::IAFT ft(beta, wmax, imag_axes_ft::dlr_basis, "high");
    cubic_q4_t g;
    nda::matrix<double> lattv(g.lattv);
    const nda::array<int, 1> mesh = {4, 4, 4};
    const double M_mesh = utils::yukawa_madelung(0.0, lattv, mesh);
    const double c = 0.4, delta = 0.3, plasmon = 1.0;
    // eps_inf -> 1 as w -> infinity, so D -> 0 there
    auto factor = [&](nda::array<double, 1> const& omega) {
      nda::array<double, 1> eps(omega.size()), a0(omega.size());
      for (long n = 0; n < omega.size(); ++n) {
        eps(n) = 1.0 + 2.0 * plasmon * plasmon / (omega(n) * omega(n) + plasmon * plasmon);
        a0(n) = c * delta * delta / (omega(n) * omega(n) + delta * delta);
      }
      return screened_factor(g, a0, make_screened_eps_inv(g.Q_bz, eps, a0, 0.0), omega, wmax, M_mesh);
    };

    auto wn_nodes = ft.wn_mesh_b();
    long nw = (ft.nw_b() % 2 == 0) ? ft.nw_b() / 2 : ft.nw_b() / 2 + 1;
    nda::array<double, 1> omega(nw);
    for (long n = 0; n < nw; ++n) omega(n) = wn_nodes(ft.nw_b() / 2 + n) * std::numbers::pi / beta;
    auto F = factor(omega);
    nda::array<ComplexType, 2> D_w(nw, 1);
    for (long n = 0; n < nw; ++n) D_w(n, 0) = F(n) - M_mesh;
    long nt = (ft.nt_b() % 2 == 0) ? ft.nt_b() / 2 : ft.nt_b() / 2 + 1;
    nda::array<ComplexType, 2> D_t(nt, 1), D_back(nw, 1);
    ft.w_to_tau_PHsym(D_w, D_t);

    // frequencies between the nodes (bosonic indices 2m)
    std::vector<long> wn_out;
    for (long m = 1; m < 2000; m = long(1.15 * double(m)) + 1) wn_out.push_back(2 * m);
    nda::array<long, 1> wn_new(wn_out.size());
    std::copy(wn_out.begin(), wn_out.end(), wn_new.data());
    nda::array<double, 1> omega_new(wn_out.size());
    for (long n = 0; n < wn_new.size(); ++n) omega_new(n) = double(wn_new(n)) * std::numbers::pi / beta;
    auto T_ww = ft.construct_w_interpolate_matrix(wn_new, imag_axes_ft::boson, true);
    auto F_new = factor(omega_new);
    double err = 0.0, scale = 0.0;
    for (long i = 0; i < wn_new.size(); ++i) {
      ComplexType D = 0.0;
      for (long n = 0; n < nw; ++n) D += T_ww(i, n) * D_w(n, 0);
      err = std::max(err, std::abs(D - (F_new(i) - M_mesh)));
      scale = std::max(scale, std::abs(F_new(i) - M_mesh));
    }
    INFO("largest error of D between the nodes " << err << " Ha, largest D " << scale << " Ha");
    CHECK(scale > 1e-3);
    CHECK(err < 1e-6);
  }

} // g0_div_utils_tests
