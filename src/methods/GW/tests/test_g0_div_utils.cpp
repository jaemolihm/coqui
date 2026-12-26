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

#include <map>
#include <random>

#include "catch2/catch.hpp"

#include "utilities/test_common.hpp"
#include "utilities/mpi_context.h"
#include "mean_field/default_MF.hpp"
#include "utilities/kpoint_utils.hpp"
#include "methods/GW/g0_div_utils.hpp"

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

  // All shortest vectors q + G of the q list Q (div_utils::head_fit_points with the values' columns given by q_to_col)
  template<nda::ArrayOfRank<1> map_t>
  auto shortest_points(nda::array<double, 2> const& Q, nda::array<double, 2> const& B, map_t const& q_to_col) {
    nda::array<double, 2> head(nda::max_element(q_to_col) + 1, 3);
    head() = 0.0;   // zero heads are shortest: every q is expanded
    return div_utils::head_fit_points(Q, B, q_to_col, head);
  }

  nda::array<double, 2> const cubic_recv = {{two_pi, 0.0, 0.0}, {0.0, two_pi, 0.0}, {0.0, 0.0, two_pi}};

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
    // fit points: all shortest vectors (the zone boundary from both sides), with the column of their value
    auto [Q, col] = shortest_points(g.Q_bz, cubic_recv, identity);
    auto [Q_c, col_c] = shortest_points(g.Q_bz, cubic_recv, g.bz_to_ibz);
    auto [Q_only, col_only] = shortest_points(g.Q_ibz, cubic_recv, ibz_identity);

    auto head_bz  = div_utils::extrapolate_gygi_q0(eps_bz, Q, g.lattv, col, 10, false);
    auto head_ibz = div_utils::extrapolate_gygi_q0(eps_ibz, Q_c, g.lattv, col_c, 10, false);
    auto head_ibz_only = div_utils::extrapolate_gygi_q0(eps_ibz, Q_only, g.lattv, col_only, 10, false);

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
    auto head2_bz  = div_utils::extrapolate_gygi_q0(eps2_bz, Q, g.lattv, col, 10, false);
    auto head2_ibz = div_utils::extrapolate_gygi_q0(eps2_ibz, Q_c, g.lattv, col_c, 10, false);
    double diff2 = nda::norm(head2_bz - head2_ibz);
    INFO("quadratic: |IBZ - full-BZ| = " << diff2);
    CHECK(diff2 < 1e-11);
  }

  TEST_CASE("gygi_head_boundary_point_both_sides", "[methods_gw][div_utils]") {
    // div_utils::find_n_closest_per_direction on the fit points of the full 4x4x4 grid (box points, the boundary stored as
    // -b_i/2 only) vs the expected axis lists: +bi and -bi both hold {0.25, 0.5}.
    cubic_q4_t g;
    nda::array<int, 1> identity(g.Q_bz.shape(0));
    for (int i = 0; i < identity.shape(0); ++i) identity(i) = i;
    auto [Q, col] = shortest_points(g.Q_bz, cubic_recv, identity);
    auto lists = div_utils::find_n_closest_per_direction(Q, g.lattv, 11);
    for (int dir = 0; dir < 6; ++dir) {
      std::vector<double> coords;
      for (int iq : lists[dir]) {
        double q2 = Q(iq,0)*Q(iq,0) + Q(iq,1)*Q(iq,1) + Q(iq,2)*Q(iq,2);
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
    auto [Q, col] = shortest_points(g.Q_bz, cubic_recv, identity);
    auto head2d = div_utils::extrapolate_gygi_q0(eps, Q, g.lattv, col, 10, true);
    auto head3d = div_utils::extrapolate_gygi_q0(eps, Q, g.lattv, col, 10, false);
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
    auto head_sym = div_utils::extrapolate_eps_inv_q0(head_of(mf_sym.Qpts_ibz()), mf_sym, mf_sym.Qpts_ibz(), "gygi");
    auto head_full = div_utils::extrapolate_eps_inv_q0(head_of(mf_full.Qpts_ibz()), mf_full, mf_full.Qpts_ibz(), "gygi");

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
    auto head = div_utils::extrapolate_eps_inv_q0(eps, mf, mf.Qpts_ibz(), "gygi_average");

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
      for (int i = -((N[0]-1)/2); i <= N[0]/2; ++i) for (int j = -((N[1]-1)/2); j <= N[1]/2; ++j)
        for (int k = -((N[2]-1)/2); k <= N[2]/2; ++k) c.push_back({double(i)/N[0], double(j)/N[1], double(k)/N[2]});
      Q_bz = nda::array<double, 2>(c.size(), 3);
      for (size_t n = 0; n < c.size(); ++n)
        for (int d = 0; d < 3; ++d) Q_bz(n, d) = c[n][0]*B(0, d) + c[n][1]*B(1, d) + c[n][2]*B(2, d);
    }
  };

  // fcc and bcc primitive vectors in a rotated frame (entries irrational), rounded to `digits` decimals when digits > 0, as in an
  // input file: the point-group operations are then isometries of the metric to 1e-digits only
  nda::array<double, 2> rotated_cell(std::string const& type, int digits) {
    double a = 10.2623, s2 = std::sqrt(2.0), s3 = std::sqrt(3.0);
    nda::array<double, 2> lattv(3, 3);
    if (type == "fcc") {
      double h = a / s2;
      lattv = nda::array<double, 2>{{h*s3/2, h/2, 0}, {h*s3/2, -h/2, 0}, {h/s3, 0, h*s2/s3}};
    } else {
      double h = a * s3 / 2;
      lattv = nda::array<double, 2>{{h, 0, 0}, {-h/3, h*s2*2/3, 0}, {-h/3, -h*s2/3, h*std::sqrt(2.0/3.0)}};
    }
    if (digits > 0) {
      double f = std::pow(10.0, digits);
      for (int i = 0; i < 3; ++i)
        for (int d = 0; d < 3; ++d) lattv(i, d) = std::round(lattv(i, d) * f) / f;
    }
    return lattv;
  }

  // Column of every point of lattice_mesh_t(lattv, N).Q_bz under the integer isometries (entries -1..1) of the lattice and
  // inversion, and the first point of every column: the star map of the full point group when lattv is the exact lattice
  std::pair<nda::array<long, 1>, std::vector<long>> star_map(nda::array<double, 2> const& lattv, std::array<int, 3> N) {
    lattice_mesh_t g(lattv, N);
    std::vector<std::array<int, 3>> vectors;
    for (int i = -1; i <= 1; ++i) for (int j = -1; j <= 1; ++j) for (int k = -1; k <= 1; ++k) vectors.push_back({i, j, k});
    // metric of the reciprocal vectors
    auto dot = [&](std::array<int, 3> const& u, std::array<int, 3> const& v) {
      double s = 0.0;
      for (int d = 0; d < 3; ++d)
        s += (u[0]*g.B(0, d) + u[1]*g.B(1, d) + u[2]*g.B(2, d)) * (v[0]*g.B(0, d) + v[1]*g.B(1, d) + v[2]*g.B(2, d));
      return s;
    };
    std::array<std::array<int, 3>, 3> e = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    std::vector<std::array<std::array<int, 3>, 3>> ops;
    for (auto const& x : vectors) for (auto const& y : vectors) for (auto const& z : vectors) {
      std::array<std::array<int, 3>, 3> M = {x, y, z};
      bool isometry = true;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) isometry = isometry and std::abs(dot(M[i], M[j]) - dot(e[i], e[j])) < 1e-8;
      if (isometry) ops.push_back(M);
    }
    // mesh indices of every point, c_a = m_a / N_a modulo 1
    nda::array<double, 2> Binv(3, 3);
    nda::matrix<double> B(3, 3);
    B() = g.B;
    Binv = nda::inverse(B);
    long nq = g.Q_bz.shape(0);
    std::vector<std::array<int, 3>> mesh(nq);
    std::map<std::array<int, 3>, long> index;
    auto wrap = [&](std::array<int, 3> m) { for (int a = 0; a < 3; ++a) m[a] = ((m[a] % N[a]) + N[a]) % N[a]; return m; };
    for (long iq = 0; iq < nq; ++iq) {
      for (int a = 0; a < 3; ++a)
        mesh[iq][a] = int(std::llround(N[a] * (g.Q_bz(iq,0)*Binv(0,a) + g.Q_bz(iq,1)*Binv(1,a) + g.Q_bz(iq,2)*Binv(2,a))));
      index[wrap(mesh[iq])] = iq;
    }
    nda::array<long, 1> col(nq);
    col() = -1;
    std::vector<long> reps;
    for (long iq = 0; iq < nq; ++iq) {
      if (col(iq) >= 0) continue;
      col(iq) = reps.size();
      reps.push_back(iq);
      for (auto const& M : ops)
        for (int sgn : {1, -1}) {
          // image of the crystal coordinates c under M: (c M)_b = sum_a c_a M_ab
          std::array<int, 3> m = {0, 0, 0};
          bool on_mesh = true;
          for (int b = 0; b < 3; ++b) {
            double x = 0.0;
            for (int a = 0; a < 3; ++a) x += double(mesh[iq][a]) * M[a][b] / N[a];
            x *= sgn * N[b];
            m[b] = int(std::llround(x));
            on_mesh = on_mesh and std::abs(x - m[b]) < 1e-8;
          }
          if (not on_mesh) continue;
          auto it = index.find(wrap(m));
          REQUIRE(it != index.end());
          if (col(it->second) < 0) col(it->second) = col(iq);
        }
    }
    return {col, reps};
  }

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
    // lattice vectors given to 6 or 7 decimals: the same numbers of directions as with the exact ones
    for (int digits : {6, 7}) {
      for (auto const& [type, ndir] : std::vector<std::pair<std::string, size_t>>{{"fcc", 8}, {"bcc", 12}}) {
        lattice_mesh_t g(rotated_cell(type, digits), {4, 4, 4});
        auto closed = div_utils::head_fit_directions(g.Q_bz, g.lattv, true);
        INFO(type << ", " << digits << " decimals: " << closed.size() << " closed directions");
        CHECK(closed.size() == ndir);
      }
    }
    // fcc: the closed set contains +-(1,1,1)
    lattice_mesh_t fcc(nda::array<double, 2>{{0,.5,.5},{.5,0,.5},{.5,.5,0}}, {4,4,4});
    auto d = div_utils::head_fit_directions(fcc.Q_bz, fcc.lattv, true);
    CHECK(std::find(d.begin(), d.end(), std::array<int, 3>{1, 1, 1}) != d.end());
    CHECK(std::find(d.begin(), d.end(), std::array<int, 3>{-1, -1, -1}) != d.end());
  }

  TEST_CASE("gygi_head_closed_fcc_supercell_basis", "[methods_gw][div_utils]") {
    // div_utils::head_fit_directions(closed=true) on the fcc lattice in the basis a1 = (1,0,0), a2 = (-1/2,1/2,0),
    // a3 = (-1/2,0,1/2), meshes m x 2m x 2m: 14 directions (6 <100> and 8 <111> in cartesian axes), and
    // div_utils::head_directions_closed vs the 24 operations of T_d (signed permutations of x, y, z with an even number
    // of minus signs): true for them, false for the 12 with entries 0, +-1, which the cubic operations do not preserve.
    nda::array<double, 2> a = {{1.0, 0.0, 0.0}, {-0.5, 0.5, 0.0}, {-0.5, 0.0, 0.5}};
    nda::array<double, 3> R(24, 3, 3);
    R() = 0.0;
    int perm[3] = {0, 1, 2};
    int iop = 0;
    do {
      for (auto const& sg : std::vector<std::array<int, 3>>{{1, 1, 1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}}) {
        for (int i = 0; i < 3; ++i) R(iop, i, perm[i]) = sg[i];
        ++iop;
      }
    } while (std::next_permutation(perm, perm + 3));
    for (int m : {2, 3, 4}) {
      lattice_mesh_t g(a, {m, 2 * m, 2 * m});
      auto closed = div_utils::head_fit_directions(g.Q_bz, g.lattv, true);
      CHECK(closed.size() == 14);
      CHECK(div_utils::head_directions_closed(closed, g.lattv, R));
      std::vector<std::array<int, 3>> unit_entries;
      for (auto const& n : closed)
        if (std::abs(n[0]) <= 1 and std::abs(n[1]) <= 1 and std::abs(n[2]) <= 1) unit_entries.push_back(n);
      CHECK(unit_entries.size() == 12);
      CHECK_FALSE(div_utils::head_directions_closed(unit_entries, g.lattv, R));
    }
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
    auto [Q, col] = shortest_points(g.Q_bz, g.B, identity);
    auto head_axes   = div_utils::extrapolate_gygi_q0(eps, Q, g.lattv, col, 10, false);
    auto head_closed = div_utils::extrapolate_gygi_q0(eps, Q, g.lattv, col, 10, false, true);
    INFO("|axes - exact| = " << nda::norm(head_axes - exact) << " (c/9 sqrt(3) = " << c/9.0*std::sqrt(3.0)
         << "), |closed - exact| = " << nda::norm(head_closed - exact));
    CHECK(std::abs(nda::norm(head_axes - exact) - c/9.0*std::sqrt(3.0)) < 1e-11);
    CHECK(nda::norm(head_closed - exact) < 1e-11);
  }

  TEST_CASE("gygi_head_stored_q_independent", "[methods_gw][div_utils]") {
    // The head fit of every treatment on a q list whose points carry random reciprocal vectors vs the same list unshifted,
    // for a model head that is a function of the shortest |q + G| (lattices with |b| ~ 0.6, so that gygi_extrplt has
    // points below |q| = 0.8), with the columns of the full BZ and of an IBZ (one column per |q + G|), to 1e-10. The rounded
    // cells (rotated fcc and bcc vectors given to 6 or 7 decimals) take as IBZ the stars of the point group, whose points
    // have |q + G| equal to 1e-6 only; their head at q = 0 is also compared with that of the exact cell, to 1e-4 (not for gygi_extrplt).
    // Negative control: fitting the stored vectors themselves (as before head_fit_points) gives another value or no point.
    double s3 = std::sqrt(3.0), a = 10.0;
    // name, lattice, mesh, exact lattice of a rounded cell (empty otherwise)
    std::vector<std::tuple<std::string, nda::array<double, 2>, std::array<int, 3>, nda::array<double, 2>>> cases = {
      {"fcc",     nda::array<double, 2>{{0,a/2,a/2},{a/2,0,a/2},{a/2,a/2,0}},        {4,4,4}, {}},
      {"bcc",     nda::array<double, 2>{{-a/2,a/2,a/2},{a/2,-a/2,a/2},{a/2,a/2,-a/2}}, {4,4,4}, {}},
      {"hex",     nda::array<double, 2>{{a,0,0},{-a/2,a*s3/2,0},{0,0,1.6*a}},          {4,4,4}, {}},
      {"shifted", nda::array<double, 2>{{a,0,0},{-a/2,a/2,0},{-a/2,0,a/2}},            {3,6,6}, {}},
      {"fcc 6 decimals", rotated_cell("fcc", 6), {4,4,4}, rotated_cell("fcc", 0)},
      {"fcc 7 decimals", rotated_cell("fcc", 7), {4,4,4}, rotated_cell("fcc", 0)},
      {"bcc 6 decimals", rotated_cell("bcc", 6), {4,4,4}, rotated_cell("bcc", 0)},
      {"bcc 7 decimals", rotated_cell("bcc", 7), {4,4,4}, rotated_cell("bcc", 0)},
    };
    std::mt19937 gen(7);
    std::uniform_int_distribution<int> shift(-1, 1);
    for (auto const& [name, lattv, N, exact] : cases) {
      lattice_mesh_t g(lattv, N);
      long nq = g.Q_bz.shape(0);
      nda::array<double, 2> Q_shift = g.Q_bz, Q_min(nq, 3);
      nda::array<long, 1> full(nq), ibz(nq);
      std::vector<double> ibz_abs;
      std::vector<long> reps;
      for (long iq = 0; iq < nq; ++iq) {
        std::array<int, 3> G = {shift(gen), shift(gen), shift(gen)};
        if (nda::norm(g.Q_bz(iq, nda::range::all)) < 1e-10) G = {0, 0, 0};   // q = 0 is stored as exactly zero
        for (int d = 0; d < 3; ++d) Q_shift(iq, d) += G[0]*g.B(0, d) + G[1]*g.B(1, d) + G[2]*g.B(2, d);
        auto v = utils::head_vector(g.Q_bz(iq, nda::range::all), g.B);
        Q_min(iq, nda::range::all) = v;
        double q_abs = std::sqrt(v(0)*v(0) + v(1)*v(1) + v(2)*v(2));
        auto it = std::find_if(ibz_abs.begin(), ibz_abs.end(), [&](double x) { return std::abs(x - q_abs) < 1e-8; });
        full(iq) = iq;
        ibz(iq) = it - ibz_abs.begin();
        if (it == ibz_abs.end()) { ibz_abs.push_back(q_abs); reps.push_back(iq); }
      }
      bool rounded = exact.size() > 0;
      if (rounded) {
        std::tie(ibz, reps) = star_map(exact, N);
        REQUIRE(long(reps.size()) < nq / 3);
      }
      auto model = [&](long ncol, bool is_full) {
        nda::array<ComplexType, 2> eps(3, ncol);
        for (long c = 0; c < ncol; ++c) {
          long iq = is_full ? c : reps[c];
          double q2 = Q_min(iq,0)*Q_min(iq,0) + Q_min(iq,1)*Q_min(iq,1) + Q_min(iq,2)*Q_min(iq,2);
          for (int w = 0; w < 3; ++w)
            eps(w, c) = ComplexType(-0.8 + 0.1*w, 0.05*w) + ComplexType(0.3 - 0.07*w, 0.02)*q2 + 0.4*q2*q2 - 0.2*q2*q2*q2;
        }
        return eps;
      };
      for (bool is_full : {true, false}) {
        auto const& q_to_col = is_full ? full : ibz;
        long ncol = is_full ? nq : long(reps.size());
        nda::array<double, 2> heads(ncol, 3);
        for (long c = 0; c < ncol; ++c) heads(c, nda::range::all) = Q_min(is_full ? c : reps[c], nda::range::all);
        auto eps = model(ncol, is_full);
        auto [Q0, col0] = div_utils::head_fit_points(g.Q_bz, g.B, q_to_col, heads);
        auto [Q1, col1] = div_utils::head_fit_points(Q_shift, g.B, q_to_col, heads);
        REQUIRE(Q0.shape(0) == Q1.shape(0));
        // +n and -n get equally many points
        auto dirs = div_utils::head_fit_directions(Q1, g.lattv, true);
        auto lists = div_utils::find_n_closest_per_direction(Q1, g.lattv, 100, dirs);
        for (size_t i = 0; i < dirs.size(); ++i) {
          auto j = std::find(dirs.begin(), dirs.end(), std::array<int, 3>{-dirs[i][0], -dirs[i][1], -dirs[i][2]}) - dirs.begin();
          REQUIRE(size_t(j) < dirs.size());
          CHECK(lists[i].size() == lists[j].size());
        }
        for (std::string treatment : {"gygi", "gygi_closed", "gygi_average", "gygi_smallest_q", "gygi_extrplt"}) {
          auto ref = div_utils::extrapolate_fit_points_q0(eps, Q0, col0, g.lattv, treatment);
          auto val = div_utils::extrapolate_fit_points_q0(eps, Q1, col1, g.lattv, treatment);
          double diff = nda::norm(val - ref);
          INFO(name << (is_full ? " full " : " ibz ") << treatment << ": |shifted - unshifted| = " << diff);
          CHECK(diff < 1e-10);
          // gygi_extrplt takes one point per distinct |q|, distinct to 1e-8: on a rounded cell a star enters several times
          if (rounded and treatment != "gygi_extrplt") {
            lattice_mesh_t ge(exact, N);
            nda::array<double, 2> heads_e(ncol, 3), Qe_min(nq, 3);
            for (long iq = 0; iq < nq; ++iq) Qe_min(iq, nda::range::all) = utils::head_vector(ge.Q_bz(iq, nda::range::all), ge.B);
            for (long c = 0; c < ncol; ++c) heads_e(c, nda::range::all) = Qe_min(is_full ? c : reps[c], nda::range::all);
            auto [Qe, cole] = div_utils::head_fit_points(ge.Q_bz, ge.B, q_to_col, heads_e);
            auto val_e = div_utils::extrapolate_fit_points_q0(eps, Qe, cole, ge.lattv, treatment);
            double diff_e = nda::norm(ref - val_e);
            INFO(name << (is_full ? " full " : " ibz ") << treatment << ": |rounded - exact cell| = " << diff_e);
            CHECK(diff_e < 1e-4);
          }
        }
        // Stored vectors in place of the shortest ones: the zero-shift value is not reproduced
        nda::array<long, 1> col_stored = q_to_col;
        auto stored_fit = [&]() {
          auto val = div_utils::extrapolate_fit_points_q0(eps, Q_shift, col_stored, g.lattv, "gygi");
          return double(nda::norm(val - div_utils::extrapolate_fit_points_q0(eps, Q0, col0, g.lattv, "gygi")));
        };
        auto dirs_s = div_utils::head_fit_directions(Q_shift, g.lattv, false);
        auto lists_s = div_utils::find_n_closest_per_direction(Q_shift, g.lattv, 100, dirs_s);
        long npts = 0;
        for (auto const& l : lists_s) npts += l.size();
        double control = (npts == 0) ? 1.0 : stored_fit();
        INFO(name << (is_full ? " full" : " ibz") << ": negative control, stored vectors: " << npts << " points, diff = " << control);
        CHECK(control > 1e-6);
      }
      // A head that belongs to a stored vector which is not the shortest one (old THC file): that vector alone is listed
      long iq_far = -1;
      for (long iq = 1; iq < nq and iq_far < 0; ++iq) {
        double s2 = 0.0, m2 = 0.0;
        for (int d = 0; d < 3; ++d) { s2 += Q_shift(iq,d)*Q_shift(iq,d); m2 += Q_min(iq,d)*Q_min(iq,d); }
        if (s2 > 1.01*m2) iq_far = iq;
      }
      REQUIRE(iq_far > 0);
      auto [Qs, cols] = div_utils::head_fit_points(Q_shift, g.B, full, Q_shift);
      long n_far = 0;
      for (long i = 0; i < cols.shape(0); ++i)
        if (cols(i) == iq_far) {
          ++n_far;
          CHECK(nda::norm(Qs(i, nda::range::all) - Q_shift(iq_far, nda::range::all)) < 1e-12);
        }
      CHECK(n_far == 1);
    }
  }

  TEST_CASE("gygi_head_old_file_boundary_points", "[methods_gw][div_utils]") {
    // Heads of the stored q (a THC file without "head_qpts") on the cell a2 = 2 a1 + y, whose stored box points are not the
    // shortest vectors of their classes: div_utils::head_fit_points lists q and -q where 2 q is a reciprocal vector. The "gygi"
    // head vs the values of the fit over the stored q list that puts a boundary point on both signs of its direction
    // (div_utils::extrapolate_gygi_q0 of commit e04d18b4), 2^3 and 4^3 meshes, to 1e-12.
    double a = 10.0;
    nda::array<double, 2> lattv = {{a, 0, 0}, {2*a, a, 0}, {0, 0, a}};
    std::vector<std::pair<int, std::array<ComplexType, 3>>> references = {
      {2, {ComplexType(-6.958454964201340e-01, 4.605815387175025e-03), ComplexType(-6.119658502752466e-01, 5.460581538717502e-02),
           ComplexType(-5.280862041303592e-01, 1.046058153871750e-01)}},
      {4, {ComplexType(-8.087668181930602e-01, 0.0), ComplexType(-7.087668181930602e-01, 0.05),
           ComplexType(-6.087668181930598e-01, 0.1)}}};
    for (auto const& [n, reference] : references) {
      lattice_mesh_t g(lattv, {n, n, n});
      long nq = g.Q_bz.shape(0);
      auto eps = make_head(g.Q_bz, 0.4);
      nda::array<long, 1> full(nq);
      for (long i = 0; i < nq; ++i) full(i) = i;
      auto [Q, col] = div_utils::head_fit_points(g.Q_bz, g.B, full, g.Q_bz);
      auto val = div_utils::extrapolate_fit_points_q0(eps, Q, col, g.lattv, "gygi");
      for (int w = 0; w < 3; ++w) {
        INFO(n << "^3, w = " << w << ": " << val(w).real() << " vs " << reference[w].real());
        CHECK(std::abs(val(w) - reference[w]) < 1e-12);
      }
    }
  }

} // g0_div_utils_tests
