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

#include <numbers>
#include <numeric>

#include "IO/app_loggers.h"
#include "methods/ERI/tests/star_mock.hpp"
#include "methods/SCF/lr_partners.hpp"
#include "nda/blas.hpp"
#include "utilities/test_common.hpp"

namespace bdft_tests {
using namespace methods;

namespace {

// The n x n x 1 mesh with a group of the lattice that keeps Q (a mesh point, crystal coordinates; Γ by default), the pivots
// on all grid points and random unitary orbitals (nbnd = Np), so that every sewing fit is exact. A kernel of wavevector Q
// obeys B(x+R, y+R) = e^{iQ·R} B(x, y) for lattice vectors R.
struct source_case {
  star_mock_thc thc;
  std::vector<utils::symm_op> ops;
  long n;
  std::array<double, 3> Q;
  std::mt19937 gen{17};

  source_case(std::vector<utils::symm_op> const& ops_, long n_, std::array<double, 3> const& Q_ = {0., 0., 0.})
      : thc{utils::make_unit_test_mpi_context(), std::make_shared<star_mock_mf>(), {}, {}, {}}, ops(ops_), n(n_), Q(Q_) {
    const long np = n * n;
    thc.mf->grid = nda::array<long, 1>{n, n, 1};
    thc.mf->nb = np;
    thc.mf->kpts = nda::array<double, 2>::zeros({np, 3});
    thc.orb = nda::array<ComplexType, 3>(np, np, np);
    thc.points = nda::array<long, 1>(np);
    thc.g.m = thc.mf->grid;
    for (long k = 0; k < np; ++k) {
      thc.mf->kpts(k, 0) = double(k / n) / n;
      thc.mf->kpts(k, 1) = double(k % n) / n;
      thc.orb(k, nda::ellipsis{}) = random_unitary(np, gen);
      thc.points(k) = k;
    }
  }

  // e^{i2πQ·L/n} of the translation L = (l0, l1) in grid points, a multiple of the n grid points of the unit cell
  ComplexType phase_Q(long l0, long l1) const {
    return std::exp(ComplexType(0.0, 2.0 * std::numbers::pi * (Q[0] * double(l0) + Q[1] * double(l1)) / double(n)));
  }

  // index of k+Q
  long kpq(long k) const {
    const long a = k / n + std::lround(Q[0] * double(n)), b = k % n + std::lround(Q[1] * double(n));
    return (((a % n) + n) % n) * n + (((b % n) + n) % n);
  }

  // A kernel B(x, y) of wavevector Q with B(x, y) = eta B(y, x): x on the unit cell, y = y0 + n R
  nda::array<ComplexType, 3> random_kernel(int eta) {
    const long np = n * n, nk = n * n;
    const double tpi = 2.0 * std::numbers::pi;
    std::normal_distribution<double> dist;
    nda::array<ComplexType, 2> u(nk, np), v(nk, np);
    for (auto& a : u) a = ComplexType(dist(gen), dist(gen));
    for (auto& a : v) a = ComplexType(dist(gen), dist(gen));
    auto cell = [&](long a, long b) { return (((a % n) + n) % n) * n + (((b % n) + n) % n); };
    auto psi = [&](nda::array<ComplexType, 2> const& f, long k, std::array<long, 2> x) {
      const double phase = tpi * (thc.mf->kpts(k, 0) * double(x[0]) + thc.mf->kpts(k, 1) * double(x[1])) / double(n);
      return std::exp(ComplexType(0.0, phase)) * f(k, cell(x[0], x[1]));
    };
    auto B0 = [&](std::array<long, 2> x, std::array<long, 2> y) {
      ComplexType s = 0.0;
      for (long k = 0; k < nk; ++k) s += psi(u, kpq(k), x) * std::conj(psi(v, k, y));
      return s;
    };
    nda::array<ComplexType, 3> B(nk, np, np);
    for (long P = 0; P < np; ++P)
      for (long Q_ = 0; Q_ < np; ++Q_)
        for (long R = 0; R < nk; ++R) {
          const std::array<long, 2> x{P / n, P % n}, y{Q_ / n + n * (R / n), Q_ % n + n * (R % n)};
          B(R, P, Q_) = B0(x, y) + double(eta) * B0(y, x);
        }
    return B;
  }

  // (g B)(x, y) = B(g⁻¹x, g⁻¹y): the image of the kernel under operation g, on real-space points only
  nda::array<ComplexType, 3> rotated(nda::array<ComplexType, 3> const& B, long g) const {
    const long np = n * n;
    nda::array<ComplexType, 3> out(B.shape());
    auto const& Rinv = ops[g].Rinv;
    auto image = [&](long x0, long x1) {
      return std::array<long, 2>{std::lround(Rinv(0, 0) * x0 + Rinv(0, 1) * x1), std::lround(Rinv(1, 0) * x0 + Rinv(1, 1) * x1)};
    };
    auto mod = [&](long a) { return ((a % n) + n) % n; };
    for (long P = 0; P < np; ++P)
      for (long Q = 0; Q < np; ++Q)
        for (long R = 0; R < np; ++R) {
          const auto x = image(P / n, P % n), y = image(Q / n + n * (R / n), Q % n + n * (R % n));
          // translate the pair so that x is in the unit cell; y is periodic in the n x n supercell, y = y0 + n R
          const ComplexType phase = phase_Q(x[0] - mod(x[0]), x[1] - mod(x[1]));
          auto periodic = [&](long a) { return ((a % (n * n)) + n * n) % (n * n); };
          const long z0 = periodic(y[0] - (x[0] - mod(x[0]))), z1 = periodic(y[1] - (x[1] - mod(x[1])));
          out(R, P, Q) = phase * B((z0 / n) * n + z1 / n, mod(x[0]) * n + mod(x[1]), (z0 % n) * n + z1 % n);
        }
    return out;
  }

  // Band matrices V(k) = X(k+Q)† V_PQ(k) X(k) with V(k) = Σ_R e^{ik·R} V(x, y0 + n R)
  nda::array<ComplexType, 3> bands(nda::array<ComplexType, 3> const& B) const {
    const long np = n * n;
    const double tpi = 2.0 * std::numbers::pi;
    nda::array<ComplexType, 3> M(np, np, np);
    nda::array<ComplexType, 2> A(np, np), tmp(np, np);
    for (long k = 0; k < np; ++k) {
      A() = ComplexType(0.0);
      for (long R = 0; R < np; ++R) {
        const double phase = tpi * (thc.mf->kpts(k, 0) * double(R / n) + thc.mf->kpts(k, 1) * double(R % n));
        A += std::exp(ComplexType(0.0, phase)) * B(R, nda::ellipsis{});
      }
      nda::blas::gemm(ComplexType(1), A, thc.orb(k, nda::ellipsis{}), ComplexType(0), tmp);
      nda::blas::gemm(ComplexType(1), nda::dagger(thc.orb(kpq(k), nda::ellipsis{})), tmp, ComplexType(0), M(k, nda::ellipsis{}));
    }
    return M;
  }

  // Sources V_m = g_m B for the operations g_m in `members` (a subgroup): S V_m = V_{S∘g_m}, the regular representation
  nda::array<ComplexType, 5> orbit_sources(std::vector<long> const& members, int eta) {
    const auto B = random_kernel(eta);
    nda::array<ComplexType, 5> V(long(members.size()), 1, n * n, n * n, n * n);
    for (long m = 0; m < long(members.size()); ++m)
      V(m, 0, nda::ellipsis{}) = bands(rotated(B, members[m]));
    return V;
  }

  std::unique_ptr<response_stars> stars(std::vector<utils::symm_op> const& group) {
    return std::make_unique<response_stars>(thc.context->comm, thc, group, Q);
  }

  // index of S_a∘S_b (R_ab = R_a R_b)
  long product(long a, long b) const {
    for (long c = 0; c < long(ops.size()); ++c) {
      double miss = 0;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          double v = 0;
          for (int l = 0; l < 3; ++l) v += ops[a].R(i, l) * ops[b].R(l, j);
          miss += std::abs(v - ops[c].R(i, j));
        }
      if (miss < 1e-8) return c;
    }
    return -1;
  }
};

// Σ_k tr[A(k)† B(k)]
ComplexType inner(auto const& A, auto const& B) {
  ComplexType s = 0.0;
  for (long k = 0; k < A.extent(0); ++k)
    for (long i = 0; i < A.extent(1); ++i)
      for (long j = 0; j < A.extent(2); ++j) s += std::conj(A(k, i, j)) * B(k, i, j);
  return s;
}

}  // namespace

// Compare the overlaps <V_m|e V_n> from the frame tensor over the star representatives (source_overlaps) with the ones
// known from the construction: the sources are the orbit V_m = g_m B of a random kernel, so S V_m = V_{S∘g_m} and
// Θ V = eta V. C4v and C3 (C3 has no inversion: k -> -k is reached by the transpose members only), eta = ±1; n_fixed
// against a count on the mesh; find_lr_partners must find eta, all operations and the irreps of the regular representation.
TEST_CASE("lr_partners_source_overlaps", "[lr_partners]") {
  struct group_case { std::vector<utils::symm_op> ops; long n, n_irrep; };
  double worst = 0;
  for (auto const& g : {group_case{c4v_symm_list(), 4, 5}, group_case{c3_symm_list(), 3, 3}})
    for (int eta : {1, -1}) {
      source_case c(g.ops, g.n);
      auto& mpi = *c.thc.context;
      const long n_g = g.ops.size(), nk = g.n * g.n;
      std::vector<long> members(n_g);
      std::iota(members.begin(), members.end(), 0L);
      const auto V = c.orbit_sources(members, eta);
      auto stars = c.stars(g.ops);
      const auto overlaps = source_overlaps(mpi, *stars, V);
      nda::array<ComplexType, 2> O(n_g, n_g);
      for (long m = 0; m < n_g; ++m)
        for (long n = 0; n < n_g; ++n) O(m, n) = inner(V(m, 0, nda::ellipsis{}), V(n, 0, nda::ellipsis{}));
      double num = 0, den = 0;
      for (long e = 0; e <= n_g; ++e)
        for (long m = 0; m < n_g; ++m)
          for (long n = 0; n < n_g; ++n) {
            const ComplexType ref = (e < n_g) ? O(m, c.product(e, n)) : double(eta) * O(m, n);
            num += std::norm(overlaps.M(e, m, n) - ref);
            den += std::norm(ref);
          }
      worst = std::max(worst, std::sqrt(num / den));
      for (long e = 0; e < n_g; ++e) {
        long count = 0;
        for (long k = 0; k < nk; ++k) {
          double y[3]{};
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) y[a] += c.thc.mf->kpts(k, b) * g.ops[e].Rinv(b, a);
          for (double sign : {1.0, -1.0}) {
            bool fixed = true;
            for (int a = 0; a < 3; ++a) {
              const double d = sign * y[a] - c.thc.mf->kpts(k, a);
              fixed = fixed && std::abs(d - std::round(d)) < 1e-8;
            }
            count += fixed;
          }
        }
        REQUIRE(overlaps.n_fixed[e] == count);
      }
      const auto set = find_lr_partners(mpi, std::move(stars), V);
      REQUIRE(set.eta == eta);
      REQUIRE(set.max_defect < 1e-6);
      REQUIRE(long(set.irreps.size()) == g.n_irrep);
      long dim = 0;
      for (auto const& p : set.irreps) dim += p.dim * p.partner.extent(0);
      REQUIRE(dim == n_g);
    }
  app_log(1, "lr_partners_source_overlaps: worst {:.3e}", worst);
  REQUIRE(worst < 1e-12);
}

// Compare the hessian H_mn = Σ_k tr[V_m† W V_n W] (W a random invariant Hermitian operator, so H is G-invariant) summed
// over every k and mode with rebuild_form of the values between the first partners, each computed on the star slots of its
// subgroup from partner_source; and partner_source with Σ_n partner(α, n) V_n at the representatives (the sources are
// exactly covariant, so the averages must keep them). C4v (2D irrep with two copies), C3 (complex characters) and the
// sources of the subgroup {E, C2, σ, σ'} of C4v only, where find_lr_partners must drop the other operations.
TEST_CASE("lr_partners_rebuild_form", "[lr_partners]") {
  struct group_case { std::vector<utils::symm_op> ops; long n; std::vector<long> members; };
  std::vector<long> c4v_all(8), c3_all{0, 1, 2};
  std::iota(c4v_all.begin(), c4v_all.end(), 0L);
  double worst_source = 0, worst_form = 0;
  for (auto const& g : {group_case{c4v_symm_list(), 4, c4v_all}, group_case{c3_symm_list(), 3, c3_all},
                        group_case{c4v_symm_list(), 4, {0, 2, 4, 6}}}) {
    source_case c(g.ops, g.n);
    auto& mpi = *c.thc.context;
    const long n_g = g.ops.size(), nk = g.n * g.n, nb = nk, n_mode = g.members.size();
    const auto V = c.orbit_sources(g.members, 1);
    // W: real symmetric, invariant kernel
    auto B = c.random_kernel(1);
    for (auto& b : B) b = ComplexType(b.real(), 0.0);
    nda::array<ComplexType, 3> B_sum = nda::array<ComplexType, 3>::zeros(B.shape());
    for (long e = 0; e < n_g; ++e) B_sum += c.rotated(B, e);
    const auto W = c.bands(B_sum);
    auto response = [&](auto const& v, long k) {
      nda::array<ComplexType, 2> tmp(nb, nb), out(nb, nb);
      nda::blas::gemm(ComplexType(1), W(k, nda::ellipsis{}), v, ComplexType(0), tmp);
      nda::blas::gemm(ComplexType(1), tmp, W(k, nda::ellipsis{}), ComplexType(0), out);
      return out;
    };

    const auto set = find_lr_partners(mpi, c.stars(g.ops), V);
    REQUIRE(set.eta == 1);
    const auto n_fixed = source_overlaps(mpi, *c.stars(g.ops), V).n_fixed;
    std::vector<nda::array<ComplexType, 2>> blocks;
    for (long r = 0; r < long(set.irreps.size()); ++r) {
      auto const& p = set.irreps[r];
      for (long h : p.subgroup) REQUIRE(std::find(g.members.begin(), g.members.end(), h) != g.members.end());
      auto H_stars = c.stars(set.subgroup_operations(r));
      const long nr = H_stars->k.representatives.size(), n_copy = p.partner.extent(0);
      // the representatives of H, the number the finder minimizes: (1/(2|H|)) Σ_{S in H} n_fixed(S)
      long fixed = 0;
      for (long h : p.subgroup) fixed += n_fixed[h];
      REQUIRE(fixed == 2 * long(p.subgroup.size()) * nr);
      std::vector<nda::array<ComplexType, 3>> phi, X;
      for (long a = 0; a < n_copy; ++a) {
        auto slots = math::shm::make_shared_array<nda::array_view<ComplexType, 4>>(mpi, {1, nr, nb, nb});
        partner_source(mpi, set, r, a, *H_stars, V, slots);
        phi.emplace_back(slots.local()(0, nda::ellipsis{}));
        X.emplace_back(nr, nb, nb);
        double num = 0, den = 0;
        for (long s = 0; s < nr; ++s) {
          const long k = H_stars->k.representatives[s];
          nda::array<ComplexType, 2> ref = nda::array<ComplexType, 2>::zeros({nb, nb});
          for (long m = 0; m < n_mode; ++m) ref += p.partner(a, m) * V(m, 0, k, nda::ellipsis{});
          nda::array<ComplexType, 2> miss = phi[a](s, nda::ellipsis{}) - ref;
          num += std::pow(nda::frobenius_norm(miss), 2);
          den += std::pow(nda::frobenius_norm(ref), 2);
          X[a](s, nda::ellipsis{}) = response(phi[a](s, nda::ellipsis{}), k);
        }
        worst_source = std::max(worst_source, std::sqrt(num / den));
      }
      nda::array<ComplexType, 2> h = nda::array<ComplexType, 2>::zeros({n_copy, n_copy});
      for (long a = 0; a < n_copy; ++a)
        for (long b = 0; b < n_copy; ++b)
          for (long s = 0; s < nr; ++s) {
            const double size = H_stars->k.star_size[H_stars->k.representatives[s]];
            for (long i = 0; i < nb; ++i)
              for (long j = 0; j < nb; ++j) h(a, b) += size * std::conj(phi[a](s, i, j)) * X[b](s, i, j);
          }
      blocks.push_back(h);
    }
    const auto H = rebuild_form(set, blocks);
    double num = 0, den = 0;
    for (long m = 0; m < n_mode; ++m)
      for (long n = 0; n < n_mode; ++n) {
        ComplexType ref = 0.0;
        for (long k = 0; k < nk; ++k) {
          const auto Xn = response(V(n, 0, k, nda::ellipsis{}), k);
          for (long i = 0; i < nb; ++i)
            for (long j = 0; j < nb; ++j) ref += std::conj(V(m, 0, k, i, j)) * Xn(i, j);
        }
        num += std::norm(H(m, n) - ref);
        den += std::norm(ref);
      }
    worst_form = std::max(worst_form, std::sqrt(num / den));
  }
  app_log(1, "lr_partners_rebuild_form: worst partner source {:.3e}, form {:.3e}", worst_source, worst_form);
  REQUIRE(worst_source < 1e-12);
  REQUIRE(worst_form < 1e-12);
}

// Compare the response of every user mode from add_partner_response on the slots of H with the rotation of the full-BZ
// arrays followed by the trim, A_m(k') = Σ_αi C(α,i,m) (T_i A_α)(k') cut to nbs x nbs. The partner responses A_α are the
// bands of random kernels averaged over H with the characters (h B = χ(h) B), so T_i A_α is the image of the kernel under
// T_i on the lattice and no sewing enters the reference. The sewing matrices of the mock are random unitaries that mix all
// bands, so nbs is inside a mixed block at every k. C4v with H = C4, χ = i^h (complex, d = 2), C3 with H = {E} and H = C3
// (complex χ; the mesh has no inversion, so both sewings use transpose members), η = ±1, two copies, one C(α,i,m) = 0.
// At Q = 0 and at Q != 0, where the legs k+Q and k have different sewing matrices: C4v at (1/2,1/2) (H = C4), its subgroup
// {E, C2, σ, σ'} at (1/2,0) with H = C2, χ = (-1)^h, and C3 at K = (1/3,1/3). Exchanging the two legs of the transpose
// members in make_partner_rotation gives errors of order 1.
TEST_CASE("lr_partners_add_partner_response", "[lr_partners]") {
  struct group_case {
    std::vector<utils::symm_op> ops;
    long n;
    std::vector<long> H, coset;
    long chi_power;  // chi(h) = root^(chi_power h), root = i for |H| = 4, -1 for |H| = 2, e^{2πi/3} for |H| = 3
    std::array<double, 3> Q = {0., 0., 0.};
  };
  const auto c4v = c4v_symm_list();
  const std::vector<utils::symm_op> c2v{c4v[0], c4v[2], c4v[5], c4v[7]};  // with the two axis mirrors
  const ComplexType I(0.0, 1.0), w3 = std::exp(ComplexType(0.0, 2.0 * std::numbers::pi / 3.0));
  double worst = 0, worst_law = 0;
  for (auto const& g : {group_case{c4v, 4, {0, 1, 2, 3}, {0, 4}, 1}, group_case{c3_symm_list(), 3, {0}, {0, 1, 2}, 0},
                        group_case{c3_symm_list(), 3, {0, 1, 2}, {0}, 1},
                        group_case{c4v, 4, {0, 1, 2, 3}, {0, 4}, 1, {0.5, 0.5, 0.}},
                        group_case{c2v, 4, {0, 1}, {0, 2}, 1, {0.5, 0., 0.}},
                        group_case{c3_symm_list(), 3, {0}, {0, 1, 2}, 0, {1. / 3, 1. / 3, 0.}},
                        group_case{c3_symm_list(), 3, {0, 1, 2}, {0}, 1, {1. / 3, 1. / 3, 0.}}})
    for (int eta : {1, -1}) {
      source_case c(g.ops, g.n, g.Q);
      REQUIRE(mesh_operations(c.thc.mf->kpts, g.ops, g.Q).size() == g.ops.size());
      auto& mpi = *c.thc.context;
      const long nk = g.n * g.n, nb = nk, d = g.coset.size(), nh = g.H.size(), n_copy = 2, n_mode = 2, nl = 2;
      mf::irrep_partners_t irrep;
      irrep.dim = d;
      irrep.subgroup = g.H;
      irrep.coset = g.coset;
      const ComplexType root = nh == 4 ? I : (nh == 2 ? ComplexType(-1.0) : w3);
      for (long h = 0; h < nh; ++h) irrep.chi.push_back(g.chi_power ? std::pow(root, double(h)) : 1.0);
      std::normal_distribution<double> dist;
      irrep.C = nda::array<ComplexType, 3>(n_copy, d, n_mode);
      for (auto& x : irrep.C) x = ComplexType(dist(c.gen), dist(c.gen));
      irrep.C(1, d - 1, 0) = 0.0;
      lr_partner_set set;
      set.group = c.stars(g.ops);
      set.irreps = {irrep};
      set.eta = eta;
      auto H_stars = c.stars(set.subgroup_operations(0));
      const long nr = H_stars->k.representatives.size();

      // B(α, l): kernels with h B = χ(h) B
      std::vector<nda::array<ComplexType, 3>> B;
      for (long a = 0; a < n_copy * nl; ++a) {
        const auto B0 = c.random_kernel(eta);
        nda::array<ComplexType, 3> sum = nda::array<ComplexType, 3>::zeros(B0.shape());
        for (long h = 0; h < nh; ++h) sum += std::conj(irrep.chi[h]) * c.rotated(B0, g.H[h]);
        B.push_back(sum);
      }
      auto rot = make_partner_rotation(set, 0, *H_stars, mpi.node_comm);
      std::vector<nda::array<ComplexType, 4>> slots;
      for (long a = 0; a < n_copy; ++a) {
        slots.emplace_back(nl, nr, nb, nb);
        for (long l = 0; l < nl; ++l) {
          nda::array<ComplexType, 4> full(1, nk, nb, nb);
          full(0, nda::ellipsis{}) = c.bands(B[a * nl + l]);
          worst_law = std::max(worst_law, H_stars->defect(mpi.comm, full, set.character(0)));
          for (long s = 0; s < nr; ++s) slots[a](l, s, nda::ellipsis{}) = full(0, H_stars->k.representatives[s], nda::ellipsis{});
        }
      }
      for (long nbs : {nb / 2 + 1, nb})
        for (long m = 0; m < n_mode; ++m) {
          auto sOut = math::shm::make_shared_array<nda::array_view<ComplexType, 4>>(mpi, {nl, nk, nbs, nbs});
          for (long a = 0; a < n_copy; ++a)
            add_partner_response(rot, irrep, a, m, mpi.node_comm, slots[a], sOut.local());
          sOut.node_sync();
          auto kept = nda::range(0, nbs);
          double num = 0, den = 0;
          for (long l = 0; l < nl; ++l) {
            nda::array<ComplexType, 3> ref = nda::array<ComplexType, 3>::zeros({nk, nb, nb});
            for (long a = 0; a < n_copy; ++a)
              for (long i = 0; i < d; ++i) ref += irrep.C(a, i, m) * c.bands(c.rotated(B[a * nl + l], g.coset[i]));
            for (long k = 0; k < nk; ++k) {
              nda::array<ComplexType, 2> miss = sOut.local()(l, k, nda::ellipsis{}) - ref(k, kept, kept);
              num += std::pow(nda::frobenius_norm(miss), 2);
              den += std::pow(nda::frobenius_norm(nda::make_regular(ref(k, kept, kept))), 2);
            }
          }
          worst = std::max(worst, std::sqrt(num / den));
        }
    }
  app_log(1, "lr_partners_add_partner_response: worst {:.3e}, law of the slots {:.3e}", worst, worst_law);
  REQUIRE(worst_law < 1e-12);
  REQUIRE(worst < 1e-12);
}

}  // namespace bdft_tests
