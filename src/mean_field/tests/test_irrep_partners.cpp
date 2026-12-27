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

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <tuple>

#include "catch2/catch.hpp"
#include "mean_field/symmetry/irrep_partners.hpp"

namespace bdft_tests {

namespace {

using matrix_t = nda::matrix<ComplexType>;
using real_t = nda::matrix<double>;
auto const all = nda::range::all;

// All 48 signed permutation matrices (O_h).
std::vector<real_t> cubic_operations() {
  std::vector<real_t> ops;
  std::array<int, 3> p = {0, 1, 2};
  do {
    for (int signs = 0; signs < 8; ++signs) {
      real_t R(3, 3);
      R() = 0.0;
      for (int i = 0; i < 3; ++i) R(i, p[i]) = (signs >> i) & 1 ? -1.0 : 1.0;
      ops.push_back(R);
    }
  } while (std::next_permutation(p.begin(), p.end()));
  return ops;
}

// The 24 operations of D_6h.
std::vector<real_t> hexagonal_operations() {
  const double c = 0.5, s = std::sqrt(3.0) / 2.0;
  real_t C6 = {{c, -s, 0.0}, {s, c, 0.0}, {0.0, 0.0, 1.0}};
  real_t rotation = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
  std::vector<real_t> ops;
  for (int n = 0; n < 6; ++n) {
    for (double m : {1.0, -1.0})
      for (double z : {1.0, -1.0}) {
        real_t mirror = {{1.0, 0.0, 0.0}, {0.0, m, 0.0}, {0.0, 0.0, z}};
        ops.push_back(real_t(rotation * mirror));
      }
    rotation = real_t(C6 * rotation);
  }
  return ops;
}

// product(a, b) = index of ops[a] ops[b]
nda::array<long, 2> product_table(std::vector<real_t> const& ops) {
  const long n = ops.size();
  nda::array<long, 2> table(n, n);
  for (long a = 0; a < n; ++a)
    for (long b = 0; b < n; ++b) {
      real_t ab = ops[a] * ops[b];
      table(a, b) = -1;
      for (long c = 0; c < n; ++c)
        if (nda::frobenius_norm(real_t(ab - ops[c])) < 1e-8) table(a, b) = c;
      REQUIRE(table(a, b) >= 0);
    }
  return table;
}

// Per operation: number of points k of the Gamma-centred mesh with R k = k plus the number with -R k = k; latt has the
// lattice vectors as rows.
std::vector<long> mesh_fixed_points(std::vector<real_t> const& ops, std::array<long, 3> const& mesh, real_t const& latt) {
  const long nk = mesh[0] * mesh[1] * mesh[2];
  real_t recv = latt;
  nda::inverse3_in_place(recv);  // k_cart = recv f, f crystal coordinates; f = latt k_cart
  std::vector<long> n_fixed;
  for (auto const& R : ops) {
    real_t M = latt * real_t(R * recv);
    long fixed = 0;
    for (long k = 0; k < nk; ++k) {
      const std::array<long, 3> n = {k / (mesh[1] * mesh[2]), (k / mesh[2]) % mesh[1], k % mesh[2]};
      for (double sign : {1.0, -1.0}) {
        long image = 0;
        for (int i = 0; i < 3; ++i) {
          double f = 0.0;
          for (int j = 0; j < 3; ++j) f += M(i, j) * double(n[j]) / double(mesh[j]);
          const double x = sign * f * double(mesh[i]);
          REQUIRE(std::abs(x - std::round(x)) < 1e-8);
          image = image * mesh[i] + ((std::lround(x) % mesh[i]) + mesh[i]) % mesh[i];
        }
        fixed += (image == k);
      }
    }
    n_fixed.push_back(fixed);
  }
  return n_fixed;
}

// detail::characters(H) are |H / [H, H]| different homomorphisms of H, i.e. all its one-dimensional characters.
void check_characters(nda::array<long, 2> const& product, std::vector<long> const& H) {
  const long e = mf::detail::identity_element(product);
  std::vector<long> inverse(product.extent(0));
  for (long a : H)
    for (long b : H)
      if (product(a, b) == e) inverse[a] = b;
  std::set<long> commutators;
  for (long a : H)
    for (long b : H) commutators.insert(product(product(a, b), product(inverse[a], inverse[b])));
  const auto all_chi = mf::detail::characters(product, H);
  REQUIRE(all_chi.size() * mf::detail::generated_subgroup(product, commutators).size() == H.size());
  for (size_t x = 0; x < all_chi.size(); ++x) {
    std::map<long, ComplexType> chi;
    for (size_t h = 0; h < H.size(); ++h) chi[H[h]] = all_chi[x][h];
    for (long a : H)
      for (long b : H) REQUIRE(std::abs(chi[product(a, b)] - chi[a] * chi[b]) < 1e-12);
    for (size_t y = 0; y < x; ++y) {
      double miss = 0.0;
      for (size_t h = 0; h < H.size(); ++h) miss = std::max(miss, std::abs(all_chi[x][h] - all_chi[y][h]));
      REQUIRE(miss > 0.5);
    }
  }
}

matrix_t random_matrix(std::mt19937& gen, long n, long m) {
  std::normal_distribution<double> normal;
  matrix_t A(n, m);
  for (long i = 0; i < n; ++i)
    for (long j = 0; j < m; ++j) {
      const double re = normal(gen), im = normal(gen);
      A(i, j) = ComplexType(re, im);
    }
  return A;
}

// User modes V (columns, in a space with the unitary representation D0) and the finder's input <V_m|D0(S) V_n>.
struct modes_t {
  matrix_t V;
  nda::array<ComplexType, 3> S;
};
modes_t make_modes(std::vector<matrix_t> const& D0, matrix_t const& V) {
  modes_t modes{V, nda::array<ComplexType, 3>(long(D0.size()), V.extent(1), V.extent(1))};
  for (long g = 0; g < long(D0.size()); ++g) {
    matrix_t DV = D0[g] * V;
    modes.S(g, all, all) = matrix_t(nda::dagger(V) * DV);
  }
  return modes;
}

// mode and row are per user mode (column of V, row of the hessian), relative to that mode, whatever its norm
struct errors_t {
  double orthonormal = 0, span = 0, character = 0, hessian = 0, response = 0, mode = 0, row = 0;
};

/*
 * Compare the finder's output with the representation D0 it was built from, in the space of D0:
 *   the partners D0(T_i) V partner_a are orthonormal and obey D0(h) phi = chi(h) phi; V = sum C phi;
 *   the hessian V^+ X V and the response X V of an invariant operator X are rebuilt from the first partners alone.
 */
void check_partners(std::vector<mf::irrep_partners_t> const& irreps, std::vector<matrix_t> const& D0, matrix_t const& V,
                    std::mt19937& gen, errors_t& worst) {
  const long dim = V.extent(0), n_mode = V.extent(1), n_op = D0.size();
  matrix_t R = random_matrix(gen, dim, dim), X(dim, dim);
  X() = 0.0;
  for (auto const& D : D0) {
    matrix_t DR = D * R;
    X += DR * nda::dagger(D) / ComplexType(double(n_op));
  }
  matrix_t H = nda::dagger(V) * matrix_t(X * V), XV = X * V;
  matrix_t H_rebuilt(n_mode, n_mode), response(dim, n_mode), V_rebuilt(dim, n_mode), basis(dim, 0);
  H_rebuilt() = 0.0;
  response() = 0.0;
  V_rebuilt() = 0.0;
  for (auto const& p : irreps) {
    const long n_copy = p.partner.extent(0);
    matrix_t first = V * matrix_t(nda::transpose(matrix_t(p.partner)));
    for (long h = 0; h < long(p.subgroup.size()); ++h) {
      matrix_t miss = D0[p.subgroup[h]] * first - p.chi[h] * first;
      worst.character = std::max(worst.character, nda::frobenius_norm(miss));
    }
    matrix_t h_ab = nda::dagger(first) * matrix_t(X * first);
    for (long i = 0; i < p.dim; ++i) {
      matrix_t phi = D0[p.coset[i]] * first;
      matrix_t C = p.C(all, i, all);
      V_rebuilt += phi * C;
      H_rebuilt += nda::dagger(C) * matrix_t(h_ab * C);
      response += matrix_t(D0[p.coset[i]] * matrix_t(X * first)) * C;
      matrix_t wider(dim, basis.extent(1) + n_copy);
      wider(all, nda::range(0, basis.extent(1))) = basis;
      wider(all, nda::range(basis.extent(1), wider.extent(1))) = phi;
      basis = wider;
    }
  }
  matrix_t gram = nda::dagger(basis) * basis;
  for (long i = 0; i < gram.extent(0); ++i) gram(i, i) -= 1.0;
  worst.orthonormal = std::max(worst.orthonormal, nda::frobenius_norm(gram));
  worst.span = std::max(worst.span, nda::frobenius_norm(matrix_t(V_rebuilt - V)) / nda::frobenius_norm(V));
  worst.hessian = std::max(worst.hessian, nda::frobenius_norm(matrix_t(H_rebuilt - H)) / nda::frobenius_norm(H));
  worst.response = std::max(worst.response, nda::frobenius_norm(matrix_t(response - XV)) / nda::frobenius_norm(XV));
  for (long m = 0; m < n_mode; ++m) {
    const double size = nda::norm(V(all, m));
    if (size < 1e-12 * nda::frobenius_norm(V)) continue;  // a vanishing mode
    worst.mode = std::max(worst.mode, nda::norm(nda::array<ComplexType, 1>(V_rebuilt(all, m) - V(all, m))) / size);
    worst.row = std::max(worst.row, nda::norm(nda::array<ComplexType, 1>(H_rebuilt(m, all) - H(m, all))) /
                                        nda::norm(nda::array<ComplexType, 1>(H(m, all))));
  }
}

/*
 * Compare each (H, chi, T) with all subgroups of the right order and all their characters: (H, chi) induces the character
 * of its partners, H has the fewest k representatives (Burnside) among all pairs that induce it, and chi is real if one of
 * the cheapest pairs has a real character.
 */
void check_selection(std::vector<mf::irrep_partners_t> const& irreps, nda::array<long, 2> const& product,
                     std::vector<long> const& n_fixed, std::vector<matrix_t> const& D0, matrix_t const& V) {
  auto real = [](auto const& chi) {
    return std::all_of(chi.begin(), chi.end(), [](ComplexType c) { return std::abs(c.imag()) < 1e-8; });
  };
  auto n_rep = [&](std::vector<long> const& H) {
    long fixed = 0;
    for (long h : H) fixed += n_fixed[h];
    REQUIRE(fixed % (2 * long(H.size())) == 0);
    return fixed / (2 * long(H.size()));
  };
  for (auto const& p : irreps) {
    const auto character = mf::detail::induced_character(product, p.subgroup, p.chi);
    matrix_t first = V * matrix_t(nda::transpose(matrix_t(p.partner)));
    for (size_t g = 0; g < D0.size(); ++g) {
      ComplexType trace = 0.0;
      for (long i = 0; i < p.dim; ++i) {
        matrix_t phi = D0[p.coset[i]] * matrix_t(first(all, nda::range(0, 1)));
        trace += matrix_t(nda::dagger(phi) * matrix_t(D0[g] * phi))(0, 0);
      }
      REQUIRE(std::abs(trace - character[g]) < 1e-8);
    }
    long cheapest = -1;
    bool cheapest_real = false;
    for (auto const& H : mf::detail::subgroups(product)) {
      if (H.size() != p.subgroup.size()) continue;
      const long cost = n_rep(H);
      for (auto const& chi : mf::detail::characters(product, H)) {
        const auto other = mf::detail::induced_character(product, H, chi);
        double miss = 0.0;
        for (size_t g = 0; g < D0.size(); ++g) miss = std::max(miss, std::abs(other[g] - character[g]));
        if (miss > 1e-6) continue;
        if (cheapest < 0 || cost < cheapest) {
          cheapest = cost;
          cheapest_real = real(chi);
        } else if (cost == cheapest)
          cheapest_real = cheapest_real || real(chi);
      }
    }
    REQUIRE(n_rep(p.subgroup) == cheapest);
    REQUIRE(real(p.chi) == cheapest_real);
  }
}

// The same irreps (dimension, copies, H, chi, T) and nearby partners; returns the largest relative partner difference.
double compare_partners(std::vector<mf::irrep_partners_t> const& a, std::vector<mf::irrep_partners_t> const& b) {
  REQUIRE(a.size() == b.size());
  double worst = 0.0;
  for (size_t r = 0; r < a.size(); ++r) {
    REQUIRE(a[r].dim == b[r].dim);
    REQUIRE(a[r].partner.extent(0) == b[r].partner.extent(0));
    REQUIRE(a[r].subgroup == b[r].subgroup);
    REQUIRE(a[r].coset == b[r].coset);
    for (size_t h = 0; h < a[r].chi.size(); ++h) REQUIRE(std::abs(a[r].chi[h] - b[r].chi[h]) < 1e-12);
    worst = std::max(worst, nda::frobenius_norm(matrix_t(a[r].partner - b[r].partner)) /
                                nda::frobenius_norm(matrix_t(a[r].partner)));
  }
  return worst;
}

// The finder with the residual limit of the source covariance, for exactly covariant modes: all operations are in use.
std::vector<mf::irrep_partners_t> find_partners(nda::array<ComplexType, 3> const& S, nda::array<long, 2> const& product,
                                                std::vector<long> const& n_fixed, double limit = 1e-4) {
  auto result = mf::find_irrep_partners(S, product, n_fixed, limit);
  REQUIRE(long(result.operations.size()) == S.extent(0));
  return result.irreps;
}

// The vector representation on n_copy sets of x, y, z.
std::vector<matrix_t> vector_representation(std::vector<real_t> const& ops, long n_copy) {
  std::vector<matrix_t> D0;
  for (auto const& R : ops) {
    matrix_t D(3 * n_copy, 3 * n_copy);
    D() = 0.0;
    for (long c = 0; c < n_copy; ++c)
      for (long i = 0; i < 3; ++i)
        for (long j = 0; j < 3; ++j) D(3 * c + i, 3 * c + j) = R(i, j);
    D0.push_back(D);
  }
  return D0;
}

// T_d: the operations of O_h that keep the tetrahedron, det R = product of the signs of the permutation matrix
std::vector<real_t> tetrahedral_operations() {
  std::vector<real_t> td;
  for (auto const& R : cubic_operations()) {
    double sign = 1.0;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        if (R(i, j) != 0.0) sign *= R(i, j);
    if (sign > 0) td.push_back(R);
  }
  return td;
}

// D_g = the permutation of G on itself (the regular representation) plus two vector representations
std::vector<matrix_t> mixed_representation(std::vector<real_t> const& ops, nda::array<long, 2> const& product) {
  const long n_op = ops.size(), dim = 6 + n_op;
  std::vector<matrix_t> D0;
  for (long g = 0; g < n_op; ++g) {
    matrix_t D(dim, dim);
    D() = 0.0;
    for (long i = 0; i < 3; ++i)
      for (long j = 0; j < 3; ++j) D(i, j) = D(3 + i, 3 + j) = ops[g](i, j);
    for (long y = 0; y < n_op; ++y) D(6 + product(g, y), 6 + y) = 1.0;
    D0.push_back(D);
  }
  return D0;
}

}  // namespace

// All 32 point groups (subgroups of O_h and D_6h, one per class; 98 and 54 subgroups). User modes: random combinations,
// more than the span, of two vector representations and the regular one. The finder's partners are compared with these
// representations (check_partners) and its (H, chi) with all pairs of the right order (check_selection), for the cubic
// groups also on a 2^3 mesh, where real and complex chi tie in the number of k representatives. Then D(S) with noise of
// size 1e-6 and 5e-5 (the source covariance limit is 1e-4) gives the same irreps, H, chi and T, and partners within
// 100 x noise; the residual limit is raised there, as random noise in D(S) is not the leak of a non-covariant source.
// The limits without noise (1e-10, 1e-11) are round-off.
TEST_CASE("irrep_partners_point_groups", "[irrep_partners]") {
  std::mt19937 gen(11);
  std::set<std::vector<std::pair<long, long>>> seen;
  long n_irrep = 0, n_multi = 0, n_complex = 0;
  errors_t worst;
  std::map<double, double> noisy_partner = {{1e-6, 0.0}, {5e-5, 0.0}};

  struct family_t {
    std::vector<real_t> ops;
    std::array<long, 3> mesh;
    real_t latt;
  };
  const family_t cubic{cubic_operations(), {4, 4, 4}, {{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}};
  const family_t hexagonal{hexagonal_operations(), {3, 3, 2}, {{1., 0., 0.}, {-.5, std::sqrt(3.) / 2, 0.}, {0., 0., 1.6}}};
  REQUIRE(mf::detail::subgroups(product_table(cubic.ops)).size() == 98);
  REQUIRE(mf::detail::subgroups(product_table(hexagonal.ops)).size() == 54);
  for (auto const& family : {cubic, hexagonal}) {
    for (auto const& group : mf::detail::subgroups(product_table(family.ops))) {
      // one group of every (trace, determinant) content
      std::vector<std::pair<long, long>> key;
      std::vector<real_t> ops;
      for (long g : group) {
        real_t const& R = family.ops[g];
        ops.push_back(R);
        const double det = R(0, 0) * (R(1, 1) * R(2, 2) - R(1, 2) * R(2, 1)) - R(0, 1) * (R(1, 0) * R(2, 2) - R(1, 2) * R(2, 0)) +
                           R(0, 2) * (R(1, 0) * R(2, 1) - R(1, 1) * R(2, 0));
        key.emplace_back(std::lround(nda::trace(R)), std::lround(det));
      }
      std::sort(key.begin(), key.end());
      if (not seen.insert(key).second) continue;

      const long n_op = ops.size(), dim = 6 + n_op;
      const auto product = product_table(ops);
      for (auto const& H : mf::detail::subgroups(product)) check_characters(product, H);
      const auto D0 = mixed_representation(ops, product);
      const auto n_fixed = mesh_fixed_points(ops, family.mesh, family.latt);
      const auto modes = make_modes(D0, random_matrix(gen, dim, dim + 2));
      const auto irreps = find_partners(modes.S, product, n_fixed);

      check_partners(irreps, D0, modes.V, gen, worst);
      check_selection(irreps, product, n_fixed, D0, modes.V);
      if (family.mesh[2] == 4) {
        const auto n_fixed_2 = mesh_fixed_points(ops, {2, 2, 2}, family.latt);
        const auto irreps_2 = find_partners(modes.S, product, n_fixed_2);
        check_partners(irreps_2, D0, modes.V, gen, worst);
        check_selection(irreps_2, product, n_fixed_2, D0, modes.V);
      }
      for (auto const& p : irreps) {
        ++n_irrep;
        n_multi += p.partner.extent(0) > 1;
        n_complex += std::any_of(p.chi.begin(), p.chi.end(), [](ComplexType c) { return std::abs(c.imag()) > 1e-8; });
      }
      // noise in D(S) = U^+ S U, i.e. A^+ noise A in S, A = E^+ V the modes in the basis E
      const matrix_t O(modes.S(mf::detail::identity_element(product), all, all));
      const matrix_t A = nda::dagger(mf::detail::orthonormal_modes(O)) * O;
      for (auto& [noise, partner_error] : noisy_partner) {
        auto S = modes.S;
        for (long g = 0; g < n_op; ++g) {
          if (g == mf::detail::identity_element(product)) continue;  // the overlap of the modes: a Gram matrix, exact
          matrix_t delta = random_matrix(gen, A.extent(0), A.extent(0));
          delta *= ComplexType(noise * std::sqrt(double(A.extent(0))) / nda::frobenius_norm(delta));
          S(g, all, all) += matrix_t(nda::dagger(A) * matrix_t(delta * A));
        }
        partner_error = std::max(partner_error, compare_partners(irreps, find_partners(S, product, n_fixed, 0.1)));
      }
    }
  }
  INFO("groups " << seen.size() << ", irreps " << n_irrep << " (" << n_multi << " with several copies, " << n_complex
                 << " with complex chi); orthonormal " << worst.orthonormal << ", span " << worst.span << ", character "
                 << worst.character << ", hessian " << worst.hessian << ", response " << worst.response
                 << "; partners with noise 1e-6: " << noisy_partner[1e-6] << ", 5e-5: " << noisy_partner[5e-5]);
  REQUIRE(seen.size() == 32);
  REQUIRE(n_irrep == 175);
  REQUIRE(n_multi == 86);
  REQUIRE(worst.orthonormal < 1e-10);
  REQUIRE(worst.span < 1e-11);
  REQUIRE(worst.character < 1e-10);
  REQUIRE(worst.hessian < 1e-11);
  REQUIRE(worst.response < 1e-11);
  for (auto const& [noise, partner_error] : noisy_partner) REQUIRE(partner_error < 100 * noise);
}

// The selection rule on x, y, z. O_h and T_d: the one partner is z itself, with real chi(h) = R_zz(h) on a subgroup of
// order |G|/3 (the field along z of cubic crystals), also with D(S) noise of 1e-6. C4: z, and (x -+ i y) with chi = +-i.
TEST_CASE("irrep_partners_vector", "[irrep_partners]") {
  const auto cubic = cubic_operations();
  const real_t latt = {{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}};
  auto run = [&](std::vector<real_t> const& ops, double noise) {
    // the modes x, y, z: S_gmn = D(S)
    nda::array<ComplexType, 3> S(long(ops.size()), 3, 3);
    std::mt19937 gen(3);
    for (long g = 0; g < long(ops.size()); ++g)
      S(g, all, all) = matrix_t(ops[g]) + ComplexType(noise) * random_matrix(gen, 3, 3);
    return find_partners(S, product_table(ops), mesh_fixed_points(ops, {4, 4, 4}, latt), noise > 0 ? 0.1 : 1e-4);
  };
  const auto td = tetrahedral_operations();
  REQUIRE(td.size() == 24);
  for (auto const& ops : {cubic, td}) {
    for (double noise : {0.0, 1e-6}) {
      const auto irreps = run(ops, noise);
      REQUIRE(irreps.size() == 1);
      auto const& p = irreps[0];
      REQUIRE(p.dim == 3);
      REQUIRE(3 * p.subgroup.size() == ops.size());
      for (size_t h = 0; h < p.subgroup.size(); ++h) REQUIRE(std::abs(p.chi[h] - ops[p.subgroup[h]](2, 2)) < 1e-12);
      REQUIRE(std::abs(p.partner(0, 0)) < 1e-5);
      REQUIRE(std::abs(p.partner(0, 1)) < 1e-5);
      REQUIRE(std::abs(p.partner(0, 2) - 1.0) < 1e-5);
    }
  }
  const real_t C4 = {{0., -1., 0.}, {1., 0., 0.}, {0., 0., 1.}};
  const real_t E = {{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}};
  const auto irreps = run({E, C4, real_t(C4 * C4), real_t(C4 * real_t(C4 * C4))}, 0.0);
  REQUIRE(irreps.size() == 3);
  std::set<long> imaginary;
  for (auto const& p : irreps) {
    REQUIRE(p.dim == 1);
    REQUIRE(p.subgroup.size() == 4);
    const ComplexType chi4 = p.chi[1];
    imaginary.insert(std::lround(chi4.imag()));
    if (std::abs(chi4 - 1.0) < 1e-8) REQUIRE(std::abs(p.partner(0, 2) - 1.0) < 1e-12);
    // (x + a y) with C4 x = y, C4 y = -x has chi = i for a = -i
    else REQUIRE(std::abs(p.partner(0, 1) / p.partner(0, 0) + chi4) < 1e-12);
  }
  REQUIRE(imaginary == std::set<long>{-1, 0, 1});
}

// Two atoms in T_d (two vector representations) with the modes of the second atom scaled by 1e-5, then with each of them
// given twice, then with a zero mode and one at the rounding level (1e-14) added. The span is 6-dimensional in all cases
// and every user mode and hessian row, the small ones too, is rebuilt to round-off relative to itself (check_partners);
// the limit 1e-10 is round-off.
TEST_CASE("irrep_partners_unequal_modes", "[irrep_partners]") {
  const auto ops = tetrahedral_operations();
  const auto product = product_table(ops);
  const auto n_fixed = mesh_fixed_points(ops, {4, 4, 4}, real_t{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}});
  const auto D0 = vector_representation(ops, 2);
  std::mt19937 gen(7);
  errors_t worst;
  for (long n_mode : {6, 9, 11}) {
    matrix_t V(6, n_mode);
    V() = 0.0;
    for (long i = 0; i < 3; ++i) {
      V(i, i) = 1.0;
      V(3 + i, 3 + i) = 1e-5;
      if (n_mode > 6) V(3 + i, 6 + i) = 1e-5;
    }
    if (n_mode > 9) V(0, 10) = 1e-14;  // column 9 is zero
    const auto modes = make_modes(D0, V);
    const auto irreps = find_partners(modes.S, product, n_fixed);
    REQUIRE(irreps.size() == 1);
    REQUIRE(irreps[0].partner.extent(0) == 2);
    check_partners(irreps, D0, V, gen, worst);
  }
  INFO("unequal modes: orthonormal " << worst.orthonormal << ", per mode " << worst.mode << ", hessian row " << worst.row
                                     << ", character " << worst.character);
  REQUIRE(worst.orthonormal < 1e-10);
  REQUIRE(worst.character < 1e-10);
  REQUIRE(worst.mode < 1e-10);
  REQUIRE(worst.row < 1e-10);
}

// Nearly parallel user modes: two sets x, y, z of the vector representation of T_d, the second a copy of the first plus
// eps times another direction. The difference is kept as a second copy (eps = 5e-5 and 1e-5, check_partners: every mode is
// rebuilt and the hessian with it; the small directions are orthonormal to about 1e-15 / eps^2 only), while a dependent set stays one copy: each mode
// twice, exactly and with noise of size 1e-10.
TEST_CASE("irrep_partners_nearly_parallel_modes", "[irrep_partners]") {
  const auto ops = tetrahedral_operations();
  const auto product = product_table(ops);
  const auto n_fixed = mesh_fixed_points(ops, {4, 4, 4}, real_t{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}});
  const auto D0 = vector_representation(ops, 2);
  std::mt19937 gen(29);
  for (auto [eps, noise, n_copy] : {std::tuple{5e-5, 0.0, 2}, std::tuple{1e-5, 0.0, 2}, std::tuple{0.0, 0.0, 1},
                                    std::tuple{0.0, 1e-10, 1}}) {
    matrix_t V(6, 6);
    V() = 0.0;
    for (long i = 0; i < 3; ++i) {
      V(i, i) = V(i, 3 + i) = 1.0;
      V(3 + i, 3 + i) = eps;
    }
    if (noise > 0.0) V += matrix_t(random_matrix(gen, 6, 6) * ComplexType(noise));
    const auto modes = make_modes(D0, V);
    // the noise of the last case is not covariant: with the residual limit of the sources all operations stay in use
    const auto irreps = find_partners(modes.S, product, n_fixed);
    REQUIRE(irreps.size() == 1);
    REQUIRE(irreps[0].partner.extent(0) == n_copy);
    errors_t worst;
    check_partners(irreps, D0, V, gen, worst);
    INFO("eps " << eps << " noise " << noise << ": orthonormal " << worst.orthonormal << ", per mode " << worst.mode
                << ", hessian " << worst.hessian);
    const double limit = std::max(1e-10, 10 * noise);
    REQUIRE(worst.orthonormal < (eps > 0.0 ? 1e-14 / (eps * eps) : limit));
    REQUIRE(worst.mode < limit);
    REQUIRE(worst.hessian < limit);
  }
}

// User modes that span a proper subspace: the images of one random vector under O_h in the space of the regular and two
// vector representations (54-dimensional). Their span holds every irrep with as many copies as its dimension (48 in
// total), and the partners rebuild the modes, hessian and response (check_partners, check_selection) to round-off (1e-10).
TEST_CASE("irrep_partners_subspace", "[irrep_partners]") {
  const auto ops = cubic_operations();
  const auto product = product_table(ops);
  const auto n_fixed = mesh_fixed_points(ops, {4, 4, 4}, real_t{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}});
  const auto D0 = mixed_representation(ops, product);
  std::mt19937 gen(13);
  const matrix_t v = random_matrix(gen, D0[0].extent(0), 1);
  matrix_t V(v.extent(0), long(ops.size()));
  for (long g = 0; g < long(ops.size()); ++g) V(all, g) = matrix_t(D0[g] * v)(all, 0);
  const auto modes = make_modes(D0, V);
  const auto irreps = find_partners(modes.S, product, n_fixed);
  long dim = 0;
  for (auto const& p : irreps) {
    REQUIRE(p.partner.extent(0) == p.dim);
    dim += p.dim * p.partner.extent(0);
  }
  REQUIRE(irreps.size() == 10);
  REQUIRE(dim == 48);
  errors_t worst;
  check_partners(irreps, D0, V, gen, worst);
  check_selection(irreps, product, n_fixed, D0, V);
  INFO("subspace: orthonormal " << worst.orthonormal << ", per mode " << worst.mode << ", hessian " << worst.hessian
                                << ", response " << worst.response);
  REQUIRE(worst.orthonormal < 1e-10);
  REQUIRE(worst.mode < 1e-10);
  REQUIRE(worst.hessian < 1e-10);
  REQUIRE(worst.response < 1e-10);
}

// Many modes: 3 n_atom = 120 displacement-like modes (40 copies of x, y, z) of D2h, D4h and of 40 atoms in T_d, given as
// random combinations; the decomposition has the multiplicities of the vector representation and rebuilds every mode to
// round-off (limit 1e-9).
TEST_CASE("irrep_partners_many_modes", "[irrep_partners]") {
  const auto cubic = cubic_operations();
  std::vector<real_t> d2h, d4h;
  for (auto const& R : cubic) {
    if (std::abs(R(0, 0)) == 1.0 && std::abs(R(1, 1)) == 1.0) d2h.push_back(R);
    if (std::abs(R(2, 2)) == 1.0) d4h.push_back(R);
  }
  std::mt19937 gen(19);
  errors_t worst;
  for (auto const& ops : {d2h, d4h, tetrahedral_operations()}) {
    const auto product = product_table(ops);
    const auto D0 = vector_representation(ops, 40);
    const auto modes = make_modes(D0, random_matrix(gen, 120, 120));
    const auto irreps = find_partners(modes.S, product, mesh_fixed_points(ops, {4, 4, 4}, real_t{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}));
    for (auto const& p : irreps) REQUIRE(p.partner.extent(0) == 40);
    check_partners(irreps, D0, modes.V, gen, worst);
  }
  INFO("120 modes: orthonormal " << worst.orthonormal << ", per mode " << worst.mode << ", hessian " << worst.hessian);
  REQUIRE(worst.orthonormal < 1e-9);
  REQUIRE(worst.mode < 1e-9);
  REQUIRE(worst.hessian < 1e-9);
}

// The operation filter against hand-made expectations: the largest subgroup below the limit is kept, among equal ones the
// one with the smaller largest residual, then the first; E is always kept. The last case is a valid group of 24
// operations (T_d or O) next to one operation outside it with a smaller residual.
TEST_CASE("irrep_partners_closed_operations", "[irrep_partners]") {
  using ops_t = std::vector<long>;
  using mf::detail::closed_operations;
  // C4 = {E, C4, C2, C4^3}: without C4^3 also C4 has to go
  nda::array<long, 2> c4(4, 4), c2v(4, 4);
  for (long a = 0; a < 4; ++a)
    for (long b = 0; b < 4; ++b) {
      c4(a, b) = (a + b) % 4;
      c2v(a, b) = a ^ b;  // C2v = {E, C2, s, s'} = Z2 x Z2
    }
  REQUIRE(closed_operations({0, 0, 0, 0}, 1e-4, c4) == ops_t{0, 1, 2, 3});
  REQUIRE(closed_operations({0, 0, 0, 1}, 1e-4, c4) == ops_t{0, 2});
  REQUIRE(closed_operations({1, 0, 0, 0}, 1e-4, c4) == ops_t{0, 1, 2, 3});
  // C2 and s pass, their product s' does not: one of the two is kept, the one with the smaller residual, then the first
  REQUIRE(closed_operations({0, 3e-6, 1e-6, 1e-3}, 1e-4, c2v) == ops_t{0, 2});
  REQUIRE(closed_operations({0, 1e-6, 3e-6, 1e-3}, 1e-4, c2v) == ops_t{0, 1});
  REQUIRE(closed_operations({0, 1e-6, 1e-6, 1e-3}, 1e-4, c2v) == ops_t{0, 1});
  const auto ops = cubic_operations();
  const auto product = product_table(ops);
  const long identity = mf::detail::identity_element(product);
  // O_h with one three-fold axis above the limit: the 16 operations of a D4h
  long c3 = 0;
  while (not(c3 != identity and product(c3, product(c3, c3)) == identity)) ++c3;
  std::vector<double> residual(ops.size(), 1e-12);
  residual[c3] = 1.0;
  const auto kept = closed_operations(residual, 1e-4, product);
  const std::set<long> K(kept.begin(), kept.end());
  REQUIRE(not K.count(c3));
  REQUIRE(mf::detail::generated_subgroup(product, K) == K);
  REQUIRE(K.size() == 16);
  // every group of 24 operations against every operation outside it
  long n_group = 0;
  for (auto const& H : mf::detail::subgroups(product)) {
    if (H.size() != 24) continue;
    ++n_group;
    for (long g = 0; g < long(ops.size()); ++g) {
      if (std::binary_search(H.begin(), H.end(), g)) continue;
      std::vector<double> r(ops.size(), 1.5e-4);
      for (long h : H) r[h] = 0.9e-4;
      r[g] = 0.8e-4;
      REQUIRE(closed_operations(r, 1e-4, product) == H);
    }
  }
  REQUIRE(n_group == 3);
}

// The finder drops the operations the modes break and returns the others in the numbering of the input: the modes x, y, z
// with S_gmn of the operations of O_h that do not keep the z axis replaced by zero (residual 1). The 16 operations of
// D4h remain, with x, y (d = 2) and z (d = 1) as irreps, and subgroup and coset index the 48 input operations.
TEST_CASE("irrep_partners_dropped_operations", "[irrep_partners]") {
  const auto ops = cubic_operations();
  nda::array<ComplexType, 3> S(48, 3, 3);
  S() = 0.0;
  std::vector<long> d4h;
  for (long g = 0; g < 48; ++g)
    if (std::abs(ops[g](2, 2)) == 1.0) {
      d4h.push_back(g);
      S(g, all, all) = matrix_t(ops[g]);
    }
  const auto n_fixed = mesh_fixed_points(ops, {4, 4, 4}, real_t{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}});
  const auto result = mf::find_irrep_partners(S, product_table(ops), n_fixed, 1e-4);
  REQUIRE(result.operations == d4h);
  for (long g = 0; g < 48; ++g) REQUIRE(std::abs(result.residual[g] - (std::abs(ops[g](2, 2)) == 1.0 ? 0.0 : 1.0)) < 1e-7);
  REQUIRE(result.irreps.size() == 2);
  for (auto const& p : result.irreps) {
    REQUIRE(p.dim * long(p.subgroup.size()) == 16);
    for (long g : p.subgroup) REQUIRE(std::binary_search(d4h.begin(), d4h.end(), g));
    for (long g : p.coset) REQUIRE(std::binary_search(d4h.begin(), d4h.end(), g));
  }
}

// atom_map against the images worked out by hand: zincblende with the origin at a bond centre, where the inversion exchanges
// the two sites. With two species it maps no atom onto an atom of its species (-1); with one species it exchanges the atoms.
TEST_CASE("irrep_partners_atom_map_species", "[irrep_partners]") {
  const double a = 10.0;
  nda::array<double, 2> latt = {{0, a / 2, a / 2}, {a / 2, 0, a / 2}, {a / 2, a / 2, 0}};
  nda::array<double, 2> pos = {{-a / 8, -a / 8, -a / 8}, {a / 8, a / 8, a / 8}};
  const nda::array<double, 2> inversion = {{-1., 0., 0.}, {0., -1., 0.}, {0., 0., -1.}};
  const nda::array<double, 1> none = {0., 0., 0.};
  REQUIRE(mf::atom_map(inversion, none, pos, nda::array<int, 1>{0, 1}, latt) == std::vector<long>{-1, -1});
  REQUIRE(mf::atom_map(inversion, none, pos, nda::array<int, 1>{0, 0}, latt) == std::vector<long>{1, 0});
  // Diamond with the origin at an atom: the inversion is {-1|a/4 (1,1,1)}. Without the translation atom 0 is mapped
  // silently to itself (same species) and atom 1 to no atom.
  nda::array<double, 2> diamond = {{0, 0, 0}, {a / 4, a / 4, a / 4}};
  const nda::array<double, 1> t = {a / 4, a / 4, a / 4};
  REQUIRE(mf::atom_map(inversion, t, diamond, nda::array<int, 1>{0, 0}, latt) == std::vector<long>{1, 0});
  REQUIRE(mf::atom_map(inversion, none, diamond, nda::array<int, 1>{0, 0}, latt) == std::vector<long>{0, -1});
}

// Wurtzite (C6v, P6_3mc: the operations with an odd power of C6 carry t = c/2): D^ph(S) D^ph(T) = D^ph(ST) and D^ph is
// orthogonal for the 12 operations, to 1e-12 (round-off); without the translations the six operations with t map no atom
// to an atom of its species.
TEST_CASE("irrep_partners_displacement_wurtzite", "[irrep_partners]") {
  const double a = 5.9, c = 9.4, u = 0.382, s3 = std::sqrt(3.0);
  nda::array<double, 2> latt = {{a, 0, 0}, {-a / 2, a * s3 / 2, 0}, {0, 0, c}};
  nda::array<double, 2> frac = {{1. / 3, 2. / 3, 0}, {2. / 3, 1. / 3, 0.5}, {1. / 3, 2. / 3, u}, {2. / 3, 1. / 3, 0.5 + u}};
  nda::array<double, 2> pos = nda::zeros<double>(4, 3);
  for (long k = 0; k < 4; ++k)
    for (int i = 0; i < 3; ++i)
      for (int b = 0; b < 3; ++b) pos(k, b) += frac(k, i) * latt(i, b);
  nda::array<int, 1> ids = {0, 0, 1, 1};
  std::vector<real_t> ops;
  nda::array<double, 3> R_cart(12, 3, 3);
  nda::array<double, 2> t_cart = nda::zeros<double>(12, 3);
  for (long g = 0; g < 12; ++g) {
    const long n = g % 6;
    const double phi = M_PI * double(n) / 3.0, m = (g < 6 ? 1.0 : -1.0);  // Rz(n 60°), times x -> -x for g >= 6
    real_t R = {{m * std::cos(phi), -std::sin(phi), 0.}, {m * std::sin(phi), std::cos(phi), 0.}, {0., 0., 1.}};
    ops.push_back(R);
    R_cart(g, all, all) = R;
    if (n % 2 == 1) t_cart(g, 2) = c / 2;
  }
  const auto product = product_table(ops);
  const auto D = mf::displacement_representation(R_cart, t_cart, pos, ids, latt);
  double worst_law = 0.0;
  for (long g = 0; g < 12; ++g) {
    const matrix_t Dg(D(g, all, all));
    matrix_t unit = Dg * nda::dagger(Dg);
    for (long i = 0; i < unit.extent(0); ++i) unit(i, i) -= 1.0;
    worst_law = std::max(worst_law, nda::frobenius_norm(unit));
    for (long h = 0; h < 12; ++h)
      worst_law = std::max(worst_law,
                           nda::frobenius_norm(matrix_t(Dg * matrix_t(D(h, all, all)) - matrix_t(D(product(g, h), all, all)))));
    const auto map = mf::atom_map(nda::array<double, 2>(ops[g]), nda::array<double, 1>{0., 0., 0.}, pos, ids, latt);
    REQUIRE((std::count(map.begin(), map.end(), -1) == 0) == (g % 2 == 0));
  }
  WARN("wurtzite: D(S)D(T) - D(ST) " << worst_law);
  REQUIRE(worst_law < 1e-12);
}

// Cubic AlF3 (Al at the origin, F on the three face normals) at Gamma: D^ph(S) D^ph(T) = D^ph(ST) and D^ph is orthogonal
// for the 48 operations of O_h, which permute the F atoms. The finder then gives three copies of T1u and one T2u on one
// subgroup H, and its partners rebuild the displacement modes and an invariant hessian (check_partners, check_selection).
// The limit 1e-12 on the group law and the limits of the rebuilt quantities are round-off.
TEST_CASE("irrep_partners_displacement_AlF3", "[irrep_partners]") {
  const double a = 6.8;
  const auto ops = cubic_operations();
  const long n_op = ops.size();
  const auto product = product_table(ops);
  nda::array<double, 3> R_cart(n_op, 3, 3);
  for (long g = 0; g < n_op; ++g) R_cart(g, all, all) = ops[g];
  nda::array<double, 2> latt = {{a, 0, 0}, {0, a, 0}, {0, 0, a}};
  // the second F is given in a neighbouring cell
  nda::array<double, 2> pos = {{0, 0, 0}, {a / 2, 0, 0}, {-a, a / 2, 0}, {0, 0, a / 2}};
  nda::array<int, 1> ids = {0, 1, 1, 1};

  const nda::array<double, 2> t_cart = nda::zeros<double>(n_op, 3);
  const auto D = mf::displacement_representation(R_cart, t_cart, pos, ids, latt);
  std::vector<matrix_t> D0;
  for (long g = 0; g < n_op; ++g) D0.emplace_back(matrix_t(D(g, all, all)));
  long permuting = 0;
  for (long g = 0; g < n_op; ++g) {
    const auto map = mf::atom_map(nda::array<double, 2>(ops[g]), nda::array<double, 1>{0., 0., 0.}, pos, ids, latt);
    REQUIRE(map[0] == 0);
    permuting += map != std::vector<long>{0, 1, 2, 3};
  }
  REQUIRE(permuting > 0);
  double worst_law = 0.0;
  for (long g = 0; g < n_op; ++g) {
    matrix_t unit = D0[g] * nda::dagger(D0[g]);
    for (long i = 0; i < unit.extent(0); ++i) unit(i, i) -= 1.0;
    worst_law = std::max(worst_law, nda::frobenius_norm(unit));
    for (long h = 0; h < n_op; ++h)
      worst_law = std::max(worst_law, nda::frobenius_norm(matrix_t(D0[g] * D0[h] - D0[product(g, h)])));
  }
  REQUIRE(worst_law < 1e-12);
  // an operation that maps no atom to an atom: -1
  const real_t tilted = {{0.6, -0.8, 0.}, {0.8, 0.6, 0.}, {0., 0., 1.}};
  REQUIRE(mf::atom_map(nda::array<double, 2>(tilted), nda::array<double, 1>{0., 0., 0.}, pos, ids, latt)[1] == -1);

  matrix_t identity(12, 12);
  identity() = 0.0;
  for (long i = 0; i < 12; ++i) identity(i, i) = 1.0;
  const auto modes = make_modes(D0, identity);
  const auto n_fixed = mesh_fixed_points(ops, {4, 4, 4}, real_t{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}});
  const auto irreps = find_partners(modes.S, product, n_fixed);
  std::multiset<std::pair<long, long>> content;
  for (auto const& p : irreps) content.insert({p.dim, p.partner.extent(0)});
  REQUIRE(content == std::multiset<std::pair<long, long>>{{3, 1}, {3, 3}});
  REQUIRE(irreps[0].subgroup == irreps[1].subgroup);
  std::mt19937 gen(5);
  errors_t worst;
  check_partners(irreps, D0, identity, gen, worst);
  check_selection(irreps, product, n_fixed, D0, identity);
  INFO("AlF3: D(S)D(T) - D(ST) " << worst_law << ", orthonormal " << worst.orthonormal << ", span " << worst.span
                                 << ", character " << worst.character << ", hessian " << worst.hessian << ", response "
                                 << worst.response);
  REQUIRE(worst.orthonormal < 1e-12);
  REQUIRE(worst.span < 1e-12);
  REQUIRE(worst.character < 1e-12);
  REQUIRE(worst.hessian < 1e-11);
  REQUIRE(worst.response < 1e-11);
}

}  // namespace bdft_tests
