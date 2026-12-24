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

// Images of every point of the Gamma-centred mesh under k -> R k and k -> -R k; latt has the lattice vectors as rows.
struct mesh_images_t {
  std::vector<std::vector<long>> rotated, reversed;
  std::vector<long> n_fixed;
};
mesh_images_t mesh_images(std::vector<real_t> const& ops, std::array<long, 3> const& mesh, real_t const& latt) {
  const long nk = mesh[0] * mesh[1] * mesh[2];
  real_t recv = latt;
  nda::inverse3_in_place(recv);  // k_cart = recv f, f crystal coordinates; f = latt k_cart
  mesh_images_t images;
  for (auto const& R : ops) {
    std::vector<long> rotated(nk), reversed(nk);
    real_t M = latt * real_t(R * recv);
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
        (sign > 0 ? rotated : reversed)[k] = image;
      }
    }
    long fixed = 0;
    for (long k = 0; k < nk; ++k) fixed += (rotated[k] == k) + (reversed[k] == k);
    images.rotated.push_back(rotated);
    images.reversed.push_back(reversed);
    images.n_fixed.push_back(fixed);
  }
  return images;
}

// Number of orbits of H x {1, transpose} on the mesh, counted explicitly.
long orbit_count(mesh_images_t const& images, std::vector<long> const& H) {
  const long nk = images.rotated[0].size();
  std::vector<bool> seen(nk, false);
  long count = 0;
  for (long k = 0; k < nk; ++k) {
    if (seen[k]) continue;
    ++count;
    std::vector<long> stack = {k};
    seen[k] = true;
    while (not stack.empty()) {
      const long i = stack.back();
      stack.pop_back();
      for (long h : H)
        for (long j : {images.rotated[h][i], images.reversed[h][i]})
          if (not seen[j]) {
            seen[j] = true;
            stack.push_back(j);
          }
    }
  }
  return count;
}

// All one-dimensional characters of the subgroup H: every assignment of roots of unity to generators that is consistent.
std::vector<std::map<long, ComplexType>> characters(nda::array<long, 2> const& product, std::vector<long> const& H) {
  const long e = mf::detail::identity_element(product);
  std::vector<long> generators;
  std::set<long> generated = {e};
  for (long h : H)
    if (not generated.count(h)) {
      generators.push_back(h);
      std::set<long> with = generated;
      with.insert(h);
      generated = mf::detail::generated_subgroup(product, with);
    }
  std::vector<std::map<long, ComplexType>> result;
  std::vector<long> order, choice(generators.size(), 0);
  for (long g : generators) {
    long m = 1;
    for (long p = g; p != e; p = product(p, g)) ++m;
    order.push_back(m);
  }
  while (true) {
    std::map<long, ComplexType> chi = {{e, 1.0}};
    std::vector<long> queue = {e};
    bool consistent = true;
    for (size_t q = 0; q < queue.size(); ++q)
      for (size_t i = 0; i < generators.size(); ++i) {
        const long x = product(queue[q], generators[i]);
        const ComplexType value = chi[queue[q]] * std::polar(1.0, 2.0 * M_PI * double(choice[i]) / double(order[i]));
        if (chi.count(x)) consistent = consistent && std::abs(chi[x] - value) < 1e-8;
        else {
          chi[x] = value;
          queue.push_back(x);
        }
      }
    if (consistent) result.push_back(chi);
    size_t i = 0;
    while (i < choice.size() && ++choice[i] == order[i]) choice[i++] = 0;
    if (i == choice.size()) return result;
  }
}

// Character of the representation induced from (H, chi): (1/|H|) sum_{x: x^-1 g x in H} chi(x^-1 g x)
std::vector<ComplexType> induced_character(nda::array<long, 2> const& product, std::map<long, ComplexType> const& chi) {
  const long n = product.extent(0), e = mf::detail::identity_element(product);
  std::vector<ComplexType> out(n, 0.0);
  for (long x = 0; x < n; ++x) {
    long inverse = 0;
    while (product(x, inverse) != e) ++inverse;
    for (long g = 0; g < n; ++g) {
      auto it = chi.find(product(inverse, product(g, x)));
      if (it != chi.end()) out[g] += it->second / double(chi.size());
    }
  }
  return out;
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

// User modes V (columns, in a space with the unitary representation D0) and the finder's inputs O and D.
struct modes_t {
  matrix_t V;
  nda::array<ComplexType, 2> O;
  nda::array<ComplexType, 3> D;
};
modes_t make_modes(std::vector<matrix_t> const& D0, matrix_t const& V) {
  modes_t modes{V, nda::array<ComplexType, 2>(matrix_t(nda::dagger(V) * V)), {}};
  matrix_t U = mf::orthonormal_modes(modes.O);
  matrix_t E = V * U;
  modes.D = nda::array<ComplexType, 3>(long(D0.size()), U.extent(1), U.extent(1));
  for (long g = 0; g < long(D0.size()); ++g) {
    matrix_t DE = D0[g] * E;
    modes.D(g, all, all) = matrix_t(nda::dagger(E) * DE);
  }
  return modes;
}

struct errors_t {
  double orthonormal = 0, span = 0, character = 0, hessian = 0, response = 0;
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
}

/*
 * Compare each (H, chi, T) with an exhaustive search over all subgroups of the right order and all their characters:
 * (H, chi) induces the character of its partners, H has the fewest mesh orbits among all pairs that induce it (Burnside
 * count = explicit orbit count), and chi is real if one of the cheapest pairs has a real character.
 */
void check_selection(std::vector<mf::irrep_partners_t> const& irreps, nda::array<long, 2> const& product,
                     mesh_images_t const& images, std::vector<matrix_t> const& D0, matrix_t const& V) {
  auto real = [](auto const& chi) {
    return std::all_of(chi.begin(), chi.end(), [](auto const& c) { return std::abs(c.second.imag()) < 1e-8; });
  };
  for (auto const& p : irreps) {
    std::map<long, ComplexType> chosen;
    for (size_t h = 0; h < p.subgroup.size(); ++h) chosen[p.subgroup[h]] = p.chi[h];
    const auto character = induced_character(product, chosen);
    matrix_t first = V * matrix_t(nda::transpose(matrix_t(p.partner)));
    for (size_t g = 0; g < D0.size(); ++g) {
      ComplexType trace = 0.0;
      for (long i = 0; i < p.dim; ++i) {
        matrix_t phi = D0[p.coset[i]] * matrix_t(first(all, nda::range(0, 1)));
        trace += matrix_t(nda::dagger(phi) * matrix_t(D0[g] * phi))(0, 0);
      }
      REQUIRE(std::abs(trace - character[g]) < 1e-8);
    }
    long fixed = 0;
    for (long h : p.subgroup) fixed += images.n_fixed[h];
    const long count = orbit_count(images, p.subgroup);
    REQUIRE(fixed == 2 * long(p.subgroup.size()) * count);
    long cheapest = -1;
    bool cheapest_real = false;
    for (auto const& H : mf::detail::subgroups(product)) {
      if (H.size() != p.subgroup.size()) continue;
      const long cost = orbit_count(images, H);
      for (auto const& chi : characters(product, H)) {
        const auto other = induced_character(product, chi);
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
    REQUIRE(count == cheapest);
    REQUIRE(real(chosen) == cheapest_real);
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
    for (size_t h = 0; h < a[r].chi.size(); ++h) REQUIRE(a[r].chi[h] == b[r].chi[h]);
    worst = std::max(worst, nda::frobenius_norm(matrix_t(a[r].partner - b[r].partner)) /
                                nda::frobenius_norm(matrix_t(a[r].partner)));
  }
  return worst;
}

}  // namespace

// All 32 point groups (subgroups of O_h and D_6h, one per class). User modes: random combinations, more than the span,
// of two vector representations and the regular one. The finder's partners are compared with these representations
// (check_partners) and its (H, chi) with an exhaustive search (check_selection). Then D(S) with noise of size 1e-6 and
// 5e-5 (the source covariance limit is 1e-4) gives the same irreps, H, chi and T, and partners within 100 x noise.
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
      std::vector<matrix_t> D0;
      for (long g = 0; g < n_op; ++g) {
        matrix_t D(dim, dim);
        D() = 0.0;
        for (long i = 0; i < 3; ++i)
          for (long j = 0; j < 3; ++j) D(i, j) = D(3 + i, 3 + j) = ops[g](i, j);
        for (long y = 0; y < n_op; ++y) D(6 + product(g, y), 6 + y) = 1.0;
        D0.push_back(D);
      }
      const auto images = mesh_images(ops, family.mesh, family.latt);
      auto modes = make_modes(D0, random_matrix(gen, dim, dim + 2));
      const auto irreps = mf::find_irrep_partners(modes.D, modes.O, product, images.n_fixed);

      check_partners(irreps, D0, modes.V, gen, worst);
      check_selection(irreps, product, images, D0, modes.V);
      for (auto const& p : irreps) {
        ++n_irrep;
        n_multi += p.partner.extent(0) > 1;
        n_complex += std::any_of(p.chi.begin(), p.chi.end(), [](ComplexType c) { return std::abs(c.imag()) > 1e-8; });
      }
      for (auto& [noise, partner_error] : noisy_partner) {
        auto D = modes.D;
        for (long g = 0; g < n_op; ++g) {
          matrix_t delta = random_matrix(gen, D.extent(1), D.extent(2));
          D(g, all, all) += delta * ComplexType(noise * std::sqrt(double(D.extent(1))) / nda::frobenius_norm(delta));
        }
        partner_error = std::max(partner_error, compare_partners(irreps, mf::find_irrep_partners(D, modes.O, product, images.n_fixed)));
      }
    }
  }
  WARN("groups " << seen.size() << ", irreps " << n_irrep << " (" << n_multi << " with several copies, " << n_complex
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
  matrix_t identity(3, 3);
  identity() = 0.0;
  for (int i = 0; i < 3; ++i) identity(i, i) = 1.0;
  auto run = [&](std::vector<real_t> const& ops, double noise) {
    std::vector<matrix_t> D0;
    for (auto const& R : ops) D0.emplace_back(matrix_t(R));
    auto modes = make_modes(D0, identity);
    std::mt19937 gen(3);
    for (long g = 0; g < long(ops.size()); ++g) modes.D(g, all, all) += ComplexType(noise) * random_matrix(gen, 3, 3);
    return mf::find_irrep_partners(modes.D, modes.O, product_table(ops), mesh_images(ops, {4, 4, 4}, latt).n_fixed);
  };
  // T_d: the operations of O_h that keep the tetrahedron, det R = product of the signs of the permutation matrix
  std::vector<real_t> td;
  for (auto const& R : cubic) {
    double sign = 1.0;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        if (R(i, j) != 0.0) sign *= R(i, j);
    if (sign > 0) td.push_back(R);
  }
  REQUIRE(td.size() == 24);
  for (auto const& ops : {cubic, td}) {
    for (double noise : {0.0, 1e-6}) {
      const auto irreps = run(ops, noise);
      REQUIRE(irreps.size() == 1);
      auto const& p = irreps[0];
      REQUIRE(p.dim == 3);
      REQUIRE(3 * p.subgroup.size() == ops.size());
      for (size_t h = 0; h < p.subgroup.size(); ++h) REQUIRE(p.chi[h] == ComplexType(ops[p.subgroup[h]](2, 2)));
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

// The operation filter against hand-made expectations: an operation above the limit forces out others that generate it,
// the kept set is closed and maximal, the smaller residual wins a conflict and E is always kept.
TEST_CASE("irrep_partners_closed_operations", "[irrep_partners]") {
  using ops_t = std::vector<long>;
  // C4 = {E, C4, C2, C4^3}: without C4^3 also C4 has to go
  nda::array<long, 2> c4(4, 4), c2v(4, 4);
  for (long a = 0; a < 4; ++a)
    for (long b = 0; b < 4; ++b) {
      c4(a, b) = (a + b) % 4;
      c2v(a, b) = a ^ b;  // C2v = {E, C2, s, s'} = Z2 x Z2
    }
  REQUIRE(mf::closed_operations({0, 0, 0, 0}, 1e-4, c4) == ops_t{0, 1, 2, 3});
  REQUIRE(mf::closed_operations({0, 0, 0, 1}, 1e-4, c4) == ops_t{0, 2});
  REQUIRE(mf::closed_operations({1, 0, 0, 0}, 1e-4, c4) == ops_t{0, 1, 2, 3});
  // C2 and s pass, their product s' does not: one of the two is kept, the one with the smaller residual, then lower index
  REQUIRE(mf::closed_operations({0, 3e-6, 1e-6, 1e-3}, 1e-4, c2v) == ops_t{0, 2});
  REQUIRE(mf::closed_operations({0, 1e-6, 3e-6, 1e-3}, 1e-4, c2v) == ops_t{0, 1});
  REQUIRE(mf::closed_operations({0, 1e-6, 1e-6, 1e-3}, 1e-4, c2v) == ops_t{0, 1});
  // O_h with one three-fold axis above the limit
  const auto ops = cubic_operations();
  const auto product = product_table(ops);
  const long identity = mf::detail::identity_element(product);
  long c3 = 0;
  while (not(c3 != identity and product(c3, product(c3, c3)) == identity)) ++c3;
  std::vector<double> residual(ops.size(), 1e-12);
  residual[c3] = 1.0;
  const auto kept = mf::closed_operations(residual, 1e-4, product);
  const std::set<long> K(kept.begin(), kept.end());
  REQUIRE(not K.count(c3));
  REQUIRE(mf::detail::generated_subgroup(product, K) == K);
  REQUIRE(K.size() < ops.size() - 1);
  for (long g = 0; g < long(ops.size()); ++g) {
    if (K.count(g) or g == c3) continue;
    std::set<long> with = K;
    with.insert(g);
    REQUIRE(mf::detail::generated_subgroup(product, with).count(c3));
  }
}

// Cubic AlF3 (Al at the origin, F on the three face normals) at Gamma: D^ph(S) D^ph(T) = D^ph(ST) and D^ph is orthogonal
// for the 48 operations of O_h, which permute the F atoms. The finder then gives three copies of T1u and one T2u, and
// its partners rebuild the displacement modes and an invariant hessian (check_partners, check_selection).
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

  const auto D = mf::displacement_representation(R_cart, pos, ids, latt);
  std::vector<matrix_t> D0;
  for (long g = 0; g < n_op; ++g) D0.emplace_back(matrix_t(D(g, all, all)));
  long permuting = 0;
  for (long g = 0; g < n_op; ++g) {
    const auto map = mf::atom_map(nda::array<double, 2>(ops[g]), pos, ids, latt);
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
  REQUIRE(mf::atom_map(nda::array<double, 2>(tilted), pos, ids, latt)[1] == -1);

  matrix_t identity(12, 12);
  identity() = 0.0;
  for (long i = 0; i < 12; ++i) identity(i, i) = 1.0;
  const auto modes = make_modes(D0, identity);
  const auto images = mesh_images(ops, {4, 4, 4}, real_t{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}});
  const auto irreps = mf::find_irrep_partners(modes.D, modes.O, product, images.n_fixed);
  std::multiset<std::pair<long, long>> content;
  for (auto const& p : irreps) content.insert({p.dim, p.partner.extent(0)});
  REQUIRE(content == std::multiset<std::pair<long, long>>{{3, 1}, {3, 3}});
  std::mt19937 gen(5);
  errors_t worst;
  check_partners(irreps, D0, identity, gen, worst);
  check_selection(irreps, product, images, D0, identity);
  WARN("AlF3: D(S)D(T) - D(ST) " << worst_law << ", orthonormal " << worst.orthonormal << ", span " << worst.span
                                 << ", character " << worst.character << ", hessian " << worst.hessian << ", response "
                                 << worst.response);
  REQUIRE(worst.orthonormal < 1e-12);
  REQUIRE(worst.span < 1e-12);
  REQUIRE(worst.character < 1e-12);
  REQUIRE(worst.hessian < 1e-11);
  REQUIRE(worst.response < 1e-11);
}

}  // namespace bdft_tests
