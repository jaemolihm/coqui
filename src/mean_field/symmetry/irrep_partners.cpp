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

#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <tuple>
#include <utility>

#include <nda/linalg.hpp>
#include <nda/linalg/eigenelements.hpp>

#include "utilities/check.hpp"
#include "mean_field/symmetry/irrep_partners.hpp"

namespace mf {

std::vector<double> mode_norms(nda::matrix<ComplexType> const& O) {
  utils::check(O.extent(0) > 0, "mode_norms: no user modes");
  std::vector<double> norm(O.extent(0));
  for (long m = 0; m < O.extent(0); ++m) norm[m] = std::sqrt(std::max(0.0, std::real(O(m, m))));
  const double floor = 1e-12 * *std::max_element(norm.begin(), norm.end());
  for (auto& x : norm) x = x > floor ? x : 0.0;
  return norm;
}

namespace detail {

long identity_element(nda::array<long, 2> const& product) {
  const long n = product.extent(0);
  for (long e = 0; e < n; ++e) {
    bool is_identity = true;
    for (long g = 0; g < n; ++g) is_identity = is_identity && product(e, g) == g;
    if (is_identity) return e;
  }
  utils::check(false, "irrep_partners: the product table has no identity");
  return -1;
}

std::set<long> generated_subgroup(nda::array<long, 2> const& product, std::set<long> elements) {
  elements.insert(identity_element(product));
  for (bool grown = true; grown;) {
    std::vector<long> current(elements.begin(), elements.end());
    for (long a : current)
      for (long b : current) elements.insert(product(a, b));
    grown = elements.size() > current.size();
  }
  return elements;
}

std::vector<std::vector<long>> subgroups(nda::array<long, 2> const& product) {
  std::set<std::set<long>> cyclic;
  for (long g = 0; g < product.extent(0); ++g) cyclic.insert(generated_subgroup(product, {g}));
  std::set<std::set<long>> all = cyclic, last = cyclic;
  while (not last.empty()) {
    std::set<std::set<long>> next;
    for (auto const& s : last)
      for (auto const& c : cyclic) {
        std::set<long> join = s;
        join.insert(c.begin(), c.end());
        join = generated_subgroup(product, std::move(join));
        if (all.insert(join).second) next.insert(join);
      }
    last = std::move(next);
  }
  std::vector<std::vector<long>> out;
  for (auto const& s : all) out.emplace_back(s.begin(), s.end());
  std::stable_sort(out.begin(), out.end(), [](auto const& a, auto const& b) { return a.size() < b.size(); });
  return out;
}

nda::matrix<ComplexType> orthonormal_modes(nda::matrix<ComplexType> const& O) {
  const long n = O.extent(0);
  const auto norm = mode_norms(O);
  nda::matrix<ComplexType> normalized(n, n);
  for (long i = 0; i < n; ++i)
    for (long j = 0; j < n; ++j)
      normalized(i, j) = norm[i] > 0.0 && norm[j] > 0.0 ? O(i, j) / (norm[i] * norm[j]) : ComplexType(0.0);
  auto [w, v] = nda::linalg::eigenelements(normalized);
  utils::check(w(n - 1) > 0.0, "irrep_partners: all modes vanish");
  long first = 0;
  while (w(first) <= 1e-12 * w(n - 1)) ++first;
  nda::matrix<ComplexType> U(n, n - first);
  for (long i = 0; i < n; ++i)
    for (long j = first; j < n; ++j) U(i, j - first) = norm[i] > 0.0 ? v(i, j) / (norm[i] * std::sqrt(w(j))) : ComplexType(0.0);
  return U;
}

std::vector<long> closed_operations(std::vector<double> const& residual, double limit,
                                    nda::array<long, 2> const& product) {
  const long identity = identity_element(product);
  std::vector<long> best;
  double best_residual = 0.0;
  for (auto& H : subgroups(product)) {
    double largest = 0.0;
    bool covariant = true;
    for (long h : H) {
      if (h == identity) continue;
      covariant = covariant && residual[h] < limit;
      largest = std::max(largest, residual[h]);
    }
    if (covariant && (H.size() > best.size() || (H.size() == best.size() && largest < best_residual))) {
      best = std::move(H);
      best_residual = largest;
    }
  }
  return best;
}

std::vector<std::vector<ComplexType>> characters(nda::array<long, 2> const& product, std::vector<long> const& H) {
  const long identity = identity_element(product);
  std::vector<long> generators, orders;
  std::set<long> generated = {identity};
  for (long h : H)
    if (not generated.count(h)) {
      generators.push_back(h);
      generated.insert(h);
      generated = generated_subgroup(product, std::move(generated));
      long order = 1;
      for (long power = h; power != identity; power = product(power, h)) ++order;
      orders.push_back(order);
    }
  std::vector<std::vector<ComplexType>> result;
  std::vector<long> exponent(generators.size(), 0);
  std::vector<ComplexType> chi(product.extent(0));
  while (true) {
    // χ along every word in the generators; consistent if two words for one element agree
    std::vector<bool> set(product.extent(0), false);
    std::vector<long> queue = {identity};
    chi[identity] = 1.0;
    set[identity] = true;
    bool consistent = true;
    for (size_t q = 0; q < queue.size(); ++q)
      for (size_t i = 0; i < generators.size(); ++i) {
        const long x = product(queue[q], generators[i]);
        const ComplexType value = chi[queue[q]] * std::polar(1.0, 2.0 * M_PI * double(exponent[i]) / double(orders[i]));
        if (set[x]) consistent = consistent && std::abs(chi[x] - value) < 1e-8;
        else {
          chi[x] = value;
          set[x] = true;
          queue.push_back(x);
        }
      }
    if (consistent) {
      result.emplace_back();
      for (long h : H) result.back().push_back(chi[h]);
    }
    size_t i = 0;
    while (i < exponent.size() && ++exponent[i] == orders[i]) exponent[i++] = 0;
    if (i == exponent.size()) return result;
  }
}

std::vector<ComplexType> induced_character(nda::array<long, 2> const& product, std::vector<long> const& H,
                                           std::vector<ComplexType> const& chi) {
  const long n = product.extent(0), identity = identity_element(product);
  std::vector<ComplexType> on_H(n, 0.0), out(n, 0.0);
  for (size_t h = 0; h < H.size(); ++h) on_H[H[h]] = chi[h];
  for (long x = 0; x < n; ++x) {
    long inverse = 0;
    while (product(x, inverse) != identity) ++inverse;
    for (long g = 0; g < n; ++g) out[g] += on_H[product(inverse, product(g, x))] / double(H.size());
  }
  return out;
}

namespace {

/// An irrep in the span of the user modes and the pairs (H, χ) that induce it.
struct irrep_t {
  std::vector<ComplexType> character;  ///< ψ(g)
  long dim = 0, n_copy = 0;
  std::vector<std::pair<std::vector<long>, std::vector<ComplexType>>> inducers;  ///< (H, χ), Ind χ = ψ
};

/**
 * The irreps in the representation D with their multiplicities: the characters ψ = Ind χ over all subgroups H and
 * one-dimensional characters χ that are irreducible, (1/|G|) Σ_g |ψ(g)|² = 1, and occur in D,
 * n_copy = (1/|G|) Σ_g ψ(g)* tr D(g). Every irrep of a point group is induced in this way. Ordered by dimension, then by
 * the characters, the identity irrep first.
 *
 * Called by find_irrep_partners.
 */
std::vector<irrep_t> monomial_irreps(std::vector<nda::matrix<ComplexType>> const& D, nda::array<long, 2> const& product) {
  const long n_op = D.size(), n = D[0].extent(0);
  std::vector<irrep_t> irreps;
  for (auto const& H : subgroups(product)) {
    const long d = n_op / long(H.size());
    if (d > n) continue;
    for (auto& chi : characters(product, H)) {
      auto psi = induced_character(product, H, chi);
      double norm2 = 0.0;
      for (auto const& x : psi) norm2 += std::norm(x) / double(n_op);
      if (std::abs(norm2 - 1.0) > 0.1) continue;  // reducible
      // characters of different irreps differ by at least 1 at some element
      auto same = std::find_if(irreps.begin(), irreps.end(), [&](irrep_t const& irrep) {
        for (long g = 0; g < n_op; ++g)
          if (std::abs(irrep.character[g] - psi[g]) > 0.1) return false;
        return true;
      });
      if (same == irreps.end()) {
        ComplexType n_copy = 0.0;
        for (long g = 0; g < n_op; ++g) n_copy += std::conj(psi[g]) * nda::trace(D[g]) / double(n_op);
        same = irreps.insert(irreps.end(), {std::move(psi), d, std::lround(n_copy.real()), {}});
      }
      same->inducers.emplace_back(H, std::move(chi));
    }
  }
  irreps.erase(std::remove_if(irreps.begin(), irreps.end(), [](irrep_t const& irrep) { return irrep.n_copy <= 0; }),
               irreps.end());
  std::sort(irreps.begin(), irreps.end(), [&](irrep_t const& a, irrep_t const& b) {
    if (a.dim != b.dim) return a.dim < b.dim;
    for (long g = 0; g < n_op; ++g) {
      const ComplexType diff = a.character[g] - b.character[g];
      if (std::abs(diff.real()) > 0.1) return diff.real() > 0;
      if (std::abs(diff.imag()) > 0.1) return diff.imag() > 0;
    }
    return false;
  });
  long spanned = 0;
  for (auto const& irrep : irreps) spanned += irrep.dim * irrep.n_copy;
  utils::check(spanned == n, "irrep_partners: D(S) holds irreps of total dimension {}, expected {}; is it a unitary representation?",
               spanned, n);
  return irreps;
}

/// The first partners of all copies of an irrep for one (H, χ).
struct first_partners_t {
  nda::matrix<ComplexType> phi;  ///< (n_basis, n_copy) in the basis E
  double overlap = 0.0;          ///< |<φ_0|V_m>| / |V_m| of the first one, with its mode m
  long mode = 0;
};

/**
 * Orthonormalized projections of user modes onto the first-partner space (pivoted Gram-Schmidt): the closest mode first,
 * ties to the highest mode index. With one copy, <φ|V_m> is real and positive.
 *
 * Called by find_irrep_partners for every candidate (H, χ).
 *
 * @param projected - [INPUT] (n_basis, n_modes), the user modes projected onto the first-partner space, in the basis E
 * @param norm      - [INPUT] |V_m| (mode_norms), 0 for a vanishing mode
 */
first_partners_t first_partners(nda::matrix<ComplexType> projected, std::vector<double> const& norm, long n_copy) {
  auto all = nda::range::all;
  const long n = projected.extent(0), n_mode = projected.extent(1);
  first_partners_t out{nda::matrix<ComplexType>(n, n_copy)};
  for (long a = 0; a < n_copy; ++a) {
    std::vector<double> overlap(n_mode, 0.0);
    for (long m = 0; m < n_mode; ++m)
      if (norm[m] > 0.0) overlap[m] = nda::norm(projected(all, m)) / norm[m];
    const double largest = *std::max_element(overlap.begin(), overlap.end());
    // a direction that orthonormal_modes keeps carries at least about 1e-6 of a mode
    utils::check(largest > 1e-8, "irrep_partners: the user modes span only {} of the {} first partners", a, n_copy);
    long m = n_mode - 1;
    while (overlap[m] < (1.0 - 1e-3) * largest) --m;
    nda::array<ComplexType, 1> phi = projected(all, m);
    phi /= ComplexType(nda::norm(phi));
    out.phi(all, a) = phi;
    for (long m2 = 0; m2 < n_mode; ++m2) {
      ComplexType proj = 0.0;
      for (long i = 0; i < n; ++i) proj += std::conj(phi(i)) * projected(i, m2);
      projected(all, m2) -= proj * phi;
    }
    if (a == 0) {
      out.overlap = largest;
      out.mode = m;
    }
  }
  return out;
}

}  // namespace

}  // namespace detail

irrep_partner_result_t find_irrep_partners(nda::array_const_view<ComplexType, 3> S_gmn,
                                           nda::array<long, 2> const& product, std::vector<long> const& n_fixed,
                                           double residual_limit) {
  auto all = nda::range::all;
  const long n_g = S_gmn.extent(0), n_mode = S_gmn.extent(1);
  utils::check(S_gmn.extent(2) == n_mode and product.extent(0) == n_g and product.extent(1) == n_g and
                   long(n_fixed.size()) == n_g,
               "irrep_partners: S_gmn is {}x{}x{}; product table {}x{}, n_fixed {}", n_g, n_mode, S_gmn.extent(2),
               product.extent(0), product.extent(1), n_fixed.size());

  // 1. basis E = V U from O, D(S) = U† S_gmn U and r(S)² = 1 - ‖D(S)‖²/n_basis
  const nda::matrix<ComplexType> O(S_gmn(detail::identity_element(product), all, all));
  const nda::matrix<ComplexType> U = detail::orthonormal_modes(O);
  const long n = U.extent(1);
  irrep_partner_result_t result;
  std::vector<nda::matrix<ComplexType>> D_g;
  for (long g = 0; g < n_g; ++g) {
    const nda::matrix<ComplexType> M(S_gmn(g, all, all));
    const nda::matrix<ComplexType> MU = M * U;
    D_g.emplace_back(nda::dagger(U) * MU);
    const double norm = nda::frobenius_norm(D_g.back());
    result.residual.push_back(std::sqrt(std::max(0.0, 1.0 - norm * norm / double(n))));
  }

  // 2. the group G in use; from here on the operations are numbered within G
  result.operations = detail::closed_operations(result.residual, residual_limit, product);
  auto const& kept = result.operations;
  const long n_op = kept.size();
  std::vector<nda::matrix<ComplexType>> D;
  nda::array<long, 2> table(n_op, n_op);
  for (long a = 0; a < n_op; ++a) {
    D.push_back(D_g[kept[a]]);
    for (long b = 0; b < n_op; ++b)
      table(a, b) = std::lower_bound(kept.begin(), kept.end(), product(kept[a], kept[b])) - kept.begin();
  }
  for (long a = 0; a < n_op; ++a)
    for (long b = 0; b < n_op; ++b) {
      nda::matrix<ComplexType> miss = D[a] * D[b] - D[table(a, b)];
      utils::check(nda::frobenius_norm(miss) < 1e-2,
                   "irrep_partners: D(S) D(T) differs from D(ST) by {:.2e} for the operations {}, {}",
                   nda::frobenius_norm(miss), kept[a], kept[b]);
    }
  const long identity = detail::identity_element(table);

  // 3. user modes in the basis E: A_nm = <E_n|V_m> = (U† O)_nm
  const nda::matrix<ComplexType> A = nda::dagger(U) * O;
  const auto mode_norm = mode_norms(O);

  long n_partner = 0;
  for (auto const& irrep : detail::monomial_irreps(D, table)) {
    const long d = irrep.dim, n_copy = irrep.n_copy;
    // 4. projector on all copies of the irrep, Π = (d/|G|) Σ_g ψ(g)* D(g); its error is that of D
    nda::matrix<ComplexType> isotypic(n, n);
    isotypic() = ComplexType(0.0);
    for (long g = 0; g < n_op; ++g) isotypic += std::conj(irrep.character[g]) * D[g] * ComplexType(double(d) / double(n_op));
    const nda::matrix<ComplexType> isotypic_modes = isotypic * A;

    // 5. the best (H, χ)
    struct candidate_t {
      long n_rep = 0;
      bool real = false, used = false;
      std::vector<long> subgroup;
      std::vector<ComplexType> chi;
      detail::first_partners_t first;
    };
    std::optional<candidate_t> best;
    for (auto const& [H, chi] : irrep.inducers) {
      // k representatives = orbits of H × {1, transpose} = (1/(2|H|)) Σ_{S∈H} n_fixed(S)
      long fixed = 0;
      for (long h : H) fixed += n_fixed[kept[h]];
      utils::check(fixed % (2 * long(H.size())) == 0, "irrep_partners: n_fixed does not give an integer orbit count");
      candidate_t c;
      c.n_rep = fixed / (2 * long(H.size()));
      c.real = std::all_of(chi.begin(), chi.end(), [](ComplexType x) { return std::abs(x.imag()) < 1e-2; });
      c.used = std::any_of(result.irreps.begin(), result.irreps.end(), [&](irrep_partners_t const& p) {
        return std::equal(H.begin(), H.end(), p.subgroup.begin(), p.subgroup.end(),
                          [&](long h, long g) { return kept[h] == g; });
      });
      if (best and std::tuple(c.n_rep, not c.real, not c.used) > std::tuple(best->n_rep, not best->real, not best->used))
        continue;
      c.subgroup = H;
      c.chi = chi;
      // P_χ = (1/|H|) Σ_{S∈H} χ(S)* D(S); P_χ on the isotypic space spans the first partners of all copies
      nda::matrix<ComplexType> P(n, n);
      P() = ComplexType(0.0);
      for (long h = 0; h < long(H.size()); ++h) P += std::conj(chi[h]) * D[H[h]] / ComplexType(double(H.size()));
      c.first = detail::first_partners(nda::matrix<ComplexType>(P * isotypic_modes), mode_norm, n_copy);
      bool better = not best or
          std::tuple(c.n_rep, not c.real, not c.used) < std::tuple(best->n_rep, not best->real, not best->used);
      if (not better) {
        if (std::abs(c.first.overlap - best->first.overlap) > 1e-3 * best->first.overlap)
          better = c.first.overlap > best->first.overlap;
        else
          better = c.first.mode > best->first.mode;
      }
      if (better) best = std::move(c);
    }
    utils::check(best.has_value(), "irrep_partners: an irrep of dimension {} is induced from no subgroup", d);

    // 6. coset representatives T_i of H in G, T_0 = E
    std::vector<long> coset;
    std::set<long> covered;
    auto add_coset = [&](long g) {
      if (covered.count(g)) return;
      coset.push_back(g);
      for (long h : best->subgroup) covered.insert(table(g, h));
    };
    add_coset(identity);
    for (long g = 0; g < n_op; ++g) add_coset(g);
    utils::check(long(coset.size()) == d, "irrep_partners: {} cosets of a subgroup of index {}", coset.size(), d);

    // 7. partner(α, ·) = (U φ_α)^T and C(α, i, m) = <T_i φ_α|V_m> = [(D(T_i) φ_α)† A]_m
    irrep_partners_t p;
    p.dim = d;
    p.chi = best->chi;
    for (long h : best->subgroup) p.subgroup.push_back(kept[h]);
    nda::matrix<ComplexType> coefficients = U * best->first.phi;
    p.partner = nda::array<ComplexType, 2>(n_copy, n_mode);
    for (long a = 0; a < n_copy; ++a) p.partner(a, all) = coefficients(all, a);
    p.C = nda::array<ComplexType, 3>(n_copy, d, n_mode);
    for (long i = 0; i < d; ++i) {
      nda::matrix<ComplexType> phi_i = D[coset[i]] * best->first.phi;
      nda::matrix<ComplexType> C_i = nda::dagger(phi_i) * A;
      p.C(all, i, all) = C_i;
      p.coset.push_back(kept[coset[i]]);
    }
    n_partner += d * n_copy;
    result.irreps.push_back(std::move(p));
  }
  utils::check(n_partner == n, "irrep_partners: {} partners for a span of dimension {}", n_partner, n);
  return result;
}

std::vector<long> atom_map(nda::array<double, 2> const& R, nda::array<double, 1> const& t_cart,
                           nda::array<double, 2> const& pos, nda::array<int, 1> const& ids,
                           nda::array<double, 2> const& latt) {
  const long n_atom = pos.extent(0);
  nda::matrix<double> latt_inv(latt);
  nda::inverse3_in_place(latt_inv);  // r = Σ_i f_i a_i  <=>  f = r A^{-1}, A(i, :) = a_i
  std::vector<long> map(n_atom, -1);
  for (long kappa = 0; kappa < n_atom; ++kappa) {
    std::array<double, 3> r_rot = {0.0, 0.0, 0.0};
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) r_rot[a] += R(a, b) * pos(kappa, b);
      r_rot[a] += t_cart(a);
    }
    for (long k2 = 0; k2 < n_atom && map[kappa] < 0; ++k2) {
      if (ids(k2) != ids(kappa)) continue;
      double miss = 0.0;
      for (int i = 0; i < 3; ++i) {
        double f = 0.0;
        for (int a = 0; a < 3; ++a) f += (r_rot[a] - pos(k2, a)) * latt_inv(a, i);
        miss = std::max(miss, std::abs(f - std::round(f)));
      }
      if (miss < 1e-5) map[kappa] = k2;
    }
  }
  return map;
}

nda::array<ComplexType, 3> displacement_representation(nda::array<double, 3> const& R_cart,
                                                       nda::array<double, 2> const& t_cart,
                                                       nda::array<double, 2> const& pos,
                                                       nda::array<int, 1> const& ids,
                                                       nda::array<double, 2> const& latt) {
  const long n_op = R_cart.extent(0), n_atom = pos.extent(0);
  nda::array<ComplexType, 3> D(n_op, 3 * n_atom, 3 * n_atom);
  D() = ComplexType(0.0);
  for (long g = 0; g < n_op; ++g) {
    nda::array<double, 2> R = R_cart(g, nda::range::all, nda::range::all);
    const nda::array<double, 1> t = t_cart(g, nda::range::all);
    const auto map = atom_map(R, t, pos, ids, latt);
    for (long kappa = 0; kappa < n_atom; ++kappa) {
      utils::check(map[kappa] >= 0, "displacement_representation: operation {} does not map atom {} to an atom", g, kappa);
      for (int b2 = 0; b2 < 3; ++b2)
        for (int b = 0; b < 3; ++b) D(g, 3 * map[kappa] + b2, 3 * kappa + b) = R(b2, b);
    }
  }
  return D;
}

}  // namespace mf
