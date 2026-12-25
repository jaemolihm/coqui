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

#include <algorithm>
#include <functional>
#include <numbers>

#include "IO/app_loggers.h"
#include "mean_field/symmetry/irrep_partners.hpp"
#include "methods/SCF/born_charge_form.hpp"
#include "methods/SCF/lr_efield.hpp"
#include "methods/SCF/lr_partners.hpp"
#include "methods/SCF/tests/lr_source_case.hpp"
#include "nda/blas.hpp"
#include "numerics/imag_axes_ft/IAFT.hpp"
#include "numerics/imag_axes_ft/iaft_utils.hpp"

namespace bdft_tests {
using namespace methods;

namespace {

using field_t = nda::array<ComplexType, 3>;  // (k, nb, nb)

// A random invariant scalar field (a G or Σ'') with A(-k) = A(k)^T
field_t invariant_field(source_case& c) {
  const auto B = c.random_kernel(1);
  nda::array<ComplexType, 3> sum = nda::array<ComplexType, 3>::zeros(B.shape());
  for (long e = 0; e < long(c.ops.size()); ++e) sum += c.rotated(B, e);
  field_t out = c.bands(sum);
  out *= 1.0 / double(c.ops.size());
  return out;
}

// Random covariant fields V_m with S V_m = Σ_n D(S)(n, m) V_n for the real representation D and V_m(-k) = eta V_m(k)^T:
// V_m = 1/|G| Σ_S Σ_b D(S)(m, b) (S B_b)
std::vector<field_t> covariant_fields(source_case& c, nda::array<double, 3> const& D, int eta) {
  const long n_g = c.ops.size(), n = D.extent(1);
  std::vector<nda::array<ComplexType, 3>> B;
  for (long b = 0; b < n; ++b) B.push_back(c.random_kernel(eta));
  std::vector<field_t> V;
  for (long m = 0; m < n; ++m) {
    nda::array<ComplexType, 3> sum = nda::array<ComplexType, 3>::zeros(B[0].shape());
    for (long g = 0; g < n_g; ++g)
      for (long b = 0; b < n; ++b)
        if (D(g, m, b) != 0.0) sum += D(g, m, b) * c.rotated(B[b], g);
    V.push_back(c.bands(sum));
    V.back() *= 1.0 / double(n_g);
  }
  return V;
}

// (mode, 1, k, nb, nb), the layout of the sources of find_lr_partners and partner_source
nda::array<ComplexType, 5> stack(std::vector<field_t> const& V) {
  const long nk = V[0].extent(0), nb = V[0].extent(1);
  nda::array<ComplexType, 5> out(long(V.size()), 1, nk, nb, nb);
  for (long m = 0; m < long(V.size()); ++m) out(m, 0, nda::ellipsis{}) = V[m];
  return out;
}

double trace_of_chain(std::initializer_list<nda::matrix<ComplexType>> const& factors, ComplexType& out) {
  auto it = factors.begin();
  nda::matrix<ComplexType> P = *it;
  for (++it; it != factors.end(); ++it) P = nda::matrix<ComplexType>(P * *it);
  out = nda::trace(P);
  return std::abs(out);
}

struct group_case {
  std::string name;
  std::vector<utils::symm_op> ops;
  nda::array<double, 3> D;      // the Cartesian rotations of ops
  nda::array<double, 2> latt;   // lattice vectors as rows
  nda::array<double, 2> atoms;  // Cartesian positions, closed under ops: the origin (species 0) and species 1
  bool complex_chi;             // an irrep has a complex character
  long max_copies;
};

// The square lattice (crystal = Cartesian coordinates): C4v (2D irrep (x, y), partner x + iy with H = C4) and
// {E, mirror x <-> y} (x + y and z are two copies of A'). The hexagonal lattice: C3v (2D irrep (x, y), partner x + iy with
// H = C3). No operation of this H maps k to -k, so that the two orders of term 3 differ on the slots, and no other irrep
// carries x - iy, so that the symmetrization of the 3 x 3 tensor does not restore the missing order.
std::vector<group_case> group_cases() {
  auto c4v = c4v_symm_list();
  auto rotations = [](std::vector<utils::symm_op> const& ops) {
    nda::array<double, 3> R(long(ops.size()), 3, 3);
    for (long g = 0; g < long(ops.size()); ++g)
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) R(g, a, b) = ops[g].R(a, b);
    return R;
  };
  const nda::array<double, 2> square = nda::eye<double>(3);
  const nda::array<double, 2> square_atoms{{0, 0, 0}, {0.2, 0, 0}, {0, 0.2, 0}, {0.8, 0, 0}, {0, 0.8, 0}};
  const std::vector<utils::symm_op> cs{c4v[0], c4v[4]};
  // C3v of the hexagonal lattice a1 = (1, 0), a2 = (-1/2, sqrt(3)/2): C3, then C3 after the mirror x -> -x, whose crystal
  // matrix is M = ((-1, 1), (0, 1))
  const double c = -0.5, s = std::sqrt(3.0) / 2.0;
  const auto c3 = c3_symm_list();
  auto c3v = c3;
  nda::array<double, 3> c3v_rotations = nda::zeros<double>(6, 3, 3);
  const double M[3][3] = {{-1, 1, 0}, {0, 1, 0}, {0, 0, 1}};
  for (long g = 0; g < 3; ++g) {
    const double cg = g == 0 ? 1.0 : c, sg = g == 0 ? 0.0 : (g == 1 ? s : -s);
    for (long mirrored = 0; mirrored < 2; ++mirrored) {
      const double mx = mirrored ? -1.0 : 1.0;
      c3v_rotations(3 * mirrored + g, 0, 0) = mx * cg;
      c3v_rotations(3 * mirrored + g, 0, 1) = -sg;
      c3v_rotations(3 * mirrored + g, 1, 0) = mx * sg;
      c3v_rotations(3 * mirrored + g, 1, 1) = cg;
      c3v_rotations(3 * mirrored + g, 2, 2) = 1.0;
    }
    utils::symm_op op = c3[g];
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) {
        op.R(a, b) = c3[g].R(a, 0) * M[0][b] + c3[g].R(a, 1) * M[1][b] + c3[g].R(a, 2) * M[2][b];
        // M is its own inverse: (R M)^-1 = M R^-1
        op.Rinv(a, b) = M[a][0] * c3[g].Rinv(0, b) + M[a][1] * c3[g].Rinv(1, b) + M[a][2] * c3[g].Rinv(2, b);
      }
    c3v.push_back(op);
  }
  const nda::array<double, 2> hexagonal{{1, 0, 0}, {c, s, 0}, {0, 0, 1}};
  const nda::array<double, 2> hexagonal_atoms{{0, 0, 0}, {0, 0.2, 0}, {0.2 * s, 0.2 * c, 0}, {-0.2 * s, 0.2 * c, 0}};
  return {group_case{"C4v", c4v, rotations(c4v), square, square_atoms, true, 1},
          group_case{"Cs", cs, rotations(cs), square, square_atoms, false, 2},
          group_case{"C3v", c3v, c3v_rotations, hexagonal, hexagonal_atoms, true, 1}};
}

nda::array<double, 1> slot_weights(response_stars const& stars) {
  const long nr = stars.k.representatives.size(), nk = stars.k.rep.size();
  nda::array<double, 1> w(nr);
  for (long r = 0; r < nr; ++r) w(r) = double(stars.k.star_size[stars.k.representatives[r]]) / double(nk);
  return w;
}

}  // namespace

// Compare chi2 terms 2 and 3 (contract_efield_terms on one complex partner per irrep copy, on the slots of its subgroup,
// rebuilt and symmetrized) with the three real directions summed here over every k, with one order of the vertices and no
// reflection of iω, on random covariant v(iω), G, G' = -GBG and Σ''. Round-off: 1e-10.
TEST_CASE("lr_efield_partner_tensors", "[lr_efield]") {
  imag_axes_ft::IAFT FT(10.0, 3.0, imag_axes_ft::dlr_basis);
  const long nw = FT.nw_f();
  const auto minus_w = imag_axes_ft::minus_w_indices(FT, imag_axes_ft::fermion);
  const double spin = 2.0, volume = 3.0;
  for (auto const& g : group_cases()) {
    source_case c(g.ops, 4);
    auto& mpi = *c.thc.context;
    const long nk = 16, nb = nk, n_dir = 3;
    auto const& D = g.D;
    // 1. fields on every k: G, B, Σ'' invariant at each frequency; v_a(-iω) = v_a(iω)†
    std::vector<field_t> G, B, S2;
    std::vector<std::vector<field_t>> v(nw);
    for (long n = 0; n < nw; ++n) {
      G.push_back(invariant_field(c));
      B.push_back(invariant_field(c));
      S2.push_back(invariant_field(c));
      if (n < minus_w(n)) v[n] = covariant_fields(c, D, -1);
    }
    for (long n = 0; n < nw; ++n)
      if (v[n].empty()) {
        utils::check(!v[minus_w(n)].empty(), "lr_efield_partner_tensors: a frequency without partner");
        for (auto const& x : v[minus_w(n)]) {
          v[n].emplace_back(x.shape());
          for (long k = 0; k < nk; ++k) v[n].back()(k, nda::ellipsis{}) = nda::dagger(x(k, nda::ellipsis{}));
        }
      }
    // 2. reference: T_ab = 1/(4Ω) (1/β) Σ_n spin Σ_k w_k {tr[v_a G' v_b G'] + tr[Σ'' G v_a G v_b G]}, chi = (T + T^T)/2
    nda::array<ComplexType, 2> T2 = nda::zeros<ComplexType>(n_dir, n_dir), T3 = T2;
    for (long a = 0; a < n_dir; ++a)
      for (long b = 0; b < n_dir; ++b) {
        nda::array<ComplexType, 2> t2 = nda::zeros<ComplexType>(nw, 1), t3 = t2;
        for (long n = 0; n < nw; ++n)
          for (long k = 0; k < nk; ++k) {
            nda::matrix<ComplexType> Gk = G[n](k, nda::ellipsis{}), Bk = B[n](k, nda::ellipsis{}),
                                     Sk = S2[n](k, nda::ellipsis{}), va = v[n][a](k, nda::ellipsis{}),
                                     vb = v[n][b](k, nda::ellipsis{});
            nda::matrix<ComplexType> Gp = -1.0 * nda::matrix<ComplexType>(nda::matrix<ComplexType>(Gk * Bk) * Gk);
            ComplexType x2, x3;
            trace_of_chain({va, Gp, vb, Gp}, x2);
            trace_of_chain({Sk, Gk, va, Gk, vb, Gk}, x3);
            t2(n, 0) += spin / double(nk) * x2;
            t3(n, 0) += spin / double(nk) * x3;
          }
        T2(a, b) = imag_axes_ft::matsubara_sum(FT, t2, imag_axes_ft::fermion, true) / (4.0 * volume);
        T3(a, b) = imag_axes_ft::matsubara_sum(FT, t3, imag_axes_ft::fermion, true) / (4.0 * volume);
      }
    // 3. partners: the finder on the three directions at one frequency, then the contraction per irrep
    auto set = find_lr_partners(mpi, c.stars(g.ops), stack(v[0]));
    REQUIRE(set.eta == -1);
    REQUIRE(set.max_defect < 1e-6);
    bool complex_chi = false;
    long max_copies = 0;
    std::vector<nda::array<ComplexType, 2>> blocks2, blocks3;
    for (long r = 0; r < long(set.irreps.size()); ++r) {
      auto const& p = set.irreps[r];
      for (auto x : p.chi) complex_chi = complex_chi || std::abs(x.imag()) > 0.5;
      const long n_copy = p.partner.extent(0);
      max_copies = std::max(max_copies, n_copy);
      auto H_stars = c.stars(set.subgroup_operations(r));
      const long nr = H_stars->k.representatives.size();
      REQUIRE(nr < nk);
      auto make = [&](long n_w, long n_k) {
        return math::shm::make_shared_array<nda::array_view<ComplexType, 5>>(mpi, {n_w, 1, n_k, nb, nb});
      };
      auto sG = make(nw, nk), sB = make(nw, nr), sS2 = make(nw, nr);
      std::vector<decltype(sB)> sv;
      for (long a = 0; a < n_copy; ++a) sv.push_back(make(nw, nr));
      for (long n = 0; n < nw; ++n) {
        const auto V = stack(v[n]);
        for (long a = 0; a < n_copy; ++a) {
          auto slots = math::shm::make_shared_array<nda::array_view<ComplexType, 4>>(mpi, {1, nr, nb, nb});
          const auto error = partner_source(mpi, set, r, p.partner(a, nda::range::all), set.eta, *H_stars, V, slots);
          REQUIRE(error.worst_k < 1e-10);
          if (mpi.node_comm.root()) sv[a].local()(n, 0, nda::ellipsis{}) = slots.local()(0, nda::ellipsis{});
        }
        if (mpi.node_comm.root()) {
          sG.local()(n, 0, nda::ellipsis{}) = G[n];
          for (long s = 0; s < nr; ++s) {
            const long k = H_stars->k.representatives[s];
            sB.local()(n, 0, s, nda::range::all, nda::range::all) = B[n](k, nda::ellipsis{});
            sS2.local()(n, 0, s, nda::range::all, nda::range::all) = S2[n](k, nda::ellipsis{});
          }
        }
      }
      mpi.node_comm.barrier();
      std::vector<sArray_t<Array_view_5D_t> const*> sv_ptrs;
      for (auto const& x : sv) sv_ptrs.push_back(&x);
      const auto terms = contract_efield_terms(mpi, FT, sG, sB, sv_ptrs, sS2, slot_weights(*H_stars), spin, volume,
                                               H_stars.get());
      blocks2.push_back(terms.chi2_vGpvGp);
      blocks3.push_back(terms.chi2_Sigma2);
    }
    REQUIRE(complex_chi == g.complex_chi);
    REQUIRE(max_copies == g.max_copies);
    // 4. compare the symmetrized 3 x 3
    double offdiagonal = 0.0;
    std::array<double, 2> error{};
    int i = 0;
    for (auto const& [ref, blocks] : {std::pair{T2, blocks2}, std::pair{T3, blocks3}}) {
      const auto T = rebuild_form(set, blocks);
      double num = 0, den = 0;
      for (long a = 0; a < n_dir; ++a)
        for (long b = 0; b < n_dir; ++b) {
          const ComplexType chi = 0.5 * (ref(a, b) + ref(b, a));
          num += std::norm(0.5 * (T(a, b) + T(b, a)) - chi);
          den += std::norm(chi);
          if (a != b) offdiagonal = std::max(offdiagonal, std::abs(chi) / std::abs(ref(a, a)));
        }
      error[i++] = std::sqrt(num / den);
    }
    app_log(1, "lr_efield_partner_tensors {}: term 2 {:.3e}, term 3 {:.3e}, largest |offdiagonal/diagonal| {:.3e}",
            g.name, error[0], error[1], offdiagonal);
    REQUIRE(error[0] < 1e-10);
    REQUIRE(error[1] < 1e-10);
    // two copies in one irrep couple: the off-diagonal elements that need pairs of copies are tested
    if (g.max_copies > 1) REQUIRE(offdiagonal > 1e-3);
  }
}

// Compare the electronic Born charges of add_partner_born_charge (vertex traces of one partner per irrep copy on the slots
// of its subgroup) with -spin Σ_k w_k tr[g_κβ ΔDm_a] over every k, for random covariant vertices of atoms of which the
// group permutes some and random covariant ΔDm_a; vertex_trace_defect must be round-off with the atom maps and of order
// one without them (every atom mapped to itself). Round-off: 1e-10.
TEST_CASE("lr_efield_partner_born_charges", "[lr_efield]") {
  const double spin = 2.0;
  for (auto const& g : group_cases()) {
    const long n_atom = g.atoms.extent(0), n_disp = 3 * n_atom;
    nda::array<int, 1> ids(n_atom);
    ids() = 1;
    ids(0) = 0;
    source_case c(g.ops, 4);
    auto& mpi = *c.thc.context;
    const long nk = 16, nb = nk;
    auto const& D = g.D;
    const auto D_ph = mf::displacement_representation(D, nda::array<double, 2>(nda::zeros<double>(D.extent(0), 3)),
                                                      g.atoms, ids, g.latt);
    nda::array<double, 3> D_ph_re(D_ph.shape());
    for (long s = 0; s < D_ph.size(); ++s) D_ph_re.data()[s] = D_ph.data()[s].real();
    const auto v = covariant_fields(c, D, -1), dDm = covariant_fields(c, D, 1), vertex = covariant_fields(c, D_ph_re, 1);
    // 1. reference on every k
    nda::array<ComplexType, 3> Z_ref = nda::zeros<ComplexType>(n_atom, 3, 3), Z = Z_ref;
    for (long n = 0; n < n_disp; ++n)
      for (long a = 0; a < 3; ++a)
        for (long k = 0; k < nk; ++k)
          for (long i = 0; i < nb; ++i)
            for (long j = 0; j < nb; ++j) Z_ref(n / 3, a, n % 3) -= spin / double(nk) * vertex[n](k, i, j) * dDm[a](k, j, i);
    // 2. partners of v, the law of the response with eta = +1
    auto set = find_lr_partners(mpi, c.stars(g.ops), stack(v));
    const auto V = stack(dDm);
    double worst_defect = 0.0, smallest_wrong = 1.0;
    for (long r = 0; r < long(set.irreps.size()); ++r) {
      auto const& p = set.irreps[r];
      auto H_stars = c.stars(set.subgroup_operations(r));
      const long nr = H_stars->k.representatives.size(), n_h = p.subgroup.size();
      const auto w = slot_weights(*H_stars);
      nda::array<ComplexType, 3> D_H(n_h, n_disp, n_disp), D_fixed = nda::zeros<ComplexType>(n_h, n_disp, n_disp);
      for (long h = 0; h < n_h; ++h) {
        D_H(h, nda::ellipsis{}) = D_ph(p.subgroup[h], nda::ellipsis{});
        for (long n = 0; n < n_disp; ++n)
          for (int b = 0; b < 3; ++b) D_fixed(h, 3 * (n / 3) + b, n) = D(p.subgroup[h], b, n % 3);
      }
      const star_character character{p.chi, 1};
      for (long alpha = 0; alpha < p.partner.extent(0); ++alpha) {
        auto slots = math::shm::make_shared_array<nda::array_view<ComplexType, 4>>(mpi, {1, nr, nb, nb});
        partner_source(mpi, set, r, p.partner(alpha, nda::range::all), 1, *H_stars, V, slots);
        nda::array<ComplexType, 2> t_nr = nda::zeros<ComplexType>(n_disp, nr);
        nda::array<ComplexType, 1> t_n = nda::zeros<ComplexType>(n_disp);
        for (long n = 0; n < n_disp; ++n)
          for (long s = 0; s < nr; ++s) {
            const long k = H_stars->k.representatives[s];
            for (long i = 0; i < nb; ++i)
              for (long j = 0; j < nb; ++j) t_nr(n, s) += vertex[n](k, i, j) * slots.local()(0, s, j, i);
            t_n(n) += w(s) * t_nr(n, s);
          }
        add_partner_born_charge(p, alpha, D_ph, t_n, spin, Z);
        worst_defect = std::max(worst_defect, vertex_trace_defect(*H_stars, character, D_H, t_nr, w));
        // (an irrep with a trivial little group at every k has no defect to find)
        if (n_h > 1) smallest_wrong = std::min(smallest_wrong, vertex_trace_defect(*H_stars, character, D_fixed, t_nr, w));
      }
    }
    double diff2 = 0.0, ref2 = 0.0;
    for (long i = 0; i < Z.size(); ++i) {
      diff2 += std::norm(Z.data()[i] - Z_ref.data()[i]);
      ref2 += std::norm(Z_ref.data()[i]);
    }
    const double error = std::sqrt(diff2 / ref2);
    app_log(1, "lr_efield_partner_born_charges {}: Z {:.3e}, vertex trace defect {:.3e}, with every atom mapped to itself {:.3e}",
            g.name, error, worst_defect, smallest_wrong);
    REQUIRE(error < 1e-10);
    REQUIRE(worst_defect < 1e-10);
    REQUIRE(smallest_wrong > 1e-2);
  }
}

// Compare what partner_source reports for a source with transpose parity -1 and an error E added at one k point with its
// value: at a k with a trivial little group the average over its star of N members keeps E/N, so the relative error there
// is (1 - 1/N) ||E|| / ||phi(k)|| and Σ_i ||g_i^-1 phi(i) - phi_avg||^2 = (1 - 1/N) ||E||^2. Round-off: 1e-12.
TEST_CASE("lr_efield_partner_source_error", "[lr_efield]") {
  auto const g = group_cases()[1];  // {E, mirror}
  source_case c(g.ops, 4);
  auto& mpi = *c.thc.context;
  const long nk = 16, nb = nk;
  auto v = covariant_fields(c, g.D, -1);
  auto set = find_lr_partners(mpi, c.stars(g.ops), stack(v));
  long r = 0;
  while (long(set.irreps[r].subgroup.size()) != long(g.ops.size())) ++r;
  auto const& p = set.irreps[r];
  auto H_stars = c.stars(set.subgroup_operations(r));
  const long nr = H_stars->k.representatives.size();
  long slot = 0;
  while (H_stars->k.star_size[H_stars->k.representatives[slot]] != 2 * long(g.ops.size())) ++slot;
  const long k0 = H_stars->k.representatives[slot];
  const double N = 2.0 * double(g.ops.size());
  // E added at k0 to the direction with the largest coefficient in the partner
  std::normal_distribution<double> dist;
  nda::array<ComplexType, 2> E(nb, nb);
  for (auto& x : E) x = 1e-3 * ComplexType(dist(c.gen), dist(c.gen));
  auto coefficients = nda::make_regular(p.partner(0, nda::range::all));
  long direction = 0;
  for (long m = 1; m < 3; ++m)
    if (std::abs(coefficients(m)) > std::abs(coefficients(direction))) direction = m;
  v[direction](k0, nda::range::all, nda::range::all) += E;
  auto slots = math::shm::make_shared_array<nda::array_view<ComplexType, 4>>(mpi, {1, nr, nb, nb});
  const auto error = partner_source(mpi, set, r, coefficients, -1, *H_stars, stack(v), slots);
  const double e = std::abs(coefficients(direction)) * nda::frobenius_norm(E);
  double phi2_k0 = 0.0, phi2 = 0.0;
  for (long k = 0; k < nk; ++k) {
    nda::array<ComplexType, 2> phi = nda::array<ComplexType, 2>::zeros({nb, nb});
    for (long m = 0; m < 3; ++m) phi += coefficients(m) * v[m](k, nda::ellipsis{});
    const double norm2 = std::pow(nda::frobenius_norm(phi), 2);
    phi2 += norm2;
    if (k == k0) phi2_k0 = norm2;
  }
  const double worst = (1.0 - 1.0 / N) * e / std::sqrt(phi2_k0);
  const double all = std::sqrt((1.0 - 1.0 / N) / phi2) * e;
  app_log(1, "lr_efield_partner_source_error: worst {:.6e} (expected {:.6e}) at k {} ({}), all {:.6e} (expected {:.6e})",
          error.worst_k, worst, error.ik, k0, error.all_k, all);
  REQUIRE(worst > 1e-5);
  REQUIRE(error.ik == k0);
  REQUIRE(std::abs(error.worst_k - worst) < 1e-12);
  REQUIRE(std::abs(error.all_k - all) < 1e-12);
}

}  // namespace bdft_tests
