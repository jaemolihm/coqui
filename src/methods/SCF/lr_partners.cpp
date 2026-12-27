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

#include "methods/SCF/lr_partners.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "IO/app_loggers.h"
#include "mean_field/MF.hpp"
#include "mean_field/symmetry/unfold_bz.h"
#include "methods/scr_coulomb/scr_coulomb_t.h"
#include "methods/SCF/lr_star_W.hpp"
#include "methods/SCF/lr_hessian.hpp"
#include "methods/SCF/lr_run_inputs.hpp"
#include "methods/tools/chkpt_utils.h"
#include "nda/blas.hpp"
#include "utilities/check.hpp"
#include "utilities/kpoint_utils.hpp"
#include "utilities/lr_utils.hpp"

namespace methods {

namespace {

/// A source operation whose residual r(S), or a transpose parity whose residual, reaches this is not used
constexpr double covariance_limit = 1e-4;
/// log_source_symmetry_error warns above this relative error of a source at one k point
constexpr double source_error_warning = 1e-7;

/**
 * The group G x {1, Θ} of the operations of response stars, the element h = (g, θ) at the index g + θ n_g, and the split
 * of a k star into its members and the stabilizer of its representative. Built by source_overlaps and
 * make_partner_rotation.
 */
struct magnetic_star_group {
  mesh_stars const& k;
  decltype(utils::symm_product_table(std::vector<utils::symm_op>{})) product;
  long n_g, n_h;

  explicit magnetic_star_group(response_stars const& stars)
    : k(stars.k), product(utils::symm_product_table(stars.operations)), n_g(stars.operations.size()), n_h(2 * n_g) {}

  /// a∘b, b first
  long compose(long a, long b) const { return product(a % n_g, b % n_g) + ((a / n_g) ^ (b / n_g)) * n_g; }
  /// the element that maps the representative to the member i (i >= nk: a stabilizer mapping)
  long element(long i) const { return k.operation[i] + (k.anti[i] ? n_g : 0); }

  /// {members of the star of `slot`, stabilizer of its representative, the identity first}: every element once as m∘s
  std::pair<std::vector<long>, std::vector<long>> decomposition(long slot) const {
    const long nk = k.rep.size(), k0 = k.representatives[slot];
    std::vector<long> members, stabilizer{k0};
    for (long i = 0; i < nk; ++i)
      if (k.slot[i] == slot) members.push_back(i);
    for (long i = nk; i < long(k.target.size()); ++i)
      if (k.target[i] == k0) stabilizer.push_back(i);
    return {std::move(members), std::move(stabilizer)};
  }
};

}  // namespace

lr_source_overlaps source_overlaps(utils::mpi_context_t<mpi3::communicator>& mpi, response_stars const& stars,
                                   nda::array_const_view<ComplexType, 5> V_mskij) {
  auto const& k = stars.k;
  const magnetic_star_group group(stars);
  const long n_g = group.n_g, n_h = group.n_h, nk = k.rep.size(), nr = k.representatives.size();
  const long n_mode = V_mskij.extent(0), ns = V_mskij.extent(1), nb = V_mskij.extent(3);
  utils::check(V_mskij.extent(2) == nk && nb == stars.sewing_right.shape()[1] && V_mskij.extent(4) == nb,
               "find_lr_partners: the sources are ({}, {}, {}, {}, {}), expected every k of the mesh ({}) and {} bands",
               n_mode, ns, V_mskij.extent(2), nb, V_mskij.extent(4), nk, stars.sewing_right.shape()[1]);
  const auto trivial = stars.invariant_character();
  lr_source_overlaps overlaps{nda::array<ComplexType, 3>::zeros({n_g + 1, n_mode, n_mode}), std::vector<long>(n_g, 0)};
  nda::array<double, 1> fixed = nda::zeros<double>(n_h);
  nda::array<ComplexType, 4> frame_tensor(mpi.comm.rank() < nr ? n_h : 0, n_mode, ns, nb * nb);  // ranks with a representative
  nda::array<ComplexType, 2> at_member(nb, nb), at_k0(nb, nb), tmp(nb, nb), T(n_mode, n_mode);
  auto all = nda::range::all;
  for (long slot = mpi.comm.rank(); slot < nr; slot += mpi.comm.size()) {
    // 1. members i = g_i k0 of the star, and the stabilizer of k0 (the identity is the mapping of k0 to itself)
    const auto [members, stabilizer] = group.decomposition(slot);
    utils::check(long(members.size() * stabilizer.size()) == n_h, "find_lr_partners: {} members and {} stabilizers of a star of {} elements",
                 members.size(), stabilizer.size(), n_h);
    // 2. Ṽ_m(g_i∘s; k0) = s⁻¹ (g_i⁻¹ V_m(i))
    std::vector<long> point(n_h, -1);
    for (long i : members)
      for (long s : stabilizer) point[group.compose(group.element(i), group.element(s))] = i;
    utils::check(std::all_of(point.begin(), point.end(), [](long p) { return p >= 0; }),
                 "find_lr_partners: the members and stabilizers of a star do not give every operation once");
    for (long i : members)
      for (long m = 0; m < n_mode; ++m)
        for (long is = 0; is < ns; ++is) {
          at_member = V_mskij(m, is, i, all, all);
          nda::array<ComplexType, 2> image(nb, nb);
          stars.rotate_back(i, trivial, at_member, image, tmp);
          for (long s : stabilizer) {
            stars.rotate_back(s, trivial, image, at_k0, tmp);
            frame_tensor(group.compose(group.element(i), group.element(s)), m, is, all) = nda::reshape(at_k0, std::array<long, 1>{nb * nb});
          }
        }
    // 3. e = S_e for e < n_g and Θ = (identity, 1) for e = n_g, the identity being operation 0 of the stars:
    //    <V_m|e V_n> += 1/|stab| Σ_h <Ṽ_m(e∘h), Ṽ_n(h)>, and the number of points fixed by e: Σ_h [e h k0 = h k0] / |stab|
    for (long e = 0; e <= n_g; ++e) {
      T() = ComplexType(0.0);
      for (long h = 0; h < n_h; ++h) {
        auto A = nda::reshape(frame_tensor(h, nda::ellipsis{}), std::array<long, 2>{n_mode, ns * nb * nb});
        auto B = nda::reshape(frame_tensor(group.compose(e, h), nda::ellipsis{}), std::array<long, 2>{n_mode, ns * nb * nb});
        nda::blas::gemm(ComplexType(1), A, nda::dagger(B), ComplexType(1), T);  // T(n, m) = <Ṽ_m(e∘h)|Ṽ_n(h)>
      }
      for (long m = 0; m < n_mode; ++m)
        for (long n = 0; n < n_mode; ++n) overlaps.M(e, m, n) += T(n, m) / double(stabilizer.size());
    }
    for (long e = 0; e < n_h; ++e)
      for (long h = 0; h < n_h; ++h) fixed(e) += double(point[group.compose(e, h)] == point[h]) / double(stabilizer.size());
  }
  mpi.comm.all_reduce_in_place_n(overlaps.M.data(), overlaps.M.size(), std::plus<>{});
  mpi.comm.all_reduce_in_place_n(fixed.data(), fixed.size(), std::plus<>{});
  for (long g = 0; g < n_g; ++g) overlaps.n_fixed[g] = std::lround(fixed(g) + fixed(g + n_g));
  return overlaps;
}

/// S k = k Rinv (crystal rows)
static std::array<double, 3> operation_image(utils::symm_op const& op, std::array<double, 3> const& k) {
  std::array<double, 3> out{};
  for (int a = 0; a < 3; ++a) out[a] = k[0] * op.Rinv(0, a) + k[1] * op.Rinv(1, a) + k[2] * op.Rinv(2, a);
  return out;
}

std::vector<long> mesh_operations(nda::array<double, 2> const& kpts_crys, std::vector<utils::symm_op> const& ops,
                                  std::array<double, 3> const& Q) {
  std::vector<long> out;
  for (long g = 0; g < long(ops.size()); ++g) {
    auto const& op = ops[g];
    const auto SQ = operation_image(op, Q);
    bool keeps = utils::is_q_gamma(nda::array<double, 1>{SQ[0] - Q[0], SQ[1] - Q[1], SQ[2] - Q[2]});
    for (long i = 0; keeps && i < kpts_crys.extent(0); ++i) {
      const auto Sk = operation_image(op, {kpts_crys(i, 0), kpts_crys(i, 1), kpts_crys(i, 2)});
      keeps = utils::find_kpoint(kpts_crys, Sk[0], Sk[1], Sk[2], 1e-8) >= 0;
    }
    if (keeps) out.push_back(g);
  }
  return out;
}

/// The operations `indices` of `ops`, in that order (those of mesh_operations)
static std::vector<utils::symm_op> select_operations(std::vector<utils::symm_op> const& ops, std::vector<long> const& indices) {
  std::vector<utils::symm_op> out;
  for (long g : indices) out.push_back(ops[g]);
  return out;
}

/**
 * The difference of two k mesh points that Q is within 1e-6 of (the tolerance of the full-BZ solve), in the same
 * reciprocal cell as Q, or nothing if Q is not on the mesh. The stars compare k points to 1e-8, so a Q typed with a few
 * digits must be replaced before they are built. Called by partner_path_ineligible_reason and run_lr_partners.
 */
static std::optional<std::array<double, 3>> mesh_difference(nda::array<double, 2> const& kpts_crys,
                                                            std::array<double, 3> const& Q) {
  const long j = utils::find_kpoint(kpts_crys, kpts_crys(0, 0) + Q[0], kpts_crys(0, 1) + Q[1], kpts_crys(0, 2) + Q[2]);
  if (j < 0) return std::nullopt;
  std::array<double, 3> out{};
  for (int a = 0; a < 3; ++a) {
    // Q = k_j - k_0 + G + residual
    const double d = kpts_crys(0, a) + Q[a] - kpts_crys(j, a);
    out[a] = Q[a] - (d - std::round(d));
  }
  return out;
}

namespace {

/**
 * The common transpose parity η of the sources, ΔV(-k-Q) = η ΔV(k)^T, from <ΔV_m|Θ ΔV_m>: +1 or -1, or 0 if the
 * rms of ‖Θ ΔV_m - η ΔV_m‖ / ‖ΔV_m‖ reaches 1e-4 for both, or if all sources vanish. Called by find_lr_partners.
 */
int transpose_parity(lr_source_overlaps const& overlaps) {
  // η from ‖Θ ΔV_m - η ΔV_m‖² / ‖ΔV_m‖² = 2 - 2η Re<ΔV_m|Θ ΔV_m> / <ΔV_m|ΔV_m>, rms over the sources
  const long n_g = overlaps.M.extent(0) - 1, n_mode = overlaps.M.extent(1);
  const auto norm = mf::mode_norms(nda::matrix<ComplexType>(overlaps.M(0, nda::ellipsis{})));
  const long n_nonzero = n_mode - std::count(norm.begin(), norm.end(), 0.0);
  int parity = 0;  // stays 0 if all sources vanish
  for (int eta : {1, -1}) {
    double miss = 0.0;
    for (long m = 0; m < n_mode; ++m)
      if (norm[m] > 0.0) miss += 2.0 - 2.0 * double(eta) * overlaps.M(n_g, m, m).real() / (norm[m] * norm[m]);
    if (miss < covariance_limit * covariance_limit * double(n_nonzero)) parity = eta;
  }
  return parity;
}

/**
 * The partner set of the sources with the overlaps S_gmn(g, m, n) = <ΔV_m|S_g ΔV_n> of the operations of `group` and the
 * transpose parity `eta`: the global root runs mf::find_irrep_partners, logs the irreps, and broadcasts. With eta = 0
 * `irreps` is empty. Called by find_lr_partners. Collective on mpi.comm.
 *
 * @param n_fixed - [INPUT] lr_source_overlaps::n_fixed
 */
lr_partner_set partners_from_overlaps(utils::mpi_context_t<mpi3::communicator>& mpi, std::unique_ptr<response_stars> group,
                                      nda::array_const_view<ComplexType, 3> S_gmn, std::vector<long> const& n_fixed, int eta) {
  lr_partner_set set;
  set.group = std::move(group);
  set.eta = eta;
  set.overlaps = S_gmn;
  if (eta == 0) return set;
  auto const& ops = set.group->operations;
  const long n_g = ops.size(), n_mode = S_gmn.extent(1);
  const auto product = utils::symm_product_table(ops);
  // 1. the finder on the root, with the overlaps of the spatial operations (operation 0 is the identity)
  if (mpi.comm.root()) {
    const auto norm = mf::mode_norms(nda::matrix<ComplexType>(S_gmn(0, nda::ellipsis{})));
    auto result = mf::find_irrep_partners(S_gmn, product, n_fixed, covariance_limit);
    set.irreps = std::move(result.irreps);
    set.operations = std::move(result.operations);
    double max_dropped = 0.0;
    for (long g = 0; g < n_g; ++g) {
      if (std::binary_search(set.operations.begin(), set.operations.end(), g))
        set.max_defect = std::max(set.max_defect, result.residual[g]);
      else
        max_dropped = std::max(max_dropped, result.residual[g]);
    }
    long n = 0;
    for (auto const& p : set.irreps) n += p.dim * p.partner.extent(0);
    const long n_kept = set.operations.size();
    app_log(1, "Irrep partners: {} modes spanning {} dimensions; {} of {} operations in use, largest residual {:.2e}",
            n_mode, n, n_kept, n_g, set.max_defect);
    if (n_kept < n_g)
      app_warning("Irrep partners: {} of {} operations are not used: the sources break them by up to {:.1e} (limit {:.0e}); "
                  "more solves on more k points, same result.", n_g - n_kept, n_g, max_dropped, covariance_limit);
    // ‖V_m - Σ C T φ‖² = ‖V_m‖² - Σ |C(α,i,m)|², the T_i φ_α being orthonormal: what the dropped directions lose.
    // A difference of squares, resolved to about 1e-8.
    double mode_error = 0.0;
    for (long m = 0; m < n_mode; ++m) {
      if (norm[m] == 0.0) continue;
      double kept = 0.0;
      for (auto const& p : set.irreps)
        for (long a = 0; a < p.C.extent(0); ++a)
          for (long i = 0; i < p.C.extent(1); ++i) kept += std::norm(p.C(a, i, m));
      mode_error = std::max(mode_error, std::sqrt(std::max(0.0, 1.0 - kept / (norm[m] * norm[m]))));
    }
    app_log(1, "Irrep partners: largest relative error of the modes rebuilt from the partners {:.1e}", mode_error);
    for (auto const& p : set.irreps) {
      long fixed = 0;
      for (long g : p.subgroup) fixed += n_fixed[g];
      std::string chi;
      for (auto c : p.chi) chi += fmt::format(" ({:.3f},{:.3f})", c.real(), c.imag());
      app_log(1, "Irrep partners: irrep of dimension {}, {} copies, |H| = {}, {} k representatives, chi ={}", p.dim,
              p.partner.extent(0), p.subgroup.size(), fixed / (2 * long(p.subgroup.size())), chi);
    }
  }
  // 2. broadcast
  auto broadcast_vector = [&](auto& v) {
    long size = v.size();
    mpi.comm.broadcast_n(&size, 1, 0);
    v.resize(size);
    mpi.comm.broadcast_n(v.data(), size, 0);
  };
  auto broadcast_array = [&](auto& a) {
    auto shape = a.shape();
    mpi.comm.broadcast_n(shape.data(), shape.size(), 0);
    a.resize(shape);
    mpi.comm.broadcast_n(a.data(), a.size(), 0);
  };
  mpi.comm.broadcast_n(&set.max_defect, 1, 0);
  broadcast_vector(set.operations);
  long n_irrep = set.irreps.size();
  mpi.comm.broadcast_n(&n_irrep, 1, 0);
  set.irreps.resize(n_irrep);
  for (auto& p : set.irreps) {
    mpi.comm.broadcast_n(&p.dim, 1, 0);
    broadcast_vector(p.subgroup);
    broadcast_vector(p.chi);
    broadcast_vector(p.coset);
    broadcast_array(p.partner);
    broadcast_array(p.C);
  }
  return set;
}

}  // namespace

std::unique_ptr<response_stars> parent_response_stars(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& thc,
                                                      std::vector<utils::symm_op> const& parent_ops) {
  const std::array<double, 3> Q{0.0, 0.0, 0.0};
  const auto ops = select_operations(parent_ops,
                                     mesh_operations(nda::array<double, 2>(thc.MF()->kpts_crystal()), parent_ops, Q));
  auto parent = thc.MF()->parent_mf();
  utils::check(parent != nullptr, "parent_response_stars: the mean field is not a full-BZ view");
  std::vector<long> seed_k(parent->nkpts_ibz()), seed_q(parent->nqpts_ibz());
  std::iota(seed_k.begin(), seed_k.end(), 0L);
  std::iota(seed_q.begin(), seed_q.end(), 0L);
  return std::make_unique<response_stars>(thc, ops, Q, seed_k, seed_q);
}

lr_partner_set trivial_partners(long n_mode) {
  mf::irrep_partners_t p;
  p.dim = 1;
  p.subgroup = {0};
  p.chi = {1.0};
  p.coset = {0};
  p.partner = nda::array<ComplexType, 2>::zeros({n_mode, n_mode});
  p.C = nda::array<ComplexType, 3>::zeros({n_mode, 1, n_mode});
  for (long m = 0; m < n_mode; ++m) p.partner(m, m) = p.C(m, 0, m) = 1.0;
  lr_partner_set set;
  set.irreps = {std::move(p)};
  set.operations = {0};
  return set;
}

lr_partner_set find_lr_partners(utils::mpi_context_t<mpi3::communicator>& mpi, std::unique_ptr<response_stars> group,
                                nda::array_const_view<ComplexType, 5> DeltaH0_mskij) {
  const auto overlaps = source_overlaps(mpi, *group, DeltaH0_mskij);
  const long n_g = group->operations.size();
  return partners_from_overlaps(mpi, std::move(group), overlaps.M(nda::range(0, n_g), nda::range::all, nda::range::all),
                                overlaps.n_fixed, transpose_parity(overlaps));
}

lr_partner_set find_field_phonon_partners(utils::mpi_context_t<mpi3::communicator>& mpi, std::unique_ptr<response_stars> group,
                                          nda::array_const_view<ComplexType, 5> V_mskij,
                                          nda::array_const_view<ComplexType, 5> g_mskij) {
  const auto field = source_overlaps(mpi, *group, V_mskij);
  const auto phonon = source_overlaps(mpi, *group, g_mskij);
  const int eta_field = transpose_parity(field);
  utils::check(eta_field == -1, "run_lr_efield_calc: the velocity matrix must be odd under the transpose, v(-k) = -v(k)^T; "
                                "its parity is {}.", eta_field);
  // 1. One set of overlaps. The field-phonon blocks vanish by parity, <v|S g> = <Θv|S Θg> = -<v|S g>
  const long n_g = group->operations.size(), n_field = V_mskij.extent(0), n_mode = n_field + g_mskij.extent(0);
  const auto ops = nda::range(n_g), f = nda::range(n_field), p = nda::range(n_field, n_mode);
  auto S_gmn = nda::array<ComplexType, 3>::zeros({n_g, n_mode, n_mode});
  S_gmn(ops, f, f) = field.M(ops, nda::range::all, nda::range::all);
  S_gmn(ops, p, p) = phonon.M(ops, nda::range::all, nda::range::all);
  auto set = partners_from_overlaps(mpi, std::move(group), S_gmn, field.n_fixed, transpose_parity(phonon) == 1 ? 1 : 0);

  // 2. Every copy is a field or a phonon combination: the other block is round-off and is zeroed. The field copies first
  const auto norm = mf::mode_norms(nda::matrix<ComplexType>(S_gmn(0, nda::ellipsis{})));
  for (auto& irrep : set.irreps) {
    const long n_copy = irrep.partner.extent(0);
    std::vector<long> order, phonon_copies;
    for (long alpha = 0; alpha < n_copy; ++alpha) {
      double weight_f = 0.0, weight_p = 0.0;
      for (long m = 0; m < n_mode; ++m) (m < n_field ? weight_f : weight_p) += std::norm(irrep.partner(alpha, m) * norm[m]);
      utils::check(std::min(weight_f, weight_p) < 1e-16 * std::max(weight_f, weight_p),
                   "find_field_phonon_partners: a partner mixes the field and the phonon modes (weights {:.2e}, {:.2e})",
                   std::sqrt(weight_f), std::sqrt(weight_p));
      const bool is_field = weight_f > weight_p;
      (is_field ? order : phonon_copies).push_back(alpha);
      const auto other = is_field ? p : f;
      irrep.partner(alpha, other) = ComplexType(0.0);
      irrep.C(alpha, nda::range::all, other) = ComplexType(0.0);
    }
    order.insert(order.end(), phonon_copies.begin(), phonon_copies.end());
    const auto partner = irrep.partner;
    const auto C = irrep.C;
    for (long alpha = 0; alpha < n_copy; ++alpha) {
      irrep.partner(alpha, nda::range::all) = partner(order[alpha], nda::range::all);
      irrep.C(alpha, nda::ellipsis{}) = C(order[alpha], nda::ellipsis{});
    }
  }
  return set;
}

lr_partner_set find_field_phonon_partners(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& thc,
                                          std::vector<utils::symm_op> const& parent_ops,
                                          nda::array_const_view<ComplexType, 5> V_mskij,
                                          nda::array_const_view<ComplexType, 5> g_mskij) {
  auto set = find_field_phonon_partners(mpi, parent_response_stars(mpi, thc, parent_ops), V_mskij, g_mskij);
  set.parent_operation = mesh_operations(nda::array<double, 2>(thc.MF()->kpts_crystal()), parent_ops, {0.0, 0.0, 0.0});
  return set;
}

lr_partner_set find_lr_partners(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& thc,
                                std::vector<utils::symm_op> const& parent_ops, std::array<double, 3> const& Q,
                                nda::array_const_view<ComplexType, 5> DeltaH0_mskij) {
  const auto indices = mesh_operations(nda::array<double, 2>(thc.MF()->kpts_crystal()), parent_ops, Q);
  const bool gamma = utils::is_q_gamma(nda::array<double, 1>{Q[0], Q[1], Q[2]});
  // at Q = 0 the stars of the group are the parent stars, on which the unperturbed G and W live; parent_response_stars
  // takes the same mesh_operations (Q ≡ 0), so `indices` lists its operations in their order
  auto set = find_lr_partners(mpi, gamma ? parent_response_stars(mpi, thc, parent_ops)
                                         : std::make_unique<response_stars>(thc, select_operations(parent_ops, indices), Q),
                              DeltaH0_mskij);
  set.parent_operation = indices;
  return set;
}

source_symmetry_error partner_source(utils::mpi_context_t<mpi3::communicator>& mpi, lr_partner_set const& set, long irrep,
                                     nda::array_const_view<ComplexType, 1> coefficients, int eta,
                                     response_stars const& H_stars,
                                     nda::array_const_view<ComplexType, 5> DeltaH0_mskij,
                                     math::shm::shared_array<Array_view_4D_t>& sOut_skij) {
  auto const& k = H_stars.k;
  const long n_mode = DeltaH0_mskij.extent(0), ns = DeltaH0_mskij.extent(1), nk = k.rep.size(),
             nb = DeltaH0_mskij.extent(3), nr = k.representatives.size();
  const auto ops = set.subgroup_operations(irrep);
  bool same_group = H_stars.operations.size() == ops.size();
  for (long g = 0; same_group && g < long(ops.size()); ++g)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) same_group = same_group && H_stars.operations[g].R(i, j) == ops[g].R(i, j);
  utils::check(same_group, "partner_source: the stars are not those of the subgroup of irrep {}", irrep);
  utils::check(DeltaH0_mskij.extent(2) == nk && n_mode == coefficients.extent(0) &&
                   sOut_skij.shape() == std::array<long, 4>{ns, nr, nb, nb},
               "partner_source: inconsistent shapes of the sources or of the output");
  const star_character character{set.irreps[irrep].chi, eta};
  std::vector<std::vector<long>> members(nr);
  for (long i = 0; i < nk; ++i) members[k.slot[i]].push_back(i);
  nda::array<ComplexType, 2> phi(nb, nb), back(nb, nb), sum(nb, nb), tmp(nb, nb);
  // φ(i) = Σ_n coefficients(n) V_n(i)
  auto combine = [&](long is, long i) {
    phi() = ComplexType(0.0);
    for (long m = 0; m < n_mode; ++m) phi += coefficients(m) * DeltaH0_mskij(m, is, i, nda::ellipsis{});
  };
  // 1. φ_avg(slot) = 1/|star| Σ_{i in star} g_i⁻¹ φ(i)
  auto out = sOut_skij.local();
  sOut_skij.node_sync();
  for (long j = mpi.node_comm.rank(); j < ns * nr; j += mpi.node_comm.size()) {
    const long is = j / nr, slot = j % nr;
    sum() = ComplexType(0.0);
    for (long i : members[slot]) {
      combine(is, i);
      H_stars.rotate_back(i, character, phi, back, tmp);
      sum += back;
    }
    sum /= ComplexType(double(members[slot].size()));
    out(is, slot, nda::ellipsis{}) = sum;
  }
  sOut_skij.node_sync();
  // 2. average over the little group of each representative
  H_stars.project_little_group(mpi, sOut_skij, character);
  // 3. the removed part: per representative (diff2, norm2) of the source there, and (Σ diff2, Σ norm2) over its star
  nda::array<double, 2> error = nda::array<double, 2>::zeros({ns * nr, 4});
  for (long j = mpi.node_comm.rank(); j < ns * nr; j += mpi.node_comm.size()) {
    const long is = j / nr, slot = j % nr;
    combine(is, k.representatives[slot]);
    back = phi - out(is, slot, nda::ellipsis{});
    error(j, 0) = std::pow(nda::frobenius_norm(back), 2);
    error(j, 1) = std::pow(nda::frobenius_norm(phi), 2);
    for (long i : members[slot]) {
      combine(is, i);
      H_stars.rotate_back(i, character, phi, back, tmp);
      error(j, 3) += std::pow(nda::frobenius_norm(back), 2);
      back -= out(is, slot, nda::ellipsis{});
      error(j, 2) += std::pow(nda::frobenius_norm(back), 2);
    }
  }
  mpi.node_comm.all_reduce_in_place_n(error.data(), error.size(), std::plus<>{});
  source_symmetry_error result;
  double diff2 = 0.0, norm2 = 0.0, mean2 = 0.0;
  for (long j = 0; j < ns * nr; ++j) mean2 += error(j, 1) / double(ns * nr);
  for (long j = 0; j < ns * nr; ++j) {
    diff2 += error(j, 2);
    norm2 += error(j, 3);
    // a source that vanishes at a k point by symmetry is measured against 1e-6 of its rms
    const double denominator = std::max(error(j, 1), 1e-12 * mean2);
    const double relative = denominator > 0.0 ? std::sqrt(error(j, 0) / denominator) : 0.0;
    if (relative > result.worst_k) {
      result.worst_k = relative;
      result.ik = k.representatives[j % nr];
    }
  }
  result.all_k = norm2 > 0.0 ? std::sqrt(diff2 / norm2) : 0.0;
  return result;
}

void log_source_symmetry_error(source_symmetry_error const& error, long partner, std::string const& source,
                               nda::array<double, 2> const& kpts_crys) {
  const auto at = fmt::format("({}, {}, {})", kpts_crys(error.ik, 0), kpts_crys(error.ik, 1), kpts_crys(error.ik, 2));
  app_log(1, "Irrep partners: symmetry error of the source of partner {} removed by the average: {:.1e} (all k), "
             "{:.1e} at the worst k {}", partner, error.all_k, error.worst_k, at);
  if (error.worst_k > source_error_warning)
    app_warning("{} breaks the crystal symmetry by {:.1e} at k = {}; the average over the symmetry operations is used. "
                "Check the input (QE version, band window).", source, error.worst_k, at);
}

std::vector<std::vector<long>> lr_partner_set::irreps_by_subgroup() const {
  std::vector<std::vector<long>> groups;
  for (long r = 0; r < long(irreps.size()); ++r) {
    auto same_H = std::find_if(groups.begin(), groups.end(),
                               [&](auto const& g) { return irreps[g.front()].subgroup == irreps[r].subgroup; });
    if (same_H == groups.end())
      groups.push_back({r});
    else
      same_H->push_back(r);
  }
  return groups;
}

nda::array<double, 1> lr_partner_set::mode_norms(long irrep, long alpha) const {
  auto const& C = irreps[irrep].C;
  nda::array<double, 1> norms(C.extent(2));
  for (long m = 0; m < C.extent(2); ++m)
    norms(m) = nda::frobenius_norm(nda::matrix<ComplexType>(C(alpha, nda::range::all, nda::range(m, m + 1))));
  return norms;
}

double lr_partner_set::partner_tol(double tol, long irrep, long alpha) const {
  return tol / nda::max_element(mode_norms(irrep, alpha));
}

bool lr_partner_set::enters(long irrep, long alpha, long mode) const {
  const auto norms = mode_norms(irrep, alpha);
  return norms(mode) > 1e-6 * nda::max_element(norms);
}

lr_slot_workspace::lr_slot_workspace(utils::mpi_context_t<mpi3::communicator>& mpi_, response_stars const* stars_,
                                     nda::array<double, 1> const& k_weight_full, lr_W_inputs const& W_,
                                     std::shared_ptr<solvers::lr_w_irrep_cache> w_blocks_, long ns_, long nb_, long nt,
                                     bool has_sigma, bool split_sigma_terms)
  : mpi(mpi_), ns(ns_), n_slot(stars_ ? long(stars_->k.representatives.size()) : long(k_weight_full.size())), nb(nb_),
    stars(stars_), k_weight(n_slot), W(W_), w_blocks(std::move(w_blocks_)), sDeltaDm_skij(make_4D()),
    sDeltaF_skij(make_4D()), sDeltaG_tskij(make_5D(nt)) {
  if (has_sigma) sDeltaSigma_tskij.emplace(make_5D(nt));
  if (split_sigma_terms) sDeltaSigma_GdW_tskij.emplace(make_5D(nt));
  for (long slot = 0; slot < n_slot; ++slot) {
    const long ik = stars ? stars->k.representatives[slot] : slot;
    k_weight(slot) = stars ? k_weight_full(ik) * stars->k.star_size[ik] : k_weight_full(ik);
  }
}

lr_slot_workspace::sArray_5D_t lr_slot_workspace::make_5D(long n_w) const {
  return math::shm::make_shared_array<Array_view_5D_t>(mpi, {n_w, ns, n_slot, nb, nb}, /*striped=*/true);
}

lr_slot_workspace::sArray_4D_t lr_slot_workspace::make_4D() const {
  return math::shm::make_shared_array<Array_view_4D_t>(mpi, {ns, n_slot, nb, nb}, /*striped=*/true);
}

lr_params lr_slot_workspace::make_params(lr_params const& settings, lr_kernel_spec const& kernel,
                                         star_character const& character) const {
  lr_params p = settings;
  p.stars = stars;
  p.character = character;
  if (kernel.sigma_G_dW) p.w_irrep_blocks = w_blocks;
  fill_lr_kernel_params(p, kernel, W);
  return p;
}

nda::array<ComplexType, 2> rebuild_form(lr_partner_set const& set, std::vector<nda::array<ComplexType, 2>> const& blocks) {
  utils::check(!set.irreps.empty() && blocks.size() == set.irreps.size(), "rebuild_form: {} blocks for {} irreps", blocks.size(),
               set.irreps.size());
  const long n_mode = set.irreps[0].C.extent(2);
  nda::matrix<ComplexType> H(n_mode, n_mode);
  H() = ComplexType(0.0);
  for (long r = 0; r < long(blocks.size()); ++r) {
    auto const& p = set.irreps[r];
    const nda::matrix<ComplexType> h(blocks[r]);
    utils::check(h.extent(0) == p.C.extent(0) && h.extent(1) == p.C.extent(0), "rebuild_form: block {} is {} x {}, irrep has {} copies",
                 r, h.extent(0), h.extent(1), p.C.extent(0));
    // H += C_i† h C_i, C_i(α, m) = C(α, i, m)
    for (long i = 0; i < p.dim; ++i) {
      const nda::matrix<ComplexType> C_i(p.C(nda::range::all, i, nda::range::all));
      const nda::matrix<ComplexType> hC = h * C_i;
      H += nda::dagger(C_i) * hC;
    }
  }
  return nda::array<ComplexType, 2>(H);
}

lr_hessian_result_t rebuild_hessian(lr_partner_set const& set, std::vector<lr_hessian_result_t> const& blocks, bool stationary) {
  auto rebuild = [&](nda::array<ComplexType, 2> lr_hessian_result_t::* matrix) {
    std::vector<nda::array<ComplexType, 2>> square;
    for (auto const& b : blocks) {
      // the columns a block does not have (not stationary) are zero
      const long n_copy = b.hessian_plain.extent(0);
      auto& h = square.emplace_back(nda::array<ComplexType, 2>::zeros({n_copy, n_copy}));
      if ((b.*matrix).size() > 0) h(nda::range::all, nda::range((b.*matrix).extent(1))) = b.*matrix;
    }
    return rebuild_form(set, square);
  };
  lr_hessian_result_t H;
  H.hessian_plain = rebuild(&lr_hessian_result_t::hessian_plain);
  H.herm_plain = herm_dev(H.hessian_plain);
  H.Delta_mu_improved = nda::zeros<ComplexType>(H.hessian_plain.extent(0));
  if (stationary) {
    H.hessian_sym = rebuild(&lr_hessian_result_t::hessian_sym);
    H.M = rebuild(&lr_hessian_result_t::M);
    H.M_prime = rebuild(&lr_hessian_result_t::M_prime);
    H.static_prime = rebuild(&lr_hessian_result_t::static_prime);
    H.herm_sym = herm_dev(H.hessian_sym);
    H.herm_M = herm_dev(H.M);
  }
  return H;
}

partner_rotation_t make_partner_rotation(lr_partner_set const& set, long irrep, response_stars const& H_stars,
                                         boost::mpi3::shared_communicator& node_comm) {
  auto const& G = *set.group;
  auto const& irr = set.irreps[irrep];
  auto const& k = G.k;
  const magnetic_star_group group(G);
  const long n_h = group.n_h, nk = k.rep.size(), nr = k.representatives.size();
  const long d = irr.coset.size(), nb = G.sewing_right.shape()[1];
  utils::check(H_stars.operations.size() == irr.subgroup.size() && H_stars.k.rep.size() == nk &&
                   G.sewing_left.has_value() == H_stars.sewing_left.has_value(),
               "make_partner_rotation: needs the stars of the subgroup of irrep {} at the Q of the group", irrep);
  auto make_U = [&]() {
    return math::shm::shared_array<Array_view_4D_t>(std::addressof(node_comm), {d, nk, nb, nb}, false, true);
  };
  partner_rotation_t rot{make_U(), std::nullopt, nda::array<long, 2>(d, nk), nda::array<bool, 2>(d, nk),
                         nda::array<ComplexType, 2>(d, nk)};
  if (G.sewing_left) rot.U_left.emplace(make_U());
  const long n_side = rot.U_left ? 2 : 1;
  const auto character = set.character(irrep);
  // the sewings and U of leg `side`: 0 right (k), 1 left (k+Q), which is the right one at Q = 0
  auto sewing = [](response_stars const& stars, long side) {
    return (side == 1 && stars.sewing_left ? *stars.sewing_left : stars.sewing_right).local();
  };
  auto sync = [&]() {
    rot.U_right.node_sync();
    if (rot.U_left) rot.U_left->node_sync();
  };
  nda::array<ComplexType, 2> u_e(nb, nb), u_s(nb, nb), u_T(nb, nb);
  sync();
  for (long r = 0; r < nr; ++r) {
    // 1. members m and stabilizers s of the representative (itself the identity one): every element e = m∘s once
    const auto [members, stabilizer] = group.decomposition(r);
    std::vector<std::pair<long, long>> split(n_h, {-1, -1});
    for (long m : members)
      for (long s : stabilizer) split[group.compose(group.element(m), group.element(s))] = {m, s};
    // 2. T maps the member a of the star to the member m with T∘a = m∘s
    for (long i = 0; i < d; ++i)
      for (long a : members) {
        const long e = group.compose(irr.coset[i], group.element(a));
        const auto [m, s] = split[e];
        utils::check(m >= 0, "make_partner_rotation: a star misses a group element");
        rot.slot(i, m) = H_stars.k.slot[a];
        rot.anti(i, m) = H_stars.k.anti[a];
        rot.factor(i, m) = H_stars.factor(a, character);
        if ((i * nk + m) % node_comm.size() != node_comm.rank()) continue;
        // 3. u_X(e) = u_X(s) u_X(m) for a unitary m and u_Y(s)* u_X(m), Y the other leg, for an antiunitary one; and
        //    u_X(e) = u_X(a) u_X^T(a -> m) since T is unitary
        for (long side = 0; side < n_side; ++side) {
          u_s = sewing(G, k.anti[m] ? 1 - side : side)(s, nda::ellipsis{});
          if (k.anti[m])
            for (auto& x : u_s) x = std::conj(x);
          auto u_G = sewing(G, side);
          nda::blas::gemm(ComplexType(1), u_s, u_G(m, nda::ellipsis{}), ComplexType(0), u_e);
          nda::blas::gemm(ComplexType(1), nda::dagger(u_G(a, nda::ellipsis{})), u_e, ComplexType(0), u_T);
          // 4. U_X = u_X^H(slot -> a) u_X^T(a -> m)
          auto U = (side == 0 ? rot.U_right : *rot.U_left).local();
          nda::blas::gemm(ComplexType(1), sewing(H_stars, side)(a, nda::ellipsis{}), u_T, ComplexType(0), U(i, m, nda::ellipsis{}));
        }
      }
  }
  sync();
  return rot;
}

void add_partner_response(partner_rotation_t const& rotation, mf::irrep_partners_t const& irrep, long alpha, long m,
                          boost::mpi3::shared_communicator& node_comm, nda::array_const_view<ComplexType, 4> A_slots,
                          nda::array_view<ComplexType, 4> A_mode) {
  auto all = nda::range::all;
  auto U = rotation.U_right.local();
  auto U_left = (rotation.U_left ? *rotation.U_left : rotation.U_right).local();
  const long d = U.extent(0), nk = U.extent(1), nb = U.extent(2), nbs = A_mode.extent(3);
  utils::check(A_mode.extent(0) == A_slots.extent(0) && A_mode.extent(1) == nk && A_slots.extent(3) == nb &&
                   A_mode.extent(2) == nbs && nbs <= nb,
               "add_partner_response: inconsistent shapes of the slots and of the mode array");
  if (nbs == 0) return;
  double C_max = 0.0;
  for (auto const& c : irrep.C) C_max = std::max(C_max, std::abs(c));
  auto slots = nda::reshape(A_slots, std::array<long, 3>{A_slots.extent(0), A_slots.extent(1) * nb * nb, 1});
  auto mode = nda::reshape(A_mode, std::array<long, 3>{A_mode.extent(0), nk, nbs * nbs});
  nda::array<ComplexType, 2> tmp(nb, nbs);
  for (long j = node_comm.rank(); j < A_slots.extent(0) * nk; j += node_comm.size()) {
    const long l = j / nk, kp = j % nk;
    nda::array_view<ComplexType, 2> out(std::array<long, 2>{nbs, nbs}, &mode(l, kp, 0));
    for (long i = 0; i < d; ++i) {
      const ComplexType C = irrep.C(alpha, i, m);
      if (std::abs(C) <= 1e-12 * C_max) continue;
      nda::array_const_view<ComplexType, 2> A0(std::array<long, 2>{nb, nb},
                                               &slots(l, rotation.slot(i, kp) * nb * nb, 0));
      auto V = U(i, kp, all, nda::range(0, nbs));
      auto V_left = U_left(i, kp, all, nda::range(0, nbs));
      // 1. tmp = A0 V_right (A0^T V_right for an antiunitary member), 2. out += C factor V_left† tmp
      if (rotation.anti(i, kp)) nda::blas::gemm(ComplexType(1), nda::transpose(A0), V, ComplexType(0), tmp);
      else nda::blas::gemm(ComplexType(1), A0, V, ComplexType(0), tmp);
      nda::blas::gemm(C * rotation.factor(i, kp), nda::dagger(V_left), tmp, ComplexType(1), out);
    }
  }
}

lr_partner_response_t keep_partner_response(utils::mpi_context_t<mpi3::communicator>& mpi, lr_slot_workspace& ws,
                                            bool save_response, bool save_DeltaG) {
  // a node-shared copy of a response on the slots
  auto keep = [&](auto const& sA) {
    using array_t = std::decay_t<decltype(sA)>;
    array_t out(std::addressof(mpi.node_comm), sA.shape(), /*zero_init=*/false, /*striped=*/true);
    out.node_sync();
    const auto [first, last] = itertools::chunk_range(0, sA.size(), mpi.node_comm.size(), mpi.node_comm.rank());
    std::copy(sA.local().data() + first, sA.local().data() + last, out.local().data() + first);
    out.node_sync();
    return out;
  };
  lr_partner_response_t kept;
  if (save_response) {
    kept.DeltaDm_skij.emplace(keep(ws.sDeltaDm_skij));
    kept.DeltaF_skij.emplace(keep(ws.sDeltaF_skij));
    if (ws.Sigma()) kept.DeltaSigma_tskij.emplace(keep(*ws.Sigma()));
    if (ws.Sigma_GdW()) kept.DeltaSigma_GdW_tskij.emplace(keep(*ws.Sigma_GdW()));
  }
  if (save_DeltaG) kept.DeltaG_tskij.emplace(keep(ws.sDeltaG_tskij));
  return kept;
}

double lr_partner_response_t::bytes() const {
  auto size_of = [](auto const& sA) { return sA ? double(sA->size() * sizeof(ComplexType)) : 0.0; };
  return size_of(DeltaDm_skij) + size_of(DeltaF_skij) + size_of(DeltaSigma_tskij) + size_of(DeltaG_tskij) +
      size_of(DeltaSigma_GdW_tskij);
}

/**
 * The per-mode datasets, in the layout of the full-BZ solve (see run_lr_partners). Every mode is rotated into
 * one node-shared buffer per dataset by the ranks of the global root's node (add_partner_response) and written by the
 * root; no data moves between nodes. Called once the solves are done by run_lr_partners and by run_lr_efield_calc (the
 * phonon modes), on the node of the global root, which holds the partner responses. Collective on mpi.node_comm.
 * Without save_response only DeltaG_tskij (save_DeltaG) is rotated, and dump_lr writes the scalars and attributes.
 *
 * @param q_vec    - [INPUT] Q of the caller in crystal coordinates, written by dump_lr
 * @param settings - [INPUT] its kernel gives the include_* and gw_mode labels of dump_lr; save_DeltaG
 * @param options  - [INPUT] output, precond_method (the label dump_lr writes), nbnd_save, save_response
 * @param shape    - [INPUT] {ns, nk, nb, nt} of the per-mode datasets
 */
void write_partner_modes(utils::mpi_context_t<mpi3::communicator>& mpi, nda::array<double, 1> const& q_vec,
                         std::vector<lr_partner_irrep_output_t> const& irrep_outputs, nda::array<long, 1> const& niter,
                         nda::array<ComplexType, 1> const& Delta_mu, lr_params const& settings, lr_partner_options const& options,
                         std::array<long, 4> const& shape) {
  auto const& kernel = settings.kernel;
  const std::string file = options.output + ".mbpt.h5";
  double t_rotate = 0.0, t_write = 0.0;
  // the root is rank 0 of its node communicator
  mpi3::communicator& node = mpi.node_comm;
  utils::check(!mpi.comm.root() || node.root(), "write_partner_modes: the global root is not the root of its node");
  const auto [ns, nk, nb, nt] = shape;
  const long n_mode = niter.size();
  const bool has_sigma = kernel.has_sigma(), has_G = settings.save_DeltaG;
  const long nbs = options.nbnd_save.value_or(nb);

  // 1. One buffer per dataset that is written, reused by all modes. dump_lr takes the arrays it does not write too but
  //    does not read them: they have one element, or one τ point (the constructor allocates all pages of a buffer)
  const bool write_sigma = has_sigma && options.save_response;
  auto make_4D = [&]() {
    std::array<long, 4> shape{1, 1, 1, 1};
    if (options.save_response) shape = {ns, nk, nb, nb};
    return math::shm::shared_array<Array_view_4D_t>(std::addressof(mpi.node_comm), shape, false, true);
  };
  auto make_5D = [&](long n_tau) {
    return math::shm::shared_array<Array_view_5D_t>(std::addressof(mpi.node_comm), {n_tau, ns, nk, nbs, nbs}, false, true);
  };
  auto sDm = make_4D();
  auto sF = make_4D();
  auto sTau = make_5D(write_sigma || has_G ? nt : 1);
  std::optional<math::shm::shared_array<Array_view_5D_t>> sG;
  if (write_sigma && has_G) sG.emplace(make_5D(nt));
  auto* pSigma = has_sigma ? &sTau : nullptr;
  std::optional<math::shm::shared_array<Array_view_5D_t>> sSigma_GdW;
  if (settings.split_sigma_terms) sSigma_GdW.emplace(make_5D(write_sigma ? nt : 1));
  auto& sDeltaG = sG ? *sG : sTau;
  const long buffer_size = sDm.size() + sF.size() + sTau.size() + (sG ? sG->size() : 0) + (sSigma_GdW ? sSigma_GdW->size() : 0);
  const double buffer_GiB = double(buffer_size * sizeof(ComplexType)) / double(1L << 30);
  app_log(2, "run_lr_partners: output buffer of one mode {:.3f} GiB on the root's node ({} of {} bands of ΔΣ, ΔG kept)",
          buffer_GiB, nbs, nb);

  // 2. A_m(k') = Σ_irreps Σ_αi C(α,i,m) (T_i ΔA_α)(k'), then dump_lr of mode m
  auto flat = [](auto&& A) {  // (lead..., n_k, nb, nb) -> (lead, n_k, nb, nb)
    auto const s = A.shape();
    constexpr int R = std::decay_t<decltype(A)>::rank;
    long nl = 1;
    for (int i = 0; i + 3 < R; ++i) nl *= s[i];
    return nda::reshape(A, std::array<long, 4>{nl, s[R - 3], s[R - 2], s[R - 1]});
  };
  for (long m = 0; m < n_mode; ++m) {
    double t0 = MPI_Wtime();
    auto rotate = [&](auto& sA_mode, auto member) {
      sA_mode.set_zero();
      for (auto const& irr : irrep_outputs)
        for (long alpha = 0; alpha < long(irr.partners.size()); ++alpha)
          add_partner_response(irr.rotation, irr.irrep, alpha, m, mpi.node_comm, flat(member(irr.partners[alpha]).local()),
                               flat(sA_mode.local()));
      sA_mode.node_sync();
    };
    // without save_response the buffers of ΔDm, ΔF and ΔΣ are not filled: dump_lr does not read them
    if (options.save_response) {
      rotate(sDm, [](auto const& r) -> auto const& { return *r.DeltaDm_skij; });
      rotate(sF, [](auto const& r) -> auto const& { return *r.DeltaF_skij; });
      if (has_sigma) rotate(sTau, [](auto const& r) -> auto const& { return *r.DeltaSigma_tskij; });
      if (sSigma_GdW) rotate(*sSigma_GdW, [](auto const& r) -> auto const& { return *r.DeltaSigma_GdW_tskij; });
    }
    if (has_G) rotate(sDeltaG, [](auto const& r) -> auto const& { return *r.DeltaG_tskij; });
    t_rotate += MPI_Wtime() - t0;
    t0 = MPI_Wtime();
    decltype(&sTau) pSigma_GdW = sSigma_GdW ? &*sSigma_GdW : nullptr;
    decltype(&sDm) no_Vcorr = nullptr;
    chkpt::dump_lr(node, file, q_vec, sDeltaG, sDm, sF, pSigma, Delta_mu(m), int(niter(m)), kernel.hartree,
                   kernel.exchange, pSigma_GdW, no_Vcorr, n_mode > 1 ? std::optional<long>(m + 1) : std::nullopt, has_G,
                   options.nbnd_save, kernel.sigma_G_dW ? "full" : kernel.sigma_dG_W ? "fixed_W" : "none", options.precond_method,
                   std::nullopt, settings.exclude_hartree_head,
                   options.save_response);
    t_write += MPI_Wtime() - t0;
  }
  app_log(2, "run_lr_partners timer: {:<52s} {:9.3f} s", "7 rotate", t_rotate);
  app_log(2, "run_lr_partners timer: {:<52s} {:9.3f} s", "7 write", t_write);
}

std::string partner_path_ineligible_reason(thc_reader_t& thc, std::array<double, 3> const& Q, lr_params const& settings,
                                           lr_partner_options const& options) {
  auto const& mf = *thc.MF();
  auto const& kernel = settings.kernel;
  // 1. the run
  if (!mf.is_parent_unfold_view()) return "the mean field is not the full-BZ view of a symmetry-reduced one";
  if (!kernel.exchange || options.exchange_static_W) return "the method is not HF, GW0 or GW";
  if (settings.iter_params.alg != "GCR") return fmt::format("iter_alg '{}' is not GCR", settings.iter_params.alg);
  if (kernel.has_sigma() && !options.recompute_W && options.unperturbed != "mf_dft")
    return "a GW kernel needs recompute_W = true: W is solved on the parent IBZ q points";
  // 2. the mean field and the THC
  if (mf.nspin() != 1 || mf.npol() != 1) return "spin-polarized or noncollinear mean field";
  auto const& parent = *mf.parent_mf();
  // at Q != 0 the operations with translations represent the little group of Q only up to phases, which are not implemented
  const bool Q_is_zero = std::all_of(Q.begin(), Q.end(), [](double x) { return std::abs(x - std::round(x)) < 1e-6; });
  if (!Q_is_zero && utils::has_translation(parent.symm_list()))
    return "symmetry operations with fractional translations at Q != 0 are not supported";
  // 3. the other inputs
  if (options.dynamic_source) return "dynamic source";
  if (options.embedding) return "embedding";
  if (options.ibc_or_DeltaV) return "DeltaX (IBC) or DeltaV_qPQ";
  if (options.qp_static_sigma) return "qp_static_sigma";
  if (options.include_xc) return "include_xc";
  if (options.output_aux_fock) return "output_aux_fock (the aux-basis Fock matrices are not formed on the stars)";
  // 4. the THC pivot blocks and the rank grid: W and Sigma are kept in closed pivot blocks
  const long n_blocks = thc.parent_thc().pivot_symmetry().block_start.size();
  if ((kernel.has_sigma() || settings.precond_hsex) &&
      !solvers::scr_coulomb_t::closed_blocks_fit_grid(thc.mpi()->comm.size(), n_blocks))
    return fmt::format("the THC has {} closed pivot blocks, fewer than the ranks along a (P, Q) axis of {} ranks", n_blocks,
                       thc.mpi()->comm.size());
  // 5. k+Q must be a mesh point, and the stars at Q = 0 of the operations that keep the mesh must be the IBZ of the mean
  // field (parent_response_stars)
  const nda::array<double, 2> kpts(mf.kpts_crystal());
  if (!mesh_difference(kpts, Q)) return "q is not a difference of k mesh points";
  const std::array<double, 3> gamma{0.0, 0.0, 0.0};
  const auto all_ops = mf::parent_symmetry_ops(mf::parent_symmetry_from_mf(parent), mf);
  const auto ops = select_operations(all_ops, mesh_operations(kpts, all_ops, gamma));
  const long n_star = mesh_stars(kpts, ops, gamma).representatives.size();
  if (n_star != parent.nkpts_ibz())
    return fmt::format("the {} operations that map the k mesh onto itself give {} stars, the mean field has {} IBZ k points; "
                       "use a k mesh with the symmetry of the point group (equal divisions)", ops.size(), n_star,
                       parent.nkpts_ibz());
  return "";
}

/**
 * The operations S of `ops` with S Q_thc = Q_thc without wrapping, Q_thc the image of Q at which the THC has V(Q). Called by
 * run_lr_partners with exclude_hartree_head: V̄(Q) = V(Q) − v(Q_thc) h* hᵀ/Ω lacks the G = 0 term of v(Q_thc + G), which an
 * operation with S Q_thc = Q_thc + G0, G0 ≠ 0, maps to the term G = −G0, so V̄ does not transform under it.
 */
static std::vector<utils::symm_op> operations_fixing_thc_q(mf::MF const& mf, std::vector<utils::symm_op> const& ops,
                                                           std::array<double, 3> const& Q) {
  const nda::array<double, 2> kpts(mf.kpts_crystal());
  const long iq = utils::find_q_ibz_index(kpts, nda::array<double, 1>{Q[0], Q[1], Q[2]}, mf.qp_to_ibz());  // as lr_hf
  const auto qpts = qpts_to_crystal(mf, mf.Qpts());
  const std::array<double, 3> Q_thc{qpts(iq, 0), qpts(iq, 1), qpts(iq, 2)};
  std::vector<utils::symm_op> out;
  for (auto const& op : ops) {
    const auto SQ = operation_image(op, Q_thc);
    if (std::abs(SQ[0] - Q_thc[0]) + std::abs(SQ[1] - Q_thc[1]) + std::abs(SQ[2] - Q_thc[2]) < 1e-8) out.push_back(op);
  }
  return out;
}

lr_partner_result run_lr_partners(
    std::shared_ptr<utils::mpi_context_t<mpi3::communicator>> const& mpi, thc_reader_t& thc, imag_axes_ft::IAFT& ft,
    std::array<double, 3> const& Q_input, lr_params const& settings, lr_partner_options const& options,
    std::optional<nda::array<ComplexType, 5>> const& DeltaH0_mskij_root) {
  const double start = MPI_Wtime();
  double lap_start = start, lapped = 0.0;
  auto lap = [&](std::string const& step) {  // wall time since the previous lap, on rank 0
    const double now = MPI_Wtime();
    app_log(2, "run_lr_partners timer: {:<52s} {:9.3f} s", step, now - lap_start);
    lapped += now - lap_start;
    lap_start = now;
  };

  auto mf = thc.MF();
  auto& parent = *mf->parent_mf();
  const nda::array<double, 2> kpts(mf->kpts_crystal());
  // Q as the exact difference of mesh points
  const auto on_mesh = mesh_difference(kpts, Q_input);
  utils::check(on_mesh.has_value(), "run_lr_partners: q is not a difference of k mesh points");
  const std::array<double, 3> Q = *on_mesh;
  auto const& kernel = settings.kernel;
  const bool has_sigma = kernel.has_sigma();
  const bool hessian = options.hessian, stationary = settings.hessian_stationary;
  const std::string input_file = options.prefix + ".mbpt.h5";
  const nda::array<double, 1> q_vec = {Q[0], Q[1], Q[2]};
  const bool gamma = utils::is_q_gamma(q_vec);
  const long ns = mf->nspin(), nk = mf->nkpts(), nb = mf->nbnd();

  // 1. The sources ΔV_m on every k, node-shared
  long n_mode = 0;
  if (mpi->comm.root()) {
    utils::check(DeltaH0_mskij_root.has_value(), "run_lr_partners: DeltaH0_mskij must be provided on the MPI global root");
    auto const& dh = *DeltaH0_mskij_root;
    utils::check(dh.shape(0) > 0 && dh.shape(1) == ns && dh.shape(2) == nk && dh.shape(3) == nb && dh.shape(4) == nb,
                 "run_lr_partners: DeltaH0_mskij shape mismatch: expected (nmodes,{},{},{},{}), got ({},{},{},{},{})", ns,
                 nk, nb, nb, dh.shape(0), dh.shape(1), dh.shape(2), dh.shape(3), dh.shape(4));
    n_mode = dh.shape(0);
  }
  mpi->comm.broadcast_n(&n_mode, 1, 0);
  auto sDeltaH0 = math::shm::make_shared_from_root_input<ComplexType, 5>(*mpi, DeltaH0_mskij_root);
  lap("1 sources on the full BZ");

  // 2. Irreps, partners and their subgroups H
  const auto parent_ops = mf::parent_symmetry_ops(mf::parent_symmetry_from_mf(parent), *mf);
  // the group of the sources' stars; the stars of the unperturbed G and W (Q = 0) take every operation of parent_ops
  auto set = find_lr_partners(*mpi, thc,
                              settings.exclude_hartree_head ? operations_fixing_thc_q(*mf, parent_ops, Q) : parent_ops, Q,
                              sDeltaH0.local());
  // the two conditions of the path that need the sources (see partner_path_ineligible_reason for the others)
  if (set.eta == 0) return "the sources have no common transpose parity ΔV(-k-Q) = ±ΔV(k)^T, or they all vanish";
  if (set.eta < 0 && kernel.sigma_G_dW) return "sources odd under the transpose (eta = -1) with the ΔW rung";
  const long n_irrep = set.irreps.size();
  // the H with the most k representatives comes last: the W builder is released at the last pack, before the response
  // arrays of that H are allocated
  auto groups = set.irreps_by_subgroup();
  std::ranges::stable_sort(groups, {}, [&](auto const& g) {
    return mesh_stars(kpts, set.subgroup_operations(g.front()), Q).representatives.size();
  });
  lap("2 partner finder (with the parent-group stars)");

  // 3. Unperturbed state: G, Σ, F on the IBZ
  utils::TimerManager init_timer;
  for (auto timer : {"LR_INIT_DYSON", "LR_INIT_READ_SCF", "LR_INIT_UPDATE_G"}) init_timer.add(timer);
  auto state = load_lr_ibz_state(*mpi, *mf, ft, options.h0_source, options.prefix, options.input_grp, options.input_iter,
                                 options.unperturbed, init_timer);
  { auto released = std::move(state.sF_skij); }
  { auto released = std::move(state.sSigma_tskij); }
  lap("3 unperturbed state on the IBZ");
  for (auto [label, timer] : {std::pair{"read the checkpoint", "LR_INIT_READ_SCF"}, std::pair{"Dyson", "LR_INIT_DYSON"},
                              std::pair{"G update", "LR_INIT_UPDATE_G"}})
    app_log(2, "run_lr_partners timer:   of it {:<46s} {:9.3f} s", label, init_timer.elapsed(timer));

  // 4. What all H share: divergence treatments, U(R) cache
  lr_W_inputs W_head;
  W_head.hf_div_treatment = read_hf_div_treatment(*mpi, input_file, options.input_grp);
  if (has_sigma)
    W_head.div_treatment = options.unperturbed == "mf_dft" ? options.div_treatment  // W0 is built from G0 here
                                                           : read_div_treatment(*mpi, input_file, options.input_grp);
  if (kernel.sigma_G_dW)
    W_head.response_div_treatment = resolve_response_div_treatment(options.response_div_treatment, W_head.div_treatment,
                                                                   options.thc_symmetry, "run_lr_partners");
  solvers::lr_hf_U_cache hf_U_cache;
  const double spin_factor = (ns == 1 && mf->npol() == 1) ? 2.0 : 1.0;
  const nda::array<double, 1> k_weight(mf->k_weight());
  // what every solve of the run takes besides the slots and W operands of its H
  lr_params common = settings;
  common.ibz_G_map = state.ibz_G_map ? &*state.ibz_G_map : nullptr;
  common.hf_U_cache = &hf_U_cache;
  // the Q = 0 stars of the unperturbed G and W: at Q = 0 the finder's stars
  std::unique_ptr<response_stars> gamma_stars;
  if (!gamma) gamma_stars = parent_response_stars(*mpi, thc, parent_ops);
  common.parent_stars = gamma ? set.group.get() : gamma_stars.get();
  common.fix_density = settings.fix_density && gamma;  // at Q != 0 the density response has no uniform part

  nda::array<long, 1> niter_mode(n_mode);  // largest iteration count of the partners that enter the mode
  niter_mode() = 0;
  std::vector<lr_hessian_result_t> blocks(n_irrep);
  // Δμ_α of the partners of the identity irrep (empty for the other irreps, and without fix_density)
  std::vector<std::vector<ComplexType>> Delta_mu_partner(n_irrep);
  // The partner responses of the per-mode output are kept on the node of the global root, which writes them
  int roots_on_node = mpi->comm.root() ? 1 : 0;
  mpi->node_comm.all_reduce_in_place_n(&roots_on_node, 1, std::plus<>{});
  const bool output_node = roots_on_node > 0;  // true on the ranks of the node of the global root
  // true where a per-mode array is written, so the partner responses are kept and rotated
  const bool keep_responses = output_node && (options.save_response || settings.save_DeltaG);
  std::vector<lr_partner_irrep_output_t> irrep_outputs;
  double kept_bytes = 0.0;
  lap("4 ground-state div treatments");

  // the W Dyson solve on the parent IBZ q, shared by all H; its operands are packed anew for the stars of each H
  std::optional<star_W_builder> W_builder;
  std::shared_ptr<lr_W_operands> W_ops;
  if (has_sigma) {
    W_ops = std::make_shared<lr_W_operands>();
    W_builder.emplace(*mpi, thc.parent_thc(), thc, ft, state.opt_sG_tskij->local(), W_head.div_treatment, *common.parent_stars,
                      kernel.sigma_G_dW, *W_ops);
    lap("4 W Dyson solve on the parent IBZ q");
  }
  state.opt_sG_tskij.reset();

  // the solves of every H, so that the memory estimate of each driver covers the largest demand of the run
  std::vector<lr_phase> phases;
  std::optional<std::pair<long, double>> orbit_columns;   // of the parent group, with a Σ
  if (has_sigma) orbit_columns = star_pair_columns(*mpi, thc, common.parent_stars->operations, ft.nt_f());
  for (auto const& irreps : groups) {
    auto& phase = phases.emplace_back(lr_phase{common, star_slot_sizes(*mpi, thc, set.subgroup_operations(irreps.front()),
                                                                       orbit_columns, Q, ft.nt_f())});
    phase.slots.w_blocks = options.w_irrep_blocks && kernel.sigma_G_dW;
    // Δμ and the Δμ response of the driver: only for the identity irrep, the sources of the others have ΔN = 0
    phase.params.fix_density = common.fix_density &&
        std::any_of(irreps.begin(), irreps.end(), [&](long r) { return set.character(r).invariant(); });
    if (hessian)
      for (long r : irreps) phase.params.hessian_nmodes = std::max(phase.params.hessian_nmodes, set.irreps[r].partner.extent(0));
  }

  // 5. One pass per distinct H: stars, W operands, driver, then the irreps with this H
  for (long h = 0; h < long(groups.size()); ++h) {
    auto const& irreps = groups[h];
    const std::string tag = fmt::format("H{} ", h + 1);
    {
      response_stars stars(thc, set.subgroup_operations(irreps.front()), Q);
      const long n_slot = stars.k.representatives.size();
      lap(tag + "stars");

      // 5.1 W operands of these stars from the IBZ
      lr_W_inputs W;
      W.ops = W_ops;
      W.div_treatment = W_head.div_treatment;
      W.response_div_treatment = W_head.response_div_treatment;
      W.hf_div_treatment = W_head.hf_div_treatment;
      std::shared_ptr<solvers::lr_w_irrep_cache> w_blocks;
      if (options.w_irrep_blocks && kernel.sigma_G_dW) w_blocks = std::make_shared<solvers::lr_w_irrep_cache>();
      if (has_sigma) {
        const bool last = h + 1 == long(groups.size());
        W_builder->pack(stars, w_blocks.get(), *W.ops, last);
        if (last) W_builder.reset();
      }
      lap(tag + "W operands");

      // 5.2 Response arrays on the slots, and the driver
      lr_slot_workspace ws(*mpi, &stars, k_weight, W, w_blocks, ns, nb, ft.nt_f(), has_sigma, settings.split_sigma_terms);
      auto& sDeltaG = ws.sDeltaG_tskij;
      auto& sDeltaDm = ws.sDeltaDm_skij;
      auto& sDeltaF = ws.sDeltaF_skij;
      auto* pDeltaSigma = ws.Sigma();

      lr_driver driver(state.dyson, q_vec);
      lr_params p = ws.make_params(common, settings.kernel, set.character(irreps.front()));
      p.fix_density = phases[h].params.fix_density;
      if (hessian)
        for (long r : irreps) p.hessian_nmodes = std::max(p.hessian_nmodes, set.irreps[r].partner.extent(0));
      // the estimate covers the groups that are still to be solved, this one first
      driver.lr_setup(state.sG_wskij, thc, W.ops.get(), p, {phases.begin() + h, phases.end()});
      lap(tag + "lr_setup");

      // 5.3 The partners of each irrep, and their hessian block <φ_α|ΔX_β>
      for (long r : irreps) {
        auto const& irrep = set.irreps[r];
        const long n_copy = irrep.partner.extent(0);
        p.character = set.character(r);
        p.fix_density = common.fix_density && p.character.invariant();
        std::optional<lr_hessian_t> opt_hessian;
        if (hessian)
          opt_hessian.emplace(mpi, ft, ws.k_weight, spin_factor, n_copy, has_sigma, ns, ws.n_slot, nb,
                              /*plain_only=*/!stationary, /*has_dynamic_source=*/false);
        std::vector<math::shm::shared_array<Array_view_4D_t>> sources;
        sources.reserve(n_copy);
        std::vector<lr_mode_source> modes;
        if (keep_responses) {
          irrep_outputs.push_back({irrep, make_partner_rotation(set, r, stars, mpi->node_comm), {}});
          kept_bytes += irrep_outputs.back().rotation.bytes();
        }
        lap(fmt::format("{}irrep {} rotation tables", tag, r + 1));
        for (long alpha = 0; alpha < n_copy; ++alpha) {
          app_log(1, "\n===== irrep {} of {}, partner {} of {} =====", r + 1, n_irrep, alpha + 1, n_copy);
          sources.emplace_back(ws.make_4D());
          const auto source_error = partner_source(*mpi, set, r, irrep.partner(alpha, nda::range::all), set.eta, stars,
                                                   sDeltaH0.local(), sources.back());
          log_source_symmetry_error(source_error, alpha + 1, "the source", kpts);
          modes.push_back({.DeltaH0 = sources.back().local()});
          lap(fmt::format("{}irrep {} partner {} source", tag, r + 1, alpha + 1));
          // the convergence bound: V_m = Σ C(α, i, m) T_i φ_α, so the residual of φ_α enters mode m times at most
          // s = max_m ||C(α, :, m)||, and φ_α is solved to tol / s: its share of the residual of a user mode is below tol.
          // The shares of the n_copy copies add, so the bound per user mode is tol up to a factor of about sqrt(n_copy)
          const double s = nda::max_element(set.mode_norms(r, alpha));
          p.tol = set.partner_tol(settings.tol, r, alpha);
          app_log(1, "Irrep partners: tol of this partner = {:.2e} / {:.4e} = {:.2e}", settings.tol, s, p.tol);
          const auto [niter, Delta_mu] = driver.lr_solve_one(sDeltaG, sDeltaDm, sDeltaF, pDeltaSigma,
                                                             modes.back().DeltaH0, thc, p, ws.Sigma_GdW());
          if (p.fix_density) Delta_mu_partner[r].push_back(Delta_mu);
          for (long m = 0; m < n_mode; ++m)
            if (set.enters(r, alpha, m)) niter_mode(m) = std::max(niter_mode(m), long(niter));
          if (opt_hessian)
            opt_hessian->store_mode(alpha, sDeltaDm, sDeltaF, pDeltaSigma, pDeltaSigma ? &sDeltaG : nullptr);
          // before the hessian, which takes the response arrays as scratch
          if (keep_responses) {
            auto kept = keep_partner_response(*mpi, ws, options.save_response, settings.save_DeltaG);
            kept_bytes += kept.bytes();
            irrep_outputs.back().partners.push_back(std::move(kept));
          }
          mpi->comm.barrier();
          lap(fmt::format("{}irrep {} partner {} solve ({} iterations)", tag, r + 1, alpha + 1, niter));
        }
        if (opt_hessian) {
          blocks[r] = opt_hessian->evaluate(driver.dyson(), sDeltaDm, sDeltaF, pDeltaSigma,
                                            pDeltaSigma ? &sDeltaG : nullptr, modes, p.fix_density, n_copy);
          opt_hessian->print_timers();
          mpi->comm.barrier();
          lap(fmt::format("{}irrep {} hessian", tag, r + 1));
        }
      }
    }
    lap(tag + "release of the arrays, W operands and driver");
  }
  thc.release_dZ_cache();
  W_ops.reset();
  // only the solves read U(R), the sources on the full BZ and G(iω): released before the output
  hf_U_cache = {};
  { auto released = std::move(sDeltaH0); }
  { auto released = std::move(state.sG_wskij); }
  app_log(2, "run_lr_partners: partner responses and rotation tables kept on the root's node: {:.3f} GiB",
          kept_bytes / double(1L << 30));

  // 6. Back to the user modes: H_mn = Σ_irreps Σ_αβi C(α,i,m)^* h_αβ C(β,i,n)
  nda::array<ComplexType, 1> Delta_mu_mode = nda::zeros<ComplexType>(n_mode);  // zero but for the identity irrep
  std::optional<lr_hessian_result_t> H_mode;
  // Δμ(m) = Σ_α C(α, 0, m) Δμ_α over the partners of the identity irrep (dimension 1); zero for every other irrep
  auto add_Delta_mu = [&](nda::array<ComplexType, 1>& out, long r, auto const& of_partner) {
    for (long alpha = 0; alpha < set.irreps[r].partner.extent(0); ++alpha)
      for (long m = 0; m < n_mode; ++m) out(m) += set.irreps[r].C(alpha, 0, m) * of_partner[alpha];
  };
  for (long r = 0; r < n_irrep; ++r)
    if (!Delta_mu_partner[r].empty()) add_Delta_mu(Delta_mu_mode, r, Delta_mu_partner[r]);
  if (hessian) {
    auto& H = H_mode.emplace(rebuild_hessian(set, blocks, stationary));
    for (long r = 0; r < n_irrep; ++r)
      if (!Delta_mu_partner[r].empty() && stationary) add_Delta_mu(H.Delta_mu_improved, r, blocks[r].Delta_mu_improved);
    if (stationary)
      app_log(2, "Irrep partners: rebuilt hessian ({} x {}): ||H - H†||/||H|| = {:.2e} (plain), {:.2e} (stationary), {:.2e} (M)",
              n_mode, n_mode, H.herm_plain, H.herm_sym, H.herm_M);
  }
  lap("6 rebuild of the hessian");

  // 7. The per-mode datasets and the hessian of the user modes
  if (options.replace_lr_results) chkpt::drop_lr_result_groups(mpi->comm, options.output, ft);
  if (output_node)
    // the output records the q of the caller, as the full-BZ solve does
    write_partner_modes(*mpi, {Q_input[0], Q_input[1], Q_input[2]}, irrep_outputs, niter_mode, Delta_mu_mode, settings, options, {ns, nk, nb, ft.nt_f()});
  if (H_mode and mpi->comm.root()) write_lr_hessian(options.output + ".mbpt.h5", *H_mode, nda::range(n_mode), stationary);
  mpi->comm.barrier();
  lap("7 per-mode output and hessian");
  app_log(2, "run_lr_partners timer: {:<52s} {:9.3f} s, of which not attributed {:.3f} s", "total", MPI_Wtime() - start,
          MPI_Wtime() - start - lapped);
  return std::pair{std::move(niter_mode), std::move(Delta_mu_mode)};
}

}  // namespace methods
