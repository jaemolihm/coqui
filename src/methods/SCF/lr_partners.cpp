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
#include "nda/blas.hpp"
#include "utilities/check.hpp"
#include "utilities/kpoint_utils.hpp"
#include "utilities/lr_utils.hpp"

namespace methods {

namespace {

/// A source operation whose residual r(S), or a transpose parity whose residual, reaches this is not used
constexpr double covariance_limit = 1e-4;

/// product(a, b) = index of S_a∘S_b in ops (R_{ab} = R_a R_b); ops must be closed
nda::array<long, 2> product_table(std::vector<utils::symm_op> const& ops) {
  const long n = ops.size();
  nda::array<long, 2> product(n, n);
  product = -1;
  for (long a = 0; a < n; ++a)
    for (long b = 0; b < n; ++b) {
      for (long c = 0; c < n && product(a, b) < 0; ++c) {
        bool equal = true;
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) {
            double value = 0.0;
            for (int l = 0; l < 3; ++l) value += ops[a].R(i, l) * ops[b].R(l, j);
            equal = equal && std::abs(value - ops[c].R(i, j)) < 1e-8;
          }
        if (equal) product(a, b) = c;
      }
      utils::check(product(a, b) >= 0, "find_lr_partners: the operations are not closed under composition");
    }
  return product;
}

}  // namespace

lr_source_overlaps source_overlaps(utils::mpi_context_t<mpi3::communicator>& mpi, response_stars const& stars,
                                   nda::array_const_view<ComplexType, 5> V_mskij) {
  auto const& k = stars.k;
  const auto product = product_table(stars.operations);
  const long n_g = stars.operations.size(), n_h = 2 * n_g, nk = k.rep.size(), nr = k.representatives.size();
  const long n_mode = V_mskij.extent(0), ns = V_mskij.extent(1), nb = V_mskij.extent(3);
  utils::check(V_mskij.extent(2) == nk && nb == stars.sewing_right.shape()[1] && V_mskij.extent(4) == nb,
               "find_lr_partners: the sources are ({}, {}, {}, {}, {}), expected every k of the mesh ({}) and {} bands",
               n_mode, ns, V_mskij.extent(2), nb, V_mskij.extent(4), nk, stars.sewing_right.shape()[1]);
  // element h = (g, θ) has the index g + θ n_g
  auto compose = [&](long a, long b) { return product(a % n_g, b % n_g) + ((a / n_g) ^ (b / n_g)) * n_g; };
  const auto trivial = stars.invariant_character();
  lr_source_overlaps overlaps{nda::array<ComplexType, 3>::zeros({n_g + 1, n_mode, n_mode}), std::vector<long>(n_g, 0)};
  nda::array<double, 1> fixed = nda::zeros<double>(n_h);
  nda::array<ComplexType, 4> frame_tensor(n_h, n_mode, ns, nb * nb);
  nda::array<ComplexType, 2> at_member(nb, nb), at_k0(nb, nb), tmp(nb, nb), T(n_mode, n_mode);
  auto all = nda::range::all;
  for (long slot = mpi.comm.rank(); slot < nr; slot += mpi.comm.size()) {
    const long k0 = k.representatives[slot];
    // 1. members i = g_i k0 of the star, and the stabilizer of k0 (the identity is the mapping of k0 to itself)
    std::vector<long> members, stabilizer{k0};
    for (long i = 0; i < nk; ++i)
      if (k.slot[i] == slot) members.push_back(i);
    for (long i = nk; i < long(k.target.size()); ++i)
      if (k.target[i] == k0) stabilizer.push_back(i);
    utils::check(long(members.size() * stabilizer.size()) == n_h, "find_lr_partners: {} members and {} stabilizers of a star of {} elements",
                 members.size(), stabilizer.size(), n_h);
    auto element = [&](long i) { return k.operation[i] + (k.anti[i] ? n_g : 0); };
    // 2. Ṽ_m(g_i∘s; k0) = s⁻¹ (g_i⁻¹ V_m(i))
    std::vector<long> point(n_h, -1);
    for (long i : members)
      for (long s : stabilizer) point[compose(element(i), element(s))] = i;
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
            frame_tensor(compose(element(i), element(s)), m, is, all) = nda::reshape(at_k0, std::array<long, 1>{nb * nb});
          }
        }
    // 3. e = S_e for e < n_g and Θ = (identity, 1) for e = n_g, the identity being operation 0 of the stars:
    //    <V_m|e V_n> += 1/|stab| Σ_h <Ṽ_m(e∘h), Ṽ_n(h)>, and the number of points fixed by e: Σ_h [e h k0 = h k0] / |stab|
    for (long e = 0; e <= n_g; ++e) {
      T() = ComplexType(0.0);
      for (long h = 0; h < n_h; ++h) {
        auto A = nda::reshape(frame_tensor(h, nda::ellipsis{}), std::array<long, 2>{n_mode, ns * nb * nb});
        auto B = nda::reshape(frame_tensor(compose(e, h), nda::ellipsis{}), std::array<long, 2>{n_mode, ns * nb * nb});
        nda::blas::gemm(ComplexType(1), A, nda::dagger(B), ComplexType(1), T);  // T(n, m) = <Ṽ_m(e∘h)|Ṽ_n(h)>
      }
      for (long m = 0; m < n_mode; ++m)
        for (long n = 0; n < n_mode; ++n) overlaps.M(e, m, n) += T(n, m) / double(stabilizer.size());
    }
    for (long e = 0; e < n_h; ++e)
      for (long h = 0; h < n_h; ++h) fixed(e) += double(point[compose(e, h)] == point[h]) / double(stabilizer.size());
  }
  mpi.comm.all_reduce_in_place_n(overlaps.M.data(), overlaps.M.size(), std::plus<>{});
  mpi.comm.all_reduce_in_place_n(fixed.data(), fixed.size(), std::plus<>{});
  for (long g = 0; g < n_g; ++g) overlaps.n_fixed[g] = std::lround(fixed(g) + fixed(g + n_g));
  return overlaps;
}

std::vector<utils::symm_op> mesh_operations(nda::array<double, 2> const& kpts_crys,
                                            std::vector<utils::symm_op> const& ops, std::array<double, 3> const& Q) {
  // S k = k Rinv (crystal rows)
  auto image = [](utils::symm_op const& op, double x, double y, double z) {
    std::array<double, 3> out{};
    for (int a = 0; a < 3; ++a) out[a] = x * op.Rinv(0, a) + y * op.Rinv(1, a) + z * op.Rinv(2, a);
    return out;
  };
  std::vector<utils::symm_op> out;
  for (auto const& op : ops) {
    const auto SQ = image(op, Q[0], Q[1], Q[2]);
    bool keeps = utils::is_q_gamma(nda::array<double, 1>{SQ[0] - Q[0], SQ[1] - Q[1], SQ[2] - Q[2]});
    for (long i = 0; keeps && i < kpts_crys.extent(0); ++i) {
      const auto Sk = image(op, kpts_crys(i, 0), kpts_crys(i, 1), kpts_crys(i, 2));
      keeps = utils::find_kpoint(kpts_crys, Sk[0], Sk[1], Sk[2], 1e-8) >= 0;
    }
    if (keeps) out.push_back(op);
  }
  return out;
}

lr_partner_set find_lr_partners(utils::mpi_context_t<mpi3::communicator>& mpi, std::unique_ptr<response_stars> group,
                                nda::array_const_view<ComplexType, 5> DeltaH0_mskij) {
  lr_partner_set set;
  set.group = std::move(group);
  auto const& ops = set.group->operations;
  const long n_g = ops.size(), n_mode = DeltaH0_mskij.extent(0);
  const auto product = product_table(ops);
  // 1. <V_m|S V_n> and <V_m|Θ V_n> from the sources on the stars; operation 0 is the identity
  const auto overlaps = source_overlaps(mpi, *set.group, DeltaH0_mskij);
  // 2. η from ‖Θ ΔV_m - η ΔV_m‖² / ‖ΔV_m‖² = 2 - 2η Re<ΔV_m|Θ ΔV_m> / <ΔV_m|ΔV_m>, rms over the sources
  const auto norm = mf::mode_norms(nda::matrix<ComplexType>(overlaps.M(0, nda::ellipsis{})));
  const long n_nonzero = n_mode - std::count(norm.begin(), norm.end(), 0.0);
  utils::check(n_nonzero > 0, "find_lr_partners: all sources vanish");
  for (int eta : {1, -1}) {
    double miss = 0.0;
    for (long m = 0; m < n_mode; ++m)
      if (norm[m] > 0.0) miss += 2.0 - 2.0 * double(eta) * overlaps.M(n_g, m, m).real() / (norm[m] * norm[m]);
    if (miss < covariance_limit * covariance_limit * double(n_nonzero)) set.eta = eta;
  }
  if (set.eta == 0) {
    app_log(1, "Irrep partners: the sources have no common transpose parity ΔV(-k-Q) = ±ΔV(k)^T");
    return set;
  }
  // 3. the finder on the root, with the overlaps of the spatial operations
  if (mpi.comm.root()) {
    auto result = mf::find_irrep_partners(overlaps.M(nda::range(0, n_g), nda::range::all, nda::range::all), product,
                                          overlaps.n_fixed, covariance_limit);
    set.irreps = std::move(result.irreps);
    double max_dropped = 0.0;
    for (long g = 0; g < n_g; ++g) {
      if (std::binary_search(result.operations.begin(), result.operations.end(), g))
        set.max_defect = std::max(set.max_defect, result.residual[g]);
      else
        max_dropped = std::max(max_dropped, result.residual[g]);
    }
    long n = 0;
    for (auto const& p : set.irreps) n += p.dim * p.partner.extent(0);
    const long n_kept = result.operations.size();
    app_log(1, "Irrep partners: {} modes spanning {} dimensions; {} of {} operations in use, largest residual {:.2e}{}",
            n_mode, n, n_kept, n_g, set.max_defect,
            n_kept < n_g ? fmt::format(" ({} operations not used, residual up to {:.2e})", n_g - n_kept, max_dropped) : "");
    for (auto const& p : set.irreps) {
      long fixed = 0;
      for (long g : p.subgroup) fixed += overlaps.n_fixed[g];
      std::string chi;
      for (auto c : p.chi) chi += fmt::format(" ({:.3f},{:.3f})", c.real(), c.imag());
      app_log(1, "Irrep partners: irrep of dimension {}, {} copies, |H| = {}, {} k representatives, chi ={}", p.dim,
              p.partner.extent(0), p.subgroup.size(), fixed / (2 * long(p.subgroup.size())), chi);
    }
  }
  // 5. broadcast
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

lr_partner_set find_lr_partners(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& thc,
                                std::vector<utils::symm_op> const& parent_ops, std::array<double, 3> const& Q,
                                nda::array_const_view<ComplexType, 5> DeltaH0_mskij) {
  const auto ops = mesh_operations(nda::array<double, 2>(thc.MF()->kpts_crystal()), parent_ops, Q);
  std::vector<long> seed_k, seed_q;
  if (utils::is_q_gamma(nda::array<double, 1>{Q[0], Q[1], Q[2]})) {
    auto parent = thc.MF()->parent_mf();
    utils::check(parent != nullptr, "find_lr_partners: the mean field is not a full-BZ view");
    seed_k.resize(parent->nkpts_ibz());
    seed_q.resize(parent->nqpts_ibz());
    std::iota(seed_k.begin(), seed_k.end(), 0L);
    std::iota(seed_q.begin(), seed_q.end(), 0L);
  }
  return find_lr_partners(mpi, std::make_unique<response_stars>(mpi.comm, thc, ops, Q, seed_k, seed_q), DeltaH0_mskij);
}

void partner_source(utils::mpi_context_t<mpi3::communicator>& mpi, lr_partner_set const& set, long irrep, long alpha,
                    response_stars const& H_stars, nda::array_const_view<ComplexType, 5> DeltaH0_mskij,
                    math::shm::shared_array<Array_view_4D_t>& sOut_skij) {
  auto const& p = set.irreps[irrep];
  auto const& k = H_stars.k;
  const long n_mode = DeltaH0_mskij.extent(0), ns = DeltaH0_mskij.extent(1), nk = k.rep.size(),
             nb = DeltaH0_mskij.extent(3), nr = k.representatives.size();
  const auto ops = set.subgroup_operations(irrep);
  bool same_group = H_stars.operations.size() == ops.size();
  for (long g = 0; same_group && g < long(ops.size()); ++g)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) same_group = same_group && H_stars.operations[g].R(i, j) == ops[g].R(i, j);
  utils::check(same_group, "partner_source: the stars are not those of the subgroup of irrep {}", irrep);
  utils::check(DeltaH0_mskij.extent(2) == nk && n_mode == p.partner.extent(1) &&
                   sOut_skij.shape() == std::array<long, 4>{ns, nr, nb, nb},
               "partner_source: inconsistent shapes of the sources or of the output");
  const auto character = set.character(irrep);
  std::vector<std::vector<long>> members(nr);
  for (long i = 0; i < nk; ++i) members[k.slot[i]].push_back(i);
  // 1. φ(slot) = 1/|star| Σ_{i in star} g_i⁻¹ φ(i),  φ(i) = Σ_n partner(α, n) V_n(i)
  auto out = sOut_skij.local();
  nda::array<ComplexType, 2> phi(nb, nb), back(nb, nb), sum(nb, nb), tmp(nb, nb);
  sOut_skij.node_sync();
  for (long j = mpi.node_comm.rank(); j < ns * nr; j += mpi.node_comm.size()) {
    const long is = j / nr, slot = j % nr;
    sum() = ComplexType(0.0);
    for (long i : members[slot]) {
      phi() = ComplexType(0.0);
      for (long m = 0; m < n_mode; ++m) phi += p.partner(alpha, m) * DeltaH0_mskij(m, is, i, nda::ellipsis{});
      H_stars.rotate_back(i, character, phi, back, tmp);
      sum += back;
    }
    sum /= ComplexType(double(members[slot].size()));
    out(is, slot, nda::ellipsis{}) = sum;
  }
  sOut_skij.node_sync();
  // 2. average over the little group of each representative
  H_stars.project_little_group(mpi, sOut_skij, character);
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

std::string partner_path_ineligible_reason(thc_reader_t& thc, std::array<double, 3> const& Q,
                                           lr_partner_options const& options) {
  auto const& mf = *thc.MF();
  auto const& kernel = options.kernel;
  // 1. the run
  if (!mf.is_parent_unfold_view()) return "the mean field is not the full-BZ view of a symmetry-reduced one";
  if (!utils::is_q_gamma(nda::array<double, 1>{Q[0], Q[1], Q[2]})) return "q != 0";
  if (!(kernel.hartree && kernel.exchange) || options.exchange_static_W) return "the method is not HF, GW0 or GW";
  if (options.iter_alg != "GCR") return fmt::format("iter_alg '{}' is not GCR", options.iter_alg);
  if (kernel.has_sigma() && (!options.recompute_W || options.reuse_W))
    return "a GW kernel needs recompute_W = true and reuse_W = false: W is solved on the parent IBZ q points";
  // 2. the mean field and the THC
  if (mf.nspin() != 1 || mf.npol() != 1) return "spin-polarized or noncollinear mean field";
  if (!thc.dZ_incore()) return "the THC Coulomb kernel is not in core (storage = incore)";
  auto const& parent = *mf.parent_mf();
  for (auto const& op : parent.symm_list())
    if (std::abs(op.ft(0)) + std::abs(op.ft(1)) + std::abs(op.ft(2)) >= 1e-12)
      return "the symmetry operations of the mean field have fractional translations";
  // 3. the other inputs
  if (options.dynamic_source) return "dynamic source";
  if (options.embedding) return "embedding";
  if (options.ibc_or_DeltaV) return "DeltaX (IBC) or DeltaV_qPQ";
  if (options.qp_static_sigma) return "qp_static_sigma";
  if (options.split_sigma_terms) return "split_sigma_terms";
  if (options.include_xc) return "include_xc";
  if (options.exclude_hartree_head) return "exclude_hartree_head";
  if (options.unperturbed != "checkpoint") return "unperturbed is not 'checkpoint'";
  // 4. the THC pivot blocks and the rank grid
  const long n_blocks = thc.parent_thc().pivot_symmetry().block_start.size();
  if (!solvers::scr_coulomb_t::closed_blocks_fit_grid(thc.mpi()->comm.size(), n_blocks))
    return fmt::format("the THC has {} closed pivot blocks, fewer than the ranks along a (P, Q) axis of {} ranks", n_blocks,
                       thc.mpi()->comm.size());
  // 5. the stars of the operations that keep the mesh must be the IBZ of the mean field
  const nda::array<double, 2> kpts(mf.kpts_crystal());
  const auto ops = mesh_operations(kpts, mf::parent_symmetry_ops(mf::parent_symmetry_from_mf(parent), mf), Q);
  const long n_star = mesh_stars(kpts, ops, Q).representatives.size();
  if (n_star != parent.nkpts_ibz())
    return fmt::format("the {} operations that map the k mesh onto itself give {} stars, the mean field has {} IBZ k points; "
                       "use a k mesh with the symmetry of the point group (equal divisions)", ops.size(), n_star,
                       parent.nkpts_ibz());
  return "";
}

}  // namespace methods
