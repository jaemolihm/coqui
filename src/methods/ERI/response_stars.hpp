#ifndef COQUI_RESPONSE_STARS_HPP
#define COQUI_RESPONSE_STARS_HPP

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include "methods/ERI/lr_star_probe.hpp"
#include "methods/ERI/pivot_symmetry.hpp"
#include "nda/blas.hpp"
#include "numerics/shared_array/nda.hpp"
#include "numerics/nda_functions.hpp"
#include "nda/lapack.hpp"
#include "utilities/lr_utils.hpp"

namespace methods {

/// Mapping from full-BZ k-index to IBZ representative in the rotated orbital
/// gauge (zero band rotation: G(k) = G(k_ibz) if !kp_trev(k), else G(k_ibz)^T).
struct ibz_G_map_t {
  nda::array<int, 1> kp_to_ibz;   // length nk_full, values in [0, nk_ibz)
  nda::array<bool, 1> kp_trev;    // length nk_full
  long nk_ibz = 0;
};

/**
 * Law of one perturbation on the response stars: S ΔV = χ(S) ΔV for the spatial operations, ΔV(-k-Q) = η ΔV(k)^T.
 * A response ΔA of that perturbation then obeys ΔA(Sk) = χ* u^L† ΔA(k) u^R and ΔA(-Sk-Q) = η χ* u^L† ΔA(k)^T u^R.
 */
struct star_character {
  std::vector<ComplexType> chi;   // χ(S) for response_stars::operations
  int eta = 1;                    // η = ±1
  /// χ ≡ 1 and η = 1: the only case with Δμ and a response head Δh
  bool invariant() const {
    return eta == 1 && std::all_of(chi.begin(), chi.end(), [](ComplexType c) { return std::abs(c - 1.0) < 1e-12; });
  }
};

/// Mapping from a representative to each member of a star of mesh points k under the spatial operations (k -> Sk) and
/// the transpose members k -> -Sk-Q (antiunitary).
struct mesh_stars {
  nda::array<int, 1> rep;
  std::vector<long> representatives, slot;
  std::vector<long> star_size;  ///< at a representative: number of mesh points of its star; 0 elsewhere
  // First one mapping per mesh point, then all nontrivial stabilizers of
  // each representative. Their products cover the whole group action.
  std::vector<long> target, operation;
  std::vector<bool> anti;

  /// sqrt of the star size of each slot: the full-BZ norm of an array on the slots counts slot j slot_weight_j² times
  std::vector<double> slot_weight() const {
    std::vector<double> w;
    for (long ik : representatives) w.push_back(std::sqrt(double(star_size[ik])));
    return w;
  }

  mesh_stars(nda::array<double, 2> const& pts, std::vector<utils::symm_op> const& ops, std::array<double, 3> const& Q,
             std::vector<long> const& seed_reps = {})
      : rep(pts.extent(0)), star_size(pts.extent(0)) {
    slot.resize(rep.size());
    target.resize(rep.size());
    operation.resize(rep.size());
    anti.resize(rep.size());
    rep = -1;
    auto add_star = [&](int i) {
      representatives.push_back(i);
      for (int member = 0; member < 2 * int(ops.size()); ++member) {
        const int g = member % int(ops.size());
        bool tr = member >= int(ops.size());
        double y[3]{};
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) y[a] += pts(i, b) * ops[g].Rinv(b, a);
        if (tr) for (int a = 0; a < 3; ++a) y[a] = -y[a] - Q[a];
        auto j = utils::find_kpoint(pts, y[0], y[1], y[2], 1e-8);
        utils::check(j >= 0, "response stars: operation {} takes point {} off the mesh", g, i);
        utils::check(rep(j) < 0 || rep(j) == i, "response stars: parent operations do not form disjoint stars");
        if (j == i && member != 0) {
          anti.push_back(tr);
          target.push_back(i);
          operation.push_back(g);
        }
        if (rep(j) >= 0) continue;
        anti[j] = tr;
        target[j] = j;
        operation[j] = g;
        rep(j) = i;
        slot[j] = representatives.size() - 1;
        ++star_size[i];
      }
      utils::check(rep(i) == i && operation[i] == 0, "response stars: expected identity first");
    };
    for (long s : seed_reps) {
      utils::check(s >= 0 && s < rep.size(), "response stars: seed representative {} out of range [0, {})", s, rep.size());
      utils::check(rep(s) < 0,
                   "response stars: need a mean field and q points reduced with the parent group and time reversal: the IBZ points {} and {} "
                   "lie in one star (a mean field made without time reversal, or with no_q_sym). Solve without the symmetry: "
                   "perturbation_symmetry = False (run_lr, run_lr_efield, run_phonon).", rep(s), s);
      add_star(int(s));
    }
    for (int i = 0; i < rep.size(); ++i) {
      if (rep(i) >= 0) continue;
      add_star(i);
    }
  }

  /// Factor of the member (or stabilizer) i: χ(S)*, times η for an antiunitary one
  ComplexType factor(long i, star_character const& c) const {
    return std::conj(c.chi[operation[i]]) * double(anti[i] ? c.eta : 1);
  }
};

/// ΔW of a node on the response stars, read by lr_gw::evaluate_sigma instead of the local tiles of dDeltaW_tqPQ
struct lr_node_W {
  nda::array_const_view<ComplexType,4> q_t_PQ;   ///< (q slot, τ − t0, P, Q), node-shared
  long t0;                                       ///< first τ of the node
};

/// Physical (τ, R, P, Q) tile of a W(t,R) on the ranks: processor grid, block size, origin and local shape
struct lr_W_tile { std::array<long,4> grid, block, origin, shape; };

/**
 * Stars of the k and q meshes for a perturbation of wavevector Q (crystal coordinates) under the operations of a group H
 * that keep Q (SQ = Q + G) and under the transpose k -> -k-Q: geometry of (Q, H) only, the law of one perturbation is a
 * star_character. A response ΔA(k) has the left leg at k+Q and the right leg at k (ΔA(q): q+Q and q).
 */
struct response_stars {
  std::array<double,3> Q;
  mesh_stars k, q;
  std::vector<utils::symm_op> operations;
  pivot_symmetry_t piv;
  nda::array<long,1> kpq;                    // index of k+Q for every k of the mesh
  // (g, P) e^{iQ·L_P(g)}, L_P the lattice vector of S⁻¹ r_P = r_π(P) + L_P with S = {R|t} = operations[g],
  // S⁻¹ r = R⁻¹ (r - t); ones at Q = G
  nda::array<ComplexType,2> phase_Q;
  // u of every member (and stabilizer) of the k stars: X(i) = (S X(k)) u_right and X(i+Q) = (S X(k+Q)) u_left
  math::shm::shared_array<nda::array_view<ComplexType,3>> sewing_right;
  std::optional<math::shm::shared_array<nda::array_view<ComplexType,3>>> sewing_left;   // at Q != 0 only, else u_left = u_right

  response_stars(auto& thc, std::vector<utils::symm_op> const& ops, std::array<double,3> const& Q_,
                 std::vector<long> const& seed_k_reps = {}, std::vector<long> const& seed_q_reps = {})
      : Q(Q_),
        k(nda::array<double, 2>(thc.MF()->kpts_crystal()), ops, Q, seed_k_reps),
        q(qpts_to_crystal(*thc.MF(), thc.MF()->Qpts()), ops, Q, seed_q_reps),
        sewing_right(*thc.mpi(), {long(k.target.size()),long(thc.MF()->nbnd()),long(thc.MF()->nbnd())}) {
    operations = ops;
    const bool at_gamma = utils::is_q_gamma(nda::array<double,1>{Q[0], Q[1], Q[2]});
    if (!at_gamma) sewing_left.emplace(*thc.mpi(), sewing_right.shape());
    kpq = nda::array<long,1>(k.rep.size());
    utils::calculate_kpq_map(nda::array<double, 2>(thc.MF()->kpts_crystal()), nda::array<double,1>{Q[0], Q[1], Q[2]}, kpq);
    // A tile-local orbit is well defined only for a group: a list with missing compositions could reference an
    // uncomputed pair.
    utils::symm_product_table(ops);
    const long nk = k.rep.size(), nb = thc.MF()->nbnd(), np = thc.Np();
    utils::check(thc.MF()->nspin() == 1 && np >= nb, "response stars: require one spin channel and Np >= nbnd");
    app_log(2, "response stars: {} unitary operations, {} / {} k and {} / {} q representatives",
            ops.size(), k.representatives.size(), nk, q.representatives.size(), q.rep.size());
    piv = make_pivot_permutations(thc, ops);
    auto maps = [&](auto const& pts, mesh_stars const& star, auto& perm, auto& phase, auto label) {
      const long n = star.target.size();
      nda::array<double,2> points(n,3);
      nda::array<int,1> rep(n), op(n);
      nda::array<bool, 1> skip(n);
      skip = false;
      for (long a = 0; a < n; ++a) {
        long i = star.target[a];
        points(a,nda::range::all) = pts(i,nda::range::all);
        // For Θg (member i = -Sk-Q) use the unitary phase at Sk = -(i+Q) and conjugate the whole lifted X.
        if (star.anti[a]) for (int c = 0; c < 3; ++c) points(a,c) = -points(a,c) - Q[c];
        rep(a) = star.rep(i);
        op(a) = star.operation[a];
      }
      nda::array<long,2> perm_a(n, np);
      nda::array<ComplexType,2> phase_a(n, np);
      detail::fill_pivot_maps(points, rep, op, skip, ops, piv.pivots, piv.mesh, piv.op_perm, perm_a, phase_a, label);
      for (long a = 0; a < n; ++a)
        if (star.anti[a]) for (long p = 0; p < np; ++p) phase_a(a,p) = std::conj(phase_a(a,p));
      piv.adopt(perm, std::move(perm_a));
      piv.adopt(phase, std::move(phase_a));
    };
    maps(nda::array<double, 2>(thc.MF()->kpts_crystal()), k, piv.k_perm, piv.k_phase, "k");
    maps(qpts_to_crystal(*thc.MF(), thc.MF()->Qpts()), q, piv.q_perm, piv.q_phase, "q");
    // phase_Q(g,P) = e^{iQ·L_P}, from the pivot phase at Q (aborts if an operation does not keep Q):
    // e^{iy·r_P} / e^{iQ·r_π(P)} = e^{iQ·L_P} e^{iy·t}, r_P = R (r_π(P) + L_P) + t, y = Rinv_g^T Q = Q + G
    {
      const nda::array<double,1> x_Q{Q[0], Q[1], Q[2]};
      nda::array<ComplexType,1> phase(np), ph_Q(np);
      phase_Q = nda::array<ComplexType,2>(long(ops.size()), np);
      for (long g = 0; g < long(ops.size()); ++g) {
        const double d = detail::fill_pivot_phase(ops[g], x_Q, x_Q, piv.op_perm(g, nda::range::all), piv.pivots, piv.mesh, phase, ph_Q);
        utils::check(d <= 1e-6, "response stars: operation {} does not keep Q (residual {:.3e})", g, d);
        phase_Q(g, nda::range::all) = phase;
        // times e^{-iy·t}, for the operations with a translation
        if (not utils::has_translation(ops[g])) continue;
        auto const t = ops[g].translation();
        double yt = 0.0;
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) yt += ops[g].Rinv(b,a) * Q[b] * t(a);
        phase_Q(g, nda::range::all) *= std::exp(ComplexType(0.0, -2.0 * M_PI * yt));
      }
    }
    // Sewing of the two legs. Unitary member i = Sk: X(i) = (S X(k)) u_right, X(i+Q) = (S X(k+Q)) u_left, with
    // (S X(p)) = diag(φ) perm(X(p)), φ = k_phase at k, times phase_Q at k+Q. Antiunitary member i = -Sk-Q:
    // X(i+Q) = (S X(k))* u_left, X(i) = (S X(k+Q))* u_right. Then M_member = χ* u_left† M_rep u_right (transposed M_rep
    // and a factor η for Θ). The initially zeroed shared window has one global writer per action.
    // Complete all writes before inter-node reduction or any subsequent read.
    for (long aidx = thc.mpi()->comm.rank(); aidx < sewing_right.shape()[0]; aidx += thc.mpi()->comm.size()) {
      const long i = k.target[aidx], rep = k.rep(i);
      const bool anti = k.anti[aidx];
      for (int side = 0; side < (sewing_left ? 2 : 1); ++side) {
        const bool left = (side == 1);
        const bool shifted = (left != anti);             // true: the rotated X is the one at k+Q
        const long src = shifted ? kpq(rep) : rep, dst = left ? kpq(i) : i;
        auto u = (left ? *sewing_left : sewing_right).local()(aidx, nda::ellipsis{});
        // 0. the identity member: u = 1 on the active bands, zero on the padded rows and columns (keep_multiplets)
        if (k.operation[aidx] == 0 && !anti) {
          for (long b = 0; b < thc.MF()->nbnd_k(dst); ++b) u(b, b) = 1.0;
          continue;
        }
        // 1. a = diag(phase) perm(X_src), conjugated for an antiunitary member
        auto xr = thc.X(0, 0, src);
        nda::array<ComplexType, 2> a(np, nb), xm(thc.X(0, 0, dst));
        for (long p = 0; p < np; ++p) {
          ComplexType phase = piv.k_phase(aidx,p);
          if (shifted) phase *= anti ? std::conj(phase_Q(k.operation[aidx],p)) : phase_Q(k.operation[aidx],p);
          for (long b = 0; b < nb; ++b) {
            auto x = xr(piv.k_perm(aidx,p), b);
            a(p,b) = phase * (anti ? std::conj(x) : x);
          }
        }
        // 2. u = argmin ||a u - X_member||_F by least squares (minimum-norm solution)
        nda::matrix<ComplexType, nda::F_layout> fit(a), rhs(xm);
        nda::array<double, 1> s(nb);
        int rank = 0;
        auto info = nda::lapack::gelss(fit, rhs, s, -1.0, rank);
        // 3. a has rank nbnd_k(src): the columns b >= nbnd_k(src) of a and X_member are zero (keep_multiplets), so the
        //    minimum-norm u is zero on the padded rows and columns. The member and its source have one active band count
        //    because mf::set_nbnd_k copies the IBZ count to every k of the star and the response stars are subsets of the stars.
        const long nb_act = thc.MF()->nbnd_k(dst);
        utils::check(nb_act == thc.MF()->nbnd_k(src), "response stars: k={} and its source differ in active band count", dst);
        utils::check(info == 0 && rank == nb_act, "response stars: rank deficient collocation matrix at k={}: rank {}, active bands {}",
                     dst, rank, nb_act);
        u = rhs(nda::range(0, nb), nda::range::all);
        nda::array<ComplexType, 2> res(np, nb), unit(nb, nb);
        nda::blas::gemm(ComplexType(1), a, u, ComplexType(0), res);
        res -= xm;
        nda::blas::gemm(ComplexType(1), nda::dagger(u), u, ComplexType(0), unit);
        for (long b = 0; b < nb_act; ++b) unit(b,b) -= 1.0;
        auto err = nda::frobenius_norm(res) / nda::frobenius_norm(xm);
        auto dev = nda::frobenius_norm(unit) / std::sqrt(double(nb_act));
        utils::check(err < 1e-8 && dev < 1e-8, "response stars: k={} sewing fit {:.3e}, unitarity {:.3e}", dst, err, dev);
      }
    }
    sewing_right.all_reduce_parallel();
    if (sewing_left) sewing_left->all_reduce_parallel();
    app_log(2,"response stars: shared sewing {} actions, {:.6f} GiB/node",k.target.size(),
            double(k.target.size())*nb*nb*sizeof(ComplexType)*(sewing_left ? 2 : 1)/(1L<<30));
  }

  // The source tile must contain every image used by the direct Σ gather.
  // A transpose member exchanges the two pivot axes.
  bool local_W(auto const& W) const {
    auto org = W.origin(), ext = W.local_shape();
    int ok = 1;
    for (long i = 0; i < q.rep.size(); ++i)
      for (int a : {2,3}) {
        int b = q.anti[i] ? 5-a : a;
        for (long p = org[a]; p < org[a]+ext[a]; ++p) {
          long src = piv.q_perm(i,p);
          if (src < org[b] || src >= org[b]+ext[b]) ok = 0;
        }
      }
    MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, W.communicator()->get());
    return ok != 0;
  }

  /// Head contraction of the full-BZ q written on its parent IBZ point: out(π_q p) = φ_q(p) chi(p), conjugated if q is an
  /// antiunitary image, for the head vector chi of q. Called by the inverse-dielectric head of ΔW and by star_W_builder.
  void rotate_star_bar_head(long q_full, nda::ArrayOfRank<1> auto const& chi, nda::array<ComplexType,1>& out) const {
    for (long p = 0; p < chi.extent(0); ++p) {
      const ComplexType v = chi(p) * piv.q_phase(q_full, p);
      out(piv.q_perm(q_full, p)) = q.anti[q_full] ? std::conj(v) : v;
    }
  }
  star_character invariant_character() const { return {std::vector<ComplexType>(operations.size(), 1.0), 1}; }

  /// Factor of the member (or stabilizer) i of the k stars
  ComplexType factor(long i, star_character const& c) const { return k.factor(i, c); }

  /// dst = χ* u_left† src u_right, or η χ* u_left† src^T u_right for an antiunitary member i (at fixed τ or iω the
  /// transpose acts as such, not as an elementwise conjugation).
  void rotate(long i, star_character const& character, auto const& src, auto&& dst, auto& tmp) const {
    auto u_right = sewing_right.local()(i, nda::ellipsis{});
    auto u_left = sewing_left ? sewing_left->local()(i, nda::ellipsis{}) : u_right;
    const ComplexType f = factor(i, character);
    if (k.anti[i]) nda::blas::gemm(f, nda::dagger(u_left), nda::transpose(src), ComplexType(0), tmp);
    else nda::blas::gemm(f, nda::dagger(u_left), src, ComplexType(0), tmp);
    nda::blas::gemm(ComplexType(1), tmp, u_right, ComplexType(0), dst);
  }

  /// The inverse of rotate: src = χ u_left dst u_right†, or its transpose for an antiunitary member (or stabilizer) i, on
  /// the active bands. It takes a matrix at the member back to the representative. Called by source_overlaps and
  /// partner_source (SCF/lr_partners.cpp), which need the sources rotated to the representatives.
  void rotate_back(long i, star_character const& character, auto const& at_member, auto&& at_rep, auto& tmp) const {
    auto u_right = sewing_right.local()(i, nda::ellipsis{});
    auto u_left = sewing_left ? sewing_left->local()(i, nda::ellipsis{}) : u_right;
    // 1. A = factor^* u_left at_member u_right†  (|factor| = 1, u unitary on the active bands)
    nda::blas::gemm(std::conj(factor(i, character)), u_left, at_member, ComplexType(0), tmp);
    nda::blas::gemm(ComplexType(1), tmp, nda::dagger(u_right), ComplexType(0), at_rep);
    // 2. antiunitary i: at_rep = A^T
    if (k.anti[i])
      for (long a = 0; a < at_rep.extent(0); ++a)
        for (long b = 0; b < a; ++b) std::swap(at_rep(a, b), at_rep(b, a));
  }

  /// Fill every representative slot of the star set `to` from the compact array `src` of this star set, where this
  /// set is the larger group (`to`'s group is a subgroup, both on the same mesh):
  ///   dst(l, s) = src(l, slot of i) if i is a representative of this set, else  g_i · src(l, slot of rep(i)),
  /// with i the representative of slot s of `to` and g_i the operation that takes rep(i) to i (rotate). Leading axes
  /// l (iω, spin, ...) are shared. src is (L, nk_this, nb, nb) and dst is (L, nk_to, nb, nb), both node-shared; the
  /// leading extents are flattened. Called by run_lr_efield_calc to hand B(iω) and Σ''(iω) from the stars of the group
  /// to those of each subgroup H. The matrices are invariant (star_character with χ ≡ 1, η = 1), as B and Σ'' are.
  void expand_to(auto& mpi, mesh_stars const& to, auto const& src, auto& dst) const {
    const long nb = sewing_right.shape()[1], nk_src = k.representatives.size(), nk_dst = to.representatives.size();
    const auto character = invariant_character();
    // 1. Flatten the leading axes: (L * nk, nb, nb)
    auto a = nda::reshape(src.local(), std::array<long, 3>{src.local().size()/(nb*nb), nb, nb});
    auto b = nda::reshape(dst.local(), std::array<long, 3>{dst.local().size()/(nb*nb), nb, nb});
    utils::check(a.extent(0) % nk_src == 0 && a.extent(0) / nk_src == b.extent(0) / nk_dst && b.extent(0) % nk_dst == 0,
                 "response_stars::expand_to: source ({} slots) and destination ({} slots) differ in their leading extents",
                 a.extent(0), b.extent(0));
    nda::array<ComplexType, 2> tmp(nb, nb);
    // 2. Each destination slot: copy at a representative of this set, else rotate its representative's matrix
    for (long j = mpi.node_comm.rank(); j < b.extent(0); j += mpi.node_comm.size()) {
      const long l = j / nk_dst, i = to.representatives[j % nk_dst];
      auto from = a(l * nk_src + k.slot[i], nda::ellipsis{});
      if (k.rep(i) == i) b(j, nda::ellipsis{}) = from;
      else rotate(i, character, from, b(j, nda::ellipsis{}), tmp);
    }
    dst.node_sync();
  }

  /// Average every representative slot of the compact response `a` over the little group G_k of its representative k
  /// (operations and transpose with g k = k), in place:
  ///   a(l, s) <- 1/|G_k| sum_{g in G_k} g · a(l, s)   (rotate, with the character of the perturbation).
  /// Returns ||P a - a|| / ||a|| over all slots. a is (L, nk_slots, nb, nb), node-shared; the leading axes l (τ, spin) are flattened.
  /// Called by lr_driver::apply_kernel on ΔF and ΔΣ. The response obeys the law of its source, so the part removed is numerical
  /// error; lr_driver warns if it is large, since then a kernel term breaks the symmetry. The error must not reach the next iteration: the
  /// lift to the star and the unpacking of the pivot pair orbits assume the law, and turn a part of ΔG that breaks it into a ΔG_PQ
  /// that is not of the form X M X†, which large cancelling V_PQ and W_PQ amplify.
  /// `lead`: the leading indices l to process (default: all), for a node that holds only those (ΔΣ before lr_gw::complete_sigma).
  /// `norm_of_a`, if given: ||a|| of the processed matrices, so that ratio * norm is the removed part.
  /// Collective on all nodes; the returned ratio sums the norms of the nodes (equal on every node if each holds all of `a`).
  double project_little_group(auto& mpi, auto& a, star_character const& character,
                              std::optional<std::vector<long>> const& lead = std::nullopt, double* norm_of_a = nullptr) const {
    const long nb = sewing_right.shape()[1], nk = k.representatives.size();
    auto m = nda::reshape(a.local(), std::array<long, 3>{a.local().size()/(nb*nb), nb, nb});
    utils::check(m.extent(0) % nk == 0, "response_stars::project_little_group: {} matrices on {} slots", m.extent(0), nk);
    // 1. The nontrivial elements of G_k per slot: the entries of `target` after the mesh points
    std::vector<std::vector<long>> stabilizers(nk);
    for (long i = k.rep.size(); i < long(k.target.size()); ++i) stabilizers[k.slot[k.target[i]]].push_back(i);
    // 2. The average, striped over the ranks of the node with the slot as the slow index: the group order differs between the slots
    const long nl = m.extent(0) / nk;
    const long nl_here = lead ? long(lead->size()) : nl;
    nda::array<ComplexType, 2> tmp(nb, nb), rot(nb, nb), sum(nb, nb);
    double norms[2]{};   // ||P a - a||², ||a||² of this node
    for (long n = mpi.node_comm.rank(); n < nl_here * nk; n += mpi.node_comm.size()) {
      const long slot = n / nl_here;
      const long l = lead ? (*lead)[n % nl_here] : n % nl;
      auto mj = m(l * nk + slot, nda::ellipsis{});
      norms[1] += std::pow(nda::frobenius_norm(mj), 2);
      auto const& group = stabilizers[slot];
      if (group.empty()) continue;
      sum = mj;
      for (long i : group) {
        rotate(i, character, mj, rot, tmp);
        sum += rot;
      }
      sum /= double(group.size() + 1);
      rot = sum - mj;
      norms[0] += std::pow(nda::frobenius_norm(rot), 2);
      mj = sum;
    }
    a.node_sync();
    mpi.node_comm.all_reduce_in_place_n(norms, 2, std::plus<>{});
    mpi.internode_comm.all_reduce_in_place_n(norms, 2, std::plus<>{});
    if (norm_of_a) *norm_of_a = std::sqrt(norms[1]);
    return norms[1] > 0.0 ? std::sqrt(norms[0] / norms[1]) : 0.0;
  }

  /// ||g a(k_rep) - a(i)|| / ||a|| over all members and stabilizers i of the k stars, for an array on every k of the mesh,
  /// (s, k, nb, nb) or (l, s, k, nb, nb): how well `a` obeys the law of `character`. Collective on comm; the caller sets the limit.
  double defect(auto& comm, auto const& a, star_character const& character) const {
    const long nk = k.rep.size(), nb = sewing_right.shape()[1];
    nda::array<ComplexType, 2> tmp(nb,nb), rot(nb,nb);
    double norms[2]{};
    const long ncheck = k.target.size();
    auto const m = nda::reshape(a, std::array<long,4>{a.size()/(nk*nb*nb), nk, nb, nb});   // (leading axes, k, nb, nb)
    for (long j = comm.rank(); j < m.extent(0)*ncheck; j += comm.size()) {
      auto block = [&](long i) { return m(j/ncheck, i, nda::ellipsis{}); };
      long idx = j % ncheck, i = k.target[idx];
      auto rhs = block(i);
      norms[1] += std::pow(nda::frobenius_norm(rhs), 2);
      if (k.operation[idx] == 0 && !k.anti[idx]) continue;
      rotate(idx, character, block(k.rep(i)), rot, tmp);
      rot -= rhs;
      norms[0] += std::pow(nda::frobenius_norm(rot), 2);
    }
    comm.all_reduce_in_place_n(norms, 2, std::plus<>{});
    return std::sqrt(norms[0] / std::max(norms[1], 1e-300));
  }
};

/// The (τ, R, P, Q) tile of `rank` of the packed W(t,R) on the response stars: utils::lr_W_q_local_dist over the
/// nh τ, nk R and n² pivot pairs. Called by star_W_builder::pack and star_slot_sizes.
inline lr_W_tile response_stars_W_tile(long nproc, long rank, long ranks_per_node, long nh, long nk, long n) {
  auto [grid, block] = utils::lr_W_q_local_dist(nproc, nh, n, ranks_per_node);
  std::array<long,4> shape{nh, nk, n, n}, org{};
  for (int i = 3; i >= 0; --i) {
    auto [lo, hi] = itertools::chunk_range(0, shape[i] / block[i], grid[i], rank % grid[i]);
    org[i] = lo * block[i];
    shape[i] = ((rank % grid[i] + 1 == grid[i]) ? shape[i] : hi * block[i]) - org[i];
    rank /= grid[i];
  }
  return {grid, block, org, shape};
}

/**
 * S3 pivot orbits restricted to a rank's tile. A split orbit has one representative on every participating rank, so the
 * unpack needs no MPI.
 * With `pool`, the ranks of the (P,Q) grid (one tile each), only one of the two mirror pairs (P,Q), (Q,P) gets a column
 * (mirror_pair_selected) and inverse() completes the tiles from the transpose law of a response,
 *   A(k)_QP = η A(-k-Q)_PQ   (A(R)_PQ = η e^{iQ·R} A(-R)_QP),
 * by computing the selected pairs at -k-Q too and sending them to the rank that holds (Q,P).
 */
struct response_pairs {
  pair_orbit_maps_t map;
  std::vector<long> cols;
  long p_origin;                      // first pivot of the local P range (rows of stars.phase_Q)
  nda::array<ComplexType,2> const& phase_Q;
  std::vector<long> const& output;
  // Accumulate each pair product into the consumed first leg, then transform it in place.
  nda::array<ComplexType,2> first, second;

  // Permutations depend only on the operation. Scan the shared dense matrix
  // in address order and scatter into the much shorter, private FFT row.
  // p and q are the pivots of a pair within the tile.
  struct lift_entry { long offset, column, p, q; };
  struct unpack_entry { uint32_t dst_pq, rep; uint16_t p, q; };
  // Gather lists of one mesh (k or q): the members of each representative and, per (operation, antiunitary), where each
  // pair column reads the representative's matrix
  struct star_lists {
    std::vector<std::vector<long>> members;
    std::vector<std::vector<lift_entry>> entries;
    std::array<long, 5> layout{};   // tile origin p0, q0; the matrix's first pivots a0, b0 and row stride
  };
  star_lists k_lists, q_lists;
  std::vector<std::vector<unpack_entry>> unpack_by_g;

  // The exchange of the mirror pairs, set up if `pool` is given. Messages hold (pair, output slot), pairs of one peer contiguous.
  struct peer_t { int rank; long begin, end; };   // the pairs [begin, end) of a message buffer go to or come from `rank`
  mpi3::communicator* pool;
  std::vector<long> partner;                             // per output slot, the mesh point -k-Q
  std::vector<std::vector<unpack_entry>> send_by_g;      // as unpack_by_g; dst_pq is the pair's index in send_slot
  std::vector<uint32_t> received_pq;                     // the unselected pairs of the tile, in the order of the peers
  std::vector<peer_t> send_peers, recv_peers;
  // the messages: peers one after the other, in each the output slots, in each the pairs [begin, end) of the peer
  nda::array<ComplexType,1> send_slot, send_buf, recv_buf;   // send_slot: all pairs to send of one slot

  // Lists for representative matrices whose element 0 is the pivot pair (a0, b0) and whose rows are `stride` apart
  void prepare_lists(star_lists& lists, mesh_stars const& mesh, response_stars const& stars, long p0, long q0,
                     long a0, long b0, long stride) const {
    std::array<long, 5> layout{p0, q0, a0, b0, stride};
    if (!lists.entries.empty()) {
      utils::check(lists.layout == layout, "response_pairs::prepare_lists: layout changed");
      return;
    }
    lists.layout = layout;
    lists.members.resize(mesh.representatives.size());
    lists.entries.resize(2 * stars.operations.size());
    for (long i = 0; i < mesh.rep.size(); ++i)
      lists.members[mesh.slot[i]].push_back(i);
    for (long op = 0; op < long(stars.operations.size()); ++op)
      for (int swap = 0; swap < 2; ++swap) {
        auto& list = lists.entries[2 * op + swap];
        list.reserve(map.reps.size());
        for (long j = 0; j < long(map.reps.size()); ++j) {
          auto [p, q] = map.reps[j];
          long u = stars.piv.op_perm(op, p0 + p), v = stars.piv.op_perm(op, q0 + q);
          long off = swap ? (v - a0) * stride + (u - b0) : (u - a0) * stride + (v - b0);
          list.push_back({off, j, p, q});
        }
        std::sort(list.begin(), list.end(), [](auto const& a, auto const& b) { return a.offset < b.offset; });
      }
  }

  /// Rows of all star members of representative `slot` of `mesh` from its matrix (in the layout of prepare_lists):
  ///   rows(R_i, column) = factor(i) a_P b_Q matrix[offset],   R_i = fft.mesh_slot(i),
  ///   unitary member i:      a_P = t_P phase_Q(g,P),   b_Q = t*_Q,
  ///   antiunitary member i:  a_P = t_P,                b_Q = t*_Q phase_Q(g,Q),   offset in the transposed matrix,
  /// with t = phase_table(i,·) (piv.k_phase or piv.q_phase: φ for a unitary and φ* for an antiunitary member) and
  /// g = mesh.operation[i].
  /// Called by lift_response_pairs (k mesh) and by the ΔW gather of the LR Σ (q mesh).
  void gather_star_members(response_stars const& stars, mesh_stars const& mesh, auto const& phase_table,
                           star_lists const& lists, long slot, star_character const& character, auto const& fft,
                           ComplexType const* matrix, auto&& rows) const {
    const long p0 = lists.layout[0], q0 = lists.layout[1];
    nda::array<ComplexType, 1> a(map.pair_op.extent(0)), b(map.pair_op.extent(1));
    for (long i : lists.members[slot]) {
      const bool anti = mesh.anti[i];
      const long op = mesh.operation[i];
      auto const& list = lists.entries[2 * op + anti];
      if (list.empty()) continue;
      // 1. the phase rows of this member over the tile
      const ComplexType factor = mesh.factor(i, character);
      for (long p = 0; p < a.size(); ++p)
        a(p) = factor * phase_table(i, p0 + p) * (anti ? ComplexType(1) : stars.phase_Q(op, p0 + p));
      for (long q = 0; q < b.size(); ++q)
        b(q) = std::conj(phase_table(i, q0 + q)) * (anti ? stars.phase_Q(op, q0 + q) : ComplexType(1));
      // 2. the pair columns
      auto* row = rows(fft.mesh_slot(i), nda::range::all).data();
      for (auto const& e : list)
        row[e.column] = a(e.p) * b(e.q) * matrix[e.offset];
    }
  }

  response_pairs(response_stars const& stars, auto const& mf, bool polarization, long p0, long np, long q0, long nq,
                 mpi3::communicator* pool_ = nullptr)
      : map(make_pair_orbit_maps(stars.piv, stars.operations,
                   polarization ? qpts_to_crystal(mf, mf.Qpts()) : nda::array<double,2>(mf.kpts_crystal()),
                   mf.kp_grid(), p0, np, q0, nq,
                   pool_ ? mirror_pair_mask(stars.piv.op_perm, p0, np, q0, nq) : nda::array<bool,2>{}, /*local_orbits=*/true)),
        p_origin(p0), phase_Q(stars.phase_Q), output((polarization ? stars.q : stars.k).representatives), pool(pool_) {
    const long nk = mf.nkpts(), n = map.reps.size();
    for (auto [p,q] : map.reps) cols.push_back(p * nq + q);
    // Keep map.src_slot in native lexicographic mesh order to match R_to_k_mesh_ordered directly.
    first.resize(nk,n);
    second.resize(nk,n);
    const long ng = stars.operations.size();
    const long nP_loc = map.pair_op.extent(0), nQ_loc = map.pair_op.extent(1);
    utils::check(nP_loc <= 65535 && nQ_loc <= 65535, "response_pairs: tile extent exceeds uint16_t");
    unpack_by_g.resize(ng);
    for (long p = 0; p < nP_loc; ++p)
      for (long q = 0; q < nQ_loc; ++q) {
        if (map.selected.size() && !map.selected(p, q)) continue;   // received
        int g = map.pair_op(p, q);
        unpack_by_g[g].push_back({uint32_t(p * nQ_loc + q), uint32_t(map.pair_rep(p, q)),
                                  uint16_t(p), uint16_t(q)});
      }
    app_log(2, "response stars: {} local pair columns {} / {}", polarization ? "Pi" : "exchange/Sigma", n, np*nq);
    if (pool)
      prepare_exchange(stars, polarization ? qpts_to_crystal(mf, mf.Qpts()) : nda::array<double,2>(mf.kpts_crystal()),
                       p0, np, q0, nq);
  }

  // Peers and lists of the mirror exchange of the constructor's tile; `pts` are the mesh points of the output. Collective on pool.
  void prepare_exchange(response_stars const& stars, nda::array<double,2> const& pts, long p0, long np, long q0, long nq) {
    // 1. the tiles {p0, np, q0, nq} of the ranks of the pool
    std::array<long,4> tile{p0, np, q0, nq};
    std::vector<long> tiles(4 * pool->size());
    pool->all_gather_n(tile.data(), 4, tiles.data());
    auto owner = [&](long P, long Q) {
      for (int r = 0; r < pool->size(); ++r)
        if (P >= tiles[4*r] && P < tiles[4*r] + tiles[4*r+1] && Q >= tiles[4*r+2] && Q < tiles[4*r+2] + tiles[4*r+3]) return r;
      utils::check(false, "response_pairs: no rank of the pool holds the pivot pair ({}, {})", P, Q);
      return -1;
    };
    // 2. partner momenta
    for (long i : output) {
      auto j = utils::find_kpoint(pts, -pts(i,0) - stars.Q[0], -pts(i,1) - stars.Q[1], -pts(i,2) - stars.Q[2], 1e-8);
      utils::check(j >= 0, "response_pairs: the point -k-Q of point {} is not on the mesh", i);
      partner.push_back(j);
    }
    // 3. send: the selected pairs (P,Q) with (Q,P) unselected, per owner of (Q,P), in row-major order of (P,Q)
    std::vector<std::vector<unpack_entry>> to(pool->size());
    std::vector<std::vector<uint32_t>> from(pool->size());
    for (long p = 0; p < np; ++p)
      for (long q = 0; q < nq; ++q) {
        const long P = p0 + p, Q = q0 + q;
        if (map.selected(p, q) && !mirror_pair_selected(stars.piv.op_perm, Q, P))
          to[owner(Q, P)].push_back({uint32_t(p * nq + q), uint32_t(map.pair_rep(p, q)), uint16_t(p), uint16_t(q)});
      }
    // 4. receive: the unselected pairs, per owner of the mirror, in the sender's order (column-major here)
    for (long q = 0; q < nq; ++q)
      for (long p = 0; p < np; ++p)
        if (!map.selected(p, q)) from[owner(q0 + q, p0 + p)].push_back(uint32_t(p * nq + q));
    // 5. the message layout, peers one after the other; the send entries are regrouped by operation
    send_by_g.resize(unpack_by_g.size());
    long nsend = 0;
    for (int r = 0; r < pool->size(); ++r) {
      if (to[r].size()) send_peers.push_back({r, nsend, nsend + long(to[r].size())});
      for (auto e : to[r]) {
        const int g = map.pair_op(e.p, e.q);
        e.dst_pq = uint32_t(nsend++);
        send_by_g[g].push_back(e);
      }
      if (from[r].size())
        recv_peers.push_back({r, long(received_pq.size()), long(received_pq.size() + from[r].size())});
      received_pq.insert(received_pq.end(), from[r].begin(), from[r].end());
      utils::check(long(std::max(to[r].size(), from[r].size()) * output.size()) <= std::numeric_limits<int>::max(),
                   "response_pairs: a mirror message of more than 2^31 elements");
    }
    send_slot.resize(nsend);
    send_buf.resize(nsend * output.size());
    recv_buf.resize(received_pq.size() * output.size());
  }

  // Sum both terms before unpacking: each has exactly one perturbed leg,
  // so the spatial character multiplies the sum once, for both time parities.
  // A(k)_PQ = χ(g)* e^{iQ·L_P(g)} θ_P θ*_Q A(R_g^T k)_{gP gQ} for the pair (P, Q) with representative (gP, gQ).
  // With `pool` the call is collective on it, also on a rank without columns, which only receives.
  void inverse(auto& fft, auto&& dst, star_character const& character, star_probe_t const* probe = nullptr) {
    if (cols.empty() && !pool) return;
    if (probe) probe->start("STAR_FFT");
    if (!cols.empty()) fft.R_to_k_mesh_ordered(first, first.extent(1) % 256 == 0);
    if (probe) { probe->stop("STAR_FFT"); probe->start("STAR_UNPACK"); }
    // Only the destination axis changes. Source slots, character and phase
    // remain indexed by the physical momentum, including antiunitary stars.
    // Group by spatial op g so src_row stays L2-resident and theta_P/Q L1-resident.
    nda::array<ComplexType,1> row_P(map.pair_op.extent(0));   // χ(g)* e^{iQ·L_P(g)} θ_P
    // set(e, A(point)_PQ) for every pair e of the lists
    auto unpack = [&](long point, std::vector<std::vector<unpack_entry>> const& lists, auto&& set) {
      for (long g = 0; g < long(lists.size()); ++g) {
        auto const& list = lists[g];
        if (list.empty()) continue;
        const ComplexType chi_conj = std::conj(character.chi[g]);
        for (long p = 0; p < row_P.size(); ++p) row_P(p) = chi_conj * phase_Q(g, p_origin + p) * map.theta_P(g, point, p);
        auto const* src_row = first(map.src_slot(g, point), nda::range::all).data();
        auto const* thP = row_P.data();
        auto const* thQ = map.theta_Q_conj(g, point, nda::range::all).data();
        for (auto const& e : list)
          set(e, thP[e.p] * thQ[e.q] * src_row[e.rep]);
      }
    };
    const long ns = output.size();
    for (long slot = 0; slot < ns; ++slot) {
      long i = output[slot];
      auto* dst_mat = dst(slot, nda::ellipsis{}).data();
      unpack(i, unpack_by_g, [&](unpack_entry const& e, ComplexType v) { dst_mat[e.dst_pq] = v; });
      if (!pool) continue;
      unpack(partner[slot], send_by_g, [&](unpack_entry const& e, ComplexType v) { send_slot(e.dst_pq) = v; });
      for (auto const& s : send_peers)
        std::copy(send_slot.data() + s.begin, send_slot.data() + s.end, send_buf.data() + s.begin * ns + slot * (s.end - s.begin));
    }
    if (probe) probe->stop("STAR_UNPACK");
    if (!pool) return;
    // the mirror pairs: A(k)_QP = η A(-k-Q)_PQ, received from the rank that computed (P,Q)
    if (probe) probe->start("STAR_MIRROR");
    std::vector<MPI_Request> requests(recv_peers.size() + send_peers.size());
    long n = 0;
    for (auto const& r : recv_peers)
      MPI_Irecv(recv_buf.data() + r.begin * ns, int((r.end - r.begin) * ns), MPI_C_DOUBLE_COMPLEX, r.rank, 0, pool->get(),
                &requests[n++]);
    for (auto const& s : send_peers)
      MPI_Isend(send_buf.data() + s.begin * ns, int((s.end - s.begin) * ns), MPI_C_DOUBLE_COMPLEX, s.rank, 0, pool->get(),
                &requests[n++]);
    MPI_Waitall(int(n), requests.data(), MPI_STATUSES_IGNORE);
    for (long slot = 0; slot < ns; ++slot) {
      auto* dst_mat = dst(slot, nda::ellipsis{}).data();
      for (auto const& r : recv_peers) {
        auto const* src = recv_buf.data() + r.begin * ns + slot * (r.end - r.begin);
        for (long m = r.begin; m < r.end; ++m) dst_mat[received_pq[m]] = double(character.eta) * src[m - r.begin];
      }
    }
    if (probe) probe->stop("STAR_MIRROR");
  }
};

/// Gather just the orbit columns needed by the local FFT from dense representative lifts X(k+Q) A(k) X(k)†, under the member
/// law of response_pairs::gather_star_members. `input` holds A on the k representatives of `stars`, in slot order.
/// Writes rows in lexicographic mesh order of `fft` for k_to_R_mesh_ordered / R_to_k_mesh_ordered.
/// Optional `diag_P` + `diag_accum` accumulates (2/nk) * sum_k factor(k) * M(op_perm(op(k), P), op_perm(op(k), P))
/// directly from the already-lifted representative matrices (for LR_HF on response stars Coulomb J).
/// Optional `probe` times the dense ZGEMM lift (P2A_GEMM), the node syncs around it (P2A_SYNC) and the gather into the
/// pair columns (P2A_GATHER).
inline void lift_response_pairs(auto& slab, response_stars const& stars, response_pairs& pairs,
                                auto const& fft, auto& thc, auto const& input, auto& output,
                                long p0, long q0, star_character const& character,
                                std::vector<long> const* diag_P = nullptr,
                                nda::array<ComplexType, 1>* diag_accum = nullptr,
                                star_probe_t const* probe = nullptr) {
  auto& team = *slab.node_comm();
  auto tile = slab.local();
  auto const& k = stars.k;
  auto const& piv = stars.piv;
  const long nr = k.representatives.size(), np = thc.Np(), nb = input.extent(2);
  const long batch_cap = tile.extent(0);
  pairs.prepare_lists(pairs.k_lists, k, stars, p0, q0, 0, 0, np);
  nda::array<ComplexType,2> tmp(np, nb);
  const double diag_scale = (diag_P && diag_accum) ? (2.0 / double(k.rep.size())) : 0.0;
  for (long start = 0; start < nr; start += batch_cap) {
    const long batch_n = std::min(batch_cap, nr - start);
    const long slot = start + team.rank();
    // Finish reading the previous batch before any owner overwrites its slab.
    if (probe) probe->start("P2A_SYNC");
    slab.node_sync();
    if (probe) { probe->stop("P2A_SYNC"); probe->start("P2A_GEMM"); }
    if (batch_n < team.size()) {
      // Split the batch_n * np output rows across all team.size() ranks so no ranks sit idle.
      const long total_rows = batch_n * np;
      const long nteam = long(team.size()), trank = long(team.rank());
      const long g0 = (total_rows * trank) / nteam;
      const long g1 = (total_rows * (trank + 1)) / nteam;
      for (long g = g0; g < g1; ) {
        const long b = g / np;
        const long r0 = g % np;
        const long r1 = std::min(np, r0 + (g1 - g));
        const long i = k.representatives[start + b];
        auto x = thc.X(0, 0, i);
        auto x_left = thc.X(0, 0, stars.kpq(i));
        auto x_sub = x_left(nda::range(r0, r1), nda::range::all);
        auto tmp_sub = tmp(nda::range(0, r1 - r0), nda::range::all);
        auto mat_sub = tile(b, nda::range(r0, r1), nda::range::all);
        nda::blas::gemm(ComplexType(1), x_sub, input(0, start + b, nda::ellipsis{}), ComplexType(0), tmp_sub);
        nda::blas::gemm(ComplexType(1), tmp_sub, nda::dagger(x), ComplexType(0), mat_sub);
        g += (r1 - r0);
      }
    } else if (team.rank() < batch_n && slot < nr) {
      const long i = k.representatives[slot];
      auto x = thc.X(0, 0, i);
      auto x_left = thc.X(0, 0, stars.kpq(i));
      auto matrix = tile(team.rank(), nda::ellipsis{});
      nda::blas::gemm(ComplexType(1), x_left, input(0, slot, nda::ellipsis{}), ComplexType(0), tmp);
      nda::blas::gemm(ComplexType(1), tmp, nda::dagger(x), ComplexType(0), matrix);
    }
    if (probe) { probe->stop("P2A_GEMM"); probe->start("P2A_SYNC"); }
    slab.node_sync();
    if (probe) probe->stop("P2A_SYNC");
    if (probe) probe->start("P2A_GATHER");
    // Stagger slab reads across ranks to reduce shared-L3/DRAM bank contention.
    for (long s = 0; s < batch_n; ++s) {
      const long src = (team.rank() + s) % batch_n;
      auto const* matrix = tile(src, nda::ellipsis{}).data();
      if (diag_P && diag_accum)
        for (long i : pairs.k_lists.members[start + src]) {
          const ComplexType dfac = diag_scale * stars.factor(i, character);
          const long op = k.operation[i];
          for (long P : *diag_P) {
            const long u = piv.op_perm(op, P);
            (*diag_accum)(P) += dfac * stars.phase_Q(op, P) * matrix[u * np + u];
          }
        }
      pairs.gather_star_members(stars, k, piv.k_phase, pairs.k_lists, start + src, character, fft, matrix, output);
    }
    if (probe) probe->stop("P2A_GATHER");
  }
}


/**
 * Reader of M(R) on the pair columns of the stars of H from an array on the orbits of the columns under the full group G0
 * (the stars `parent`), both restricted to one (P,Q) tile. M is real and invariant under G0: M(k)^† = M(k) and
 * M(-k) = M(k)^T give a real M(R), and the law M(k)_PQ = θ_P θ*_Q M(R_g^T k)_{πP,πQ} of make_pair_orbit_maps reads
 *   M(R)_{PQ} = M(R_g^-1 R - L_P + L_Q)_{πP,πQ},   S^-1 r_P = r_{πP} + L_P,   M(R) = 1/nk Σ_k e^{-ik·R} M(k),
 * with S = {R_g|t} = operations[g], S^-1 r = R_g^-1 (r - t) (the translation t enters through π and L_P only, its phase
 * cancels in θ_P θ*_Q), π = op_perm(g,·), r_P the crystal coordinates of pivot P in [0,1) and g the operation
 * that takes (P,Q) to its orbit representative. One table of source R per distinct (g, L_Q - L_P mod mesh).
 * The maps (reps, pair_rep, pair_op) do not depend on the point, so they are built at Γ alone, without phase tables over the mesh.
 * Built by star_W_builder::pack; read for W_c^R and G^R through lr_star_R.
 */
struct pair_orbit_reader {
  std::vector<long> cols;                        ///< pair columns of H with the mirror selection, p*nq + q of the tile
  std::vector<std::pair<long, long>> orbits;     ///< (p,q) of the G0 orbit representatives: the stored columns
  struct run_t { long table, begin, end; };      ///< entries [begin, end) read through one table
  std::vector<run_t> runs;
  std::vector<std::array<long, 2>> entries;      ///< (column of H, orbit), sorted by (table, orbit)
  nda::array<long, 2> source_R;                  ///< (table, R)

  pair_orbit_reader(response_stars const& parent, response_stars const& stars, auto const& mf, long p0, long np, long q0, long nq) {
    auto const& piv = parent.piv;
    const auto gamma = nda::array<double,2>::zeros({1, 3});
    for (auto [p, q] : make_pair_orbit_maps(stars.piv, stars.operations, gamma, mf.kp_grid(), p0, np, q0, nq,
                                            mirror_pair_mask(stars.piv.op_perm, p0, np, q0, nq), /*local_orbits=*/true).reps)
      cols.push_back(p * nq + q);
    auto const map = make_pair_orbit_maps(piv, parent.operations, gamma, mf.kp_grid(), p0, np, q0, nq,
                                          /*selected=*/{}, /*local_orbits=*/true);
    orbits = map.reps;
    const std::array<long,3> mesh{mf.kp_grid()(0), mf.kp_grid()(1), mf.kp_grid()(2)};
    const std::array<long,3> grid{piv.mesh(0), piv.mesh(1), piv.mesh(2)};
    auto position = [&](long P) {   // r_P
      const long i = piv.pivots(P);
      return std::array<double,3>{double(i / (grid[1] * grid[2])) / double(grid[0]),
                                  double(i / grid[2] % grid[1]) / double(grid[1]), double(i % grid[2]) / double(grid[2])};
    };
    // 1. L_P(g) = S^-1 r_P - r_{πP}
    auto lattice_shift = [&](long g, long P) {
      auto const S = utils::inverse(parent.operations[g]);
      auto const t = S.translation();
      auto const r = position(P), image = position(piv.op_perm(g, P));
      std::array<long,3> L{};
      for (int a = 0; a < 3; ++a) {
        const double d = S.R(a,0) * r[0] + S.R(a,1) * r[1] + S.R(a,2) * r[2] + t(a) - image[a];
        L[a] = std::llround(d);
        utils::check(std::abs(d - double(L[a])) < 1e-6, "pair_orbit_reader: S^-1 r_P - r_πP is not a lattice vector");
      }
      return L;
    };
    // 2. (table, orbit) of every column of H
    std::map<std::array<long,4>, long> table_of;
    std::vector<std::array<long,3>> key_of(cols.size());   // (table, orbit, column)
    for (long c = 0; c < long(cols.size()); ++c) {
      const long p = cols[c] / nq, q = cols[c] % nq, g = map.pair_op(p, q);
      auto const LP = lattice_shift(g, p0 + p), LQ = lattice_shift(g, q0 + q);
      std::array<long,4> key{g, 0, 0, 0};
      for (int a = 0; a < 3; ++a) key[a+1] = (((LQ[a] - LP[a]) % mesh[a]) + mesh[a]) % mesh[a];
      auto it = table_of.try_emplace(key, long(table_of.size())).first;
      key_of[c] = {it->second, map.pair_rep(p, q), c};
    }
    // 3. source R = R_g^-1 R - L_P + L_Q (mod mesh) of every table
    source_R = nda::array<long,2>(long(table_of.size()), mf.nkpts());
    for (auto const& [key, t] : table_of) {
      auto const& S = parent.operations[key[0]].Rinv;
      for (long R = 0; R < mf.nkpts(); ++R) {
        const std::array<long,3> x{R / (mesh[1] * mesh[2]), R / mesh[2] % mesh[1], R % mesh[2]};
        long src = 0;
        for (int a = 0; a < 3; ++a) {
          const long y = std::llround(S(a,0) * x[0] + S(a,1) * x[1] + S(a,2) * x[2]) + key[a+1];
          src = src * mesh[a] + ((y % mesh[a]) + mesh[a]) % mesh[a];
        }
        source_R(t, R) = src;
      }
    }
    // 4. runs of one table, the orbits in increasing order
    std::sort(key_of.begin(), key_of.end());
    for (long i = 0; i < long(key_of.size()); ++i) {
      if (runs.empty() || runs.back().table != key_of[i][0]) runs.push_back({key_of[i][0], i, i});
      runs.back().end = i + 1;
      entries.push_back({key_of[i][2], key_of[i][1]});
    }
  }

  /// row[column of H] = M(R)_{column}, from the (R, orbit) array `stored`
  void unpack(double const* stored, long R, double* row) const {
    const long n = orbits.size();
    for (auto const& run : runs) {
      double const* src = stored + source_R(run.table, R) * n;
      for (long i = run.begin; i < run.end; ++i) row[entries[i][0]] = src[entries[i][1]];
    }
  }
};

/// A real M(R) of the response stars on this rank's tile: G0 orbit columns, read on the H columns through `reader`
struct lr_star_R {
  nda::array<double,3> values;                        ///< (t, R, orbit)
  std::shared_ptr<pair_orbit_reader const> reader;
  lr_W_tile tile;                                     ///< the tile whose pivot pairs the orbits cover

  /// row[column of H] = values(t, S^-1 R - L_P + L_Q, orbit)
  void row(long t, long R, double* out) const {
    reader->unpack(values.data() + t * values.extent(1) * values.extent(2), R, out);
  }
};

/// values = Re z, the arrays of one size; `defect` collects {max |Im z|, max |z|} for check_real_R
inline void take_real_R(auto const& z, double* values, std::array<double,2>& defect) {
  for (long i = 0; i < z.size(); ++i) {
    const ComplexType v = z.data()[i];
    values[i] = v.real();
    // a NaN or Inf counts as an infinite imaginary part, so that check_real_R aborts
    defect[0] = std::max(defect[0], std::isfinite(std::abs(v)) ? std::abs(v.imag()) : std::numeric_limits<double>::infinity());
    defect[1] = std::max(defect[1], std::abs(v));
  }
}

/// Abort unless max |Im M(R)| <= 1e-7 max |M(R)| + floor over all ranks of comm.
/// floor: the round-off of M where it is a difference of larger numbers (W_c = W - V), else 0.
inline void check_real_R(auto& comm, std::array<double,2> defect, std::string const& what, double floor = 0.0) {
  comm.all_reduce_in_place_n(defect.data(), 2, mpi3::max<>{});
  const double rel = defect[0] > 0.0 ? defect[0] / defect[1] : 0.0;
  app_log(2, "response stars: {} in R space: max |Im| / max |M| = {:.3e} (max |Im| {:.3e}, floor {:.3e})", what, rel,
          defect[0], floor);
  utils::check(defect[0] <= 1e-7 * defect[1] + floor,
               "response stars: {} is not real in R space (max |Im| = {:.3e} > 1e-7 max |M| + {:.3e}, max |M| = {:.3e}): M(k) is not "
               "Hermitian or M(-k) != M(k)^T, or the array has NaN. For G, compute the ground state with thc_symmetry=True.",
               what, defect[0], floor, defect[1]);
}

/// Rank-local G^R cache. The last axis is the dense tile flattened
/// in (P,Q) order, or its ordered subset used by the response-star FFTs. Both time
/// legs use the same physical tile but contain independent matrix elements.
/// The equilibrium G^R pair of the response stars is in `orbits` (real, G0 orbits), and `values` is empty.
struct lr_G_R_cache {
  nda::array<ComplexType,4> values;   // t, spin, R, column
  long t0, p0, q0, np, nq;
  std::optional<std::vector<long>> cols;    // empty with `orbits`, whose reader holds them
  std::optional<lr_star_R> orbits = std::nullopt;

  void check(long t, long nt, long ns, long nr, long p, long nP, long q, long nQ,
             std::optional<response_pairs> const& spatial) const {
    auto const* ordered = orbits ? &orbits->reader->cols : cols ? &*cols : nullptr;
    const long nc = ordered ? long(ordered->size()) : np*nq;
    const bool shape_ok = orbits ? ns == 1 && orbits->values.shape() == std::array<long,3>{nt,nr,long(orbits->reader->orbits.size())}
                                 : values.shape() == std::array<long,4>{nt,ns,nr,nc};
    utils::check(t0 == t && p0 == p && q0 == q && np == nP && nq == nQ && shape_ok &&
                 bool(ordered) == spatial.has_value() && (!ordered || *ordered == spatial->cols),
                 "G^R cache tile or ordered pair columns disagree with the consuming kernel");
  }
};

} // namespace methods
#endif
