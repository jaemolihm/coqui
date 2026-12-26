#ifndef COQUI_LR_FIELD_STARS_HPP
#define COQUI_LR_FIELD_STARS_HPP

#include <algorithm>
#include <array>
#include <memory>
#include <optional>
#include "methods/ERI/lr_field_probe.hpp"
#include "methods/ERI/pivot_symmetry.hpp"
#include "nda/blas.hpp"
#include "numerics/shared_array/nda.hpp"
#include "numerics/nda_functions.hpp"
#include "nda/lapack.hpp"

namespace methods {

/// Mapping from full-BZ k-index to IBZ representative in the rotated orbital
/// gauge (zero band rotation: G(k) = G(k_ibz) if !kp_trev(k), else G(k_ibz)^T).
struct ibz_G_map_t {
  nda::array<int, 1> kp_to_ibz;   // length nk_full, values in [0, nk_ibz)
  nda::array<bool, 1> kp_trev;    // length nk_full
  long nk_ibz = 0;
};

/// Mapping from a representative to each member of a spatial or magnetic star.
/// Antiunitary operations transpose the band matrix and reverse the velocity sign.
struct field_stars {
  nda::array<int, 1> rep, op;
  std::vector<long> representatives, slot;
  std::vector<double> weight, sign;
  // First one mapping per mesh point, then all nontrivial stabilizers of
  // each representative. Their products cover the whole group action.
  std::vector<long> target, operation;
  std::vector<bool> anti;

  /// sqrt of the star size of each slot (weight of its representative): the full-BZ norm of an array on the slots counts slot j weight_j² times
  std::vector<double> slot_weight() const {
    std::vector<double> w;
    for (long ik : representatives) w.push_back(weight[ik]);
    return w;
  }

  field_stars(nda::array<double, 2> const& pts, std::vector<utils::symm_op> const& ops,
              std::vector<double> const& characters, bool time_reversal = false,
              std::vector<long> const& seed_reps = {})
      : rep(pts.extent(0)), op(pts.extent(0)), weight(rep.size()), sign(rep.size()) {
    slot.resize(rep.size());
    target.resize(rep.size());
    operation.resize(rep.size());
    anti.resize(rep.size());
    rep = -1;
    auto add_star = [&](int i) {
      representatives.push_back(i);
      for (int member = 0; member < int(ops.size()) * (time_reversal ? 2 : 1); ++member) {
        const int g = member % int(ops.size());
        bool tr = member >= int(ops.size());
        double y[3]{};
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) y[a] += pts(i, b) * ops[g].Rinv(b, a);
        if (tr) for (double& x : y) x = -x;
        auto j = utils::find_kpoint(pts, y[0], y[1], y[2], 1e-8);
        utils::check(j >= 0, "field_ibz: operation {} takes point {} off the mesh", g, i);
        utils::check(rep(j) < 0 || rep(j) == i, "field_ibz: parent operations do not form disjoint stars");
        if (j == i && member != 0) {
          anti.push_back(tr);
          target.push_back(i);
          operation.push_back(g);
          sign.push_back(characters[g]);
        }
        if (rep(j) >= 0) continue;
        anti[j] = tr;
        target[j] = j;
        operation[j] = g;
        rep(j) = i;
        slot[j] = representatives.size() - 1;
        op(j) = g;
        sign[j] = characters[g];
        weight[i] += 1;
      }
      utils::check(rep(i) == i && op(i) == 0, "field_ibz: expected identity first");
      weight[i] = std::sqrt(weight[i]);
    };
    for (long s : seed_reps) {
      utils::check(s >= 0 && s < rep.size(), "field_ibz: seed representative {} out of range [0, {})", s, rep.size());
      utils::check(rep(s) < 0,
                   "field_ibz needs a mean field and q points reduced with the parent group and time reversal: the IBZ points {} and {} "
                   "lie in one star (a mean field made without time reversal, or with no_q_sym). Pass field_ibz = false.", rep(s), s);
      add_star(int(s));
    }
    for (int i = 0; i < rep.size(); ++i) {
      if (rep(i) >= 0) continue;
      add_star(i);
    }
  }
};

/// Stars of the k and q meshes under the spatial operations and time reversal.
struct lr_field_stars {
  // Physical pivot tile behind the packed equilibrium W(t,R,column) cache.
  struct W_tile { std::array<long,4> grid, block, origin, shape; };
  std::optional<W_tile> packed_W;
  field_stars k, q;
  math::shm::shared_array<nda::array_view<ComplexType,3>> sewing;
  pivot_symmetry_t piv;
  std::vector<utils::symm_op> operations;
  std::vector<double> characters;

  lr_field_stars(auto& comm, auto& thc, std::vector<utils::symm_op> const& ops,
                 std::vector<double> const& characters,
                 std::vector<long> const& seed_k_reps = {}, std::vector<long> const& seed_q_reps = {})
      : k(nda::array<double, 2>(thc.MF()->kpts_crystal()), ops, characters, /*time_reversal=*/true, seed_k_reps),
        q(qpts_to_crystal(*thc.MF(), thc.MF()->Qpts()), ops, characters, /*time_reversal=*/true, seed_q_reps),
        sewing(*thc.mpi(), {long(k.target.size()),long(thc.MF()->nbnd()),long(thc.MF()->nbnd())}) {
    operations = ops;
    this->characters = characters;
    // A tile-local orbit is well defined only for a group. A list with
    // missing compositions could otherwise reference an uncomputed pair.
    for (auto const& a : ops)
      for (auto const& b : ops) {
        bool found = std::any_of(ops.begin(), ops.end(), [&](auto const& c) {
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
              double value = 0;
              for (int l = 0; l < 3; ++l) value += a.R(i,l) * b.R(l,j);
              if (value != c.R(i,j)) return false;
            }
          return true;
        });
        utils::check(found, "field_ibz: the spatial subgroup is not closed");
      }
    const long nk = k.rep.size(), nb = thc.MF()->nbnd(), np = thc.Np();
    utils::check(thc.MF()->nspin() == 1 && np >= nb, "field_ibz requires one spin channel and Np >= nbnd");
    app_log(2, "field_ibz: {} unitary operations, {} / {} k and {} / {} q representatives",
            ops.size(), k.representatives.size(), nk, q.representatives.size(), q.rep.size());
    piv.pivots = nda::array<long, 1>(thc.ri());
    piv.mesh = nda::array<long, 1>(thc.rho_g().mesh());
    std::vector<std::pair<long, long>> sorted(np);
    for (long p = 0; p < np; ++p) sorted[p] = {piv.pivots(p), p};
    std::sort(sorted.begin(), sorted.end());
    piv.op_perm.resize(ops.size(), np);
    for (long g = 0; g < long(ops.size()); ++g)
      piv.op_perm(g,nda::range::all) = detail::pivot_images_closed(ops[g], piv.pivots, piv.mesh, sorted);
    auto maps = [&](auto const& pts, field_stars const& star, auto& perm, auto& phase, auto label) {
      const long n = star.target.size();
      nda::array<double,2> points(n,3);
      nda::array<int,1> rep(n), op(n);
      nda::array<bool, 1> skip(n);
      skip = false;
      for (long a = 0; a < n; ++a) {
        long i = star.target[a];
        points(a,nda::range::all) = pts(i,nda::range::all);
        // For Θg use the unitary phase at -k and conjugate the whole lifted X.
        if (star.anti[a]) points(a,nda::range::all) *= -1.;
        rep(a) = star.rep(i);
        op(a) = star.operation[a];
      }
      nda::array<long,2> perm_a(n, np);
      nda::array<ComplexType,2> phase_a(n, np);
      detail::fill_pivot_maps(points, rep, op, skip, ops, piv.pivots, piv.mesh, sorted, perm_a, phase_a, label);
      for (long a = 0; a < n; ++a)
        if (star.anti[a]) for (long p = 0; p < np; ++p) phase_a(a,p) = std::conj(phase_a(a,p));
      piv.adopt(perm, std::move(perm_a));
      piv.adopt(phase, std::move(phase_a));
    };
    maps(nda::array<double, 2>(thc.MF()->kpts_crystal()), k, piv.k_perm, piv.k_phase, "k");
    maps(qpts_to_crystal(*thc.MF(), thc.MF()->Qpts()), q, piv.q_perm, piv.q_phase, "q");
    // X_member = diag(phase) perm(X_rep) U, hence M_member = character U† M_rep U.
    // The initially zeroed shared window has one global writer per action.
    // Complete all writes before inter-node reduction or any subsequent read.
    for (long aidx = comm.rank(); aidx < sewing.shape()[0]; aidx += comm.size()) {
      long i = k.target[aidx];
      auto u = sewing.local()(aidx, nda::ellipsis{});
      // 0. the identity member: u = 1 on the active bands, zero on the padded rows and columns (keep_multiplets)
      if (k.operation[aidx] == 0 && !k.anti[aidx]) {
        for (long b = 0; b < thc.MF()->nbnd_k(i); ++b) u(b, b) = 1.0;
        continue;
      }
      // 1. a = diag(phase) perm(X_rep), conjugated for an antiunitary member
      auto xr = thc.X(0, 0, k.rep(i));
      nda::array<ComplexType, 2> a(np, nb), xm(thc.X(0, 0, i));
      for (long p = 0; p < np; ++p)
        for (long b = 0; b < nb; ++b) {
          auto x = xr(piv.k_perm(aidx,p), b);
          a(p,b) = piv.k_phase(aidx,p) * (k.anti[aidx] ? std::conj(x) : x);
        }
      // 2. u = argmin ||a u - X_member||_F by least squares (minimum-norm solution)
      nda::matrix<ComplexType, nda::F_layout> fit(a), rhs(xm);
      nda::array<double, 1> s(nb);
      int rank = 0;
      auto info = nda::lapack::gelss(fit, rhs, s, -1.0, rank);
      // 3. a has rank nbnd_k(k): the columns b >= nbnd_k(k) of a and X_member are zero (keep_multiplets), so the minimum-norm
      //    u is zero on the padded rows and columns. The member and its representative have one active band count because
      //    mf::set_nbnd_k copies the IBZ count to every k of the star and the field stars are subsets of the stars.
      const long nb_act = thc.MF()->nbnd_k(i);
      utils::check(nb_act == thc.MF()->nbnd_k(k.rep(i)), "field_ibz: k={} and its representative differ in active band count", i);
      utils::check(info == 0 && rank == nb_act, "field_ibz: rank deficient collocation matrix at k={}: rank {}, active bands {}",
                   i, rank, nb_act);
      u = rhs(nda::range(0, nb), nda::range::all);
      nda::array<ComplexType, 2> res(np, nb), unit(nb, nb);
      nda::blas::gemm(ComplexType(1), a, u, ComplexType(0), res);
      res -= xm;
      nda::blas::gemm(ComplexType(1), nda::dagger(u), u, ComplexType(0), unit);
      for (long b = 0; b < nb_act; ++b) unit(b,b) -= 1.0;
      auto err = nda::frobenius_norm(res) / nda::frobenius_norm(xm);
      auto dev = nda::frobenius_norm(unit) / std::sqrt(double(nb_act));
      utils::check(err < 1e-8 && dev < 1e-8, "field_ibz: k={} sewing fit {:.3e}, unitarity {:.3e}. Check the r grid of the DFT "
                   "code: it must be mapped onto itself by the crystal symmetry.", i, err, dev);
    }
    sewing.all_reduce_parallel();
    app_log(2,"field_ibz: shared sewing {} actions, {:.6f} GiB/node",k.target.size(),
            double(k.target.size())*nb*nb*sizeof(ComplexType)/(1L<<30));
  }

  // The source tile must contain every image used by the direct Σ gather.
  // A transpose can also exchange the two pivot axes on a magnetic star.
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

  void rotate(long i, bool vector, bool tr_odd, auto const& src, auto&& dst, auto& tmp) const {
    auto u = sewing.local()(i, nda::ellipsis{});
    ComplexType factor = vector ? k.sign[i] : 1.;
    if (k.anti[i]) {
      // At fixed τ or iω, TR acts by transpose, not elementwise conjugation.
      if (tr_odd) factor = -factor;
      nda::blas::gemm(factor, nda::dagger(u), nda::transpose(src), ComplexType(0), tmp);
    } else nda::blas::gemm(factor, nda::dagger(u), src, ComplexType(0), tmp);
    nda::blas::gemm(ComplexType(1), tmp, u, ComplexType(0), dst);
  }

  /// Fill every representative slot of the star set `to` from the compact array `src` of this star set, where this
  /// set is the larger group (`to`'s group is a subgroup, both on the same mesh):
  ///   dst(l, s) = src(l, slot of i) if i is a representative of this set, else  g_i · src(l, slot of rep(i)),
  /// with i the representative of slot s of `to` and g_i the operation that takes rep(i) to i (rotate). Leading axes
  /// l (iω, spin, ...) are shared. src is (L, nk_this, nb, nb) and dst is (L, nk_to, nb, nb), both node-shared; the
  /// leading extents are flattened. Called by lr_efield after the A1 and Σ'' solves on the T_d stars, to hand B(iω)
  /// and Σ''(iω) to the v_z and A2 phases that run on the stars of the z-subgroup. The matrices are scalar (not
  /// z-vectors) and even under time reversal, as B and Σ'' are.
  void expand_to(auto& mpi, field_stars const& to, auto const& src, auto& dst) const {
    const long nb = sewing.shape()[1], nk_src = k.representatives.size(), nk_dst = to.representatives.size();
    // 1. Flatten the leading axes: (L * nk, nb, nb)
    auto a = nda::reshape(src.local(), std::array<long, 3>{src.local().size()/(nb*nb), nb, nb});
    auto b = nda::reshape(dst.local(), std::array<long, 3>{dst.local().size()/(nb*nb), nb, nb});
    utils::check(a.extent(0) % nk_src == 0 && a.extent(0) / nk_src == b.extent(0) / nk_dst && b.extent(0) % nk_dst == 0,
                 "lr_field_stars::expand_to: source ({} slots) and destination ({} slots) differ in their leading extents",
                 a.extent(0), b.extent(0));
    nda::array<ComplexType, 2> tmp(nb, nb);
    // 2. Each destination slot: copy at a representative of this set, else rotate its representative's matrix
    for (long j = mpi.node_comm.rank(); j < b.extent(0); j += mpi.node_comm.size()) {
      const long l = j / nk_dst, i = to.representatives[j % nk_dst];
      auto from = a(l * nk_src + k.slot[i], nda::ellipsis{});
      if (k.rep(i) == i) b(j, nda::ellipsis{}) = from;
      else rotate(i, /*vector=*/false, /*tr_odd=*/false, from, b(j, nda::ellipsis{}), tmp);
    }
    dst.node_sync();
  }

  /// Average every representative slot of the compact response `a` over the little group G_k of its representative k
  /// (operations and time reversal with g k = k), in place:
  ///   a(l, s) <- 1/|G_k| sum_{g in G_k} g · a(l, s)   (rotate, with the characters of a z-vector and the sign of a TR-odd source).
  /// Returns ||P a - a|| / ||a|| over all slots. a is (L, nk_slots, nb, nb), node-shared; the leading axes l (τ, spin) are flattened.
  /// Called by lr_driver::apply_kernel on ΔF and ΔΣ. The response to an invariant source is invariant, so the part removed is numerical
  /// error; lr_driver warns if it is large, since then a kernel term breaks the symmetry. The error must not reach the next iteration: the
  /// lift to the star and the unpacking of the pivot pair orbits assume the invariance, and turn a part of ΔG that breaks it into a ΔG_PQ
  /// that is not of the form X M X†, which large cancelling V_PQ and W_PQ amplify.
  double project_little_group(auto& mpi, auto& a, bool vector, bool tr_odd) const {
    const long nb = sewing.shape()[1], nk = k.representatives.size();
    auto m = nda::reshape(a.local(), std::array<long, 3>{a.local().size()/(nb*nb), nb, nb});
    utils::check(m.extent(0) % nk == 0, "lr_field_stars::project_little_group: {} matrices on {} slots", m.extent(0), nk);
    // 1. The nontrivial elements of G_k per slot: the entries of `target` after the mesh points
    std::vector<std::vector<long>> stabilizers(nk);
    for (long i = k.rep.size(); i < long(k.target.size()); ++i) stabilizers[k.slot[k.target[i]]].push_back(i);
    // 2. The average, striped over the ranks of the node with the slot as the slow index: the group order differs between the slots
    const long nl = m.extent(0) / nk;
    nda::array<ComplexType, 2> tmp(nb, nb), rot(nb, nb), sum(nb, nb);
    double norms[2]{};   // ||P a - a||², ||a||² of this node
    for (long n = mpi.node_comm.rank(); n < m.extent(0); n += mpi.node_comm.size()) {
      const long slot = n / nl;
      auto mj = m((n % nl) * nk + slot, nda::ellipsis{});
      norms[1] += std::pow(nda::frobenius_norm(mj), 2);
      auto const& group = stabilizers[slot];
      if (group.empty()) continue;
      sum = mj;
      for (long i : group) {
        rotate(i, vector, tr_odd, mj, rot, tmp);
        sum += rot;
      }
      sum /= double(group.size() + 1);
      rot = sum - mj;
      norms[0] += std::pow(nda::frobenius_norm(rot), 2);
      mj = sum;
    }
    a.node_sync();
    mpi.node_comm.all_reduce_in_place_n(norms, 2, std::plus<>{});
    return norms[1] > 0.0 ? std::sqrt(norms[0] / norms[1]) : 0.0;
  }

  void check(auto& comm, auto const& a, bool vector, std::string const& label, bool tr_odd = false) const {
    const long nk = k.rep.size(), nb = sewing.shape()[1];
    nda::array<ComplexType, 2> tmp(nb,nb), rot(nb,nb);
    double norms[2]{};
    const long ncheck = k.target.size();
    for (long j = comm.rank(); j < (a.size()/(nk*nb*nb))*ncheck; j += comm.size()) {
      auto block = [&](long i) {
        if constexpr (nda::get_rank<std::decay_t<decltype(a)>> == 4) return a(0,i,nda::ellipsis{});
        else return a(j/ncheck,0,i,nda::ellipsis{});
      };
      long idx = j % ncheck, i = k.target[idx];
      auto rhs = block(i);
      norms[1] += std::pow(nda::frobenius_norm(rhs), 2);
      if (k.operation[idx] == 0 && !k.anti[idx]) continue;
      rotate(idx, vector, tr_odd, block(k.rep(i)), rot, tmp);
      rot -= rhs;
      norms[0] += std::pow(nda::frobenius_norm(rot), 2);
    }
    comm.all_reduce_in_place_n(norms, 2, std::plus<>{});
    double err = std::sqrt(norms[0] / std::max(norms[1], 1e-300));
    app_log(2, "field_ibz: {} relative L2 {:.3e}", label, err);
    utils::check(err < 1e-8, "field_ibz: {} violates spatial or time-reversal symmetry (relative L2 {:.3e})", label, err);
  }
};

/// S3 pivot orbits restricted to a rank's tile. A split orbit has one
/// representative on every participating rank, so the unpack needs no MPI.
struct lr_field_pairs {
  pair_orbit_maps_t map;
  std::vector<long> cols;
  std::vector<double> sign;
  std::vector<long> const& output;
  // Accumulate each pair product into the consumed first leg, then transform it in place.
  nda::array<ComplexType,2> first, second;

  // Permutations depend only on the operation. Scan the shared dense matrix
  // in address order and scatter into the much shorter, private FFT row.
  struct lift_entry { long offset, column, p, q; };
  struct unpack_entry { uint32_t dst_pq, rep; uint16_t p, q; };
  std::vector<std::vector<lift_entry>> lifts;
  std::vector<std::vector<long>> members;
  std::vector<std::vector<lift_entry>> q_lifts;
  std::vector<std::vector<long>> q_members;
  std::vector<std::vector<unpack_entry>> unpack_by_g;
  std::array<long, 3> q_lift_layout{-1, -1, -1};

  void prepare_lift(lr_field_stars const& stars, long p0, long q0, long np) {
    if (!lifts.empty()) return;
    auto const& k = stars.k;
    members.resize(k.representatives.size());
    lifts.resize(2*stars.operations.size());
    for (long i = 0; i < k.rep.size(); ++i)
      members[k.slot[i]].push_back(i);
    for (long op = 0; op < long(stars.operations.size()); ++op)
      for (int swap = 0; swap < 2; ++swap) {
        auto& list = lifts[2*op+swap];
        list.reserve(map.reps.size());
        for (long j = 0; j < long(map.reps.size()); ++j) {
          auto [p,q] = map.reps[j];
          long a = p0+p, b = q0+q;
          long u = stars.piv.op_perm(op,a), v = stars.piv.op_perm(op,b);
          list.push_back({swap ? v*np+u : u*np+v,j,a,b});
        }
        std::sort(list.begin(),list.end(),[](auto const& a, auto const& b) { return a.offset < b.offset; });
      }
  }

  void prepare_q_lift(lr_field_stars const& stars, long p0, long q0, long a0, long b0, long nq_stride) {
    std::array<long, 3> layout{a0, b0, nq_stride};
    if (!q_lifts.empty()) {
      utils::check(q_lift_layout == layout, "prepare_q_lift: layout changed");
      return;
    }
    q_lift_layout = layout;
    auto const& q = stars.q;
    q_members.resize(q.representatives.size());
    q_lifts.resize(2 * stars.operations.size());
    for (long i = 0; i < q.rep.size(); ++i)
      q_members[q.slot[i]].push_back(i);
    for (long op = 0; op < long(stars.operations.size()); ++op)
      for (int swap = 0; swap < 2; ++swap) {
        auto& list = q_lifts[2 * op + swap];
        list.reserve(map.reps.size());
        for (long j = 0; j < long(map.reps.size()); ++j) {
          auto [p, l] = map.reps[j];
          long gp = p0 + p, gq = q0 + l;
          long u = stars.piv.op_perm(op, gp), v = stars.piv.op_perm(op, gq);
          long off = swap ? (v - a0) * nq_stride + (u - b0) : (u - a0) * nq_stride + (v - b0);
          list.push_back({off, j, gp, gq});
        }
        std::sort(list.begin(), list.end(), [](auto const& a, auto const& b) { return a.offset < b.offset; });
      }
  }

  lr_field_pairs(lr_field_stars const& stars, mf::MF const& mf, bool polarization, auto const& fft,
                 long p0, long np, long q0, long nq)
      : map(make_pair_orbit_maps(stars.piv, stars.operations,
                   polarization ? qpts_to_crystal(mf, mf.Qpts()) : nda::array<double,2>(mf.kpts_crystal()),
                   mf.kp_grid(), p0, np, q0, nq, /*selection=*/nullptr, /*local_orbits=*/true)),
        sign(stars.characters), output((polarization ? stars.q : stars.k).representatives) {
    (void)fft;
    const long nk = mf.nkpts(), n = map.reps.size();
    for (auto [p,q] : map.reps) cols.push_back(p * nq + q);
    // Keep map.src_slot in native lexicographic mesh order to match R_to_k_mesh_ordered directly.
    first.resize(nk,n);
    second.resize(nk,n);
    const long ng = stars.operations.size();
    const long nP_loc = map.pair_op.extent(0), nQ_loc = map.pair_op.extent(1);
    utils::check(nP_loc <= 65535 && nQ_loc <= 65535, "lr_field_pairs: tile extent exceeds uint16_t");
    unpack_by_g.resize(ng);
    for (long p = 0; p < nP_loc; ++p)
      for (long q = 0; q < nQ_loc; ++q) {
        int g = map.pair_op(p, q);
        unpack_by_g[g].push_back({uint32_t(p * nQ_loc + q), uint32_t(map.pair_rep(p, q)),
                                  uint16_t(p), uint16_t(q)});
      }
    app_log(2, "field_ibz: {} local pair columns {} / {}", polarization ? "Pi" : "exchange/Sigma", n, np*nq);
  }

  // Unnormalized mesh-ordered FFT (omits 1/nkpts; caller folds 1/nkpts into its Hadamard product).
  void transform(auto& fft, auto const& src, auto& dst, bool minus = false) const {
    if (cols.empty()) return;
    for (long k = 0; k < dst.extent(0); ++k) {
      long slot = fft.mesh_slot(k);
      for (long j = 0; j < dst.extent(1); ++j) dst(slot,j) = src(k,cols[j]);
    }
    const bool pad = (dst.extent(1) % 256 == 0);
    if (minus) fft.R_to_k_mesh_ordered(dst, pad);
    else fft.k_to_R_mesh_ordered(dst, pad);
  }

  // Sum both terms before unpacking: each has exactly one perturbed leg,
  // so the spatial character multiplies the sum once, for both time parities.
  void inverse(auto& fft, auto&& dst, bool vector, bool packed = false, field_probe_t const* probe = nullptr) {
    if (cols.empty()) return;
    if (probe) probe->start("FIELD_FFT");
    fft.R_to_k_mesh_ordered(first, first.extent(1) % 256 == 0);
    if (probe) { probe->stop("FIELD_FFT"); probe->start("FIELD_UNPACK"); }
    // Only the destination axis changes. Source slots, sign and phase
    // remain indexed by the physical momentum, including antiunitary stars.
    // Group by spatial op g so src_row stays L2-resident and theta_P/Q L1-resident.
    for (long slot = 0; slot < long(output.size()); ++slot) {
      long i = output[slot];
      auto* dst_mat = dst(packed ? slot : i, nda::ellipsis{}).data();
      for (long g = 0; g < long(unpack_by_g.size()); ++g) {
        auto const& list = unpack_by_g[g];
        if (list.empty()) continue;
        const double s = vector ? sign[g] : 1.0;
        auto const* src_row = first(map.src_slot(g, i), nda::range::all).data();
        auto const* thP = map.theta_P(g, i, nda::range::all).data();
        auto const* thQ = map.theta_Q_conj(g, i, nda::range::all).data();
        for (auto const& e : list)
          dst_mat[e.dst_pq] = s * thP[e.p] * thQ[e.q] * src_row[e.rep];
      }
    }
    if (probe) probe->stop("FIELD_UNPACK");
  }
};

/// At Γ, gather just the orbit columns needed by the local FFT from dense
/// representative lifts. TR transposes the matrix, even for non-Hermitian G.
/// Writes rows in lexicographic mesh order of `fft` for k_to_R_mesh_ordered / R_to_k_mesh_ordered.
/// Optional `diag_P` + `diag_accum` accumulates (2/nk) * sum_k factor(k) * M(op_perm(op(k), P), op_perm(op(k), P))
/// directly from the already-lifted representative matrices (for field-path LR_HF Coulomb J).
/// Optional `probe` times the dense ZGEMM lift (P2A_GEMM), the node syncs around it (P2A_SYNC) and the gather into the
/// pair columns (P2A_GATHER).
inline void lift_field_pairs(auto& slab, lr_field_stars const& stars, lr_field_pairs& pairs,
                             auto const& fft, auto& thc, auto const& input, auto& output,
                             long p0, long q0, bool vector, bool tr_odd, bool transposed,
                             ibz_G_map_t const* ibz_map = nullptr,
                             std::vector<long> const* diag_P = nullptr,
                             nda::array<ComplexType, 1>* diag_accum = nullptr,
                             field_probe_t const* probe = nullptr) {
  auto& team = *slab.node_comm();
  auto tile = slab.local();
  auto const& k = stars.k;
  auto const& piv = stars.piv;
  const long nr = k.representatives.size(), np = thc.Np(), nb = input.extent(2);
  const long batch_cap = tile.extent(0);
  const bool compact = (input.extent(1) == nr && nr < k.rep.size());
  pairs.prepare_lift(stars,p0,q0,np);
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
        auto x_sub = x(nda::range(r0, r1), nda::range::all);
        auto tmp_sub = tmp(nda::range(0, r1 - r0), nda::range::all);
        auto mat_sub = tile(b, nda::range(r0, r1), nda::range::all);
        if (ibz_map && input.extent(1) == ibz_map->nk_ibz) {
          const long ik_ibz = ibz_map->kp_to_ibz(i);
          if (ibz_map->kp_trev(i))
            nda::blas::gemm(ComplexType(1), x_sub, nda::transpose(input(0, ik_ibz, nda::ellipsis{})), ComplexType(0), tmp_sub);
          else
            nda::blas::gemm(ComplexType(1), x_sub, input(0, ik_ibz, nda::ellipsis{}), ComplexType(0), tmp_sub);
        } else {
          nda::blas::gemm(ComplexType(1), x_sub, input(0, compact ? (start + b) : i, nda::ellipsis{}), ComplexType(0), tmp_sub);
        }
        nda::blas::gemm(ComplexType(1), tmp_sub, nda::dagger(x), ComplexType(0), mat_sub);
        g += (r1 - r0);
      }
    } else if (team.rank() < batch_n && slot < nr) {
      const long i = k.representatives[slot];
      auto x = thc.X(0, 0, i);
      auto matrix = tile(team.rank(), nda::ellipsis{});
      if (ibz_map && input.extent(1) == ibz_map->nk_ibz) {
        const long ik_ibz = ibz_map->kp_to_ibz(i);
        if (ibz_map->kp_trev(i))
          nda::blas::gemm(ComplexType(1), x, nda::transpose(input(0, ik_ibz, nda::ellipsis{})), ComplexType(0), tmp);
        else
          nda::blas::gemm(ComplexType(1), x, input(0, ik_ibz, nda::ellipsis{}), ComplexType(0), tmp);
      } else {
        nda::blas::gemm(ComplexType(1), x, input(0, compact ? slot : i, nda::ellipsis{}), ComplexType(0), tmp);
      }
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
      for (long i : pairs.members[start + src]) {
        const bool anti = k.anti[i];
        const double factor = (vector ? k.sign[i] : 1.) * (anti && tr_odd ? -1. : 1.);
        const long op = k.op(i);
        if (diag_P && diag_accum && !diag_P->empty()) {
          const double dfac = diag_scale * factor;
          for (long P : *diag_P) {
            const long u = piv.op_perm(op, P);
            (*diag_accum)(P) += dfac * matrix[u * np + u];
          }
        }
        auto const& list = pairs.lifts[2 * op + (anti != transposed)];
        if (list.empty()) continue;
        auto const* phase = piv.k_phase(i, nda::range::all).data();
        auto* row = output(fft.mesh_slot(i), nda::range::all).data();
        for (auto const& e : list) {
          auto weight = transposed ? phase[e.q] * std::conj(phase[e.p]) : phase[e.p] * std::conj(phase[e.q]);
          row[e.column] = factor * weight * matrix[e.offset];
        }
      }
    }
    if (probe) probe->stop("P2A_GATHER");
  }
}


/// Rank-local equilibrium G cache. The last axis is the dense tile flattened
/// in (P,Q) order, or its ordered subset used by the field FFTs. Both time
/// legs use the same physical tile but contain independent matrix elements.
struct lr_G_R_cache {
  nda::array<ComplexType,4> values;   // t, spin, R, column
  long t0, p0, q0, np, nq;
  std::optional<std::vector<long>> cols;

  void check(long t, long nt, long ns, long nr, long p, long nP, long q, long nQ,
             std::optional<lr_field_pairs> const& spatial) const {
    long nc = cols ? long(cols->size()) : np*nq;
    utils::check(t0 == t && p0 == p && q0 == q && np == nP && nq == nQ &&
                 values.shape() == std::array<long,4>{nt,ns,nr,nc} &&
                 cols.has_value() == spatial.has_value() && (!cols || *cols == spatial->cols),
                 "G^R cache tile or ordered pair columns disagree with the consuming kernel");
  }
};

} // namespace methods
#endif
