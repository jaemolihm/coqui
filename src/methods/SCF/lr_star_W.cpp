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
#include <climits>
#include <numeric>

#include "methods/SCF/lr_star_W.hpp"
#include "methods/SCF/lr_run_inputs.hpp"
#include "methods/SCF/lr_precompute.hpp"
#include "methods/scr_coulomb/scr_coulomb_fourier_t.h"
#include "numerics/distributed_array/slate_ops.hpp"
#include "utilities/check.hpp"

namespace methods {

namespace {

// The pivot pairs of W(t,R): the G0 orbits of the pair columns of H in this rank's tile, read back through the returned
// reader. The τ pools agree on their concatenation order, so this is a regular partition of the packed axis.
auto star_W_storage(auto& mpi, response_stars& stars, response_stars const& group, auto& mf, long nh, long n) {
  long nk = mf.nkpts();
  stars.packed_W = response_stars_W_tile(mpi.comm.size(), mpi.comm.rank(), mpi.ranks_per_node, nh, nk, n);
  auto const& [grid, block, org, shape] = *stars.packed_W;
  response_pairs pairs(stars, mf, false, org[2], shape[2], org[3], shape[3]);
  auto reader = std::make_shared<pair_orbit_reader const>(group, pairs.cols, mf, org[2], shape[2], org[3], shape[3]);
  auto pool = mpi.comm.split(org[0], mpi.comm.rank());
  long count = reader->orbits.size();
  std::vector<long> counts(pool.size());
  pool.all_gather_n(&count,1,counts.data());
  long offset = std::accumulate(counts.begin(),counts.begin()+pool.rank(),0L);
  long total = std::accumulate(counts.begin(),counts.end(),0L);
  lr_W_operands::dArr_4D_t packed(std::addressof(mpi.comm), {grid[0],1,pool.size(),1}, {nh,nk,total,1},
                                {shape[0],nk,count,1}, {org[0],0,offset,0}, {1,1,1,1});
  return std::pair{std::move(packed),std::shared_ptr<pair_orbit_reader const>(std::move(reader))};
}

// Contiguous, typed messages with an explicit signed-int bound on both sides.
// The exchange is bounded by a single τ plane or one wave, never the full Π.
struct exchange {
  std::vector<int> sc,sd,rc,rd;
  explicit exchange(long ranks) : sc(ranks),sd(ranks),rc(ranks),rd(ranks) {}
  std::vector<ComplexType> send,recv;
  void reserve(mpi3::communicator& comm, auto count) {
    long total = 0;
    for (int r=0; r<comm.size(); ++r) {
      long n = count(r);
      utils::check(n>=0 && n<=INT_MAX-total, "star_W_builder: oversized send buffer");
      sd[r]=total; sc[r]=n; total+=n;
    }
    send.resize(total);
    MPI_Alltoall(sc.data(),1,MPI_INT,rc.data(),1,MPI_INT,comm.get());
    total = 0;
    for (int r=0; r<comm.size(); ++r) {
      utils::check(rc[r]<=INT_MAX-total,"star_W_builder: oversized receive buffer");
      rd[r]=total; total+=rc[r];
    }
    recv.resize(total);
  }
  void run(mpi3::communicator& comm) {
    MPI_Alltoallv(send.data(),sc.data(),sd.data(),MPI_CXX_DOUBLE_COMPLEX,
                  recv.data(),rc.data(),rd.data(),MPI_CXX_DOUBLE_COMPLEX,comm.get());
  }
};

auto tiles(mpi3::communicator& comm, long first, long rows, long p0, long np, long q0, long nq) {
  std::array<long,6> tile{first,rows,p0,np,q0,nq};
  nda::array<long,2> all(comm.size(),6);
  comm.all_gather_n(tile.data(),6,all.data(),6);
  return all;
}

/// Logs the wall time since the previous call (since its construction at the first) as one step of star_W_builder
struct step_timer {
  double start = MPI_Wtime(), last = start;
  void operator()(char const* step) {
    const double now = MPI_Wtime();
    app_log(2, "response stars: parent B3 step {:<46s} {:9.3f} s", step, now - last);
    last = now;
  }
};

} // namespace

ComplexType star_W_builder::image_element(auto const& mat, long q_full, long a, long b) const {
  auto const& pp = _group.piv;
  const long u = pp.q_perm(q_full, a), v = pp.q_perm(q_full, b);
  const auto ph = pp.q_phase(q_full, a) * std::conj(pp.q_phase(q_full, b));
  return ph * (_group.q.anti[q_full] ? mat(v, u) : mat(u, v));
}

star_W_builder::star_W_builder(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& parent_thc, thc_reader_t& view_thc,
                               imag_axes_ft::IAFT const& ft, nda::array_view<ComplexType, 5> G_ibz_tau,
                               std::string const& div_treatment, response_stars const& group, bool with_W_full,
                               lr_W_operands& ops)
  : _mpi(mpi), _view_thc(view_thc), _group(group), _with_W_full(with_W_full), _n(parent_thc.Np()),
    _nk(view_thc.MF()->nkpts()), _nh((ft.nt_b() + 1) / 2) {
  using math::nda::make_distributed_array;
  using Matrix = nda::array<ComplexType, 2>;
  auto& comm = _mpi.comm;
  auto& mf = *view_thc.MF();
  const long n = _n, nk = _nk, nh = _nh;
  const long nq_p = group.q.representatives.size();
  const long ranks = comm.size(), rank = comm.rank();
  utils::check(n <= INT_MAX / n, "star_W_builder: a matrix exceeds MPI count");
  utils::check(!utils::debug_gemm_ft() && nk > 1 && nh == (ft.nw_b() + 1) / 2 && nh == (ft.nt_f() + 1) / 2,
               "star_W_builder: the W solve on the parent IBZ needs nkpts > 1, equal IAFT half grids and "
               "COQUI_DEBUG_GEMM_FT unset");
  step_timer lap;

  // full-BZ star membership of each parent IBZ q_p
  _parent_q_star.resize(nq_p);
  for (long q = 0; q < nk; ++q) _parent_q_star[group.q.slot[q]].push_back(q);

  // Step 1: parent RPA and W Dyson solve; every rank keeps the W_c(q_p, iω) it solves
  std::vector<int> seen(nq_p * nh, 0);
  _owner.assign(nq_p * nh, 0);
  std::vector<std::pair<long, Matrix>> solved;  // (key, W_c) of the matrices of this rank
  {
    solvers::scr_coulomb_t scr(&ft, "rpa", div_treatment, /*pivot_permutation=*/true);
    scr.set_w_omega_sink([&](long q_p, long iw, nda::array_const_view<ComplexType, 2> mat) {
      utils::check(q_p >= 0 && q_p < nq_p && iw >= 0 && iw < nh,
                   "star_W_builder: sink index out of bounds ({}, {})", q_p, iw);
      const long key = q_p * nh + iw;
      seen[key] += 1;
      _owner[key] = int(rank);
      solved.emplace_back(key, Matrix(mat));
    });
    auto pi = scr.eval_Pi_qdep(G_ibz_tau, parent_thc);
    utils::check(pi.global_shape() == std::array<long, 4>{nh, nq_p, n, n},
                 "star_W_builder: unexpected Pi shape");
    lap("1a Pi(tau)");
    _dW_tau.emplace(scr.dyson_W_from_Pi_tau<false>(pi, parent_thc, /*reset_input=*/true));
    utils::check(_dW_tau->global_shape() == std::array<long, 4>{nh, nq_p, n, n},
                 "star_W_builder: unexpected W(tau) shape");
    lap("1b W Dyson (tau -> w, solves, w -> tau)");
    // W(tau, q_p) from the tau-side Dyson step holds the pairs (P, Q) of the selected block pairs only; the others are conj(W_{QP}), since
    // W(tau, q) is Hermitian
    _selection.emplace(*scr.w_tau_pair_selection());
    scr.print_timers(2);  // the split of 1a and 1b (tau <-> w exchanges, transforms, block solves), rank 0
    MPI_Allreduce(MPI_IN_PLACE, seen.data(), int(seen.size()), MPI_INT, MPI_SUM, comm.get());
    MPI_Allreduce(MPI_IN_PLACE, _owner.data(), int(_owner.size()), MPI_INT, MPI_SUM, comm.get());
    for (long i = 0; i < nq_p * nh; ++i)
      utils::check(seen[i] == 1, "star_W_builder: matrix (q={}, iw={}) solved {} times (expected 1)",
                   i / nh, i % nh, seen[i]);
    app_log(2, "response stars: parent equilibrium W via B3 solved ({} q x {} w) in {:.3f} s",
            nq_p, nh, MPI_Wtime() - lap.start);
  }

  // Step 2: the solved matrices of a node go into one node-shared array, so that any rank of the node can send their images
  {
    auto& node = mpi.node_comm;
    long n_mine = solved.size();
    std::vector<long> counts(node.size());
    node.all_gather_n(&n_mine, 1, counts.data());
    const long offset = std::accumulate(counts.begin(), counts.begin() + node.rank(), 0L);
    const long total = std::accumulate(counts.begin(), counts.end(), 0L);
    _Wc.emplace(math::shm::make_shared_array<nda::array_view<ComplexType, 3>>(mpi, {std::max(1L, total), n, n}, /*striped=*/true));
    _position.assign(nq_p * nh, 0);
    for (long i = 0; i < n_mine; ++i) {
      auto& [key, mat] = solved[i];
      _Wc->local()(offset + i, nda::ellipsis{}) = mat;
      mat = Matrix{};
      _position[key] = offset + i;
    }
    _Wc->node_sync();
    comm.all_reduce_in_place_n(_position.data(), _position.size(), std::plus<>{});
    long node_id = node.root() ? rank : 0;
    node.broadcast_n(&node_id, 1, 0);
    _node_of.resize(ranks);
    comm.all_gather_n(&node_id, 1, _node_of.data());
  }

  // Step 3: head contractions eps(iw, q_full) of the matrices of this rank
  auto const& pp = _group.piv;
  auto chi = view_thc.basis_bar_head();
  auto eps = Matrix::zeros({nh, nk});
  {
    nda::array<ComplexType, 1> left(n), v(n), y(n);
    for (long key = 0; key < nq_p * nh; ++key) {
      if (_owner[key] != rank) continue;
      auto Wc_key = Wc(key);
      for (long q_full : _parent_q_star[key / nh]) {
        auto k = mf.Qpts_ibz(q_full);
        const double scale = (k(0)*k(0) + k(1)*k(1) + k(2)*k(2)) * mf.volume() / (4.0 * 3.14159265358979323846);
        auto b = chi(q_full, nda::range::all);
        const bool anti = _group.q.anti[q_full];
        for (long p = 0; p < n; ++p) {
          auto z = b(p) * pp.q_phase(q_full, p);
          left(pp.q_perm(q_full, p)) = anti ? std::conj(z) : z;
        }
        v = nda::conj(left);
        math::detail::gemv_guarded(Wc_key, v, y);
        eps(key % nh, q_full) = scale * nda::blas::dot(left, y);
      }
    }
    comm.all_reduce_in_place_n(eps.data(), eps.size(), std::plus<>{});
    ops.eps_inv_head_w = solvers::div_utils::extrapolate_eps_inv_q0(eps, mf, div_treatment);
    ops.eps_inv_head.resize(nh);
    auto freq = nda::reshape(ops.eps_inv_head_w, std::array<long, 2>{nh, 1});
    auto tau = nda::reshape(ops.eps_inv_head, std::array<long, 2>{nh, 1});
    ft.w_to_tau_PHsym(freq, tau);
    ops.hsex_head_factor = 1.0 + ops.eps_inv_head_w(0).real();
  }

  lap("3 head contractions eps(iw, q)");

  // Step 4: static HSEX dWc0_qPQ (iw == 0): the parent W_c(iw=0) of every parent IBZ q is made node-shared, and each rank
  // fills its own (q, P, Q) tile with the images of the parent matrices
  auto& wc = ops.dWc0_qPQ.emplace(make_distributed_array<nda::array<ComplexType, 3>>(
      comm, utils::lr_aux_kernel_pgrid(ranks), {nk, n, n}));
  {
    // 1. Owner of (q_p, 0) writes slot q_p; the other slots stay zero until the node copies are summed
    auto sW0 = math::shm::make_shared_array<nda::array_view<ComplexType, 3>>(mpi, {nq_p, n, n});
    for (long qp = 0; qp < nq_p; ++qp)
      if (_owner[qp * nh] == rank) sW0.local()(qp, nda::ellipsis{}) = Wc(qp * nh);
    sW0.all_reduce_parallel();
    // 2. dWc0(q, a, b) = phase_q(a) phase_q(b)^* W_c(q_p)[perm_q(a), perm_q(b)] on the tile of this rank (indices
    //    transposed for an anti q)
    const long my_q0 = wc.origin()[0], my_nq = wc.local_shape()[0];
    const long p0 = wc.origin()[1], np = wc.local_shape()[1];
    const long r0 = wc.origin()[2], nq_l = wc.local_shape()[2];
    auto wc_loc = wc.local();
    auto sW0_loc = sW0.local();
    for (long j = 0; j < my_nq; ++j) {
      const long q_full = my_q0 + j;
      auto src = sW0_loc(_group.q.slot[q_full], nda::ellipsis{});
      for (long a = 0; a < np; ++a)
        for (long b = 0; b < nq_l; ++b)
          wc_loc(j, a, b) = image_element(src, q_full, p0 + a, r0 + b);
    }
  }
  lap("4 static HSEX dWc0 (node-shared parent W)");

  // Step 5: symmetry check of the parent stars on W_c(iw) of the matrices of this rank (no Z): W_c of a member q of a star
  // must be the image of W_c of its representative, both built from the parent matrix. The star sets of pack are subgroups
  {
    double norms[2]{};
    std::vector<std::vector<long>> actions_of_qp(nq_p);
    for (long idx = 0; idx < long(group.q.target.size()); ++idx) {
      if (group.q.operation[idx] == 0 && !group.q.anti[idx]) continue;
      actions_of_qp[group.q.slot[group.q.target[idx]]].push_back(idx);
    }
    Matrix mat_r(n, n), mat_q(n, n);
    // 3 representative frequencies: the map that is checked is the same at every frequency
    for (long key = 0; key < nq_p * nh; ++key) {
      const long iw = key % nh;
      if (_owner[key] != rank || (iw != 0 && iw != nh / 2 && iw != nh - 1)) continue;
      auto Wc_key = Wc(key);
      for (long idx : actions_of_qp[key / nh]) {
        const long q = group.q.target[idx], r = group.q.rep(q);
        for (long a = 0; a < n; ++a)
          for (long b = 0; b < n; ++b) {
            mat_r(a, b) = image_element(Wc_key, r, a, b);
            mat_q(a, b) = image_element(Wc_key, q, a, b);
          }
        for (long a = 0; a < n; ++a)
          for (long b = 0; b < n; ++b) {
            norms[0] += std::norm(image_element(mat_r, idx, a, b) - mat_q(a, b));
            norms[1] += std::norm(mat_q(a, b));
          }
      }
    }
    comm.all_reduce_in_place_n(norms, 2, std::plus<>{});
    const double err = std::sqrt(norms[0] / std::max(norms[1], 1e-300));
    app_log(2, "response stars: Wc(iw) relative L2 {:.3e}", err);
    utils::check(err < 1e-7, "response stars: Wc(iw) violates spatial or time-reversal symmetry (relative L2 {:.3e})", err);
  }
  lap("5 symmetry check of the stars");
}

void star_W_builder::pack(response_stars& stars, solvers::lr_w_irrep_cache* cache, lr_W_operands& ops, bool last) {
  using math::nda::make_distributed_array;
  utils::check(_dW_tau.has_value(), "star_W_builder::pack: called after the last pack");
  auto& mpi = _mpi;
  auto& comm = mpi.comm;
  auto& mf = *_view_thc.MF();
  auto const& pp = _group.piv;
  const long n = _n, nh = _nh;
  const long nq_p = _group.q.representatives.size();
  const long nr = stars.q.representatives.size();
  const long ranks = comm.size();
  step_timer lap;
  // the operands of the call before are freed first
  ops.dW_tRPQ.reset();
  ops.dW_tR_orbits.reset();
  ops.dW_full_wqPQ.reset();
  ops.dW_full_qpQ_wqPQ.reset();
  // W_full is read at q and at q+Q, for q the representatives of the stars
  const bool at_gamma = !stars.sewing_left.has_value();  // true: q+Q = q, one operand
  std::vector<long> q_slots = stars.q.representatives, qpQ_slots;
  if (!at_gamma)  // the q mesh has the order of the k mesh
    for (long q : q_slots) qpQ_slots.push_back(stars.kpq(q));

  // Step 1: assemble the packed Wc(tau, q_full, col) from the distributed dW_tau
  auto [packed, reader] = star_W_storage(mpi, stars, _group, mf, nh, n);
  auto const& cols = reader->orbits;
  auto const& tile = *stars.packed_W;
  const long nt_loc = tile.shape[0], t0_dst = tile.origin[0];
  const long p0_dst = tile.origin[2], q0_dst = tile.origin[3];
  const long ncols = cols.size();
  if (comm.size() == mpi.node_comm.size()) {
    // Single-node bounded slab: one q_p at a time ({nh, n, n} = 0.84 GiB on 8^3)
    math::shm::shared_array<nda::array_view<ComplexType, 3>> qslab(mpi, {nh, n, n}, /*zero_init=*/false);
    for (long q_p = 0; q_p < nq_p; ++q_p) {
      qslab.node_sync();
      qslab.local()(_dW_tau->local_range(0), _dW_tau->local_range(2), _dW_tau->local_range(3)) =
          _dW_tau->local()(nda::range::all, q_p, nda::ellipsis{});
      qslab.node_sync();
      auto qsl = qslab.local();
      auto pk = packed.local();
      for (long q_full : _parent_q_star[q_p]) {
        const bool anti = _group.q.anti[q_full];
        for (long c = 0; c < ncols; ++c) {
          const long a = p0_dst + cols[c].first, b = q0_dst + cols[c].second;
          const long u = pp.q_perm(q_full, a), v = pp.q_perm(q_full, b);
          const auto ph = pp.q_phase(q_full, a) * std::conj(pp.q_phase(q_full, b));
          const long r_idx = anti ? v : u, c_idx = anti ? u : v;
          const bool flip = not (*_selection)(r_idx, c_idx);   // true if (r_idx, c_idx) is not computed: conj of the transposed pair
          for (long t = 0; t < nt_loc; ++t)
            pk(t, q_full, c, 0) = ph * (flip ? std::conj(qsl(t0_dst + t, c_idx, r_idx)) : qsl(t0_dst + t, r_idx, c_idx));
        }
      }
    }
    qslab.node_sync();
  } else {
    // General multi-node bounded exchange via chunk-grid owner lookup
    // Every source rank holds all τ and all q_p of its (P, Q) tile: W(τ) lies on the grid (1, 1, np_P, np_Q)
    utils::check(_dW_tau->grid()[0] == 1 && _dW_tau->grid()[1] == 1,
                 "star_W_builder step 1: W(tau) must not be split over tau or q (grid {} {})", _dW_tau->grid()[0],
                 _dW_tau->grid()[1]);
    auto t_tiles = tiles(comm, _dW_tau->origin()[0], _dW_tau->local_shape()[0],
                                         _dW_tau->origin()[2], _dW_tau->local_shape()[2],
                                         _dW_tau->origin()[3], _dW_tau->local_shape()[3]);
    std::vector<long> p_starts, q_starts;
    for (long r = 0; r < ranks; ++r) {
      p_starts.push_back(t_tiles(r, 2));
      q_starts.push_back(t_tiles(r, 4));
    }
    for (auto* v : {&p_starts, &q_starts}) {
      std::sort(v->begin(), v->end());
      v->erase(std::unique(v->begin(), v->end()), v->end());
    }
    const long nP = p_starts.size(), nQ = q_starts.size();
    std::vector<long> p_chunk(n, -1), q_chunk(n, -1);
    std::vector<long> owner_grid(nP * nQ, -1);
    for (long r = 0; r < ranks; ++r) {
      utils::check(t_tiles(r, 3) == 0 || t_tiles(r, 5) == 0 || t_tiles(r, 1) == nh,
                   "star_W_builder step 1: rank {} holds {} of {} tau", r, t_tiles(r, 1), nh);
      long pc = std::lower_bound(p_starts.begin(), p_starts.end(), t_tiles(r, 2)) - p_starts.begin();
      long qc = std::lower_bound(q_starts.begin(), q_starts.end(), t_tiles(r, 4)) - q_starts.begin();
      for (long p = t_tiles(r, 2); p < t_tiles(r, 2) + t_tiles(r, 3); ++p) p_chunk[p] = pc;
      for (long q = t_tiles(r, 4); q < t_tiles(r, 4) + t_tiles(r, 5); ++q) q_chunk[q] = qc;
      owner_grid[pc * nQ + qc] = r;
    }
    auto owner_of = [&](long P, long Q) { return owner_grid[p_chunk[P] * nQ + q_chunk[Q]]; };
    // The τ range [t0, t0 + nt) of the packed tile of every rank: a source replies to each request with the nt values
    // of the requester's range
    auto t_ranges = tiles(comm, t0_dst, nt_loc, 0, 0, 0, 0);
    const long batch_q = std::max(1L, std::min(4L, nq_p));
    // Rank-0 time of each phase summed over the batches: request build + sort, key exchange, value fill, value
    // exchange, scatter
    double t_phase[5] = {0, 0, 0, 0, 0}, t_mark = MPI_Wtime();
    auto phase = [&](int i) { const double now = MPI_Wtime(); t_phase[i] += now - t_mark; t_mark = now; };
    for (long q0 = 0; q0 < nq_p; q0 += batch_q) {
      const long q1 = std::min(nq_p, q0 + batch_q);
      // Build requests: one key = (q_p * n + src_P) * n + src_Q per matrix element block (all τ of the requester
      // are in the reply), each with the index of its ref
      std::vector<std::vector<std::pair<int64_t, long>>> req_by_r(ranks);
      struct ref_t { long q_full, c; ComplexType ph; long pos; bool flip; };
      std::vector<ref_t> refs;
      for (long q_p = q0; q_p < q1; ++q_p) {
        for (long q_full : _parent_q_star[q_p]) {
          const bool anti = _group.q.anti[q_full];
          for (long c = 0; c < ncols; ++c) {
            const long a = p0_dst + cols[c].first, b = q0_dst + cols[c].second;
            const long u = pp.q_perm(q_full, a), v = pp.q_perm(q_full, b);
            const long sP0 = anti ? v : u, sQ0 = anti ? u : v;
            const bool flip = not (*_selection)(sP0, sQ0);   // true if (sP0, sQ0) is not computed: conj of the transposed pair
            const long sP = flip ? sQ0 : sP0, sQ = flip ? sP0 : sQ0;
            const auto ph = pp.q_phase(q_full, a) * std::conj(pp.q_phase(q_full, b));
            const long r_src = owner_of(sP, sQ);
            const int64_t key = (int64_t(q_p) * n + sP) * n + sQ;
            req_by_r[r_src].push_back({key, long(refs.size())});
            refs.push_back({q_full, c, ph, -1, flip});
          }
        }
      }
      // Each source's distinct keys in increasing order, sent once; a ref reads its values at position pos of the
      // reply, the slot of its key (nt_loc values per slot)
      std::vector<int> sc(ranks, 0), sd(ranks, 0), rc(ranks, 0), rd(ranks, 0);
      std::vector<int64_t> send_req;
      for (long r = 0; r < ranks; ++r) {
        auto& v = req_by_r[r];
        std::sort(v.begin(), v.end());
        sd[r] = int(send_req.size());
        for (auto const& [key, i] : v) {
          if (long(send_req.size()) == sd[r] || send_req.back() != key) send_req.push_back(key);
          refs[i].pos = long(send_req.size()) - 1;
        }
        utils::check(long(send_req.size()) <= INT_MAX, "star_W_builder: request overflow");
        sc[r] = int(send_req.size()) - sd[r];
        std::vector<std::pair<int64_t, long>>().swap(v);
      }
      MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, comm.get());
      long tot_r = 0;
      for (long r = 0; r < ranks; ++r) {
        utils::check(rc[r] <= INT_MAX - tot_r, "star_W_builder: recv request overflow");
        rd[r] = int(tot_r); tot_r += rc[r];
      }
      phase(0);
      std::vector<int64_t> recv_req(tot_r);
      MPI_Alltoallv(send_req.data(), sc.data(), sd.data(), MPI_INT64_T,
                    recv_req.data(), rc.data(), rd.data(), MPI_INT64_T, comm.get());
      phase(1);
      // Values of the requests received from rank r: nt of r values each, so the counts (MPI int) are bounded here
      std::vector<int> rc_val(ranks), rd_val(ranks), sc_val(ranks), sd_val(ranks);
      long tot_r_val = 0, tot_s_val = 0;
      for (long r = 0; r < ranks; ++r) {
        const long nt_r = t_ranges(r, 1);
        utils::check(long(rc[r]) * nt_r <= INT_MAX - tot_r_val && long(sc[r]) * nt_loc <= INT_MAX - tot_s_val,
                     "star_W_builder: value exchange exceeds the MPI count");
        rc_val[r] = int(rc[r] * nt_r); rd_val[r] = int(tot_r_val); tot_r_val += rc_val[r];
        sc_val[r] = int(sc[r] * nt_loc); sd_val[r] = int(tot_s_val); tot_s_val += sc_val[r];
      }
      std::vector<ComplexType> send_val(tot_r_val);
      const long mp0 = _dW_tau->origin()[2], mq0 = _dW_tau->origin()[3];
      auto dW_loc = _dW_tau->local();
      for (long r = 0; r < ranks; ++r) {
        const long t0_r = t_ranges(r, 0), nt_r = t_ranges(r, 1);
        for (long i = rd[r]; i < rd[r] + rc[r]; ++i) {
          int64_t key = recv_req[i];
          long sQ = long(key % n); key /= n;
          long sP = long(key % n); key /= n;
          long qp = long(key);
          ComplexType* out = send_val.data() + rd_val[r] + (i - rd[r]) * nt_r;
          for (long t = 0; t < nt_r; ++t) out[t] = dW_loc(t0_r + t, qp, sP - mp0, sQ - mq0);
        }
      }
      phase(2);
      std::vector<ComplexType> recv_val(tot_s_val);
      MPI_Alltoallv(send_val.data(), rc_val.data(), rd_val.data(), MPI_CXX_DOUBLE_COMPLEX,
                    recv_val.data(), sc_val.data(), sd_val.data(), MPI_CXX_DOUBLE_COMPLEX, comm.get());
      phase(3);
      for (auto const& rf : refs)
        for (long t = 0; t < nt_loc; ++t) {
          const ComplexType w = recv_val[rf.pos * nt_loc + t];
          packed.local()(t, rf.q_full, rf.c, 0) = rf.ph * (rf.flip ? std::conj(w) : w);
        }
      phase(4);
    }
    app_log(2, "response stars: parent B3 step 1 phases (rank 0, {} batches): requests {:.3f}, key exchange {:.3f}, "
               "value fill {:.3f}, value exchange {:.3f}, scatter {:.3f} s",
            (nq_p + batch_q - 1) / batch_q, t_phase[0], t_phase[1], t_phase[2], t_phase[3], t_phase[4]);
  }
  if (last) _dW_tau.reset();
  lap("1 pack W(tau, q_full) from the Dyson solve");

  {
    // W(t,R) is real on the pair columns (W(q)^† = W(q), W(-q) = W(q)^T): keep its real part
    auto W_tR = lr_precompute_W_tRPQ(packed, _view_thc);
    auto const loc = W_tR.local();
    ops.dW_tR_orbits.emplace(lr_star_R{nda::array<double,3>(loc.extent(0), loc.extent(1), loc.extent(2)), reader});
    std::array<double,2> defect{};
    take_real_R(loc, ops.dW_tR_orbits->values.data(), defect);
    check_real_R(comm, defect, "W_c(τ)");
  }
  packed = lr_W_operands::dArr_4D_t{}; // free packed immediately
  lap("2 q -> R transform of W");

  // true: every (iω, slot) matrix of the Dyson lies on one rank and the legs are read from the parent blocks
  const bool shared_legs = _with_W_full && cache && ranks <= nh * nr;
  if (shared_legs) {
    if (!_parent_blocks) build_parent_blocks();
    cache->parent = _parent_blocks;
    lap("2b irrep blocks of the parent W");
  }

  // Step 3: scatter the representative W(iω) of the stars in bounded frequency waves. The target is the frequency layout
  // of `cache` (lr_w_irrep_cache::frequency_W, where lr_setup reads W_full) if the cache is given and that layout
  // applies, else the q-distributed ops.dW_full_wqPQ.
  lr_W_operands::dArr_4D_t *full = nullptr;
  if (_with_W_full) {
    using solvers::lr_w_irrep_cache;
    const bool frequency = cache && lr_w_irrep_cache::frequency_layout(ranks, nh, nr);
    // true: the W solve of this layout runs on the node planes, which needs equal block-placed nodes, every τ pool
    // inside a node and no leakage diagnostics
    const long rpn = mpi.ranks_per_node;
    const bool node_planes = rpn > 0 && __app_verbosity__ < 3 &&
        rpn % (ranks / std::get<0>(utils::lr_W_q_local_dist(ranks, nh, n, rpn))[0]) == 0;
    if (frequency) {
      full = &cache->frequency_W.emplace(cache->frequency_buffer(mpi, {nh, nr, n, n}, _view_thc, q_slots, qpQ_slots,
                                                                 node_planes, shared_legs));
    } else if (shared_legs) {
      // q pools of whole matrices, the layout only: origin and extents of (ω, q) as make_distributed_array splits them
      auto wq = make_distributed_array<nda::array<ComplexType, 4>>(comm, {1, ranks, 1, 1}, {nh, nr, 1, 1}, {1, 1, 1, 1});
      full = &ops.dW_full_wqPQ.emplace(std::addressof(comm), std::array<long, 4>{1, ranks, 1, 1},
                                       std::array<long, 4>{nh, nr, n, n},
                                       std::array<long, 4>{wq.local_shape()[0], wq.local_shape()[1], 0, 0}, wq.origin(),
                                       std::array<long, 4>{1, 1, n, n});
    } else {
      auto [grid, bs] = solvers::scr_coulomb_fourier_t::ft_buffer_dist(ranks, {nh, nr, n, n});
      full = &ops.dW_full_wqPQ.emplace(make_distributed_array<nda::array<ComplexType, 4>>(comm, grid, {nh, nr, n, n}, bs));
      utils::check(full->local_shape()[0] == nh, "star_W_builder: split frequency axis");
    }
    if (!shared_legs) scatter_W_full(q_slots, *full);
    if (!at_gamma) {  // the second operand, on the layout of the first
      ops.dW_full_qpQ_wqPQ.emplace(full->communicator(), full->grid(), full->global_shape(), full->local_shape(),
                                   full->origin(), full->block_size());
      if (!shared_legs) scatter_W_full(qpQ_slots, *ops.dW_full_qpQ_wqPQ);
    }
    app_log(2, "response stars: W_full of {} reps{} on the {} layout{}", nr, at_gamma ? "" : " (q and q+Q)",
            frequency ? "frequency" : "q-distributed", shared_legs ? ", legs from the parent blocks" : "");
  }
  lap("3 scatter of W_full");

  // Step 4: add bare Z(q_rep) in place
  if (full && !shared_legs) add_bare_Z(q_slots, *full);
  if (ops.dW_full_qpQ_wqPQ && !shared_legs) add_bare_Z(qpQ_slots, *ops.dW_full_qpQ_wqPQ);
  lap("4 bare Z");

  app_log(2, "response stars: parent B3 equilibrium W complete in {:.3f} s, {} parent -> {} star reps, HSEX ε⁻¹(iν=0) = {:.9f}",
          MPI_Wtime() - lap.start, nq_p, nr, ops.hsex_head_factor);
}

void star_W_builder::build_parent_blocks() {
  using solvers::lr_w_parent_blocks;
  auto& comm = _mpi.comm;
  auto& mf = *_view_thc.MF();
  auto const& pp = _group.piv;
  const long n = _n, nh = _nh;
  const long nq_p = _group.q.representatives.size();
  const long ranks = comm.size(), rank = comm.rank();
  auto blocks = std::make_shared<lr_w_parent_blocks>();

  // 1. Pivot maps of the full-BZ q; q_p itself is the identity image of q_p
  blocks->slot.assign(_group.q.slot.begin(), _group.q.slot.end());
  blocks->anti = _group.q.anti;
  blocks->perm.rebind(pp.q_perm);
  blocks->phase.rebind(pp.q_phase);
  for (long q : _group.q.representatives) {
    bool identity = not _group.q.anti[q];
    for (long a = 0; a < n; ++a) identity = identity && pp.q_perm(q, a) == a && std::abs(pp.q_phase(q, a) - 1.0) < 1e-10;
    utils::check(identity, "star_W_builder: the parent IBZ point {} is not its own identity image", q);
  }

  // 2. Basis of every q_p under the parent group, built by one rank and broadcast
  auto ops = mf::parent_symmetry_ops(comm, mf);
  auto ps = solvers::lr_w_pivot_symmetry(_view_thc, ops);
  auto qpts = qpts_to_crystal(mf, mf.Qpts());
  blocks->basis.resize(nq_p);
  for (long qp = 0; qp < nq_p; ++qp)
    if (qp % ranks == rank)
      blocks->basis[qp] = make_little_group_basis(ps, ops, qpts(_group.q.representatives[qp], nda::range::all));
  for (long qp = 0; qp < nq_p; ++qp) broadcast_little_group_basis(comm, blocks->basis[qp], int(qp % ranks));

  // 3. Layout of the store: per (q_p, iω) the complex blocks, then the real ones as doubles. A trivial little group: W(q_p)
  long total = 0;
  for (auto const& b : blocks->basis) {
    solvers::lr_w_leg leg;
    auto [n_complex, n_real] = b.trivial() ? std::pair{n * n, 0L} : leg.set_offsets(b);
    blocks->offset.push_back(total);
    blocks->n_complex.push_back(n_complex);
    blocks->stride.push_back(n_complex + (n_real + 1) / 2);
    total += nh * blocks->stride.back();
  }
  blocks->data.emplace(math::shm::make_shared_array<nda::array_view<ComplexType, 1>>(_mpi, {total}));

  // 4. The owner of W_c(q_p, iω) writes its blocks of W_c + Z; the node copies are then summed
  if (!_parent_Z) _parent_Z.emplace(_view_thc.parent_Z_to_shm());
  std::vector<ComplexType> tmp;
  nda::array<ComplexType, 2> W(n, n), projected(n, n);
  double worst = 0;
  for (long key = 0; key < nq_p * nh; ++key) {
    if (_owner[key] != rank) continue;
    const long qp = key / nh, iw = key % nh;
    auto const& b = blocks->basis[qp];
    W = Wc(key);
    W += _parent_Z->local()(qp, nda::ellipsis{});
    ComplexType* out = blocks->data->local().data() + blocks->offset[qp] + iw * blocks->stride[qp];
    if (b.trivial()) {
      std::copy_n(W.data(), n * n, out);
      continue;
    }
    solvers::lr_w_leg leg;
    worst = std::max(worst, leg.setup(b, W, tmp, projected));
    utils::check(leg.basis != nullptr, "star_W_builder: W(q_p = {}, iw = {}) violates its little group (defect {:.3e})", qp,
                 iw, worst);
    std::copy(leg.blocks.begin(), leg.blocks.end(), out);
    std::copy(leg.real_blocks.begin(), leg.real_blocks.end(), reinterpret_cast<double*>(out + blocks->n_complex[qp]));
  }
  blocks->data->all_reduce_parallel();
  comm.all_reduce_in_place_n(&worst, 1, mpi3::max<>{});
  app_log(2, "response stars: irrep blocks of W on the {} parent IBZ q, {:.3f} GiB per node, maximum projection defect {:.3e}",
          nq_p, double(total) * sizeof(ComplexType) / (1L << 30), worst);
  _parent_blocks = std::move(blocks);
  // true: every star set reads its legs from the blocks (none has fewer q representatives than the parent IBZ), so the
  // W matrices and Z are not read any more
  if (ranks <= nh * nq_p) {
    _Wc.reset();
    _parent_Z.reset();
  }
}

void star_W_builder::scatter_W_full(std::vector<long> const& q_slots, lr_W_operands::dArr_4D_t& full) {
  auto& comm = _mpi.comm;
  const long ranks = comm.size(), rank = comm.rank(), nh = _nh;
  const long nr = q_slots.size();
  // The send and receive buffers are kept (their capacity) over all waves, not built and page-faulted in every wave
  exchange msg(ranks);
  // (first, rows) of the frequency range and the (q, P, Q) tile of every rank
  auto w_tiles = tiles(comm, full.origin()[0], full.local_shape()[0], 0, 0, 0, 0);
  auto full_tiles = tiles(comm, full.origin()[1], full.local_shape()[1],
                          full.origin()[2], full.local_shape()[2],
                          full.origin()[3], full.local_shape()[3]);
  const long iw_batch = 4;
  const long my_w0 = full.origin()[0], my_w1 = my_w0 + full.local_shape()[0];
  const long my_s0 = full.origin()[1], my_ns = full.local_shape()[1];
  const long blk = full.local_shape()[2] * full.local_shape()[3];
  // Rank-0 time of pack (sizes + images), exchange and unpack summed over the waves; per rank, the source
  // images (iw, q_rep) it sends and their elements
  double t_phase[3] = {0, 0, 0}, t_mark = MPI_Wtime();
  auto phase = [&](int i) { const double now = MPI_Wtime(); t_phase[i] += now - t_mark; t_mark = now; };
  long sent[2] = {0, 0};
  // The rank that sends the image (iω, slot): the ranks of the node that holds its parent matrix take the images in turn
  std::vector<std::vector<long>> node_ranks(ranks);
  for (long r = 0; r < ranks; ++r) node_ranks[_node_of[r]].push_back(r);
  std::vector<long> images(ranks, 0), sender(nh * nr);
  for (long iw = 0; iw < nh; ++iw)
    for (long slot = 0; slot < nr; ++slot) {
      const long key = _group.q.slot[q_slots[slot]] * nh + iw;
      const long node = _node_of[_owner[key]];
      sender[iw * nr + slot] = node_ranks[node][images[node]++ % long(node_ranks[node].size())];
      if (sender[iw * nr + slot] == rank) ++sent[0];
    }
  for (long iw0 = 0; iw0 < nh; iw0 += iw_batch) {
    const long iw1 = std::min(nh, iw0 + iw_batch);
    msg.reserve(comm, [&](long r) {
      long count = 0;
      const long s0 = full_tiles(r, 0), s1 = s0 + full_tiles(r, 1);
      const long rblk = full_tiles(r, 3) * full_tiles(r, 5);
      const long w0 = std::max(iw0, w_tiles(r, 0)), w1 = std::min(iw1, w_tiles(r, 0) + w_tiles(r, 1));
      for (long iw = w0; iw < w1; ++iw)
        for (long slot = s0; slot < s1; ++slot) {
          if (sender[iw * nr + slot] == rank) count += rblk;
        }
      return count;
    });
    for (long r = 0; r < ranks; ++r) {
      long off = msg.sd[r];
      const long s0 = full_tiles(r, 0), s1 = s0 + full_tiles(r, 1);
      const long p0 = full_tiles(r, 2), np = full_tiles(r, 3);
      const long r0 = full_tiles(r, 4), nq_l = full_tiles(r, 5);
      const long w0 = std::max(iw0, w_tiles(r, 0)), w1 = std::min(iw1, w_tiles(r, 0) + w_tiles(r, 1));
      for (long iw = w0; iw < w1; ++iw)
        for (long slot = s0; slot < s1; ++slot) {
          if (sender[iw * nr + slot] != rank) continue;
          const long q = q_slots[slot];
          auto src = Wc(_group.q.slot[q] * nh + iw);
          for (long a = 0; a < np; ++a)
            for (long b = 0; b < nq_l; ++b)
              msg.send[off++] = image_element(src, q, p0 + a, r0 + b);
        }
    }
    sent[1] += long(msg.send.size());
    phase(0);
    msg.run(comm);
    phase(1);
    std::vector<long> roff(ranks);
    for (long r = 0; r < ranks; ++r) roff[r] = msg.rd[r];
    for (long iw = std::max(iw0, my_w0); iw < std::min(iw1, my_w1); ++iw)
      for (long j = 0; j < my_ns; ++j) {
        const long r_src = sender[iw * nr + my_s0 + j];
        std::copy_n(msg.recv.data() + roff[r_src], blk, full.local()(iw - my_w0, j, nda::ellipsis{}).data());
        roff[r_src] += blk;
      }
    phase(2);
  }
  // Max over ranks of the elements sent (exact in a double below 2^53) and of the pack and exchange times
  double max_all[4] = {double(sent[0]), double(sent[1]), t_phase[0], t_phase[1]};
  comm.all_reduce_in_place_n(max_all, 4, mpi3::max<>{});
  comm.all_reduce_in_place_n(sent, 2, std::plus<>{});
  app_log(2, "response stars: parent B3 step 3 {} reps (rank 0): pack {:.3f}, exchange {:.3f}, unpack {:.3f} s; "
             "images per rank max {} mean {:.1f}; sent per rank max {:.3f} mean {:.3f} GiB; "
             "max over ranks: pack {:.3f}, exchange {:.3f} s",
          nr, t_phase[0], t_phase[1], t_phase[2], long(max_all[0]), double(sent[0]) / ranks,
          max_all[1] * 16.0 / (1L << 30), sent[1] * 16.0 / ranks / (1L << 30), max_all[2], max_all[3]);
}

void star_W_builder::add_bare_Z(std::vector<long> const& q_slots, lr_W_operands::dArr_4D_t& full) {
  const long nw_loc = full.local_shape()[0], nq_loc = full.local_shape()[1];
  // 1. Z(q)[P tile, Q tile] of the local slots, from the parent Z gathered once for all star sets
  if (!_parent_Z) _parent_Z.emplace(_view_thc.parent_Z_to_shm());
  std::vector<long> q_list(nq_loc);
  for (long j = 0; j < nq_loc; ++j) q_list[j] = q_slots[full.origin()[1] + j];
  nda::array<ComplexType, 3> Z_tiles(nq_loc, full.local_shape()[2], full.local_shape()[3]);
  _view_thc.fill_Z_tiles_from_parent(q_list, full.local_range(2), full.local_range(3), Z_tiles, &*_parent_Z);
  // 2. W(iw, q, P, Q) += Z(q)(P, Q)
  for (long iw = 0; iw < nw_loc; ++iw)
    for (long j = 0; j < nq_loc; ++j)
      full.local()(iw, j, nda::ellipsis{}) += Z_tiles(j, nda::ellipsis{});
}

} // namespace methods
