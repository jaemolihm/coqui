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

#ifndef COQUI_WQ_TAIL_BALANCE_HPP
#define COQUI_WQ_TAIL_BALANCE_HPP

#include <algorithm>
#include <climits>
#include <vector>

#include "mpi3/communicator.hpp"
#include "nda/nda.hpp"
#include "itertools/itertools.hpp"
#include "utilities/check.hpp"
#include "numerics/distributed_array/nda.hpp"

namespace methods {
namespace solvers {

/**
 * Balanced split of the per-(w, q) matrix work of a (w, q, P, Q) distributed array with an undivided w axis
 * (grid (1, nqpools, np_P, np_Q), q block size 1).
 *
 * With nq = n·nqpools + r, the first r q pools hold n + 1 q points and the others n, so the busiest pool processes
 * (n + 1)·nw matrices against the mean nq·nw/nqpools (diamond nk8 at 96 ranks: 6·41 = 246 against 218.7). Here
 * every pool processes floor or ceil of nq·nw/nqpools matrices: pool e < r keeps the first n_kept frequencies of its
 * last local q (the tail q) and lends the others, in w order, to the pools j >= r, each of which borrows its share
 * from the concatenated list of lent frequencies. A lent matrix moves between the ranks at the same (P, Q) position
 * of the two pools, so the borrowing pool runs the same (P, Q) layout and block size, i.e. the same arithmetic.
 * With fewer q points than pools (n = 0, W_omega_balanced_proc_grid) the pools beyond the last q hold no matrix and borrow.
 *
 * Callers: scr_coulomb_t::dyson_W_in_place (W(q, iω) = Z [I - Π Z]^{-1} - Z per matrix) and
 * lr_scr_coulomb_t::lr_dyson_W_in_place (ΔW = W_full(q+Q) ΔΠ W_full(q) per matrix). Both compute each matrix
 * independently of the others, so where a matrix is computed does not change its value. The w axis cannot be split
 * instead (grid (nwpools, ...)): the τ <-> ω transforms need the whole ω axis on a rank, so a w-split layout costs
 * one extra global redistribute in each direction.
 */
class wq_tail_balance_t {
 public:
  using ComplexType = std::complex<double>;

  /// One contiguous run of lent frequencies [w0, w1) of an owner's tail q, held in rows [row0, row0 + w1 - w0) of
  /// the borrower's buffer.
  struct segment_t {
    int peer;
    long w0, w1, row0;
  };

  template<typename darray_4D_t>
  explicit wq_tail_balance_t(const darray_4D_t& dX_wqPQ) : _comm(dX_wqPQ.communicator()) {
    auto pgrid = dX_wqPQ.grid();
    auto [nw, nq, NP, NQ] = dX_wqPQ.global_shape();
    auto [nw_loc, nq_loc, NP_loc, NQ_loc] = dX_wqPQ.local_shape();
    _NP_loc = NP_loc;
    _NQ_loc = NQ_loc;
    _n_kept = nw;
    long npools = pgrid[1];
    long n = nq / npools, r = nq % npools;
    if (pgrid[0] != 1 or dX_wqPQ.block_size()[1] != 1 or r == 0) return;
    utils::check(nw_loc == nw, "wq_tail_balance_t: w axis must be undivided");

    // 1. Pool index and (P, Q) position of this rank: rank = pool·npq + ipq (row-major grid, w grid 1)
    long npq = pgrid[2] * pgrid[3];
    long pool = _comm->rank() / npq, ipq = _comm->rank() % npq;
    long q_first = (pool < r) ? pool * (n + 1) : r * (n + 1) + (pool - r) * n;
    utils::check(dX_wqPQ.origin()[1] == q_first and nq_loc == n + (pool < r ? 1 : 0),
                 "wq_tail_balance_t: q layout differs from contiguous q pools");

    // 2. Target matrices of pool j: T_j = floor(nq·nw/npools) + (j < (nq·nw) % npools)
    long U = nq * nw, base = U / npools, rem = U % npools;
    auto target = [&](long j) { return base + (j < rem ? 1 : 0); };
    // 3. Owner e < r keeps T_e - n·nw frequencies of its tail q and lends the rest; borrower j >= r takes T_j - n·nw
    auto kept = [&](long e) { return target(e) - n * nw; };
    auto taken = [&](long j) { return target(j) - n * nw; };

    // 4. Concatenated lent list: owner e occupies [L_e, L_e + nw - kept(e)); borrower j reads [S_j, S_j + taken(j))
    std::vector<long> L(r + 1, 0), S(npools - r + 1, 0);
    for (long e = 0; e < r; ++e) L[e + 1] = L[e] + nw - kept(e);
    for (long j = r; j < npools; ++j) S[j - r + 1] = S[j - r] + taken(j);
    utils::check(L[r] == S[npools - r], "wq_tail_balance_t: lent {} != borrowed {}", L[r], S[npools - r]);
    _active = (L[r] > 0);
    if (not _active) return;

    // 5. Segments = intersections of owner and borrower ranges, at the same (P, Q) position ipq
    for (long e = 0; e < r; ++e)
      for (long j = r; j < npools; ++j) {
        long a = std::max(L[e], S[j - r]), b = std::min(L[e + 1], S[j - r + 1]);
        if (a >= b) continue;
        long w0 = kept(e) + (a - L[e]), w1 = kept(e) + (b - L[e]);
        if (pool == e) _lent.push_back({int(j * npq + ipq), w0, w1, 0});
        if (pool == j) _borrowed.push_back({int(e * npq + ipq), w0, w1, a - S[j - r]});
      }
    if (pool < r) {
      _tail = nq_loc - 1;
      _n_kept = kept(pool);
    }
    if (pool >= r) _n_borrowed = taken(pool);
  }

  /// true if any rank of the communicator lends a matrix (same value on every rank)
  bool active() const { return _active; }
  /// local q index of the tail q of an owner pool, -1 on other ranks
  long tail() const { return _tail; }
  /// frequencies of the tail q computed on this rank: w < n_kept() (nw when there is no tail q)
  long n_kept() const { return _n_kept; }
  /// matrices borrowed by this rank (rows of its borrow buffer)
  long n_borrowed() const { return _n_borrowed; }
  /// runs of borrowed frequencies, in row order of the borrow buffer
  std::vector<segment_t> const& borrowed() const { return _borrowed; }

  /// Owner → borrower: rows w of X(w, tail, :, :) lent by this rank land in B(row, :, :) of the borrower.
  /// B is resized to (n_borrowed, NP_loc, NQ_loc). Collective over the communicator of X.
  void lend_rows(nda::ArrayOfRank<4> auto const& X_loc, nda::array<ComplexType, 3>& B) const {
    B.resize(std::array<long, 3>{_n_borrowed, _NP_loc, _NQ_loc});
    exchange(true, [&](segment_t const& s, nda::array<ComplexType, 3>& buf) {
      for (long w = s.w0; w < s.w1; ++w) buf(w - s.w0, nda::ellipsis{}) = X_loc(w, _tail, nda::ellipsis{});
    }, B.data(), nullptr);
  }

  /// Owner → borrower: the tail-q block X(tail, :, :) of a q-only quantity X(q, P, Q) (local q blocks of this rank),
  /// once per borrowed segment, into B(iseg, :, :) in the order of borrowed(). X is read only on owner ranks.
  /// Collective over the communicator of the balanced array.
  void lend_matrix(nda::ArrayOfRank<3> auto const& X_loc, nda::array<ComplexType, 3>& B) const {
    B.resize(std::array<long, 3>{long(_borrowed.size()), _NP_loc, _NQ_loc});
    std::vector<MPI_Request> req;
    for (auto [i, s] : itertools::enumerate(_borrowed)) {
      req.emplace_back();
      MPI_Irecv(B.data() + i * _NP_loc * _NQ_loc, int(_NP_loc * _NQ_loc), MPI_CXX_DOUBLE_COMPLEX, s.peer, 0,
                _comm->get(), &req.back());
    }
    nda::array<ComplexType, 2> M_copy;
    if (not _lent.empty()) M_copy = X_loc(_tail, nda::ellipsis{});
    for (auto const& s : _lent) {
      req.emplace_back();
      MPI_Isend(M_copy.data(), int(_NP_loc * _NQ_loc), MPI_CXX_DOUBLE_COMPLEX, s.peer, 0, _comm->get(),
                &req.back());
    }
    MPI_Waitall(int(req.size()), req.data(), MPI_STATUSES_IGNORE);
  }

  /// Borrower → owner: B(row, :, :) back into X(w, tail, :, :) of the owner. Collective over the communicator of X.
  void return_rows(nda::array<ComplexType, 3> const& B, nda::ArrayOfRank<4> auto&& X_loc) const {
    exchange(false, [&](segment_t const& s, nda::array<ComplexType, 3>& buf) {
      for (long w = s.w0; w < s.w1; ++w) X_loc(w, _tail, nda::ellipsis{}) = buf(w - s.w0, nda::ellipsis{});
    }, nullptr, B.data());
  }

 private:
  /// lend == true: owners pack (pack(s, buf)) and send, borrowers receive into the rows of B_recv.
  /// lend == false: borrowers send the rows of B_send, owners receive and unpack (pack(s, buf) copies buf out).
  /// B_recv / B_send: data of the (n_borrowed, NP_loc, NQ_loc) borrow buffer; the one not used is nullptr.
  template<typename F>
  void exchange(bool lend, F&& pack, ComplexType* B_recv, ComplexType const* B_send) const {
    long m = _NP_loc * _NQ_loc;
    for (auto const* segments : {&_lent, &_borrowed})
      for (auto const& s : *segments)
        utils::check((s.w1 - s.w0) * m < INT_MAX, "wq_tail_balance_t: message of {} elements exceeds the MPI int count",
                     (s.w1 - s.w0) * m);
    std::vector<MPI_Request> req;
    std::vector<nda::array<ComplexType, 3>> owner_buf(_lent.size());
    for (auto [i, s] : itertools::enumerate(_lent)) owner_buf[i].resize(std::array<long, 3>{s.w1 - s.w0, _NP_loc, _NQ_loc});
    if (lend) {
      for (auto const& s : _borrowed) {
        req.emplace_back();
        MPI_Irecv(B_recv + s.row0 * m, int((s.w1 - s.w0) * m), MPI_CXX_DOUBLE_COMPLEX, s.peer, 1, _comm->get(),
                  &req.back());
      }
      for (auto [i, s] : itertools::enumerate(_lent)) {
        pack(s, owner_buf[i]);
        req.emplace_back();
        MPI_Isend(owner_buf[i].data(), int((s.w1 - s.w0) * m), MPI_CXX_DOUBLE_COMPLEX, s.peer, 1, _comm->get(),
                  &req.back());
      }
      MPI_Waitall(int(req.size()), req.data(), MPI_STATUSES_IGNORE);
    } else {
      for (auto [i, s] : itertools::enumerate(_lent)) {
        req.emplace_back();
        MPI_Irecv(owner_buf[i].data(), int((s.w1 - s.w0) * m), MPI_CXX_DOUBLE_COMPLEX, s.peer, 2, _comm->get(),
                  &req.back());
      }
      for (auto const& s : _borrowed) {
        req.emplace_back();
        MPI_Isend(B_send + s.row0 * m, int((s.w1 - s.w0) * m), MPI_CXX_DOUBLE_COMPLEX, s.peer, 2, _comm->get(),
                  &req.back());
      }
      MPI_Waitall(int(req.size()), req.data(), MPI_STATUSES_IGNORE);
      for (auto [i, s] : itertools::enumerate(_lent)) pack(s, owner_buf[i]);
    }
  }

  boost::mpi3::communicator* _comm;
  long _NP_loc = 0, _NQ_loc = 0;
  bool _active = false;
  long _tail = -1;
  long _n_kept = 0;
  long _n_borrowed = 0;
  std::vector<segment_t> _lent;
  std::vector<segment_t> _borrowed;
};

} // namespace solvers
} // namespace methods

#endif // COQUI_WQ_TAIL_BALANCE_HPP
