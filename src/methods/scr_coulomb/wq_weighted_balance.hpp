#ifndef COQUI_WQ_WEIGHTED_BALANCE_HPP
#define COQUI_WQ_WEIGHTED_BALANCE_HPP

#include <algorithm>
#include <climits>
#include <numeric>
#include <vector>

#include "mpi3/communicator.hpp"
#include "nda/nda.hpp"
#include "utilities/check.hpp"
#include "configuration.hpp"

namespace methods {
namespace solvers {

/**
 * Assignment of the (w, q) matrices of a (w, q, P, Q) distributed array with an undivided w axis, one rank per matrix
 * (grid (1, nproc, 1, 1), q block size 1), to the ranks that solve them, with a cost c_q per matrix of q.
 *
 * The matrices of q are owned by the q pool (= rank) that holds q. Every matrix is solved by one rank:
 *   1. each rank keeps its own matrices, heaviest q first, while its load stays within the mean load T = sum_q nw c_q / nproc
 *      (a matrix is kept if the rank has no load yet);
 *   2. the other matrices, heaviest first (ties by q, w), go to the rank with the smallest load (LPT), including the own
 *      rank if it is that one.
 * Every rank computes the same assignment from (nw, nq, c). A matrix solved elsewhere is sent whole to its solver before the
 * solve and back after it. Matrices are independent of each other, so where a matrix is solved does not change its value.
 *
 * Why not wq_tail_balance_t: that class lends equal-cost matrices of the tail q to the pools beyond the last q, with the
 * target count of matrices per pool; the irrep block solves of the q have costs that differ by up to 700x between q.
 * Callers: scr_coulomb_t::dyson_W_tau_irreps and the LR irrep-block W (lr_w_irrep.hpp).
 */
class wq_weighted_balance_t {
 public:
  using ComplexType = std::complex<double>;

  /// A matrix (w, q) of the global list, with the owner rank and the solver rank.
  struct item_t {
    long w, q;
    int owner, solver;
  };

  template<typename darray_4D_t>
  wq_weighted_balance_t(const darray_4D_t& dX_wqPQ, std::vector<double> const& cost_q)
      : _comm(dX_wqPQ.communicator()) {
    auto pgrid = dX_wqPQ.grid();
    auto [nw, nq, NP, NQ] = dX_wqPQ.global_shape();
    auto [nw_loc, nq_loc, NP_loc, NQ_loc] = dX_wqPQ.local_shape();
    auto q_origin = dX_wqPQ.origin()[1];
    utils::check(pgrid[0] == 1 and pgrid[2] * pgrid[3] == 1 and dX_wqPQ.block_size()[1] == 1,
                 "wq_weighted_balance_t: the grid must be (1, nproc, 1, 1) with q block size 1, got ({}, {}, {}, {}) and q block {}",
                 pgrid[0], pgrid[1], pgrid[2], pgrid[3], dX_wqPQ.block_size()[1]);
    long npools = pgrid[1], n = nq / npools, r = nq % npools;
    long rank = _comm->rank();
    long q_first = (rank < r) ? rank * (n + 1) : r * (n + 1) + (rank - r) * n;
    utils::check(q_origin == q_first and nq_loc == n + (rank < r ? 1 : 0) and nw_loc == nw,
                 "wq_weighted_balance_t: q layout differs from contiguous q pools");
    assign(nw, nq, NP, NQ, cost_q);
  }

  /// The assignment alone, without an array: the ranks of comm are the pools, and a matrix (w, q) is owned by the pool of q as above
  /// (owner() of the items), but only solver() is used when the matrices are sent straight to their solvers (solved()).
  wq_weighted_balance_t(boost::mpi3::communicator& comm, long nw, long nq, long NP, long NQ, std::vector<double> const& cost_q)
      : _comm(&comm) {
    assign(nw, nq, NP, NQ, cost_q);
  }

  /// the matrices solved here, own and borrowed, in the order of the global item list (id = q nw + w)
  std::vector<long> solved() const {
    std::vector<long> ids;
    for (long id = 0; id < long(_items.size()); ++id) if (_items[id].solver == _comm->rank()) ids.push_back(id);
    return ids;
  }
  /// all items (w, q, owner, solver) of the global list
  std::vector<item_t> const& items() const { return _items; }

 private:
  /// Fills the items, the load and the own / borrowed / lent lists from the costs (see the class comment), identically on every rank.
  void assign(long nw, long nq, long NP, long NQ, std::vector<double> const& cost_q) {
    utils::check(long(cost_q.size()) == nq, "wq_weighted_balance_t: {} costs for {} q", cost_q.size(), nq);
    _nw = nw; _nq = nq; _NP = NP; _NQ = NQ;
    long npools = _comm->size(), n = nq / npools, r = nq % npools;
    long rank = _comm->rank();
    long q_first = (rank < r) ? rank * (n + 1) : r * (n + 1) + (rank - r) * n;
    _q_origin = q_first;
    utils::check(NP * NQ < INT_MAX, "wq_weighted_balance_t: a matrix of {} elements exceeds the MPI int count", NP * NQ);

    // 1. items and owners (pool of q: the first r pools hold n + 1 q, the others n)
    auto owner_of = [&](long q) -> int { return q < r * (n + 1) ? int(q / (n + 1)) : int(r + (q - r * (n + 1)) / n); };
    long nitems = nq * nw;
    _items.resize(nitems);
    double total = 0.0;
    for (long q = 0; q < nq; ++q) {
      total += double(nw) * cost_q[q];
      for (long w = 0; w < nw; ++w) _items[q * nw + w] = {w, q, owner_of(q), -1};
    }
    double T = total / double(npools);
    std::vector<double> load(npools, 0.0);

    // 2. each owner keeps its own matrices, heaviest q first, while within T
    std::vector<long> rest;
    for (long e = 0; e < npools; ++e) {
      std::vector<long> own_q;
      for (long q = 0; q < nq; ++q) if (owner_of(q) == e) own_q.push_back(q);
      std::stable_sort(own_q.begin(), own_q.end(), [&](long a, long b) { return cost_q[a] > cost_q[b]; });
      for (long q : own_q)
        for (long w = 0; w < nw; ++w) {
          long id = q * nw + w;
          if (load[e] == 0.0 or load[e] + cost_q[q] <= T * (1.0 + 1e-9)) { _items[id].solver = int(e); load[e] += cost_q[q]; }
          else rest.push_back(id);
        }
    }
    // 3. the others: heaviest first to the least-loaded rank
    std::stable_sort(rest.begin(), rest.end(), [&](long a, long b) { return cost_q[_items[a].q] > cost_q[_items[b].q]; });
    for (long id : rest) {
      long e = std::min_element(load.begin(), load.end()) - load.begin();
      _items[id].solver = int(e);
      load[e] += cost_q[_items[id].q];
    }
    _load_max = *std::max_element(load.begin(), load.end());
    _load_mean = T;

    // 4. what this rank solves, borrows, lends (global item order, so that sender and receiver post the same order)
    for (long id = 0; id < nitems; ++id) {
      auto const& it = _items[id];
      if (it.solver == rank and it.owner == rank) _own.push_back(id);
      else if (it.solver == rank) _borrowed.push_back(id);
      else if (it.owner == rank) _lent.push_back(id);
    }
    // borrowed rows ordered by id, i.e. by (q, w)
    long nb_max = 0;
    for (long e = 0; e < npools; ++e) {
      long c = 0;
      for (auto const& it : _items) if (it.solver == e and it.owner != e) ++c;
      nb_max = std::max(nb_max, c);
    }
    _n_borrowed_max = nb_max;
  }

 public:
  /// own matrices solved here: ids of (q, w) = (id / nw, id % nw)
  std::vector<long> const& own() const { return _own; }
  /// matrices solved here that belong to other ranks, in the row order of the borrow buffer
  std::vector<long> const& borrowed() const { return _borrowed; }
  item_t const& item(long id) const { return _items[id]; }
  long n_borrowed_max() const { return _n_borrowed_max; }
  /// the largest load over the ranks and the mean load, in units of the cost c_q
  double load_max() const { return _load_max; }
  double load_mean() const { return _load_mean; }
  long local_q(long id) const { return _items[id].q - _q_origin; }
  long w_of(long id) const { return _items[id].w; }

  /// Owner → solver: the lent matrices X(w, q_loc, :, :) land in the rows of B (resized to (n_borrowed, NP, NQ)).
  /// Collective over the communicator of X.
  void lend(nda::ArrayOfRank<4> auto&& X_loc, nda::array<ComplexType, 3>& B) const {
    B.resize(std::array<long, 3>{long(_borrowed.size()), _NP, _NQ});
    exchange<true>(X_loc, B);
  }

  /// Solver → owner: B(row, :, :) back into X(w, q_loc, :, :) of the owner. Collective over the communicator of X.
  void give_back(nda::array<ComplexType, 3> const& B, nda::ArrayOfRank<4> auto&& X_loc) const {
    exchange<false>(X_loc, B);
  }

 private:
  /// lend == true: lent matrices of X are sent and received into the rows of B; false: the rows of B are sent and received into X.
  template<bool lend, typename X_t, typename Buffer>
  void exchange(X_t&& X_loc, Buffer& B) const {
    long m = _NP * _NQ;
    std::vector<MPI_Request> req;
    req.reserve(_lent.size() + _borrowed.size());
    int tag = lend ? 21 : 22;
    for (size_t row = 0; row < _borrowed.size(); ++row) {
      req.emplace_back();
      int peer = _items[_borrowed[row]].owner;
      if constexpr (lend) MPI_Irecv(B.data() + row * m, int(m), MPI_CXX_DOUBLE_COMPLEX, peer, tag, _comm->get(), &req.back());
      else      MPI_Isend(B.data() + row * m, int(m), MPI_CXX_DOUBLE_COMPLEX, peer, tag, _comm->get(), &req.back());
    }
    for (long id : _lent) {
      req.emplace_back();
      int peer = _items[id].solver;
      auto* p = &X_loc(w_of(id), local_q(id), 0, 0);
      if constexpr (lend) MPI_Isend(p, int(m), MPI_CXX_DOUBLE_COMPLEX, peer, tag, _comm->get(), &req.back());
      else      MPI_Irecv(p, int(m), MPI_CXX_DOUBLE_COMPLEX, peer, tag, _comm->get(), &req.back());
    }
    MPI_Waitall(int(req.size()), req.data(), MPI_STATUSES_IGNORE);
  }

  boost::mpi3::communicator* _comm;
  long _nw = 0, _nq = 0, _NP = 0, _NQ = 0, _q_origin = 0;
  std::vector<item_t> _items;
  std::vector<long> _own, _borrowed, _lent;
  long _n_borrowed_max = 0;
  double _load_max = 0.0, _load_mean = 0.0;
};

} // namespace solvers
} // namespace methods

#endif // COQUI_WQ_WEIGHTED_BALANCE_HPP
