#ifndef COQUI_LR_W_IRREP_HPP
#define COQUI_LR_W_IRREP_HPP

#include <climits>
#include <map>
#include <numeric>
#include "numerics/shared_array/nda.hpp"
#include "methods/ERI/lr_w_leg.hpp"
#include "mean_field/symmetry/unfold_bz.h"
#include "methods/scr_coulomb/wq_weighted_balance.hpp"
#include "utilities/mpi_context.h"

namespace methods::solvers {

/// ΔW of a node on the response stars, read by lr_gw::evaluate_sigma instead of the local tiles of dDeltaW_tqPQ
struct lr_node_W {
  nda::array_const_view<ComplexType,4> q_t_PQ;   ///< (q slot, τ − t0, P, Q), node-shared
  long t0;                                       ///< first τ of the node
};

/// Pivot permutations of the symmetry operations `parent` on the THC points of thc, for make_little_group_basis
inline pivot_symmetry_t lr_w_pivot_symmetry(auto& thc, auto const& parent) {
  pivot_symmetry_t ps;
  ps.pivots = nda::array<long,1>(thc.ri());
  ps.mesh = nda::array<long,1>(thc.rho_g().mesh());
  for (auto const& op : parent)
    utils::check(std::abs(op.ft(0)) + std::abs(op.ft(1)) + std::abs(op.ft(2)) < 1e-9, "LR W blocks require symmorphic operations");
  ps.op_perm = methods::detail::pivot_permutations(parent,ps.pivots,ps.mesh,methods::detail::sorted_pivot_list(ps.pivots));
  return ps;
}

/**
 * The irrep blocks of W_c(q_p, iω) + Z(q_p) on the q points q_p of the parent IBZ, node-shared, from which the leg of
 * every image q = S q_p (S in the parent group) is read without a W matrix at q. Built by star_W_builder.
 *
 * With F the basis of q_p, W(q_p) = Σ F_i B_i F_i^H, and the image law of the pivot maps, a the pivot at q,
 *   W(q)_{ab} = φ_q(a) φ_q(b)^* W(q_p)[π_q a, π_q b]     (antiunitary image: [π_q b, π_q a]),
 * gives W(q) = Σ F'_i B'_i F'_i^H with
 *   F'(a, c) = φ_q(a) F(π_q a, c),        B'_i = B_i      for a unitary image,
 *   F'(a, c) = φ_q(a) F(π_q a, c)^*,      B'_i = B_i^T    for an antiunitary image.
 */
struct lr_w_parent_blocks {
  std::vector<little_group_basis_t> basis;      ///< of q_p, under the parent group, the same on every rank
  std::vector<long> offset, stride, n_complex;  ///< per q_p: start in data, elements per iω, complex elements of them
  /// per (q_p, iω): the complex blocks, then the real ones as doubles (the layout of lr_w_leg), in complex elements
  std::optional<math::shm::shared_array<nda::array_view<ComplexType,1>>> data;
  std::vector<long> slot;                       ///< q_p of every full-BZ q
  std::vector<bool> anti;                       ///< true: q is an antiunitary image of its q_p
  // views of the tables of the response stars of the builder, which outlive the drivers
  nda::array_const_view<long,2> perm;           ///< π_q(a)
  nda::array_const_view<ComplexType,2> phase;   ///< φ_q(a)

  long size() const { return data->local().size(); }

  /// The basis F' of the full-BZ point q. For a q_p with a trivial little group F is the identity and the block is W(q_p)
  little_group_basis_t image(long q) const {
    little_group_basis_t B = basis[slot[q]];
    const long n = B.Np;
    if (B.trivial()) {
      B.irrep_dim = {1}; B.irrep_mult = {n}; B.irrep_kind = {lg_complex}; B.irrep_partner = {0}; B.col0 = {0};
      B.z_block_offset = {0, n*n};
      B.col_ptr.resize(n+1); B.row.resize(n); B.val.assign(n, ComplexType(1));
      std::iota(B.col_ptr.begin(), B.col_ptr.end(), 0L);
      std::iota(B.row.begin(), B.row.end(), 0L);
    }
    std::vector<long> inverse(n);
    for (long a = 0; a < n; ++a) inverse[perm(q,a)] = a;
    for (long e = 0; e < long(B.row.size()); ++e) {
      const long a = inverse[B.row[e]];
      B.row[e] = a;
      B.val[e] = phase(q,a) * (anti[q] ? std::conj(B.val[e]) : B.val[e]);
    }
    build_irrep_transform_plan(B, true);
    return B;
  }

  /// Leg of the matrix (q, iω) on the basis b = image(q)
  void set_leg(lr_w_leg& leg, little_group_basis_t const& b, long q, long iw) const {
    const long p = slot[q];
    ComplexType const* blocks = data->local().data() + offset[p] + iw*stride[p];
    leg.use_shared(b, blocks, reinterpret_cast<double const*>(blocks + n_complex[p]), anti[q]);
  }
};

/// One entry per matrix in the exact order of lr_dyson_W_in_place, including
/// the borrowed tail. One cache per lr_driver (a run_lr call with w_irrep_blocks, or one field phase); rows, bases and
/// plane are filled during the ΔW solves. frequency_W is filled before them: on field runs by
/// star_W_builder::pack, else by lr_scr_coulomb_t::build_W_full_operands (more ranks than q slots).
struct lr_w_irrep_cache {
  struct entry { lr_w_leg left, right; };
  std::vector<little_group_basis_t> bases;
  std::vector<entry> rows;
  /// Response stars: every leg is read from these blocks and the W operands carry the layout only (no pivot elements)
  std::shared_ptr<lr_w_parent_blocks const> parent;
  std::vector<long> representatives;
  std::vector<long> left_q;   ///< q+Q of every q (set by build); empty: Q = Γ, a matrix has the right leg only
  std::optional<wq_weighted_balance_t> schedule;

  // At more ranks than q slots of the Dyson, split each q into contiguous
  // frequency ranges. The FFT still uses its normal tiled layout. Only Dyson
  // and the block cache see these explicit, nonuniform rectangles.
  using matrices = memory::darray_t<nda::array<ComplexType,4>, mpi3::communicator>;
  std::optional<matrices> frequency_W;
  // Node planes: the node-shared arrays of the LR W solve on the nodes (lr_scr_coulomb_t::_solve_lr_dyson_W_on)
  std::optional<math::shm::shared_array<nda::array_view<ComplexType,4>>> omega_plane;  ///< (q position, ω, P, Q)
  std::optional<bool> node_planes_fit;  ///< memory decision of the node planes, taken once per cache
  /// q slots (ascending) whose frequency matrices each node owns, set by frequency_buffer; empty: owners over all ranks
  std::vector<std::vector<long>> node_q;
  /// ΔΠ / ΔW on (q slot, τ of this node, P, Q), node-shared; allocated with omega_plane on several nodes only
  std::optional<math::shm::shared_array<nda::array_view<ComplexType,4>>> tau_plane;

  /// The frequency rectangle {q, lo, hi} of `rank`: one contiguous ω range of one physical q.
  ///
  /// Called by frequency_buffer (and the unit tests). The number of owners of each q is chosen by cost (the
  /// round-robin upper bound on matrices per rank is kept, no range is empty); the owners of one q are then
  /// consecutive ranks, q-major. The q-dist buffer that feeds this layout (`ft_buffer_dist`) gives consecutive
  /// q to consecutive ranks, so with block rank placement the exchange between the two stays mostly inside a
  /// node; a round-robin owner map (q = rank mod nq) spreads it over a few node pairs.
  static std::array<long,3> frequency_slice(long nw, long ranks, long rank, std::vector<double> const& cost) {
    long nq = cost.size();
    utils::check(nq > 0 && ranks > nq && ranks <= nw*nq && rank >= 0 && rank < ranks, "Invalid LR W frequency layout");
    auto rows = [nw](long owners) { return (nw + owners - 1) / owners; };
    long cap = rows(ranks/nq), minimum = rows(cap);
    // 1. owners[q] = minimum, then each further rank splits the most expensive remaining rectangle
    //    max_q cost[q]·⌈nw/owners[q]⌉, ties to the lowest q.
    std::vector<long> owners(nq, minimum);
    for (long r = nq * minimum; r < ranks; ++r) {
      long best = -1;
      for (long j = 0; j < nq; ++j)
        if (owners[j] < nw && (best < 0 || cost[j]*rows(owners[j]) > cost[best]*rows(owners[best])))
          best = j;
      ++owners[best];
    }
    // 2. peak = max_q cost[q]·⌈nw/owners[q]⌉; keep the round-robin counts owners[q] = ⌊(ranks−1−q)/nq⌋ + 1
    //    unless step 1 lowers the peak.
    double old_peak = 0., peak = 0.;
    for (long j = 0; j < nq; ++j) {
      old_peak = std::max(old_peak, cost[j]*rows((ranks-1-j)/nq + 1));
      peak = std::max(peak, cost[j]*rows(owners[j]));
    }
    if (peak >= old_peak)
      for (long j = 0; j < nq; ++j) owners[j] = (ranks-1-j)/nq + 1;
    else if (rank == 0)
      app_log(2, "LR W frequency balance: estimated peak {:.2f} -> {:.2f}, at most {} matrices/rank", old_peak, peak, cap);
    // 3. q-major ranks: q owns ranks [Σ_{j<q} owners[j], Σ_{j≤q} owners[j]), part = rank − Σ_{j<q} owners[j].
    long q = 0, part = rank;
    while (part >= owners[q]) part -= owners[q++];
    auto [lo,hi] = itertools::chunk_range(0L,nw,owners[q],part);
    utils::check(hi > lo && hi-lo <= cap, "Invalid bounded W frequency range");
    return {q,lo,hi};
  }

  /// q slots of every node for the frequency layout: heaviest first to the least loaded node (cost[q]), at most
  /// ⌈nq/nodes⌉ per node; every list ascending. Deterministic, the same on every rank. Called by frequency_buffer.
  static std::vector<std::vector<long>> assign_q_to_nodes(std::vector<double> const& cost, long nodes) {
    const long nq = cost.size(), cap = (nq + nodes - 1) / nodes;
    std::vector<long> order(nq);
    std::iota(order.begin(), order.end(), 0L);
    std::stable_sort(order.begin(), order.end(), [&](long a, long b) { return cost[a] > cost[b]; });
    std::vector<std::vector<long>> q(nodes);
    std::vector<double> load(nodes, 0.);
    for (long i : order) {
      long best = -1;
      for (long b = 0; b < nodes; ++b)
        if (long(q[b].size()) < cap && (best < 0 || load[b] < load[best])) best = b;
      q[best].push_back(i);
      load[best] += cost[i];
    }
    for (auto& list : q) std::sort(list.begin(), list.end());
    return q;
  }

  /// View of the frequency layout on the node communicator: global shape (nw, |Q_b|, n, m) with the position of q in
  /// node_q[b] as q index, on the rectangle and the data of W. Called by the node-plane W solve, where all of the
  /// products and the lending stay inside a node.
  auto on_node(matrices const& W, utils::mpi_context_t<mpi3::communicator>& mpi) const {
    auto const& list = node_q.at(mpi.internode_comm.rank());
    auto [lo,q,p0,r0] = W.origin();
    auto [nw,nq,n,m] = W.global_shape();
    auto it = std::find(list.begin(), list.end(), q);
    utils::check(it != list.end(), "LR W node layout: q slot {} is not owned by this node", q);
    // the view type is mutable, its users only read through it
    nda::array_view<ComplexType,4> local(W.local_shape(), const_cast<ComplexType*>(W.local().data()));
    return memory::darray_view_t<nda::array<ComplexType,4>,mpi3::communicator>(
        std::addressof(static_cast<mpi3::communicator&>(mpi.node_comm)), {long(mpi.node_comm.size()),1,1,1},
        {nw,long(list.size()),n,m}, {lo,long(it - list.begin()),p0,r0}, W.block_size(), local);
  }

  /**
   * The (q, P, Q) matrices of the τ planes of all nodes -> the ω planes of all nodes (forward), or back.
   *
   * Node a holds (q slot, τ of a, n, n) in `tau`, node b holds (position of q in node_q[b], τ, n, n) in `omega`. The block
   * of one q for the τ of node a is contiguous in both, so for each position j one MPI_Alltoallv over
   * mpi.internode_comm, which holds one rank of every node, moves the blocks without packing: rank l of a node moves the
   * rows chunk_range(0, |T_a| n, ranks per node, l) of each block, in units of one row. Both planes are node-shared, and the
   * caller synchronizes them. Collective over mpi.comm.
   *
   * @param tau_ranges - [INPUT] τ range of every node, in the order of mpi.internode_comm
   */
  static void exchange_planes(utils::mpi_context_t<mpi3::communicator>& mpi, ComplexType* tau, ComplexType* omega,
                              std::vector<std::array<long,2>> const& tau_ranges,
                              std::vector<std::vector<long>> const& node_q, long nw, long n, bool forward) {
    auto& inter = mpi.internode_comm;
    const long nodes = inter.size(), me = inter.rank(), ranks = mpi.node_comm.size(), l = mpi.node_comm.rank();
    utils::check(long(tau_ranges.size()) == nodes && long(node_q.size()) == nodes, "exchange_planes: one entry per node");
    long positions = 0, slots = 0;
    for (auto const& list : node_q) {
      positions = std::max(positions, long(list.size()));
      for (long q : list) slots = std::max(slots, q + 1);
    }
    const long nt_me = tau_ranges[me][1] - tau_ranges[me][0];
    utils::check(std::max(slots * nt_me, positions * nw) * n <= INT_MAX && n <= INT_MAX,
                 "exchange_planes: row count exceeds the MPI int range");
    MPI_Datatype row;
    MPI_Type_contiguous(int(n), MPI_CXX_DOUBLE_COMPLEX, &row);
    MPI_Type_commit(&row);
    std::vector<int> tc(nodes), td(nodes), wc(nodes), wd(nodes);
    for (long j = 0; j < positions; ++j) {
      for (long b = 0; b < nodes; ++b) {
        tc[b] = td[b] = wc[b] = wd[b] = 0;
        // τ plane of this node: the block of q = node_q[b][j] for the τ of this node
        if (j < long(node_q[b].size())) {
          auto [r0, r1] = itertools::chunk_range(0L, nt_me * n, ranks, l);
          tc[b] = int(r1 - r0);
          td[b] = int(node_q[b][j] * nt_me * n + r0);
        }
        // ω plane of this node: the block of position j for the τ of node b
        if (j < long(node_q[me].size())) {
          auto [r0, r1] = itertools::chunk_range(0L, (tau_ranges[b][1] - tau_ranges[b][0]) * n, ranks, l);
          wc[b] = int(r1 - r0);
          wd[b] = int((j * nw + tau_ranges[b][0]) * n + r0);
        }
      }
      int err = forward
          ? MPI_Alltoallv(tau, tc.data(), td.data(), row, omega, wc.data(), wd.data(), row, inter.get())
          : MPI_Alltoallv(omega, wc.data(), wd.data(), row, tau, tc.data(), td.data(), row, inter.get());
      utils::check(err == MPI_SUCCESS, "exchange_planes: MPI_Alltoallv failed");
    }
    MPI_Type_free(&row);
  }

  // The frequency layout serves nq representatives when every rank can own a (q, frequency range) rectangle
  static bool frequency_layout(long ranks, long nw, long nq) { return ranks > nq && ranks <= nw*nq; }

  /// true: the W solve with this cache is expected to run on the node planes. Read by the memory estimates of lr_driver.
  bool planes_expected() const { return !node_q.empty() && node_planes_fit.value_or(true); }

  /**
   * The frequency rectangle {q, lo, hi} of `rank` and the q lists of the nodes (frequency_buffer).
   *
   * With ranks_per_node > 0 (equal, block-placed nodes; the caller solves on the node planes) and |Q_b| < ranks_per_node
   * <= nw |Q_b| on every node, node b owns the whole q of node_q[b] (assign_q_to_nodes) and its ranks split their
   * frequencies; else node_q is returned empty and all ranks split all q (frequency_slice).
   */
  static std::pair<std::array<long,3>, std::vector<std::vector<long>>> frequency_ownership(
      long nw, std::vector<double> const& cost, long ranks, long rank, long ranks_per_node) {
    std::vector<std::vector<long>> nodes;
    if (ranks_per_node > 0) {
      nodes = assign_q_to_nodes(cost, ranks / ranks_per_node);
      for (auto const& list : nodes)
        if (not frequency_layout(ranks_per_node, nw, list.size())) {
          nodes.clear();
          break;
        }
    }
    // 1. All ranks split all q
    if (nodes.empty()) return {frequency_slice(nw, ranks, rank, cost), nodes};
    // 2. The ranks of a node split the q of the node
    auto const& list = nodes[rank / ranks_per_node];
    std::vector<double> node_cost(list.size());
    for (long j = 0; j < long(list.size()); ++j) node_cost[j] = cost[list[j]];
    auto slice = frequency_slice(nw, ranks_per_node, rank % ranks_per_node, node_cost);
    slice[0] = list[slice[0]];
    return {slice, nodes};
  }

  // Empty W_full(iω) of shape (nw, nq, n, m) on the frequency layout of the representatives reps, on mpi.comm.
  // reps_pQ: q+Q of each representative, empty at Γ. With it a matrix has two legs and costs the mean of the two.
  // whole_q_per_node: true if the W solve of this buffer runs on the node planes; then whole q go to the nodes where
  // that is possible (frequency_ownership, sets node_q), otherwise all ranks split all q.
  // layout_only: the matrices hold no element (the legs are the shared blocks of `parent`).
  matrices frequency_buffer(utils::mpi_context_t<mpi3::communicator>& mpi, std::array<long,4> const& shape, auto& thc,
                            std::vector<long> const& reps, std::vector<long> const& reps_pQ = {},
                            bool whole_q_per_node = false, bool layout_only = false) {
    auto* comm = std::addressof(mpi.comm);
    auto [nw,nq,n,m] = shape;
    utils::check(nq == long(reps.size()), "LR W frequency layout: mismatched representatives");
    auto parent_ops = mf::parent_symmetry_ops(*comm, *thc.MF());
    auto qpts = qpts_to_crystal(*thc.MF(),thc.MF()->Qpts());
    std::vector<double> cost(nq);
    auto leg_cost = [&](long q) {
      auto x = qpts(q,nda::range::all);
      // |H_x| and whether an operation maps x to -x (an antiunitary element of the magnetic little group, as in make_little_group_rep)
      long order = 0;
      bool has_anti = false;
      for (auto const& op : parent_ops) {
        bool fixed = true, flipped = true;
        for (int a = 0; a < 3; ++a) {
          double y = op.R(0,a)*x(0) + op.R(1,a)*x(1) + op.R(2,a)*x(2);
          if (std::abs(y - x(a) - std::round(y - x(a))) > 1e-6) fixed = false;
          if (std::abs(y + x(a) - std::round(y + x(a))) > 1e-6) flipped = false;
        }
        if (fixed) ++order;
        if (flipped) has_anti = true;
      }
      utils::check(order > 0, "LR W frequency layout: missing identity");
      // Empirically optimal on GaP 8^3: keeps 0 dense matrices lent and lowest peak/memory. |H_x| = 1 with an antiunitary element is a
      // real-block leg: its products are real GEMMs on the rows viewed as doubles, half the flops of a complex product (measured 3.24 s
      // against 6.33 s of a dense matrix in the first call).
      return order == 1 ? (has_anti ? 0.5 : 1.0) : (order == 2 ? 0.45 : 0.30);
    };
    for (long j = 0; j < nq; ++j)
      cost[j] = reps_pQ.empty() ? leg_cost(reps[j]) : 0.5*(leg_cost(reps[j]) + leg_cost(reps_pQ[j]));
    auto [slice, nodes] = frequency_ownership(nw, cost, comm->size(), comm->rank(),
                                              whole_q_per_node ? mpi.ranks_per_node : 0);
    node_q = std::move(nodes);
    auto [q,lo,hi] = slice;
    if (not node_q.empty())
      app_log(2, "LR W frequency layout: whole q per node, {} q on {} nodes, at most {} per node", nq, node_q.size(),
              (nq + long(node_q.size()) - 1) / long(node_q.size()));
    return matrices(comm, {long(comm->size()),1,1,1}, shape, {hi-lo,1,layout_only ? 0 : n,layout_only ? 0 : m},
                    {lo,q,0,0}, {1,1,n,m});
  }

  auto basis_lookup(auto& thc, auto& comm) {
    auto ops = parent ? std::vector<utils::symm_op>{} : mf::parent_symmetry_ops(comm, *thc.MF());
    pivot_symmetry_t ps;
    if (not parent) ps = lr_w_pivot_symmetry(thc, ops);
    auto qpts = qpts_to_crystal(*thc.MF(),thc.MF()->Qpts());
    // The second lookup must preserve the basis pointers in existing rows.
    if (bases.empty()) bases.resize(qpts.extent(0));
    utils::check(long(bases.size()) == qpts.extent(0), "LR W basis count changed");
    return [this,ps=std::move(ps),ops=std::move(ops),qpts=std::move(qpts)](long q) -> little_group_basis_t const& {
      if (bases[q].Np == 0) bases[q] = parent ? parent->image(q) : make_little_group_basis(ps,ops,qpts(q,nda::range::all));
      return bases[q];
    };
  }

  // Lending of the (iω, q) matrices of ranks that the first call found slow (see lend_checked). A matrix is named by its id, the
  // q-major position q*nw + iω of the global list of matrices, not by the physical q label.
  long kept = -1;                         ///< matrices of this rank solved by itself (rows[0..kept-1]); -1 until lend_checked has run

  /// One lent matrix: the donor keeps its ΔΠ row `id - (id of its first row)` and gets the result back from the receiver
  struct loan { long donor, receiver, id; };
  std::vector<loan> loans;                ///< every lent matrix of all ranks, identical on every rank, in the order the legs were sent
  std::vector<long> guest_loan;           ///< index in `loans` of each guest of this rank, matching rows[kept + i]

  /// Time in seconds that this rank needed for its matrices in the first product (set by lr_dyson_W_in_place): the load that
  /// lend_checked balances.
  double sample = 0;
  long max_node_bytes = 8L << 30;         ///< per node: lent legs and, separately, guest ΔΠ buffers
  double internode_margin = 0.3;          ///< s: another node receives a matrix only if its lightest rank is this much lighter than the lightest rank of the donor's node
  double predicted_ratio = 1;             ///< max/mean over the ranks of the load predicted after lending
  bool imbalance_reported = false;        ///< true once lr_dyson_W_in_place has logged a measured max/mean above the prediction

  template<typename matrices_t>
  void share_blocks(auto& thc, matrices_t const& W, matrices_t const* W_left, bool in_node_planes,
                    std::vector<long> const& slot_of = {}) {
    if (kept>=0) return;
    lend_checked(W,basis_lookup(thc,*W.communicator()),in_node_planes,{},slot_of,W_left);
  }

  /// Chooses, from the measured time `sample` of every rank, which matrices (the last rows of the heaviest ranks) other ranks solve,
  /// and sends the legs of those matrices to their guest ranks. Collective; called once, after the first product of the W legs.
  ///
  /// The heaviest donor gives one matrix to the lightest rank of its own node; another node receives it only if its lightest
  /// rank is lighter by `internode_margin`. A node receives at most `max_node_bytes` of legs and of guest ΔΠ buffers.
  /// The assignment is computed from the allgathered samples, so every rank finds the same loans.
  /// `W` and `W_left`: the operands W(q) and W(q+Q) of the matrices of this rank (W_left is null at Γ and read only for dense
  /// left legs). A lent matrix takes every leg it has: the projected blocks of a leg, or else its dense W.
  /// `in_node_planes`: the ΔΠ rows are in the ω plane of the node (guests read and write them in place), otherwise
  /// `solve_lent` sends them to the guest ranks. `node_of`: node id of every rank, empty to take it from the shared-memory split of the communicator.
  /// `slot_of`: the q slot of each q index of W (node_q of the node for a view of on_node), empty: the index is the slot.
  template<typename matrices_t>
  void lend_checked(matrices_t const& W, auto&& basis, bool in_node_planes, std::vector<long> node_of = {},
                    std::vector<long> const& slot_of = {}, matrices_t const* W_left = nullptr) {
    // q label of the q index j of W
    auto physical = [&](long j) {
      const long slot = slot_of.empty() ? j : slot_of[j];
      return representatives.empty() ? slot : representatives[slot];
    };
    auto& comm=*W.communicator();
    const long ranks=comm.size(), me=comm.rank(), nw=W.global_shape()[0];
    const long id=W.origin()[1]*nw+W.origin()[0];
    utils::check(!rows.empty() && long(rows.size())==W.local_shape()[0], "LR W owner extent changed");
    // The legs of a matrix: s = 0 is W(q), s = 1 is W(q+Q) (Q != Γ)
    const long nlegs = left_q.empty() ? 1 : 2;
    auto leg_of = [](entry& e, long s) -> lr_w_leg& { return s == 0 ? e.right : e.left; };
    auto leg_q = [&](long s, long q) { return s == 0 ? q : left_q[q]; };
    const long dense_mat_bytes = W.global_shape()[2] * W.global_shape()[3] * long(sizeof(ComplexType));
    // bit s: every matrix of this rank has a projected leg s (else the dense W of that leg is lent); and the bytes of the
    // legs of one matrix (all matrices of a rank belong to one q)
    long projected = 0, leg_bytes = 0;
    for (long s = 0; s < nlegs; ++s) {
      auto const& leg0 = leg_of(rows.front(), s);
      if (std::all_of(rows.begin(),rows.end(),[&](entry& e){ return leg_of(e, s).basis!=nullptr; })) {
        projected |= 1L << s;
        leg_bytes += long(sizeof(ComplexType)*leg0.blocks.size() + sizeof(double)*leg0.real_blocks.size());
      } else leg_bytes += dense_mat_bytes;
    }
    long info[4]={id,long(rows.size()),projected,leg_bytes};
    std::vector<std::array<long,4>> all(ranks);
    MPI_Allgather(info,4,MPI_LONG,all.data(),4,MPI_LONG,comm.get());
    if (node_of.empty()) {
      // node id of a rank = the lowest rank of its node
      MPI_Comm node_comm;
      MPI_Comm_split_type(comm.get(),MPI_COMM_TYPE_SHARED,int(me),MPI_INFO_NULL,&node_comm);
      long first = me;
      MPI_Allreduce(MPI_IN_PLACE,&first,1,MPI_LONG,MPI_MIN,node_comm);
      MPI_Comm_free(&node_comm);
      node_of.resize(ranks);
      MPI_Allgather(&first,1,MPI_LONG,node_of.data(),1,MPI_LONG,comm.get());
    }
    utils::check(long(node_of.size())==ranks,"LR W lending: node id of every rank needed");
    // One observation per rank. The loans chosen from it hold for every later solve with this cache.
    std::vector<double> load(ranks);
    MPI_Allgather(&sample,1,MPI_DOUBLE,load.data(),1,MPI_DOUBLE,comm.get());
    const auto initial = load;
    const double before=*std::max_element(load.begin(),load.end()), mean=std::accumulate(load.begin(),load.end(),0.)/ranks;
    kept=long(rows.size());
    std::vector<loan> moves;
    // Every rank runs the same deterministic loop over the allgathered (all, load): the heaviest eligible donor gives
    // its last matrix to a receiver chosen as described above. A rank is never both donor and receiver, so
    // rows[0..kept-1] remain strictly original and rows[kept..] strictly guests.
    std::map<long,long> leg_node_bytes, dP_node_bytes;   // received per node while choosing
    std::vector<long> rem(ranks);
    for (long r = 0; r < ranks; ++r) rem[r] = all[r][1];
    std::vector<bool> donated(ranks, false), received(ranks, false);
    while (true) {
      long r_max = -1;
      for (long r = 0; r < ranks; ++r) {
        if (received[r] || rem[r] <= 1 || initial[r] <= 0) continue;
        if (r_max < 0 || load[r] > load[r_max]) r_max = r;
      }
      if (r_max < 0) break;
      const double unit = initial[r_max] / all[r_max][1];
      // lightest eligible rank of the donor's node (near) and of all nodes (far)
      long near = -1, far = -1;
      for (long p = 0; p < ranks; ++p) {
        if (p == r_max || donated[p]) continue;
        if (leg_node_bytes[node_of[p]] + all[r_max][3] > max_node_bytes ||
            (!in_node_planes && dP_node_bytes[node_of[p]] + dense_mat_bytes > max_node_bytes)) continue;
        if (far < 0 || load[p] < load[far]) far = p;
        if (node_of[p] == node_of[r_max] && (near < 0 || load[p] < load[near])) near = p;
      }
      // Another node only if it is clearly less loaded
      const long peer = (near >= 0 && load[near] <= load[far] + internode_margin) ? near : far;
      if (peer < 0) break;
      const double new_peak = std::max(load[r_max] - unit, load[peer] + unit);
      if (new_peak >= load[r_max] - 1e-3) break;
      const long slot = all[r_max][0] + (rem[r_max] - 1);
      moves.push_back({r_max, peer, slot});
      load[r_max] -= unit;
      load[peer] += unit;
      --rem[r_max];
      donated[r_max] = true;
      received[peer] = true;
      leg_node_bytes[node_of[peer]] += all[r_max][3];
      dP_node_bytes[node_of[peer]] += dense_mat_bytes;
    }

    // A degenerate irrep can have more than one valid column gauge. Check every array used by lr_w_leg::apply before
    // trusting another rank's coefficients. Finish the exchange even after finding a mismatch. A donor with a mismatch
    // with any of its receivers keeps all its matrices; the other donors lend as planned.
    std::vector<int> bad_donor(ranks,0);
    std::vector<bool> checked(ranks);
    for (auto [r,peer,slot]:moves) {
      // with the parent blocks every rank builds the basis from the same broadcast data
      if (!all[r][2] || parent) continue;
      if (me!=r && me!=peer) continue;
      long other=me==r ? peer : r;
      if (checked[other]) continue;  // Each donor has exactly one q.
      checked[other]=true;
      auto verify=[&]<typename T>(std::vector<T> const& v) {
        if (me==r) {
          utils::check(v.size()<=INT_MAX/sizeof(T),"LR W basis exceeds MPI count");
          MPI_Send(v.data(),int(v.size()*sizeof(T)),MPI_BYTE,peer,0,comm.get());
        } else {
          MPI_Status status;
          MPI_Probe(r,0,comm.get(),&status);
          int bytes;
          MPI_Get_count(&status,MPI_BYTE,&bytes);
          utils::check(bytes>=0 && bytes%sizeof(T)==0,"Invalid LR W basis extent");
          std::vector<T> incoming(bytes/sizeof(T));
          MPI_Recv(incoming.data(),bytes,MPI_BYTE,r,0,comm.get(),MPI_STATUS_IGNORE);
          if (incoming!=v) bad_donor[r]=1;
        }
      };
      for (long s = 0; s < nlegs; ++s) {
        if (!(all[r][2] >> s & 1)) continue;
        auto const& b = me==r ? *leg_of(rows.front(), s).basis : basis(leg_q(s, physical(slot/nw)));
        verify(b.col_ptr);
        verify(b.row);
        verify(b.val);
        verify(b.irrep_dim);
        verify(b.irrep_mult);
        verify(b.col0);
        verify(b.z_block_offset);
        verify(b.irrep_kind);
      }
    }
    MPI_Allreduce(MPI_IN_PLACE,bad_donor.data(),int(ranks),MPI_INT,MPI_MAX,comm.get());
    for (long r = 0; r < ranks; ++r)
      if (bad_donor[r]) app_log(2,"LR W basis mismatch: rank {} (q {}) keeps its matrices", r, physical(all[r][0]/nw));
    std::erase_if(moves,[&](loan const& l){ return bad_donor[l.donor]; });
    // what the receivers get, and the loads after lending, from the loans that remain
    leg_node_bytes.clear();
    dP_node_bytes.clear();
    long internode = 0;
    load = initial;
    for (auto const& l : moves) {
      leg_node_bytes[node_of[l.receiver]] += all[l.donor][3];
      dP_node_bytes[node_of[l.receiver]] += dense_mat_bytes;
      internode += node_of[l.receiver] != node_of[l.donor];
      load[l.donor] -= initial[l.donor] / all[l.donor][1];
      load[l.receiver] += initial[l.donor] / all[l.donor][1];
    }
    predicted_ratio = *std::max_element(load.begin(),load.end())/mean;
    long n_projected = 0, n_dense = 0;
    loans = std::move(moves);
    for (long k = 0; k < long(loans.size()); ++k) {
      auto [r,peer,slot] = loans[k];
      if (me != r && me != peer) {
        for (long s = 0; s < nlegs; ++s) (all[r][2] >> s & 1 ? n_projected : n_dense) += 1;
        continue;
      }
      entry* guest = me == peer ? &rows.emplace_back() : nullptr;
      for (long s = 0; s < nlegs; ++s) {
        if (!(all[r][2] >> s & 1)) {
          // dense leg: the W matrix of the last kept row of the donor
          ++n_dense;
          const long n2 = W.global_shape()[2] * W.global_shape()[3];
          utils::check(n2 <= INT_MAX, "LR W dense matrix exceeds MPI count");
          if (guest) {
            auto& dense = leg_of(*guest, s).dense_W;
            dense.resize(W.global_shape()[2], W.global_shape()[3]);
            MPI_Recv(dense.data(), int(n2), MPI_CXX_DOUBLE_COMPLEX, r, 1, comm.get(), MPI_STATUS_IGNORE);
          } else {
            auto mat = (s == 0 ? W : *W_left).local()(kept - 1, 0, nda::ellipsis{});
            MPI_Send(mat.data(), int(n2), MPI_CXX_DOUBLE_COMPLEX, peer, 1, comm.get());
          }
          continue;
        }
        ++n_projected;
        if (parent) {
          if (guest) {
            const long q=leg_q(s, physical(slot/nw));
            parent->set_leg(leg_of(*guest, s),basis(q),q,slot%nw);
          }
          continue;
        }
        auto& leg = leg_of(guest ? *guest : rows.back(), s);
        if (guest) {
          leg.basis=&basis(leg_q(s, physical(slot/nw)));
          leg.allocate_blocks(*leg.basis);
        }
        utils::check(leg.blocks.size()<=INT_MAX && leg.real_blocks.size()<=INT_MAX,"LR W projected block exceeds MPI count");
        if (guest) {
          MPI_Recv(leg.blocks.data(),int(leg.blocks.size()),MPI_CXX_DOUBLE_COMPLEX,r,0,comm.get(),MPI_STATUS_IGNORE);
          MPI_Recv(leg.real_blocks.data(),int(leg.real_blocks.size()),MPI_DOUBLE,r,2,comm.get(),MPI_STATUS_IGNORE);
        } else {
          MPI_Send(leg.blocks.data(),int(leg.blocks.size()),MPI_CXX_DOUBLE_COMPLEX,peer,0,comm.get());
          MPI_Send(leg.real_blocks.data(),int(leg.real_blocks.size()),MPI_DOUBLE,peer,2,comm.get());
        }
      }
      if (guest) guest_loan.push_back(k);
      else {
        rows.pop_back();
        --kept;
      }
    }
    auto gib = [](auto bytes) { return double(bytes)/(1L<<30); };
    long legs_total = 0, dP_total = 0, legs_node_max = 0, dP_node_max = 0;
    for (auto const& [node,bytes] : leg_node_bytes) { legs_total += bytes; legs_node_max = std::max(legs_node_max,bytes); }
    for (auto const& [node,bytes] : dP_node_bytes) { dP_total += bytes; dP_node_max = std::max(dP_node_max,bytes); }
    const std::string legs = parent ? std::string("no legs sent")
        : fmt::format("legs {:.2f} GiB (at most {:.2f} per node)", gib(legs_total), gib(legs_node_max));
    app_log(2,"LR W lending: {} matrices lent ({} projected + {} dense legs), {} of them to another node; {}, "
              "guest ΔΠ {:.2f} GiB per call ({}, at most {:.2f} per node); max/mean over the ranks measured {:.3f} -> predicted {:.3f}",
            loans.size(), n_projected, n_dense, internode, legs, gib(dP_total),
            in_node_planes ? "in the shared plane, no transfer" : "sent and returned every call", gib(dP_node_max),
            before/mean, predicted_ratio);
  }

  /// Solves the matrices of this rank and of the loans: `own(iw)` for each kept row iw (the lent rows of a donor are not visited),
  /// `solve_guest(i, matrix)` for each guest i with its ΔΠ matrix (NP x NQ) updated in place.
  /// With `shared` (the ΔΠ matrices of the whole node, ordered by id) guests work in place there. Otherwise `DP` is the first of the ΔΠ rows
  /// of this rank (contiguous, NP x NQ each, the first row has id `id_first`): the rows of lent matrices are sent to the guest rank before
  /// the kept products, and the guest results come back into the same rows. The sends and receives are nonblocking and complete
  /// in the waits, so they proceed during the kept products only as far as the MPI library progresses them there.
  /// Called by lr_dyson_W_in_place for every product after share_blocks.
  template<typename Own, typename Guest>
  void solve_lent(mpi3::communicator& comm, ComplexType* DP, long id_first, ComplexType* shared, long NP, long NQ, Own&& own, Guest&& solve_guest) {
    const long me = comm.rank(), n2 = NP*NQ;
    // The messages of one (donor, receiver) pair have the same tag and match in loan order (MPI does not overtake messages of one
    // pair and tag): the receiver posts its receives and sends its results in guest order, the donor its sends and receives in loan order.
    constexpr int tag = 11;
    nda::array<ComplexType,2> buffer;   // guest ΔΠ matrices, guest order
    std::vector<MPI_Request> sends, receives;
    // 1. Guests receive their matrices, donors send theirs
    if (!shared) {
      utils::check(n2 <= INT_MAX,"LR W lending: matrix exceeds the MPI count");
      buffer.resize(guest_loan.size(),n2);
      for (long i = 0; i < long(guest_loan.size()); ++i)
        MPI_Irecv(buffer.data()+i*n2,int(n2),MPI_CXX_DOUBLE_COMPLEX,int(loans[guest_loan[i]].donor),tag,comm.get(),&receives.emplace_back());
      for (auto const& l : loans)
        if (l.donor == me)
          MPI_Isend(DP+(l.id-id_first)*n2,int(n2),MPI_CXX_DOUBLE_COMPLEX,int(l.receiver),tag,comm.get(),&sends.emplace_back());
    }
    // 2. Kept rows
    for (long iw = 0; iw < kept; ++iw) own(iw);
    // 3. Guests, each returned as soon as it is solved
    MPI_Waitall(int(receives.size()),receives.data(),MPI_STATUSES_IGNORE);
    std::vector<MPI_Request> returns;
    for (long i = 0; i < long(guest_loan.size()); ++i) {
      auto const& l = loans[guest_loan[i]];
      ComplexType* data = shared ? shared+l.id*n2 : buffer.data()+i*n2;
      solve_guest(i, nda::array_view<ComplexType,2>({NP,NQ},data));
      if (!shared)
        MPI_Isend(data,int(n2),MPI_CXX_DOUBLE_COMPLEX,int(l.donor),tag,comm.get(),&returns.emplace_back());
    }
    // 4. Donors take their results back into the rows they sent
    if (!shared) {
      MPI_Waitall(int(sends.size()),sends.data(),MPI_STATUSES_IGNORE);
      receives.clear();
      for (auto const& l : loans)
        if (l.donor == me)
          MPI_Irecv(DP+(l.id-id_first)*n2,int(n2),MPI_CXX_DOUBLE_COMPLEX,int(l.receiver),tag,comm.get(),&receives.emplace_back());
      MPI_Waitall(int(receives.size()),receives.data(),MPI_STATUSES_IGNORE);
      MPI_Waitall(int(returns.size()),returns.data(),MPI_STATUSES_IGNORE);
    }
  }

  void build(auto& thc, auto const& W, auto const* Wp, auto& Wb, auto& Wpb,
             std::vector<long> const& reps, auto const& kpq, bool on_stars) {
    representatives = reps;
    if (Wp) left_q.assign(kpq.begin(), kpq.end());
    auto& comm = *W.communicator();
    auto basis=basis_lookup(thc,comm);
    long n=thc.Np();
    std::vector<ComplexType> tmp;
    nda::array<ComplexType,2> projected(n,n);
    double worst = 0;
    long rejected = 0;
    auto setup = [&](lr_w_leg& leg, long q, auto const& Wq, long uses) {
      double error = leg.setup(basis(q), Wq, tmp, projected);
      worst = std::max(worst,error);
      if (error > 1e-7) rejected += uses;
    };
    // legs of the matrix (q, iω): from the shared blocks of the parent, else from the W matrices of the operands
    auto append = [&](long q, long iw, auto const& right, auto const& left) {
      auto& row = rows.emplace_back();
      if (parent) {
        parent->set_leg(row.right, basis(q), q, iw);
        if (Wp) parent->set_leg(row.left, basis(kpq(q)), kpq(q), iw);
        return;
      }
      setup(row.right, q, right, Wp ? 1 : 2);
      if (Wp) setup(row.left, kpq(q), left, 1);
    };
    auto physical = [&](long j) { return reps.empty() ? j : reps[j]; };
    // Only an owner constructs its local bases. The schedule needs just one
    // scalar cost per compact row, shared by all frequencies of that row.
    long first = W.origin()[1];
    if (frequency_W) {
      for (long w = 0; w < W.local_shape()[0]; ++w) {
        auto matrix = W.local()(w,0,nda::ellipsis{});
        append(physical(first), W.origin()[0]+w, matrix, (Wp ? *Wp : W).local()(w,0,nda::ellipsis{}));
      }
    } else {
      std::vector<double> cost(W.global_shape()[1]);
      auto leg_cost = [&](long q) {
        // On response stars the transform cost offsets smaller GEMMs. Keep equal work per representative.
        if (on_stars) return 1.0;
        auto const& b = basis(q);
        if (b.trivial()) return 1.0;
        // Block products: dim*mult^2/n^2 of the dense flops, halved for a real block (a real GEMM on the rows viewed as doubles)
        double ratio = 0;
        for (long i = 0; i < b.n_irrep(); ++i)
          ratio += (b.irrep_kind[i] == lg_real ? 0.5 : 1.0)*double(b.irrep_dim[i])*b.irrep_mult[i]*b.irrep_mult[i]/(n*n);
        // Charge basis transforms a quarter of the ideal savings in the two products.
        return 0.25 + 0.75*ratio;
      };
      for (long j = first; j < first + W.local_shape()[1]; ++j) {
        long q = physical(j);
        cost[j] = leg_cost(q);
        if (Wp) cost[j] = 0.5*(cost[j]+leg_cost(kpq(q)));
      }
      MPI_Allreduce(MPI_IN_PLACE,cost.data(),cost.size(),MPI_DOUBLE,MPI_SUM,comm.get());
      auto& plan = schedule.emplace(W,cost);
      if (parent) {  // no W rows to send: only their count is read
        Wb.resize(std::array<long,3>{long(plan.borrowed().size()),0,0});
        if (Wp) Wpb.resize(std::array<long,3>{long(plan.borrowed().size()),0,0});
      } else {
        plan.lend(W.local(), Wb);
        if (Wp) plan.lend(Wp->local(), Wpb);
      }
      for (long id : plan.own()) {
        long w = plan.w_of(id), j = plan.local_q(id);
        append(physical(plan.item(id).q),W.origin()[0]+w,W.local()(w,j,nda::ellipsis{}),(Wp ? *Wp : W).local()(w,j,nda::ellipsis{}));
      }
      for (long row = 0; row < long(plan.borrowed().size()); ++row) {
        const long id = plan.borrowed()[row], q = physical(plan.item(id).q);
        append(q,plan.w_of(id),Wb(row,nda::ellipsis{}),(Wp ? Wpb : Wb)(row,nda::ellipsis{}));
      }
      app_log(2, "LR W block balance: estimated max/mean {:.3f}, max borrowed {}, {} costs",
              plan.load_max()/plan.load_mean(), plan.n_borrowed_max(), on_stars ? "uniform" : "irrep");
    }
    long counts[4] = {0,2*long(rows.size()),0,rejected};
    for (auto const& r : rows) {
      counts[0] += (r.right.basis != nullptr) + ((Wp ? r.left : r.right).basis != nullptr);
      counts[2] += sizeof(ComplexType)*(r.left.blocks.size() + r.right.blocks.size()) + sizeof(double)*(r.left.real_blocks.size() + r.right.real_blocks.size());
    }
    MPI_Allreduce(MPI_IN_PLACE,counts,4,MPI_LONG,MPI_SUM,comm.get());
    MPI_Allreduce(MPI_IN_PLACE,&worst,1,MPI_DOUBLE,MPI_MAX,comm.get());
    app_log(2, "LR W maximum projection defect {:.3e}, {} legs above 1e-7 use dense W",worst,counts[3]);
    app_log(2, "LR W blocks: {} of {} product legs, {}", counts[0], counts[1],
            parent ? std::string("read from the parent blocks") : fmt::format("{:.3f} GB total cached blocks", counts[2]*1e-9));
  }
};
} // namespace methods::solvers
#endif
