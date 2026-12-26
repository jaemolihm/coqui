// Definitions of the members of lr_w_parent_blocks and lr_w_irrep_cache that depend on no template argument (lr_w_irrep.hpp).
#include <algorithm>
#include <climits>
#include <map>
#include <numeric>

#include "methods/scr_coulomb/lr_w_irrep.hpp"
#include "utilities/lr_utils.hpp"

namespace methods::solvers {

little_group_basis_t lr_w_parent_blocks::image(long q) const {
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

void lr_w_parent_blocks::set_leg(lr_w_leg& leg, little_group_basis_t const& b, long q, long iw) const {
  const long p = slot[q];
  ComplexType const* blocks = data->local().data() + offset[p] + iw*stride[p];
  leg.use_shared(b, blocks, reinterpret_cast<double const*>(blocks + n_complex[p]), anti[q]);
}

std::array<long,3> lr_w_irrep_cache::frequency_slice(long nw, long ranks, long rank, std::vector<double> const& cost) {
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

std::vector<std::vector<long>> lr_w_irrep_cache::assign_q_to_nodes(std::vector<double> const& cost, long nodes) {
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

memory::darray_view_t<nda::array<ComplexType,4>,mpi3::communicator>
lr_w_irrep_cache::on_node(matrices const& W, utils::mpi_context_t<mpi3::communicator>& mpi) const {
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

void lr_w_irrep_cache::exchange_planes(utils::mpi_context_t<mpi3::communicator>& mpi, ComplexType* tau, ComplexType* omega,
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

std::pair<std::array<long,3>, std::vector<std::vector<long>>> lr_w_irrep_cache::frequency_ownership(
    long nw, std::vector<double> const& cost, long ranks, long rank, long ranks_per_node) {
  auto nodes = whole_q_per_node(nw, cost, ranks, ranks_per_node);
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

std::vector<std::vector<long>> lr_w_irrep_cache::whole_q_per_node(long nw, std::vector<double> const& cost, long ranks,
                                                                  long ranks_per_node) {
  if (ranks_per_node <= 0) return {};
  auto nodes = assign_q_to_nodes(cost, ranks / ranks_per_node);
  for (auto const& list : nodes)
    if (not frequency_layout(ranks_per_node, nw, list.size())) return {};
  return nodes;
}

bool lr_w_irrep_cache::tau_pools_in_node(long ranks, long nt, long n, long ranks_per_node) {
  if (ranks_per_node <= 0) return false;
  const long pools = std::get<0>(utils::lr_W_q_local_dist(ranks, nt, n, ranks_per_node))[0];
  return ranks_per_node % (ranks / pools) == 0;
}

std::vector<lr_w_irrep_cache::loan> lr_w_irrep_cache::select_loans(
    std::vector<std::array<long,4>> const& all, std::vector<double> load, std::vector<long> const& node_of, bool in_node_planes,
    long dense_mat_bytes, long max_node_bytes, double internode_margin) {
  const long ranks = all.size();
  const auto initial = load;
  std::vector<loan> moves;
  // The heaviest eligible donor gives its last matrix to a receiver. A rank is never both donor and receiver, so
  // rows[0..kept-1] of a rank remain strictly original and rows[kept..] strictly guests.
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
  return moves;
}

} // namespace methods::solvers
