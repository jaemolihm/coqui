#ifndef COQUI_LR_W_IRREP_HPP
#define COQUI_LR_W_IRREP_HPP

#include <climits>
#include "numerics/shared_array/nda.hpp"
#include "methods/ERI/lr_w_leg.hpp"
#include "mean_field/symmetry/unfold_bz.h"
#include "methods/scr_coulomb/wq_weighted_balance.hpp"

namespace methods::solvers {

/// One entry per matrix in the exact order of lr_dyson_W_in_place, including
/// the borrowed tail. The field driver can share this read-only W data across phases.
struct lr_w_irrep_cache {
  struct entry { lr_w_leg left, right; };
  std::vector<little_group_basis_t> bases;
  std::vector<entry> rows;
  std::vector<long> representatives;
  std::optional<wq_weighted_balance_t> schedule;

  // At more ranks than field representatives, split each q into contiguous
  // frequency ranges. The FFT still uses its normal tiled layout. Only Dyson
  // and the block cache see these explicit, nonuniform rectangles.
  using matrices = memory::darray_t<nda::array<ComplexType,4>, mpi3::communicator>;
  std::optional<matrices> frequency_W;
  std::optional<math::shm::shared_array<nda::array_view<ComplexType,4>>> plane;
  std::optional<bool> shared_plane_fits;  ///< memory decision of the shared W arena, taken once per cache (lr_scr_coulomb_t::_solve_lr_dyson_W_on)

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

  // The frequency layout serves nq representatives when every rank can own a (q, frequency range) rectangle
  static bool frequency_layout(long ranks, long nw, long nq) { return ranks > nq && ranks <= nw*nq; }

  // Empty W_full(iω) of shape (nw, nq, n, m) on the frequency layout of the representatives reps, on comm
  static matrices frequency_buffer(mpi3::communicator* comm, std::array<long,4> const& shape, auto& thc,
                                   std::vector<long> const& reps) {
    auto [nw,nq,n,m] = shape;
    utils::check(nq == long(reps.size()), "LR W frequency layout: mismatched representatives");
    auto parent = mf::parent_symmetry_ops(*comm, *thc.MF());
    auto qpts = qpts_to_crystal(*thc.MF(),thc.MF()->Qpts());
    std::vector<double> cost(nq);
    for (long j = 0; j < nq; ++j) {
      auto x = qpts(reps[j],nda::range::all);
      // |H_x| and whether an operation maps x to -x (an antiunitary element of the magnetic little group, as in make_little_group_rep)
      long order = 0;
      bool has_anti = false;
      for (auto const& op : parent) {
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
      cost[j] = order == 1 ? (has_anti ? 0.5 : 1.0) : (order == 2 ? 0.45 : 0.30);
    }
    auto [q,lo,hi] = frequency_slice(nw,comm->size(),comm->rank(),cost);
    return matrices(comm, {long(comm->size()),1,1,1}, shape, {hi-lo,1,n,m},
                    {lo,q,0,0}, {1,1,n,m});
  }

  auto basis_lookup(auto& thc, auto& comm) {
    auto parent = mf::parent_symmetry_ops(comm, *thc.MF());
    long n = thc.Np();
    pivot_symmetry_t ps;
    ps.pivots = nda::array<long,1>(thc.ri());
    ps.mesh = nda::array<long,1>(thc.rho_g().mesh());
    std::vector<std::pair<long,long>> sorted(n);
    for (long p = 0; p < n; ++p) sorted[p] = {ps.pivots(p),p};
    std::sort(sorted.begin(),sorted.end());
    ps.op_perm = nda::array<long,2>(parent.size(),n);
    for (long g = 0; g < long(parent.size()); ++g) {
      utils::check(std::abs(parent[g].ft(0)) + std::abs(parent[g].ft(1)) + std::abs(parent[g].ft(2)) < 1e-9, "LR W blocks require symmorphic operations");
      ps.op_perm(g,nda::range::all) = methods::detail::pivot_images_closed(parent[g],ps.pivots,ps.mesh,sorted);
    }
    auto qpts = qpts_to_crystal(*thc.MF(),thc.MF()->Qpts());
    // The second lookup must preserve the basis pointers in existing rows.
    if (bases.empty()) bases.resize(qpts.extent(0));
    utils::check(long(bases.size()) == qpts.extent(0), "LR W basis count changed");
    return [this,ps=std::move(ps),parent=std::move(parent),qpts=std::move(qpts)](long q) -> little_group_basis_t const& {
      if (bases[q].Np == 0) bases[q] = make_little_group_basis(ps,parent,qpts(q,nda::range::all));
      return bases[q];
    };
  }

  // A whole-q assignment can leave one rank with twice as many products as
  // its neighbour. Lend only the projected tail, once, after the W checks.
  // IDs refer to the q-major shared response, not the physical q labels.
  std::vector<long> guest;
  long kept = -1;

  double sample = 0;

  void share_blocks(auto& thc, auto const& W) {
    if (kept>=0) return;
    lend_checked(W,basis_lookup(thc,*W.communicator()));
  }

  void lend_checked(auto const& W, auto&& basis) {
    auto physical = [&](long j) { return representatives.empty() ? j : representatives[j]; };
    auto& comm=*W.communicator();
    const long ranks=comm.size(), me=comm.rank(), nw=W.global_shape()[0];
    const long id=W.origin()[1]*nw+W.origin()[0];
    utils::check(!rows.empty() && long(rows.size())==W.local_shape()[0], "LR W owner extent changed");
    // 1 if every matrix of this rank has a projected right leg; a dense matrix is lent as a whole matrix
    long projected_rank = std::all_of(rows.begin(),rows.end(),[](auto const& e){ return e.right.basis!=nullptr; }) ? 1 : 0;
    long info[3]={id,long(rows.size()),projected_rank};
    std::vector<std::array<long,3>> all(ranks);
    MPI_Allgather(info,3,MPI_LONG,all.data(),3,MPI_LONG,comm.get());
    // One observation per rank. Ownership will be fixed for all later applications,
    // including the second electric-field driver using this same cache.
    std::vector<double> load(ranks);
    MPI_Allgather(&sample,1,MPI_DOUBLE,load.data(),1,MPI_DOUBLE,comm.get());
    const auto initial = load;
    double before=*std::max_element(load.begin(),load.end());
    kept=long(rows.size());
    struct loan { long sender, receiver, id; };
    std::vector<loan> moves;
    // True min-max makespan balancer: every rank runs the same deterministic loop
    // over allgather'd (all, load), picking the heaviest eligible donor and the
    // lightest receiver (preferring same socket within 0.10 s of global min).
    // Disallow any rank from being both donor and receiver so rows[0..kept-1]
    // remain strictly original and rows[kept..] strictly guests.
    constexpr long max_dense_bytes = 8L << 30;
    const long dense_mat_bytes = W.global_shape()[2] * W.global_shape()[3] * long(sizeof(ComplexType));
    long dense_bytes = 0;
    std::vector<long> rem(ranks);
    for (long r = 0; r < ranks; ++r) rem[r] = all[r][1];
    std::vector<bool> donated(ranks, false), received(ranks, false);
    const long half = ranks / 2;
    while (true) {
      long r_max = -1;
      for (long r = 0; r < ranks; ++r) {
        if (received[r] || rem[r] <= 1 || initial[r] <= 0) continue;
        if (!all[r][2] && dense_bytes + dense_mat_bytes > max_dense_bytes) continue;
        if (r_max < 0 || load[r] > load[r_max]) r_max = r;
      }
      if (r_max < 0) break;
      const double unit = initial[r_max] / all[r_max][1];
      long peer = -1;
      for (long p = 0; p < ranks; ++p) {
        if (p == r_max || donated[p]) continue;
        if (peer < 0 || load[p] < load[peer]) peer = p;
      }
      if (peer < 0) break;
      const double min_load = load[peer];
      if ((peer < half) != (r_max < half)) {
        long local_peer = -1;
        for (long p = 0; p < ranks; ++p) {
          if (p == r_max || donated[p]) continue;
          if ((p < half) == (r_max < half) && load[p] <= min_load + 0.10 &&
              (local_peer < 0 || load[p] < load[local_peer]))
            local_peer = p;
        }
        if (local_peer >= 0) peer = local_peer;
      }
      const double new_peak = std::max(load[r_max] - unit, load[peer] + unit);
      if (new_peak >= load[r_max] - 1e-3) break;
      const long slot = all[r_max][0] + (rem[r_max] - 1);
      moves.push_back({r_max, peer, slot});
      load[r_max] -= unit;
      load[peer] += unit;
      --rem[r_max];
      donated[r_max] = true;
      received[peer] = true;
      if (!all[r_max][2]) dense_bytes += dense_mat_bytes;
    }

    // A degenerate irrep can have more than one valid column gauge. Check
    // every array used by lr_w_leg::apply before trusting another rank's
    // coefficients. Finish the exchange even after finding a mismatch.
    int compatible=1;
    std::vector<bool> checked(ranks);
    for (auto [r,peer,slot]:moves) {
      if (!all[r][2]) continue;
      if (me!=r && me!=peer) continue;
      long other=me==r ? peer : r;
      if (checked[other]) continue;  // Each donor has exactly one q.
      checked[other]=true;
      auto const& b=me==r ? *rows.front().right.basis : basis(physical(slot/nw));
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
          if (incoming!=v) compatible=0;
        }
      };
      verify(b.col_ptr);
      verify(b.row);
      verify(b.val);
      verify(b.irrep_dim);
      verify(b.irrep_mult);
      verify(b.col0);
      verify(b.z_block_offset);
      verify(b.irrep_kind);
    }
    MPI_Allreduce(MPI_IN_PLACE,&compatible,1,MPI_INT,MPI_MIN,comm.get());
    if (!compatible) {
      app_log(2,"LR W basis mismatch: preserving original frequency ownership");
      return;
    }
    long n_projected = 0, n_dense = 0;
    for (auto [r,peer,slot]:moves) {
      if (!all[r][2]) {
        ++n_dense;
        const long n2 = W.global_shape()[2] * W.global_shape()[3];
        utils::check(n2 <= INT_MAX, "LR W dense matrix exceeds MPI count");
        if (me == r) {
          auto mat = W.local()(kept - 1, 0, nda::ellipsis{});
          MPI_Send(mat.data(), int(n2), MPI_CXX_DOUBLE_COMPLEX, peer, 1, comm.get());
          rows.pop_back();
          --kept;
        } else if (me == peer) {
          auto& leg = rows.emplace_back().right;
          leg.dense_W.resize(W.global_shape()[2], W.global_shape()[3]);
          MPI_Recv(leg.dense_W.data(), int(n2), MPI_CXX_DOUBLE_COMPLEX, r, 1, comm.get(), MPI_STATUS_IGNORE);
          guest.push_back(slot);
        }
        continue;
      }
      ++n_projected;
      if (me==r) {
        auto& leg=rows.back().right;
        utils::check(leg.blocks.size()<=INT_MAX && leg.real_blocks.size()<=INT_MAX,"LR W projected block exceeds MPI count");
        MPI_Send(leg.blocks.data(),int(leg.blocks.size()),MPI_CXX_DOUBLE_COMPLEX,peer,0,comm.get());
        MPI_Send(leg.real_blocks.data(),int(leg.real_blocks.size()),MPI_DOUBLE,peer,2,comm.get());
        rows.pop_back();
        --kept;
      } else if (me==peer) {
        auto& leg=rows.emplace_back().right;
        leg.basis=&basis(physical(slot/nw));
        leg.allocate_blocks(*leg.basis);
        utils::check(leg.blocks.size()<=INT_MAX && leg.real_blocks.size()<=INT_MAX,"LR W projected block exceeds MPI count");
        MPI_Recv(leg.blocks.data(),int(leg.blocks.size()),MPI_CXX_DOUBLE_COMPLEX,r,0,comm.get(),MPI_STATUS_IGNORE);
        MPI_Recv(leg.real_blocks.data(),int(leg.real_blocks.size()),MPI_DOUBLE,r,2,comm.get(),MPI_STATUS_IGNORE);
        guest.push_back(slot);
      }
    }
    app_log(2,"LR W shared balance: {} projected + {} dense matrices, measured then predicted peak {:.2f} -> {:.2f}",
            n_projected, n_dense, before, *std::max_element(load.begin(),load.end()));
  }

  void build(auto& thc, auto const& W, auto const* Wp, auto& Wb, auto& Wpb,
             std::vector<long> const& reps, auto const& kpq, bool field_stars) {
    representatives = reps;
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
    auto append = [&](long q, auto const& right, auto const& left) {
      auto& row = rows.emplace_back();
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
        append(physical(first), matrix, matrix);
      }
    } else {
      std::vector<double> cost(W.global_shape()[1]);
      auto leg_cost = [&](long q) {
        // On field stars the transform cost offsets smaller GEMMs. Keep equal work per representative.
        if (field_stars) return 1.0;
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
      plan.lend(W.local(), Wb);
      if (Wp) plan.lend(Wp->local(), Wpb);
      for (long id : plan.own()) {
        long w = plan.w_of(id), j = plan.local_q(id);
        append(physical(plan.item(id).q),W.local()(w,j,nda::ellipsis{}),(Wp ? *Wp : W).local()(w,j,nda::ellipsis{}));
      }
      for (long row = 0; row < long(plan.borrowed().size()); ++row) {
        long q = physical(plan.item(plan.borrowed()[row]).q);
        append(q,Wb(row,nda::ellipsis{}),(Wp ? Wpb : Wb)(row,nda::ellipsis{}));
      }
      app_log(2, "LR W block balance: estimated max/mean {:.3f}, max borrowed {}, {} costs",
              plan.load_max()/plan.load_mean(), plan.n_borrowed_max(), field_stars ? "uniform" : "irrep");
    }
    long counts[4] = {0,2*long(rows.size()),0,rejected};
    for (auto const& r : rows) {
      counts[0] += (r.right.basis != nullptr) + ((Wp ? r.left : r.right).basis != nullptr);
      counts[2] += sizeof(ComplexType)*(r.left.blocks.size() + r.right.blocks.size()) + sizeof(double)*(r.left.real_blocks.size() + r.right.real_blocks.size());
    }
    MPI_Allreduce(MPI_IN_PLACE,counts,4,MPI_LONG,MPI_SUM,comm.get());
    MPI_Allreduce(MPI_IN_PLACE,&worst,1,MPI_DOUBLE,MPI_MAX,comm.get());
    app_log(2, "LR W maximum projection defect {:.3e}, {} legs above 1e-7 use dense W",worst,counts[3]);
    app_log(2, "LR W blocks: {} of {} product legs, {:.3f} GB total cached blocks",
            counts[0],counts[1],counts[2]*1e-9);
  }
};
} // namespace methods::solvers
#endif
