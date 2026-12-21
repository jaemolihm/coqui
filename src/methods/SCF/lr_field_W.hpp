#pragma once
#include "methods/SCF/lr_run_inputs.hpp"
#include "methods/SCF/lr_precompute.hpp"
#include "methods/ERI/lr_field_stars.hpp"
#include "methods/scr_coulomb/lr_w_irrep.hpp"
#include "numerics/distributed_array/slate_ops.hpp"

namespace methods {

// Pack the same physical pivot pairs selected by Σ. The τ pools agree on
// their concatenation order, so this is a regular partition of the packed axis.
inline auto field_W_storage(auto& mpi, lr_field_stars& stars, auto& mf, long nh, long n) {
  long nk = mf.nkpts();
  auto [grid,block] = utils::lr_W_q_local_dist(mpi.comm.size(), nh, n, mpi.ranks_per_node);
  std::array<long,4> shape{nh,nk,n,n}, org{};
  long rank = mpi.comm.rank();
  for (int i = 3; i >= 0; --i) {
    auto [lo,hi] = itertools::chunk_range(0, shape[i]/block[i], grid[i], rank % grid[i]);
    org[i] = lo * block[i];
    shape[i] = ((rank % grid[i] + 1 == grid[i]) ? shape[i] : hi * block[i]) - org[i];
    rank /= grid[i];
  }
  stars.packed_W.emplace(lr_field_stars::W_tile{grid,block,org,shape});
  auto map = make_pair_orbit_maps(stars.piv, stars.operations, nda::array<double,2>(mf.kpts_crystal()),
                                 mf.kp_grid(), org[2], shape[2], org[3], shape[3], nullptr, true);
  auto pool = mpi.comm.split(org[0], mpi.comm.rank());
  long count = map.reps.size();
  std::vector<long> counts(pool.size());
  pool.all_gather_n(&count,1,counts.data());
  long offset = std::accumulate(counts.begin(),counts.begin()+pool.rank(),0L);
  long total = std::accumulate(counts.begin(),counts.end(),0L);
  lr_W_operands::dArr_4D_t packed(std::addressof(mpi.comm), {grid[0],1,pool.size(),1}, {nh,nk,total,1},
                                {shape[0],nk,count,1}, {org[0],0,offset,0}, {1,1,1,1});
  return std::pair{std::move(packed),std::move(map.reps)};
}

namespace field_W_detail {
// Wave entries are physical q's. Each star stays in one wave, so each rank
// needs a single matrix from its representative at a time, even for a TR star.
inline auto waves(field_stars const& q, long ranks) {
  std::vector<std::vector<long>> groups(q.representatives.size());
  for (long i=0; i<q.rep.size(); ++i) groups[q.slot[i]].push_back(i);
  std::vector<std::vector<long>> result(1);
  for (auto const& g : groups) {
    utils::check(long(g.size()) <= ranks, "field W: star larger than communicator");
    if (long(result.back().size()+g.size()) > ranks) result.emplace_back();
    result.back().insert(result.back().end(),g.begin(),g.end());
  }
  // Continue the round-robin assignment across partial waves. Interleave
  // the rank halves to spread the extra q rows even on block-packed hosts.
  long next=0, stride=ranks%4==0 ? ranks/2+1 : 1;
  for (auto& v : result) {
    std::vector<long> slots(ranks,-1);
    for (long i : v) {
      slots[next]=i;
      next = (next+stride)%ranks;
    }
    v.swap(slots);
  }
  return result;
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
      utils::check(n>=0 && n<=INT_MAX-total, "field W: oversized send buffer");
      sd[r]=total; sc[r]=n; total+=n;
    }
    send.resize(total);
    MPI_Alltoall(sc.data(),1,MPI_INT,rc.data(),1,MPI_INT,comm.get());
    total = 0;
    for (int r=0; r<comm.size(); ++r) {
      utils::check(rc[r]<=INT_MAX-total,"field W: oversized receive buffer");
      rd[r]=total; total+=rc[r];
    }
    recv.resize(total);
  }
  void run(mpi3::communicator& comm) {
    MPI_Alltoallv(send.data(),sc.data(),sd.data(),MPI_CXX_DOUBLE_COMPLEX,
                  recv.data(),rc.data(),rd.data(),MPI_CXX_DOUBLE_COMPLEX,comm.get());
  }
};

inline auto tiles(mpi3::communicator& comm, long first, long rows, long p0, long np, long q0, long nq) {
  std::array<long,6> tile{first,rows,p0,np,q0,nq};
  nda::array<long,2> all(comm.size(),6);
  comm.all_gather_n(tile.data(),6,all.data(),6);
  return all;
}

// Move one completed τ plane from the RPA P,Q tiling directly to q owners.
inline void distribute_plane(auto const& pi, auto const& order, auto& owned, long it, exchange& msg) {
  auto& comm = *pi.communicator();
  auto [nt,nk,np,nq] = pi.local_shape();
  utils::check(nt==1 && nk==pi.global_shape()[1],"field W requires one full q plane");
  auto org = pi.origin();
  auto geometry = tiles(comm,0,1,org[2],np,org[3],nq);
  if (!it) msg.reserve(comm,[&](long r) {
    long rows = 0;
    for (auto const& batch : order) rows += (batch[r] >= 0);
    return rows*np*nq;
  });
  for (long r=0; r<comm.size(); ++r) {
    long off = msg.sd[r];
    for (auto const& batch : order) if (batch[r]>=0) {
      std::copy_n(pi.local()(0,batch[r],nda::ellipsis{}).data(),np*nq,msg.send.data()+off);
      off += np*nq;
    }
  }
  msg.run(comm);
  for (long r=0; r<comm.size(); ++r) {
    long off = msg.rd[r], rows = geometry(r,3), cols = geometry(r,5);
    for (auto& w : owned) if (w.size())
      for (long i=0; i<rows; ++i) {
        std::copy_n(msg.recv.data()+off,cols,&w(it,geometry(r,2)+i,geometry(r,4)));
        off += cols;
      }
    utils::check(off==msg.rd[r]+msg.rc[r],"field W: unequal Π transfer counts");
  }
}

// Scatter a single matrix from each q owner to its physical q or star slot.
inline void scatter(nda::array<long,2> const& g, std::vector<long> const& indices,
                    auto const& matrix, auto out, mpi3::communicator& comm, exchange& msg) {
  long rank = comm.rank(), row = indices[rank];
  msg.reserve(comm,[&](long r) { return row>=g(r,0) && row<g(r,0)+g(r,1) ? g(r,3)*g(r,5) : 0L; });
  for (long r=0; r<comm.size(); ++r) if (msg.sc[r])
    for (long i=0; i<g(r,3); ++i)
      std::copy_n(&matrix(g(r,2)+i,g(r,4)),g(r,5),msg.send.data()+msg.sd[r]+i*g(r,5));
  msg.run(comm);
  for (long r=0; r<comm.size(); ++r) if (msg.rc[r])
    std::copy_n(msg.recv.data()+msg.rd[r],msg.rc[r],out(indices[r]-g(rank,0),nda::ellipsis{}).data());
}

// The Σ map already determines the needed pivot columns. Exchange their
// global offsets once, then send only those columns of each physical Wc.
struct selections {
  nda::array<long,2> geom;
  std::vector<long> indices;
  std::vector<int> offsets;
  selections(auto& comm, auto const& cols, auto const& tile, long n)
    : geom(tiles(comm,tile.origin[0],tile.shape[0],0,cols.size(),0,1)), offsets(comm.size()) {
    std::vector<int> counts(comm.size());
    long total = 0;
    for (long r=0; r<comm.size(); ++r) {
      utils::check(geom(r,3)<=INT_MAX-total,"field W: too many selected columns");
      offsets[r]=total; counts[r]=geom(r,3); total+=counts[r];
    }
    indices.resize(total);
    long j = offsets[comm.rank()];
    for (auto [p,q] : cols) indices[j++] = (tile.origin[2]+p)*n+tile.origin[3]+q;
    MPI_Allgatherv(MPI_IN_PLACE,0,MPI_LONG,indices.data(),counts.data(),offsets.data(),MPI_LONG,comm.get());
  }
  void scatter_tau(auto& comm, auto const& batch, auto const& w, auto& packed) const {
    exchange msg(comm.size());
    msg.reserve(comm,[&](long r){ return w.size() ? geom(r,1)*geom(r,3) : 0L; });
    for (long r=0; r<comm.size(); ++r) if (msg.sc[r]) {
      long off = msg.sd[r];
      for (long i=0; i<geom(r,1); ++i) {
        auto src = w(geom(r,0)+i,nda::ellipsis{}).data();
        for (long j=0; j<geom(r,3); ++j) msg.send[off++] = src[indices[offsets[r]+j]];
      }
    }
    msg.run(comm);
    long count = packed.local_shape()[2];
    for (long r=0; r<comm.size(); ++r) if (msg.rc[r])
      for (long t=0; t<packed.local_shape()[0]; ++t)
        std::copy_n(msg.recv.data()+msg.rd[r]+t*count,count,packed.local()(t,batch[r],nda::ellipsis{}).data());
  }
};
} // namespace field_W_detail
// One complete, independently evaluated Π. Each following batch is reused in
// place for Π(τ), Π(iν), Wc(iν) and Wc(τ). The Γ correction sees every q, and
// all actual W matrices are checked against their representative before release.
inline void stream_field_W(auto& mpi, thc_reader_t& thc, imag_axes_ft::IAFT const& ft,
                           auto const& G, lr_field_stars& stars, lr_W_inputs& input, auto compare) {
  using math::nda::make_distributed_array;
  using Matrix = nda::array<ComplexType,2>;
  auto& comm = mpi.comm;
  auto& mf = *thc.MF();
  auto& ops = *input.ops;
  long n = thc.Np(), nk = mf.nkpts(), nh = (ft.nt_b()+1)/2;
  long nr = stars.q.representatives.size(), ranks = comm.size(), rank = comm.rank();
  utils::check(mf.nqpts_ibz()==nk && mf.nqpts()==nk, "field W requires full BZ");
  double start = MPI_Wtime();
  auto [packed,cols] = field_W_storage(mpi,stars,mf,nh,n);
  auto const& tile = *stars.packed_W;
  utils::check(n<=INT_MAX/n,"field W: a matrix exceeds MPI count");
  auto eps = Matrix::zeros({nh,nk});
  auto& wc = ops.dWc0_qPQ.emplace(make_distributed_array<nda::array<ComplexType,3>>(
      comm,utils::lr_aux_kernel_pgrid(ranks),{nk,n,n}));
  auto [grid,bs] = utils::lr_W_tau_local_dist(ranks,nh,nr,n);
  auto& full = ops.dW_full_wqPQ.emplace(make_distributed_array<nda::array<ComplexType,4>>(comm,grid,{nh,nr,n,n},bs));
  utils::check(full.local_shape()[0]==nh,"field W: split frequency axis");
  auto self = comm.split(rank,0);
  auto A = make_distributed_array<Matrix>(self,{1,1},{n,n},{n,n});
  auto X = make_distributed_array<Matrix>(self,{1,1},{n,n},{n,n});
  auto chi = thc.basis_bar_head();
  nda::array<ComplexType,1> v(n),y(n);
  auto transform = [&](auto x, bool forward) {
    auto flat = nda::reshape(x,std::array<long,2>{nh,n*n});
    for (long i=0; i<n*n; i+=8192) {
      long end = std::min(i+8192,n*n);
      auto slab = flat(nda::range::all,nda::range(i,end));
      Matrix src(slab), dst(nh,end-i);
      if (forward) ft.tau_to_w_PHsym(src,dst);
      else ft.w_to_tau_PHsym(src,dst);
      slab = dst;
    }
  };
  auto solve = [&](long q, auto w, auto const& Z) {
    transform(w,true);
    auto k = mf.Qpts_ibz(q);
    double scale = (k(0)*k(0)+k(1)*k(1)+k(2)*k(2))*mf.volume()/(4.*3.14159265358979323846);
    auto b = chi(q,nda::range::all);
    v = nda::conj(b);
    for (long iw=0; iw<nh; ++iw) {
      auto m = w(iw,nda::ellipsis{});
      math::detail::gemm_guarded(m,Z,A.local());
      A.local() *= -1.;
      for (long i=0; i<n; ++i) A.local()(i,i) += 1.;
      X.local() = Z;
      auto info = math::nda::slate_ops::lu_solve_right(A,X);
      utils::check(info==0,"field W solve failed at q {}, iw {}, info {}",q,iw,info);
      m = X.local()-Z;
      math::detail::gemv_guarded(m,v,y);
      eps(iw,q) = scale*nda::blas::dot(b,y);
    }
  };
  if (comm.size()!=mpi.node_comm.size()) {
    using namespace field_W_detail;
    auto order = waves(stars.q,ranks);
    std::vector<nda::array<ComplexType,3>> owned(order.size());
    for (size_t j=0; j<order.size(); ++j)
      if (order[j][rank]>=0) owned[j].resize(nh,n,n);
    {
      exchange msg(ranks);
      solvers::scr_coulomb_t scr(&ft,"rpa",input.div_treatment);
      scr.set_pi_sink([&](long it,auto const& plane) { distribute_plane(plane,order,owned,it,msg); });
      scr.eval_Pi_qdep(G.local(),thc);
    }
    app_log(2,"field_ibz: equilibrium Π ready in {:.3f} s, {} whole-star waves",MPI_Wtime()-start,order.size());
    selections select(comm,cols,tile,n);
    auto full_tiles = tiles(comm,full.origin()[1],full.local_shape()[1],full.origin()[2],full.local_shape()[2],
                             full.origin()[3],full.local_shape()[3]);
    auto wc_tiles = tiles(comm,wc.origin()[0],wc.local_shape()[0],wc.origin()[1],wc.local_shape()[1],
                          wc.origin()[2],wc.local_shape()[2]);
    Matrix representative(n,n);
    exchange msg(ranks);
    for (size_t j=0; j<order.size(); ++j) {
      auto const& batch = order[j];
      auto& w = owned[j];
      const long q = batch[rank];
      auto Z = thc.Z(q<0 ? 0 : q);
      if (q>=0) solve(q,w(),Z);
      std::vector<long> slots(ranks,-1);
      for (long r=0; r<ranks; ++r)
        if (batch[r]>=0 && stars.q.rep(batch[r])==batch[r]) slots[r] = stars.q.slot[batch[r]];
      // The smallest physical q is its star representative. The root
      // broadcasts the actual W_full matrix; inactive ranks form a dummy group.
      auto group = comm.split(q<0 ? nk : stars.q.slot[q],q<0 ? rank : q);
      if (q>=0) X.local() = w(0,nda::ellipsis{});
      scatter(wc_tiles,batch,X.local(),wc.local(),comm,msg);
      for (long iw=0; iw<nh; ++iw) {
        if (q>=0) {
          X.local() = w(iw,nda::ellipsis{}) + Z;
          if (group.root()) representative = X.local();
          group.broadcast_n(representative.data(),n*n,0);
          for (long idx=0; idx<long(stars.q.target.size()); ++idx)
            if (stars.q.target[idx]==q) compare(idx,representative,X.local());
        }
        scatter(full_tiles,slots,X.local(),full.local()(iw,nda::ellipsis{}),comm,msg);
      }
      if (q>=0) transform(w(),false);
      select.scatter_tau(comm,batch,w,packed);
      w = nda::array<ComplexType,3>{};
      app_log(2,"field_ibz: equilibrium W wave {}/{}, {:.3f} s",j+1,order.size(),MPI_Wtime()-start);
    }
  } else {
    auto rep = math::shm::make_shared_array<nda::array_view<ComplexType,4>>(mpi,{nr,nh,n,n});
    auto stat = math::shm::make_shared_array<nda::array_view<ComplexType,3>>(mpi,{nk,n,n});
    {
      solvers::scr_coulomb_t scr(&ft,"rpa",input.div_treatment);
      auto pi = scr.eval_Pi_qdep(G.local(),thc);
      utils::check(pi.local_shape()[1]==nk && pi.global_shape()[0]==nh,"field W: incompatible Π layout");
      app_log(2,"field_ibz: equilibrium Π ready in {:.3f} s, streaming {} q in batches of {}",MPI_Wtime()-start,nk,ranks);
      auto batch = math::shm::make_shared_array<nda::array_view<ComplexType,4>>(mpi,{std::min(nk,ranks),nh,n,n});
      for (long base=0; base<nk; base+=ranks) {
        long size = std::min(nk-base,ranks), q = base+rank;
        for (long j=0; j<size; ++j)
          batch.local()(j,pi.local_range(0),pi.local_range(2),pi.local_range(3)) =
              pi.local()(nda::range::all,base+j,nda::ellipsis{});
        batch.node_sync();
        auto Z = thc.Z(q<nk ? q : 0); // collective, including the final partial batch
        if (q<nk) {
          auto w = batch.local()(rank,nda::ellipsis{});
          solve(q,w,Z);
          for (long iw=0; iw<nh; ++iw) {
            auto m = w(iw,nda::ellipsis{});
            if (q==stars.q.rep(q)) rep.local()(stars.q.slot[q],iw,nda::ellipsis{}) = m + Z;
            if (!iw) stat.local()(q,nda::ellipsis{}) = m;
          }
        }
        rep.node_sync(); // representative is always the first member in physical q order
        if (q<nk) {
          auto w = batch.local()(rank,nda::ellipsis{});
          for (long idx=0; idx<long(stars.q.target.size()); ++idx)
            if (stars.q.target[idx]==q)
              for (long iw=0; iw<nh; ++iw) {
                X.local() = w(iw,nda::ellipsis{}) + Z;
                compare(idx,rep.local()(stars.q.slot[q],iw,nda::ellipsis{}),X.local());
              }
          transform(w,false);
        }
        batch.node_sync();
        for (long t=0; t<tile.shape[0]; ++t)
          for (long j=0; j<size; ++j) {
            auto row = packed.local()(t,base+j,nda::range::all,0);
            auto m = batch.local()(j,tile.origin[0]+t,nda::ellipsis{});
            for (long c=0; c<long(cols.size()); ++c)
              row(c) = m(tile.origin[2]+cols[c].first,tile.origin[3]+cols[c].second);
          }
        batch.node_sync();
        app_log(2,"field_ibz: equilibrium W {}/{} q, {:.3f} s",base+size,nk,MPI_Wtime()-start);
      }
    }
    stat.node_sync();
    wc.local() = stat.local()(wc.local_range(0),wc.local_range(1),wc.local_range(2));
    for (long j=0; j<full.local_shape()[1]; ++j)
      full.local()(nda::range::all,j,nda::ellipsis{}) =
          rep.local()(full.origin()[1]+j,full.local_range(0),full.local_range(2),full.local_range(3));
  }
  comm.all_reduce_in_place_n(eps.data(),eps.size(),std::plus<>{});
  ops.eps_inv_head_w = solvers::div_utils::extrapolate_eps_inv_q0(eps,mf,input.div_treatment);
  ops.eps_inv_head.resize(nh);
  auto freq = nda::reshape(ops.eps_inv_head_w,std::array<long,2>{nh,1});
  auto tau = nda::reshape(ops.eps_inv_head,std::array<long,2>{nh,1});
  ft.w_to_tau_PHsym(freq,tau);
  ops.hsex_head_factor = 1.+ops.eps_inv_head_w(0).real();
  ops.dW_tRPQ.emplace(lr_precompute_W_tRPQ(packed,thc));
  app_log(2,"field_ibz: streamed equilibrium W complete in {:.3f} s, {} representatives, HSEX ε⁻¹(iν=0) = {:.9f}",
          MPI_Wtime()-start,nr,ops.hsex_head_factor);
}

struct validated_parent_field_t {
  std::vector<long> k_to_full;
  std::vector<long> q_to_full;
  lr_field_stars parent_stars;
};

/// Validate that a symmetry-reduced parent THC matches the unfolded full-BZ THC
/// and that G(τ), X, and Z are covariant under the full parent group × TR.
inline validated_parent_field_t validate_parent_thc_for_field_W(
    auto& mpi, thc_reader_t& thc, thc_reader_t& parent_thc,
    auto const& G_tau, mf::parent_symmetry_t const& parent_group) {
  auto& comm = mpi.comm;
  const long ranks = comm.size(), rank = comm.rank();
  auto const& mf = *thc.MF();
  auto const& pmf = *parent_thc.MF();

  utils::check(parent_thc.mpi()->comm.size() == ranks,
               "field W parent B3: parent_h_int comm size {} != h_int comm size {}",
               parent_thc.mpi()->comm.size(), ranks);
  utils::check(parent_thc.dZ_incore(),
               "field W parent B3: parent_h_int must keep Z in core (dZ_incore)");
  utils::check(mf.nspin() == 1 && pmf.nspin() == 1 && mf.npol() == 1 && pmf.npol() == 1,
               "field W parent B3: requires nspin=1, npol=1");
  utils::check(pmf.nbnd() == mf.nbnd() && pmf.nkpts() == mf.nkpts() && pmf.nqpts() == mf.nqpts(),
               "field W parent B3: band/k/q count mismatch (parent nb={},nk={},nq={} vs full nb={},nk={},nq={})",
               pmf.nbnd(), pmf.nkpts(), pmf.nqpts(), mf.nbnd(), mf.nkpts(), mf.nqpts());
  utils::check(parent_thc.Np() == thc.Np(),
               "field W parent B3: Np mismatch (parent {} vs full {})", parent_thc.Np(), thc.Np());
  auto close_arr = [](auto const& a, auto const& b, double tol) {
    if (a.size() != b.size()) return false;
    for (long i = 0; i < a.size(); ++i)
      if (std::abs(a.data()[i] - b.data()[i]) > tol) return false;
    return true;
  };
  utils::check(std::abs(pmf.volume() - mf.volume()) <= 1e-10 * std::max(1.0, mf.volume()) &&
               close_arr(pmf.lattv(), mf.lattv(), 1e-10) &&
               close_arr(pmf.recv(), mf.recv(), 1e-10) &&
               close_arr(pmf.kp_grid(), mf.kp_grid(), 0.5),
               "field W parent B3: lattice / reciprocal / kp_grid mismatch between parent and full MF");
  utils::check(parent_thc.rho_g().mesh() == thc.rho_g().mesh(),
               "field W parent B3: FFT mesh mismatch between parent and full THC");
  auto ri_p = parent_thc.ri(), ri_f = thc.ri();
  utils::check(ri_p.size() == ri_f.size() && std::equal(ri_p.data(), ri_p.data() + ri_p.size(), ri_f.data()),
               "field W parent B3: interpolating pivot list ri() mismatch between parent and full THC");

  auto parent_ops = mf::parent_symmetry_ops(parent_group, mf);
  auto pmf_ops = pmf.symm_list();
  utils::check(pmf_ops.size() == parent_ops.size() && !parent_ops.empty(),
               "field W parent B3: parent MF symm_list size {} != parent_symmetry_ops size {}",
               pmf_ops.size(), parent_ops.size());
  {
    std::vector<bool> matched(parent_ops.size(), false);
    for (size_t i = 0; i < pmf_ops.size(); ++i) {
      bool found = false;
      for (size_t j = 0; j < parent_ops.size(); ++j) {
        if (matched[j]) continue;
        double diff = 0.0;
        for (int a = 0; a < 3; ++a) {
          diff = std::max(diff, std::abs(pmf_ops[i].ft(a) - parent_ops[j].ft(a)));
          for (int b = 0; b < 3; ++b) {
            diff = std::max(diff, std::abs(pmf_ops[i].R(a, b) - parent_ops[j].R(a, b)));
            diff = std::max(diff, std::abs(pmf_ops[i].Rinv(a, b) - parent_ops[j].Rinv(a, b)));
          }
        }
        if (diff < 1e-8) { matched[j] = true; found = true; break; }
      }
      utils::check(found, "field W parent B3: parent MF symm_op {} missing from parent_symmetry_ops", i);
    }
  }

  const long nk_p = pmf.nkpts_ibz(), nq_p = pmf.nqpts_ibz();
  auto k_full = nda::array<double, 2>(mf.kpts_crystal());
  auto q_full = qpts_to_crystal(mf, mf.Qpts());
  auto k_p = nda::array<double, 2>(pmf.kpts_crystal_ibz());
  auto q_p = qpts_to_crystal(pmf, pmf.Qpts_ibz());
  std::vector<long> k_to_full(nk_p), q_to_full(nq_p);
  for (long j = 0; j < nk_p; ++j) {
    long idx = utils::find_kpoint(k_full, k_p(j, 0), k_p(j, 1), k_p(j, 2), 1e-8);
    utils::check(idx >= 0, "field W parent B3: parent IBZ k-point {} not found in full MF", j);
    k_to_full[j] = idx;
  }
  for (long j = 0; j < nq_p; ++j) {
    long idx = utils::find_kpoint(q_full, q_p(j, 0), q_p(j, 1), q_p(j, 2), 1e-8);
    utils::check(idx >= 0, "field W parent B3: parent IBZ q-point {} not found in full MF", j);
    q_to_full[j] = idx;
  }

  lr_field_stars parent_stars(comm, thc, parent_ops, std::vector<double>(parent_ops.size(), 1.0),
                              /*time_reversal=*/true, k_to_full, q_to_full);
  utils::check(long(parent_stars.k.representatives.size()) == nk_p &&
               long(parent_stars.q.representatives.size()) == nq_p,
               "field W parent B3: parent IBZ points do not form a complete transversal (k {} vs {}, q {} vs {})",
               parent_stars.k.representatives.size(), nk_p, parent_stars.q.representatives.size(), nq_p);

  // Check collocation X gauge match on parent IBZ
  {
    double norms[2]{0.0, 0.0};
    for (long j = rank; j < nk_p; j += ranks) {
      auto xp = parent_thc.X(0, 0, j);
      auto xf = thc.X(0, 0, k_to_full[j]);
      for (long p = 0; p < xf.extent(0); ++p)
        for (long b = 0; b < xf.extent(1); ++b) {
          norms[0] += std::norm(xp(p, b) - xf(p, b));
          norms[1] += std::norm(xf(p, b));
        }
    }
    comm.all_reduce_in_place_n(norms, 2, std::plus<>{});
    double err = std::sqrt(norms[0] / std::max(norms[1], 1e-300));
    app_log(2, "field_ibz: parent X gauge match rel L2 {:.3e}", err);
    utils::check(err < 1e-8, "field W parent B3: parent X disagrees with full X (rel L2 {:.3e})", err);
  }

  // Check bare Coulomb Z match on parent IBZ (collective!)
  {
    double norms[2]{0.0, 0.0};
    for (long j = 0; j < nq_p; ++j) {
      auto zp = parent_thc.Z(j);
      auto zf = thc.Z(q_to_full[j]);
      if (j % ranks == rank) {
        for (long a = 0; a < zf.extent(0); ++a)
          for (long b = 0; b < zf.extent(1); ++b) {
            norms[0] += std::norm(zp(a, b) - zf(a, b));
            norms[1] += std::norm(zf(a, b));
          }
      }
    }
    comm.all_reduce_in_place_n(norms, 2, std::plus<>{});
    double err = std::sqrt(norms[0] / std::max(norms[1], 1e-300));
    app_log(2, "field_ibz: parent Z match rel L2 {:.3e}", err);
    utils::check(err < 1e-7, "field W parent B3: parent Z disagrees with full Z (rel L2 {:.3e})", err);
  }

  // Check full parent-group covariance of thc.Z (collective!)
  {
    auto const& piv = parent_stars.piv;
    long n_tgt = parent_stars.q.target.size();
    double norms[2]{0.0, 0.0};
    for (long base = 0; base < n_tgt; base += ranks) {
      long idx = base + rank;
      long i = idx < n_tgt ? parent_stars.q.target[idx] : 0;
      auto src = thc.Z(parent_stars.q.rep(i));
      auto dst = thc.Z(i);
      if (idx < n_tgt && !(parent_stars.q.operation[idx] == 0 && !parent_stars.q.anti[idx])) {
        for (long a = 0; a < dst.extent(0); ++a)
          for (long b = 0; b < dst.extent(1); ++b) {
            auto image = piv.q_phase(idx, a) * std::conj(piv.q_phase(idx, b)) *
                         (parent_stars.q.anti[idx] ? src(piv.q_perm(idx, b), piv.q_perm(idx, a))
                                                   : src(piv.q_perm(idx, a), piv.q_perm(idx, b)));
            norms[0] += std::norm(image - dst(a, b));
            norms[1] += std::norm(dst(a, b));
          }
      }
    }
    comm.all_reduce_in_place_n(norms, 2, std::plus<>{});
    double err = std::sqrt(norms[0] / std::max(norms[1], 1e-300));
    app_log(2, "field_ibz: parent Z covariance rel L2 {:.3e}", err);
    utils::check(err < 1e-7, "field W parent B3: full Z violates parent symmetry (rel L2 {:.3e})", err);
  }

  // Check full parent-group covariance of G(tau)
  parent_stars.check(comm, G_tau.local(), /*vector=*/false, "G(tau) parent");

  return validated_parent_field_t{std::move(k_to_full), std::move(q_to_full), std::move(parent_stars)};
}

/// Core parent-IBZ B3 equilibrium W assembly, factored so both unfolded+parent_h_int
/// and unfold-free Γ parent paths share one bounded-memory, multi-node implementation.
/// With `parent_ops`, the operands of the parent stars are filled too, from the same B3 solve (one Dyson solve, two
/// targets); dW_tRPQ and W_full are set, hsex_head_factor copied, dWc0_qPQ is left to the caller. The parent
/// stars are a supergroup of the field group, and their packed_W tile is set here. W_full(iω) of the field (parent)
/// stars goes to frequency_W of `field_cache` (`parent_cache`), the W frequency cache their lr_setup reads, when the
/// cache is given and lr_w_irrep_cache::frequency_layout holds; otherwise to dW_full_wqPQ of the operands.
template<typename GetChi>
inline void assemble_field_W_from_parent_B3(
    auto& mpi, thc_reader_t& parent_thc, imag_axes_ft::IAFT const& ft,
    auto const& G_ibz_tau, lr_field_stars& parent_stars,
    lr_field_stars& field_stars, mf::MF& full_mf, thc_reader_t& thc_for_fft,
    lr_W_inputs& input, GetChi&& get_chi_q, auto compare,
    lr_W_operands* parent_ops = nullptr, solvers::lr_w_irrep_cache* field_cache = nullptr,
    solvers::lr_w_irrep_cache* parent_cache = nullptr) {
  using math::nda::make_distributed_array;
  using Matrix = nda::array<ComplexType, 2>;
  auto& comm = mpi.comm;
  auto& ops = *input.ops;
  const long n = parent_thc.Np(), nk = full_mf.nkpts(), nh = (ft.nt_b() + 1) / 2;
  const long nq_p = parent_stars.q.representatives.size();
  const long nr = field_stars.q.representatives.size();
  const long ranks = comm.size(), rank = comm.rank();
  utils::check(n <= INT_MAX / n, "field W parent B3: a matrix exceeds MPI count");
  solvers::scr_coulomb_t::check_closed_blocks_fit_grid(ranks, parent_thc.pivot_symmetry().block_start.size());   // the parent Pi and W tiles are cut at closed blocks
  double start = MPI_Wtime();
  double lap_start = start;
  auto lap = [&](char const* step) {  // wall time since the previous lap, logged at the end of each step
    const double now = MPI_Wtime();
    app_log(2, "field_ibz: parent B3 step {:<46s} {:9.3f} s", step, now - lap_start);
    lap_start = now;
  };

  // Precompute full-BZ star membership for each parent IBZ q_p
  std::vector<std::vector<long>> parent_q_star(nq_p);
  for (long q = 0; q < nk; ++q) parent_q_star[parent_stars.q.slot[q]].push_back(q);
  auto const& pp = parent_stars.piv;
  auto image_parent_elem = [&](auto const& mat, long q_full, long a, long b) -> ComplexType {
    const long u = pp.q_perm(q_full, a), v = pp.q_perm(q_full, b);
    const auto ph = pp.q_phase(q_full, a) * std::conj(pp.q_phase(q_full, b));
    return ph * (parent_stars.q.anti[q_full] ? mat(v, u) : mat(u, v));
  };
  auto fill_image_parent = [&](auto const& src, long q_full, Matrix& dst) {
    const bool anti = parent_stars.q.anti[q_full];
    for (long a = 0; a < n; ++a) {
      const long ua = pp.q_perm(q_full, a);
      const auto pha = pp.q_phase(q_full, a);
      for (long b = 0; b < n; ++b) {
        const long ub = pp.q_perm(q_full, b);
        dst(a, b) = pha * std::conj(pp.q_phase(q_full, b)) * (anti ? src(ub, ua) : src(ua, ub));
      }
    }
  };

  // Step 1: Parent RPA + B3 Dyson with distributed solved_omega capture
  struct solved_mat_t { long q_p, iw; Matrix Wc; };
  std::vector<solved_mat_t> solved_omega;
  std::vector<int> seen(nq_p * nh, 0);
  std::vector<int> owner(nq_p * nh, 0);
  auto [packed, cols] = field_W_storage(mpi, field_stars, full_mf, nh, n);
  auto const& tile = *field_stars.packed_W;

  {
    solvers::scr_coulomb_t scr(&ft, "rpa", input.div_treatment, /*pivot_permutation=*/true);
    scr.set_w_omega_sink([&](long q_p, long iw, nda::array_const_view<ComplexType, 2> mat) {
      utils::check(q_p >= 0 && q_p < nq_p && iw >= 0 && iw < nh,
                   "field W parent B3: sink index out of bounds ({}, {})", q_p, iw);
      const long key = q_p * nh + iw;
      seen[key] += 1;
      owner[key] = int(rank);
      solved_omega.push_back({q_p, iw, Matrix(mat)});
    });
    auto pi = scr.eval_Pi_qdep(G_ibz_tau, parent_thc);
    utils::check(pi.global_shape() == std::array<long, 4>{nh, nq_p, n, n},
                 "field W parent B3: unexpected Pi shape");
    lap("1a Pi(tau)");
    auto dW_tau = scr.dyson_W_from_Pi_tau<false>(pi, parent_thc, /*reset_input=*/true);
    utils::check(dW_tau.global_shape() == std::array<long, 4>{nh, nq_p, n, n},
                 "field W parent B3: unexpected W(tau) shape");
    lap("1b W Dyson (tau -> w, solves, w -> tau)");
    // W(tau, q_p) from the tau-side Dyson step holds the pairs (P, Q) of the selected block pairs only; the others are conj(W_{QP}), since
    // W(tau, q) is Hermitian
    auto const& sel = *scr.w_tau_pair_selection();
    scr.print_timers(2);  // the split of 1a and 1b (tau <-> w exchanges, transforms, block solves), rank 0
    MPI_Allreduce(MPI_IN_PLACE, seen.data(), int(seen.size()), MPI_INT, MPI_SUM, comm.get());
    MPI_Allreduce(MPI_IN_PLACE, owner.data(), int(owner.size()), MPI_INT, MPI_SUM, comm.get());
    for (long i = 0; i < nq_p * nh; ++i)
      utils::check(seen[i] == 1, "field W parent B3: matrix (q={}, iw={}) solved {} times (expected 1)",
                   i / nh, i % nh, seen[i]);
    app_log(2, "field_ibz: parent equilibrium W via B3 solved ({} q x {} w) in {:.3f} s",
            nq_p, nh, MPI_Wtime() - start);
    lap_start = MPI_Wtime();

    // Step 2: Assemble packed Wc(tau, q_full, col) from distributed dW_tau
    const long nt_loc = tile.shape[0], t0_dst = tile.origin[0];
    const long p0_dst = tile.origin[2], q0_dst = tile.origin[3];
    const long ncols = cols.size();
    if (comm.size() == mpi.node_comm.size()) {
      // Single-node bounded slab: one q_p at a time ({nh, n, n} = 0.84 GiB on 8^3)
      math::shm::shared_array<nda::array_view<ComplexType, 3>> qslab(mpi, {nh, n, n}, /*zero_init=*/false);
      for (long q_p = 0; q_p < nq_p; ++q_p) {
        qslab.node_sync();
        qslab.local()(dW_tau.local_range(0), dW_tau.local_range(2), dW_tau.local_range(3)) =
            dW_tau.local()(nda::range::all, q_p, nda::ellipsis{});
        qslab.node_sync();
        auto qsl = qslab.local();
        auto pk = packed.local();
        for (long q_full : parent_q_star[q_p]) {
          const bool anti = parent_stars.q.anti[q_full];
          for (long c = 0; c < ncols; ++c) {
            const long a = p0_dst + cols[c].first, b = q0_dst + cols[c].second;
            const long u = pp.q_perm(q_full, a), v = pp.q_perm(q_full, b);
            const auto ph = pp.q_phase(q_full, a) * std::conj(pp.q_phase(q_full, b));
            const long r_idx = anti ? v : u, c_idx = anti ? u : v;
            const bool flip = not sel(r_idx, c_idx);   // true if (r_idx, c_idx) is not computed: conj of the transposed pair
            for (long t = 0; t < nt_loc; ++t)
              pk(t, q_full, c, 0) = ph * (flip ? std::conj(qsl(t0_dst + t, c_idx, r_idx)) : qsl(t0_dst + t, r_idx, c_idx));
          }
        }
      }
      qslab.node_sync();
    } else {
      // General multi-node bounded exchange via chunk-grid owner lookup
      // Every source rank holds all τ and all q_p of its (P, Q) tile: W(τ) lies on the grid (1, 1, np_P, np_Q)
      utils::check(dW_tau.grid()[0] == 1 && dW_tau.grid()[1] == 1,
                   "field W parent B3 step 2: W(tau) must not be split over tau or q (grid {} {})", dW_tau.grid()[0],
                   dW_tau.grid()[1]);
      auto t_tiles = field_W_detail::tiles(comm, dW_tau.origin()[0], dW_tau.local_shape()[0],
                                           dW_tau.origin()[2], dW_tau.local_shape()[2],
                                           dW_tau.origin()[3], dW_tau.local_shape()[3]);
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
                     "field W parent B3 step 2: rank {} holds {} of {} tau", r, t_tiles(r, 1), nh);
        long pc = std::lower_bound(p_starts.begin(), p_starts.end(), t_tiles(r, 2)) - p_starts.begin();
        long qc = std::lower_bound(q_starts.begin(), q_starts.end(), t_tiles(r, 4)) - q_starts.begin();
        for (long p = t_tiles(r, 2); p < t_tiles(r, 2) + t_tiles(r, 3); ++p) p_chunk[p] = pc;
        for (long q = t_tiles(r, 4); q < t_tiles(r, 4) + t_tiles(r, 5); ++q) q_chunk[q] = qc;
        owner_grid[pc * nQ + qc] = r;
      }
      auto owner_of = [&](long P, long Q) { return owner_grid[p_chunk[P] * nQ + q_chunk[Q]]; };
      // The τ range [t0, t0 + nt) of the packed tile of every rank: a source replies to each request with the nt values
      // of the requester's range
      auto t_ranges = field_W_detail::tiles(comm, t0_dst, nt_loc, 0, 0, 0, 0);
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
          for (long q_full : parent_q_star[q_p]) {
            const bool anti = parent_stars.q.anti[q_full];
            for (long c = 0; c < ncols; ++c) {
              const long a = p0_dst + cols[c].first, b = q0_dst + cols[c].second;
              const long u = pp.q_perm(q_full, a), v = pp.q_perm(q_full, b);
              const long sP0 = anti ? v : u, sQ0 = anti ? u : v;
              const bool flip = not sel(sP0, sQ0);   // true if (sP0, sQ0) is not computed: conj of the transposed pair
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
          utils::check(long(send_req.size()) <= INT_MAX, "field W parent B3: request overflow");
          sc[r] = int(send_req.size()) - sd[r];
          std::vector<std::pair<int64_t, long>>().swap(v);
        }
        MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, comm.get());
        long tot_r = 0;
        for (long r = 0; r < ranks; ++r) {
          utils::check(rc[r] <= INT_MAX - tot_r, "field W parent B3: recv request overflow");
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
                       "field W parent B3: value exchange exceeds the MPI count");
          rc_val[r] = int(rc[r] * nt_r); rd_val[r] = int(tot_r_val); tot_r_val += rc_val[r];
          sc_val[r] = int(sc[r] * nt_loc); sd_val[r] = int(tot_s_val); tot_s_val += sc_val[r];
        }
        std::vector<ComplexType> send_val(tot_r_val);
        const long mp0 = dW_tau.origin()[2], mq0 = dW_tau.origin()[3];
        auto dW_loc = dW_tau.local();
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
      app_log(2, "field_ibz: parent B3 step 2 phases (rank 0, {} batches): requests {:.3f}, key exchange {:.3f}, "
                 "value fill {:.3f}, value exchange {:.3f}, scatter {:.3f} s",
              (nq_p + batch_q - 1) / batch_q, t_phase[0], t_phase[1], t_phase[2], t_phase[3], t_phase[4]);
    }
  } // dW_tau freed here!
  lap("2 pack W(tau, q_full) from the Dyson solve");

  ops.dW_tRPQ.emplace(lr_precompute_W_tRPQ(packed, thc_for_fft));
  packed = lr_W_operands::dArr_4D_t{}; // free packed immediately
  lap("2a q -> R transform of W");

  // Step 2b: W^R of the parent stars' operands on the same tile: a column subset of the field stars' W^R (the q -> R
  // transform acts on each column separately), a rank-local copy
  if (parent_ops) {
    auto [packed_parent, cols_parent] = field_W_storage(mpi, parent_stars, full_mf, nh, n);
    select_pair_columns(ops.dW_tRPQ->local(), cols, cols_parent, packed_parent.local());
    parent_ops->dW_tRPQ.emplace(std::move(packed_parent));
  }

  lap("2b parent operands (column copy)");

  // Step 3: Physical head contractions eps(iw, q_full) directly from solved_omega (zero matrix MPI)
  auto eps = Matrix::zeros({nh, nk});
  {
    nda::array<ComplexType, 1> left(n), v(n), y(n);
    for (auto const& item : solved_omega) {
      for (long q_full : parent_q_star[item.q_p]) {
        auto k = full_mf.Qpts_ibz(q_full);
        const double scale = (k(0)*k(0) + k(1)*k(1) + k(2)*k(2)) * full_mf.volume() / (4.0 * 3.14159265358979323846);
        auto b = get_chi_q(q_full);
        const bool anti = parent_stars.q.anti[q_full];
        for (long p = 0; p < n; ++p) {
          auto z = b(p) * pp.q_phase(q_full, p);
          left(pp.q_perm(q_full, p)) = anti ? std::conj(z) : z;
        }
        v = nda::conj(left);
        math::detail::gemv_guarded(item.Wc, v, y);
        eps(item.iw, q_full) = scale * nda::blas::dot(left, y);
      }
    }
    comm.all_reduce_in_place_n(eps.data(), eps.size(), std::plus<>{});
    ops.eps_inv_head_w = solvers::div_utils::extrapolate_eps_inv_q0(eps, full_mf, input.div_treatment);
    ops.eps_inv_head.resize(nh);
    auto freq = nda::reshape(ops.eps_inv_head_w, std::array<long, 2>{nh, 1});
    auto tau = nda::reshape(ops.eps_inv_head, std::array<long, 2>{nh, 1});
    ft.w_to_tau_PHsym(freq, tau);
    ops.hsex_head_factor = 1.0 + ops.eps_inv_head_w(0).real();
    // lr_setup reads only hsex_head_factor from the operands; the heads reach the solves through the kernel params
    if (parent_ops) parent_ops->hsex_head_factor = ops.hsex_head_factor;
  }

  lap("3 head contractions eps(iw, q)");

  // Step 4: Rank-local field-subgroup symmetry check on Wc(iw) (zero MPI, zero Z calls)
  {
    std::vector<std::vector<long>> field_actions_of_qp(nq_p);
    for (long idx = 0; idx < long(field_stars.q.target.size()); ++idx) {
      if (field_stars.q.operation[idx] == 0 && !field_stars.q.anti[idx]) continue;
      const long q = field_stars.q.target[idx];
      const long r = field_stars.q.rep(q);
      const long qp = parent_stars.q.slot[q];
      utils::check(parent_stars.q.slot[r] == qp,
                   "field W parent B3: field star crosses parent star boundary (q={}, rep={})", q, r);
      field_actions_of_qp[qp].push_back(idx);
    }
    Matrix mat_r(n, n), mat_q(n, n);
    // Sample 3 representative frequencies {0, nh/2, nh-1}: Wc(iw) is already built
    // by parent B3 and field_stars <= parent_stars, so checking all nh frequencies
    // repeats the exact same algebraic map check nh times.
    for (auto const& item : solved_omega) {
      if (item.iw != 0 && item.iw != nh / 2 && item.iw != nh - 1) continue;
      for (long idx : field_actions_of_qp[item.q_p]) {
        const long q = field_stars.q.target[idx];
        const long r = field_stars.q.rep(q);
        fill_image_parent(item.Wc, r, mat_r);
        fill_image_parent(item.Wc, q, mat_q);
        compare(idx, mat_r, mat_q);
      }
    }
  }

  lap("4 field-subgroup symmetry check");

  // Build quick lookup from (q_p, iw) to index in local solved_omega
  std::vector<long> local_idx(nq_p * nh, -1);
  for (size_t i = 0; i < solved_omega.size(); ++i)
    local_idx[solved_omega[i].q_p * nh + solved_omega[i].iw] = long(i);

  // Step 5a: Scatter static HSEX dWc0_qPQ (iw == 0)
  auto& wc = ops.dWc0_qPQ.emplace(make_distributed_array<nda::array<ComplexType, 3>>(
      comm, utils::lr_aux_kernel_pgrid(ranks), {nk, n, n}));
  {
    using namespace field_W_detail;
    auto wc_tiles = tiles(comm, wc.origin()[0], wc.local_shape()[0],
                          wc.origin()[1], wc.local_shape()[1],
                          wc.origin()[2], wc.local_shape()[2]);
    exchange msg(ranks);
    msg.reserve(comm, [&](long r) {
      long count = 0;
      const long q0 = wc_tiles(r, 0), q1 = q0 + wc_tiles(r, 1);
      const long blk = wc_tiles(r, 3) * wc_tiles(r, 5);
      for (long q_full = q0; q_full < q1; ++q_full)
        if (owner[parent_stars.q.slot[q_full] * nh] == rank) count += blk;
      return count;
    });
    for (long r = 0; r < ranks; ++r) {
      long off = msg.sd[r];
      const long q0 = wc_tiles(r, 0), q1 = q0 + wc_tiles(r, 1);
      const long p0 = wc_tiles(r, 2), np = wc_tiles(r, 3);
      const long r0 = wc_tiles(r, 4), nq_l = wc_tiles(r, 5);
      for (long q_full = q0; q_full < q1; ++q_full) {
        const long qp = parent_stars.q.slot[q_full];
        if (owner[qp * nh] != rank) continue;
        auto const& src = solved_omega[local_idx[qp * nh]].Wc;
        for (long a = 0; a < np; ++a)
          for (long b = 0; b < nq_l; ++b)
            msg.send[off++] = image_parent_elem(src, q_full, p0 + a, r0 + b);
      }
    }
    msg.run(comm);
    std::vector<long> roff(ranks);
    for (long r = 0; r < ranks; ++r) roff[r] = msg.rd[r];
    const long my_q0 = wc.origin()[0], my_nq = wc.local_shape()[0];
    const long blk = wc.local_shape()[1] * wc.local_shape()[2];
    for (long j = 0; j < my_nq; ++j) {
      const long q_full = my_q0 + j;
      const long r_src = owner[parent_stars.q.slot[q_full] * nh];
      std::copy_n(msg.recv.data() + roff[r_src], blk, wc.local()(j, nda::ellipsis{}).data());
      roff[r_src] += blk;
    }
  }

  lap("5a scatter of the static HSEX dWc0");

  // Step 5b: Scatter the representative W(iω) of a star set in bounded frequency waves, for the field stars and, if
  // given, the parent stars' operands (whose representatives are the parent IBZ q, so every image is the identity).
  // The target is the frequency layout of `cache` (lr_w_irrep_cache::frequency_W, where lr_setup reads W_full) if the
  // cache is given and that layout applies, else the q-distributed dW_full_wqPQ of the operands.
  using solvers::lr_w_irrep_cache;
  // The send and receive buffers are kept (their capacity) over all waves of both star sets, not built and page-faulted
  // in every wave
  field_W_detail::exchange msg(ranks);
  auto scatter_full_W = [&](lr_field_stars const& stars_t, lr_W_operands& ops_t, lr_w_irrep_cache* cache)
      -> lr_W_operands::dArr_4D_t& {
    const long nr_t = stars_t.q.representatives.size();
    const bool frequency = cache && lr_w_irrep_cache::frequency_layout(ranks, nh, nr_t);
    auto make_q_dist = [&]() -> lr_W_operands::dArr_4D_t& {
      auto [grid, bs] = utils::lr_W_tau_local_dist(ranks, nh, nr_t, n);
      auto& W = ops_t.dW_full_wqPQ.emplace(make_distributed_array<nda::array<ComplexType, 4>>(comm, grid, {nh, nr_t, n, n}, bs));
      utils::check(W.local_shape()[0] == nh, "field W parent B3: split frequency axis");
      return W;
    };
    auto& full = frequency
        ? cache->frequency_W.emplace(lr_w_irrep_cache::frequency_buffer(std::addressof(comm), {nh, nr_t, n, n}, thc_for_fft,
                                                                        stars_t.q.representatives))
        : make_q_dist();
    {
      using namespace field_W_detail;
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
      // matrices (iw, q_rep) it owns and the elements it sends
      double t_phase[3] = {0, 0, 0}, t_mark = MPI_Wtime();
      auto phase = [&](int i) { const double now = MPI_Wtime(); t_phase[i] += now - t_mark; t_mark = now; };
      long sent[2] = {0, 0};
      for (long iw = 0; iw < nh; ++iw)
        for (long slot = 0; slot < nr_t; ++slot)
          if (owner[parent_stars.q.slot[stars_t.q.representatives[slot]] * nh + iw] == rank) ++sent[0];
      for (long iw0 = 0; iw0 < nh; iw0 += iw_batch) {
        const long iw1 = std::min(nh, iw0 + iw_batch);
        msg.reserve(comm, [&](long r) {
          long count = 0;
          const long s0 = full_tiles(r, 0), s1 = s0 + full_tiles(r, 1);
          const long rblk = full_tiles(r, 3) * full_tiles(r, 5);
          const long w0 = std::max(iw0, w_tiles(r, 0)), w1 = std::min(iw1, w_tiles(r, 0) + w_tiles(r, 1));
          for (long iw = w0; iw < w1; ++iw)
            for (long slot = s0; slot < s1; ++slot) {
              const long q_rep = stars_t.q.representatives[slot];
              if (owner[parent_stars.q.slot[q_rep] * nh + iw] == rank) count += rblk;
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
              const long q_rep = stars_t.q.representatives[slot];
              const long qp = parent_stars.q.slot[q_rep];
              if (owner[qp * nh + iw] != rank) continue;
              auto const& src = solved_omega[local_idx[qp * nh + iw]].Wc;
              for (long a = 0; a < np; ++a)
                for (long b = 0; b < nq_l; ++b)
                  msg.send[off++] = image_parent_elem(src, q_rep, p0 + a, r0 + b);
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
            const long q_rep = stars_t.q.representatives[my_s0 + j];
            const long r_src = owner[parent_stars.q.slot[q_rep] * nh + iw];
            std::copy_n(msg.recv.data() + roff[r_src], blk, full.local()(iw - my_w0, j, nda::ellipsis{}).data());
            roff[r_src] += blk;
          }
        phase(2);
      }
      long sent_max[2] = {sent[0], sent[1]};
      comm.all_reduce_in_place_n(sent_max, 2, mpi3::max<>{});
      comm.all_reduce_in_place_n(sent, 2, std::plus<>{});
      app_log(2, "field_ibz: parent B3 step 5b {} reps (rank 0): pack {:.3f}, exchange {:.3f}, unpack {:.3f} s; "
                 "source matrices per rank max {} mean {:.1f}; sent per rank max {:.3f} mean {:.3f} GiB",
              nr_t, t_phase[0], t_phase[1], t_phase[2], sent_max[0], double(sent[0]) / ranks,
              sent_max[1] * 16.0 / (1L << 30), sent[1] * 16.0 / ranks / (1L << 30));
      app_log(2, "field_ibz: W_full of {} reps on the {} layout", nr_t, frequency ? "frequency" : "q-distributed");
    }
    return full;
  };
  auto& field_full = scatter_full_W(field_stars, ops, field_cache);
  auto* parent_full = parent_ops ? &scatter_full_W(parent_stars, *parent_ops, parent_cache) : nullptr;

  lap("5b scatter of W_full (field + parent stars)");

  // Free solved_omega immediately before adding bare Z(q_rep)
  solved_omega.clear();
  solved_omega.shrink_to_fit();

  // Step 6: Add bare Z(q_rep) in place, for each star set
  auto add_bare_Z = [&](lr_field_stars const& stars_t, lr_W_operands::dArr_4D_t& full) {
    const long nw_loc = full.local_shape()[0], nq_loc = full.local_shape()[1];
    // 1. Z(q_rep)[P tile, Q tile] of the local representatives, one collective gather per parent IBZ q
    std::vector<long> q_list(nq_loc);
    for (long j = 0; j < nq_loc; ++j) q_list[j] = stars_t.q.representatives[full.origin()[1] + j];
    nda::array<ComplexType, 3> Z_tiles(nq_loc, full.local_shape()[2], full.local_shape()[3]);
    thc_for_fft.fill_Z_tiles(q_list, full.local_range(2), full.local_range(3), Z_tiles);
    // 2. W(iw, q, P, Q) += Z(q)(P, Q)
    for (long iw = 0; iw < nw_loc; ++iw)
      for (long j = 0; j < nq_loc; ++j)
        full.local()(iw, j, nda::ellipsis{}) += Z_tiles(j, nda::ellipsis{});
  };
  add_bare_Z(field_stars, field_full);
  if (parent_full) add_bare_Z(parent_stars, *parent_full);
  lap("6 bare Z");

  app_log(2, "field_ibz: parent B3 equilibrium W complete in {:.3f} s, {} parent -> {} field reps, HSEX ε⁻¹(iν=0) = {:.9f}",
          MPI_Wtime() - start, nq_p, nr, ops.hsex_head_factor);
}

/// Path A entry point: unfolded full-BZ THC + symmetry-reduced parent THC.
inline void stream_field_W_from_parent(
    auto& mpi, thc_reader_t& thc, thc_reader_t& parent_thc,
    imag_axes_ft::IAFT const& ft, auto const& G_tau,
    lr_field_stars& field_stars, mf::parent_symmetry_t const& parent_group,
    lr_W_inputs& input, auto compare) {
  auto valid = validate_parent_thc_for_field_W(mpi, thc, parent_thc, G_tau, parent_group);
  auto& full_mf = *thc.MF();
  const long nt = G_tau.local().extent(0), ns = G_tau.local().extent(1), nb = G_tau.local().extent(3);
  const long nk_p = valid.k_to_full.size();
  auto small = math::shm::make_shared_array<nda::array_view<ComplexType, 5>>(mpi, {nt, ns, nk_p, nb, nb});
  for (long t = mpi.node_comm.rank(); t < nt; t += mpi.node_comm.size())
    for (long s = 0; s < ns; ++s)
      for (long j = 0; j < nk_p; ++j)
        small.local()(t, s, j, nda::ellipsis{}) = G_tau.local()(t, s, valid.k_to_full[j], nda::ellipsis{});
  small.node_sync();

  auto chi = thc.basis_bar_head();
  assemble_field_W_from_parent_B3(
      mpi, parent_thc, ft, small.local(), valid.parent_stars, field_stars, full_mf, thc, input,
      [&](long q_full) { return chi(q_full, nda::range::all); },
      compare);
}
} // namespace methods
