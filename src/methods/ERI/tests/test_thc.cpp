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


#undef NDEBUG


#include "catch2/catch.hpp"
#include <complex>
#include <filesystem>
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <set>
#include <sstream>
#include <vector>
#include "stdio.h"

#include "configuration.hpp"
#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"
#include "mpi3/shared_communicator.hpp"
#include "utilities/mpi_context.h"

#include "IO/AppAbort.hpp"
#include "IO/app_loggers.h"
#include "spdlog/sinks/ostream_sink.h"
#include <map>
#include "utilities/test_common.hpp"

#include "h5/h5.hpp"
#include "nda/nda.hpp"
#include "nda/blas.hpp"
#include "nda/linalg.hpp"
#include "nda/h5.hpp"

#include "mean_field/MF.hpp"
#include "mean_field/default_MF.hpp"
#include "mean_field/qe/qe_readonly.hpp"
#include "grids/g_grids.hpp"
#include "methods/ERI/eri_utils.hpp"
#include "methods/ERI/thc.h"
#include "methods/ERI/thc_reader_t.hpp"
#include "methods/ERI/little_group_basis.hpp"
#include "methods/ERI/cholesky.h"
#include "methods/tests/test_common.hpp"
#include "utilities/freemem.h"
#include "numerics/fft/fft_kR.hpp"

namespace bdft_tests
{

namespace detail
{

  auto eval_V_thc = [](auto const& Xa, auto const& Xb, auto const& Xc, auto const& Xd, auto const& Vuv)
  {
    long na = Xa.extent(0);
    long nb = Xb.extent(0);
    long nc = Xc.extent(0);
    long nd = Xd.extent(0);
    long nu = Xa.extent(1);
    nda::array<ComplexType,2> Xabu(na*nb,nu);
    nda::array<ComplexType,2> Yabv(na*nb,nu);
    nda::array<ComplexType,2> V(na*nb,nc*nd);
    Xabu() = ComplexType(0.0);
    Yabv() = ComplexType(0.0);
    V() = ComplexType(0.0);

    // Pabu = conj(X(a,u)) * X(b,u)
    for( long u=0; u<nu; u++ )
      for( long a=0, ab=0; a<na; a++ )
        for( long b=0; b<nb; b++, ab++ )
          Xabu(ab,u) = std::conj(Xa(a,u)) * Xb(b,u);
    nda::blas::gemm(Xabu,Vuv,Yabv);
    if(na*nb != nc*nd)
      Xabu = nda::array<ComplexType,2>(nc*nd,nu);
    for( long u=0; u<nu; u++ )
      for( long d=0, dc=0; d<nd; d++ )
        for( long c=0; c<nc; c++, dc++ )
          Xabu(dc,u) = Xd(d,u) * std::conj(Xc(c,u));
    nda::blas::gemm(Yabv,nda::transpose(Xabu),V);
    return V;
  };

#if defined(ENABLE_DEVICE)
  auto max_diff_thc = [](auto& comm, mf::MF& mf, 
                         auto const& dX1a, auto const& dX1b, auto const& dL1, 
                         auto const& dX2a, auto const& dX2b, auto const& dL2) 
  {
    auto all = nda::range::all;
    long nkpts = mf.nkpts();
    double e_g = 0.0, mx_g=0.0;
    
    nda::array<ComplexType, 4> X1a(dX1a.global_shape());
    nda::array<ComplexType, 4> X1b(dX1b.global_shape());
    nda::array<ComplexType, 3> L1(dL1.global_shape());
      
    math::nda::gather(0,dX1a,std::addressof(X1a));
    comm.broadcast_n(X1a.data(),X1a.size(),0);

    math::nda::gather(0,dX1b,std::addressof(X1b));
    comm.broadcast_n(X1b.data(),X1b.size(),0);

    math::nda::gather(0,dL1,std::addressof(L1));
    comm.broadcast_n(L1.data(),L1.size(),0);

    nda::array<ComplexType, 4> X2a(dX2a.global_shape());
    nda::array<ComplexType, 4> X2b(dX2b.global_shape());
    nda::array<ComplexType, 3> L2(dL2.global_shape());
      
    math::nda::gather(0,dX2a,std::addressof(X2a));
    comm.broadcast_n(X2a.data(),X2a.size(),0);

    math::nda::gather(0,dX2b,std::addressof(X2b));
    comm.broadcast_n(X2b.data(),X2b.size(),0);

    math::nda::gather(0,dL2,std::addressof(L2));
    comm.broadcast_n(L2.data(),L2.size(),0);

    long n1 = X1a.extent(2);;
    long n2 = X1b.extent(2);;

    utils::check(n1 == X2a.extent(2), "Size mismatch.");
    utils::check(n2 == X2b.extent(2), "Size mismatch.");

    if(comm.root()) {
      for(long q=0; q<mf.nqpts_ibz(); q++) {
        double e = 0.0, mx=0.0;
        for(long k1=0; k1<nkpts; k1++) 
          for(long k2=0; k2<nkpts; k2++) {
            //long k1=0, k2=0;
            long k1p = mf.qk_to_k2(q,k1);
            long k2p = mf.qk_to_k2(q,k2);
            auto V1 = detail::eval_V_thc(X1a(0,k1,all,all),X1b(0,k1p,all,all),X1b(0,k2p,all,all),X1a(0,k2,all,all),L1(q,all,all));
            auto V2 = detail::eval_V_thc(X2a(0,k1,all,all),X2b(0,k1p,all,all),X2b(0,k2p,all,all),X2a(0,k2,all,all),L2(q,all,all));
            for(int ab=0; ab<n1*n2; ++ab)
              for(int dc=0; dc<n1*n2; ++dc) {
                auto dV = std::abs(V1(ab,dc)-V2(ab,dc));
                e += dV;
                e_g += dV; 
                mx = std::max(mx,dV);
                mx_g = std::max(mx_g,dV);
              }
          }
        app_log(3, "q:{}, ME:{}, Max:{}",q,e/(double(n1*n2*n2*n1*nkpts*nkpts)),mx);
      }
      e_g /= double(n1*n2*n2*n1*nkpts*nkpts*mf.nqpts_ibz());
    }
    comm.broadcast_n(&e_g,1);
    comm.broadcast_n(&mx_g,1);
    return std::make_tuple(e_g,mx_g);
  };
#endif
}

using utils::VALUE_EQUAL;
using utils::ARRAY_EQUAL;
namespace mpi3 = boost::mpi3;
using methods::make_thc_ptree;

TEST_CASE("thc_intpts_ibz", "[methods]")
{
  auto& mpi = utils::make_unit_test_mpi_context();

  auto mf = mf::default_MF(mpi, "qe_lih222_sym");

  // standard cutoff
  {
    methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho(),1,1024,1e-4,1));
    auto [ri_ibz,Xa0,Xb0] = thc.interpolating_points<HOST_MEMORY>();
  }

  // test reduced cutoff
  {
    methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho()*0.3,1,1024,1e-4,1));
    auto [ri_ibz,Xa0,Xb0] = thc.interpolating_points<HOST_MEMORY>();
  }     

#if defined(ENABLE_DEVICE)
  // standard cutoff
  { 
    methods::thc thc(std::addressof(mf),mpi,make_thc_ptree(mf.ecutrho(),1,1024,1e-4,1));
    auto [ri_ibz_u,Xau,Xbu] = thc.interpolating_points<UNIFIED_MEMORY>();
  }
  
  // test reduced cutoff
  { 
    methods::thc thc(std::addressof(mf),mpi,make_thc_ptree(mf.ecutrho()*0.3,1,1024,1e-4,1));
    auto [ri_ibz_u,Xau,Xbu] = thc.interpolating_points<UNIFIED_MEMORY>();
  }
#endif

}

// Pivot selection and interpolating vectors of exclude_unprotected_pairs with a k-dependent protected count
// (keep_multiplets), against a brute-force construction from the orbitals of every full-BZ k in which the pairs
// (a at k, b at k) with a >= N_P(k) and b >= N_P(k) are removed. N_P(k) comes from the test's own gap search.
//  - pivots: the greedy Cholesky of the brute-force metric M(r,r') replayed on the returned points; each chosen point
//    (each new orbit for orbit_closed) must hold the largest residual;
//  - zeta(q = Gamma): C zeta = Z with C_uv = M(r_u,r_v), Z_u(r) = M(r_u,r), up to the FFT normalization.
// Control: the same two checks with one protected count at every k must fail.
TEST_CASE("thc_exclude_pairs_k_dependent", "[methods]")
{
  decltype(nda::range::all) all;
  auto& mpi = utils::make_unit_test_mpi_context();
  if(mpi->comm.size() > 1) return;   // the brute-force arrays are compared on one rank (ctest: _exclude_pairs_np1)

  // The orbit_closed case runs isdf_pivot_symmetry, whose fit rotates the IBZ orbitals while the brute force reads
  // those of every k: they differ by the symmetry breaking of the QE run, hence the looser zeta bound (measured 1.3e-5,
  // and 0.27 with a uniform count). Its thresh is tighter so that the pivot set depends on the protected count.
  struct case_t { std::string src, selection; bool isdf_sym; double thresh, zeta_tol; };
  for(auto const& [src, selection, isdf_sym, thresh, zeta_tol] : {
        case_t{"qe_si333_sym", "cholesky", false, 1e-3, 1e-6},
        case_t{"qe_si333_sym", "orbit_closed", true, 1e-5, 1e-4},
        case_t{"qe_lih222", "cholesky", false, 1e-3, 1e-6}}) {
    auto [outdir, prefix] = utils::utest_filename(src);
    ptree mf_pt;
    mf_pt.put("prefix", prefix);
    mf_pt.put("outdir", outdir);
    mf_pt.put("filetype", "xml");
    mf_pt.put("keep_multiplets", true);
    auto mf = mf::make_MF(mpi, mf_pt, "qe");
    long const nk = mf.nkpts(), nb = mf.nbnd();
    auto eig = mf.eigval();

    // smallest protected request whose whole-multiplet count differs between k-points, and that count per k
    auto protected_count = [&](long n, long k) {
      long m = n, nb_k = mf.nbnd_k(int(k));
      while(m < nb_k and std::abs(eig(0,k,m) - eig(0,k,m-1)) < 1e-4) ++m;
      return m;
    };
    long n_req = -1;
    nda::array<long,1> n_p(nk);
    for(long n=2; n<nb and n_req<0; ++n) {
      bool usable = true;
      for(long k=0; k<nk; ++k) {
        usable = usable and n <= mf.nbnd_k(int(k));
        if(usable) n_p(k) = protected_count(n, k);
      }
      if(usable and *std::min_element(n_p.begin(), n_p.end()) != *std::max_element(n_p.begin(), n_p.end()) and
         *std::min_element(n_p.begin(), n_p.end()) < nb) n_req = n;
    }
    REQUIRE(n_req > 0);

    auto pt = make_thc_ptree(mf.ecutrho(), 1, 1024, thresh, 1);
    pt.put("nbnd_protected", n_req);
    pt.put("band_weights", false);
    pt.put("pivot_selection", selection);
    pt.put("isdf_pivot_symmetry", isdf_sym);
    if(isdf_sym) {   // required by isdf_pivot_symmetry
      pt.put("ecut_center", "q");
      pt.put("use_fft_kR", true);
    }
    methods::thc thc(std::addressof(mf), *mpi, pt);
    auto [ri, Xa, Xb] = thc.interpolating_points<HOST_MEMORY>(0, -1);
    auto Zg = thc.evaluate_isdf_only<HOST_MEMORY>(ri, Xa, Xb);
    long const np = ri.size();

    auto mesh = thc.get_fft_mesh();
    for(int d=0; d<3; ++d) REQUIRE(mesh(d) == mf.fft_grid_dim()(d));
    long const nnr = mesh(0)*mesh(1)*mesh(2);
    std::vector<nda::array<ComplexType,2>> U;
    for(long k=0; k<nk; ++k) {
      U.emplace_back(nb, nnr);
      mf.get_orbital_set('r', 0, int(k), nda::range(nb), U.back());
      for(long b=mf.nbnd_k(int(k)); b<nb; ++b) U.back()(b,all) = ComplexType(0.0);
    }

    // brute-force columns M(.,p) of the pivots and the diagonal, with the tail of k starting at first_tail(k)
    auto metric = [&](nda::array<long,1> const& first_tail) {
      auto M = nda::array<double,2>::zeros({np, nnr});
      auto D = nda::array<double,1>::zeros({nnr});
      nda::array<ComplexType,1> P(nnr), Pt(nnr);
      for(long k=0; k<nk; ++k) {
        long const t = first_tail(k);
        for(long r=0; r<nnr; ++r) {
          double n = 0.0, nt = 0.0;
          for(long a=0; a<nb; ++a) {
            double const w = std::norm(U[k](a,r));
            n += w;
            if(a >= t) nt += w;
          }
          D(r) += n*n - nt*nt;
        }
        for(long u=0; u<np; ++u) {
          P() = ComplexType(0.0);
          Pt() = ComplexType(0.0);
          for(long a=0; a<nb; ++a) {
            ComplexType const c = std::conj(U[k](a,ri(u)));
            for(long r=0; r<nnr; ++r) P(r) += c*U[k](a,r);
            if(a >= t) for(long r=0; r<nnr; ++r) Pt(r) += c*U[k](a,r);
          }
          for(long r=0; r<nnr; ++r) M(u,r) += std::norm(P(r)) - std::norm(Pt(r));
        }
      }
      // normalisation of the thc metric (Znorm^4 of the weighted orbitals), to compare with thresh
      M() /= double(nb*nb*nk);
      D() /= double(nb*nb*nk);
      return std::make_pair(std::move(M), std::move(D));
    };

    // Greedy replay of the pivot search on (M, D): largest 1 - D(chosen)/max D over the steps.
    //  cholesky: the points are chosen in the order returned.
    //  orbit_closed: the orbits are returned sorted by grid index, so at each step the one with the largest residual is
    //  chosen among those not yet taken; its members are taken in increasing grid index, without a vector below thresh.
    //  The last check (D <= thresh after all orbits, > thresh before the last) is its stopping rule.
    auto pivot_defect = [&](nda::array<double,2> const& M, nda::array<double,1> D) {
      nda::array<double,2> L(np, nnr);
      long nL = 0;
      double defect = 0.0;
      auto max_D = [&]() { return *std::max_element(D.begin(), D.end()); };
      nda::array<double,2> Ms = M;
      if(selection == "orbit_closed") {
        // thc searches with the group average M(r,r') = 1/|G| sum_h M(h r, h r') (and D likewise), which differs from
        // M by the symmetry breaking of the input orbitals
        auto symm = mf.symm_list();
        long const ng = symm.size();
        nda::array<long,2> img(ng, nnr);
        for(long h=0; h<ng; ++h) {
          for(long r=0; r<nnr; ++r) img(h,r) = r;
          utils::transform_r(symm[h], nda::array<long,1>::zeros({3}), mesh, img(h,all));
        }
        nda::array<double,1> Ds(nnr, 0.0);
        Ms() = 0.0;
        for(long h=0; h<ng; ++h) {
          for(long r=0; r<nnr; ++r) Ds(r) += D(img(h,r))/double(ng);
          for(long u=0; u<np; ++u) {
            auto it = std::find(ri.begin(), ri.end(), img(h,ri(u)));
            if(it == ri.end()) return 1.0;   // the points are not closed under the group
            long const v = std::distance(ri.begin(), it);
            for(long r=0; r<nnr; ++r) Ms(u,r) += M(v,img(h,r))/double(ng);
          }
        }
        D = Ds;
      }
      auto take = [&](long u) {
        long const p = ri(u);
        L(nL,all) = Ms(u,all);
        for(long v=0; v<nL; ++v) L(nL,all) -= L(v,p)*L(v,all);
        L(nL,all) /= std::sqrt(D(p));
        for(long r=0; r<nnr; ++r) D(r) -= L(nL,r)*L(nL,r);
        ++nL;
      };
      if(selection == "cholesky") {
        for(long u=0; u<np; ++u) {
          defect = std::max(defect, 1.0 - D(ri(u))/max_D());
          if(D(ri(u)) <= 0.0) return 1.0;
          take(u);
        }
        return defect;
      }
      std::vector<std::vector<long>> orbits;   // positions in ri of the members of each orbit
      std::set<long> seen;
      for(long u=0; u<np; ++u) {
        if(seen.count(ri(u))) continue;
        std::set<long> orbit;
        nda::array<long,1> img(1);
        for(auto const& op : mf.symm_list()) {
          img(0) = ri(u);
          utils::transform_r(op, nda::array<long,1>::zeros({3}), mesh, img);
          orbit.insert(img(0));
        }
        std::vector<long> members;
        for(long p : orbit) {   // increasing grid index
          auto it = std::find(ri.begin(), ri.end(), p);
          if(it == ri.end()) return 1.0;   // not closed
          members.push_back(std::distance(ri.begin(), it));
          seen.insert(p);
        }
        orbits.push_back(members);
      }
      std::vector<bool> taken(orbits.size(), false);
      for(size_t step=0; step<orbits.size(); ++step) {
        size_t best = 0;
        double D_best = -1e300;
        for(size_t o=0; o<orbits.size(); ++o)
          if(not taken[o])
            for(long u : orbits[o])
              if(D(ri(u)) > D_best) { D_best = D(ri(u)); best = o; }
        if(max_D() <= thresh) return 1.0;
        defect = std::max(defect, 1.0 - D_best/max_D());
        taken[best] = true;
        // members in increasing grid index, one below thresh gets no vector (utils::chol of the orbit block)
        for(long u : orbits[best])
          if(std::abs(D(ri(u))) > thresh) take(u);
        for(long u : orbits[best]) D(ri(u)) = 0.0;
      }
      return max_D() <= thresh ? defect : 1.0;
    };

    // largest over the IBZ q of |c z_ref - z| / |z| of the interpolating vectors, c the best complex factor per q.
    // z_ref = C^-1 Z with psi_k = e^{ik.r} u_k, F_k(u,r) = sum_a psi*_a,k(r_u) psi_a,k(r), Z(u,r) = sum_k F_k F*_{k+q}
    // over the kept pairs (both bands of the unprotected tail dropped) and C(u,v) = Z(u,r_v). thc returns the Fourier
    // components of e^{iq.r} z_ref.
    auto zeta_error = [&](nda::array<long,1> const& first_tail) {
      auto lattv = mf.lattv();
      nda::array<double,2> rvec(nnr,3);
      for(long i=0, r=0; i<mesh(0); ++i)
        for(long j=0; j<mesh(1); ++j)
          for(long k=0; k<mesh(2); ++k, ++r)
            for(int d=0; d<3; ++d)
              rvec(r,d) = double(i)/mesh(0)*lattv(0,d) + double(j)/mesh(1)*lattv(1,d) + double(k)/mesh(2)*lattv(2,d);
      auto dot_r = [&](auto const& v, long r) { return v(0)*rvec(r,0) + v(1)*rvec(r,1) + v(2)*rvec(r,2); };
      auto slots = thc.get_rho_g().gv_to_fft();   // the first G of the interpolating vectors, for either ecut_center
      auto g_rng = Zg.local_range(2);
      double err_max = 0.0;
      for(long iq=0; iq<mf.nqpts_ibz(); ++iq) {
        auto q = mf.Qpts()(iq,all);
        nda::matrix<ComplexType> Z(np, nnr);
        Z() = ComplexType(0.0);
        nda::array<ComplexType,1> P(nnr), Pt(nnr), Pq(nnr), Ptq(nnr);
        for(long k=0; k<nk; ++k) {
          long const kb = mf.qk_to_k2(int(mf.qminus()(iq)),int(k));   // kb = k + q mod G
          auto kk = mf.kpts()(k,all);
          auto kkb = mf.kpts()(kb,all);
          for(long u=0; u<np; ++u) {
            auto densities = [&](long ik, nda::array<ComplexType,1>& all_b, nda::array<ComplexType,1>& tail) {
              all_b() = ComplexType(0.0);
              tail() = ComplexType(0.0);
              for(long a=0; a<nb; ++a) {
                ComplexType const c = std::conj(U[ik](a,ri(u)));
                for(long r=0; r<nnr; ++r) all_b(r) += c*U[ik](a,r);
                if(a >= first_tail(ik)) for(long r=0; r<nnr; ++r) tail(r) += c*U[ik](a,r);
              }
            };
            densities(k, P, Pt);
            densities(kb, Pq, Ptq);
            for(long r=0; r<nnr; ++r) {
              double const a1 = dot_r(kk,r) - dot_r(kk,ri(u)), a2 = dot_r(kkb,r) - dot_r(kkb,ri(u));
              ComplexType const x = P(r)*std::polar(1.0,a1), y = Pq(r)*std::polar(1.0,a2);
              ComplexType const xt = Pt(r)*std::polar(1.0,a1), yt = Ptq(r)*std::polar(1.0,a2);
              Z(u,r) += x*std::conj(y) - xt*std::conj(yt);
            }
          }
        }
        nda::matrix<ComplexType> C(np, np);
        for(long u=0; u<np; ++u)
          for(long v=0; v<np; ++v) C(u,v) = Z(u,ri(v));
        nda::matrix<ComplexType> Cinv = nda::inverse(C);
        nda::matrix<ComplexType> zr(np, nnr);
        nda::blas::gemm(ComplexType(1.0), Cinv, Z, ComplexType(0.0), zr);
        nda::array<ComplexType,4> in(np, mesh(0), mesh(1), mesh(2)), out(np, mesh(0), mesh(1), mesh(2));
        auto in2 = nda::reshape(in, std::array<long,2>{np, nnr});
        auto out2 = nda::reshape(out, std::array<long,2>{np, nnr});
        math::nda::fft<true> F(in, out, math::fft::FFT_ESTIMATE);
        for(long u=0; u<np; ++u)
          for(long r=0; r<nnr; ++r) in2(u,r) = zr(u,r)*std::polar(1.0, dot_r(q,r));
        F.forward(in, out);
        auto z = Zg.local()(iq,all,all);
        REQUIRE(z.extent(0) == np);
        ComplexType num = 0.0;
        double den = 0.0, nrm = 0.0;
        for(long u=0; u<np; ++u)
          for(auto [j,g] : itertools::enumerate(g_rng)) {
            if(g >= slots.size()) continue;
            ComplexType const ref = out2(u,slots(g));
            num += std::conj(ref)*z(u,j);
            den += std::norm(ref);
            nrm += std::norm(z(u,j));
          }
        ComplexType const c = num/den;
        double res = 0.0;
        for(long u=0; u<np; ++u)
          for(auto [j,g] : itertools::enumerate(g_rng))
            if(g < slots.size()) res += std::norm(c*out2(u,slots(g)) - z(u,j));
        app_log(2, "thc_exclude_pairs_k_dependent: iq {} zeta error {:.3e}", iq, std::sqrt(res/nrm));
        err_max = std::max(err_max, std::sqrt(res/nrm));
      }
      return err_max;
    };

    auto [M, D] = metric(n_p);
    double const d_piv = pivot_defect(M, D);
    double const d_zeta = zeta_error(n_p);
    nda::array<long,1> uniform(nk);
    uniform() = n_req;
    auto [Mu, Du] = metric(uniform);
    double const d_piv_uni = pivot_defect(Mu, Du);
    double const d_zeta_uni = zeta_error(uniform);
    app_log(1, "thc_exclude_pairs_k_dependent: {} {} isdf_pivot_symmetry={}: nbnd_protected = {}, N_P(k) in [{}, {}], "
               "{} pivots; pivot defect {:.3e} (uniform count: {:.3e}), zeta error {:.3e} (uniform count: {:.3e})",
            src, selection, isdf_sym, n_req, *std::min_element(n_p.begin(), n_p.end()),
            *std::max_element(n_p.begin(), n_p.end()), np, d_piv, d_piv_uni, d_zeta, d_zeta_uni);
    CHECK(d_piv < 1e-5);
    CHECK(d_zeta < zeta_tol);
    CHECK(d_piv_uni > 1e-3);
    CHECK(d_zeta_uni > 1e-3);
  }
}

TEST_CASE("thc_intpts", "[methods]")
{
  auto& mpi = utils::make_unit_test_mpi_context();

  auto mf = mf::default_MF(mpi, mf::qe_source);
  int iq=mf.nqpts()-1; 

  methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho(),1));
  int npts = int(mf.nbnd())*4;
  thc.reset_timers();
  auto [ri_h,Xa0,Xb0] = thc.interpolating_points<HOST_MEMORY>(iq,npts);
  thc.print_timers();
#if defined(ENABLE_DEVICE)
  thc.reset_timers();
  auto [ri_d,Xad,Xbd] = thc.interpolating_points<DEVICE_MEMORY>(iq,npts);
  thc.print_timers();
  thc.reset_timers();
  auto [ri_u,Xau,Xbu] = thc.interpolating_points<UNIFIED_MEMORY>(iq,npts);
  thc.print_timers();
#endif
}

TEST_CASE("thc_intpts_so", "[methods]")
{
  auto& mpi = utils::make_unit_test_mpi_context();

  auto mf = mf::default_MF(mpi, "qe_GaAs222_so", mf::h5_input_type);

  methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho()*0.3,8,1024,1e-5));
  thc.reset_timers();
  auto [ri_h,Xa0,Xb0] = thc.interpolating_points<HOST_MEMORY>();
  thc.print_timers();
#if defined(ENABLE_DEVICE)
  thc.reset_timers();
  auto [ri_d,Xad,Xbd] = thc.interpolating_points<DEVICE_MEMORY>();
  thc.print_timers();
  thc.reset_timers();
  auto [ri_u,Xau,Xbu] = thc.interpolating_points<UNIFIED_MEMORY>();
  thc.print_timers();
#endif
}

TEST_CASE("thc_rotated_basis", "[methods]")
{
  decltype(nda::range::all) all;
  auto& mpi = utils::make_unit_test_mpi_context();

  auto mf = mf::default_MF(mpi, mf::qe_source);
  long nspin= mf.nspin();
  long nkpts = mf.nkpts();
  long nbnd = mf.nbnd();
  long nocc = nbnd/2; 
  nda::range a_rng(nocc);
  nda::range b_rng(nbnd);

  nda::array<ComplexType,4> C_skai(nspin,nkpts,nocc,nbnd);
  C_skai() = ComplexType(0.0);
  for(int is=0; is<nspin; is++)
   for(int ik=0; ik<nkpts; ik++)
    for(int ia=0; ia<nocc; ia++)
      C_skai(is,ik,ia,ia) = ComplexType(1.0);

  {
    // change to block=8, and sclae ecut by 0.3 after simple test passes
    methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho()*0.3,8,1024,1e-5));
    nda::array<ComplexType,2> V_r;
    nda::array<ComplexType,4> V_f(nocc,nbnd,nocc,nbnd);

    {

      auto [ri_r,Xa_r,Xb_r] = thc.interpolating_points<HOST_MEMORY>(C_skai,0,-1);
      auto Muv_r = thc.evaluate<HOST_MEMORY>(ri_r,C_skai,Xa_r,*Xb_r);

      auto const& L = std::get<0>(Muv_r);
      nda::array<ComplexType, 4> Xa(Xa_r.global_shape());
      nda::array<ComplexType, 4> Xb(Xb_r->global_shape());
      nda::array<ComplexType, 3> Vuv(L.global_shape());

      math::nda::gather(0,Xa_r,std::addressof(Xa));
      mpi->comm.broadcast_n(Xa.data(),Xa.size(),0);

      math::nda::gather(0,*Xb_r,std::addressof(Xb));
      mpi->comm.broadcast_n(Xb.data(),Xb.size(),0);

      math::nda::gather(0,L,std::addressof(Vuv));
      mpi->comm.broadcast_n(Vuv.data(),Vuv.size(),0);

      auto [ri_f,Xa_f,Xb_f] = thc.interpolating_points<HOST_MEMORY>(0,-1);
      auto Muv_f = thc.evaluate<HOST_MEMORY>(ri_f,Xa_f,Xb_f);

      auto const& Lf = std::get<0>(Muv_f);
      nda::array<ComplexType, 4> Xa_(Xa_f.global_shape());
      nda::array<ComplexType, 3> Vuv_(Lf.global_shape());
      math::nda::gather(0,Xa_f,std::addressof(Xa_));
      mpi->comm.broadcast_n(Xa_.data(),Xa_.size(),0);

      math::nda::gather(0,Lf,std::addressof(Vuv_));
      mpi->comm.broadcast_n(Vuv_.data(),Vuv_.size(),0);

      for(long q=0; q<mf.nqpts_ibz(); q++) {
        double e = 0.0, mx=0.0;
        for(long k1=0; k1<nkpts; k1++) {
        for(long k2=0; k2<nkpts; k2++) {
          //long k1=0, k2=0;
          long k1p = mf.qk_to_k2(q,k1);
          long k2p = mf.qk_to_k2(q,k2);
          V_r = detail::eval_V_thc(Xa(0,k1,all,all),Xb(0,k1p,all,all),Xb(0,k2p,all,all),Xa(0,k2,all,all),Vuv(q,all,all));
          auto Vt_f = detail::eval_V_thc(Xa_(0,k1,all,all),Xa_(0,k1p,all,all),Xa_(0,k2p,all,all),Xa_(0,k2,all,all),Vuv_(q,all,all));
          auto Vr = nda::reshape(V_r,std::array<long,4>{nocc,nbnd,nocc,nbnd});
          auto Vtf = nda::reshape(Vt_f,std::array<long,4>{nbnd,nbnd,nbnd,nbnd});
          // rotate Vtf, really simple for now
          V_f() = ComplexType(0.0);
          for(int a=0; a<nocc; ++a)
          for(int d=0; d<nocc; ++d) 
          for(int i=0; i<nbnd; ++i)
          for(int l=0; l<nbnd; ++l) 
          for(int b=0; b<nbnd; ++b)
          for(int c=0; c<nbnd; ++c) 
            V_f(a,b,d,c) += std::conj(C_skai(0,k1,a,i)) * Vtf(i,b,l,c) * C_skai(0,k2,d,l);
   
          for(int a=0; a<nocc; ++a)
          for(int b=0; b<nbnd; ++b)
          for(int d=0; d<nocc; ++d) 
          for(int c=0; c<nbnd; ++c) { 
            e += std::abs(Vr(a,b,d,c)-V_f(a,b,d,c));
            mx = std::max(mx,std::abs(Vr(a,b,d,c)-V_f(a,b,d,c)));
          }
        }
        }
        app_log(2, "q:{}, ME:{}, Max:{}",q,e/(double(nocc*nocc*nbnd*nbnd*nkpts*nkpts)),mx);
      }
    }
  }

}

TEST_CASE("thc_intpts_pyscf", "[methods]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, mf::pyscf_source);

  methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho(),1));
  int npts = int(mf.nbnd())*4;
  auto [ri,Xa,Xb] = thc.interpolating_points<HOST_MEMORY>(0,npts);
}

TEST_CASE("thc_test", "[methods]")
{
  auto& mpi = utils::make_unit_test_mpi_context();

  auto mf = mf::default_MF(mpi, mf::qe_source);
  methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho()*0.3,8,1024,1e-5));

  { // reduced cutoff
#if defined(ENABLE_DEVICE)
//    thc.reset_timers();
//    auto [ri_u,Xau,Xbu] = thc.interpolating_points<UNIFIED_MEMORY>();
//    auto Muv_u = thc.evaluate<UNIFIED_MEMORY>(ri_u,Xau,Xbu);
//    thc.print_timers();

    thc.reset_timers();
    auto [ri_d,Xad,Xbd] = thc.interpolating_points<DEVICE_MEMORY>();
    auto Muv_d = thc.evaluate<DEVICE_MEMORY>(ri_d,Xad,Xbd);
    thc.print_timers();
#else
    thc.reset_timers();
    auto [ri,Xa,Xb] = thc.interpolating_points<HOST_MEMORY>();
    auto Muv_h = thc.evaluate<HOST_MEMORY>(ri,Xa,Xb);
    thc.print_timers();
#endif
  }
}

TEST_CASE("thc", "[methods]")
{
  auto& mpi = utils::make_unit_test_mpi_context();

  auto mf = mf::default_MF(mpi, mf::qe_source);

  { // standard cutoff
    methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho(),1));
    int npts = int(mf.nbnd())*4;
    auto [ri,Xa,Xb] = thc.interpolating_points<HOST_MEMORY>(0,npts);
    thc.reset_timers();
    auto Muv_h = thc.evaluate<HOST_MEMORY>(ri,Xa,Xb); 
    thc.print_timers();
#if defined(ENABLE_DEVICE)
    auto const& L_h = std::get<0>(Muv_h);
    auto [ri_u,Xau,Xbu] = thc.interpolating_points<UNIFIED_MEMORY>(0,npts);
    thc.reset_timers();
    auto Muv_u = thc.evaluate<UNIFIED_MEMORY>(ri_u,Xau,Xbu);
    thc.print_timers();
    auto const& L_u = std::get<0>(Muv_u);
    auto [avE,mxE] = detail::max_diff_thc(mpi.comm,mf,Xa,Xa,L_h,Xau,Xau,L_u);
    app_log(2, "  thc - standard cutoff [UNIFIED]: avE:{}   mxE:{}",avE,mxE);
    VALUE_EQUAL(avE,0.0);  
    VALUE_EQUAL(mxE,0.0);  

    auto [ri_d,Xad,Xbd] = thc.interpolating_points<DEVICE_MEMORY>(0,npts);
    thc.reset_timers();
    auto Muv_d = thc.evaluate<DEVICE_MEMORY>(ri_d,Xad,Xbd);
    thc.print_timers();
    auto const& L_d = std::get<0>(Muv_d);
    std::tie(avE,mxE) = detail::max_diff_thc(mpi.comm,mf,Xa,Xa,L_h,Xad,Xad,L_d);
    app_log(2, "  thc - standard cutoff [DEVICE]: avE:{}   mxE:{}",avE,mxE);
    VALUE_EQUAL(avE,0.0);
    VALUE_EQUAL(mxE,0.0);
#endif
  }

  { // reduced cutoff
    methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho()*0.3,1));
    int npts = int(mf.nbnd())*4;
    auto [ri,Xa,Xb] = thc.interpolating_points<HOST_MEMORY>(0,npts);
    thc.reset_timers();
    auto Muv_h = thc.evaluate<HOST_MEMORY>(ri,Xa,Xb);
    thc.print_timers();
#if defined(ENABLE_DEVICE)
    auto const& L_h = std::get<0>(Muv_h);
    auto [ri_u,Xau,Xbu] = thc.interpolating_points<UNIFIED_MEMORY>(0,npts);
    thc.reset_timers();
    auto Muv_u = thc.evaluate<UNIFIED_MEMORY>(ri_u,Xau,Xbu);
    thc.print_timers();
    auto const& L_u = std::get<0>(Muv_u);
    auto [avE,mxE] = detail::max_diff_thc(mpi.comm,mf,Xa,Xa,L_h,Xau,Xau,L_u);
    app_log(2, "  thc - reduced cutoff [UNIFIED]: avE:{}   mxE:{}",avE,mxE);
    VALUE_EQUAL(avE,0.0);  
    VALUE_EQUAL(mxE,0.0);  

    auto [ri_d,Xad,Xbd] = thc.interpolating_points<DEVICE_MEMORY>(0,npts);
    thc.reset_timers();
    auto Muv_d = thc.evaluate<DEVICE_MEMORY>(ri_d,Xad,Xbd);
    thc.print_timers();
    auto const& L_d = std::get<0>(Muv_d);
    std::tie(avE,mxE) = detail::max_diff_thc(mpi.comm,mf,Xa,Xa,L_h,Xad,Xad,L_d);
    app_log(2, "  thc - standard cutoff [DEVICE]: avE:{}   mxE:{}",avE,mxE);
    VALUE_EQUAL(avE,0.0);
    VALUE_EQUAL(mxE,0.0);
#endif
  }
}

TEST_CASE("thc_so", "[methods]")
{
  auto all = nda::range::all;
  auto& mpi = utils::make_unit_test_mpi_context();

  auto mf = mf::default_MF(mpi, "qe_GaAs222_so", mf::h5_input_type);

  { // standard cutoff
    methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho(),1));
    int npts = int(mf.nbnd())*4;
    auto [ri,Xa,Xb] = thc.interpolating_points<HOST_MEMORY>(0,npts);
    thc.reset_timers();
    auto Muv_h = thc.evaluate<HOST_MEMORY>(ri,Xa,Xb); 
    thc.print_timers();
#if defined(ENABLE_DEVICE)
    auto const& L_h = std::get<0>(Muv_h);
    thc.reset_timers();
    auto [ri_u,Xau,Xbu] = thc.interpolating_points<UNIFIED_MEMORY>(0,npts);
    auto Muv_u = thc.evaluate<UNIFIED_MEMORY>(ri_u,Xau,Xbu);
    thc.print_timers();
    auto const& L_u = std::get<0>(Muv_u);
    auto [avE,mxE] = detail::max_diff_thc(mpi.comm,mf,Xa,Xa,L_h,Xau,Xau,L_u);
    app_log(2, "  thc_so - standard cutoff [UNIFIED]: avE:{}   mxE:{}",avE,mxE);
    VALUE_EQUAL(avE,0.0);
    VALUE_EQUAL(mxE,0.0);

    auto [ri_d,Xad,Xbd] = thc.interpolating_points<DEVICE_MEMORY>(0,npts);
    thc.reset_timers();
    auto Muv_d = thc.evaluate<DEVICE_MEMORY>(ri_d,Xad,Xbd);
    thc.print_timers();
    auto const& L_d = std::get<0>(Muv_d);
    std::tie(avE,mxE) = detail::max_diff_thc(mpi.comm,mf,Xa,Xa,L_h,Xad,Xad,L_d);
    app_log(2, "  thc_so - standard cutoff [DEVICE]: avE:{}   mxE:{}",avE,mxE);
    VALUE_EQUAL(avE,0.0);
    VALUE_EQUAL(mxE,0.0);
#endif
  }

  { // reduced cutoff
    methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho()*0.3,1));
    int npts = int(mf.nbnd())*4;
    thc.reset_timers();
    auto [ri,Xa,Xb] = thc.interpolating_points<HOST_MEMORY>(0,npts);
    auto Muv_h = thc.evaluate<HOST_MEMORY>(ri,Xa,Xb);
    thc.print_timers();
#if defined(ENABLE_DEVICE)
    auto const& L_h = std::get<0>(Muv_h);
    thc.reset_timers();
    auto [ri_u,Xau,Xbu] = thc.interpolating_points<UNIFIED_MEMORY>(0,npts);
    auto Muv_u = thc.evaluate<UNIFIED_MEMORY>(ri_u,Xau,Xbu);
    thc.print_timers();
    auto const& L_u = std::get<0>(Muv_u);
    auto [avE,mxE] = detail::max_diff_thc(mpi.comm,mf,Xa,Xa,L_h,Xau,Xau,L_u);
    app_log(2, "  thc_so - reduced cutoff [UNIFIED]: avE:{}   mxE:{}",avE,mxE);
    VALUE_EQUAL(avE,0.0);
    VALUE_EQUAL(mxE,0.0);

    thc.reset_timers();
    auto [ri_d,Xad,Xbd] = thc.interpolating_points<DEVICE_MEMORY>(0,npts);
    auto Muv_d = thc.evaluate<DEVICE_MEMORY>(ri_d,Xad,Xbd);
    thc.print_timers();
    auto const& L_d = std::get<0>(Muv_d);
    std::tie(avE,mxE) = detail::max_diff_thc(mpi.comm,mf,Xa,Xa,L_h,Xad,Xad,L_d);
    app_log(2, "  thc_so - reduced cutoff [DEVICE]: avE:{}   mxE:{}",avE,mxE);
    VALUE_EQUAL(avE,0.0);
    VALUE_EQUAL(mxE,0.0);
#endif
  }

  { // compare against cholesky
    methods::cholesky chol(std::addressof(mf), *mpi, methods::make_chol_ptree(1e-6,mf.ecutrho()));
    // make check with larger block size
    methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho(),1,1024,1e-6));

    auto nspin = mf.nspin_in_basis();
    auto npol  = mf.npol_in_basis();
    auto nkpts = mf.nkpts();
    auto nbnd  = mf.nbnd();

    // interpolating points
    auto [ri,dXa,dXb] = thc.interpolating_points<HOST_MEMORY>();

    // interpolating vectors
    auto Muv = thc.evaluate<HOST_MEMORY>(ri,dXa,dXb);

    auto const& dVuv = std::get<0>(Muv);
    nda::array<ComplexType, 4> Xa(dXa.global_shape());
    nda::array<ComplexType, 3> Vuv(dVuv.global_shape());

    math::nda::gather(0,dXa,std::addressof(Xa));
    mpi->comm.broadcast_n(Xa.data(),Xa.size(),0);

    math::nda::gather(0,dVuv,std::addressof(Vuv));
    mpi->comm.broadcast_n(Vuv.data(),Vuv.size(),0);

    nda::array<ComplexType,2> V1;
    nda::array<ComplexType,2> V2(nbnd*nbnd,nbnd*nbnd);
    nda::array<ComplexType,5> L;
  
    for(long q=0; q<mf.nqpts_ibz(); q++) 
    { 
      app_log(0,"\nCholesky q:{}",q);
      auto dL = chol.evaluate<HOST_MEMORY>(q);
      utils::check( dL.global_shape()[1] == nspin*npol, "Shape mismatch.");
      L.resize(dL.global_shape());
      math::nda::gather(0,dL,std::addressof(L));
      mpi->comm.broadcast_n(L.data(),L.size(),0);
      auto L4d = nda::reshape(L,std::array<long,4>{L.extent(0),L.extent(1),L.extent(2),nbnd*nbnd});
      L4d() = nda::conj(L4d);

      double e = 0.0, mx=0.0;
      for(long k1=0, k12=0; k1<nkpts; k1++) {
      for(long k2=0; k2<nkpts; k2++, k12++) {
        if( k12%mpi->comm.size() != mpi->comm.rank() ) continue;
        //long k1=0, k2=0;
        long k1p = mf.qk_to_k2(q,k1);
        long k2p = mf.qk_to_k2(q,k2);
        for(int pp=0; pp<npol*npol; pp++) {
          int p1 = pp/npol;
          int p2 = pp%npol;
          V1 = detail::eval_V_thc(Xa(p1,k1,all,all),Xa(p1,k1p,all,all),Xa(p2,k2p,all,all),Xa(p2,k2,all,all),Vuv(q,all,all));
        // (ab,dc) = sum_n L(n,isp,k1,a,b) * conj( L(n,isp,k2,dc) )
          nda::blas::gemm(ComplexType(1.0),nda::dagger(L4d(all,p1,k1,all)),L4d(all,p2,k2,all),
                          ComplexType(0.0),V2); 
          for(int ab=0; ab<nbnd*nbnd; ++ab) {
            for(int dc=0; dc<nbnd*nbnd; ++dc) {
              e += std::abs(V1(ab,dc)-V2(ab,dc));
              mx = std::max(mx,std::abs(V1(ab,dc)-V2(ab,dc)));
            }
          }
        }
      }
      }
      mpi->comm.all_reduce_in_place_n(&e,1,std::plus<>{});
      mpi->comm.all_reduce_in_place_n(&mx,1,boost::mpi3::max<>{});
      app_log(2, "q:{}, ME:{}, Max:{}",q,e/(double(nbnd*nbnd*nbnd*nbnd*nkpts*nkpts*npol*npol)),mx);
    }
  }
}

TEST_CASE("thc_ranges", "[methods]")
{
  auto all = nda::range::all;
  auto& mpi = utils::make_unit_test_mpi_context();

  auto mf = mf::default_MF(mpi, mf::qe_source);
  long nbnd = mf.nbnd();
  long nocc = nbnd/2;
  long nkpts = mf.nkpts();
  nda::range a_rng(nocc);
  nda::range b_rng(nbnd);

  methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho()*0.3,8,1024,1e-5));

  auto [ri_r,Xa_r,Xb_r] = thc.interpolating_points<HOST_MEMORY>(0,-1,a_rng,b_rng);
  auto Muv_r = thc.evaluate<HOST_MEMORY>(ri_r,Xa_r,Xb_r,false,a_rng,b_rng);

  { // check device implementations 
    thc.print_timers();
#if defined(ENABLE_DEVICE)
    auto const& L_h = std::get<0>(Muv_r);
    auto [ri_u,Xau,Xbu] = thc.interpolating_points<UNIFIED_MEMORY>(0,-1,a_rng,b_rng);
    auto Muv_u = thc.evaluate<UNIFIED_MEMORY>(ri_u,Xau,Xbu,false,a_rng,b_rng);
    auto const& L_u = std::get<0>(Muv_u);
    auto [avE,mxE] = detail::max_diff_thc(mpi.comm,mf,Xa_r,*Xb_r,L_h,Xau,*Xbu,L_u);
    app_log(2, "  thc_so - standard cutoff [UNIFIED]: avE:{}   mxE:{}",avE,mxE);
    VALUE_EQUAL(avE,0.0);
    VALUE_EQUAL(mxE,0.0);

    auto [ri_d,Xad,Xbd] = thc.interpolating_points<DEVICE_MEMORY>(0,-1,a_rng,b_rng);
    auto Muv_d = thc.evaluate<DEVICE_MEMORY>(ri_d,Xad,Xbd,false,a_rng,b_rng);
    auto const& L_d = std::get<0>(Muv_d);
    std::tie(avE,mxE) = detail::max_diff_thc(mpi.comm,mf,Xa_r,*Xb_r,L_h,Xad,*Xbd,L_d);
    app_log(2, "  thc_so - standard cutoff [DEVICE]: avE:{}   mxE:{}",avE,mxE);
    VALUE_EQUAL(avE,0.0);
    VALUE_EQUAL(mxE,0.0);
#endif
  }

  { // compare against full calculation  
    nda::array<ComplexType,2> V_r,V_f;


    auto const& L = std::get<0>(Muv_r);
    nda::array<ComplexType, 4> Xa(Xa_r.global_shape());
    nda::array<ComplexType, 4> Xb(Xb_r->global_shape());
    nda::array<ComplexType, 3> Vuv(L.global_shape());

    math::nda::gather(0,Xa_r,std::addressof(Xa));
    mpi->comm.broadcast_n(Xa.data(),Xa.size(),0);

    math::nda::gather(0,*Xb_r,std::addressof(Xb));
    mpi->comm.broadcast_n(Xb.data(),Xb.size(),0);

    math::nda::gather(0,L,std::addressof(Vuv));
    mpi->comm.broadcast_n(Vuv.data(),Vuv.size(),0);

    auto [ri_f,Xa_f,Xb_f] = thc.interpolating_points<HOST_MEMORY>(0,-1);
    auto Muv_f = thc.evaluate<HOST_MEMORY>(ri_f,Xa_f,Xb_f);

    auto const& Lf = std::get<0>(Muv_f);
    nda::array<ComplexType, 4> Xa_(Xa_f.global_shape());
    nda::array<ComplexType, 3> Vuv_(Lf.global_shape());
    math::nda::gather(0,Xa_f,std::addressof(Xa_));
    mpi->comm.broadcast_n(Xa_.data(),Xa_.size(),0);
      
    math::nda::gather(0,Lf,std::addressof(Vuv_));
    mpi->comm.broadcast_n(Vuv_.data(),Vuv_.size(),0);
      
    for(long q=0; q<mf.nqpts_ibz(); q++) {
      double e = 0.0, mx=0.0;
      for(long k1=0; k1<nkpts; k1++) {
      for(long k2=0; k2<nkpts; k2++) {
        //long k1=0, k2=0;
        long k1p = mf.qk_to_k2(q,k1);
        long k2p = mf.qk_to_k2(q,k2);
        V_r = detail::eval_V_thc(Xa(0,k1,all,all),Xb(0,k1p,all,all),Xb(0,k2p,all,all),Xa(0,k2,all,all),Vuv(q,all,all));
        V_f = detail::eval_V_thc(Xa_(0,k1,all,all),Xa_(0,k1p,all,all),Xa_(0,k2p,all,all),Xa_(0,k2,all,all),Vuv_(q,all,all));
        auto Vr = nda::reshape(V_r,std::array<long,4>{nocc,nbnd,nocc,nbnd});
        auto Vf = nda::reshape(V_f,std::array<long,4>{nbnd,nbnd,nbnd,nbnd});
        for(int a=0; a<nocc; ++a) 
        for(int b=0; b<nbnd; ++b) 
        for(int c=0; c<nocc; ++c) 
        for(int d=0; d<nbnd; ++d) { 
          e += std::abs(Vr(a,b,c,d)-Vf(a,b,c,d));
          mx = std::max(mx,std::abs(Vr(a,b,c,d)-Vf(a,b,c,d)));
        }
      }
      }
      app_log(2, "q:{}, ME:{}, Max:{}",q,e/(double(nocc*nocc*nbnd*nbnd*nkpts*nkpts)),mx);
    }
  }
}

TEST_CASE("thc_svd", "[methods]")
{  // no need for device test
  decltype(nda::range::all) all;
  auto& mpi = utils::make_unit_test_mpi_context();

  auto mf = mf::default_MF(mpi, mf::qe_source);

  nda::array<int,3> Np(20,mf.nqpts_ibz(),3);
  nda::array<double,2> Vp(20,1300);
  Np()=0;
  Vp()=0.0;
  long Np0;

  for(int i=10; i>=1; i-=3)
  { 
    double x(i/10.0);
    app_log(0," Reducing cutoff by x:{}",x);
    methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(x*mf.ecutrho(),8,1024,1e-4));
    auto [ri,Xa,Xb] = thc.interpolating_points<HOST_MEMORY>();
    long M = ri.extent(0); 
    Np(i,all,all) = M;
    if(i==10) Np0 = M;
    app_log(0,"  - Np: {}",M); 
    auto L = thc.evaluate<HOST_MEMORY>(ri,Xa,Xb);
    auto const& V = std::get<0>(L);
    nda::array<ComplexType, 3> X;
    if( mpi->comm.root() ) X = nda::array<ComplexType, 3>(V.global_shape());
    math::nda::gather(0,V,std::addressof(X));
    if( mpi->comm.root() ) {
      nda::matrix<ComplexType,nda::F_layout> U(M,M), Vt(M,M);
      nda::array<double,1> S(M); 
      for( auto iq : nda::range(X.extent(0)) ) { 
        utils::check(nda::lapack::gesvd(nda::transpose(X(iq,all,all)),S,U,Vt)==0, "SVD error.");
        if(iq==0)
          Vp(i,all) = S(nda::range(1300));
        for(int j=0; j<M; ++j) 
          if(std::abs(S(j)) < 1e-8) {
            Np(i,iq,0) = j;
            break;
          }
        for(int j=0; j<M; ++j) 
          if(std::abs(S(j)) < 1e-7) {
            Np(i,iq,1) = j;
            break;
          }
        for(int j=0; j<M; ++j) 
          if(std::abs(S(j)) < 1e-6) {
            Np(i,iq,2) = j;
            break;
          }
      } 
    } 
  }
  app_log(0," Np0: {}",Np0);
  for(int i=10; i>=1; i-=3)
  { 
    double x(i/10.0);
    app_log(0, "  x: {}",x);
    for( auto iq : nda::range(Np.extent(1)) ) 
      app_log(0,"    - iq: {}, Np (1e-6): {}, Np (1e-5): {}, Np (1e-4): {}",
              iq,Np(i,iq,0),Np(i,iq,1),Np(i,iq,2));
  }
  if(mpi->comm.root())
    for(int i=10; i>=1; i-=3)
      std::cout<<" Vp: " <<i <<" " <<Vp(i,all) <<std::endl <<std::endl;

}

TEST_CASE("thc_nnr_blk", "[methods]")
{ 
  // testing in serial for now!
  auto& mpi = utils::make_unit_test_mpi_context();
  
  auto mf = mf::default_MF(mpi, mf::qe_source);

  methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho()*0.3,1,
                   1024,0.1,100,1));
  int npts = int(mf.nbnd())*4;
  auto [ri,dXa,dXb] = thc.interpolating_points<HOST_MEMORY>(0,npts);
  auto [V_, chi_head, chi_bar_head, bs_corr] = thc.evaluate<HOST_MEMORY>(ri,dXa,dXb);
  REQUIRE(V_.global_shape()[1] == npts); 
  REQUIRE(V_.global_shape()[2] == npts); 

  nda::array<ComplexType, 4> Xa(dXa.global_shape());
  nda::array<ComplexType, 3> V(V_.global_shape());
  nda::array<ComplexType, 3> V2(V_.global_shape());

  for(auto nnr_blk : nda::range(2,6,2) ) {

    methods::thc thc2(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho()*0.3,1,
                     1024,0.1,100,nnr_blk));
    auto [V2_, chi_head2, chi_bar_head2, bs_corr_] = thc2.evaluate<HOST_MEMORY>(ri,dXa,dXb);

    REQUIRE(V_.global_shape() == V2_.global_shape());

    // easy for now
    math::nda::gather(0,dXa,std::addressof(Xa));
    auto X = nda::reshape(Xa,std::array<long,2>{Xa.extent(0)*Xa.extent(1)*Xa.extent(2),npts});
    mpi->comm.broadcast_n(X.data(),X.size(),0);

    math::nda::gather(0,V_,std::addressof(V));
    mpi->comm.broadcast_n(V.data(),V.size(),0);

    math::nda::gather(0,V2_,std::addressof(V2));
    mpi->comm.broadcast_n(V2.data(),V2.size(),0);

    int a=0,b=0,c=0,d=0,q=0;
    ComplexType x(0.0),x2(0.0);
    for( long u=0; u<npts; u++ ) { 
      ComplexType y(0.0),y2(0.0);
      for( long v=0; v<npts; v++ ) {
        y+=V(q,u,v)*std::conj(X(c,v))*X(d,v);
        y2+=V2(q,u,v)*std::conj(X(c,v))*X(d,v);
      }
      x += std::conj(X(a,u))*X(b,u)*y;
      x2 += std::conj(X(a,u))*X(b,u)*y2;
    }
    VALUE_EQUAL(x,x2);  

    a=0; b=1; c=2; d=3;
    x = ComplexType(0.0);
    x2 = ComplexType(0.0);
    for( long u=0; u<npts; u++ ) {
      ComplexType y(0.0),y2(0.0);
      for( long v=0; v<npts; v++)  {
        y+=V(q,u,v)*std::conj(X(c,v))*X(d,v);
        y2+=V2(q,u,v)*std::conj(X(c,v))*X(d,v);
      } 
      x += std::conj(X(a,u))*X(b,u)*y;
      x2 += std::conj(X(a,u))*X(b,u)*y2;
    }
    VALUE_EQUAL(x,x2);
  }
}
TEST_CASE("thc_io", "[methods]")
{
  auto& mpi = utils::make_unit_test_mpi_context();

  auto mf = mf::default_MF(mpi, mf::qe_source);

  methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho()));
  int npts = int(mf.nbnd())*4;
  auto [ri,Xa,Xb] = thc.interpolating_points<HOST_MEMORY>(0,npts);

  {
    if(mpi->comm.root()) {
      h5::file fh5("dummy.h5",'w');
      h5::group top{fh5};
      auto gh5 = top.create_group("hamiltonian").create_group("thc");
      thc.write_meta_data(gh5,"bdft");
      thc.evaluate<HOST_MEMORY>(gh5,"bdft",ri,Xa,Xb);
    } else {
      h5::group L0{};
      thc.evaluate<HOST_MEMORY>(L0,"bdft",ri,Xa,Xb);
    }
    mpi->comm.barrier();
  }
  thc.print_timers();
  if(mpi->comm.root()) remove("dummy.h5");

#if defined(ENABLE_DEVICE)
  {
    thc.reset_timers();
    auto [ri_d,Xa_d,Xb_d] = thc.interpolating_points<DEVICE_MEMORY>(0,npts);
    if(mpi->comm.root()) {
      h5::file fh5("dummy.h5",'w');
      h5::group top{fh5};
      auto gh5 = top.create_group("hamiltonian").create_group("thc");
      thc.write_meta_data(gh5,"bdft");
      thc.evaluate<DEVICE_MEMORY>(gh5,"bdft",ri_d,Xa_d,Xb_d);
    } else {
      h5::group L0{};
      thc.evaluate<DEVICE_MEMORY>(L0,"bdft",ri_d,Xa_d,Xb_d);
    }
    mpi->comm.barrier();
    thc.print_timers();
    if(mpi->comm.root()) remove("dummy.h5");
  }

  { 
    thc.reset_timers();
    auto [ri_u,Xa_u,Xb_u] = thc.interpolating_points<UNIFIED_MEMORY>(0,npts);
    if(mpi->comm.root()) {
      h5::file fh5("dummy.h5",'w');
      h5::group top{fh5};
      auto gh5 = top.create_group("hamiltonian").create_group("thc");
      thc.write_meta_data(gh5,"bdft");
      thc.evaluate<UNIFIED_MEMORY>(gh5,"bdft",ri_u,Xa_u,Xb_u);
    } else {
      h5::group L0{};
      thc.evaluate<UNIFIED_MEMORY>(L0,"bdft",ri_u,Xa_u,Xb_u);
    }
    mpi->comm.barrier();
    thc.print_timers();
    if(mpi->comm.root()) remove("dummy.h5");
  }
#endif

}

#if 0//defined(ENABLE_SLATE)
TEST_CASE("thc_coul_metric", "[methods]")
{
  auto& mpi = utils::make_unit_test_mpi_context();

  auto mf = mf::default_MF(mpi, mf::qe_source);

  methods::cholesky chol(std::addressof(mf), *mpi, methods::make_chol_ptree(1e-4,mf.ecutrho()));
  methods::thc thc(std::addressof(mf), *mpi, make_thc_ptree(mf.ecutrho()));

  int npts = int(mf.nbnd())*4;
  for(int q=0; q<mf.nqpts(); q++)
  {
    auto L = chol.evaluate<HOST_MEMORY>(q);
    auto [ri,Xa,Xb] = thc.interpolating_points<HOST_MEMORY>(q,npts);
    auto Muv = thc.evaluate<HOST_MEMORY>(q,ri,L);
  }
}
#endif

/*
TEST_CASE("thc_chol_ov", "[methods]") {
  auto mpi.comm = mpi3::environment::get_mpi.comm_instance();

  auto mf = mf::default_MF(mpi.comm, mf::pyscf_source);
  int nkpts = mf.nkpts();
  int ik = 2;
  double eri_cutoff = 1e-6;

  nda::array<ComplexType, 2> U_chol(mf.nbnd()*mf.nbnd(), mf.nbnd()*mf.nbnd());
  nda::array<ComplexType, 2> U_thc(mf.nbnd()*mf.nbnd(), mf.nbnd()*mf.nbnd());

  // Cholesky ERIs as the references
  methods::cholesky chol(std::addressof(mf), mpi, eri_cutoff, mf.ecutrho());
  methods::thc thc(std::addressof(mf), mpi.comm, nda::range(-1,-1), nda::range(-1,-1),
                 eri_cutoff, 50, mf.ecutrho());

  // q-independent interpolating points
  int nIpts = int(mf.nbnd())*30;
  auto [ri,Xa,Xb] = thc.interpolating_points<HOST_MEMORY>(0, nIpts);

  for (int iq = 0; iq < mf.nkpts(); ++iq) {
    auto L = chol.evaluate<HOST_MEMORY>(iq,Xa,Xb);

    auto [dPa, dPb] = thc.interpolating_basis<HOST_MEMORY>(ri, iq);
    auto Vuv = thc.evaluate<HOST_MEMORY>(iq, ri,Xa,Xb);
    int Np = (int)Vuv.local().shape(0);

    {
      auto L_loc = L.local();
      auto Lqk = nda::make_regular(L_loc(nda::range::all, 0, ik, nda::range::all, nda::range::all) );
      nda::array<ComplexType, 3> LL(Lqk.shape());

      auto L_2D = nda::reshape(Lqk, std::array<long,2>{Lqk.shape(0), Lqk.shape(1)*Lqk.shape(2)});
      auto LL_2D = nda::reshape(LL, std::array<long,2>{LL.shape(0), LL.shape(1)*LL.shape(2)});
      for (size_t P = 0; P < Lqk.shape(0); ++P) {
        auto LP = Lqk(P, nda::ellipsis{});
        LL(P, nda::ellipsis{}) = nda::conj(nda::transpose(LP));
      }
      nda::blas::gemm(1.0, nda::transpose(L_2D), LL_2D, 0.0, U_chol);
    }

    {
      auto X_sk_a_P = nda::reshape(dPa.local(), std::array<long, 3>{mf.nspin()*mf.nkpts(), mf.nbnd(), Np});
      auto XX_sk_b_P = nda::reshape(dPb.local(), std::array<long, 3>{mf.nspin()*mf.nkpts(), mf.nbnd(), Np});
      auto V_PQ = Vuv.local();

      // U_ab_cd = X_aP_conj * XX_bP * V_PQ * XX_cQ_conj * X_dQ
      //         = Y_Pab * V_PQ * YY_Qcd
      nda::array<ComplexType, 3> Y_Pab(Np, mf.nbnd(), mf.nbnd());
      nda::array<ComplexType, 3> YY_Qcd(Np, mf.nbnd(), mf.nbnd());
      nda::array<ComplexType, 1> X(mf.nbnd());
      nda::array<ComplexType, 1> XX(mf.nbnd());
      for (size_t P = 0; P < Np; ++P) {
        auto YP = Y_Pab(P, nda::range::all, nda::range::all);
        X = nda::conj(X_sk_a_P(ik, nda::range::all, P));
        XX = XX_sk_b_P(ik, nda::range::all, P);
        YP = nda::blas::outer_product(X, XX);
      }

      for (size_t Q = 0; Q < Np; ++Q) {
        auto YYQ = YY_Qcd(Q, nda::range::all, nda::range::all);
        X = X_sk_a_P(ik, nda::range::all, Q);
        XX = nda::conj(XX_sk_b_P(ik, nda::range::all, Q));
        YYQ = nda::blas::outer_product(XX, X);
      }
      // U_ab_cd = Y_Pab * V_PQ * YY_Qcd
      auto YY_Q_cd_2D = nda::reshape(YY_Qcd, std::array<long, 2>{Np, mf.nbnd()*mf.nbnd()});
      auto Y_P_ab_2D = nda::reshape(Y_Pab, std::array<long, 2>{Np, mf.nbnd()*mf.nbnd()});
      nda::array<ComplexType, 2> T_P_cd(Np, mf.nbnd()*mf.nbnd());
      nda::blas::gemm(V_PQ, YY_Q_cd_2D, T_P_cd);
      nda::blas::gemm(nda::transpose(Y_P_ab_2D), T_P_cd, U_thc);
    }
    ARRAY_EQUAL(U_thc, U_chol, eri_cutoff*10);
  }
}

#if defined(ENABLE_SLATE)
TEST_CASE("thc_chol_ls", "[methods]") {
  auto mpi.comm = mpi3::environment::get_mpi.comm_instance();

  auto mf = mf::default_MF(mpi.comm, mf::pyscf_source);
  int nkpts = mf.nkpts();
  int ik = 2;
  double eri_cutoff = 1e-6;

  nda::array<ComplexType, 2> U_chol(mf.nbnd()*mf.nbnd(), mf.nbnd()*mf.nbnd());
  nda::array<ComplexType, 2> U_thc(mf.nbnd()*mf.nbnd(), mf.nbnd()*mf.nbnd());

  // Cholesky ERIs as the references
  methods::cholesky chol(std::addressof(mf), mpi, eri_cutoff, mf.ecutrho());
  methods::thc thc(std::addressof(mf), mpi.comm, nda::range(-1,-1), nda::range(-1,-1),
                 eri_cutoff, 50, mf.ecutrho());

  // q-independent interpolating points
  int nIpts = int(mf.nbnd())*30;
  auto [ri,Xa,Xb] = thc.interpolating_points<HOST_MEMORY>(0, nIpts);

  for (int iq = 0; iq < mf.nkpts(); ++iq) {
    auto L = chol.evaluate<HOST_MEMORY>(iq,Xa,Xb);

    auto [dPa, dPb] = thc.interpolating_basis<HOST_MEMORY>(ri, iq);
    auto Vuv = thc.evaluate<HOST_MEMORY>(iq, ri, L);
    int Np = (int)Vuv.local().shape(0);

    {
      auto L_loc = L.local();
      auto Lqk = nda::make_regular(L_loc(nda::range::all, 0, ik, nda::range::all, nda::range::all) );
      nda::array<ComplexType, 3> LL(Lqk.shape());

      auto L_2D = nda::reshape(Lqk, std::array<long,2>{Lqk.shape(0), Lqk.shape(1)*Lqk.shape(2)});
      auto LL_2D = nda::reshape(LL, std::array<long,2>{LL.shape(0), LL.shape(1)*LL.shape(2)});
      for (size_t P = 0; P < Lqk.shape(0); ++P) {
        auto LP = Lqk(P, nda::ellipsis{});
        LL(P, nda::ellipsis{}) = nda::conj(nda::transpose(LP));
      }
      nda::blas::gemm(1.0, nda::transpose(L_2D), LL_2D, 0.0, U_chol);
    }

    {
      auto X_sk_a_P = nda::reshape(dPa.local(), std::array<long, 3>{mf.nspin()*mf.nkpts(), mf.nbnd(), Np});
      auto XX_sk_b_P = nda::reshape(dPb.local(), std::array<long, 3>{mf.nspin()*mf.nkpts(), mf.nbnd(), Np});
      auto V_PQ = Vuv.local();

      // U_ab_cd = X_aP_conj * XX_bP * V_PQ * XX_cQ_conj * X_dQ
      //         = Y_Pab * V_PQ * YY_Qcd
      nda::array<ComplexType, 3> Y_Pab(Np, mf.nbnd(), mf.nbnd());
      nda::array<ComplexType, 3> YY_Qcd(Np, mf.nbnd(), mf.nbnd());
      nda::array<ComplexType, 1> X(mf.nbnd());
      nda::array<ComplexType, 1> XX(mf.nbnd());
      for (size_t P = 0; P < Np; ++P) {
        auto YP = Y_Pab(P, nda::range::all, nda::range::all);
        X = nda::conj(X_sk_a_P(ik, nda::range::all, P));
        XX = XX_sk_b_P(ik, nda::range::all, P);
        YP = nda::blas::outer_product(X, XX);
      }

      for (size_t Q = 0; Q < Np; ++Q) {
        auto YYQ = YY_Qcd(Q, nda::range::all, nda::range::all);
        X = X_sk_a_P(ik, nda::range::all, Q);
        XX = nda::conj(XX_sk_b_P(ik, nda::range::all, Q));
        YYQ = nda::blas::outer_product(XX, X);
      }
      // U_ab_cd = Y_Pab * V_PQ * YY_Qcd
      auto YY_Q_cd_2D = nda::reshape(YY_Qcd, std::array<long, 2>{Np, mf.nbnd()*mf.nbnd()});
      auto Y_P_ab_2D = nda::reshape(Y_Pab, std::array<long, 2>{Np, mf.nbnd()*mf.nbnd()});
      nda::array<ComplexType, 2> T_P_cd(Np, mf.nbnd()*mf.nbnd());
      nda::blas::gemm(V_PQ, YY_Q_cd_2D, T_P_cd);
      nda::blas::gemm(nda::transpose(Y_P_ab_2D), T_P_cd, U_thc);
    }
    ARRAY_EQUAL(U_thc, U_chol, eri_cutoff*10);
  }

}
#endif
*/


// largest number of aliases m + t.mesh (t in {-2..2}^3) of one slot m of the Miller box that lie in the sphere
// |G + dk|^2 <= 2 ecut, over all slots
long max_aliases(nda::ArrayOfRank<1> auto const& mesh, nda::ArrayOfRank<2> auto const& recv, double ecut,
                 nda::ArrayOfRank<1> auto const& dk)
{
  long nmax = 0;
  for(long i0=-long(mesh(0))/2; i0<=long(mesh(0))/2; ++i0)
  for(long i1=-long(mesh(1))/2; i1<=long(mesh(1))/2; ++i1)
  for(long i2=-long(mesh(2))/2; i2<=long(mesh(2))/2; ++i2) {
    long cnt = 0;
    for(long t0=-2; t0<=2; ++t0) for(long t1=-2; t1<=2; ++t1) for(long t2=-2; t2<=2; ++t2) {
      double h[3];
      for(int a=0; a<3; ++a)
        h[a] = double(i0+t0*mesh(0))*recv(0,a) + double(i1+t1*mesh(1))*recv(1,a) + double(i2+t2*mesh(2))*recv(2,a) + dk(a);
      if(h[0]*h[0]+h[1]*h[1]+h[2]*h[2] <= 2.0*ecut) ++cnt;
    }
    nmax = std::max(nmax,cnt);
  }
  return nmax;
}

// dk = -L/2 for the shortest vector L of the mesh superlattice {sum_i t_i N_i b_i}: the origin and L are both at the
// distance |L|/2 from the centre of the sphere |G + dk|^2 <= 2 ecut
nda::array<double,1> dk_at_shortest_superlattice_midpoint(nda::ArrayOfRank<1> auto const& mesh,
                                                          nda::ArrayOfRank<2> auto const& recv)
{
  double l2min = 1e300;
  nda::array<double,1> L(3), Lmin(3);
  for(long t0=-3; t0<=3; ++t0) for(long t1=-3; t1<=3; ++t1) for(long t2=-3; t2<=3; ++t2) {
    if(t0==0 and t1==0 and t2==0) continue;
    for(int a=0; a<3; ++a) L(a) = double(t0*mesh(0))*recv(0,a) + double(t1*mesh(1))*recv(1,a) + double(t2*mesh(2))*recv(2,a);
    double l2 = L(0)*L(0)+L(1)*L(1)+L(2)*L(2);
    if(l2 < l2min) { l2min = l2; Lmin = L; }
  }
  nda::array<double,1> dk(3);
  for(int a=0; a<3; ++a) dk(a) = -0.5*Lmin(a);
  return dk;
}

// The q-centred Coulomb sphere S_q = {G : |G - Q|^2 <= 2 ecut} (ecut_center = "q") on the THC mesh.
//  (a) at Q = 0 the labels of rho_g.gv_to_fft() reproduce rho_g bit for bit (S_0 = rho_g);
//  (b) for every IBZ q and every lattice rotation R with R Q = Q + G0: {R (G - Q)} over S_q equals {G - Q} as a
//      set. The same set built on rho_g (ecut_center = "origin") breaks it for some umklapp rotation (G0 != 0);
//  (c) shifted_sphere_ecut_max(mesh): below it no slot has two aliases in S_q for any q (checked on random dk),
//      above it one does (dk = -L/2, L the shortest mesh-superlattice vector).
// THC V(q,u,v) of the ISDF build with use_fft_kR=true (FFT k->R and R->q) vs use_fft_kR=false (dense gemm) on the same
// interpolating points. si333 (1 TRIM point) and lih223 (4) have time-reversal pairs, so the conjugate fill of
// fft_kR_t::k_to_q_pair_density and the self-conjugate rows are both exercised; GaAs222_hf has only TRIM points and no pairs.
// With a_range != b_range the Xb branch of the build is taken. The gemm and the FFT evaluate the same sums, so the default
// tolerance is round-off: 1e-12 relative (Frobenius norm of the difference over the norm of V), about 100x the measured
// difference (1e-14); see thc_use_fft_kR_all_trim for its larger one.
static void check_thc_use_fft_kR(std::string const& mf_name, bool distinct_ranges, long n_trim,
                                 long na_window = 0, long nb_window = 0, double tol = 1e-12)
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, mf_name);
  REQUIRE( mf.nkpts() - 2*mf.nkpts_trev_pairs() == n_trim );   // self-conjugate (TRIM) k-points

  auto gather_V = [&](auto const& dV) {
    nda::array<ComplexType,3> V(dV.global_shape());
    math::nda::gather(0,dV,std::addressof(V));
    mpi->comm.broadcast_n(V.data(),V.size(),0);
    return V;
  };

  auto pt_off = make_thc_ptree(mf.ecutrho()*0.3,1,1024,1e-4,1);
  auto pt_on = pt_off;
  pt_on.put("use_fft_kR",true);
  methods::thc thc_off(std::addressof(mf), *mpi, pt_off);
  methods::thc thc_on(std::addressof(mf), *mpi, pt_on);
  REQUIRE( not thc_off.get_use_fft_kR() );
  REQUIRE( thc_on.get_use_fft_kR() );

  long nbnd = mf.nbnd();
  nda::range a_rng = distinct_ranges ? nda::range(nbnd/2) : nda::range(-1,-1);
  nda::range b_rng = distinct_ranges ? nda::range(nbnd) : nda::range(-1,-1);
  // the windows [0,na_window), [0,nb_window) of the bands, when given
  if(na_window > 0) { a_rng = nda::range(na_window); b_rng = nda::range(nb_window); }
  auto [ri,dXa,dXb] = thc_off.interpolating_points<HOST_MEMORY>(0,nbnd*4,a_rng,b_rng);
  REQUIRE( dXb.has_value() == distinct_ranges );
  auto V_off = gather_V(std::get<0>(thc_off.evaluate<HOST_MEMORY>(ri,dXa,dXb,false,a_rng,b_rng)));
  auto V_on = gather_V(std::get<0>(thc_on.evaluate<HOST_MEMORY>(ri,dXa,dXb,false,a_rng,b_rng)));

  double nrm = 0.0, diff = 0.0;
  for(long i=0; i<V_off.size(); ++i) {
    nrm += std::norm(V_off.data()[i]);
    diff += std::norm(V_on.data()[i]-V_off.data()[i]);
  }
  app_log(0,"thc_use_fft_kR {} (distinct ranges: {}): |V_on-V_off|/|V| = {}",mf_name,distinct_ranges,std::sqrt(diff/nrm));
  REQUIRE( std::sqrt(diff/nrm) <= tol );
}

// Si 333: 3x3x3 mesh, Gamma is the only TRIM point
TEST_CASE("thc_use_fft_kR", "[methods]")
{
  check_thc_use_fft_kR("qe_si333_sym",false,1);
}

// A mean field without time-reversal pairs whose 8 k-points are all time-reversal invariant (GaAs 2x2x2, noinv): every k-point is a
// self-conjugate row of the FFT path. V of use_fft_kR on vs off on the band windows [0,5) x [0,9) (distinct ranges) and [0,9) x [0,9),
// which close the degenerate sets at every k. The FFT path drops Im T at these k, which is the time-reversal defect of the
// band projectors: 3.8e-11 and 1.5e-10 (relative, max over k) for the windows [0,5) and [0,9), with the fixture converged to
// diago_full_acc and conv_thr = 1e-12.
//  - distinct ranges: Im(Ta^* Tb) is of first order in the defects of both legs. V_on - V_off is 7.9e-10; it is 4.7e-7 for
//    wavefunctions of the same system with a 400 to 700 times larger defect.
//  - equal ranges: |T|^2 has the defect at second order only. V_on - V_off = 5.5e-11 does not depend on the defect.
// The bound 1e-8 is 13 times the measured distinct-range difference and 47 times below that of the larger defect.
TEST_CASE("thc_use_fft_kR_all_trim", "[methods]")
{
  check_thc_use_fft_kR("qe_GaAs222_hf",true,8,5,9,1e-8);
  check_thc_use_fft_kR("qe_GaAs222_hf",false,8,9,9,1e-8);
}

// a_range != b_range: the Xb branch of the build
TEST_CASE("thc_use_fft_kR_ranges", "[methods]")
{
  check_thc_use_fft_kR("qe_si333_sym",true,1);
}

// ISDF build on u-whole layouts, V, the dual head Zbar and S^-1 zeta (I) from thc.evaluate vs a dense host reference
// built from the gathered interpolating vectors zeta(q,u,G) of thc.evaluate_isdf_only (same fit): S = zeta zeta^H,
// V = Z~ Z~^H / (Omega Nk) with Z~ = sqrt(v) zeta, Zbar = conj(S)^-1 Z_qu (Z_qu = the returned head vector) and
// I = S^-1 zeta, with nda::inverse. Run on the default grid (one pool per q point, G split inside the pool) and on one
// pool of all ranks (1,1,np). The reference sums the same terms in another order and solves with a dense inverse, so
// all three agree to round-off: tolerance 1e-12 relative, about 1000x the measured difference (<= 1e-15 at np 1 and 4;
// cond(S) is small on this fixture). V must be exactly Hermitian in (u,v): S and V are mirrored from the
// lower triangle after the pool reduction. The whole comparison is repeated with use_least_squares = true (serial gelss with
// a rank cutoff instead of the LU), whose zeta must agree with the LU zeta to 1e-12 (measured 5.4e-15). The reference
// shares zeta with the build: an independent C, Z would need the pair densities rebuilt from the orbitals, which is not done.
// A pool grid with an uneven number of q points per pool is not covered
// (the Si 333 mesh gives an even split at the tested np).
TEST_CASE("thc_local_gram", "[methods]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, "qe_si333_sym");

  auto gather_3d = [&](auto const& dA) {
    nda::array<ComplexType,3> A(dA.global_shape());
    math::nda::gather(0,dA,std::addressof(A));
    mpi->comm.broadcast_n(A.data(),A.size(),0);
    return A;
  };
  auto rel_diff = [](auto const& A, auto const& B) {
    double nrm = 0.0, diff = 0.0;
    for(long i=0; i<A.size(); ++i) {
      nrm += std::norm(B.data()[i]);
      diff += std::norm(A.data()[i]-B.data()[i]);
    }
    return std::sqrt(diff/nrm);
  };

  auto pt = make_thc_ptree(mf.ecutrho()*0.3,1,1024,1e-4,1);
  methods::thc thc(std::addressof(mf), *mpi, pt);
  auto pt_ls = pt;
  pt_ls.put("use_least_squares",true);
  methods::thc thc_ls(std::addressof(mf), *mpi, pt_ls);
  long nbnd = mf.nbnd();
  nda::range all_rng(-1,-1);
  auto [ri,dXa,dXb] = thc.interpolating_points<HOST_MEMORY>(0,nbnd*4,all_rng,all_rng);

  // zeta of the LU solve on each grid, to compare with the least-squares solve (use_least_squares = true, serial gelss)
  std::map<std::array<long,3>,nda::array<ComplexType,3>> zeta_lu;
  for(bool least_squares : {false,true})
  for(auto pgrid : {std::array<long,3>{0,0,0}, std::array<long,3>{1,1,long(mpi->comm.size())}}) {
    auto& thc_run = least_squares ? thc_ls : thc;
    auto zeta = gather_3d(thc_run.evaluate_isdf_only<HOST_MEMORY>(ri,dXa,dXb,all_rng,all_rng,pgrid));
    if(not least_squares) zeta_lu[pgrid] = zeta;
    else {
      // the two solvers of C zeta = Z agree to round-off
      double d_ls = rel_diff(zeta,zeta_lu[pgrid]);
      app_log(0,"thc_local_gram: grid ({},{},{}): |zeta_ls-zeta_lu|/|zeta_lu| = {}",pgrid[0],pgrid[1],pgrid[2],d_ls);
      REQUIRE( d_ls <= 1e-12 );
    }
    auto [V,Zhead,Zbar,I] = thc_run.evaluate<HOST_MEMORY>(ri,dXa,dXb,true,all_rng,all_rng,pgrid);
    REQUIRE( I.has_value() );
    auto Vg = gather_3d(V), Ig = gather_3d(*I);

    // Dense reference
    long nq = zeta.extent(0), Np = zeta.extent(1), ng = zeta.extent(2);
    nda::array<ComplexType,3> V_ref(nq,Np,Np), I_ref(nq,Np,ng);
    nda::array<ComplexType,2> Zbar_ref(nq,Np);
    nda::array<RealType,1> v_zero = {0.0,0.0,0.0};
    auto vG = thc_run.get_vG();   // evaluate is not const
    memory::unified_array<ComplexType,1> v_G(ng);   // v(|G - Q|)
    for(long q=0; q<nq; ++q) {
      nda::array<ComplexType,2> zq = zeta(q,nda::range::all,nda::range::all);
      nda::array<ComplexType,2> S(Np,Np), Zt(zq), Vq(Np,Np);
      nda::blas::gemm(ComplexType(1.0), zq, nda::dagger(zq), ComplexType(0.0), S);
      vG.evaluate(v_G, mf.lattv(), thc_run.get_rho_g().g_vectors(), v_zero, mf.Qpts()(q,nda::range::all));
      for(long u=0; u<Np; ++u)
        for(long g=0; g<ng; ++g) Zt(u,g) *= std::sqrt(v_G(g));
      nda::blas::gemm(ComplexType(1.0)/mf.volume()/mf.nkpts(), Zt, nda::dagger(Zt), ComplexType(0.0), Vq);
      V_ref(q,nda::range::all,nda::range::all) = Vq;
      nda::matrix<ComplexType> Sm(S), Scm(Np,Np), Iq(Np,ng);
      for(long u=0; u<Np; ++u)
        for(long v=0; v<Np; ++v) Scm(u,v) = std::conj(S(u,v));
      nda::matrix<ComplexType> Sinv = nda::inverse(Sm), Scinv = nda::inverse(Scm);
      nda::blas::gemm(ComplexType(1.0), Sinv, zq, ComplexType(0.0), Iq);
      I_ref(q,nda::range::all,nda::range::all) = Iq;
      for(long u=0; u<Np; ++u) {
        ComplexType x = 0.0;
        for(long v=0; v<Np; ++v) x += Scinv(u,v)*Zhead(q,v);
        Zbar_ref(q,u) = x;
      }
    }

    double dV = rel_diff(Vg,V_ref), dZbar = rel_diff(Zbar,Zbar_ref), dI = rel_diff(Ig,I_ref);
    double herm = 0.0;
    for(long q=0; q<nq; ++q)
      for(long u=0; u<Np; ++u)
        for(long v=0; v<Np; ++v) herm = std::max(herm, std::abs(Vg(q,u,v)-std::conj(Vg(q,v,u))));
    app_log(0,"thc_local_gram (least squares: {}): grid ({},{},{}): |V-V_ref|/|V_ref| = {}, |Zbar-Zbar_ref|/|Zbar_ref| = {}, "
              "|I-I_ref|/|I_ref| = {}, max|V-V^H| = {}",least_squares,pgrid[0],pgrid[1],pgrid[2],dV,dZbar,dI,herm);
    REQUIRE( dV <= 1e-12 );
    REQUIRE( dZbar <= 1e-12 );
    REQUIRE( dI <= 1e-12 );
    REQUIRE( herm == 0.0 );
  }
}

// LiH 2x2x3 mesh: several TRIM points next to the time-reversal pairs
TEST_CASE("thc_use_fft_kR_multi_trim", "[methods]")
{
  check_thc_use_fft_kR("qe_lih223_sym",false,4);
}

// THC V(q,u,v) of the ISDF build with isdf_pivot_symmetry=true (T(k) at the IBZ k, rotated into the other k; node and
// in-node blocks cut at closed pivot blocks) vs false (T(k) at every k), on pivots closed under the space group and listed
// orbit by orbit (orbits of the interpolating points of the IBZ fit), ecut_center = "q", use_fft_kR = true. With
// several_blocks a small memory_frac limits the pivots per node and block to the mean of the largest closed block and Np, so that the
// build runs several contiguous closed blocks per node; the test asserts that the log reports >= 2 blocks. The pivot
// count of those cases is set by max_seed (Si333: Np = 254 and 52, largest closed block 24, so memory_frac has a window of
// 24..Np-1 pivots per node and block); more pivots amplify round-off in the fit more. Distinct ranges
// at large Np (on vs off at np 1; the off build with use_fft_kR=false instead of true, same pivots, differs from off by the
// same amount): LiH222 Np = 289: on-vs-off 1.1e-5, off(fft kR)-vs-off(gemm kR) 1.4e-5, off np 1 vs np 4 7.7e-6;
// Si333 Np = 262: on-vs-off 5.3e-8, off(fft)-vs-off(gemm) 5.2e-8 (off np 1 vs np 4 is bitwise equal there). So the large-Np
// difference is the fit amplification of round-off; the case stays at Np = 52, where on-vs-off is 2e-11.
// The THC fit amplifies round-off: changing np from 1 to 4
// moves V (off) by 1.6e-10 (a_range = b_range) and 3.0e-9 (distinct ranges), and on vs off differ by 2.6e-10..4.9e-10 and
// 2.4e-9..2.7e-9; the tolerance is 1e-8, while a wrong rotation (grid map, phase or permutation) gives O(1).
// The build with isdf_pivot_symmetry averages V over the little group of q and the head vectors chi and Zbar over the operations that
// keep q. They are compared with the averages of the off build (1e-8) and with the off build itself (tol_raw; a wrong phase in the
// average gives O(1)). tol_raw is 1e-5 for LiH222, whose orbitals break the symmetry (little-group asymmetry of C(q) 7.6e-9, Si333
// 1e-15): there the average changes V by 1.4e-7 and the head vectors by 1.2e-6. V_on is invariant under every element of the magnetic little group of every
// IBZ q to round-off (<= 1e-14 relative), which the fit alone does not give (the value of V_off is logged).
static void check_thc_isdf_pivot_symmetry(std::string const& mf_name, bool distinct_ranges, bool several_blocks, int max_seed, double tol_raw = 1e-8)
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, mf_name);

  auto gather_V = [&](auto const& dV) {
    nda::array<ComplexType,3> V(dV.global_shape());
    math::nda::gather(0,dV,std::addressof(V));
    mpi->comm.broadcast_n(V.data(),V.size(),0);
    return V;
  };
  auto rel_diff = [](auto const& A, auto const& B) {
    double nrm = 0.0, diff = 0.0;
    for(long i=0; i<A.size(); ++i) { nrm += std::norm(B.data()[i]); diff += std::norm(A.data()[i]-B.data()[i]); }
    return std::sqrt(diff/nrm);
  };

  auto pt_off = make_thc_ptree(mf.ecutrho()*0.3,1,1024,1e-4,1);
  pt_off.put("ecut_center","q");
  pt_off.put("use_fft_kR",true);
  methods::thc thc_off(std::addressof(mf), *mpi, pt_off);

  long nbnd = mf.nbnd();
  nda::range a_rng = distinct_ranges ? nda::range(nbnd/2) : nda::range(-1,-1);
  nda::range b_rng = distinct_ranges ? nda::range(nbnd) : nda::range(-1,-1);

  // 1. interpolating points of the IBZ fit, closed under the space group and listed orbit by orbit
  auto [ri_seed,dXs,dXs_b] = thc_off.interpolating_points<HOST_MEMORY>(0,max_seed,a_rng,b_rng);
  auto mesh = thc_off.get_fft_mesh();
  nda::array<long,1> seed(ri_seed.size());
  for(long i=0; i<seed.size(); ++i) seed(i) = ri_seed.data()[i];
  auto closed = methods::close_pivots_under_symmetry(mf, seed, mesh);
  memory::array<HOST_MEMORY,long,1> ri(closed.size());
  for(long i=0; i<closed.size(); ++i) ri(i) = closed(i);

  // 2. blocks: cap on the pivots per node and block at the largest closed block
  auto ps = methods::make_pivot_symmetry(mf, closed, mesh);
  long nblocks = ps.block_start.size(), max_block = 0;
  for(long b=0; b<nblocks; ++b)
    max_block = std::max(max_block, (b+1<nblocks ? ps.block_start[b+1] : long(closed.size())) - ps.block_start[b]);
  // 3. thc_on; several_blocks: memory_frac such that the build fits the mean of the largest closed block and Np pivots per node and block, from
  //    nI_per_node = floor((freemem * memory_frac - fixed) / per_pivot) with per_pivot and fixed of the memory model of the
  //    build (methods::isdf_shm_model), so that the pivots (Np > max_block + 1) are cut into several blocks
  auto pt_on = pt_off;
  pt_on.put("isdf_pivot_symmetry",true);
  if(several_blocks) {
    REQUIRE( nblocks >= 2 );
    REQUIRE( 2*max_block < long(closed.size()) );
    auto model = methods::isdf_shm_model(mf.nkpts(), mf.nkpts_trev_pairs(), mf.nkpts_ibz(), mf.nqpts_ibz(),
                   mpi->internode_comm.size(), mf.nbnd(), mf.wfc_truncated_grid()->size(), mesh(0)*mesh(1)*mesh(2),
                   true, true, distinct_ranges, mpi->node_comm.size(), long(closed.size()),
                   mf.nspin_in_basis(), mf.npol_in_basis());
    double frac = (0.5*(max_block+long(closed.size()))*model.per_pivot + model.fixed) * sizeof(ComplexType) /
                  (double(utils::freemem())*1024.0*1024.0);
    REQUIRE( frac <= 1.0 );
    pt_on.put("memory_frac",frac);
  }
  methods::thc thc_on(std::addressof(mf), *mpi, pt_on);
  REQUIRE( thc_on.get_isdf_pivot_symmetry() );
  auto [dXa,dXb] = thc_off.interpolating_basis<HOST_MEMORY>(ri,0,a_rng,b_rng);
  REQUIRE( dXb.has_value() == distinct_ranges );
  auto fit_off = thc_off.evaluate<HOST_MEMORY>(ri,dXa,dXb,false,a_rng,b_rng);
  auto V_off = gather_V(std::get<0>(fit_off));
  // the build logs "# of blocks used to process Ipts:N" (level 2): capture it
  std::ostringstream log_stream;
  auto log_sink = std::make_shared<spdlog::sinks::ostream_sink_mt>(log_stream);
  auto logger = app_get_logger("std_console","%v");
  logger->sinks().push_back(log_sink);
  int verbosity_saved = __app_verbosity__;
  set_output_level(mpi->comm.root(),2);
  auto fit_on = thc_on.evaluate<HOST_MEMORY>(ri,dXa,dXb,false,a_rng,b_rng);
  auto V_on = gather_V(std::get<0>(fit_on));
  logger->flush();
  logger->sinks().pop_back();
  set_output_level(mpi->comm.root(),verbosity_saved);
  // parse the log on the root, broadcast the result (-1: not found), then assert on every rank
  long nblk_run = -1;
  if(mpi->comm.root()) {
    auto text = log_stream.str();
    std::string const key = "# of blocks used to process Ipts:";
    auto pos = text.find(key);
    if(pos != std::string::npos) nblk_run = std::stol(text.substr(pos + key.size()));
  }
  mpi->comm.broadcast_n(&nblk_run,1,0);
  REQUIRE( nblk_run >= 1 );
  if(several_blocks) {
    REQUIRE( nblk_run >= 2 );   // the memory_frac above makes the build run several blocks per node
    // pivots per node and block: fewer than all pivots (the build aborts if a closed block does not fit)
    long nI_run = -1;
    if(mpi->comm.root()) {
      auto text = log_stream.str();
      std::string const key = "# of Ipts/iteration/node:";
      auto pos = text.find(key);
      if(pos != std::string::npos) nI_run = std::stol(text.substr(pos + key.size()));
    }
    mpi->comm.broadcast_n(&nI_run,1,0);
    REQUIRE( nI_run >= 1 );
    REQUIRE( nI_run < long(closed.size()) );
  }

  double d_on = rel_diff(V_on,V_off);
  app_log(0,"thc_isdf_pivot_symmetry {} (distinct ranges: {}, several blocks: {}): Np = {}, {} closed blocks (largest {}), {} ISDF blocks, "
            "|V_on-V_off|/|V| = {:.3e}",
          mf_name,distinct_ranges,several_blocks,closed.size(),nblocks,max_block,nblk_run,d_on);
  REQUIRE( d_on <= tol_raw );

  // 4. head vectors
  double d_chi = rel_diff(std::get<1>(fit_on),std::get<1>(fit_off)), d_zbar = rel_diff(std::get<2>(fit_on),std::get<2>(fit_off));
  // 5. largest ||e V(q) - V(q)|| / ||V(q)|| over the IBZ q and the elements e of the magnetic little group of q
  auto symm_list = mf.symm_list();
  auto q_crys = methods::qpts_to_crystal(mf, mf.Qpts_ibz());
  long Np = closed.size(), n_elements = 0;
  auto asymmetry = [&](nda::array<ComplexType,3> const& V) {
    double worst = 0.0;
    for(long q=0; q<V.extent(0); ++q) {
      auto rep = methods::make_little_group_rep(ps, symm_list, q_crys(q,nda::range::all));
      for(auto const& e : methods::magnetic_little_group_elements(rep)) {
        double nrm = 0.0, diff = 0.0;
        for(long P=0; P<Np; ++P)
          for(long R=0; R<Np; ++R) {
            ComplexType m = V(q,e.perm(P),e.perm(R));
            diff += std::norm(e.phase(P)*std::conj(e.phase(R))*(e.antiunitary ? std::conj(m) : m) - V(q,P,R));
            nrm += std::norm(V(q,P,R));
          }
        worst = std::max(worst, std::sqrt(diff/nrm));
        ++n_elements;
      }
    }
    return worst;
  };
  double a_on = asymmetry(V_on), a_off = asymmetry(V_off);
  app_log(0,"thc_isdf_pivot_symmetry {}: head vectors on vs off: chi {:.3e}, Zbar {:.3e}; little-group asymmetry of V: on {:.3e}, off {:.3e}",
          mf_name,d_chi,d_zbar,a_on,a_off);
  REQUIRE( n_elements > 2*V_on.extent(0) );
  REQUIRE( d_chi <= tol_raw );
  REQUIRE( d_zbar <= tol_raw );
  REQUIRE( a_on <= 1e-14 );
  // 6. on vs the averages of the off build
  nda::array<ComplexType,3> V_avg(V_off.shape());
  nda::array<ComplexType,2> chi_avg(V_off.extent(0),Np), zbar_avg(V_off.extent(0),Np);
  for(long q=0; q<V_off.extent(0); ++q) {
    auto x = q_crys(q,nda::range::all);
    methods::average_little_group_columns(methods::make_little_group_rep(ps, symm_list, x), V_off(q,nda::ellipsis{}), nda::range(Np),
                                          V_avg(q,nda::ellipsis{}));
    auto rep0 = methods::make_little_group_rep(ps, symm_list, x, false);
    for(auto [v, avg] : {std::make_pair(&std::get<1>(fit_off),&chi_avg), std::make_pair(&std::get<2>(fit_off),&zbar_avg)}) {
      nda::array<ComplexType,1> z(Np);
      for(long P=0; P<Np; ++P) z(P) = std::conj((*v)(q,P));
      methods::average_little_group_vector(rep0, z);
      for(long P=0; P<Np; ++P) (*avg)(q,P) = std::conj(z(P));
    }
  }
  double e_V = rel_diff(V_on,V_avg), e_chi = rel_diff(std::get<1>(fit_on),chi_avg), e_zbar = rel_diff(std::get<2>(fit_on),zbar_avg);
  app_log(0,"thc_isdf_pivot_symmetry {}: on vs averaged off: V {:.3e}, chi {:.3e}, Zbar {:.3e}",mf_name,e_V,e_chi,e_zbar);
  REQUIRE( e_V <= 1e-8 );
  REQUIRE( e_chi <= 1e-8 );
  REQUIRE( e_zbar <= 1e-8 );
}

TEST_CASE("thc_isdf_pivot_symmetry", "[methods]")
{
  check_thc_isdf_pivot_symmetry("qe_lih222_sym",false,false,6,1e-5);
}

// Si 333: operations of order 3 (not their own inverse), so a rotation by S^-1 instead of S is detected
TEST_CASE("thc_isdf_pivot_symmetry_si333", "[methods]")
{
  check_thc_isdf_pivot_symmetry("qe_si333_sym",false,true,40);
}

// a_range != b_range: the Xb leg of the build
TEST_CASE("thc_isdf_pivot_symmetry_ranges", "[methods]")
{
  check_thc_isdf_pivot_symmetry("qe_si333_sym",true,true,20);
}

// pivot_selection = "orbit_closed": the list (including the order) equals the golden list of the dense numpy reference
// (reference/orbit_closed_reference.py next to this file: weighted pair densities of the IBZ orbitals with star weights,
// group average, orbit by orbit Cholesky with the members in increasing grid index, orbits ordered by their smallest index)
// on the same fixture, mesh and thresh; make_pivot_symmetry accepts the list and cuts it into one closed block per orbit.
// The golden lists are rank-count independent (the test runs at np 1, 2, 4, 5). pt_extra adds options to the thc ptree.
static void check_orbit_closed_pivots(mf::MF& mf, double ecut_frac, double thresh, std::map<std::string,std::string> const& pt_extra,
                                      std::vector<long> const& golden, long n_orbits)
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto pt = make_thc_ptree(mf.ecutrho()*ecut_frac,1,1024,thresh,1);
  pt.put("pivot_selection","orbit_closed");
  for(auto const& [key,val] : pt_extra) pt.put(key,val);
  methods::thc thc(std::addressof(mf), *mpi, pt);
  nda::range all_rng(-1,-1);
  auto [ri,dXa,dXb] = thc.interpolating_points<HOST_MEMORY>(0,0,all_rng,all_rng);
  auto mesh = thc.get_fft_mesh();
  std::string list;
  for(long i=0; i<ri.size(); ++i) list += (i ? "," : "") + std::to_string(ri.data()[i]);
  app_log(0,"orbit_closed_pivots: mesh {} {} {}, Np = {}: {}", mesh(0), mesh(1), mesh(2), ri.size(), list);
  REQUIRE( ri.size() == long(golden.size()) );
  for(long i=0; i<ri.size(); ++i) REQUIRE( ri.data()[i] == golden[i] );
  nda::array<long,1> closed(ri.size());
  for(long i=0; i<ri.size(); ++i) closed(i) = ri.data()[i];
  auto ps = methods::make_pivot_symmetry(mf, closed, mesh);
  REQUIRE( long(ps.block_start.size()) == n_orbits );
}

static void check_orbit_closed_pivots(std::string const& mf_name, double ecut_frac, double thresh,
                                      std::vector<long> const& golden, long n_orbits)
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, mf_name);
  check_orbit_closed_pivots(mf, ecut_frac, thresh, {}, golden, n_orbits);
}

// Directory ./dir/ holding the QE fixture `fixture` with a Fermi energy at the middle of the gap between band nocc-1 and
// nocc over the IBZ k (System/fermi_energy; nbnd_protected needs one and the fixtures lack it); the other fixture files are
// symlinks. The copy is written on the root. Returns the MF read from it.
static mf::MF make_mf_with_midgap_efermi(std::string const& fixture, std::string const& dir, long nocc)
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf0 = mf::default_MF(mpi, fixture);
  double vbm = -1e10, cbm = 1e10;
  for(long k=0; k<mf0.nkpts_ibz(); ++k) {
    vbm = std::max(vbm, double(mf0.eigval()(0,k,nocc-1)));
    cbm = std::min(cbm, double(mf0.eigval()(0,k,nocc)));
  }
  auto [outdir, pf] = utils::utest_filename(fixture);
  std::string fn = dir + "/" + pf + ".coqui.h5";
  if (mpi->comm.root()) {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    for (auto const& e : std::filesystem::directory_iterator(outdir))
      if (e.path().filename() != pf + ".coqui.h5")
        std::filesystem::create_symlink(std::filesystem::absolute(e.path()), dir + "/" + e.path().filename().string());
    std::filesystem::copy_file(outdir + pf + ".coqui.h5", fn);
    h5::file f(fn, 'a');
    h5::group sgrp = h5::group(f).open_group("System");
    h5::h5_write_attribute(sgrp, "fermi_energy", 0.5*(vbm+cbm));
  }
  mpi->comm.barrier();
  return mf::make_MF(mpi, mf::qe_source, dir + "/", pf, mf::h5_input_type);
}

// Si 333 (operations of order 3), 13^3 mesh, thresh 1e-4: Np = 339 in 30 orbits (271 vectors, 68 members without one); smallest
// relative gap between the largest residual of the chosen orbit and of the best other orbit 8.0e-3, smallest |D(u)/thresh - 1|
// over the visited members 1.6e-3 (reference output, rerun), both far above the round-off of D (~1e-12 relative)
TEST_CASE("thc_orbit_closed_pivots_si333", "[methods]")
{
  check_orbit_closed_pivots("qe_si333_sym",0.3,1e-4,{
    0, 3, 10, 39, 49, 130, 133, 507, 517, 637, 1690, 1693, 1729, 5, 8, 65, 73, 104, 109, 845, 853, 949, 1352, 1357,
    1417, 38, 158, 168, 350, 494, 506, 2030, 2040, 2054, 2066, 2184, 2186, 87, 89, 123, 128, 149, 152, 1023, 1025,
    1131, 1142, 1157, 1166, 1527, 1532, 1599, 1610, 1664, 1670, 1865, 1868, 1937, 1946, 1976, 1982, 113, 125, 126,
    1361, 1469, 1478, 1529, 1530, 1625, 1634, 1638, 1646, 183, 192, 300, 1704, 187, 188, 235, 240, 248, 252, 859, 864,
    924, 1028, 1032, 1080, 197, 203, 275, 353, 359, 365, 372, 443, 444, 1367, 1379, 1380, 211, 214, 250, 523, 526,
    547, 552, 586, 588, 1030, 1054, 1056, 219, 315, 323, 531, 651, 661, 1875, 1883, 1899, 1909, 2003, 2005, 230, 233,
    290, 298, 329, 334, 698, 701, 794, 805, 833, 841, 1538, 1546, 1574, 1585, 1678, 1681, 2045, 2050, 2081, 2089,
    2146, 2149, 244, 304, 309, 868, 976, 985, 1708, 1713, 1756, 1765, 1821, 1825, 267, 271, 319, 1203, 1207, 1275,
    1285, 1327, 1333, 1879, 1951, 1957, 374, 376, 470, 480, 496, 504, 1718, 1728, 1848, 2056, 2064, 2160, 375, 483,
    492, 1887, 1896, 2004, 424, 426, 448, 452, 474, 476, 1048, 1050, 1120, 1128, 1146, 1152, 1384, 1388, 1432, 1440,
    1484, 1488, 1722, 1724, 1770, 1776, 1796, 1800, 450, 1386, 1458, 1464, 549, 550, 562, 718, 554, 558, 614, 623,
    666, 671, 1394, 1403, 1511, 2070, 2075, 2135, 556, 640, 647, 1732, 1739, 1823, 592, 595, 604, 608, 643, 644, 1060,
    1063, 1108, 1115, 1147, 1151, 1228, 1232, 1264, 1271, 1316, 1319, 1735, 1736, 1771, 1775, 1784, 1787, 831, 843,
    844, 1923, 2019, 2027, 2091, 2092, 2175, 2183, 2188, 2195, 915, 921, 993, 1929, 1099, 1111, 1112, 1267, 1268,
    1280, 1168, 1948, 2008, 2013, 1299, 1347, 1351, 1455, 1515, 1520, 2127, 2131, 2139, 2144, 2191, 2192, 1323, 1325,
    1349, 1791, 1793, 1827, 1832, 1853, 1856, 2129, 2165, 2168, 1467, 1468, 1503, 1507, 1516, 1519, 1971, 1975, 2023,
    2140, 2143, 2179, 1492, 1493, 1505, 1804, 1805, 1828, 1831, 1841, 1843, 1973, 1997, 1999
  },30);
}

// pivot_selection = "orbit_closed" on a padded mean field (qe_si333_sym, nbnd = 6, keep_multiplets = true: nbnd_k = 4, 5, 6, 6 at the
// IBZ k, the padded orbitals are zero): the pivot list is closed under the space group (pivots_are_closed) and cut into 22 closed
// blocks, the collocation matrix X is exactly zero on the padded columns [nbnd_k(k), nbnd) at every k, and it obeys
// X(k) = phase X(k_ibz)[perm] at every k to round-off (measured defect 1.3e-15 at np 1 and 4; tolerance 1e-12, the build-time check of
// thc_reader_t allows pivot_collocation_tol = 1e-10).
TEST_CASE("thc_orbit_closed_pivots_padded_si333", "[methods]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto [outdir, prefix] = utils::utest_filename("qe_si333_sym");
  auto mf = std::make_shared<mf::MF>(mf::make_MF(mpi, mf::qe_source, outdir, prefix, mf::h5_input_type, 0.0, 6, true));
  REQUIRE( mf->has_padded_bands() );
  REQUIRE( mf->nbnd_k(0) == 4 );

  // 1. THC build with orbit_closed pivots (its own check of the collocation defect runs at pivot_collocation_tol)
  auto pt = methods::make_thc_reader_ptree(0,"","incore","","bdft",1e-4,mf->ecutrho()*0.3);
  pt.put("pivot_selection","orbit_closed");
  pt.put("ecut_center","q");
  pt.put("use_fft_kR",true);
  methods::thc_reader_t thc(mf, pt);
  // 2. the pivots are closed under the group and cut into closed blocks
  nda::array<long,1> closed(thc.ri());
  REQUIRE( methods::pivots_are_closed(*mf, closed, thc.rho_g().mesh()) );
  auto const& ps = thc.pivot_symmetry();
  REQUIRE( ps.block_start.size() == 22 );
  // 3. X is zero on the padded columns of every k
  for(long k=0; k<mf->nkpts(); ++k)
    for(long b=mf->nbnd_k(k); b<mf->nbnd(); ++b)
      REQUIRE( nda::max_element(nda::abs(thc.X(0,0,k)(nda::range::all,b))) == 0.0 );
  // 4. X(k) = phase X(k_ibz)[perm] at every k
  double defect = methods::pivot_collocation_defect(*mf, ps, thc.X(), mpi->comm);
  app_log(0,"thc_orbit_closed_pivots_padded_si333: Np = {}, {} closed blocks, collocation defect {:.3e}", thc.Np(), ps.block_start.size(), defect);
  REQUIRE( defect <= 1e-12 );
}

// LiH 222 (48 operations), 19^3 mesh, thresh 1e-4: Np = 303 in 18 orbits (212 vectors); margins 1.8e-2 (orbit choice) and 9.4e-3 (thresh)
TEST_CASE("thc_orbit_closed_pivots_lih222", "[methods]")
{
  check_orbit_closed_pivots("qe_lih222_sym",0.3,1e-4,{
    0, 2, 17, 38, 55, 323, 325, 722, 739, 1045, 6137, 6139, 6175, 8, 11, 152, 163, 209, 217, 2888, 2899, 3097, 3971,
    3979, 4123, 41, 52, 59, 71, 111, 112, 268, 269, 309, 321, 328, 339, 725, 736, 779, 793, 988, 991, 1085, 1097,
    1121, 1135, 1349, 1351, 1821, 1822, 2109, 2126, 2128, 2144, 5056, 5057, 5092, 5095, 5111, 5113, 5781, 5793, 5871,
    5888, 6099, 6104, 6142, 6153, 6232, 6248, 6441, 6446, 120, 121, 139, 241, 259, 260, 2172, 2173, 2280, 2287, 2299,
    2305, 2533, 2641, 2647, 4345, 4579, 4592, 4705, 4706, 4921, 4934, 4940, 4952, 382, 395, 400, 414, 647, 648, 742,
    756, 1008, 1785, 1803, 1804, 5435, 5436, 5454, 6231, 6483, 6497, 6591, 6592, 6825, 6839, 6844, 6857, 398, 704,
    721, 6518, 6535, 6841, 407, 515, 521, 749, 875, 882, 2909, 2915, 2927, 2934, 3041, 3042, 4197, 4198, 4305, 4312,
    4324, 4330, 6357, 6364, 6490, 6718, 6724, 6832, 777, 1047, 1062, 6177, 6192, 6462, 782, 790, 934, 1124, 1132,
    1142, 1151, 1294, 1295, 3208, 3209, 3227, 4012, 4030, 4031, 5944, 5945, 6088, 6097, 6107, 6115, 6305, 6449, 6457,
    831, 834, 993, 1005, 1050, 1059, 1857, 1860, 2073, 2088, 2130, 2142, 5097, 5109, 5151, 5166, 5379, 5382, 6180,
    6189, 6234, 6246, 6405, 6408, 1156, 1390, 1403, 5836, 5849, 6083, 1246, 1251, 1300, 1308, 1395, 1398, 2956, 2961,
    3100, 3113, 3195, 3203, 4036, 4044, 4126, 4139, 4278, 4283, 5841, 5844, 5931, 5939, 5988, 5993, 1304, 1322, 1323,
    2668, 2676, 2686, 2695, 2838, 2839, 3028, 3037, 3199, 4040, 4202, 4211, 4400, 4401, 4544, 4553, 4563, 4571, 5916,
    5917, 5935, 1544, 1886, 1904, 1905, 5334, 5335, 5353, 5695, 1914, 2076, 2085, 5154, 5163, 5325, 2367, 2385, 2386,
    3049, 3053, 3067, 3072, 3143, 3144, 3409, 3414, 3504, 3735, 3825, 3830, 4095, 4096, 4167, 4172, 4186, 4190, 4853,
    4854, 4872, 3430, 3448, 3449, 3790, 3791, 3809
  },18);
}

// Si 333 with nbnd_protected = 5 (Fermi energy at midgap, nocc = 4): band weights w = (E_4 - mu)/(E_b - mu) on bands 5..7
// (n_eff != nb) and the unprotected tail [5,8) subtracted from the metric (exclude_unprotected_pairs, on by default). Np = 272 in
// 27 orbits (reference: 202 vectors; margins 1.3e-2 orbit choice, 1.9e-3 thresh). Without the weights or without the tail the
// list is another one (only the weights dropped: 304 points, only the tail dropped: 249 points, neither: 339 points), so this golden
// list fails if either is dropped.
TEST_CASE("thc_orbit_closed_pivots_si333_weights_tail", "[methods]")
{
  auto mf = make_mf_with_midgap_efermi("qe_si333_sym","./si333_efermi",4);
  check_orbit_closed_pivots(mf,0.3,1e-4,{{"nbnd_protected","5"}},{
    3, 10, 39, 49, 130, 133, 507, 517, 637, 1690, 1693, 1729, 5, 8, 65, 73, 104, 109, 845, 853, 949, 1352, 1357, 1417, 38,
    158, 168, 350, 494, 506, 2030, 2040, 2054, 2066, 2184, 2186, 63, 147, 154, 687, 819, 830, 1863, 1870, 1911, 1922,
    2002, 2006, 113, 125, 126, 1361, 1469, 1478, 1529, 1530, 1625, 1634, 1638, 1646, 183, 192, 300, 1704, 185, 190, 209,
    216, 274, 276, 521, 528, 612, 1366, 1368, 1392, 194, 326, 337, 2042, 2053, 2185, 197, 203, 275, 353, 359, 365, 372,
    443, 444, 1367, 1379, 1380, 225, 693, 729, 732, 244, 304, 309, 868, 976, 985, 1708, 1713, 1756, 1765, 1821, 1825, 267,
    271, 319, 1203, 1207, 1275, 1285, 1327, 1333, 1879, 1951, 1957, 374, 376, 470, 480, 496, 504, 1718, 1728, 1848, 2056,
    2064, 2160, 375, 483, 492, 1887, 1896, 2004, 411, 414, 447, 453, 486, 489, 879, 882, 951, 960, 990, 996, 1383, 1389,
    1419, 1428, 1497, 1500, 1890, 1893, 1926, 1932, 1965, 1968, 450, 1386, 1458, 1464, 554, 558, 614, 623, 666, 671, 1394,
    1403, 1511, 2070, 2075, 2135, 675, 2079, 2187, 2196, 737, 797, 802, 1577, 1582, 1642, 916, 920, 928, 933, 980, 981,
    1084, 1089, 1149, 1760, 1761, 1773, 987, 1011, 1013, 1767, 1851, 1858, 2103, 2105, 2163, 2170, 2189, 2194, 1099, 1111,
    1112, 1267, 1268, 1280, 1168, 1948, 2008, 2013, 1299, 1347, 1351, 1455, 1515, 1520, 2127, 2131, 2139, 2144, 2191,
    2192, 1323, 1325, 1349, 1791, 1793, 1827, 1832, 1853, 1856, 2129, 2165, 2168, 1480, 1504, 1506, 1636, 1672, 1675,
    1972, 1974, 1984, 1987, 2010, 2011, 1648, 1649, 1660, 1662, 1673, 1674, 1816, 1818, 1842, 1985, 1986, 1998
  },27);
}

// Same with exclude_unprotected_pairs = false: weights only. Np = 249 in 25 orbits (reference: 205 vectors; margins 4.2e-3, 1.4e-3)
TEST_CASE("thc_orbit_closed_pivots_si333_weights_only", "[methods]")
{
  auto mf = make_mf_with_midgap_efermi("qe_si333_sym","./si333_efermi_notail",4);
  check_orbit_closed_pivots(mf,0.3,1e-4,{{"nbnd_protected","5"},{"exclude_unprotected_pairs","false"}},{
    0, 3, 10, 39, 49, 130, 133, 507, 517, 637, 1690, 1693, 1729, 5, 8, 65, 73, 104, 109, 845, 853, 949, 1352, 1357, 1417,
    38, 158, 168, 350, 494, 506, 2030, 2040, 2054, 2066, 2184, 2186, 63, 147, 154, 687, 819, 830, 1863, 1870, 1911, 1922,
    2002, 2006, 98, 103, 163, 1190, 1195, 1274, 1286, 1339, 1346, 2035, 2119, 2126, 113, 125, 126, 1361, 1469, 1478, 1529,
    1530, 1625, 1634, 1638, 1646, 183, 192, 300, 1704, 194, 326, 337, 2042, 2053, 2185, 197, 203, 275, 353, 359, 365, 372,
    443, 444, 1367, 1379, 1380, 244, 304, 309, 868, 976, 985, 1708, 1713, 1756, 1765, 1821, 1825, 267, 271, 319, 1203,
    1207, 1275, 1285, 1327, 1333, 1879, 1951, 1957, 375, 483, 492, 1887, 1896, 2004, 386, 389, 458, 467, 497, 503, 542,
    545, 626, 636, 665, 672, 1550, 1559, 1562, 1572, 1679, 1680, 2057, 2063, 2069, 2076, 2147, 2148, 398, 402, 446, 454,
    498, 502, 710, 714, 782, 792, 834, 840, 1382, 1390, 1406, 1416, 1510, 1512, 2058, 2062, 2082, 2088, 2134, 2136, 450,
    1386, 1458, 1464, 549, 550, 562, 718, 556, 640, 647, 1732, 1739, 1823, 675, 2079, 2187, 2196, 736, 738, 784, 790, 810,
    814, 1408, 1414, 1486, 1746, 1750, 1798, 1099, 1111, 1112, 1267, 1268, 1280, 1143, 1179, 1182, 1611, 1683, 1689, 2115,
    2118, 2151, 2157, 2190, 2193, 1168, 1948, 2008, 2013, 1467, 1468, 1503, 1507, 1516, 1519, 1971, 1975, 2023, 2140,
    2143, 2179, 1492, 1493, 1505, 1804, 1805, 1828, 1831, 1841, 1843, 1973, 1997, 1999
  },25);
}

// pivot_selection = "orbit_closed" takes whole orbits, so it cannot reach a requested number of points: nIpts > 0 aborts
// (MPI_Abort, hidden case registered as test_methods_eri_orbit_closed_nIpts_abort, CMakeLists.txt).
TEST_CASE("thc_orbit_closed_nIpts_abort", "[.orbit_closed_nIpts_abort]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, "qe_si333_sym");
  auto pt = make_thc_ptree(mf.ecutrho()*0.3,1,1024,1e-4,1);
  pt.put("pivot_selection","orbit_closed");
  methods::thc thc(std::addressof(mf), *mpi, pt);
  nda::range all_rng(-1,-1);
  auto [ri,dXa,dXb] = thc.interpolating_points<HOST_MEMORY>(0,100,all_rng,all_rng);
  FAIL("orbit_closed with nIpts = 100 did not abort");
}

// pivot_selection = "orbit_closed" on a mean field whose only symmetry is the identity (qe_lih222: no orbits to close) aborts at
// the construction (registered as test_methods_eri_orbit_closed_nosym_abort).
TEST_CASE("thc_orbit_closed_nosym_abort", "[.orbit_closed_nosym_abort]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, "qe_lih222");
  auto pt = make_thc_ptree(mf.ecutrho()*0.3,1,1024,1e-4,1);
  pt.put("pivot_selection","orbit_closed");
  methods::thc thc(std::addressof(mf), *mpi, pt);
  FAIL("orbit_closed on a mean field without symmetry did not abort");
}

// use_fft_kR abort when a band window cuts a degenerate set at a time-reversal invariant k: si333 a_range [0,2) cuts the
// triplet of bands [1,3] at Gamma, so max|Im T|/max|T| = 3.2e-2 there (measured, per leg over the TRIM rows), far above the 1e-6 tolerance. The
// abort is MPI_Abort, so the case is hidden from the normal run and registered as the ctest test
// test_methods_eri_fft_kR_trim_abort, which passes when the run prints the abort message (CMakeLists.txt).
TEST_CASE("thc_use_fft_kR_trim_abort", "[.trim_abort]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, "qe_si333_sym");
  auto pt = make_thc_ptree(mf.ecutrho()*0.3,1,1024,1e-4,1);
  pt.put("use_fft_kR",true);
  methods::thc thc(std::addressof(mf), *mpi, pt);
  long nbnd = mf.nbnd();
  nda::range a_rng(2), b_rng(nbnd);
  auto [ri,dXa,dXb] = thc.interpolating_points<HOST_MEMORY>(0,nbnd*4,a_rng,b_rng);
  thc.evaluate<HOST_MEMORY>(ri,dXa,dXb,false,a_rng,b_rng);
  FAIL("the build with a window cutting a degenerate set at a TRIM point did not abort");
}

// ecut_center = "q": more interpolating points than plane waves of the smallest Coulomb sphere (min_q |S_q| = 59 at ecut = 5 a.u. on
// LiH 2x2x2) make S singular, so the pivot search itself refuses to return them (this is all make_thc_pivots calls). The abort is
// MPI_Abort, so the case is hidden from the normal run and registered as the ctest test test_methods_eri_npts_search_abort,
// which passes when the run prints the message (CMakeLists.txt).
TEST_CASE("thc_npts_vs_pw_search_abort", "[.npts_search_abort]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, "qe_lih222");
  auto pt = make_thc_ptree(5.0,1,1024,1e-12,1);
  pt.put("ecut_center","q");
  methods::thc thc(std::addressof(mf), *mpi, pt);
  nda::range all_rng(-1,-1);
  auto [ri,dXa,dXb] = thc.interpolating_points<HOST_MEMORY>(0,300,all_rng,all_rng);
  FAIL("the pivot search returned more interpolating points than plane waves without aborting");
}

// The same bound for pivots that do not come from the search (pivot_file): 300 grid points as pivots, collocation matrices from
// interpolating_basis, and the fit (thc::evaluate -> intvec_impl) must refuse them. Registered as
// test_methods_eri_npts_pivot_file_abort (CMakeLists.txt).
TEST_CASE("thc_npts_vs_pw_pivot_file_abort", "[.npts_pivot_file_abort]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, "qe_lih222");
  auto pt = make_thc_ptree(5.0,1,1024,1e-12,1);
  pt.put("ecut_center","q");
  methods::thc thc(std::addressof(mf), *mpi, pt);
  long nnr = thc.get_rho_g().nnr();
  REQUIRE( nnr > 300 );
  nda::array<long,1> ri(300);
  for(long i=0; i<300; ++i) ri(i) = i*(nnr/300);
  nda::range all_rng(-1,-1);
  auto [dXa,dXb] = thc.interpolating_basis<HOST_MEMORY>(ri,0,all_rng,all_rng);
  thc.evaluate<HOST_MEMORY>(ri,dXa,dXb,false,all_rng,all_rng);
  FAIL("the fit of more pivots than plane waves from a pivot list did not abort");
}

// use_fft_kR abort at the construction for a mean field without time-reversal pairs (noinv): the 2x2x3 LiH mesh has k-points
// with a reduced coordinate 1/3 that have no partner and are not time-reversal invariant. The abort is MPI_Abort, so the
// case is hidden from the normal run and registered as the ctest test test_methods_eri_fft_kR_no_trev_abort, which
// passes when the run prints the message (CMakeLists.txt).
TEST_CASE("thc_use_fft_kR_no_trev_abort", "[.no_trev_abort]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, "qe_lih223");
  REQUIRE( mf.nkpts_trev_pairs() == 0 );
  auto pt = make_thc_ptree(mf.ecutrho()*0.3,1,1024,1e-4,1);
  pt.put("use_fft_kR",true);
  methods::thc thc(std::addressof(mf), *mpi, pt);
  FAIL("use_fft_kR with k-points without a time-reversal partner did not abort");
}

// use_fft_kR abort at the construction for npol = 2 (GaAs with spin-orbit): T per spinor component is not real at the
// time-reversal invariant k-points. Registered as test_methods_eri_fft_kR_npol2_abort (CMakeLists.txt), as above.
TEST_CASE("thc_use_fft_kR_npol2_abort", "[.npol2_abort]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, "qe_GaAs222_so");
  REQUIRE( mf.npol_in_basis() == 2 );
  auto pt = make_thc_ptree(mf.ecutrho()*0.3,1,1024,1e-4,1);
  pt.put("use_fft_kR",true);
  methods::thc thc(std::addressof(mf), *mpi, pt);
  FAIL("use_fft_kR with npol = 2 did not abort");
}

TEST_CASE("thc_ecut_center_q_geometry", "[methods]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, "qe_lih222_sym");

  auto pt = make_thc_ptree(mf.ecutrho()*0.3,1,1024,1e-4,1);
  pt.put("ecut_center","q");
  methods::thc thc(std::addressof(mf), *mpi, pt);
  REQUIRE( thc.get_ecut_center() == "q" );
  auto const& rho_g = thc.get_rho_g();
  auto const& recv = mf.recv();
  auto mesh = rho_g.mesh();
  double ecut = rho_g.ecut();
  nda::array<double,1> dk0(3);
  dk0() = 0.0;

  // (a)
  {
    auto [miller,gcart,in_sphere] = grids::sphere_labels(rho_g.gv_to_fft(),mesh,recv,ecut,dk0);
    REQUIRE( rho_g.size() > 0 );
    for(long g=0; g<rho_g.size(); ++g) {
      REQUIRE( in_sphere(g) );
      for(int a=0; a<3; ++a) REQUIRE( gcart(g,a) == rho_g.g_vectors()(g,a) );  // bitwise
    }
  }

  // lattice rotations: R b_i = sum_j M_ij b_j with M integer and R orthogonal, i.e. R = B^T M^T B^-T (B: rows b_i)
  using mat_t = std::array<std::array<double,3>,3>;
  auto matmul = [](mat_t const& X, mat_t const& Y) {
    mat_t Z{};
    for(int i=0; i<3; ++i) for(int j=0; j<3; ++j) for(int k=0; k<3; ++k) Z[i][j] += X[i][k]*Y[k][j];
    return Z;
  };
  auto matT = [](mat_t const& X) {
    mat_t Z{};
    for(int i=0; i<3; ++i) for(int j=0; j<3; ++j) Z[i][j] = X[j][i];
    return Z;
  };
  mat_t B{}, Binv{};
  {
    nda::matrix<double> Bn(3,3);
    for(int i=0; i<3; ++i) for(int j=0; j<3; ++j) Bn(i,j) = recv(i,j);
    nda::inverse3_in_place(Bn);
    for(int i=0; i<3; ++i) for(int j=0; j<3; ++j) { B[i][j] = recv(i,j); Binv[i][j] = Bn(i,j); }
  }
  std::vector<mat_t> rots;
  for(long code=0; code<19683; ++code) {
    mat_t M{};
    long c = code;
    for(int i=0; i<3; ++i) for(int j=0; j<3; ++j) { M[i][j] = double(c%3-1); c/=3; }
    mat_t R = matmul(matmul(matT(B),matT(M)),matT(Binv));
    mat_t RRt = matmul(R,matT(R));
    bool ortho = true, ident = true;
    for(int i=0; i<3; ++i) for(int j=0; j<3; ++j) {
      ortho = ortho and (std::abs(RRt[i][j]-(i==j?1.0:0.0)) < 1e-8);
      ident = ident and (std::abs(R[i][j]-(i==j?1.0:0.0)) < 1e-8);
    }
    if(ortho and not ident) rots.push_back(R);
  }
  REQUIRE( rots.size() > 0 );
  auto apply = [](mat_t const& R, std::array<double,3> const& w) {
    std::array<double,3> v{};
    for(int i=0; i<3; ++i) for(int j=0; j<3; ++j) v[i] += R[i][j]*w[j];
    return v;
  };

  // (b)
  auto key = [](std::array<double,3> const& w) {
    return std::array<long,3>{long(std::llround(w[0]*1e6)),long(std::llround(w[1]*1e6)),long(std::llround(w[2]*1e6))};
  };
  long nfail_q = 0, nfail_origin_umklapp = 0, nfail_origin_plain = 0, numklapp = 0;
  // G axis of the interpolating vectors: union of the slots of S_q over the IBZ q, rho_g first
  nda::array<double,2> dk_list(mf.nqpts_ibz(),3);
  for(long iq=0; iq<mf.nqpts_ibz(); ++iq)
    for(int a=0; a<3; ++a) dk_list(iq,a) = -mf.Qpts()(iq,a);
  auto U = grids::sphere_union_slots(rho_g.gv_to_fft(),mesh,recv,ecut,dk_list);
  REQUIRE( U.size() >= rho_g.size() );
  for(long g=0; g<rho_g.size(); ++g) REQUIRE( U(g) == rho_g.gv_to_fft(g) );
  for(long iq=0; iq<mf.nqpts_ibz(); ++iq) {
    std::array<double,3> Q{mf.Qpts()(iq,0),mf.Qpts()(iq,1),mf.Qpts()(iq,2)};
    nda::array<double,1> dk(3);
    for(int a=0; a<3; ++a) dk(a) = -Q[a];
    auto [miller,gcart,in_sphere] = grids::sphere_labels(U,mesh,recv,ecut,dk);
    std::set<std::array<long,3>> Sq, So;
    std::vector<std::array<double,3>> wq, wo;
    for(long g=0; g<U.size(); ++g) {
      std::array<double,3> w;
      for(int a=0; a<3; ++a) w[a] = gcart(g,a) - Q[a];
      if(in_sphere(g)) { Sq.insert(key(w)); wq.push_back(w); }
    }
    for(long g=0; g<rho_g.size(); ++g) {
      std::array<double,3> wg;
      for(int a=0; a<3; ++a) wg[a] = rho_g.g_vectors()(g,a) - Q[a];
      So.insert(key(wg)); wo.push_back(wg);
    }
    for(auto const& R : rots) {
      // R Q = Q + G0 with G0 in the reciprocal lattice: crystal coordinates (R Q - Q) B^-1
      auto RQ = apply(R,Q);
      bool in_lg = true, umklapp = false;
      for(int j=0; j<3; ++j) {
        double x = 0.0;
        for(int a=0; a<3; ++a) x += (RQ[a]-Q[a]) * Binv[a][j];
        in_lg = in_lg and (std::abs(x-std::round(x)) < 1e-8);
        umklapp = umklapp or (std::abs(std::round(x)) > 0.5);
      }
      if(not in_lg) continue;
      if(umklapp) ++numklapp;
      auto equal_sets = [&](std::vector<std::array<double,3>> const& ws, std::set<std::array<long,3>> const& S) {
        for(auto const& w : ws) if(S.count(key(apply(R,w))) == 0) return false;
        return true;
      };
      if(not equal_sets(wq,Sq)) ++nfail_q;
      if(not equal_sets(wo,So)) { if(umklapp) ++nfail_origin_umklapp; else ++nfail_origin_plain; }
    }
  }
  app_log(2, "thc_ecut_center_q_geometry: umklapp (q,R) pairs: {}, failures: q {}, origin umklapp {}, origin plain {}",
          numklapp, nfail_q, nfail_origin_umklapp, nfail_origin_plain);
  REQUIRE( numklapp > 0 );
  REQUIRE( nfail_q == 0 );               // the q-centred sphere is invariant under every little-group rotation
  REQUIRE( nfail_origin_plain == 0 );
  REQUIRE( nfail_origin_umklapp > 0 );   // teeth: the origin-centred sphere is not, for umklapp rotations

  // (c) collision count of max_aliases
  double ecut_max = grids::shifted_sphere_ecut_max(mesh,recv);
  REQUIRE( ecut_max > ecut );  // the mesh of this fixture holds the sphere alias-free (else thc has enlarged it)
  {
    std::mt19937 gen(7);
    std::uniform_real_distribution<double> uni(-1.0,1.0);
    nda::array<double,1> dk(3);
    for(int trial=0; trial<10; ++trial) {
      for(int a=0; a<3; ++a) dk(a) = 2.0*uni(gen);
      REQUIRE( max_aliases(mesh,recv,0.999*ecut_max,dk) <= 1 );
    }
  }
  {
    auto dk = dk_at_shortest_superlattice_midpoint(mesh,recv);
    REQUIRE( max_aliases(mesh,recv,1.001*ecut_max,dk) >= 2 );
  }
}

// grids::enlarge_mesh_for_shifted_sphere on a simple-cubic cell whose sphere radius in units of |b| has the fractional
// part 0.7: find_fft_mesh boxes the origin-centred sphere with N = 11, but N |b| < 2 sqrt(2 ecut), so a slot can carry
// two aliases of the q-centred sphere; the enlarged mesh (13) cannot.
TEST_CASE("thc_ecut_center_mesh_enlarge", "[methods]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  double b = 2.0*3.14159265358979323846/10.0;
  nda::array<double,2> recv(3,3);
  recv() = 0.0;
  for(int i=0; i<3; ++i) recv(i,i) = b;
  double ecut = 0.5*std::pow(5.7*b,2);
  std::vector<utils::symm_op> symm(1);
  symm[0].R() = 0.0; symm[0].Rinv() = 0.0; symm[0].ft() = 0.0;
  for(int i=0; i<3; ++i) { symm[0].R(i,i) = 1.0; symm[0].Rinv(i,i) = 1.0; }

  nda::array<int,1> mesh = grids::find_fft_mesh(mpi->comm,ecut,recv,symm);
  REQUIRE( mesh(0) == 11 );
  REQUIRE( ecut >= grids::shifted_sphere_ecut_max(mesh,recv) );
  // teeth: the sphere centred at the midpoint of the shortest superlattice vector puts two aliases on one slot
  REQUIRE( max_aliases(mesh,recv,ecut,dk_at_shortest_superlattice_midpoint(mesh,recv)) >= 2 );

  nda::array<int,1> mesh2 = grids::enlarge_mesh_for_shifted_sphere(mesh,ecut,recv,symm);
  REQUIRE( mesh2(0) == 13 );
  REQUIRE( mesh2(1) == 13 );
  REQUIRE( mesh2(2) == 13 );
  REQUIRE( ecut < grids::shifted_sphere_ecut_max(mesh2,recv) );
  REQUIRE( max_aliases(mesh2,recv,ecut,dk_at_shortest_superlattice_midpoint(mesh2,recv)) <= 1 );
  // a mesh that already holds is returned unchanged
  nda::array<int,1> mesh3 = grids::enlarge_mesh_for_shifted_sphere(mesh2,ecut,recv,symm);
  REQUIRE( mesh3(0) == mesh2(0) );
}

// thc with ecut_center = "q" on a simple-cubic mean field (SrVO3, ecut = 1.4 ecutwfc): the FFT mesh of the origin sphere
// (find_fft_mesh) is too small for the q-centred sphere, so the constructor enlarges it (and logs it); the build then
// runs on the larger mesh (swfc_to_rho, pivot search, Muv). The mesh is the one of grids::enlarge_mesh_for_shifted_sphere
// and holds the sphere alias-free, while "origin" keeps the find_fft_mesh mesh.
TEST_CASE("thc_ecut_center_mesh_enlarge_wiring", "[methods]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf = mf::default_MF(mpi, "qe_svo222_sym");
  REQUIRE( mf.has_wfc_grid() );
  double ecut = 1.4*mf.wfc_truncated_grid()->ecut();

  auto pt_origin = make_thc_ptree(ecut,1,1024,1e-3,1);
  methods::thc thc_origin(std::addressof(mf), *mpi, pt_origin);
  auto mesh0 = thc_origin.get_fft_mesh();

  auto pt_q = make_thc_ptree(ecut,1,1024,1e-3,1);
  pt_q.put("ecut_center","q");
  methods::thc thc_q(std::addressof(mf), *mpi, pt_q);
  auto mesh = thc_q.get_fft_mesh();

  // the origin mesh is not alias-free for this ecut, the enlarged one is
  nda::array<int,1> m0(3);
  for(int i=0; i<3; ++i) m0(i) = int(mesh0(i));
  REQUIRE( thc_origin.get_rho_g().ecut() >= grids::shifted_sphere_ecut_max(m0,mf.recv()) );
  auto expected = grids::enlarge_mesh_for_shifted_sphere(m0,thc_origin.get_rho_g().ecut(),mf.recv(),mf.symm_list());
  for(int i=0; i<3; ++i) {
    REQUIRE( mesh(i) == expected(i) );
    REQUIRE( mesh(i) > mesh0(i) );
  }
  nda::array<int,1> m(3);
  for(int i=0; i<3; ++i) m(i) = int(mesh(i));
  REQUIRE( thc_q.get_rho_g().ecut() < grids::shifted_sphere_ecut_max(m,mf.recv()) );
  // the same sphere of G at dk = 0
  REQUIRE( thc_q.get_rho_g().size() == thc_origin.get_rho_g().size() );

  // the build runs on the larger mesh
  auto [ri,Xa,Xb] = thc_q.interpolating_points<HOST_MEMORY>();
  REQUIRE( ri.size() > 0 );
  auto Muv = thc_q.evaluate<HOST_MEMORY>(ri,Xa,Xb);
}

} // bdft_tests
