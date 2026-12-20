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

#include <algorithm>
#include <random>
#include "catch2/catch.hpp"

#include "configuration.hpp"
#include "IO/AppAbort.hpp"
#include "IO/app_loggers.h"

#include "nda/nda.hpp"
#include "numerics/fft/nda.hpp"
#include "numerics/fft/fft_kR.hpp"
#include "utilities/test_common.hpp"

namespace bdft_tests
{

template <int Rank> using shape_t = std::array<long, Rank>;

template<typename T, MEMORY_SPACE MEM>
void basic_plan_c()
{
  using namespace math::fft; 
  const int N = 8;

  { // 1D tests
    nda::array<T, 1> y(N), y1(N);
    memory::array<MEM, T, 1> y0(N);
    {
      nda::array<T, 1> yt(N);
      utils::fillRandomArray(yt);
      y0=yt;
    }

    {
      memory::array<MEM, T, 1> yt(N);
      auto p = create_plan(yt);
      yt=y0;
      fwdfft(p,yt);
      y1=yt; 
      invfft(p,yt);
      y=yt; 
      destroy_plan(p);
    }
    { 
      memory::array<MEM, T, 1> A(N+3);
      auto Av = A(nda::range(0,N));
      auto p = create_plan(Av);
      Av = y0; 
      fwdfft(p,Av);
      REQUIRE(y1==nda::to_host(Av));
      invfft(p,Av);
      REQUIRE(y==nda::to_host(Av));
      destroy_plan(p);
    }
    {
      memory::array<MEM, T, 1> A(N), B(N);
      auto p = create_plan(A,B);
      A = y0;
      fwdfft(p,A,B);
      REQUIRE(y1==nda::to_host(B));
      invfft(p,B,A);
      REQUIRE(y==nda::to_host(A));
      destroy_plan(p);
    }
    {
      memory::array<MEM, T, 2> A(3,N);
      auto p = create_plan_many(A);
      for( int i=0; i<3; i++ ) A(i,nda::range::all) = y0;
      fwdfft(p,A);
      for( int i=0; i<3; i++  ) REQUIRE(y1==nda::to_host(A(i,nda::range::all)));
      invfft(p,A);
      for( int i=0; i<3; i++  ) REQUIRE(y==nda::to_host(A(i,nda::range::all)));
      destroy_plan(p);
    }
    {
      memory::array<MEM, T, 2> A(3,N), B(3,N);
      auto p = create_plan_many(A,B);
      for( int i=0; i<3; i++ ) A(i,nda::range::all) = y0;
      fwdfft(p,A,B);
      for( int i=0; i<3; i++  ) REQUIRE(y1==nda::to_host(B(i,nda::range::all)));
      invfft(p,B,A);
      for( int i=0; i<3; i++  ) REQUIRE(y==nda::to_host(A(i,nda::range::all)));
      destroy_plan(p);
    }
  } // 1D tests
  { // 3D tests
    nda::array<T, 3> y(N,N,N),y1(N,N,N);
    memory::array<MEM, T, 3> y0(N,N,N);
    {
      nda::array<T, 3> yt(N,N,N);
      utils::fillRandomArray(yt, -1.0, 1.0);
      y0=yt;
    }
    { 
      memory::array<MEM, T, 3> yt(N,N,N);
      auto p = create_plan(yt);
      yt=y0;
      fwdfft(p,yt);
      y1=yt;
      invfft(p,yt);
      y=yt;
      destroy_plan(p);
    } 
    {
      memory::array<MEM, T, 3> A(N,N,N);
      auto p = create_plan(A);
      A=y0;
      fwdfft(p,A);
      REQUIRE(y1==nda::to_host(A));
      invfft(p,A);
      REQUIRE(y==nda::to_host(A));
      destroy_plan(p);
    }
    { 
      memory::array<MEM, T, 3> A(N,N,N), B(N,N,N);
      auto p = create_plan(A,B);
      A=y0;
      fwdfft(p,A,B);
      REQUIRE(y1==nda::to_host(B));
      invfft(p,B,A);
      REQUIRE(y==nda::to_host(A));
      destroy_plan(p);
    } 
    {
      memory::array<MEM, T, 1> A(N*N*N);
      auto A_v = nda::reshape(A, shape_t<3>{N,N,N});
      auto p = create_plan(A_v);
      A_v=y0;	
      fwdfft(p,A_v);
      REQUIRE(y1==nda::to_host(A_v));
      invfft(p,A_v);
      REQUIRE(y==nda::to_host(A_v));
      destroy_plan(p);
    }
    {
      memory::array<MEM, T, 1> A(N*N*N), B(N*N*N);
      auto A_v = nda::reshape(A, shape_t<3>{N,N,N});
      auto B_v = nda::reshape(B, shape_t<3>{N,N,N});
      auto p = create_plan(A_v,B_v); 
      A_v=y0;	
      fwdfft(p,A_v,B_v);
      REQUIRE(y1==nda::to_host(B_v));
      invfft(p,B_v,A_v);
      REQUIRE(y==nda::to_host(A_v));
      destroy_plan(p);
    }
    if constexpr(MEM == HOST_MEMORY)  // no non-contiguous copies for rank>2 in device
    { 
      memory::array<MEM, T, 3> A(N+1,N+2,N+3);
      auto r = nda::range(0,N);
      auto A_v = A(r,r,r);
      auto p = create_plan(A_v);
      A_v=y0;
      fwdfft(p,A_v);
      REQUIRE(y1==nda::to_host(A_v));
      invfft(p,A_v);
      REQUIRE(y==nda::to_host(A_v));
      destroy_plan(p);
    } 
    if constexpr(MEM == HOST_MEMORY)  // no non-contiguous copies for rank>2 in device
    {
      memory::array<MEM, T, 3> A(N+1,N+2,N+3), B(N+3,N+1,N+2);
      auto r = nda::range(0,N);
      auto A_v = A(r,r,r);
      auto B_v = B(r,r,r);
      auto p = create_plan(A_v,B_v);
      A_v=y0;
      fwdfft(p,A_v,B_v);
      REQUIRE(y1==nda::to_host(B_v));
      A_v=B_v;
      invfft(p,A_v,B_v);
      REQUIRE(y==nda::to_host(B_v));
      destroy_plan(p);
    }
    { 
      memory::array<MEM, T, 4> A(3,N,N,N); 
      auto p = create_plan_many(A);
      for( int i=0; i<3; i++ ) A(i,nda::ellipsis{}) = y0;
      fwdfft(p,A);
      for( int i=0; i<3; i++  ) REQUIRE(y1==nda::to_host(A(i,nda::ellipsis{})));
      invfft(p,A);
      for( int i=0; i<3; i++  ) REQUIRE(y==nda::to_host(A(i,nda::ellipsis{})));
      destroy_plan(p);
    }
    { 
      memory::array<MEM, T, 4> A(3,N,N,N),B(3,N,N,N);
      auto p = create_plan_many(A,B);
      for( int i=0; i<3; i++ ) A(i,nda::ellipsis{}) = y0;
      fwdfft(p,A,B);
      for( int i=0; i<3; i++  ) REQUIRE(y1==nda::to_host(B(i,nda::ellipsis{})));
      invfft(p,B,A);
      for( int i=0; i<3; i++  ) REQUIRE(y==nda::to_host(A(i,nda::ellipsis{})));
      destroy_plan(p);
    }    
    if constexpr(MEM == HOST_MEMORY)  // no non-contiguous copies for rank>2 in device
    { 
      memory::array<MEM, T, 4> A(3,N+1,N+2,N+3);
      auto r = nda::range(0,N);
      auto A_v = A(nda::range::all,r,r,r);       
      auto p = create_plan_many(A_v);
      for( int i=0; i<3; i++ ) A_v(i,nda::ellipsis{}) = y0;
      fwdfft(p,A_v);
      for( int i=0; i<3; i++  ) REQUIRE(y1==nda::to_host(A_v(i,nda::ellipsis{})));
      invfft(p,A_v);
      for( int i=0; i<3; i++  ) REQUIRE(y==nda::to_host(A_v(i,nda::ellipsis{})));
      destroy_plan(p);
    }
    if constexpr(MEM == HOST_MEMORY)  // no non-contiguous copies for rank>2 in device
    {
      memory::array<MEM, T, 4> A(3,N+1,N+2,N+3),B(3,N+1,N+2,N+3);
      auto r = nda::range(0,N);
      auto A_v = A(nda::range::all,r,r,r);
      auto B_v = B(nda::range::all,r,r,r);
      auto p = create_plan_many(A_v,B_v);
      for( int i=0; i<3; i++ ) A_v(i,nda::ellipsis{}) = y0;
      fwdfft(p,A_v,B_v);
      for( int i=0; i<3; i++  ) REQUIRE(y1==nda::to_host(B_v(i,nda::ellipsis{})));
      invfft(p,B_v,A_v);
      for( int i=0; i<3; i++  ) REQUIRE(y==nda::to_host(A_v(i,nda::ellipsis{})));
      destroy_plan(p);
    }
    {
      memory::array<MEM, T, 3> A(y0);
      fwdfft(A);
      REQUIRE(y1==nda::to_host(A));
      invfft(A);
      REQUIRE(y==nda::to_host(A));
    }
    { 
      memory::array<MEM, T, 3> A(y0), B(N,N,N);
      fwdfft(A,B);
      REQUIRE(y1==nda::to_host(B));
      invfft(B,A);
      REQUIRE(y==nda::to_host(A));
    }
    if constexpr(MEM == HOST_MEMORY)  // no non-contiguous copies for rank>2 in device
    {
      memory::array<MEM, T, 4> A(3,N+1,N+2,N+3);
      auto r = nda::range(0,N);
      auto A_v = A(nda::range::all,r,r,r);
      for( int i=0; i<3; i++ ) A_v(i,nda::ellipsis{}) = y0;
      fwdfft_many(A_v);
      for( int i=0; i<3; i++  ) REQUIRE(y1==nda::to_host(A_v(i,nda::ellipsis{})));
      invfft_many(A_v);
      for( int i=0; i<3; i++  ) REQUIRE(y==nda::to_host(A_v(i,nda::ellipsis{})));
    }
    if constexpr(MEM == HOST_MEMORY)  // no non-contiguous copies for rank>2 in device
    {
      memory::array<MEM, T, 4> A(3,N+1,N+2,N+3),B(3,N+2,N+3,N+1);
      auto r = nda::range(0,N);
      auto A_v = A(nda::range::all,r,r,r);
      auto B_v = B(nda::range::all,r,r,r);
      for( int i=0; i<3; i++ ) A_v(i,nda::ellipsis{}) = y0;
      fwdfft_many(A_v,B_v);
      for( int i=0; i<3; i++  ) REQUIRE(y1==nda::to_host(B_v(i,nda::ellipsis{})));
      invfft_many(B_v,A_v);
      for( int i=0; i<3; i++  ) REQUIRE(y==nda::to_host(A_v(i,nda::ellipsis{})));
    }
  } // 3D tests
}

TEST_CASE("fft_nda", "[fft]")
{
 basic_plan_c<ComplexType,HOST_MEMORY>();
#if defined(ENABLE_DEVICE)
 basic_plan_c<ComplexType,DEVICE_MEMORY>();
#endif
}

// fft_kR_t::k_to_R_tr (time-reversal-reduced rows + conjugate fill) vs (a) fft_kR_t::k_to_R on the explicitly
// conjugate-completed full-mesh input and (b) a direct DFT (1/nk) Σ_k e^{-ik.R} F(k); and the row-prefix R_to_k vs
// the first rows of the full R_to_k. Non-cubic mesh with TRIM points, scrambled k list, input/output as column
// sub-ranges of wider arrays. Tolerance 1e-13 relative: FFT vs DFT round-off.
#if defined(ENABLE_FFTW)
static void check_fft_kR_tr(std::array<long,3> n)
{
  using nda::range;
  const long nk = n[0]*n[1]*n[2];
  const long nc = 300;                      // three column blocks (128, 128, 44): exercises the c0 offsets and a short last block
  const double a[3] = {2.0, 3.0, 5.0};      // orthorhombic lattice
  nda::array<double,2> lattv(3,3); lattv() = 0.0;
  for(int i=0; i<3; ++i) lattv(i,i) = a[i];
  nda::array<long,1> kp_grid = {n[0], n[1], n[2]};

  // scrambled k list: kl(i) = mesh digits (m0,m1,m2) of the i-th k-point
  std::vector<std::array<long,3>> kl;
  for(long i=0; i<n[0]; ++i) for(long j=0; j<n[1]; ++j) for(long k=0; k<n[2]; ++k) kl.push_back({i,j,k});
  std::mt19937 gen(1234);
  std::shuffle(kl.begin(), kl.end(), gen);
  nda::array<double,2> kpts(nk,3);
  for(long i=0; i<nk; ++i)
    for(int d=0; d<3; ++d) kpts(i,d) = 2.0*M_PI*double(kl[i][d])/double(n[d])/a[d];
  auto index_of = [&](std::array<long,3> m) {
    for(long i=0; i<nk; ++i) if(kl[i]==m) return i;
    return -1L;
  };
  // explicit rows: one of each (k,-k) pair, every TRIM k; kconj = index of -k or -1
  std::vector<long> k_rows, kc_rows;
  std::vector<char> done(nk, 0);
  long ntrim = 0;
  for(long i=0; i<nk; ++i) {
    if(done[i]) continue;
    std::array<long,3> mm;
    for(int d=0; d<3; ++d) mm[d] = (n[d]-kl[i][d])%n[d];
    long j = index_of(mm);
    done[i] = 1; done[j] = 1;
    k_rows.push_back(i);
    kc_rows.push_back(j==i ? -1 : j);
    if(j==i) ++ntrim;
  }
  REQUIRE(ntrim > 1);
  const long nrow = k_rows.size();
  nda::array<long,1> k_of_row(nrow), kconj_of_row(nrow);
  for(long r=0; r<nrow; ++r) { k_of_row(r) = k_rows[r]; kconj_of_row(r) = kc_rows[r]; }

  // random T at the explicit rows, embedded in a wider array (strided column view)
  std::normal_distribution<double> nd(0.0,1.0);
  nda::array<ComplexType,2> in_wide(nrow, nc+11);
  for(auto& v : in_wide) v = ComplexType(nd(gen), nd(gen));
  auto in = in_wide(range::all, range(3,3+nc));
  // full-mesh completed input
  nda::array<ComplexType,2> full(nk,nc);
  for(long r=0; r<nrow; ++r)
    for(long c=0; c<nc; ++c) {
      full(k_rows[r],c) = in(r,c);
      if(kc_rows[r] >= 0) full(kc_rows[r],c) = std::conj(in(r,c));
    }

  math::fft::fft_kR_t F(kpts, lattv, kp_grid);
  nda::array<ComplexType,2> out_wide(nk, nc+7);
  out_wide() = ComplexType(-99.0);
  auto out = out_wide(range::all, range(2,2+nc));
  F.k_to_R_tr(in, k_of_row, kconj_of_row, out);

  // (a) class k_to_R on the completed input
  nda::array<ComplexType,2> ref_a(nk,nc);
  F.k_to_R(full, ref_a);
  nda::array<ComplexType,2> out_c(out);
  REQUIRE(nda::frobenius_norm(out_c-ref_a)/nda::frobenius_norm(ref_a) <= 1e-13);
  // columns outside the view are untouched
  REQUIRE(out_wide(0,0) == ComplexType(-99.0));
  REQUIRE(out_wide(nk-1,nc+6) == ComplexType(-99.0));

  // (b) direct DFT; R = lexicographic digits (R slot = row of the output)
  nda::array<ComplexType,2> ref_b(nk,nc);
  ref_b() = ComplexType(0.0);
  for(long R=0; R<nk; ++R) {
    long R2 = R % n[2], R1 = (R / n[2]) % n[1], R0 = R / (n[1]*n[2]);
    for(long i=0; i<nk; ++i) {
      double ph = -2.0*M_PI*( double(kl[i][0]*R0)/n[0] + double(kl[i][1]*R1)/n[1] + double(kl[i][2]*R2)/n[2] );
      ComplexType f = std::exp(ComplexType(0.0,ph))/double(nk);
      for(long c=0; c<nc; ++c) ref_b(R,c) += f*full(i,c);
    }
  }
  REQUIRE(nda::frobenius_norm(out_c-ref_b)/nda::frobenius_norm(ref_b) <= 1e-13);

  // row-prefix R_to_k: only the first nq rows of the k list
  const long nq = 5;
  nda::array<ComplexType,2> kfull(nk,nc), kpre(nq,nc);
  F.R_to_k(ref_a, kfull);
  F.R_to_k(ref_a, kpre);
  REQUIRE(nda::frobenius_norm(kpre - kfull(range(nq),range::all))/nda::frobenius_norm(kfull) <= 1e-13);
  // R_to_k(k_to_R(x)) = x on the completed input
  REQUIRE(nda::frobenius_norm(kfull - nda::array<ComplexType,2>(full))/nda::frobenius_norm(full) <= 1e-13);
}

TEST_CASE("fft_kR_t k_to_R_tr", "[fft]")
{
  check_fft_kR_tr({3,4,2});
  check_fft_kR_tr({4,4,4});
}
#endif

} // bdft_tests
