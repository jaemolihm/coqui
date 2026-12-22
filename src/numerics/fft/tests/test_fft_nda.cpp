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
#include <numeric>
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


#if defined(ENABLE_FFTW)
// fft_kR_t::is_full_mp_mesh on a permuted full mesh, an IBZ-like subset, a half-shifted mesh and a
// duplicated point; for the full mesh, R_to_k (full and first-rows-only output) vs the direct sum
// out(k, c) = sum_R e^{+i k.R} in(R, c) with R the lexicographic mesh index.
TEST_CASE("fft_kR_mesh_check", "[fft]")
{
  const std::array<long, 3> n = {2, 2, 3};
  const long nk = n[0]*n[1]*n[2];
  const double tpi = 2.0 * M_PI;
  nda::array<double, 2> lattv = nda::eye<double>(3);
  nda::array<long, 1> kp_grid = {n[0], n[1], n[2]};
  // k-points (crystal coords x tpi) in reversed mesh order
  auto make_kpts = [&](long nrows, double shift) {
    nda::array<double, 2> kpts(nrows, 3);
    for (long r = 0; r < nrows; ++r) {
      long p = nk - 1 - r;
      kpts(r, 0) = tpi * (double(p / (n[1]*n[2])) + shift) / n[0];
      kpts(r, 1) = tpi * (double((p / n[2]) % n[1]) + shift) / n[1];
      kpts(r, 2) = tpi * (double(p % n[2]) + shift) / n[2];
    }
    return kpts;
  };
  auto kpts = make_kpts(nk, 0.0);

  // (a) permuted full mesh; (b) subset; (c) half-shifted mesh; (d) duplicate point with the right count
  REQUIRE(math::fft::fft_kR_t::is_full_mp_mesh(kpts, lattv, kp_grid));
  REQUIRE_FALSE(math::fft::fft_kR_t::is_full_mp_mesh(make_kpts(nk - 2, 0.0), lattv, kp_grid));
  REQUIRE_FALSE(math::fft::fft_kR_t::is_full_mp_mesh(make_kpts(nk, 0.5), lattv, kp_grid));
  auto kpts_dup = kpts;
  kpts_dup(nk - 1, nda::range::all) = kpts(0, nda::range::all);
  REQUIRE_FALSE(math::fft::fft_kR_t::is_full_mp_mesh(kpts_dup, lattv, kp_grid));

  // R_to_k vs direct sum, all rows and a prefix of the rows
  const long nc = 5;
  nda::array<ComplexType, 2> in(nk, nc);
  utils::fillRandomArray(in);
  nda::array<ComplexType, 2> ref(nk, nc);
  ref() = 0.0;
  for (long r = 0; r < nk; ++r)
    for (long p = 0; p < nk; ++p) {
      long R0 = p / (n[1]*n[2]), R1 = (p / n[2]) % n[1], R2 = p % n[2];
      double phase = kpts(r, 0)*R0 + kpts(r, 1)*R1 + kpts(r, 2)*R2;
      ComplexType e(std::cos(phase), std::sin(phase));
      for (long c = 0; c < nc; ++c) ref(r, c) += e * in(p, c);
    }
  math::fft::fft_kR_t fft(kpts, lattv, kp_grid);
  nda::array<ComplexType, 2> out(nk, nc);
  fft.R_to_k(in, out);
  REQUIRE(nda::frobenius_norm(out - ref) / nda::frobenius_norm(ref) < 1e-12);
  const long nk_prefix = 3;
  nda::array<ComplexType, 2> out_prefix(nk_prefix, nc);
  fft.R_to_k(in, out_prefix);
  REQUIRE(nda::frobenius_norm(out_prefix - ref(nda::range(nk_prefix), nda::range::all)) / nda::frobenius_norm(ref) < 1e-12);
}

// fft_kR_t on a mesh in lexicographic order (strided path) and in reversed order (transpose path),
// 600 columns (a full 512-column block and a 88-column tail): k_to_R, k_to_mR and R_to_k, in place and
// out of place, k_to_R_mesh_ordered (unnormalized), R_to_k_clobber with a prefix output and R_to_k_mesh_ordered,
// the mesh-ordered ones also with padded_scratch (nine 64-column blocks and a 24-column tail), each vs the direct
// sum over the lexicographic mesh index R.
TEST_CASE("fft_kR_paths", "[fft]")
{
  const std::array<long, 3> n = {2, 3, 4};
  const long nk = n[0]*n[1]*n[2];
  const long nc = 600;
  const double tpi = 2.0 * M_PI;
  nda::array<double, 2> lattv = nda::eye<double>(3);
  nda::array<long, 1> kp_grid = {n[0], n[1], n[2]};
  using Arr = nda::array<ComplexType, 2>;
  for (bool reversed : {false, true}) {
    // slot_of(r): lexicographic mesh slot of k-point r
    auto slot_of = [&](long r) { return reversed ? nk - 1 - r : r; };
    nda::array<double, 2> kpts(nk, 3);
    for (long r = 0; r < nk; ++r) {
      long p = slot_of(r);
      kpts(r, 0) = tpi * double(p / (n[1]*n[2])) / n[0];
      kpts(r, 1) = tpi * double((p / n[2]) % n[1]) / n[1];
      kpts(r, 2) = tpi * double(p % n[2]) / n[2];
    }
    // phase(p, q) = k_p . R_q with k_p, R_q the mesh points of slots p and q
    auto phase = [&](long p, long q) {
      double kR = 0.0;
      long ps[3] = {p / (n[1]*n[2]), (p / n[2]) % n[1], p % n[2]};
      long qs[3] = {q / (n[1]*n[2]), (q / n[2]) % n[1], q % n[2]};
      for (int i = 0; i < 3; ++i) kR += tpi * double(ps[i]) * double(qs[i]) / double(n[i]);
      return kR;
    };
    // direct sums: k_to_R(R, c) = 1/nk sum_k e^{-i k.R} in(k, c), R_to_k(k, c) = sum_R e^{+i k.R} in(R, c)
    auto direct_k_to_R = [&](Arr const& in, double sign, double scale) {
      Arr out(nk, nc); out() = 0.0;
      for (long R = 0; R < nk; ++R)
        for (long r = 0; r < nk; ++r) {
          ComplexType e = scale * ComplexType(std::cos(phase(slot_of(r), R)), -sign * std::sin(phase(slot_of(r), R)));
          for (long c = 0; c < nc; ++c) out(R, c) += e * in(r, c);
        }
      return out;
    };
    auto direct_R_to_k = [&](Arr const& in) {
      Arr out(nk, nc); out() = 0.0;
      for (long r = 0; r < nk; ++r)
        for (long R = 0; R < nk; ++R) {
          ComplexType e(std::cos(phase(slot_of(r), R)), std::sin(phase(slot_of(r), R)));
          for (long c = 0; c < nc; ++c) out(r, c) += e * in(R, c);
        }
      return out;
    };
    auto rel = [](Arr const& a, Arr const& b) { return nda::frobenius_norm(a - b) / nda::frobenius_norm(b); };

    Arr in(nk, nc);
    utils::fillRandomArray(in);
    math::fft::fft_kR_t fft(kpts, lattv, kp_grid);
    const double tol = 1e-12;

    // out of place and in place
    Arr ref_f = direct_k_to_R(in, +1.0, 1.0 / nk), ref_b = direct_k_to_R(in, -1.0, 1.0 / nk), ref_k = direct_R_to_k(in);
    Arr out(nk, nc);
    fft.k_to_R(in, out);   REQUIRE(rel(out, ref_f) < tol);
    fft.k_to_mR(in, out);  REQUIRE(rel(out, ref_b) < tol);
    fft.R_to_k(in, out);   REQUIRE(rel(out, ref_k) < tol);
    Arr work = in;
    fft.k_to_R(work, work);  REQUIRE(rel(work, ref_f) < tol);
    work = in;
    fft.R_to_k(work, work);  REQUIRE(rel(work, ref_k) < tol);

    // R_to_k_clobber: all rows and a prefix of the rows
    work = in;
    fft.R_to_k_clobber(work, out);
    REQUIRE(rel(out, ref_k) < tol);
    const long nk_prefix = 5;
    Arr out_prefix(nk_prefix, nc);
    work = in;
    fft.R_to_k_clobber(work, out_prefix);
    REQUIRE(nda::frobenius_norm(out_prefix - ref_k(nda::range(nk_prefix), nda::range::all)) / nda::frobenius_norm(ref_k) < tol);

    // k_to_R_mesh_ordered: rows permuted to mesh order first
    Arr mesh_in(nk, nc);
    for (long r = 0; r < nk; ++r) mesh_in(fft.mesh_slot(r), nda::range::all) = in(r, nda::range::all);
    for (bool padded : {false, true}) {
      Arr mesh_work = mesh_in;
      fft.k_to_R_mesh_ordered(mesh_work, padded);
      REQUIRE(rel(Arr(mesh_work / double(nk)), ref_f) < tol);

      // R_to_k_mesh_ordered: in place, row slot(k) of the result is k-point k
      mesh_work = in;
      fft.R_to_k_mesh_ordered(mesh_work, padded);
      Arr ref_mesh_k(nk, nc);
      for (long r = 0; r < nk; ++r) ref_mesh_k(fft.mesh_slot(r), nda::range::all) = ref_k(r, nda::range::all);
      REQUIRE(rel(mesh_work, ref_mesh_k) < tol);
    }
  }
}
// Sign of the R transform on one tile, behind the reuse of Pi's transposed backward leg by Sigma in LR-GW: for a Hermitian dG,
// the transposed lift of dG(beta-tau) is the complex conjugate of its plain lift, so the Pi leg R_to_k_mesh_ordered(conj(x)) must
// equal conj(k_to_R_mesh_ordered(x)) (R_to_k carries e^{+ik.R}, k_to_R e^{-ik.R}); the same sign for both (k_to_R_mesh_ordered(conj(x))) is
// the wrong convention and differs by O(1).
TEST_CASE("fft_kR_conjugate_backward_leg", "[fft]")
{
  const std::array<long, 3> n = {2, 3, 4};
  const long nk = n[0]*n[1]*n[2], nc = 70;
  const double tpi = 2.0 * M_PI;
  nda::array<double, 2> lattv = nda::eye<double>(3);
  nda::array<long, 1> kp_grid = {n[0], n[1], n[2]};
  nda::array<double, 2> kpts(nk, 3);
  for (long p = 0; p < nk; ++p) {
    kpts(p, 0) = tpi * double(p / (n[1]*n[2])) / n[0];
    kpts(p, 1) = tpi * double((p / n[2]) % n[1]) / n[1];
    kpts(p, 2) = tpi * double(p % n[2]) / n[2];
  }
  math::fft::fft_kR_t fft(kpts, lattv, kp_grid);
  using Arr = nda::array<ComplexType, 2>;
  Arr x(nk, nc);
  utils::fillRandomArray(x);
  Arr plain = x;
  fft.k_to_R_mesh_ordered(plain);
  Arr minus = nda::conj(x), wrong = nda::conj(x);
  fft.R_to_k_mesh_ordered(minus);
  fft.k_to_R_mesh_ordered(wrong);
  const double scale = nda::frobenius_norm(plain);
  REQUIRE(nda::frobenius_norm(minus - nda::conj(plain)) / scale < 1e-12);
  REQUIRE(nda::frobenius_norm(wrong - nda::conj(plain)) / scale > 0.1);
}

// fft_kR_t real transforms (half_to_real, real_to_half) on a lexicographic mesh with an odd (3 x 4 x 5) and an even (3 x 4 x 6) last
// dimension, 70 columns (a 64-column block and a 6-column tail): for a real R-space array x(R, c) and its Hermitian
// X(k) = sum_R e^{+ik.R} x(R) (c2c R_to_k_mesh_ordered), half_to_real of the half spectrum of X(-s) vs the c2c k_to_R_mesh_ordered of the
// whole X (= nk x), real_to_half of x read with real_to_half_read_rows vs X.
// Negative controls: the half spectrum of X(s) instead of X(-s), and the r2c output read without the conjugation, differ at O(1).
TEST_CASE("fft_kR_real", "[fft]")
{
  const double tpi = 2.0 * M_PI;
  for (std::array<long, 3> n : {std::array<long, 3>{3, 4, 5}, std::array<long, 3>{3, 4, 6}}) {
    const long nk = n[0]*n[1]*n[2];
    const long nc = 70;
    nda::array<double, 2> lattv = nda::eye<double>(3);
    nda::array<long, 1> kp_grid = {n[0], n[1], n[2]};
    nda::array<double, 2> kpts(nk, 3);
    for (long p = 0; p < nk; ++p) {
      kpts(p, 0) = tpi * double(p / (n[1]*n[2])) / n[0];
      kpts(p, 1) = tpi * double((p / n[2]) % n[1]) / n[1];
      kpts(p, 2) = tpi * double(p % n[2]) / n[2];
    }
    math::fft::fft_kR_t fft(kpts, lattv, kp_grid);
    const long nkh = fft.nkpts_half();
    REQUIRE(nkh == n[0]*n[1]*(n[2]/2 + 1));

    nda::array<double, 2> x(nk, nc);
    utils::fillRandomArray(x, -1.0, 1.0);
    // X(k) = sum_R e^{+ik.R} x(R): Hermitian, X(-k) = conj X(k)
    nda::array<ComplexType, 2> X(nk, nc);
    for (long p = 0; p < nk; ++p) for (long c = 0; c < nc; ++c) X(p, c) = x(p, c);
    fft.R_to_k_mesh_ordered(X);
    auto rel = [](auto const& a, auto const& b) { return nda::frobenius_norm(a - b) / nda::frobenius_norm(b); };

    // 1. half_to_real: row half_row(s) holds X(-s)
    nda::array<ComplexType, 2> H(nkh, nc), H_wrong(nkh, nc);
    for (long s = 0; s < nk; ++s) {
      long h = fft.half_row(s);
      if (h < 0) continue;
      H(h, nda::range::all) = X(fft.minus_slot(s), nda::range::all);
      H_wrong(h, nda::range::all) = X(s, nda::range::all);
    }
    nda::array<ComplexType, 2> R_c2c = X;
    fft.k_to_R_mesh_ordered(R_c2c);   // sum_k e^{-ik.R} X(k) = nk x
    nda::array<double, 2> R_real(nk, nc), R_wrong(nk, nc);
    fft.half_to_real(H, R_real);
    fft.half_to_real(H_wrong, R_wrong);
    nda::array<double, 2> nk_x(double(nk) * x);
    nda::array<ComplexType, 2> nk_x_c(nk, nc);
    for (long p = 0; p < nk; ++p) for (long c = 0; c < nc; ++c) nk_x_c(p, c) = nk_x(p, c);
    REQUIRE(rel(R_c2c, nk_x_c) < 1e-13);   // X is the Hermitian transform of x
    REQUIRE(rel(R_real, nk_x) < 1e-13);
    REQUIRE(rel(R_wrong, nk_x) > 1e-2);

    // 2. real_to_half read with real_to_half_read_rows: Y(s) = sum_R e^{+is.R} x(R) = X(s)
    nda::array<ComplexType, 2> Hr(nkh, nc);
    fft.real_to_half(x, Hr);
    auto rows = fft.real_to_half_read_rows();
    nda::array<ComplexType, 2> Y(nk, nc), Y_wrong(nk, nc);
    for (long s = 0; s < nk; ++s)
      for (long c = 0; c < nc; ++c) {
        auto [row, cj] = rows[s];
        Y(s, c) = cj ? std::conj(Hr(row, c)) : Hr(row, c);
        Y_wrong(s, c) = Hr(row, c);
      }
    REQUIRE(rel(Y, X) < 1e-13);
    REQUIRE(rel(Y_wrong, X) > 1e-2);
  }
}

#endif

#if defined(ENABLE_FFTW)
// fft_kR_t::k_to_q_pair_density (fused k->R, Z = T_a T_b, R->q per column block, two real columns per complex FFT,
// time-reversal-reduced rows with the conjugate fill) vs the unpacked complex sequence: fft_kR_t::k_to_R on the explicitly
// conj-filled full-mesh inputs, Hadamard product conj(T_a) T_b, R_to_k of the engine on the -k list (first nq rows). The
// rows of the self-conjugate k are real (the condition of the packing). Non-cubic mesh with TRIM points, scrambled k list; the
// output is a column view that aliases the input T_a (the ISDF build writes Z(q) over the columns of T_a(k)). Both legs of
// the ISDF build: in_b != in_a, and in_b = in_a (T^2, second transform skipped). nc = 300 gives tiles of 128, 128 and 44
// columns, and the callable overload below runs a tile of odd width (127), where the last packed row holds one column.
// Tolerance 1e-13 relative: FFTs of the same data in a different order (the packing adds no more than round-off; a wrong
// unpacking sign or slot of -q gives O(1)). The callable overload is compared with the array overload to the same tolerance
// (a tile packs other column pairs than the array overload, so the two differ at round-off; see the section at the end of the loop). The defect recorded for the rows of the self-conjugate k is 0 for real rows and the
// size of Im T / |T| for complex ones.
static void check_fft_kR_pair_density(std::array<long,3> n)
{
  using nda::range;
  const long nk = n[0]*n[1]*n[2];
  const long nc = 300;                      // three column blocks (128, 128, 44)
  const long nq = 5;
  const double a[3] = {2.0, 3.0, 5.0};
  nda::array<double,2> lattv(3,3); lattv() = 0.0;
  for(int i=0; i<3; ++i) lattv(i,i) = a[i];
  nda::array<long,1> kp_grid = {n[0], n[1], n[2]};

  std::vector<std::array<long,3>> kl;
  for(long i=0; i<n[0]; ++i) for(long j=0; j<n[1]; ++j) for(long k=0; k<n[2]; ++k) kl.push_back({i,j,k});
  std::mt19937 gen(4321);
  std::shuffle(kl.begin(), kl.end(), gen);
  nda::array<double,2> kpts(nk,3), mkpts(nk,3);
  for(long i=0; i<nk; ++i)
    for(int d=0; d<3; ++d) {
      kpts(i,d) = 2.0*M_PI*double(kl[i][d])/double(n[d])/a[d];
      mkpts(i,d) = -kpts(i,d);
    }
  auto index_of = [&](std::array<long,3> m) {
    for(long i=0; i<nk; ++i) if(kl[i]==m) return i;
    return -1L;
  };
  std::vector<long> k_rows, kc_rows;
  std::vector<char> done(nk, 0);
  for(long i=0; i<nk; ++i) {
    if(done[i]) continue;
    std::array<long,3> mm;
    for(int d=0; d<3; ++d) mm[d] = (n[d]-kl[i][d])%n[d];
    long j = index_of(mm);
    done[i] = 1; done[j] = 1;
    k_rows.push_back(i);
    kc_rows.push_back(j==i ? -1 : j);
  }
  const long nrow = k_rows.size();
  REQUIRE(nrow > nq);
  nda::array<long,1> k_of_row(nrow), kconj_of_row(nrow);
  for(long r=0; r<nrow; ++r) { k_of_row(r) = k_rows[r]; kconj_of_row(r) = kc_rows[r]; }

  std::normal_distribution<double> nd(0.0,1.0);
  // T_a on nrow rows of wide arrays (Z(q) lands in the first nq rows of the same columns)
  nda::array<ComplexType,2> Ta_wide(nrow, nc+11), Tb(nrow, nc);
  for(auto& v : Ta_wide) v = ComplexType(nd(gen), nd(gen));
  for(auto& v : Tb) v = ComplexType(nd(gen), nd(gen));
  nda::array<ComplexType,2> Ta_wide_complex(Ta_wide);   // with Im at the self-conjugate rows, for the defect check
  for(long r=0; r<nrow; ++r)
    if(kc_rows[r] < 0) {
      for(long c=0; c<Ta_wide.shape(1); ++c) Ta_wide(r,c) = ComplexType(Ta_wide(r,c).real(), 0.0);
      for(long c=0; c<nc; ++c) Tb(r,c) = ComplexType(Tb(r,c).real(), 0.0);
    }

  math::fft::fft_kR_t F(kpts, lattv, kp_grid);
  math::fft::fft_kR_t Fq(mkpts, lattv, kp_grid);   // the output list: -k, first nq rows (reference only)
  auto q_slot = math::fft::fft_kR_t::mesh_slots(mkpts, lattv, kp_grid);

  for(bool same_leg : {false, true}) {
    // unfused reference: full-mesh inputs with the conjugate images filled explicitly
    auto fill_full = [&](nda::array<ComplexType,2> const& rows) {
      nda::array<ComplexType,2> full(nk,nc);
      for(long r=0; r<nrow; ++r)
        for(long c=0; c<nc; ++c) {
          full(k_rows[r],c) = rows(r,c);
          if(kc_rows[r] >= 0) full(kc_rows[r],c) = std::conj(rows(r,c));
        }
      return full;
    };
    nda::array<ComplexType,2> Ta_rows(Ta_wide(range::all, range(3,3+nc)));
    nda::array<ComplexType,2> RA(nk,nc), RB(nk,nc), Zref(nk,nc), ref(nq,nc);
    F.k_to_R(fill_full(Ta_rows), RA);
    if(same_leg) RB = RA;
    else F.k_to_R(fill_full(Tb), RB);
    for(long R=0; R<nk; ++R) for(long c=0; c<nc; ++c) Zref(R,c) = std::conj(RA(R,c))*RB(R,c);
    Fq.R_to_k(Zref, ref);

    // fused, out = rows 0..nq of the columns of T_a (aliases the input columns)
    nda::array<ComplexType,2> Ta_io(Ta_wide);
    auto in_a = Ta_io(range::all, range(3,3+nc));
    auto out = Ta_io(range(nq), range(3,3+nc));
    if(same_leg) F.k_to_q_pair_density(in_a, in_a, k_of_row, kconj_of_row, q_slot, out);
    else         F.k_to_q_pair_density(in_a, Tb, k_of_row, kconj_of_row, q_slot, out);
    nda::array<ComplexType,2> out_c(out);
    REQUIRE(nda::frobenius_norm(out_c-ref)/nda::frobenius_norm(ref) <= 1e-13);
    // the rows below nq and the columns outside the view are untouched
    nda::array<ComplexType,2> d1(Ta_io(range(nq,nrow), range::all) - Ta_wide(range(nq,nrow), range::all));
    nda::array<ComplexType,2> d2(Ta_io(range(nq), range(0,3)) - Ta_wide(range(nq), range(0,3)));
    REQUIRE(nda::frobenius_norm(d1) == 0.0);
    REQUIRE(nda::frobenius_norm(d2) == 0.0);

    // callable overload (tile loader + store) vs the array overload on the same inputs (round-off): tiles in reverse
    // order, each a random set of columns (the tiles of the ISDF build read their columns from a transposed layout), with
    // the widths of the array overload's blocks (a different tile composition changes no column beyond round-off). The loader fills the
    // conjugate images with store_packed, as the array overload's gather does. With wrong_row the loader reads row 2 where it is asked
    // for row 1 (a rotation-row error): the result must then differ.
    nda::array<ComplexType,2> Zarr(nq,nc);
    nda::array<ComplexType,2> A(Ta_rows);
    if(same_leg) F.k_to_q_pair_density(A, A, k_of_row, kconj_of_row, q_slot, Zarr);
    else         F.k_to_q_pair_density(A, Tb, k_of_row, kconj_of_row, q_slot, Zarr);
    std::vector<long> perm(nc);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), gen);
    std::vector<long> tile_w = {nc-2*128, 128, 128};   // reverse order of the array overload's blocks
    std::vector<long> tile_c0 = {0, nc-2*128, nc-128};
    auto run_tiles = [&](bool wrong_row) {
      nda::array<ComplexType,2> Zcall(nq,nc);
      Zcall() = ComplexType(0.0);
      auto fill = [&](nda::array<ComplexType,2> const& X, int leg, long t, long b, ComplexType* s, long ld,
                      std::vector<long> const& slot, std::vector<long> const& slot_conj) {
        for(long i=0; i<nrow; ++i) {
          long irow = (wrong_row and i==1) ? 2 : i;
          for(long j=0; j<b; ++j) F.store_packed(s, ld, j, slot[i], slot_conj[i], X(irow, perm[tile_c0[t]+j]), leg);
        }
      };
      F.k_to_q_pair_density(3, [&](long t) { return tile_w[t]; }, k_of_row, kconj_of_row, q_slot, nq, same_leg,
          [&](long t, long b, ComplexType* sa, ComplexType* sb, long ld, std::vector<long> const& slot,
              std::vector<long> const& slot_conj) {
            fill(A, 0, t, b, sa, ld, slot, slot_conj);
            if(not same_leg) fill(Tb, 1, t, b, sb, ld, slot, slot_conj);
          },
          [&](long t, long b, auto const& z) {
            for(long r=0; r<nq; ++r)
              for(long j=0; j<b; ++j) Zcall(r, perm[tile_c0[t]+j]) = z(r,j);
          });
      return Zcall;
    };
    nda::array<ComplexType,2> Zdiff(run_tiles(false) - Zarr);
    REQUIRE(nda::frobenius_norm(Zdiff)/nda::frobenius_norm(Zarr) <= 1e-13);
    nda::array<ComplexType,2> Zbad(run_tiles(true) - Zarr);
    REQUIRE(nda::frobenius_norm(Zbad)/nda::frobenius_norm(Zarr) > 1e-3);

    // the defect of the self-conjugate rows, per leg: 0 for the real rows above, O(1) for the complex ones. Leg b has
    // complex TRIM rows of size 1e-3 and non-TRIM rows 1e6 times larger: the ratio is Im/|v| over the TRIM rows of that leg
    // (5e-4 up to the sample), neither diluted by the non-TRIM rows nor by leg a
    {
      auto d0 = F.take_trim_defect();
      REQUIRE(d0[1] > 0.0);
      REQUIRE(d0[0] == 0.0);
      REQUIRE(d0[2] == 0.0);
      nda::array<ComplexType,2> Ac(Ta_wide_complex(range::all, range(3,3+nc)));
      nda::array<ComplexType,2> Zc(nq,nc);
      F.k_to_q_pair_density(Ac, Ac, k_of_row, kconj_of_row, q_slot, Zc);
      auto d1 = F.take_trim_defect();
      REQUIRE(d1[0]/d1[1] > 0.1);
      REQUIRE(d1[2] == 0.0);
      REQUIRE(d1[3] == 0.0);

      nda::array<ComplexType,2> Bc(Tb);
      double im_ref = 0.0, abs_ref = 0.0;
      for(long r=0; r<nrow; ++r)
        for(long c=0; c<nc; ++c) {
          if(kc_rows[r] < 0) {
            Bc(r,c) = ComplexType(1e-3*Bc(r,c).real(), 1e-3*nd(gen));
            im_ref = std::max(im_ref, std::abs(Bc(r,c).imag()));
            abs_ref = std::max(abs_ref, std::abs(Bc(r,c)));
          } else Bc(r,c) *= 1e6;
        }
      nda::array<ComplexType,2> A_real(Ta_wide(range::all, range(3,3+nc)));
      F.k_to_q_pair_density(A_real, Bc, k_of_row, kconj_of_row, q_slot, Zc);
      auto d2 = F.take_trim_defect();
      REQUIRE(d2[0] == 0.0);
      REQUIRE(d2[1] > 0.0);
      REQUIRE(d2[2] == Approx(im_ref).epsilon(1e-12));
      REQUIRE(d2[3] == Approx(abs_ref).epsilon(1e-12));
    }

    // a tile of odd width (127 columns, the last packed row holds one column) vs the array overload
    {
      nda::array<ComplexType,2> Zodd(nq,nc);
      Zodd() = ComplexType(0.0);
      F.k_to_q_pair_density(1, [&](long) { return 127L; }, k_of_row, kconj_of_row, q_slot, nq, same_leg,
          [&](long, long b, ComplexType* sa, ComplexType* sb, long ld, std::vector<long> const& slot,
              std::vector<long> const& slot_conj) {
            for(long i=0; i<nrow; ++i)
              for(long j=0; j<b; ++j) {
                F.store_packed(sa, ld, j, slot[i], slot_conj[i], A(i,j), 0);
                if(not same_leg) F.store_packed(sb, ld, j, slot[i], slot_conj[i], Tb(i,j), 1);
              }
          },
          [&](long, long b, auto const& z) {
            for(long r=0; r<nq; ++r)
              for(long j=0; j<b; ++j) Zodd(r,j) = z(r,j);
          });
      F.take_trim_defect();
      nda::array<ComplexType,2> Zodd_c(Zodd(range::all, range(127)));
      nda::array<ComplexType,2> Zref_c(Zarr(range::all, range(127)));
      REQUIRE(nda::frobenius_norm(Zodd_c-Zref_c)/nda::frobenius_norm(Zref_c) <= 1e-13);
    }
  }
}

TEST_CASE("fft_kR_t k_to_q_pair_density", "[fft]")
{
  check_fft_kR_pair_density({3,4,2});
  check_fft_kR_pair_density({4,4,4});
}
#endif

} // bdft_tests
