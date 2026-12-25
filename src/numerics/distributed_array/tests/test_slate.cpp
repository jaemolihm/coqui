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

#include <algorithm>
#include <random>

#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"
#include "mpi3/shared_communicator.hpp"

#include "configuration.hpp"
#include "IO/AppAbort.hpp"
#include "IO/app_loggers.h"
#include "utilities/proc_grid_partition.hpp"

#include "nda/nda.hpp"
#include "nda/blas.hpp"
#include "nda/linalg.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/distributed_array/h5.hpp"
#include "utilities/test_common.hpp"
#include "utilities/lr_utils.hpp"
#include "methods/scr_coulomb/scr_coulomb_fourier_t.h"

namespace bdft_tests
{

template <typename scalar_type>
void random_matrix( int64_t m, int64_t n, scalar_type* A, int64_t lda )
{   
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = 0; i < m; ++i) {
            A[ i + j*lda ] = rand() / double(RAND_MAX);
        }
    }
}

template <typename matrix_type>
void random_matrix( matrix_type& A )
{
    for (int64_t j = 0; j < A.nt(); ++j) {
        for (int64_t i = 0; i < A.mt(); ++i) {
            if (A.tileIsLocal( i, j )) {
                try {
                    auto T = A( i, j );
                    random_matrix( T.mb(), T.nb(), T.data(), T.stride() );
                }
                catch (...) {
                    // ignore missing tiles
                                       }
            }
        }
    }
}

using namespace math::nda;
using namespace math::nda::slate_ops;
template <int Rank> using shape_t = std::array<long, Rank>;

TEST_CASE("dops_tags", "[math]")
{
  using local_Array_t = nda::array<double, 2>;
  auto world = boost::mpi3::environment::get_world_instance();
  auto A =  make_distributed_array<local_Array_t>(world, shape_t<2>{world.size(),1},
                        shape_t<2>{32*world.size(),32}, {16, 16}, true);

  [[maybe_unused]] auto An = normal(A);
  [[maybe_unused]] auto An_ = N(std::move(A));
  [[maybe_unused]] auto At = transpose(A);
  [[maybe_unused]] auto At_ = T(std::move(A));
  [[maybe_unused]] auto Ah = dagger(A);
  [[maybe_unused]] auto Ah_ = H(std::move(A));
}

void test_ls(int64_t m, int64_t n, int64_t nrhs, int64_t nb, 
	  int64_t p0, int64_t q0, int64_t p1, int64_t q1) 
{
  using scalar_type = double;
  int64_t max_mn = std::max( m, n );
  slate::Matrix<scalar_type> A( m, n, nb, p0, q0, MPI_COMM_WORLD );
  slate::Matrix<scalar_type> BX( max_mn, nrhs, nb, p1, q1, MPI_COMM_WORLD );
  A.insertLocalTiles();
  BX.insertLocalTiles();
  auto B = BX;  // == BX.slice( 0, m-1, 0, nrhs-1 );
  auto X = BX.slice( 0, n-1, 0, nrhs-1 );
  random_matrix( A );
  random_matrix( B );
  
  { 
    // solve AX = B, solution in X 
    slate::least_squares_solve( A, BX );  
    slate::gels( A, BX );              // traditional API
  }
    
  random_matrix( A );
  random_matrix( B );
  { 
    auto AH = conj_transpose(A);
    slate::least_squares_solve( AH, BX );  // simplified API
    slate::gels( AH, BX );              // traditional API
  }
}

void test_gemm2(int64_t m, int64_t n, int64_t k, int64_t nb,
          int64_t mb, int64_t pb, 
          int64_t p0, int64_t q0, 
          int64_t p1, int64_t q1, 
	  int64_t p2, int64_t q2)
{ 
  // TODO: failing if m, n not divisible by nb?
  using scalar_type = double;
  slate::Matrix<scalar_type> A( k, m, nb, p0, q0, MPI_COMM_WORLD );
  slate::Matrix<scalar_type> B( k, n, mb, p1, q1, MPI_COMM_WORLD );
  slate::Matrix<scalar_type> C( m, n, pb, p2, q2, MPI_COMM_WORLD );
  A.insertLocalTiles();
  B.insertLocalTiles();
  C.insertLocalTiles();
  random_matrix( A );
  random_matrix( B );
  
  auto AH = conj_transpose ( A );
  slate::multiply(1.0, AH, B, 0.0, C );        
}

void test_gemm(int64_t m, int64_t n, int64_t k, 
	  int64_t nb0, int64_t nb1,
	  int64_t mb0, int64_t mb1,
	  int64_t pb0, int64_t pb1,
          int64_t p0, int64_t q0,
          int64_t p1, int64_t q1,
          int64_t p2, int64_t q2)
{ 
  // TODO: failing if m, n not divisible by nb?
  using scalar_type = double;
  slate::Matrix<scalar_type> A( m, k, nb0, nb1, p0, q0, MPI_COMM_WORLD );
  slate::Matrix<scalar_type> B( k, n, mb0, mb1, p1, q1, MPI_COMM_WORLD );
  slate::Matrix<scalar_type> C( m, n, pb0, pb1, p2, q2, MPI_COMM_WORLD );
  A.insertLocalTiles();
  B.insertLocalTiles();
  C.insertLocalTiles();
  random_matrix( A );
  random_matrix( B );
  
  slate::multiply(1.0, A, B, 0.0, C );
}

/*
TEST_CASE("distributed_pdgemm", "[math]")
{
  
  test_gemm(128,256,64,16,16,16,16,16,16,2,3,2,3,2,3);
  test_gemm(128,256,64,16,16,16,16,16,16,3,2,2,3,2,3);

  test_gemm2(128,256,64,16,16,16,2,3,2,3,2,3);
  test_gemm2(128,256,64,16,16,16,3,2,2,3,2,3);

}
*/

#if defined(ENABLE_DEVICE)
TEST_CASE("cuda_aware_mpi", "[math]")
{
  const long N = 128;
  auto world = boost::mpi3::environment::get_world_instance();
  {
    using local_Array_t = nda::cuarray<double, 2>;
    long nx = utils::find_proc_grid_min_diff(world.size(),N,N);
    long ny = world.size()/nx;
    auto A =  make_distributed_array<local_Array_t>(world, shape_t<2>{nx,ny},
                        shape_t<2>{N,N}, {16, 16}, true);
    world.broadcast_n(A.local().data(),A.local().size());
    world.barrier();
  }
}
#endif

// slate_ops::determinant: the log-det of the RPA correlation energy
// (methods/GW/thc_rpa.icc).  The reference is serial LAPACK on a replicated copy
// of the same analytic matrix, so it shares nothing with the distributed path.
//
// The matrix is a deterministic pseudo-random complex one, NOT the diagonally
// dominant sin/cos matrix of "distributed_inverse": a diagonally dominant matrix
// pivots trivially, so its permutation parity is +1 and a sign bug is invisible.
// The sweep below asserts the pivot sequence really is nontrivial before it
// trusts the sign comparison.
TEST_CASE("determinant", "[math]") {
  auto world = boost::mpi3::environment::get_world_instance();
  using local_Array_t = memory::array<HOST_MEMORY, ComplexType, 2>;

  auto run = [&](const long N) {
    // replicated on every rank: same seed, same sequence, no communication
    unsigned long seed = 0x9E3779B97F4A7C15ul + 1315423911ul*static_cast<unsigned long>(N);
    auto u01 = [&seed]() {
      seed = seed*6364136223846793005ul + 1442695040888963407ul;
      return double((seed >> 11) & ((1ul<<52)-1))/double(1ul<<52);
    };
    nda::array<ComplexType, 2> A(N, N);
    for (long i = 0; i < N; ++i)
      for (long j = 0; j < N; ++j)
        A(i, j) = ComplexType(2.0*u01() - 1.0, 2.0*u01() - 1.0);

    // reference value
    ComplexType det_ref;
    {
      nda::matrix<ComplexType> Am(A);
      det_ref = nda::determinant_in_place(Am);
    }
    REQUIRE(std::abs(det_ref) > 0.0);

    // the permutation is nontrivial, i.e. the sign is actually under test
    {
      nda::array<ComplexType, 2, nda::F_layout> Af(A);
      nda::array<int, 1> ipiv(N);
      long info = nda::lapack::getrf(Af, ipiv);
      REQUIRE(info == 0);
      long nswap = 0;
      for (long i = 0; i < N; ++i) if (ipiv(i)-1 != i) ++nswap;
      INFO("N = " << N << ": LAPACK swapped " << nswap << " rows");
      REQUIRE(nswap > 0);
    }

    auto check = [&](long np_i, long np_j, long bsize) {
      if (np_i*np_j != world.size()) return;
      if (N < np_i or N < np_j or bsize < 1) return;
      if (bsize > N/np_i or bsize > N/np_j) return;

      auto dA = make_distributed_array<local_Array_t>(world, shape_t<2>{np_i, np_j},
                    shape_t<2>{N, N}, shape_t<2>{bsize, bsize});
      dA.local() = A(dA.local_range(0), dA.local_range(1));

      auto det = math::nda::slate_ops::determinant(dA);

      auto ratio = det/det_ref;
      app_log(2, "  determinant: N = {}, pgrid = ({}, {}), bsize = {}, "
                 "det/det_ref = ({:.12f}, {:.12f})",
              N, np_i, np_j, bsize, ratio.real(), ratio.imag());
      INFO("N = " << N << ", pgrid = (" << np_i << ", " << np_j << "), bsize = " << bsize
           << ", det = " << det << ", ref = " << det_ref);
      // The sign is exact -- assert it as such, with no tolerance.
      CHECK(ratio.real() > 0.0);
      // The magnitude is a product of N factors, so it carries N roundings.
      CHECK(std::abs(std::abs(det)/std::abs(det_ref) - 1.0) < 1e-10);
    };

    const long nx = utils::find_proc_grid_min_diff(world.size(), N, N);
    for (auto [np_i, np_j] : std::array<std::pair<long,long>,4>{{
             {world.size(), 1l}, {1l, world.size()}, {nx, world.size()/nx},
             {world.size()/nx, nx}}}) {
      const long p_max = std::max(np_i, np_j);
      // one tile per rank, two tiles per rank, tile size one
      for (long b : {N/p_max, N/(2*p_max), 1l}) check(np_i, np_j, b);
    }
  };

  // Small enough that |det| stays well inside double range, ragged over the rank
  // counts ctest uses.
  run(8);
  run(9);
  run(12);
  run(41);
}

TEST_CASE("distributed_ops", "[math]")
{
  const long N = 128;
  auto world = boost::mpi3::environment::get_world_instance();

  {
    using local_Array_t = nda::array<double, 2>;
    long nx = utils::find_proc_grid_min_diff(world.size(),N,N);
    long ny = world.size()/nx;
    auto A =  make_distributed_array<local_Array_t>(world, shape_t<2>{nx,ny},
			shape_t<2>{N,N}, {16, 16}, true); 
    auto B =  make_distributed_array<local_Array_t>(world, shape_t<2>{nx,ny},
			shape_t<2>{N,N}, {16, 16}, true); 
    auto C =  make_distributed_array<local_Array_t>(world, shape_t<2>{nx,ny},
			shape_t<2>{N,N}, {16, 16}, true); 
    random_matrix( A.local().shape()[0], A.local().shape()[1], 
  		   A.local().data(), A.local().indexmap().strides()[1] );
    random_matrix( B.local().shape()[0], B.local().shape()[1], 
 		   B.local().data(), B.local().indexmap().strides()[1] );

    multiply(A,B,C);
    multiply(T(A),B,C);
    multiply(A,T(B),C);
    multiply(H(A),B,C);
    multiply(A,H(B),C);
    multiply(T(A),T(B),C);
    multiply(H(A),T(B),C);
    multiply(T(A),H(B),C);
    multiply(H(A),H(B),C);

  }

  {
    using local_Array_t = nda::array<double, 2, nda::F_layout>;
    long nx = utils::find_proc_grid_min_diff(world.size(),N,N);
    long ny = world.size()/nx;
    auto A =  make_distributed_array<local_Array_t>(world, shape_t<2>{nx,ny},
                        shape_t<2>{N,N}, {16, 16}, true);  
    auto B =  make_distributed_array<local_Array_t>(world, shape_t<2>{nx,ny},
                        shape_t<2>{N,N}, {16, 16}, true);  
    for( auto& v: A.local()) v = rand() / double(RAND_MAX);
    for( auto& v: B.local()) v = rand() / double(RAND_MAX);

    lu_solve(A,B);
  }

  {
    using local_Array_t = nda::array<double, 2, nda::F_layout>;
    long nx = utils::find_proc_grid_min_diff(world.size(),N,N);
    long ny = world.size()/nx;
    auto A =  make_distributed_array<local_Array_t>(world, shape_t<2>{nx,ny},
                        shape_t<2>{N,N}, {16, 16}, true);
    auto B =  make_distributed_array<local_Array_t>(world, shape_t<2>{nx,ny},
                        shape_t<2>{N,N}, {16, 16}, true);
    for( auto& v: A.local()) v = rand() / double(RAND_MAX);
    for( auto& v: B.local()) v = rand() / double(RAND_MAX);

    least_squares_solve(A,B);
  }

  {
    using local_Array_t = nda::array<double, 3>;
    long nx = utils::find_proc_grid_min_diff(world.size(),N,N);
    long ny = world.size()/nx;
    long bz = std::min(16l,std::min(N/nx,N/ny));
    auto A =  make_distributed_array<local_Array_t>(world, shape_t<3>{1,nx,ny},
                        shape_t<3>{4,N,N}, {1, bz, bz});  
    auto B =  make_distributed_array<local_Array_t>(world, shape_t<3>{1,nx,ny},
                        shape_t<3>{4,N,N}, {1, bz, bz});  
    auto C =  make_distributed_array<local_Array_t>(world, shape_t<3>{1,nx,ny},
                        shape_t<3>{4,N,N}, {1, bz, bz});  
    auto Aloc = A.local();
    auto Bloc = B.local();
    A.local() = nda::rand(Aloc.shape());
    B.local() = nda::rand(Bloc.shape());
    
    multiply(A,B,C);
    multiply(T(A),B,C);
    multiply(A,T(B),C);
    multiply(H(A),B,C);
    multiply(A,H(B),C);
    multiply(T(A),T(B),C);
    multiply(H(A),T(B),C);
    multiply(T(A),H(B),C);
    multiply(H(A),H(B),C);
  }

  { 
    using local_Array_t = nda::array<double, 3>;
    long nx = utils::find_proc_grid_min_diff(world.size(),N,N);
    long ny = world.size()/nx;
std::cout<<" nx: " <<nx <<std::endl;
    long bz = std::min(16l,N/ny);
    auto A =  make_distributed_array<local_Array_t>(world, shape_t<3>{nx,ny,1},
                        shape_t<3>{2*nx,N,N}, {1, bz, bz}); 
    auto B =  make_distributed_array<local_Array_t>(world, shape_t<3>{nx,ny,1},
                        shape_t<3>{2*nx,N,N}, {1, bz, bz}); 
    auto C =  make_distributed_array<local_Array_t>(world, shape_t<3>{nx,ny,1},
                        shape_t<3>{2*nx,N,N}, {1, bz, bz}); 
    auto Aloc = A.local();
    auto Bloc = B.local();
    A.local() = nda::rand(Aloc.shape());
    B.local() = nda::rand(Bloc.shape());
    
    multiply(A,B,C);
    multiply(T(A),B,C);
    multiply(A,T(B),C);
    multiply(H(A),B,C);
    multiply(A,H(B),C);
    multiply(T(A),T(B),C);
    multiply(H(A),T(B),C);
    multiply(T(A),H(B),C);
    multiply(H(A),H(B),C);
  }


#if defined(ENABLE_DEVICE)

  {
    using local_Array_t = nda::cuarray<double, 2>;
    long nx = utils::find_proc_grid_min_diff(world.size(),N,N);
    long ny = world.size()/nx;
    auto A =  make_distributed_array<local_Array_t>(world, shape_t<2>{nx,ny},
                        shape_t<2>{N,N}, {16, 16}, true);
    auto B =  make_distributed_array<local_Array_t>(world, shape_t<2>{nx,ny},
                        shape_t<2>{N,N}, {16, 16}, true);
    auto C =  make_distributed_array<local_Array_t>(world, shape_t<2>{nx,ny},
                        shape_t<2>{N,N}, {16, 16}, true);
    {
      A.local() = utils::make_random<double>(A.local_shape()[0],A.local_shape()[1]);;
      B.local() = utils::make_random<double>(B.local_shape()[0],B.local_shape()[1]);;
    }

    multiply(A,B,C);
    multiply(T(A),B,C);
    multiply(A,T(B),C);
    multiply(H(A),B,C);
    multiply(A,H(B),C);
    multiply(T(A),T(B),C);
    multiply(H(A),T(B),C);
    multiply(T(A),H(B),C);
    multiply(H(A),H(B),C);

  }

  {
    //using local_Array_t = nda::cuarray<double, 2, nda::F_layout>;
    using local_Array_t = memory::unified_array<double, 2, nda::F_layout>;
    long nx = utils::find_proc_grid_min_diff(world.size(),N,N);
    long ny = world.size()/nx;
    auto A =  make_distributed_array<local_Array_t>(world, shape_t<2>{nx,ny},
                        shape_t<2>{N,N}, {16, 16}, true);
    auto B =  make_distributed_array<local_Array_t>(world, shape_t<2>{nx,ny},
                        shape_t<2>{N,N}, {16, 16}, true);
    nda::array<double, 2, nda::F_layout> a(A.local_shape());
    for( auto& v: a) v = rand() / double(RAND_MAX);
    A.local()=a;
    for( auto& v: a) v = rand() / double(RAND_MAX);
    B.local()=a;

    lu_solve(A,B);
  }

  {
    //using local_Array_t = nda::cuarray<double, 2, nda::F_layout>;
    using local_Array_t = memory::unified_array<double, 2, nda::F_layout>;
    long nx = utils::find_proc_grid_min_diff(world.size(),N,N);
    long ny = world.size()/nx;
    auto A =  make_distributed_array<local_Array_t>(world, shape_t<2>{nx,ny},
                        shape_t<2>{N,N}, {16, 16}, true);
    auto B =  make_distributed_array<local_Array_t>(world, shape_t<2>{nx,ny},
                        shape_t<2>{N,N}, {16, 16}, true);
    nda::array<double, 2, nda::F_layout> a(A.local_shape());
    for( auto& v: a) v = rand() / double(RAND_MAX);
    A.local()=a;
    for( auto& v: a) v = rand() / double(RAND_MAX);
    B.local()=a;

    least_squares_solve(A,B);
  }

#endif

}

// slate_ops::inverse over the processor grids simple_dyson can pick: the band
// axis is split over the run's rank count. SLATE only accepts the distribution
// when every non-final block along an axis has the full block size, so the block
// size is min(floor(N/np_i), floor(N/np_j)) — floor, and the minimum over BOTH
// axes. That is the same formula the q-dist W grid uses (see the "ft_buffer_dist"
// case), where it additionally has to be square because the multiply needs
// Bs.nt() == As.mt(); getrf/getri only need this divisibility.
TEST_CASE("distributed_inverse", "[math]")
{
  auto world = boost::mpi3::environment::get_world_instance();

  auto run = [&](const long N) {
    nda::array<ComplexType, 2> A(N, N);
    for (long i = 0; i < N; ++i)
      for (long j = 0; j < N; ++j)
        A(i, j) = ComplexType(std::sin(0.3*i + 0.7*j + 1.0), std::cos(0.2*i - 0.5*j))
                  + (i == j ? ComplexType(2*N) : ComplexType(0));

    nda::array<ComplexType, 2> Ainv_ref(A);
    {
      nda::matrix_view<ComplexType> Am(Ainv_ref);
      Ainv_ref = nda::inverse(Am);
    }

    auto check = [&](long np_i, long np_j) {
      if (np_i*np_j != world.size()) return;
      if (N < np_i or N < np_j) return;
      long bsize = std::min({1024l, N/np_i, N/np_j});
      if (bsize < 1) return;

      auto dA = make_distributed_array<nda::array<ComplexType, 2>>(world,
                    shape_t<2>{np_i, np_j}, shape_t<2>{N, N}, shape_t<2>{bsize, bsize});
      dA.local() = A(dA.local_range(0), dA.local_range(1));

      math::nda::slate_ops::inverse(dA);

      double err = 0.0;
      auto Aloc = dA.local();
      for (auto [i, in] : itertools::enumerate(dA.local_range(0)))
        for (auto [j, jn] : itertools::enumerate(dA.local_range(1)))
          err = std::max(err, std::abs(Aloc(i, j) - Ainv_ref(in, jn)));
      // Identical on every rank after the reduction, so CHECK cannot diverge.
      err = world.all_reduce_value(err, boost::mpi3::max<>{});
      app_log(2, "  inverse: N = {}, pgrid = ({}, {}), bsize = {}, max error = {:.3e}",
              N, np_i, np_j, bsize, err);
      INFO("N = " << N << ", pgrid = (" << np_i << ", " << np_j << "), bsize = " << bsize);
      CHECK(err < 1e-10);
    };

    check(world.size(), 1);
    check(1, world.size());
    long nx = utils::find_proc_grid_min_diff(world.size(), N, N);
    check(nx, world.size()/nx);
    // the transposed grid: find_proc_grid_min_diff returns the larger factor
    // first, so this is the only arm with np_i < np_j.
    check(world.size()/nx, nx);
  };

  run(40);   // 2^3 * 5: exact on every grid np = 8 factors into, so no ragged tile
  run(41);   // prime: ragged last local block on both axes at any np > 1
  run(130);  // even, but not divisible by 4, 8 or 12
  run(283);  // prime, and large enough for several tiles per rank
  run(403);  // 13 * 31: no factor below 13
  run(511);  // 7 * 73: exact at np = 7, ragged at 8, 11 and 13
}

// One gemm, one process grid, several blockings. Nothing else in the suite fixes
// the grid and varies only the blocking, so nothing else can see a tiling bug
// that a single blocking happens to hide (cf. docs/bug_lr_gw_fused_pq_tiling.md).
// The reference is a replicated nda::matmul, independent of the distributed path.
TEST_CASE("multiply_blocking_sweep", "[math]")
{
  auto world = boost::mpi3::environment::get_world_instance();

  auto run = [&](long N) {
    const long np_i = utils::find_proc_grid_min_diff(world.size(), N, N);
    const long np_j = world.size()/np_i;
    if (N < np_i or N < np_j) return;
    const long p_max = std::max(np_i, np_j);

    nda::array<ComplexType, 2> A(N, N), B(N, N);
    for (long i = 0; i < N; ++i)
      for (long j = 0; j < N; ++j) {
        A(i, j) = ComplexType(std::sin(0.31*i + 0.17*j), std::cos(0.11*i - 0.43*j));
        B(i, j) = ComplexType(std::cos(0.23*i - 0.29*j), std::sin(0.37*i + 0.13*j));
      }
    nda::array<ComplexType, 2> Ref = nda::matmul(A, B);
    double nrm = 0.0;
    for (auto v : Ref) nrm = std::max(nrm, std::abs(v));

    // one tile per rank, two tiles per rank, and tile size one
    for (long b : {N/p_max, N/(2*p_max), 1l}) {
      if (b < 1) continue;
      auto dA = make_distributed_array<nda::array<ComplexType, 2>>(world,
                    shape_t<2>{np_i, np_j}, shape_t<2>{N, N}, shape_t<2>{b, b});
      auto dB = make_distributed_array<nda::array<ComplexType, 2>>(world,
                    shape_t<2>{np_i, np_j}, shape_t<2>{N, N}, shape_t<2>{b, b});
      auto dC = make_distributed_array<nda::array<ComplexType, 2>>(world,
                    shape_t<2>{np_i, np_j}, shape_t<2>{N, N}, shape_t<2>{b, b});
      dA.local() = A(dA.local_range(0), dA.local_range(1));
      dB.local() = B(dB.local_range(0), dB.local_range(1));

      math::nda::slate_ops::multiply(dA, dB, dC);

      double err = 0.0;
      auto Cloc = dC.local();
      for (auto [i, in] : itertools::enumerate(dC.local_range(0)))
        for (auto [j, jn] : itertools::enumerate(dC.local_range(1)))
          err = std::max(err, std::abs(Cloc(i, j) - Ref(in, jn)));
      err = world.all_reduce_value(err, boost::mpi3::max<>{});
      app_log(2, "  multiply_blocking_sweep: N = {}, pgrid = ({},{}), b = {}, "
                 "stored = {}, max rel error = {:.3e}",
              N, np_i, np_j, b, dA.block_size()[0], err/nrm);
      INFO("N = " << N << ", pgrid = (" << np_i << ", " << np_j << "), b = " << b);
      CHECK(err < 1e-12*nrm);
    }
  };

  run(40);
  run(41);
  run(130);
  run(283);
}

// multiply_blocking_sweep gives A, B and C the same square shape, grid and block
// size, so its three operands cannot disagree and the conformability check inside
// multiply_impl provably never fires there. gemm_tile_conformability drives the
// predicate directly, with hand-written structs. Neither reaches the plumbing between
// them -- which branch multiply_impl selects, in which order it passes the operands,
// and whether it reads the POST-op extents -- and a bug there fails silently, by never
// firing.
//
// So: one M x K times K x N with an independent block size per axis, fed from real
// distributed arrays, asserted numerically.
//
// Choosing those block sizes is the whole subtlety, and it is the reason this test
// exists. The factory clamps each axis independently, bsize[n] -> min(bsize[n],
// shape[n]/grid[n]), so the tile count an axis ends up with depends on ITS OWN grid
// extent. The contracted axis K sits on grid axis 1 of A and on grid axis 0 of B, so
// the two clamps differ and the SAME requested block size can give A and B different
// tile counts on the axis they share -- a wrong number out of slate::gemm, or the
// abort. Requesting K's block size against the LARGER of the two grid extents makes
// the clamp inactive on both. M is shared by A and C and N by B and C, both on the
// same grid axis in each pair, so those two need no such care.
TEST_CASE("multiply_nonsquare_blocking", "[math]")
{
  auto world = boost::mpi3::environment::get_world_instance();

  const long M = 96, K = 60, N = 40;
  const long np_i = utils::find_proc_grid_min_diff(world.size(), M, N);
  const long np_j = world.size()/np_i;
  if (std::min({M,K,N}) < std::max(np_i,np_j)) return;

  nda::array<ComplexType, 2> A(M,K), B(K,N);
  for (long i = 0; i < M; ++i)
    for (long j = 0; j < K; ++j)
      A(i,j) = ComplexType(std::sin(0.31*i + 0.17*j), std::cos(0.11*i - 0.43*j));
  for (long i = 0; i < K; ++i)
    for (long j = 0; j < N; ++j)
      B(i,j) = ComplexType(std::cos(0.23*i - 0.29*j), std::sin(0.37*i + 0.13*j));
  nda::array<ComplexType, 2> Ref = nda::matmul(A, B);
  double nrm = 0.0;
  for (auto v : Ref) nrm = std::max(nrm, std::abs(v));

  // one tile per rank on each axis, then two, then the smallest the clamp allows
  for (long k : {1l, 2l, 4l}) {
    const long bM = std::max(1l, M/(k*np_i));
    const long bN = std::max(1l, N/(k*np_j));
    const long bK = std::max(1l, K/(k*std::max(np_i,np_j)));   // the shared axis

    auto dA = make_distributed_array<nda::array<ComplexType,2>>(world,
                  shape_t<2>{np_i,np_j}, shape_t<2>{M,K}, shape_t<2>{bM,bK});
    auto dB = make_distributed_array<nda::array<ComplexType,2>>(world,
                  shape_t<2>{np_i,np_j}, shape_t<2>{K,N}, shape_t<2>{bK,bN});
    auto dC = make_distributed_array<nda::array<ComplexType,2>>(world,
                  shape_t<2>{np_i,np_j}, shape_t<2>{M,N}, shape_t<2>{bM,bN});

    // the clamp must not have bitten, or the operands no longer share a partition on
    // the axes they contract over. Asserted rather than skipped: a rank count that
    // cannot express the shape should fail loudly, not vanish from the run.
    REQUIRE(dA.block_size()[1] == dB.block_size()[0]);
    REQUIRE(dA.block_size()[0] == dC.block_size()[0]);
    REQUIRE(dB.block_size()[1] == dC.block_size()[1]);

    dA.local() = A(dA.local_range(0), dA.local_range(1));
    dB.local() = B(dB.local_range(0), dB.local_range(1));

    math::nda::slate_ops::multiply(dA, dB, dC);

    double err = 0.0;
    auto Cloc = dC.local();
    for (auto [i, in] : itertools::enumerate(dC.local_range(0)))
      for (auto [j, jn] : itertools::enumerate(dC.local_range(1)))
        err = std::max(err, std::abs(Cloc(i,j) - Ref(in,jn)));
    err = world.all_reduce_value(err, boost::mpi3::max<>{});
    app_log(2, "  multiply_nonsquare_blocking: {}x{} * {}x{}, pgrid = ({},{}), "
               "b = ({},{},{}), max rel error = {:.3e}",
            M, K, K, N, np_i, np_j, bM, bK, bN, err/nrm);
    INFO("b = (" << bM << "," << bK << "," << bN << ")");
    CHECK(err < 1e-12*nrm);
  }
}

// The conformability predicate behind the utils::check in multiply_impl. It is a
// predicate precisely so that it can be tested: utils::check calls MPI_Abort, so a
// mismatched gemm cannot be run inside a Catch2 test. Extents and tile counts here are
// what slate::gemm receives, i.e. already through the transpose op and the C-order
// row/column swap.
TEST_CASE("gemm_tile_conformability", "[math]")
{
  using math::nda::slate_ops::detail::gemm_operand;
  using math::nda::slate_ops::detail::gemm_tile_mismatch;

  // (100x60) * (60x40) = (100x40), tile counts agreeing on each shared axis
  const gemm_operand A{100,60,4,3}, B{60,40,3,2}, C{100,40,4,2};
  CHECK(gemm_tile_mismatch(A,B,C) == "");
  // one element per tile is conformable too
  CHECK(gemm_tile_mismatch({100,60,100,60},{60,40,60,40},{100,40,100,40}) == "");

  // The silent one: extents agree everywhere, only the contracted axis is tiled
  // differently. slate::gemm runs it and returns a wrong number.
  CHECK(gemm_tile_mismatch(A,{60,40,4,2},C).find("contracted") != std::string::npos);
  CHECK(gemm_tile_mismatch({100,60,4,2},B,C).find("contracted") != std::string::npos);
  // extent mismatch on the contracted axis
  CHECK(gemm_tile_mismatch(A,{59,40,3,2},C).find("contracted") != std::string::npos);
  // the outer axes: A/C rows and B/C columns, tile count and extent
  CHECK(gemm_tile_mismatch(A,B,{100,40,5,2}).find("row") != std::string::npos);
  CHECK(gemm_tile_mismatch(A,B,{101,40,4,2}).find("row") != std::string::npos);
  CHECK(gemm_tile_mismatch(A,B,{100,40,4,3}).find("column") != std::string::npos);
  CHECK(gemm_tile_mismatch(A,B,{100,41,4,2}).find("column") != std::string::npos);

  // the message names the operands it was GIVEN, in the order it was given them.
  // multiply_impl relies on that: it always passes (A,B,C) in CoQui's own orientation,
  // undoing the row/column swap to_slate_view applies to a C-order array, so the axis
  // word and the shape in the message are the ones the caller wrote.
  CHECK(gemm_tile_mismatch(B,A,C,"B","A","C").find("B is 60x40") != std::string::npos);
}

// The factory's distribution, checked as a partition rather than through an
// operation: gather every rank's (origin, local_shape) and verify per axis that
// the local ranges tile [0,N) exactly, that no rank is empty, and how far the
// per-rank loads spread. The spread is only reported here; it is what the
// balanced partition tightens.
TEST_CASE("factory_partition", "[math]")
{
  auto world = boost::mpi3::environment::get_world_instance();

  auto run = [&](shape_t<2> grid, shape_t<2> shape, shape_t<2> bsize) {
    if (grid[0]*grid[1] != world.size()) return;
    if (shape[0] < grid[0] or shape[1] < grid[1]) return;
    auto dA = make_distributed_array<nda::array<ComplexType, 2>>(world, grid, shape, bsize);

    std::array<long, 4> mine{dA.origin()[0], dA.local_shape()[0],
                             dA.origin()[1], dA.local_shape()[1]};
    nda::array<long, 2> all_(world.size(), 4);
    world.all_gather_n(mine.data(), 4, all_.data(), 4);

    INFO("grid = (" << grid[0] << "," << grid[1] << "), shape = (" << shape[0]
         << "," << shape[1] << "), bsize = (" << bsize[0] << "," << bsize[1] << ")");
    for (int d = 0; d < 2; ++d) {
      // the distinct local ranges along axis d, sorted by origin
      std::vector<std::pair<long,long>> rng;
      for (int r = 0; r < world.size(); ++r) {
        std::pair<long,long> e{all_(r, 2*d), all_(r, 2*d+1)};
        if (std::find(rng.begin(), rng.end(), e) == rng.end()) rng.push_back(e);
      }
      std::sort(rng.begin(), rng.end());
      REQUIRE(long(rng.size()) == grid[d]);
      long prev = 0, lmin = shape[d]+1, lmax = -1;
      for (auto [o, l] : rng) {
        REQUIRE(o == prev);            // no gap, no overlap
        REQUIRE(l > 0);                // no empty rank
        prev = o + l;
        lmin = std::min(lmin, l);
        lmax = std::max(lmax, l);
      }
      REQUIRE(prev == shape[d]);       // exactly the index space
      app_log(2, "  factory_partition: axis {}, N = {}, grid = {}, bsize = {}, "
                 "stored = {}, local extents [{},{}], ideal {}",
              d, shape[d], grid[d], bsize[d], dA.block_size()[d], lmin, lmax,
              (shape[d] + grid[d] - 1)/grid[d]);
    }
  };

  const long np = world.size();
  const long nx = utils::find_proc_grid_min_diff(np, 1687, 1687);
  for (long N : {40l, 41l, 130l, 283l, 403l, 511l, 1687l}) {
    if (N < np) continue;
    for (auto g : std::array<shape_t<2>,3>{{ {np,1}, {1,np}, {nx,np/nx} }}) {
      if (N < g[0] or N < g[1]) continue;
      const long p_max = std::max(g[0], g[1]);
      for (long b : {std::min({1024l, N/g[0], N/g[1]}), N/p_max, N/(2*p_max), 1l})
        if (b >= 1) run(g, {N,N}, {b,b});
    }
  }
}

// Matrices smaller than the processor grid: ranks beyond the extent hold empty
// blocks and SLATE runs with idle process rows/columns. inverse (getrf+getri),
// determinant and multiply (incl. the batched rank-3 path of the Dyson/W
// multiplies) must agree with serial LAPACK/BLAS on every grid of world.size().
TEST_CASE("undersized_matrices", "[math]")
{
  auto world = boost::mpi3::environment::get_world_instance();
  long np = world.size();
  using local_Array_t = nda::array<ComplexType, 2>;
  decltype(nda::range::all) all;

  auto val = [](long o, long i, long j, long N) {
    return ComplexType(std::sin(0.3*i + 0.7*j + 1.0 + o), std::cos(0.2*i - 0.5*j + o))
           + (i == j ? ComplexType(2*N + o) : ComplexType(0));
  };

  std::vector<std::pair<long,long>> grids;
  for (long p = 1; p <= np; ++p) if (np%p == 0) grids.emplace_back(p, np/p);

  auto max_err = [&](auto const& dX, auto const& Ref) {
    double err = 0.0;
    auto Xloc = dX.local();
    for (auto [i, in] : itertools::enumerate(dX.local_range(0)))
      for (auto [j, jn] : itertools::enumerate(dX.local_range(1)))
        err = std::max(err, std::abs(Xloc(i, j) - Ref(in, jn)));
    return world.all_reduce_value(err, boost::mpi3::max<>{});
  };

  for (long N : {1l, 2l, 3l}) {
    nda::array<ComplexType, 2> A(N, N), B(N, N);
    for (long i = 0; i < N; ++i)
      for (long j = 0; j < N; ++j) {
        A(i, j) = val(0, i, j, N);
        B(i, j) = val(1, i, j, N);
      }
    nda::array<ComplexType, 2> Ainv_ref(A), AB_ref(N, N), AhB_ref(N, N);
    {
      nda::matrix_view<ComplexType> Am(Ainv_ref);
      Ainv_ref = nda::inverse(Am);
    }
    AB_ref = nda::matmul(A, B);
    AhB_ref = nda::matmul(nda::dagger(A), B);
    ComplexType det_ref;
    {
      nda::matrix<ComplexType> Am(A);
      det_ref = nda::determinant_in_place(Am);
    }

    for (auto [p, q] : grids) {
      INFO("N = " << N << ", pgrid = (" << p << ", " << q << ")");
      auto make = [&]() {
        return make_distributed_array<local_Array_t>(world, shape_t<2>{p, q},
                   shape_t<2>{N, N}, shape_t<2>{1024, 1024}, true);
      };
      auto dA = make();
      REQUIRE(dA.block_size()[0] >= 1);
      REQUIRE(dA.block_size()[1] >= 1);
      REQUIRE(dA.is_slate_compatible());
      long nloc = dA.local().size();
      REQUIRE(world.all_reduce_value(nloc, std::plus<>{}) == N*N);

      // inverse
      dA.local() = A(dA.local_range(0), dA.local_range(1));
      math::nda::slate_ops::inverse(dA);
      double err_inv = max_err(dA, Ainv_ref);

      // determinant
      dA.local() = A(dA.local_range(0), dA.local_range(1));
      auto det = math::nda::slate_ops::determinant(dA);
      double err_det = std::abs(det - det_ref)/std::abs(det_ref);

      // multiply: C = A*B and C = A^H*B, C starting from garbage
      auto dB = make();
      auto dC = make();
      dA.local() = A(dA.local_range(0), dA.local_range(1));
      dB.local() = B(dB.local_range(0), dB.local_range(1));
      dC.local() = ComplexType(7.0, -3.0);
      math::nda::slate_ops::multiply(dA, dB, dC);
      double err_mul = max_err(dC, AB_ref);
      dC.local() = ComplexType(7.0, -3.0);
      math::nda::slate_ops::multiply(H(dA), dB, dC);
      double err_mulh = max_err(dC, AhB_ref);

      app_log(2, "  undersized: N = {}, pgrid = ({}, {}), bsize = ({}, {}), "
                 "err inverse = {:.3e}, det = {:.3e}, A*B = {:.3e}, A^H*B = {:.3e}",
              N, p, q, dA.block_size()[0], dA.block_size()[1],
              err_inv, err_det, err_mul, err_mulh);
      CHECK(err_inv < 1e-12);
      CHECK(err_det < 1e-12);
      CHECK(err_mul < 1e-12);
      CHECK(err_mulh < 1e-12);
    }

    // batched rank-3 multiply: a leading pool axis of 2 when it divides np, the
    // rest of the ranks on the (undersized) matrix axes
    for (long nb : {1l, 2l}) {
      if (np%nb != 0) continue;
      nda::array<ComplexType, 3> A3(nb, N, N), B3(nb, N, N), R3(nb, N, N);
      for (long b = 0; b < nb; ++b) {
        for (long i = 0; i < N; ++i)
          for (long j = 0; j < N; ++j) {
            A3(b, i, j) = val(2+b, i, j, N);
            B3(b, i, j) = val(4+b, i, j, N);
          }
        R3(b, all, all) = nda::matmul(nda::array<ComplexType,2>(A3(b, all, all)),
                                      nda::array<ComplexType,2>(B3(b, all, all)));
      }
      for (long p = 1; p <= np/nb; ++p) {
        if ((np/nb)%p != 0) continue;
        long q = np/nb/p;
        INFO("rank-3: nb = " << nb << ", N = " << N << ", pgrid = (" << nb << ", " << p << ", " << q << ")");
        auto make3 = [&]() {
          return make_distributed_array<nda::array<ComplexType, 3>>(world, shape_t<3>{nb, p, q},
                     shape_t<3>{nb, N, N}, shape_t<3>{1, 1024, 1024}, true);
        };
        auto dA3 = make3(), dB3 = make3(), dC3 = make3();
        dA3.local() = A3(dA3.local_range(0), dA3.local_range(1), dA3.local_range(2));
        dB3.local() = B3(dB3.local_range(0), dB3.local_range(1), dB3.local_range(2));
        dC3.local() = ComplexType(7.0, -3.0);
        math::nda::slate_ops::multiply(dA3, dB3, dC3);
        double err = 0.0;
        auto Cloc = dC3.local();
        for (auto [b, bn] : itertools::enumerate(dC3.local_range(0)))
          for (auto [i, in] : itertools::enumerate(dC3.local_range(1)))
            for (auto [j, jn] : itertools::enumerate(dC3.local_range(2)))
              err = std::max(err, std::abs(Cloc(b, i, j) - R3(bn, in, jn)));
        err = world.all_reduce_value(err, boost::mpi3::max<>{});
        app_log(2, "  undersized rank-3: N = {}, pgrid = ({}, {}, {}), err A*B = {:.3e}",
                N, nb, p, q, err);
        CHECK(err < 1e-12);
      }
    }
  }
}

// scr_coulomb_fourier_t::ft_buffer_dist — the q-dist distribution, which on the
// LR path is the one every W(iω) is carried on.
// Three properties are load-bearing on that path: the (P,Q) block is square
// (the C-order branch of multiply_impl issues slate::multiply(a,Bs,As,b,Cs),
// which needs Bs.nt() == As.mt()), the array still stores that square block
// after make_distributed_array's min(bsize, shape/grid) clamp — that clamp is
// what the fused FT branches and SLATE both read — and the two rank-4
// multiplies of lr_dyson_W_in_place are numerically right on the grid.
TEST_CASE("ft_buffer_dist", "[math]")
{
  using methods::solvers::scr_coulomb_fourier_t;
  using grid_t = std::array<long, 4>;

  auto world = boost::mpi3::environment::get_world_instance();
  auto all = nda::range::all;

  // --- pure function: square (P,Q) block, and the LR duplicate agrees ---
  // utils::lr_W_tau_local_dist deliberately duplicates ft_buffer_dist's body (the LR
  // and ground-state distribution helpers stay separate for now). It has to stay
  // value-identical, or the FT stops fusing silently — the FT engine decides
  // whether to fuse by comparing against its OWN ft_buffer_dist. This sweep is the
  // build-time tripwire for that drift; solve_lr_dyson_W's guard is the runtime one.
  // (nproc, nq, nw_half, NP). The last row is the production point of record:
  // BaBiO3 nk8, 768 ranks, nq = 512, THC nIpts = 1687.
  const std::array<grid_t, 10> sweep = {{
      {1, 8, 4, 98},   {8, 8, 18, 98},   {16, 8, 18, 98},  {24, 8, 18, 98},
      {32, 8, 18, 98}, {64, 8, 18, 98},  {24, 8, 18, 41},  {32, 8, 18, 41},
      {96, 512, 36, 1687}, {768, 512, 36, 1687}}};

  for (auto s : sweep) {
    const long nproc = s[0], nq = s[1], nwh = s[2], NP = s[3];
    auto [b_pgrid, b_bsize] =
        scr_coulomb_fourier_t::ft_buffer_dist(nproc, {nwh, nq, NP, NP});
    INFO("nproc = " << nproc << ", nq = " << nq << ", nw_half = " << nwh
         << ", NP = " << NP << ", pgrid = (" << b_pgrid[0] << "," << b_pgrid[1]
         << "," << b_pgrid[2] << "," << b_pgrid[3] << ")");
    CHECK(b_bsize[2] == b_bsize[3]);
    CHECK((utils::lr_W_tau_local_dist(nproc, nwh, nq, NP) ==
           scr_coulomb_fourier_t::ft_buffer_dist(nproc, {nwh, nq, NP, NP})));
  }

  // The production point, spelled out: the P-split grid whose SUMMA was
  // measured, with the 1024-capped square tile min(1024, 1687/3, 1687/1).
  {
    auto [pg, bs] = scr_coulomb_fourier_t::ft_buffer_dist(768, {36, 512, 1687, 1687});
    CHECK((pg == grid_t{1, 256, 3, 1}));
    CHECK((bs == grid_t{1, 1, 562, 562}));
    CHECK((utils::lr_W_tau_local_dist(768, 36, 512, 1687) == std::make_pair(pg, bs)));
  }

  // --- the stored block size, and the two Dyson multiplies on the grid ---
  const long nproc = world.size();

  auto check_grid = [&](long nq, long NP) {
    const long nwh = 2;
    auto [pg, bs] = scr_coulomb_fourier_t::ft_buffer_dist(nproc, {nwh, nq, NP, NP});
    if (nwh < pg[0] or nq < pg[1] or NP < pg[2] or NP < pg[3]) return;
    INFO("nproc = " << nproc << ", nq = " << nq << ", NP = " << NP
         << ", pgrid = (" << pg[0] << "," << pg[1] << "," << pg[2] << ","
         << pg[3] << "), bsize = (" << bs[2] << "," << bs[3] << ")");

    const shape_t<4> gshape{nwh, nq, NP, NP};
    using local_Array_t = nda::array<ComplexType, 4>;
    auto dPi  = make_distributed_array<local_Array_t>(world, pg, gshape, bs);
    auto dW1  = make_distributed_array<local_Array_t>(world, pg, gshape, bs);
    auto dW2  = make_distributed_array<local_Array_t>(world, pg, gshape, bs);
    auto dTmp = make_distributed_array<local_Array_t>(world, pg, gshape, bs);

    CHECK(dPi.block_size()[2] == dPi.block_size()[3]);
    CHECK((dPi.block_size() == bs));

    // Replicated operands; the reference below is formed from them rank-locally,
    // so it is independent of the distributed path under test.
    auto val = [NP](long o, long w, long q, long i, long j) {
      double x = 0.31*double(i) + 0.17*double(j) + 0.7*double(w)
               + 1.3*double(q) + double(o);
      return ComplexType(std::sin(x), std::cos(0.5*x)) / double(NP)
             + (i == j ? ComplexType(1.0) : ComplexType(0.0));
    };
    nda::array<ComplexType, 4> Pi(gshape), W1(gshape), W2(gshape), Ref(gshape);
    for (long w = 0; w < nwh; ++w)
      for (long q = 0; q < nq; ++q)
        for (long i = 0; i < NP; ++i)
          for (long j = 0; j < NP; ++j) {
            Pi(w, q, i, j) = val(0, w, q, i, j);
            W1(w, q, i, j) = val(1, w, q, i, j);
            W2(w, q, i, j) = val(2, w, q, i, j);
          }

    // ΔW = W(q+Q) · ΔΠ · W(q): the two multiplies of lr_dyson_W_in_place, in
    // the same order.
    for (long w = 0; w < nwh; ++w)
      for (long q = 0; q < nq; ++q) {
        nda::array<ComplexType, 2> a = W2(w, q, all, all);
        nda::array<ComplexType, 2> b = Pi(w, q, all, all);
        nda::array<ComplexType, 2> c = W1(w, q, all, all);
        Ref(w, q, all, all) = nda::matmul(nda::matmul(a, b), c);
      }

    auto copy_in = [](auto& d, nda::array<ComplexType, 4> const& g) {
      auto loc = d.local();
      for (auto [i0, n0] : itertools::enumerate(d.local_range(0)))
        for (auto [i1, n1] : itertools::enumerate(d.local_range(1)))
          for (auto [i2, n2] : itertools::enumerate(d.local_range(2)))
            for (auto [i3, n3] : itertools::enumerate(d.local_range(3)))
              loc(i0, i1, i2, i3) = g(n0, n1, n2, n3);
    };
    copy_in(dPi, Pi);
    copy_in(dW1, W1);
    copy_in(dW2, W2);

    math::nda::slate_ops::multiply(dW2, dPi, dTmp);
    math::nda::slate_ops::multiply(dTmp, dW1, dPi);

    double err = 0.0, nrm = 0.0;
    auto loc = dPi.local();
    for (auto [i0, n0] : itertools::enumerate(dPi.local_range(0)))
      for (auto [i1, n1] : itertools::enumerate(dPi.local_range(1)))
        for (auto [i2, n2] : itertools::enumerate(dPi.local_range(2)))
          for (auto [i3, n3] : itertools::enumerate(dPi.local_range(3))) {
            err = std::max(err, std::abs(loc(i0, i1, i2, i3) - Ref(n0, n1, n2, n3)));
            nrm = std::max(nrm, std::abs(Ref(n0, n1, n2, n3)));
          }
    err = world.all_reduce_value(err, boost::mpi3::max<>{});
    nrm = world.all_reduce_value(nrm, boost::mpi3::max<>{});
    app_log(2, "  ft_buffer_dist: nq = {}, NP = {}, pgrid = ({},{},{},{}), "
               "bsize = ({},{}), max rel error = {:.3e}",
            nq, NP, pg[0], pg[1], pg[2], pg[3],
            dPi.block_size()[2], dPi.block_size()[3], err/nrm);
    CHECK(err < 1e-12 * nrm);
  };

  // nq >= nproc: every rank owns one q, (P,Q) is local and multiply_impl takes
  // its rank-local gemm short circuit.
  check_grid(nproc, 41);
  // nq = 2: (P,Q) gets nproc/2 ranks, so this is a real SLATE SUMMA from 4 ranks
  // up (at nproc = 2 it is still the rank-local short circuit). NP = 41 does not
  // divide the P/Q rank counts, so the tiles are ragged.
  check_grid(2, 40);
  check_grid(2, 41);
  // nq = 1: the whole rank count goes into (P,Q) — the widest SUMMA available,
  // and the one arm guaranteed to be a real SUMMA at any nproc > 1.
  check_grid(1, 41);
}

/*
TEST_CASE("test_solve","[math]")
{
  auto world = boost::mpi3::environment::get_world_instance();
  nda::array<ComplexType,2> A,B;

  {
    h5::file fh5("ls_solve.h5",'r');
    nda::h5_read(fh5, "A", A);
    nda::h5_read(fh5, "B", B);
  }
  int N = A.shape(0);
  int M = B.shape(1);
  utils::check(A.shape(1)==N,"Size mismatch.");
  utils::check(B.shape(0)==N,"Size mismatch.");

  if(world.root()) {
    nda::array<ComplexType,2> A_ = A;
    nda::array<ComplexType,2> B_ = B;
    nda::array<ComplexType,1> work(4*N); 
    nda::array<double,1> rwork(4*N); 
    nda::array<int,1> ipiv(N); 
    int info;
    double anorm = nda::lapack::f77::lange('I',N,N,A_.data(),N,rwork.data());
    app_log(0," I-norm: {}",anorm);
    double rcond;
    nda::lapack::f77::getrf(N,N,A_.data(),N,ipiv.data(),info);
    app_log(0," getrf - info:{}",info);
    nda::lapack::f77::gecon('I',N,A_.data(),N,anorm,rcond,work.data(),rwork.data(),info);
    app_log(0," gecon - info:{}, cond: {}",info,rcond);

    A_=A;
    ::nda::array<double, 1> C(std::min(A_.shape()[0],A_.shape()[1]));
    int rank(0);
    info = ::nda::lapack::gelss(A_,B_,C,-1,rank);
    app_log(0," H(C)*C matrix in LS solve: dims:{}, rank:{}",A_.shape()[0],rank);
    utils::check( info==0, "Problems with gelss solve. ");
    nda::array<ComplexType,2> C_ = B;
    nda::blas::gemm(ComplexType(1.0),A,B_,ComplexType(0.0),C_);
    double err=0.0;
    app_log(0,"B(0,0): {}, ~B(0,0):{}",B(0,0),C_(0,0));
    for(int i=0; i<N; ++i) 
      for(int j=0; j<M; ++j)
        err += std::abs(B(i,j)-C_(i,j)); 
    app_log(0," zgelss error: {}",err);
  }

  std::array<long, 2> bsz = { N/world.size(), N};

  // using slate::lu_solve following thc.icc
  {
    auto dA =  make_distributed_array<nda::array<ComplexType,2>>(world, 
			shape_t<2>{world.size(),1},
                        shape_t<2>{N,N}, 
			shape_t<2>{bsz[0],bsz[0]});
    auto dB =  make_distributed_array<nda::array<ComplexType,2>>(world, 
			shape_t<2>{world.size(),1},
                        shape_t<2>{N,M}, 
			bsz);
    auto dC =  make_distributed_array<nda::array<ComplexType,2>>(world, 
			shape_t<2>{world.size(),1},
                        shape_t<2>{N,M}, 
			bsz);
    dA.local() = A( dA.local_range(0), dA.local_range(1) );
    dB.local() = B( dB.local_range(0), dB.local_range(1) );

    for( auto& v: dA.local() ) v = std::conj(v);
    auto As = math::nda::detail::to_slate_view<true>(dA);
    auto Bts = math::nda::detail::to_slate_view<true>(math::nda::transpose(dB));
    slate::lu_solve(As,Bts);

    // dA = A
    dA.local() = A( dA.local_range(0), dA.local_range(1) );

    math::nda::slate_ops::multiply(dA,dB,dC);
    double err=0.0;
    if(world.root()) app_log(0,"B(0,0): {}, ~B(0,0):{}",B(0,0),dC.local()(0,0));
    auto Bloc = dB.local();
    auto Cloc = dC.local();
    for( auto [i,in] : itertools::enumerate(dB.local_range(0)) )
      for( auto [j,jn] : itertools::enumerate(dB.local_range(1)) ) 
        err += std::abs(B(in,jn)-Cloc(i,j));
    err = world.reduce_value(err,std::plus<>{});
    app_log(0," zgelss error: {} ",err);
  } 

  // using slate::least_squares_solve(As,Bs);
  {
    auto dA =  make_distributed_array<nda::array<ComplexType,2>>(world,
                        shape_t<2>{world.size(),1},
                        shape_t<2>{N,N},
                        shape_t<2>{bsz[0],bsz[0]});
    auto dB =  make_distributed_array<nda::array<ComplexType,2>>(world,
                        shape_t<2>{world.size(),1},
                        shape_t<2>{N,M},
                        bsz);
    auto dC =  make_distributed_array<nda::array<ComplexType,2>>(world,
                        shape_t<2>{world.size(),1},
                        shape_t<2>{N,M},
                        bsz);
    dA.local() = A( dA.local_range(0), dA.local_range(1) );
    dB.local() = B( dB.local_range(0), dB.local_range(1) );

    auto As = math::nda::detail::to_slate_view<true>(dA);
    auto Bts = math::nda::detail::to_slate_view<true>(math::nda::transpose(dB));
    slate::lu_solve(As,Bts);

    // dA = A
    dA.local() = A( dA.local_range(0), dA.local_range(1) );

    math::nda::slate_ops::multiply(dA,dB,dC);
    double err=0.0,err1=0.0;
    if(world.root()) app_log(0,"B(0,0): {}, ~B(0,0):{}",B(0,0),dC.local()(0,0));
    auto Bloc = dB.local();
    auto Cloc = dC.local();
    for( auto [i,in] : itertools::enumerate(dB.local_range(0)) )
      for( auto [j,jn] : itertools::enumerate(dB.local_range(1)) ) {
        err += std::abs(Bloc(i,j)-Cloc(i,j));
        err1 += std::abs(B(in,jn)-Cloc(i,j));
      }
    err = world.reduce_value(err,std::plus<>{});
    err1 = world.reduce_value(err1,std::plus<>{});
    app_log(0," zgelss error: {} (global index: {})",err,err1);
  }

}
*/


// Distributed fill of Z (Hermitian PSD) and Pi (general complex, small norm so that I - Z*Pi is
// well conditioned) from one global seed, so every rank sees the same global matrices.
static void dyson_random_inputs(long N, nda::matrix<ComplexType>& Z, nda::matrix<ComplexType>& Pi)
{
  std::mt19937 gen(12345);
  std::normal_distribution<double> dist(0.0, 1.0);
  nda::matrix<ComplexType> G(N, N);
  for (long i = 0; i < N; ++i)
    for (long j = 0; j < N; ++j) {
      G(i, j) = ComplexType(dist(gen), dist(gen));
      Pi(i, j) = ComplexType(dist(gen), dist(gen)) * (0.05 / std::sqrt(double(N)));
    }
  nda::matrix<ComplexType> Gh(N, N);
  for (long i = 0; i < N; ++i)
    for (long j = 0; j < N; ++j) Gh(i, j) = std::conj(G(j, i));
  Z = G * Gh;
  Z *= 1.0 / double(N);
}

// Subtracts the identity from a distributed square matrix using global indices.
static void dyson_subtract_identity(auto& dA)
{
  auto Aloc = dA.local();
  for (auto [i, in] : itertools::enumerate(dA.local_range(0)))
    for (auto [j, jn] : itertools::enumerate(dA.local_range(1)))
      if (in == jn) Aloc(i, j) -= ComplexType(1.0);
}

// W = Z [I - Pi*Z]^{-1} - Z through multiply + lu_solve_right, as in dyson_W_in_place.
// dPi, dZ are inputs; dA is scratch; W lands in dX.
static void dyson_W_via_lu_solve(auto& dZ, auto& dPi, auto& dA, auto& dX)
{
  math::nda::slate_ops::multiply(dPi, dZ, dA);
  dyson_subtract_identity(dA);
  dA.local() *= -1.0;
  dX.local() = dZ.local();
  long info = math::nda::slate_ops::lu_solve_right(dA, dX);
  REQUIRE(info == 0);
  dX.local() -= dZ.local();
}

// Grids and block sizes the Dyson solve runs on: band axis over all ranks, over a single rank
// column, and the near-square grid. SLATE needs square blocks no larger than N/np on each axis.
static std::vector<std::array<long, 3>> dyson_grids(long world_size, long N, long bsize_max)
{
  std::vector<std::array<long, 3>> grids;
  auto add = [&](long np_i, long np_j) {
    if (np_i * np_j != world_size or N < np_i or N < np_j) return;
    long bsize = std::min({bsize_max, N / np_i, N / np_j});
    if (bsize >= 1) grids.push_back({np_i, np_j, bsize});
  };
  add(world_size, 1);
  add(1, world_size);
  long nx = utils::find_proc_grid_min_diff(world_size, N, N);
  add(nx, world_size / nx);
  return grids;
}

// Distributed LU solve (slate_ops::lu_solve_right): W = Z [I - Pi*Z]^{-1} - Z against
// W_ref = [I - Z*Pi]^{-1} Z - Z (dense nda::inverse on every rank), relative Frobenius error below
// 1e-12, at sizes not divisible by the tile size or the rank count. Run on grids over the world
// communicator (SLATE branch) and on a one-rank communicator per rank (serial LAPACK branch:
// dyson_W_in_place's wq_intra_comm when the (P, Q) grid is 1x1).
TEST_CASE("distributed_dyson_lu_solve", "[math]")
{
  auto world = boost::mpi3::environment::get_world_instance();
  auto self = world.split(world.rank());

  for (long N : {40l, 41l, 97l, 257l}) {
    nda::matrix<ComplexType> Z(N, N), Pi(N, N);
    dyson_random_inputs(N, Z, Pi);
    nda::matrix<ComplexType> A(-(Z * Pi));
    for (long i = 0; i < N; ++i) A(i, i) += 1.0;
    nda::matrix<ComplexType> W_ref(nda::inverse(A) * Z - Z);
    double W_ref_norm = nda::frobenius_norm(W_ref);

    // Relative error of the LU-solve W on the given communicator and grid
    auto check_grid = [&](auto& comm, long np_i, long np_j, long bsize, const char* label) {
      using Array_2D_t = nda::array<ComplexType, 2>;
      auto make = [&]() {
        return make_distributed_array<Array_2D_t>(comm, shape_t<2>{np_i, np_j}, shape_t<2>{N, N},
                                                  shape_t<2>{bsize, bsize}, true);
      };
      auto dZ = make(), dPi = make(), dA = make(), dX = make();
      dZ.local() = Z(dZ.local_range(0), dZ.local_range(1));
      dPi.local() = Pi(dPi.local_range(0), dPi.local_range(1));

      dyson_W_via_lu_solve(dZ, dPi, dA, dX);

      double err = 0.0;
      auto Xloc = dX.local();
      for (auto [i, in] : itertools::enumerate(dX.local_range(0)))
        for (auto [j, jn] : itertools::enumerate(dX.local_range(1)))
          err += std::norm(Xloc(i, j) - W_ref(in, jn));
      err = std::sqrt(comm.all_reduce_value(err, std::plus<>{})) / W_ref_norm;
      app_log(2, "  dyson lu_solve ({}): N = {}, pgrid = ({}, {}), bsize = {}, rel err = {:.3e}",
              label, N, np_i, np_j, bsize, err);
      INFO(label << ": N = " << N << ", pgrid = (" << np_i << ", " << np_j << "), bsize = " << bsize);
      CHECK(err < 1e-12);
    };

    // Grids over the world communicator
    for (auto [np_i, np_j, bsize] : dyson_grids(world.size(), N, 64))
      check_grid(world, np_i, np_j, bsize, "world");
    // One 1x1 grid per rank (serial getrf/getrs branch)
    check_grid(self, 1, 1, std::min(64l, N), "self");
  }
}

} // bdft_tests
