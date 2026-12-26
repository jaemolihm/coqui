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
#include "methods/scr_coulomb/wq_tail_balance.hpp"
#include "methods/scr_coulomb/lr_scr_coulomb_t.hpp"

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
  };

  run(40);
  // Not divisible by the rank counts ctest uses: ragged last local block and a
  // short trailing tile on both axes, which is the production geometry (THC
  // nIpts 1687 split over 3 P ranks).
  run(41);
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

  // --- pure function: square (P,Q) block ---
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
    // The grid uses every rank, and the square (P,Q) block fits at least once into each of the P and Q tasks
    CHECK(b_pgrid[1] * b_pgrid[2] * b_pgrid[3] == nproc);
    CHECK(NP / b_bsize[2] >= std::max(b_pgrid[2], b_pgrid[3]));
  }

  // The production point, spelled out: the P-split grid whose SUMMA was
  // measured, with the 1024-capped square tile min(1024, 1687/3, 1687/1).
  {
    auto [pg, bs] = scr_coulomb_fourier_t::ft_buffer_dist(768, {36, 512, 1687, 1687});
    CHECK((pg == grid_t{1, 256, 3, 1}));
    CHECK((bs == grid_t{1, 1, 562, 562}));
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

// utils::lr_W_q_local_dist: on several uniform nodes the τ pools lie inside one node (the pool size divides the ranks per
// node); the previous rule (fewest idle τ slots, ties to more pools) otherwise
TEST_CASE("lr_w_q_local_dist_node_pools", "[math]")
{
  auto tpools = [](long nproc, long nt, long rpn) { return std::get<0>(utils::lr_W_q_local_dist(nproc, nt, 1133, rpn))[0]; };

  // nt = 41, 96 ranks per node, 3, 4, 5 nodes: pools of 48, 96 and 96 ranks (6, 4, 5 pools)
  CHECK(tpools(288, 41, 96) == 6);
  CHECK(tpools(384, 41, 96) == 4);
  CHECK(tpools(480, 41, 96) == 5);
  // one node: every pool count is inside the node, so the idle-slot rule alone decides (6 pools idle 1 slot)
  CHECK(tpools(96, 41, 96) == 6);
  // uneven nodes or ranks not node-contiguous (rpn <= 0): the idle-slot rule alone
  CHECK(tpools(480, 41, 0) == 6);
  CHECK(tpools(384, 41, -1) == 6);
  // a sub-communicator that is not a whole number of nodes
  CHECK(tpools(100, 41, 96) == 4);
}

// utils::block_ranks_per_node on a communicator whose "nodes" are made by hand: consecutive blocks of 2 ranks are block
// placed, interleaved ranks (even/odd, like --map-by node) give -1, a 3-rank block over 4 ranks gives 0 (uneven).
// The real shared-memory split of a one-node test run is only the consecutive layout.
TEST_CASE("block_ranks_per_node", "[math]")
{
  auto world = boost::mpi3::environment::get_world_instance();
  if (world.size() != 4) return;
  const long r = world.rank();
  auto blocks = world.split(r / 2, r);
  CHECK(utils::block_ranks_per_node(world, blocks) == 2);
  auto interleaved = world.split(r % 2, r);
  CHECK(utils::block_ranks_per_node(world, interleaved) == -1);
  auto uneven = world.split(r / 3, r);
  CHECK(utils::block_ranks_per_node(world, uneven) == 0);
  auto node = world.split_shared();
  CHECK(utils::block_ranks_per_node(world, node) == world.size());
}

// slate_ops::lu_solve<true> on a Hermitian matrix: the SLATE branch (grids over the world communicator) vs the serial
// getrf/getrs branch (one 1x1 grid per rank, which ignores `hermitian`) vs X_ref = A^-1 B (dense nda::inverse), as
// thc::intvec_impl calls it for the least-squares fit (C(q) X = Z(q)) and the overlap inverse. The two branches agree
// only because A is Hermitian. Relative Frobenius errors below 1e-12, at sizes not divisible by the rank count or tile.
TEST_CASE("lu_solve_hermitian_serial_vs_slate", "[math]")
{
  auto world = boost::mpi3::environment::get_world_instance();
  auto self = world.split(world.rank());

  for (long N : {40l, 97l}) {
    const long M = N + 11;
    std::mt19937 gen(4321);
    std::normal_distribution<double> dist(0.0, 1.0);
    nda::matrix<ComplexType> G(N, N), B(N, M);
    for (long i = 0; i < N; ++i) {
      for (long j = 0; j < N; ++j) G(i, j) = ComplexType(dist(gen), dist(gen));
      for (long j = 0; j < M; ++j) B(i, j) = ComplexType(dist(gen), dist(gen));
    }
    // A = G G^H / N + 0.5 I, exactly Hermitian (symmetrized)
    nda::matrix<ComplexType> A(N, N);
    for (long i = 0; i < N; ++i)
      for (long j = 0; j < N; ++j) {
        ComplexType a(0.0), b(0.0);
        for (long k = 0; k < N; ++k) {
          a += G(i, k) * std::conj(G(j, k));
          b += G(j, k) * std::conj(G(i, k));
        }
        A(i, j) = 0.5 * (a + std::conj(b)) / double(N);
      }
    for (long i = 0; i < N; ++i) A(i, i) = ComplexType(A(i, i).real() + 0.5, 0.0);
    nda::matrix<ComplexType> X_ref(nda::inverse(A) * B);
    double X_ref_norm = nda::frobenius_norm(X_ref);

    auto check_grid = [&](auto& comm, long np_i, long np_j, long bsize, const char* label) {
      using Array_2D_t = nda::array<ComplexType, 2>;
      auto dA = make_distributed_array<Array_2D_t>(comm, shape_t<2>{np_i, np_j}, shape_t<2>{N, N},
                                                   shape_t<2>{bsize, bsize}, true);
      auto dB = make_distributed_array<Array_2D_t>(comm, shape_t<2>{np_i, np_j}, shape_t<2>{N, M},
                                                   shape_t<2>{bsize, bsize}, true);
      dA.local() = A(dA.local_range(0), dA.local_range(1));
      dB.local() = B(dB.local_range(0), dB.local_range(1));
      long info = math::nda::slate_ops::lu_solve<true>(dA, dB);
      REQUIRE(info == 0);
      double err = 0.0;
      auto Bloc = dB.local();
      for (auto [i, in] : itertools::enumerate(dB.local_range(0)))
        for (auto [j, jn] : itertools::enumerate(dB.local_range(1)))
          err += std::norm(Bloc(i, j) - X_ref(in, jn));
      err = std::sqrt(comm.all_reduce_value(err, std::plus<>{})) / X_ref_norm;
      app_log(2, "  lu_solve<true> ({}): N = {}, pgrid = ({}, {}), bsize = {}, rel err vs A^-1 B = {:.3e}",
              label, N, np_i, np_j, bsize, err);
      INFO(label << ": N = " << N << ", pgrid = (" << np_i << ", " << np_j << "), bsize = " << bsize);
      CHECK(err < 1e-12);
    };

    for (auto [np_i, np_j, bsize] : dyson_grids(world.size(), N, 16))
      check_grid(world, np_i, np_j, bsize, "slate");
    check_grid(self, 1, 1, std::min(16l, N), "serial");
  }
}

// Whole-frequency owner slices vs an indexed tiled reference in both directions.
// Nonuniform sizes catch dropped frequencies, wrong q labels and duplicate rows.
TEST_CASE("lr_w_frequency_distribution", "[math]")
{
  auto world = boost::mpi3::environment::get_world_instance();
  const long ranks = world.size();
  if (ranks < 2) return;
  const long n = 2*ranks + 1, nq = ranks/2 + 1 - (ranks == 2), nw = 7;
  auto tiled = make_distributed_array<nda::array<ComplexType,4>>(
      world, {1,1,ranks,1}, {nw,nq,n,n}, {1,1,1,n});
  auto values = [](auto& array, bool initialize) {
    auto x = array.local();
    auto [w0,q0,p0,r0] = array.origin();
    double error = 0;
    for (long w = 0; w < x.extent(0); ++w)
      for (long q = 0; q < x.extent(1); ++q)
        for (long p = 0; p < x.extent(2); ++p)
          for (long r = 0; r < x.extent(3); ++r) {
            ComplexType v(w+w0+7*(q+q0), p+p0+array.global_shape()[2]*(r+r0));
            if (initialize) x(w,q,p,r) = v;
            else error += std::norm(x(w,q,p,r)-v);
          }
    return error;
  };
  values(tiled, true);
  using cache = methods::solvers::lr_w_irrep_cache;
  auto [q,lo,hi] = cache::frequency_slice(nw, ranks, world.rank(), std::vector<double>(nq,1.));
  cache::matrices owned(std::addressof(world), {ranks,1,1,1}, tiled.global_shape(),
                        {hi-lo,1,n,n}, {lo,q,0,0}, {1,1,n,n});
  math::nda::redistribute(tiled, owned);
  auto error = values(owned, false);
  tiled.local() = ComplexType{};
  math::nda::redistribute(owned, tiled);
  REQUIRE(error == 0);
  REQUIRE(values(tiled, false) == 0);
}

TEST_CASE("wq_tail_balance", "[math]")
{
  // wq_tail_balance_t on (w, q, P, Q) layouts with uneven q pools vs the plain layout: every lent row reaches its
  // borrower unchanged, each rank processes floor or ceil of nq*nw/nqpools matrices (also with fewer q points than
  // pools: the pools beyond the last q borrow), and a row changed on the
  // borrower returns to the owner's slot (exact copies).
  using methods::solvers::wq_tail_balance_t;
  using Array_4D_t = nda::array<ComplexType, 4>;
  auto world = boost::mpi3::environment::get_world_instance();
  const long np = world.size();
  const long nw = 7, NP = 6;
  auto value = [](long w, long q, long P, long Q) { return ComplexType(w + 100 * q, P + 10 * Q); };

  // (npools, np_P, np_Q, nq): q pools of single ranks, and of two ranks when np is even
  // also fewer q points than pools (the pools beyond the last q hold none, as in W_omega_balanced_proc_grid)
  std::vector<std::array<long, 4>> cases = {{np, 1, 1, 2 * np + 1}, {np, 1, 1, 3 * np - 1}, {np, 1, 1, np - np / 4 - 1},
                                            {np, 1, 1, (np + 1) / 2}};
  if (np % 2 == 0) cases.push_back({np / 2, 2, 1, np + 1});
  std::erase_if(cases, [](auto const& c) { return c[3] < 1; });
  for (auto [npools, npP, npQ, nq] : cases) {
    INFO("npools = " << npools << ", (P, Q) grid = (" << npP << ", " << npQ << "), nq = " << nq);
    auto dX = make_distributed_array<Array_4D_t>(world, {1, npools, npP, npQ}, {nw, nq, NP, NP}, {1, 1, 1, 1});
    auto X = dX.local();
    auto [ow, oq, oP, oQ] = dX.origin();
    for (long w = 0; w < X.extent(0); ++w)
      for (long q = 0; q < X.extent(1); ++q)
        for (long P = 0; P < X.extent(2); ++P)
          for (long Q = 0; Q < X.extent(3); ++Q) X(w, q, P, Q) = value(w, q + oq, P + oP, Q + oQ);

    wq_tail_balance_t balance(dX);
    REQUIRE(balance.active() == (nq % npools != 0));
    long nq_loc = X.extent(1);
    long nmat = nq_loc * nw - (balance.tail() >= 0 ? nw - balance.n_kept() : 0) + balance.n_borrowed();
    long nmax = world.all_reduce_value(nmat, boost::mpi3::max<>{});
    long nmin = world.all_reduce_value(nmat, boost::mpi3::min<>{});
    REQUIRE(nmax == (nq * nw + npools - 1) / npools);
    REQUIRE(nmin == nq * nw / npools);

    nda::array<ComplexType, 3> B;
    balance.lend_rows(X, B);
    long n = nq / npools, npq = npP * npQ;
    for (auto const& seg : balance.borrowed()) {
      long owner_pool = seg.peer / npq;
      long q_tail = (owner_pool + 1) * (n + 1) - 1;
      for (long w = seg.w0; w < seg.w1; ++w)
        for (long P = 0; P < B.extent(1); ++P)
          for (long Q = 0; Q < B.extent(2); ++Q)
            REQUIRE(B(seg.row0 + w - seg.w0, P, Q) == value(w, q_tail, P + oP, Q + oQ));
    }
    B *= ComplexType(-1.0);
    balance.return_rows(B, X);
    long tail = balance.tail();
    for (long w = 0; w < nw; ++w)
      for (long q = 0; q < nq_loc; ++q) {
        double sign = (q == tail and w >= balance.n_kept()) ? -1.0 : 1.0;
        for (long P = 0; P < X.extent(2); ++P)
          for (long Q = 0; Q < X.extent(3); ++Q) REQUIRE(X(w, q, P, Q) == sign * value(w, q + oq, P + oP, Q + oQ));
      }
  }
}


// Artificially make rank 0 slow. Check that equal column gauges allow exact
// transfers and opposite gauges leave every projected row on its old rank.
TEST_CASE("lr_w_shared_basis", "[math]")
{
  auto world = boost::mpi3::environment::get_world_instance();
  const long ranks = world.size();
  if (ranks < 2) return;
  auto W = make_distributed_array<nda::array<ComplexType,4>>(
      world, {1,ranks,1,1}, {6,ranks,1,1}, {1,1,1,1});
  for (bool mismatch : {true,false}) {
    methods::solvers::lr_w_irrep_cache cache;
    auto& b = cache.bases.emplace_back();
    b.Np = 1;
    b.n_H = 2;
    b.irrep_dim = b.irrep_mult = {1};
    b.irrep_kind = {methods::lg_complex};
    b.col_ptr = b.z_block_offset = {0,1};
    b.row = b.col0 = {0};
    b.val = {mismatch && !world.root() ? -1. : 1.};
    cache.sample = world.root() ? 60. : 1.;
    for (long w = 0; w < 6; ++w) {
      auto& leg = cache.rows.emplace_back().right;
      leg.basis = &b;
      leg.blocks = {ComplexType(w,world.rank())};
    }
    cache.lend_checked(W, [&](long) -> auto const& { return b; }, false);
    CHECK(cache.kept + long(cache.guest_loan.size()) == long(cache.rows.size()));
    for (long i=0; i<cache.kept; ++i)
      CHECK(cache.rows[i].right.blocks[0] == ComplexType(i,world.rank()));
    for (long i=0; i<long(cache.guest_loan.size()); ++i)
      CHECK(cache.rows[cache.kept+i].right.blocks[0] == ComplexType(cache.loans[cache.guest_loan[i]].id,0));
    long moved=cache.guest_loan.size();
    MPI_Allreduce(MPI_IN_PLACE,&moved,1,MPI_LONG,MPI_SUM,world.get());
    CHECK((moved == 0) == mismatch);
    if (world.root()) CHECK(cache.kept + moved == 6);
  }
}

// lr_w_irrep_cache::lend_checked with both block stores of a projected leg (complex blocks of the lg_complex irreps, real_blocks of the lg_real
// irreps; mixed kinds and multiplicities) and with a dense matrix, against the values the owner holds before the loan (a closed formula of
// owner rank, frequency and element). Rank 0 is slow, so it lends its last matrix; every kept matrix is unchanged and every guest matrix
// equals the donor's. The real_blocks receive of lend_checked is covered here: without it the guest real blocks differ.
TEST_CASE("lr_w_lending_two_stores", "[math]")
{
  auto world = boost::mpi3::environment::get_world_instance();
  const long ranks = world.size();
  if (ranks < 2) return;
  const long nw = 6;
  auto complex_value = [](long q, long w, long e) { return ComplexType(w + 10 * e, q); };
  auto real_value = [](long q, long w, long e) { return 100.0 * q + 7.0 * w + e + 0.5; };
  auto dense_value = [](long q, long w) { return ComplexType(3.0 * q + w, -1.0 * w); };
  for (bool dense_donor : {false, true}) {
    auto W = make_distributed_array<nda::array<ComplexType,4>>(world, {1,ranks,1,1}, {nw,ranks,1,1}, {1,1,1,1});
    for (long w = 0; w < nw; ++w) W.local()(w, 0, 0, 0) = dense_value(world.rank(), w);
    methods::solvers::lr_w_irrep_cache cache;
    // irreps: lg_real of multiplicity 2, lg_complex of multiplicity 1, lg_real of multiplicity 2 (8 real and 1 complex block entries)
    auto& b = cache.bases.emplace_back();
    b.Np = 1;
    b.n_H = 2;
    b.irrep_dim = {1, 1, 1};
    b.irrep_mult = {2, 1, 2};
    b.irrep_kind = {methods::lg_real, methods::lg_complex, methods::lg_real};
    b.col_ptr = b.z_block_offset = {0, 1};
    b.row = b.col0 = {0};
    b.val = {1.};
    cache.sample = world.root() ? 60. : 1.;
    for (long w = 0; w < nw; ++w) {
      auto& leg = cache.rows.emplace_back().right;
      if (dense_donor && world.root()) continue;   // true: the donor holds dense matrices (basis == nullptr), lent whole
      leg.basis = &b;
      leg.allocate_blocks(b);
      REQUIRE(leg.blocks.size() == 1);
      REQUIRE(leg.real_blocks.size() == 8);
      leg.blocks[0] = complex_value(world.rank(), w, 0);
      for (long e = 0; e < 8; ++e) leg.real_blocks[e] = real_value(world.rank(), w, e);
    }
    cache.lend_checked(W, [&](long) -> auto const& { return b; }, false);
    long moved = cache.guest_loan.size();
    MPI_Allreduce(MPI_IN_PLACE, &moved, 1, MPI_LONG, MPI_SUM, world.get());
    CHECK(moved >= 1);   // the slow rank lends
    CHECK(cache.kept + long(cache.guest_loan.size()) == long(cache.rows.size()));
    for (long i = 0; i < cache.kept; ++i) {
      auto const& leg = cache.rows[i].right;
      if (dense_donor && world.root()) continue;
      CHECK(leg.blocks[0] == complex_value(world.rank(), i, 0));
      for (long e = 0; e < 8; ++e) CHECK(leg.real_blocks[e] == real_value(world.rank(), i, e));
    }
    for (long i = 0; i < long(cache.guest_loan.size()); ++i) {
      auto const& leg = cache.rows[cache.kept + i].right;
      long q = cache.loans[cache.guest_loan[i]].id / nw, w = cache.loans[cache.guest_loan[i]].id % nw;
      if (dense_donor && q == 0) {
        REQUIRE(leg.basis == nullptr);
        CHECK(leg.dense_W(0, 0) == dense_value(q, w));
        continue;
      }
      REQUIRE(leg.basis == &b);
      CHECK(leg.blocks[0] == complex_value(q, w, 0));
      for (long e = 0; e < 8; ++e) CHECK(leg.real_blocks[e] == real_value(q, w, e));
    }
  }
}

// lr_w_irrep_cache::lend_checked + solve_lent (guest ΔΠ rows sent to the guest rank and the results returned) against the products of the
// owners without lending: ΔW = M ΔΠ M of every (rank, frequency) row, M a dense 3x3 leg of the row or (projected) the scalar block of its leg.
// The slow ranks are forced (rank 0 at 60, rank 1 at 30, the others at 1) and the node map is varied (one node, two ranks per node, one rank
// per node), so lending happens inside a node and across nodes. A guest result that is dropped or returned to another row changes a row.
TEST_CASE("lr_w_lending_products", "[math]")
{
  auto world = boost::mpi3::environment::get_world_instance();
  const long ranks = world.size();
  if (ranks < 2) return;
  const long nw = 6, n = 3;
  auto dense = [&](long q, long w) {
    nda::array<ComplexType,2> M(n, n);
    for (long i = 0; i < n; ++i) for (long j = 0; j < n; ++j) M(i,j) = ComplexType(0.1*(q+1) + 0.01*i*w, 0.02*j - 0.03*w + 0.01*q*i);
    return M;
  };
  auto scalar = [](long q, long w) { return ComplexType(0.5 + 0.1*q, 0.2*w - 0.05*q); };
  auto dpi = [&](long q, long w) {
    nda::array<ComplexType,2> D(n, n);
    for (long i = 0; i < n; ++i) for (long j = 0; j < n; ++j) D(i,j) = ComplexType(q + 0.1*w + i, w - 0.2*j + 0.3*q*i);
    return D;
  };
  for (bool projected : {false, true})
    for (long ranks_per_node : {ranks, 2L, 1L}) {
      INFO("projected " << projected << ", ranks per node " << ranks_per_node);
      const long dim = projected ? 1 : n;
      auto W = make_distributed_array<nda::array<ComplexType,4>>(world, {1,ranks,1,1}, {nw,ranks,dim,dim}, {1,1,1,1});
      methods::solvers::lr_w_irrep_cache cache;
      auto& b = cache.bases.emplace_back();
      b.Np = 1; b.n_H = 2;
      b.irrep_dim = b.irrep_mult = {1};
      b.irrep_kind = {methods::lg_complex};
      b.col_ptr = b.z_block_offset = {0,1};
      b.row = b.col0 = {0};
      b.val = {1.};
      cache.sample = world.rank() == 0 ? 60. : world.rank() == 1 ? 30. : 1.;
      for (long w = 0; w < nw; ++w) {
        auto& leg = cache.rows.emplace_back().right;
        if (projected) { leg.basis = &b; leg.allocate_blocks(b); leg.blocks[0] = scalar(world.rank(), w); }
        else W.local()(w, 0, nda::ellipsis{}) = dense(world.rank(), w);
      }
      std::vector<long> node_of(ranks);
      for (long r = 0; r < ranks; ++r) node_of[r] = r / ranks_per_node;
      cache.lend_checked(W, [&](long) -> auto const& { return b; }, false, node_of);
      long guests = cache.guest_loan.size();
      MPI_Allreduce(MPI_IN_PLACE, &guests, 1, MPI_LONG, MPI_SUM, world.get());
      CHECK(guests >= 1);
      long across = 0;
      for (auto const& l : cache.loans) across += node_of[l.donor] != node_of[l.receiver];
      if (ranks_per_node == 1) CHECK(across == long(cache.loans.size()));
      nda::array<ComplexType,4> DP(nw, 1, n, n);
      nda::array<ComplexType,3> expected(nw, n, n);
      for (long w = 0; w < nw; ++w) {
        DP(w, 0, nda::ellipsis{}) = dpi(world.rank(), w);
        if (projected) expected(w, nda::ellipsis{}) = scalar(world.rank(), w) * scalar(world.rank(), w) * dpi(world.rank(), w);
        else { auto M = dense(world.rank(), w); expected(w, nda::ellipsis{}) = nda::matmul(nda::matmul(M, dpi(world.rank(), w)), M); }
      }
      auto product = [&](nda::array_view<ComplexType,2> X, auto const& leg_M, ComplexType c) {
        if (projected) X *= c * c;
        else {
          nda::array<ComplexType,2> T = nda::matmul(leg_M, X);
          X = nda::matmul(T, leg_M);
        }
      };
      nda::array<ComplexType,2> none(1,1);
      for (int call = 0; call < 2; ++call) {   // the second call starts from a result of the first, as in an iteration
        if (call == 1) for (long w = 0; w < nw; ++w) { DP(w, 0, nda::ellipsis{}) = dpi(world.rank(), w); }
        cache.solve_lent(world, DP.data(), world.rank() * nw, nullptr, n, n,
            [&](long iw) {
              auto X = DP(iw, 0, nda::ellipsis{});
              if (projected) product(X, none, cache.rows[iw].right.blocks[0]);
              else product(X, W.local()(iw, 0, nda::ellipsis{}), 0);
            },
            [&](long i, nda::array_view<ComplexType,2> X) {
              auto const& leg = cache.rows[cache.kept + i].right;
              if (projected) product(X, none, leg.blocks[0]);
              else product(X, leg.dense_W, 0);
            });
        for (long w = 0; w < nw; ++w) CHECK(nda::frobenius_norm(DP(w, 0, nda::ellipsis{}) - expected(w, nda::ellipsis{})) < 1e-12 * nda::frobenius_norm(expected(w, nda::ellipsis{})));
      }
    }
}

// lr_w_irrep_cache::lend_checked + solve_lent on random loads, row counts, q splits over several owners, node maps and node caps, with
// the ΔΠ rows in a window shared by all ranks (as on one host) and in each rank's own memory (as on several nodes), three calls each.
// Checks: (a) the own and guest products of all ranks together are exactly the nq*nw matrices; (b) every row equals M ΔΠ M of its own (q, ω) after
// each call, in the shared window and in own memory (a lost or misplaced guest result changes a row); a donor is never a receiver; (c) the legs
// received by a node stay within max_node_bytes (the capped trials use a cap of two matrices per node).
TEST_CASE("lr_w_lending_random", "[math]")
{
  using C = ComplexType;
  auto world = boost::mpi3::environment::get_world_instance();
  const long ranks = world.size(), me = world.rank();
  if (ranks < 2) return;
  std::mt19937 rng(1234);
  long total_loans = 0, capped_loans = 0;
  for (int trial = 0; trial < 40; ++trial) {
    const long n = trial % 4 == 3 ? 150 : 3, nw = 7;
    const long nq = std::max(1L, ranks / 2 + (long(rng()) & 1));
    // owners: the rows of a q in contiguous pieces, each piece on one rank
    std::vector<long> q_of(ranks), lo(ranks), num(ranks), own(nq, ranks / nq);
    for (long r = 0; r < ranks % nq; ++r) ++own[r];
    for (long q = 0, r = 0; q < nq; ++q)
      for (long i = 0; i < own[q]; ++i, ++r) {
        auto [a, b] = itertools::chunk_range(0L, nw, own[q], i);
        q_of[r] = q; lo[r] = a; num[r] = b - a;
      }
    using matrices = methods::solvers::lr_w_irrep_cache::matrices;
    matrices W(std::addressof(world), {ranks,1,1,1}, {nw,nq,n,n}, {num[me],1,n,n}, {lo[me],q_of[me],0,0}, {1,1,n,n});
    auto gen = [&](long q, long w, long k) {
      std::mt19937 g(1000*k + 100*q + w + 7919*trial); std::normal_distribution<double> d;
      nda::array<C,2> M(n,n); for (auto& x : M) x = C(d(g), d(g)); return M; };
    methods::solvers::lr_w_irrep_cache cache;
    for (long w = 0; w < num[me]; ++w) { cache.rows.emplace_back(); W.local()(w,0,nda::ellipsis{}) = gen(q_of[me], lo[me]+w, 0); }
    // every rank draws the same loads and node map (same seed)
    std::vector<long> node(ranks);
    std::vector<double> samples(ranks);
    for (long r = 0; r < ranks; ++r) samples[r] = trial % 5 == 0 ? 1.0 : 0.1 + 10.0*(rng()%1000)/1000.;
    if (trial % 5 == 0) samples[rng() % ranks] = 50;
    for (long r = 0; r < ranks; ++r) node[r] = 10 * long(rng() % 3);
    cache.sample = samples[me];
    const bool capped = trial % 3 == 1;
    if (capped) cache.max_node_bytes = 2*n*n*16;
    const bool shared = trial % 2 == 1 && trial % 4 != 3;   // the large matrices stay in each rank's own memory
    if (shared) for (auto& x : node) x = 0;
    decltype(cache.bases)::value_type local_basis;   // the legs are dense: the basis lookup is not called
    cache.lend_checked(W, [&](long) -> auto const& { return local_basis; }, shared, node);
    std::map<long,long> received; std::vector<int> role(ranks, 0);
    for (auto const& l : cache.loans) {
      ++received[node[l.receiver]];
      CHECK((role[l.donor] & 2) == 0); CHECK((role[l.receiver] & 1) == 0);
      role[l.donor] |= 1; role[l.receiver] |= 2;
    }
    total_loans += cache.loans.size();
    if (capped) capped_loans += cache.loans.size();
    for (auto [nd, c] : received) CHECK(c * n*n*16 <= cache.max_node_bytes);
    // storage of the ΔΠ rows: one array for all ranks in a shared window, or the rank's own rows
    MPI_Win win; C* base = nullptr; C* plane = nullptr;
    MPI_Win_allocate_shared(me == 0 ? nq*nw*n*n*16 : 0, 1, MPI_INFO_NULL, world.get(), &base, &win);
    MPI_Aint size; int unit; MPI_Win_shared_query(win, 0, &size, &unit, &plane);
    nda::array<C,3> mine(num[me], n, n);
    const long id0 = q_of[me]*nw + lo[me];
    C* DP = shared ? plane + id0*n*n : mine.data();
    nda::array_view<C,3> D({num[me],n,n}, DP);
    nda::array<C,2> T(n,n);
    for (int call = 0; call < 3; ++call) {
      for (long w = 0; w < num[me]; ++w) D(w, nda::ellipsis{}) = gen(q_of[me], lo[me]+w, 1+call);
      MPI_Barrier(world.get());
      long solved[1] = {0};
      cache.solve_lent(world, DP, id0, shared ? plane : nullptr, n, n,
        [&](long iw) { ++solved[0]; auto X = D(iw, nda::ellipsis{}); nda::blas::gemm(C(1), W.local()(iw,0,nda::ellipsis{}), X, C(0), T); nda::blas::gemm(C(1), T, W.local()(iw,0,nda::ellipsis{}), C(0), X); },
        [&](long i, nda::array_view<C,2> X) { ++solved[0]; auto& L = cache.rows[cache.kept+i].right.dense_W; nda::blas::gemm(C(1), L, X, C(0), T); nda::blas::gemm(C(1), T, L, C(0), X); });
      MPI_Barrier(world.get());
      MPI_Allreduce(MPI_IN_PLACE, solved, 1, MPI_LONG, MPI_SUM, world.get());
      CHECK(solved[0] == nq*nw);
      for (long w = 0; w < num[me]; ++w) {
        auto M = gen(q_of[me], lo[me]+w, 0), X = gen(q_of[me], lo[me]+w, 1+call);
        nda::blas::gemm(C(1), M, X, C(0), T); nda::blas::gemm(C(1), T, M, C(0), X);
        CHECK(nda::frobenius_norm(D(w, nda::ellipsis{}) - X) < 1e-12*nda::frobenius_norm(X));
      }
    }
    MPI_Win_free(&win);
  }
  CHECK(total_loans > 0);
  CHECK(capped_loans > 0);
}

// lr_w_irrep_cache::lend_checked: the first loan of the heaviest rank 0 goes to the lightest rank of its own node (rank 1) if the lightest
// rank of the other nodes is lighter by less than internode_margin (0.3 s), and to that rank (2) if it is lighter by more.
TEST_CASE("lr_w_lending_margin", "[math]")
{
  auto world = boost::mpi3::environment::get_world_instance();
  const long ranks = world.size();
  if (ranks < 4) return;
  for (double gap : {0.2, 0.5}) {
    INFO("load gap " << gap);
    auto W = make_distributed_array<nda::array<ComplexType,4>>(world, {1,ranks,1,1}, {6,ranks,1,1}, {1,1,1,1});
    methods::solvers::lr_w_irrep_cache cache;
    for (long w = 0; w < 6; ++w) cache.rows.emplace_back();
    std::vector<long> node(ranks);
    for (long r = 0; r < ranks; ++r) node[r] = r / 2;
    const long me = world.rank();
    // rank 0: 6 s; rank 1 (node 0): 0.6 s; the lightest rank of the other nodes (rank 2): 0.6 - gap; all others 0.7 s
    cache.sample = me == 0 ? 6.0 : me == 1 ? 0.6 : me == 2 ? 0.6 - gap : 0.7;
    decltype(cache.bases)::value_type local_basis;   // the legs are dense: the basis lookup is not called
    cache.lend_checked(W, [&](long) -> auto const& { return local_basis; }, true, node);
    REQUIRE(!cache.loans.empty());
    CHECK(cache.loans[0].donor == 0);
    CHECK(cache.loans[0].receiver == (gap < cache.internode_margin ? 1 : 2));
  }
}

// lr_w_irrep_cache::lend_checked with two slow donors (ranks 0 and 1, projected legs) of which only rank 1 has a basis that differs from its receivers' (the lookup
// returns another column gauge for its q): rank 1 keeps all its matrices, rank 0 still lends, and the products of solve_lent are right on every rank (c^2 ΔΠ for
// the scalar block c of the row's leg, after the loans were erased).
TEST_CASE("lr_w_lending_partial_drop", "[math]")
{
  using C = ComplexType;
  auto world = boost::mpi3::environment::get_world_instance();
  const long ranks = world.size(), me = world.rank();
  if (ranks < 4) return;
  const long nw = 6;
  auto W = make_distributed_array<nda::array<C,4>>(world, {1,ranks,1,1}, {nw,ranks,1,1}, {1,1,1,1});
  methods::solvers::lr_w_irrep_cache cache;
  auto make_basis = [](double sign) {
    decltype(cache.bases)::value_type b;
    b.Np = 1; b.n_H = 2;
    b.irrep_dim = b.irrep_mult = {1};
    b.irrep_kind = {methods::lg_complex};
    b.col_ptr = b.z_block_offset = {0,1};
    b.row = b.col0 = {0};
    b.val = {sign};
    return b;
  };
  auto good = make_basis(1.), bad = make_basis(-1.);
  auto scalar = [](long q, long w) { return C(0.5 + 0.1*q, 0.2*w - 0.05*q); };
  for (long w = 0; w < nw; ++w) {
    auto& leg = cache.rows.emplace_back().right;
    leg.basis = &good;
    leg.allocate_blocks(good);
    leg.blocks[0] = scalar(me, w);
  }
  cache.sample = me == 0 ? 60. : me == 1 ? 50. : 1.;
  std::vector<long> node(ranks, 0);
  // the receiver of a matrix of q = 1 (rank 1) finds another basis
  cache.lend_checked(W, [&](long q) -> auto const& { return q == 1 ? bad : good; }, false, node);
  CHECK(!cache.loans.empty());
  for (auto const& l : cache.loans) CHECK(l.donor == 0);
  if (me == 1) CHECK(cache.kept == nw);
  nda::array<C,3> D(nw, 1, 1);
  for (long w = 0; w < nw; ++w) D(w, 0, 0) = C(me + 1, w);
  cache.solve_lent(world, D.data(), me*nw, nullptr, 1, 1,
      [&](long iw) { D(iw, 0, 0) *= cache.rows[iw].right.blocks[0] * cache.rows[iw].right.blocks[0]; },
      [&](long i, nda::array_view<C,2> X) { auto c = cache.rows[cache.kept + i].right.blocks[0]; X(0, 0) *= c * c; });
  for (long w = 0; w < nw; ++w) CHECK(std::abs(D(w, 0, 0) - C(me + 1, w) * scalar(me, w) * scalar(me, w)) < 1e-12);
}

// lr_w_irrep_cache::lend_checked + solve_lent with two legs (Q != 0) against ΔW = M(q+Q) ΔΠ M(q) of the owner without lending, for all
// four combinations of dense and projected legs (a projected leg is the scalar block of its basis, a dense leg a 3x3 matrix). The two
// legs of a matrix have different values, so a guest with a missing or swapped leg changes its row. Ranks 0 and 1 are slow and lend.
TEST_CASE("lr_w_lending_two_legs", "[math]")
{
  using C = ComplexType;
  auto world = boost::mpi3::environment::get_world_instance();
  const long ranks = world.size(), me = world.rank();
  if (ranks < 2) return;
  const long nw = 6, n = 3;
  // s = 0: the leg at q; s = 1: the leg at q+Q
  auto dense = [&](long s, long q, long w) {
    nda::array<C,2> M(n, n);
    for (long i = 0; i < n; ++i) for (long j = 0; j < n; ++j) M(i,j) = C(0.1*(q+1) + 0.01*i*w + 0.5*s, 0.02*j - 0.03*w + 0.01*q*i);
    return M;
  };
  auto scalar = [](long s, long q, long w) { return C(0.5 + 0.1*q + 0.7*s, 0.2*w - 0.05*q); };
  for (bool right_projected : {false, true})
    for (bool left_projected : {false, true}) {
      INFO("right projected " << right_projected << ", left projected " << left_projected);
      const std::array<bool,2> projected = {right_projected, left_projected};
      auto W = make_distributed_array<nda::array<C,4>>(world, {1,ranks,1,1}, {nw,ranks,n,n}, {1,1,1,1});
      auto W_left = make_distributed_array<nda::array<C,4>>(world, {1,ranks,1,1}, {nw,ranks,n,n}, {1,1,1,1});
      methods::solvers::lr_w_irrep_cache cache;
      decltype(cache.bases)::value_type b;
      b.Np = 1; b.n_H = 2;
      b.irrep_dim = b.irrep_mult = {1};
      b.irrep_kind = {methods::lg_complex};
      b.col_ptr = b.z_block_offset = {0,1};
      b.row = b.col0 = {0};
      b.val = {1.};
      cache.left_q.resize(ranks);
      for (long q = 0; q < ranks; ++q) cache.left_q[q] = (q + 1) % ranks;
      cache.sample = me == 0 ? 60. : me == 1 ? 30. : 1.;
      for (long w = 0; w < nw; ++w) {
        auto& row = cache.rows.emplace_back();
        for (long s = 0; s < 2; ++s) {
          auto& leg = s == 0 ? row.right : row.left;
          if (projected[s]) { leg.basis = &b; leg.allocate_blocks(b); leg.blocks[0] = scalar(s, me, w); }
          else (s == 0 ? W : W_left).local()(w, 0, nda::ellipsis{}) = dense(s, me, w);
        }
      }
      cache.lend_checked(W, [&](long) -> auto const& { return b; }, false, std::vector<long>(ranks, 0), {}, &W_left);
      long guests = cache.guest_loan.size();
      MPI_Allreduce(MPI_IN_PLACE, &guests, 1, MPI_LONG, MPI_SUM, world.get());
      CHECK(guests >= 1);
      nda::array<C,3> D(nw, n, n), expected(nw, n, n);
      for (long w = 0; w < nw; ++w) {
        for (long i = 0; i < n; ++i) for (long j = 0; j < n; ++j) D(w, i, j) = C(me + 0.1*w + i, w - 0.2*j + 0.3*me*i);
        nda::array<C,2> X(D(w, nda::ellipsis{}));
        if (projected[1]) X *= scalar(1, me, w); else X = nda::make_regular(nda::matmul(dense(1, me, w), X));
        if (projected[0]) X *= scalar(0, me, w); else X = nda::make_regular(nda::matmul(X, dense(0, me, w)));
        expected(w, nda::ellipsis{}) = X;
      }
      auto product = [&](auto const& row, auto const& Ml, nda::array_view<C,2> X, auto const& Mr) {
        if (row.left.basis) X *= row.left.blocks[0]; else X = nda::make_regular(nda::matmul(Ml, X));
        if (row.right.basis) X *= row.right.blocks[0]; else X = nda::make_regular(nda::matmul(X, Mr));
      };
      cache.solve_lent(world, D.data(), me * nw, nullptr, n, n,
          [&](long iw) { product(cache.rows[iw], W_left.local()(iw, 0, nda::ellipsis{}), D(iw, nda::ellipsis{}), W.local()(iw, 0, nda::ellipsis{})); },
          [&](long i, nda::array_view<C,2> X) {
            auto const& row = cache.rows[cache.kept + i];
            REQUIRE((row.right.basis != nullptr) == projected[0]);
            REQUIRE((row.left.basis != nullptr) == projected[1]);
            product(row, row.left.dense_W, X, row.right.dense_W);
          });
      for (long w = 0; w < nw; ++w)
        CHECK(nda::frobenius_norm(D(w, nda::ellipsis{}) - expected(w, nda::ellipsis{})) < 1e-12 * nda::frobenius_norm(expected(w, nda::ellipsis{})));
    }
}
} // bdft_tests
