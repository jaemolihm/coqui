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


#ifndef UTILITIES_KPOINT_UTILS_HPP
#define UTILITIES_KPOINT_UTILS_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <type_traits>
#include <vector>
#include <cstdlib>
#include <string_view>
#include "IO/app_loggers.h"
#include "utilities/check.hpp"
#include "utilities/concepts.hpp"
#include "nda/nda.hpp"
#include "numerics/shared_array/detail/concepts.hpp"
#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"
#include "mpi3/operation.hpp"
#include "numerics/device_kernels/kernels.h"
#include "utilities/details/kpoint_impl.hpp"

namespace mpi3 = boost::mpi3;

namespace utils
{

/*
 * A collection of useful routines to manipulate kpoint grids
 */

/// Debug switch: force the dense-gemm k<->R path (instead of the blocked FFT)
/// in the scGW and LR solvers when COQUI_DEBUG_GEMM_FT is set to a non-zero value.
inline bool debug_gemm_ft() {
  static const bool flag = [] {
    const char* env = std::getenv("COQUI_DEBUG_GEMM_FT");
    return env != nullptr && std::string_view(env) != "0";
  }();
  return flag;
}

/// Squared L2 norm of the crystal-coordinate vector (x0, x1, x2) after wrapping
/// each component to [-0.5, 0.5), i.e. its squared distance to the nearest
/// reciprocal lattice vector.
inline double wrapped_norm2(double x0, double x1, double x2) {
  auto wrap = [](double d) {
    d = std::abs(d);
    d -= std::floor(d);
    return d - std::round(d);
  };
  double d0 = wrap(x0), d1 = wrap(x1), d2 = wrap(x2);
  return d0 * d0 + d1 * d1 + d2 * d2;
}

/**
 * @brief Index of the k-point equal to (k0, k1, k2) modulo a reciprocal lattice vector
 *
 * @param kpts_crys   - [INPUT] k-points in crystal coordinates (nkpts, 3)
 * @param k0, k1, k2  - [INPUT] target k-point in crystal coordinates
 * @param threshold   - [INPUT] tolerance on the wrapped distance
 * @return index of the first match, or -1 if there is none
 */
inline long find_kpoint(nda::ArrayOfRank<2> auto const& kpts_crys,
                        double k0, double k1, double k2, double threshold = 1e-6) {
  for (long ik = 0; ik < kpts_crys.shape(0); ++ik)
    if (wrapped_norm2(kpts_crys(ik, 0) - k0, kpts_crys(ik, 1) - k1,
                      kpts_crys(ik, 2) - k2) < threshold * threshold)
      return ik;
  return -1;
}

/**
 * Half shift s of a k mesh, k = (n + s/2) / N in crystal coordinates, read off one of its points: s_a = 1 if 2 k_a N_a is
 * an odd integer (1e-6), else 0. A point off both the Gamma-centred and the half-shifted mesh gives 0.
 * Called by bz_symm to build the k mesh of a symmetry-reduced list and by fft_kR_t and make_pair_orbit_maps.
 */
inline std::array<long,3> half_shift(nda::ArrayOfRank<1> auto const& x_crys, nda::ArrayOfRank<1> auto const& kp_grid)
{
  std::array<long,3> s{0,0,0};
  for(int a=0; a<3; ++a) {
    double y = 2.0 * x_crys(a) * double(kp_grid(a));
    long n = std::llround(y);
    if(std::abs(y - double(n)) < 1e-6) s[a] = std::abs(n % 2);
  }
  return s;
}

/**
 * Whether every operation maps the k mesh x = (n + s/2) / N (crystal coordinates) onto itself, x -> R^T x, i.e.
 * y_a N_a - s_a/2 is an integer for y = R^T x and every integer n (1e-6). A mesh with less symmetry than the crystal is
 * not closed under all its operations. Called by bz_symm and parent_symmetry_ops, one operation at a time, to drop those
 * that are not.
 */
inline bool symmetries_keep_mesh(auto const& symm_list, nda::ArrayOfRank<1> auto const& kp_grid, std::array<long,3> const& s)
{
  for(auto const& op : symm_list)
    for(int a=0; a<3; ++a) {
      double y0 = -0.5 * double(s[a]);   // y_a N_a - s_a/2 at n = 0
      for(int b=0; b<3; ++b) {
        double c = double(kp_grid(a)) * op.R(b,a) / double(kp_grid(b));   // change of y_a N_a with n_b
        if(std::abs(c - std::round(c)) > 1e-6) return false;
        y0 += 0.5 * c * double(s[b]);
      }
      if(std::abs(y0 - std::round(y0)) > 1e-6) return false;
    }
  return true;
}

/*
 * Flat index of grid point i (mod N) on an N0 x N1 x N2 grid: (i0*N1 + i1)*N2 + i2, each i_d wrapped to [0, N_d).
 */
inline long grid_flat_index(std::array<long,3> const& i, std::array<long,3> const& N)
{
  auto wrap = [](long a, long n) { return ((a % n) + n) % n; };
  return (wrap(i[0],N[0])*N[1] + wrap(i[1],N[1]))*N[2] + wrap(i[2],N[2]);
}

/**
 * Time-reversal pairing of the q points of a static TR-even perturbation Q: ΔW_Q(q') = ΔW_Q(q)^T for
 * q' = -(q+Q), so one of each pair {q, q'} carries all the information.
 *
 * partner[iq] = index of -(q_iq + Q) in the mesh; reps = the iq with iq <= partner[iq] (a fixed point
 * partner[iq] == iq is its own representative), in increasing order; rep_index[iq] = position in reps of the
 * representative of the pair of iq; partners = the iq that are not representatives, in increasing order.
 */
struct tr_pair_map_t {
  nda::array<long, 1> partner;
  std::vector<long> reps;
  nda::array<long, 1> rep_index;
  std::vector<long> partners;
};

/**
 * @brief Build the time-reversal pairing q -> -(q+Q) of a full k mesh (see tr_pair_map_t)
 *
 * Called by lr_scr_coulomb_t::build_W_full_operands when ΔW is evaluated on the representatives only, and by
 * lr_gw::_init_tr_sewing (with Q and with Q = 0) for the ΔΣ pair reduction.
 *
 * @param kpts_crys   - [INPUT] k-points (= q-points) in crystal coordinates (nkpts, 3)
 * @param q_vec       - [INPUT] perturbation wavevector Q in crystal coordinates (3,)
 */
inline tr_pair_map_t make_tr_pair_map(nda::ArrayOfRank<2> auto const& kpts_crys,
                                      nda::ArrayOfRank<1> auto const& q_vec) {
  long nkpts = kpts_crys.shape(0);
  utils::check(kpts_crys.shape(1) == 3 and q_vec.shape(0) == 3, "make_tr_pair_map: wrong shapes");
  tr_pair_map_t pairs{nda::array<long, 1>(nkpts), {}, nda::array<long, 1>(nkpts), {}};
  for (long iq = 0; iq < nkpts; ++iq) {
    pairs.partner(iq) = find_kpoint(kpts_crys, -kpts_crys(iq, 0) - q_vec(0), -kpts_crys(iq, 1) - q_vec(1),
                                    -kpts_crys(iq, 2) - q_vec(2), 1e-6);
    utils::check(pairs.partner(iq) >= 0, "make_tr_pair_map: could not find -(q+Q) for iq={}", iq);
  }
  for (long iq = 0; iq < nkpts; ++iq) {
    utils::check(pairs.partner(pairs.partner(iq)) == iq, "make_tr_pair_map: q -> -(q+Q) is not an involution at iq={}", iq);
    // 1. representative: the smaller index of the pair
    if (iq <= pairs.partner(iq)) pairs.reps.push_back(iq);
    else pairs.partners.push_back(iq);
  }
  for (long r = 0; r < long(pairs.reps.size()); ++r) pairs.rep_index(pairs.reps[r]) = r;
  for (long iq : pairs.partners) pairs.rep_index(iq) = pairs.rep_index(pairs.partner(iq));
  return pairs;
}

namespace detail {
/*
 * Index a list of points (crystal coordinates) as the complete Gamma-centred N0 x N1 x N2 grid:
 *   pts[p] = idx[p] / N (mod 1), per coordinate to within 1e-8, every grid point exactly once, 0 < N_d <= 1000.
 * On success, flat[grid_flat_index(i, N)] = p is the point at grid index i. Returns false for anything else
 * (shifted or incomplete grids, duplicates, points not on this grid), in which case the outputs are unspecified.
 */
template<nda::ArrayOfRank<2> DMat>
bool index_gamma_grid(std::array<long,3> const& N, DMat const& pts, nda::array<long,2>& idx, std::vector<long>& flat)
{
  utils::check(pts.shape()[1] == 3, "index_gamma_grid: Shape mismatch");
  long np = pts.shape()[0];
  for(int d=0; d<3; d++)
    if(N[d] <= 0 or N[d] > 1000) return false;
  if(np <= 0 or N[0]*N[1]*N[2] != np) return false;
  idx = nda::array<long,2>(np, 3);
  for(int d=0; d<3; d++) {
    for(long p=0; p<np; p++) {
      double y = pts(p,d) * double(N[d]);
      double i = std::round(y);
      if(std::abs(y - i) > 1e-8 * double(N[d])) return false;
      idx(p,d) = long(i);
    }
  }
  flat.assign(np, -1);
  for(long p=0; p<np; p++) {
    long f = grid_flat_index({idx(p,0), idx(p,1), idx(p,2)}, N);
    if(flat[f] != -1) return false;
    flat[f] = p;
  }
  return true;
}
} // detail

/*
 * Given a regular, "complete" grid of kpts and Qpts, calculates:
 *   - qk_to_k2[a,b] = c: where Qpts[a] = kpts[b] - kpts[c] - G,
 *   			  for some G in reciprocal cell
 *   - qminus[a] = b, where Qpts[a] = G - Qpts[b], for some G in reciprocal cell.
 * Brute-force search over all (a, b, c): O(nk^3). The reference for calculate_Qpt_maps_regular_grid.
 */
template<nda::ArrayOfRank<2> DMat, nda::MemoryArrayOfRank<2> IMat, nda::MemoryArrayOfRank<1> IVec>
void calculate_Qpt_maps_bruteforce(utils::Communicator auto& comm, DMat const& kpts, DMat const& Qpts,
                                   IMat& qk_to_k2, IVec& qminus)
{
  int nk = kpts.shape()[0];
  app_log(3,"Initializing Qpt maps");
  qk_to_k2() = -1;
  for(int ik_ka=comm.rank(); ik_ka<nk*nk; ik_ka+=comm.size()) {
    int ik = ik_ka / nk;
    int ka = ik_ka % nk;
    for(int kb=0; kb<nk; kb++) { 
      double d0 = std::abs(kpts(ka, 0) - kpts(kb, 0) - Qpts(ik, 0));
      double d1 = std::abs(kpts(ka, 1) - kpts(kb, 1) - Qpts(ik, 1));
      double d2 = std::abs(kpts(ka, 2) - kpts(kb, 2) - Qpts(ik, 2));
      // shift to [0,1) and measure distance with nearest integer
      d0 -= std::floor(d0);
      d1 -= std::floor(d1);
      d2 -= std::floor(d2);
      // measure distance to nearest integer in case d0 = 1.0 - small
      d0 -= std::round(d0); 
      d1 -= std::round(d1); 
      d2 -= std::round(d2);
      if( d0*d0 + d1*d1 + d2*d2 < 1.0e-8 ) {
        utils::check(qk_to_k2(ik,ka) == -1, "Problems defining k2 = q-k1 mapping.");
        qk_to_k2(ik,ka) = kb;
        goto found_qk; 
      }
    } // kb
found_qk:
    utils::check(qk_to_k2(ik,ka) >= 0, "Could not solve: k2 = q-k1.");
  } // ik_ka
  comm.all_reduce_in_place_n(qk_to_k2.data(), nk*nk, mpi3::max<>{}); 

  qminus() = -1;
  for(int ik=comm.rank(); ik<nk; ik+=comm.size()) {
    for(int ka=0; ka<nk; ka++) { 
      double d0 = std::abs(Qpts(ik, 0) + Qpts(ka, 0));
      double d1 = std::abs(Qpts(ik, 1) + Qpts(ka, 1));
      double d2 = std::abs(Qpts(ik, 2) + Qpts(ka, 2));
      // shift to [0,1) and measure distance with nearest integer
      d0 -= std::floor(d0);
      d1 -= std::floor(d1);
      d2 -= std::floor(d2);
      // measure distance to nearest integer in case d0 = 1.0 - small
      d0 -= std::round(d0);
      d1 -= std::round(d1);
      d2 -= std::round(d2);
      if( d0*d0 + d1*d1 + d2*d2 < 1.0e-8 ) {
        utils::check(qminus(ik) == -1, "Problems defining Q = G - (-Q) mapping.");
        qminus(ik) = ka;
      }
    } // ka
    utils::check(qminus(ik) >= 0, "Could not find -q.");
  } // ik
  comm.all_reduce_in_place_n(qminus.data(), nk, mpi3::max<>{}); 
}

/*
 * The same tables as calculate_Qpt_maps_bruteforce by integer arithmetic, O(nk^2): when kpts and Qpts are both
 * the complete Gamma-centred grid of dimensions grid (detail::index_gamma_grid), with grid indices i(k),
 * c = qk_to_k2[a,b] is the point at i(kpts[b]) - i(Qpts[a]) (mod N) and qminus[a] the Q point at -i(Qpts[a]).
 * The 1e-8 grid tolerance and N <= 1000 make that point the only one within the brute-force match tolerance
 * (|d|^2 < 1e-8; any other point is at least 1/N away), so the tables are the same. Returns false, without
 * touching the outputs, when the points are not that grid.
 */
template<nda::ArrayOfRank<1> GVec, nda::ArrayOfRank<2> DMat, nda::MemoryArrayOfRank<2> IMat, nda::MemoryArrayOfRank<1> IVec>
bool calculate_Qpt_maps_regular_grid(GVec const& grid, DMat const& kpts, DMat const& Qpts, IMat& qk_to_k2, IVec& qminus)
{
  utils::check(grid.shape()[0] == 3, "calculate_Qpt_maps_regular_grid: Shape mismatch");
  std::array<long,3> N = {long(grid(0)), long(grid(1)), long(grid(2))};
  nda::array<long,2> ik, iq;
  std::vector<long> kflat, qflat;
  if(not detail::index_gamma_grid(N, kpts, ik, kflat)) return false;
  if(not detail::index_gamma_grid(N, Qpts, iq, qflat)) return false;
  long nk = kpts.shape()[0];
  for(long a=0; a<nk; a++) {
    for(long b=0; b<nk; b++)
      qk_to_k2(a,b) = kflat[grid_flat_index({ik(b,0)-iq(a,0), ik(b,1)-iq(a,1), ik(b,2)-iq(a,2)}, N)];
    qminus(a) = qflat[grid_flat_index({-iq(a,0), -iq(a,1), -iq(a,2)}, N)];
  }
  return true;
}

/*
 * Given a regular, "complete" grid of kpts, Qpts  and a set of reciprocal vectors, calculates:
 *   - qk_to_k2[a,b] = c: where Qpts[a] = kpts[b] - kpts[c] - G,
 *   			  for some G in reciprocal cell    
 *   - qminus[a] = b, where Qpts[a] = G - Qpts[b], for some G in reciprocal cell.
 * grid: the grid dimensions. When kpts and Qpts are both the complete Gamma-centred grid of these dimensions, the
 * O(nk^2) integer path is taken, otherwise the brute-force search; both give the same tables.
 */  
template<nda::ArrayOfRank<2> SDMat, nda::ArrayOfRank<1> GVec, nda::ArrayOfRank<2> DMat, nda::MemoryArrayOfRank<2> IMat, nda::MemoryArrayOfRank<1> IVec>
void calculate_Qpt_maps(utils::Communicator auto& comm, SDMat const& bg, GVec const& grid, DMat const& kpts, DMat const& Qpts,
                        IMat& qk_to_k2, IVec& qminus)
{
  int nk = kpts.shape()[0];
  utils::check(bg.shape()[0] == 3 and bg.shape()[1] == 3, "Shape mismatch");
  utils::check(grid.shape()[0] == 3, "Shape mismatch");
  utils::check(kpts.shape()[1] == 3, "Shape mismatch");
  utils::check(Qpts.shape()[0] == nk and Qpts.shape()[1] == 3, "Shape mismatch");
  utils::check(qk_to_k2.shape()[0] == nk and qk_to_k2.shape()[1] == nk, "Shape mismatch");
  utils::check(qminus.shape()[0] == nk, "Shape mismatch"); 

  if(calculate_Qpt_maps_regular_grid(grid, kpts, Qpts, qk_to_k2, qminus)) {
    // complete Gamma-centred grid: integer arithmetic
    app_log(3,"Initializing Qpt maps (regular grid)");
  } else {
    // anything else: brute-force search
    calculate_Qpt_maps_bruteforce(comm, kpts, Qpts, qk_to_k2, qminus);
  }
}

/*
 * Given a list of Qpts, kpts and the qk_to_k2 mapping generated by calculate_Qpt_maps, 
 * this routine calculates the list of all G vectors found in Qpts[a] + G = kpts[b] - kpts[c],
 * and generates a map from G[n] to the list of corresponding {q,k}. 
 *   - G[n] = {Gx,Gy,Gz} : list of G vectors 
 *   - Gn_to_qk[n][i] = {q,k}, where Qpts[q] + G[n] = kpts[k] - kpts[qk_to_k2[k]] 
 */
template<nda::ArrayOfRank<2> DMat, nda::ArrayOfRank<2> IMat>
std::tuple<nda::array<double,2>, std::vector<std::vector<int>>> 
calculate_Gn_map(DMat const& kpts, DMat const& Qpts, IMat const& qk_to_k2) 
{
  int nk = kpts.shape()[0];
  int nq = Qpts.shape()[0];
  utils::check(kpts.shape()[1] == 3, "Shape mismatch");
  utils::check(Qpts.shape()[0] == nk and Qpts.shape()[1] == 3, "Shape mismatch");
  utils::check(qk_to_k2.shape()[0] == nk and qk_to_k2.shape()[1] == nk, "Shape mismatch");
  std::vector<std::tuple<double,double,double>> Gijk;
  std::vector<std::vector<int>> qk;

  std::tuple<double,double,double> dk;
  for(int iq=0; iq<nq; iq++) {
    for(int ka=0; ka<nk; ka++) {
      int kb = qk_to_k2(iq,ka);
      dk = std::make_tuple(kpts(ka,0)-kpts(kb,0)-Qpts(iq,0),
			   kpts(ka,1)-kpts(kb,1)-Qpts(iq,1), 
			   kpts(ka,2)-kpts(kb,2)-Qpts(iq,2)); 
      auto it = std::find_if(std::begin(Gijk), std::end(Gijk),
                             [&](auto const& tp) {
        double a = std::get<0>(tp)-std::get<0>(dk);
        double b = std::get<1>(tp)-std::get<1>(dk);
        double c = std::get<2>(tp)-std::get<2>(dk);
	return ( (a*a + b*b + c*c) < 1.0e-8 );
				}); 
      if( it != std::end(Gijk)) {
        int n = std::distance(std::begin(Gijk),it);
        utils::check(qk.size()>=n,"calculate_Gn_map: Error #1");
        qk[n].emplace_back(iq);
        qk[n].emplace_back(ka);
      } else {
        Gijk.emplace_back(dk);
        qk.emplace_back();
        qk.back().emplace_back(iq);
        qk.back().emplace_back(ka);
      }
    } // ka
  } // iq 

  // now construct Gn
  int n = Gijk.size();
  nda::array<double,2> Gn(n,3);
  long cnt(0);
  for( int a=0; a<n; a++ ) {
    cnt += qk[a].size();
    Gn(a,0) = std::get<0>(Gijk[a]); 
    Gn(a,1) = std::get<1>(Gijk[a]); 
    Gn(a,2) = std::get<2>(Gijk[a]); 
  }
 
  utils::check( cnt%2==0, "calculate_Gn_map: qk size mismatch");
  utils::check( cnt/2==nq*nk, "calculate_Gn_map: qk size mismatch");
  return std::make_tuple(Gn,qk);
}

/*
 * Given a list of Qpts, kpts and the qk_to_k2 mapping generated by calculate_Qpt_maps, 
 * this routine calculates the list of all G vectors found in Qpts[a] + G = kpts[b] - kpts[c],
 * and generates a map from qk to n. 
 *   - G[n] = {Gx,Gy,Gz} : list of G vectors 
 *   - Gn_to_qk[n][i] = {q,k}, where Qpts[q] + G[n] = kpts[k] - kpts[qk_to_k2[k]] 
 */
template<nda::ArrayOfRank<2> DMat, nda::ArrayOfRank<2> IMat>
std::tuple<nda::array<double,2>, nda::array<int,2>> 
calculate_Gn_map_v2(DMat const& kpts, DMat const& Qpts, IMat const& qk_to_k2) 
{
  int nk = kpts.shape()[0];
  int nq = Qpts.shape()[0];
  utils::check(kpts.shape()[1] == 3, "Shape mismatch");
  utils::check(Qpts.shape()[0] == nk and Qpts.shape()[1] == 3, "Shape mismatch");
  utils::check(qk_to_k2.shape()[0] == nk and qk_to_k2.shape()[1] == nk, "Shape mismatch");
  std::vector<std::tuple<double,double,double>> Gijk;
  nda::array<int,2> qk(nq,nk);

  std::tuple<double,double,double> dk;
  for(int iq=0; iq<nq; iq++) {
    for(int ka=0; ka<nk; ka++) {
      int kb = qk_to_k2(iq,ka);
      dk = std::make_tuple(kpts(ka,0)-kpts(kb,0)-Qpts(iq,0),
			   kpts(ka,1)-kpts(kb,1)-Qpts(iq,1), 
			   kpts(ka,2)-kpts(kb,2)-Qpts(iq,2)); 
      auto it = std::find_if(std::begin(Gijk), std::end(Gijk),
                             [&](auto const& tp) {
        double a = std::get<0>(tp)-std::get<0>(dk);
        double b = std::get<1>(tp)-std::get<1>(dk);
        double c = std::get<2>(tp)-std::get<2>(dk);
	return ( (a*a + b*b + c*c) < 1.0e-8 );
				}); 
      if( it != std::end(Gijk)) {
        int n = std::distance(std::begin(Gijk),it);
        qk(iq,ka) = n;
      } else {
        qk(iq,ka) = Gijk.size();
        Gijk.emplace_back(dk);
      }
    } // ka
  } // iq 

  // now construct Gn
  int n = Gijk.size();
  nda::array<double,2> Gn(n,3);
  for( int a=0; a<n; a++ ) {
    Gn(a,0) = std::get<0>(Gijk[a]); 
    Gn(a,1) = std::get<1>(Gijk[a]); 
    Gn(a,2) = std::get<2>(Gijk[a]); 
  }
 
  return std::make_tuple(std::move(Gn),std::move(qk));
}

/**
 * @param [input] mill - Miller indices (npw, 3) for G vectors on the k-grid
 * @param [output] k2g - map between kinetic and FFT mesh
 * @param [intput] mesh - fft mesh
 */
void generate_k2g(nda::ArrayOfRank<2> auto const& mill,
                  nda::ArrayOfRank<1> auto && k2g,
                  nda::stack_array<long,3> const& mesh)
{
  utils::check(mill.shape()[1] == 3, "generate_k2g - size mismatch: {},{}",mill.shape()[1],3);
  utils::check(mesh.shape()[0] == 3, "generate_k2g - size mismatch: {},{}",mesh.shape()[0],3);
  utils::check(mill.shape()[0] == k2g.shape()[0], "generate_k2g - size mismatch: {},{}",
	       mill.shape()[0], k2g.shape()[0]);
  long NX = int(mesh(0)), NY = int(mesh(1)), NZ = int(mesh(2));
  auto it = k2g.begin();
  for( int i=0; i<mill.shape()[0]; i++) {
    // G_i = mill(i,0) * b1 + mill(i,1) * b2 + mill(i,2) * b3
    long n1 = mill(i,0); if(n1<0) n1 += NX;
    long n2 = mill(i,1); if(n2<0) n2 += NY; 
    long n3 = mill(i,2); if(n3<0) n3 += NZ; 
    utils::check(n1 < NX, "generate_k2g: Index out of range. i:{}, n:{}, NX:{}",i,n1,NX);
    utils::check(n2 < NY, "generate_k2g: Index out of range. i:{}, n:{}, NY:{}",i,n2,NY);
    utils::check(n3 < NZ, "generate_k2g: Index out of range. i:{}, n:{}, NZ:{}",i,n3,NZ);
    *(it++) = (n1*NY + n2)*NZ + n3;
  }
}

void generate_miller_index(nda::ArrayOfRank<1> auto const& k2g,
                           nda::ArrayOfRank<2> auto && mill,
                           nda::stack_array<long,3> const& mesh)
{
  utils::check(mill.shape()[1] == 3, "generate_miller_index - size mismatch: {},{}",mill.shape()[1],3);
  utils::check(mesh.shape()[0] == 3, "generate_miller_index - size mismatch: {},{}",mesh.shape()[0],3);
  utils::check(mill.shape()[0] == k2g.shape()[0], "generate_miller_index - size mismatch: {},{}",
               mill.shape()[0], k2g.shape()[0]);
  long NX = mesh(0), NY = mesh(1), NZ = mesh(2);
  long NX2 = NX/2, NY2 = NY/2, NZ2 = NZ/2;
  for( auto [i,n] : itertools::enumerate(k2g) ) {
    mill(i,2) = n%NZ; if( mill(i,2) > NZ2 ) mill(i,2) -= NZ;     
    long n_ = n/NZ;
    mill(i,1) = n_%NY; if( mill(i,1) > NY2 ) mill(i,1) -= NY;     
    mill(i,0) = n_/NY; if( mill(i,0) > NX2 ) mill(i,0) -= NX;     
    utils::check(std::abs(mill(i,0)) <= NX2, "generate_miller_index: Index out of range. mill:{}, NX2:{}",mill(i,0),NX2);
    utils::check(std::abs(mill(i,1)) <= NY2, "generate_miller_index: Index out of range. mill:{}, NY2:{}",mill(i,1),NY2);
    utils::check(std::abs(mill(i,2)) <= NZ2, "generate_miller_index: Index out of range. mill:{}, NZ2:{}",mill(i,2),NZ2);
  }
}

nda::array<int,1> kp_grid_dims(nda::ArrayOfRank<2> auto const& kp)
{
  decltype(nda::range::all) all;
  utils::check(kp.extent(1) == 3, "Size mismatch");
  int nk = kp.extent(0);
  auto dim = nda::array<int,1>::zeros({3});
  nda::stack_array<double, 3> dk;
  // associated qp grid must be gamma centered, so count number of elements along axes
  for(int k=0; k<nk; k++) {
    dk = kp(k,all) - kp(0,all);
    if( std::abs(dk(1)*dk(1)+dk(2)*dk(2)) < 1e-12 ) dim(0)+=1;
    if( std::abs(dk(0)*dk(0)+dk(2)*dk(2)) < 1e-12 ) dim(1)+=1;
    if( std::abs(dk(0)*dk(0)+dk(1)*dk(1)) < 1e-12 ) dim(2)+=1;
  }
  if(dim(0)*dim(1)*dim(2) == nk) 
    return dim; 
  else 
    return nda::array<int,1>::zeros({3});
}

/**
 * Miller indices n of every reciprocal vector G = sum_a n_a b_a (b_a: row a of recv) that makes |q + G| minimal (relative tolerance
 * 1e-5: a lattice given to 6-7 digits separates equivalent vectors by 1e-6), in lexicographic order of n; n_a in {-4..4}, and a minimum
 * on the edge of this range aborts. The q + G are the shortest vectors of the class of q modulo G: one inside the first zone,
 * several on its boundary.
 */
std::vector<std::array<long, 3>> shortest_G(nda::ArrayOfRank<1> auto const& q_cart, nda::ArrayOfRank<2> auto const& recv)
{
  auto abs_qpG = [&](std::array<long, 3> const& n) {
    double v2 = 0.0;
    for(int d=0; d<3; ++d) {
      double v = q_cart(d) + n[0]*recv(0,d) + n[1]*recv(1,d) + n[2]*recv(2,d);
      v2 += v*v;
    }
    return std::sqrt(v2);
  };
  std::vector<std::array<long, 3>> all_G;
  for(long i=-4; i<=4; ++i)
    for(long j=-4; j<=4; ++j)
      for(long k=-4; k<=4; ++k) all_G.push_back({i,j,k});
  double abs_min = abs_qpG({0,0,0});
  for(auto const& n : all_G) abs_min = std::min(abs_min, abs_qpG(n));
  std::vector<std::array<long, 3>> G;
  for(auto const& n : all_G)
    if( abs_qpG(n) <= abs_min*(1.0 + 1e-5) + 1e-10 ) {
      utils::check(std::abs(n[0]) < 4 and std::abs(n[1]) < 4 and std::abs(n[2]) < 4,
                   "shortest_G: a shortest q + G of q = ({}, {}, {}) is at the edge of the search range |n_a| <= 4; use a reduced cell.",
                   q_cart(0), q_cart(1), q_cart(2));
      G.push_back(n);
    }
  return G;
}

/// |v|^2 of a cartesian vector v, e.g. the factor of the q -> 0 head for a row of thc_reader_t::head_qpts()
double abs2_3d(nda::ArrayOfRank<1> auto const& v)
{
  return v(0)*v(0) + v(1)*v(1) + v(2)*v(2);
}

/**
 * Cartesian vector of the q -> 0 head of q: q + G for the first G of shortest_G(q). It depends on q modulo G only; the other
 * shortest vectors of a zone-boundary q are its equivalents. Used by the THC (head column of the interpolating vectors, |v|^2 of the head).
 */
nda::array<double, 1> head_vector(nda::ArrayOfRank<1> auto const& q_cart, nda::ArrayOfRank<2> auto const& recv)
{
  auto n = shortest_G(q_cart, recv).front();
  nda::array<double, 1> v(3);
  for(int d=0; d<3; ++d) v(d) = q_cart(d) + n[0]*recv(0,d) + n[1]*recv(1,d) + n[2]*recv(2,d);
  return v;
}

/**
 * Gamma-centered dim(0) x dim(1) x dim(2) q grid in crystal coordinates, in [-0.5, 0.5), with q = 0 as the first point (the THC pivot
 * search takes q point 0 as q = 0). Called by bz_symm for a k mesh without Gamma, where the k list cannot serve as the q list.
 */
void generate_and_check_qgrid(nda::ArrayOfRank<1> auto const& dim,
                              nda::ArrayOfRank<2> auto & qp)
{
  // make copy since you are applying PBC
  utils::check(dim.extent(0) == 3, "Size mismatch");
  utils::check(qp.extent(0) == dim(0)*dim(1)*dim(2), "Size mismatch");
  utils::check(qp.extent(1) == 3, "Size mismatch");
  int nq = qp.extent(0);    

  int ni = int(dim(0))/2; 
  int nj = int(dim(1))/2; 
  int nk = int(dim(2))/2; 
  int mni = -ni; if(int(dim(0))%2==0) ni--;
  int mnj = -nj; if(int(dim(1))%2==0) nj--; 
  int mnk = -nk; if(int(dim(2))%2==0) nk--;

  // gamma-centered dim-dimension qpoint grid
  int ik=0;
  for(int i=mni; i<=ni; ++i) {
    for (int j=mnj; j<=nj; ++j) {
      for(int k=mnk; k<=nk; ++k, ik++) { 
        qp(ik,0) = double(i)/double(dim(0));
        qp(ik,1) = double(j)/double(dim(1));
        qp(ik,2) = double(k)/double(dim(2));
      }
    }
  }	
  utils::check(ik==nq, "Internal Error: ik != nq, ik:{}, nq:{}",ik,nq);

  // q = 0 is the point (i,j,k) = (0,0,0) of the loop above: exchange it with the first one
  int iq0 = (-mni*int(dim(1)) - mnj)*int(dim(2)) - mnk;
  for(int a=0; a<3; ++a) {
    utils::check(qp(iq0,a) == 0.0, "Internal Error: q point {} is not q = 0",iq0);
    std::swap(qp(0,a),qp(iq0,a));
  }
}

void g2kin(nda::ArrayOfRank<1> auto const& kp,
           nda::MemoryArrayOfRank<2> auto const& gv,
           nda::MemoryArrayOfRank<1> auto & g2)
{
  using value_t = typename std::decay_t<decltype(g2)>::value_type;
  utils::check(gv.extent(0) == g2.size(), "Shape msimatch.");
  utils::check(gv.extent(1) == 3, "Shape msimatch.");
  long ng = gv.extent(0);
  g2() = value_t{0.0};

  for( auto i : nda::range(ng) ) {
    double gx = gv(i,0)+kp(0);
    double gy = gv(i,1)+kp(1);
    double gz = gv(i,2)+kp(2);
    g2(i) = value_t{0.5*(gx*gx+gy*gy+gz*gz)};
  }
}

void g2kin(nda::ArrayOfRank<2> auto const& kp,
           nda::MemoryArrayOfRank<2> auto const& gv,
           nda::MemoryArrayOfRank<2> auto & g2)
{
  using value_t = typename std::decay_t<decltype(g2)>::value_type;
  utils::check(kp.extent(0) == g2.extent(0), "Shape msimatch.");
  utils::check(kp.extent(1) == 3, "Shape msimatch.");
  utils::check(gv.extent(0) == g2.extent(1), "Shape msimatch.");
  utils::check(gv.extent(1) == 3, "Shape msimatch.");
  long ng = gv.extent(0);
  long nk = kp.extent(0);
  g2() = value_t{0.0};

  for( auto k : nda::range(nk) ) {
    for( auto i : nda::range(ng) ) {
      double gx = gv(i,0)+kp(k,0);
      double gy = gv(i,1)+kp(k,1);
      double gz = gv(i,2)+kp(k,2);
      g2(k,i) = value_t{0.5*(gx*gx+gy*gy+gz*gz)};
    }
  }
}

/**
 * @param lattv - [INPUT] translational vector
 * @param G - [INPUT] G-vector in cartesian coordinates
 * @param f - [OUTPUT] phase factor f(i, j, k) = exp(i * G * r), where r = (i, j, k) * lattv
 * MAM: factor of 2*pi assumed included in definition of G
 *      e.g. kpts and recv are in cartesian coordinates with factor of 2*pi included...
 */
inline void rspace_phase_factor(nda::stack_array<double,3,3> const& lattv, 
				nda::ArrayOfRank<1> auto const& G,
				nda::ArrayOfRank<3> auto && f)
{
  constexpr auto MEM = memory::get_memory_space<std::decay_t<decltype(f())>>();  
  using value_type = typename std::decay_t<decltype(f)>::value_type;
  static_assert(nda::is_complex_v<value_type>, "rspace_phase_factor: is_complex_v<T>.");
  if constexpr (MEM == HOST_MEMORY) {
    auto [ni,nj,nk] = f.shape(); 
    for(int i=0; i<ni; i++) { 
      double in = double(i)/double(ni);
      for(int j=0; j<nj; j++) {
        double jn = double(j)/double(nj);
        for(int k=0; k<nk; k++) {
          double kn = double(k)/double(nk);
          double Gr = G(0) * (in*lattv(0,0) + jn*lattv(1,0) + kn*lattv(2,0)) + 
                      G(1) * (in*lattv(0,1) + jn*lattv(1,1) + kn*lattv(2,1)) + 
                      G(2) * (in*lattv(0,2) + jn*lattv(1,2) + kn*lattv(2,2)); 
          f(i,j,k) = std::exp( value_type{0.0, Gr} );
        } 
      } 
    } 
  } else {
#if defined(ENABLE_DEVICE)
    kernels::device::rspace_phase_factor(lattv,G,f);
#else
    static_assert(MEM!=HOST_MEMORY,"Error: Device dispatch without device support.");
#endif
  }
}

/**
 * @param lattv - [INPUT] translational vector
 * @param G - [INPUT] G-vector in cartesian coordinates
 * @param shape - [INPUT] shape of the underlying fft grid
 * @param IPts - [INPUT] range of grid points in linearized fft indexing notation 
 * @param f - [OUTPUT] phase factor f(n) = exp(i * G * r(n)), 
 *                     where r(n) = (i, j, k) * lattv and r(n) is the nth vector in the range.
 * MAM: factor of 2*pi assumed included in definition of G
 *      e.g. kpts and recv are in cartesian coordinates with factor of 2*pi included...
 */
inline void rspace_phase_factor(nda::stack_array<double,3,3> const& lattv,
                                nda::ArrayOfRank<1> auto const& G,
                                nda::ArrayOfRank<1> auto const& shape,
                                nda::range rng,
                                nda::ArrayOfRank<1> auto && f)
{ 
  constexpr auto MEM = memory::get_memory_space<std::decay_t<decltype(f())>>();
  using value_type = typename std::decay_t<decltype(f)>::value_type;
  static_assert(nda::is_complex_v<value_type>, "rspace_phase_factor: is_complex_v<T>.");
  utils::check(rng.size() == f.size(), "Size mismatch");
  if constexpr (MEM == HOST_MEMORY) {
    auto F = utils::detail::rspace_phase_factor_mesh<decltype(f())>{
            long(rng.first()),nda::stack_array<long,3>{shape},
            nda::stack_array<double,3>{G},lattv,f()};
    std::ranges::for_each(nda::range(rng.size()),F);
  } else {
#if defined(ENABLE_DEVICE)
    kernels::device::rspace_phase_factor(lattv,G,shape,rng,f);
#else
    static_assert(MEM!=HOST_MEMORY,"Error: Device dispatch without device support.");
#endif 
  }
}


/**
* @param G - [INPUT] G-vector in crystal coordinates
* @param shape - [INPUT] shape of the underlying fft grid
* @param IPts - [INPUT] list of positions in crystal units (in compressed format, e.f. linearized fft indexing notation) 
* @param f - [OUTPUT] phase factor f(n) = exp(i * G * r(n)), 
*                     where r(n) = (i, j, k) * lattv and r(n) is the nth vector in the range.
*/
inline void rspace_phase_factor(nda::ArrayOfRank<1> auto const& G,
                                nda::ArrayOfRank<1> auto const& shape,
                                nda::ArrayOfRank<1> auto const& rn,
                                nda::ArrayOfRank<1> auto && f)
{
  constexpr auto MEM = memory::get_memory_space<std::decay_t<decltype(f())>>();
  using value_type = typename std::decay_t<decltype(f)>::value_type;
  static_assert(nda::is_complex_v<value_type>, "rspace_phase_factor: is_complex_v<T>.");
  utils::check(rn.size() == f.size(), "Size mismatch");
  auto rn_b = memory::to_memory_space<MEM>(rn());
  if constexpr (MEM == HOST_MEMORY) {
    auto F = utils::detail::rspace_phase_factor_crystal<decltype(rn_b()),decltype(f())>{
            nda::stack_array<long,3>{shape},nda::stack_array<double,3>{G},rn_b(),f()};
    std::ranges::for_each(nda::range(rn.size()),F);
  } else {
#if defined(ENABLE_DEVICE)
    kernels::device::rspace_phase_factor(G, shape, rn_b, f);
#else
    static_assert(MEM!=HOST_MEMORY,"Error: Device dispatch without device support.");
#endif 
  }
}

// This routine assumes that the node communicator in f_Rk lives within comm.
/**
 * Fourier transform kernel from k to R space with provided R vectors
 * @param Rpts_idx - [INPUT] R vectors in the unit of lattice vectors. Dimension: (nRpts, 3).
 * @param kpts - [INPUT] Target k-points in the unit of reciprocal lattice vectors. Dimension: (nkpts, 3).
 * @param lattv - [INPUT] Lattice vectors
 * @param f_kR - [OUTPUT] Fourier kernel. Dimension: (nRpts, nkpts)
 */
inline void k_to_R_coefficients(nda::ArrayOfRank<2> auto const& Rpts_idx,
                                nda::ArrayOfRank<2> auto const& kpts,
                                nda::stack_array<double,3,3> const& lattv,
                                nda::ArrayOfRank<2> auto &&f_Rk) {
  constexpr auto MEM = memory::get_memory_space<std::decay_t<decltype(f_Rk())>>();
  // temporary by-pass
  if constexpr (not (MEM==HOST_MEMORY)) {
    auto f_d = nda::to_host(f_Rk);
    k_to_R_coefficients(nda::to_host(Rpts_idx()),nda::to_host(kpts()),lattv,f_d);
    f_Rk() = f_d();
    return;
  }
  
  using value_type = typename std::decay_t<decltype(f_Rk)>::value_type;
  long nR = Rpts_idx.shape(0);
  long nk = kpts.shape(0);
  utils::check(f_Rk.shape() == std::array<long,2>{nR,nk},
               "k_to_r_coefficients: f_Rk shape mismatches. ({},{}), ({},{})",
               f_Rk.shape(0), f_Rk.shape(1), nR, nk);
  for (int i=0; i<nR; ++i) {
    long a = Rpts_idx(i,0);
    long b = Rpts_idx(i,1);
    long c = Rpts_idx(i,2);
    for (long q=0; q<nk; ++q) {
      double kR = kpts(q,0) * (a*lattv(0,0) + b*lattv(1,0) + c*lattv(2,0)) +
                  kpts(q,1) * (a*lattv(0,1) + b*lattv(1,1) + c*lattv(2,1)) +
                  kpts(q,2) * (a*lattv(0,2) + b*lattv(1,2) + c*lattv(2,2));
      f_Rk(i, q) = std::exp(value_type(0.0, -kR)) / nk;
    }
  }
}

// This routine assumes that the node communicator in f_Rk lives within comm.
// remove lattv when merged with new_symmetry branch!!!
template<class Communicator>
inline void k_to_R_coefficients(Communicator & comm, 
                                nda::range r_range,
                                nda::ArrayOfRank<2> auto const& kpts,
                                nda::stack_array<double,3,3> const& lattv,
                                nda::ArrayOfRank<1> auto const& fft_dim,
                                math::shm::SharedArray auto &&f_Rk) 
{
  long np = r_range.size();
  long nk = kpts.shape(0);
  long nnr = fft_dim(0)*fft_dim(1)*fft_dim(2);
  utils::check(r_range.first() >= 0 and r_range.last() <= nnr, 
      "k_to_r_coefficients: Range mismatch: ", r_range.first(),r_range.last());
  utils::check(nk <= nnr, "k_to_r_coefficients: fft_sim.size() ({}) < nkpts ({})",
               nnr, nk);
  utils::check(f_Rk.shape()[0] >= np and f_Rk.shape()[1] >= nk, 
      "k_to_r_coefficients: f_Rk shape mismatches. ({},{}), ({},{})", 
      f_Rk.shape()[0], f_Rk.shape()[1], np, nk);

  f_Rk.set_zero();
  auto f_loc = f_Rk.local()(nda::range(np),nda::range(nk));
  auto[r0, r1] = itertools::chunk_range(r_range.first(), r_range.last(), comm.size(), comm.rank());
  nda::range r_range_loc(r0,r1);
  // calculate f_Rk in local r_range
  if(r_range_loc.size() > 0) {
    long nx = fft_dim(0);
    long ny = fft_dim(1);
    long nz = fft_dim(2);
    nda::array<long, 2> Rpts_idx(r_range_loc.size(), 3);
    for ( auto [i, p]: itertools::enumerate(r_range_loc) ) {
      long a = p / (ny * nz);
      long b = (p / nz) % ny;
      long c = p % nz;
      if (a > nx / 2) a -= nx;
      if (b > ny / 2) b -= ny;
      if (c > nz / 2) c -= nz;
      Rpts_idx(i, 0) = a;
      Rpts_idx(i, 1) = b;
      Rpts_idx(i, 2) = c;
    }
    k_to_R_coefficients(Rpts_idx, kpts, lattv,
                        f_loc(nda::range(r0-r_range.first(), r1-r_range.first()), nda::range::all));
  }
  f_Rk.node_comm()->barrier();
  // reduce over comm 
  if (f_Rk.node_comm()->root()) {
    f_Rk.internode_comm()->all_reduce_in_place_n(f_loc.data(), np*f_Rk.shape()[1], std::plus<>{});
  }
  f_Rk.node_sync();
  comm.barrier();
}

template<class Communicator>
inline void k_to_R_coefficients(Communicator & comm,
                                nda::ArrayOfRank<2> auto const& Rpts_idx,
                                nda::ArrayOfRank<2> auto const& kpts,
                                nda::stack_array<double,3,3> const& lattv,
                                math::shm::SharedArray auto &&f_Rk)
{
  long nR = Rpts_idx.shape(0);
  nda::range R_range(nR);
  long nk = kpts.shape(0);
  utils::check(f_Rk.shape()[0] >= nR and f_Rk.shape()[1] >= nk,
               "k_to_r_coefficients: f_Rk shape mismatches. ({},{}), ({},{})",
               f_Rk.shape()[0], f_Rk.shape()[1], nR, nk);

  f_Rk.set_zero();
  auto f_loc = f_Rk.local()(nda::range(nR),nda::range(nk));
  auto[r0, r1] = itertools::chunk_range(R_range.first(), R_range.last(), comm.size(), comm.rank());
  nda::range R_range_loc(r0, r1);
  // calculate f_Rk in local r_range
  if(R_range_loc.size() > 0)
    k_to_R_coefficients(Rpts_idx(R_range_loc, nda::range::all), kpts, lattv,
                        f_loc(R_range_loc, nda::range::all));
  f_Rk.node_comm()->barrier();
  // reduce over comm
  if (f_Rk.node_comm()->root()) {
    f_Rk.internode_comm()->all_reduce_in_place_n(f_loc.data(), nR*f_Rk.shape()[1], std::plus<>{});
  }
  f_Rk.node_sync();
  comm.barrier();
}


// This routine assumes that the node communicator in f_kR lives within comm.
/**
 * Generalized Fourier transform kernel from R to k space with provided R vectors and the corresponding weights
 * @param Rpts_idx - [INPUT] R vectors in the unit of lattice vectors. Dimension: (nRpts, 3).
 * @param Rpts_weights - [INPUT] Weights for each R pointt. Dimension: (nRpts).
 * @param kpts - [INPUT] Target k-points in the unit of reciprocal lattice vectors. Dimension: (nkpts, 3).
 * @param lattv - [INPUT] Lattice vectors
 * @param f_kR - [OUTPUT] Fourier kernel. Dimension: (nkpts, nRpts)
 */
inline void R_to_k_coefficients(nda::ArrayOfRank<2> auto const& Rpts_idx,
                                nda::ArrayOfRank<1> auto const& Rpts_weights,
                                nda::ArrayOfRank<2> auto const& kpts,
                                nda::stack_array<double,3,3> const& lattv,
                                nda::ArrayOfRank<2> auto &&f_kR) {
  using value_type = typename std::decay_t<decltype(f_kR)>::value_type;
  constexpr auto MEM = memory::get_memory_space<std::decay_t<decltype(f_kR())>>();
  // temporary by-pass
  if constexpr (not (MEM==HOST_MEMORY)) {
    auto f_d = nda::to_host(f_kR);
    R_to_k_coefficients(nda::to_host(Rpts_idx()),nda::to_host(Rpts_weights()),nda::to_host(kpts()),lattv,f_d);
    f_kR() = f_d();
    return;
  }

  long nR = Rpts_idx.shape(0);
  long nk = kpts.shape(0);
  utils::check(f_kR.shape() == std::array<long,2>{nk,nR},
               "R_to_k_coefficients: f_kR shape mismatches. ({},{}), ({},{})",
               f_kR.shape(0), f_kR.shape(1), nk, nR);

  for (long q = 0; q < nk; ++q) {
    for (long R=0; R<nR; ++R) {
      long a = Rpts_idx(R, 0);
      long b = Rpts_idx(R, 1);
      long c = Rpts_idx(R, 2);
      double kR = kpts(q,0) * (a*lattv(0,0) + b*lattv(1,0) + c*lattv(2,0)) +
                  kpts(q,1) * (a*lattv(0,1) + b*lattv(1,1) + c*lattv(2,1)) +
                  kpts(q,2) * (a*lattv(0,2) + b*lattv(1,2) + c*lattv(2,2));
      f_kR(q, R) = std::exp(value_type(0.0, kR)) / Rpts_weights(R);
    }
  }
}

// This routine assumes that the node communicator in f_kR lives within comm.
// remove lattv when merged with new_symmetry branch!!!
template<class Communicator>
inline void R_to_k_coefficients(Communicator & comm,
                                nda::range r_range,
                                nda::ArrayOfRank<2> auto const& kpts,
                                nda::stack_array<double,3,3> const& lattv,
                                nda::ArrayOfRank<1> auto const& fft_dim,
                                math::shm::SharedArray auto &&f_kR)
{ 
  long nR = r_range.size();
  long nk = kpts.shape(0);
  long nnr = fft_dim(0)*fft_dim(1)*fft_dim(2);
  utils::check(r_range.first() >= 0 and r_range.last() <= nnr, 
      "R_to_k_coefficients: Range mismatch: ", r_range.first(),r_range.last());
  utils::check(f_kR.shape()[0] >= nk and f_kR.shape()[1] >= nR,
      "R_to_k_coefficients: f_kR shape mismatches. ({},{}), ({},{})",
      f_kR.shape()[0], f_kR.shape()[1], nk, nR);
  
  f_kR.set_zero();
  auto f_loc = f_kR.local()(nda::range(nk),nda::range(nR));
  auto[r0, r1] = itertools::chunk_range(r_range.first(), r_range.last(), comm.size(), comm.rank());
  nda::range r_range_loc(r0,r1);
  // calculate f_kR in local r_range
  if(r_range_loc.size() > 0) {
    nda::array<long ,2> Rpts_idx(r_range_loc.size(), 3);
    nda::array<long, 1> Rpt_weights(r_range_loc.size());
    Rpt_weights() = 1;
    long nx = fft_dim(0);
    long ny = fft_dim(1);
    long nz = fft_dim(2);
    for ( auto [i, p]: itertools::enumerate(r_range_loc) ) {
      long a = p / (ny * nz);
      long b = (p / nz) % ny;
      long c = p % nz;
      if (a > nx / 2) a -= nx;
      if (b > ny / 2) b -= ny;
      if (c > nz / 2) c -= nz;
      Rpts_idx(i, 0) = a;
      Rpts_idx(i, 1) = b;
      Rpts_idx(i, 2) = c;
    }

    R_to_k_coefficients(Rpts_idx, Rpt_weights, kpts, lattv,
                        f_loc(nda::range::all, nda::range(r0-r_range.first(), r1-r_range.first())));
  }
  f_kR.node_comm()->barrier();
  // reduce over comm 
  if (f_kR.node_comm()->root()) {
    f_kR.internode_comm()->all_reduce_in_place_n(f_loc.data(), nk*f_kR.shape()[1], std::plus<>{});
  }
  f_kR.node_sync();
  comm.barrier();
}

template<class Communicator>
inline void R_to_k_coefficients(Communicator & comm,
                                nda::ArrayOfRank<2> auto const& Rpt_idx,
                                nda::ArrayOfRank<1> auto const& Rpt_weights,
                                nda::ArrayOfRank<2> auto const& kpts,
                                nda::stack_array<double,3,3> const& lattv,
                                math::shm::SharedArray auto &&f_kR)
{
  long nR = Rpt_idx.shape(0);
  nda::range R_range(nR);
  long nk = kpts.shape(0);
  utils::check(f_kR.shape()[0] >= nk and f_kR.shape()[1] >= nR,
               "R_to_k_coefficients: f_kR shape mismatches. ({},{}), ({},{})",
               f_kR.shape()[0], f_kR.shape()[1], nk, nR);

  f_kR.set_zero();
  auto f_loc = f_kR.local()(nda::range(nk),nda::range(nR));
  auto[r0, r1] = itertools::chunk_range(R_range.first(), R_range.last(), comm.size(), comm.rank());
  nda::range R_range_loc(r0,r1);
  // calculate f_kR in local r_range
  if(R_range_loc.size() > 0)
    R_to_k_coefficients(Rpt_idx(R_range_loc, nda::range::all), Rpt_weights(R_range_loc), kpts,lattv,
                        f_loc(nda::range::all,nda::range(r0-R_range.first(),r1-R_range.first())));
  f_kR.node_comm()->barrier();
  // reduce over comm
  if (f_kR.node_comm()->root()) {
    f_kR.internode_comm()->all_reduce_in_place_n(f_loc.data(), nk*f_kR.shape()[1], std::plus<>{});
  }
  f_kR.node_sync();
  comm.barrier();
}

/**
 * Calculate kpoint mapping between two kpts lists
 * @param kp_map     - [OUTPUT] kpts_crys1[ik] = kpts_crys2[kp_map[ik]]
 * @param kpts_crys1 - [INPUT] kpt list 1
 * @param kpts_crys2 - [INPUT] kpt list 2
 */
inline void calculate_kp_map(nda::ArrayOfRank<1> auto &&kp_map,
                             nda::ArrayOfRank<2> auto const& kpts_crys1,
                             nda::ArrayOfRank<2> auto const& kpts_crys2,
                             double threshold=1e-4) {
  utils::check(kp_map.shape(0) == kpts_crys1.shape(0) and kpts_crys1.shape(0)==kpts_crys2.shape(0),
               "calculate_kp_map: inconsistent nkpts between kpts_crys1 and kpts_crys2");
  utils::check(kpts_crys1.shape(1)==3 and kpts_crys2.shape(1)==3, "calculate_kp_map: kpts_crys.shape(1) != 3");

  nda::stack_array<double, 3> kp;
  auto comp = [&kp,&threshold](nda::ArrayOfRank<1> auto&& a) {
    // doing this by hand, not sure what's a better way
    double di = std::abs(a(0)-kp(0));
    if( std::abs(di) < threshold ) di = 0.0;
    if( std::abs(di-1.0) < threshold ) di = 0.0;
    if( std::abs(di-2.0) < threshold ) di = 0.0;
    if( std::abs(di-3.0) < threshold ) di = 0.0;
    double dj = std::abs(a(1)-kp(1));
    if( std::abs(dj) < threshold ) dj = 0.0;
    if( std::abs(dj-1.0) < threshold ) dj = 0.0;
    if( std::abs(dj-2.0) < threshold ) dj = 0.0;
    if( std::abs(dj-3.0) < threshold ) dj = 0.0;
    double dk = std::abs(a(2)-kp(2));
    if( std::abs(dk) < threshold ) dk = 0.0;
    if( std::abs(dk-1.0) < threshold ) dk = 0.0;
    if( std::abs(dk-2.0) < threshold ) dk = 0.0;
    if( std::abs(dk-3.0) < threshold ) dk = 0.0;
    return di + dj + dk < 1e-12;
  };

  kp_map() = -1;
  long nkpts = kp_map.shape(0);
  for (size_t ik = 0; ik < nkpts; ++ik) {
    kp = kpts_crys1(ik,nda::range::all);
    for (size_t ikk = 0; ikk < nkpts; ++ikk) {
      auto is_same = comp(kpts_crys2(ikk,nda::range::all));
      if (is_same) kp_map(ik) = ikk;
    }
    if (kp_map(ik) == -1) {
      utils::check(false, "calculate_kp_map: fail to find kpts({}) = ({}, {}, {})", ik, kp(0), kp(1), kp(2));
    }
  }
}

bool equivalent_k(::nda::ArrayOfRank<1> auto&& k1, ::nda::ArrayOfRank<1> auto && k2, double threshold = 1e-6)
{
  double di = std::abs(k1(0)-k2(0));
  double dj = std::abs(k1(1)-k2(1));
  double dk = std::abs(k1(2)-k2(2));
  di -= std::floor(di); if( std::abs(di-1.0) < threshold ) di = 0.0;
  dj -= std::floor(dj); if( std::abs(dj-1.0) < threshold ) dj = 0.0;
  dk -= std::floor(dk); if( std::abs(dk-1.0) < threshold ) dk = 0.0;
  return di + dj + dk < threshold;
}

} // utils

#endif
