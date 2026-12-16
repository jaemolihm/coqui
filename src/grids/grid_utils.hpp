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


#ifndef GRIDS_GRID_UTILS_HPP
#define GRIDS_GRID_UTILS_HPP

#include <array>
#include <limits>
#include <tuple>
#include <vector>

#include "configuration.hpp"
#include "IO/app_loggers.h"
#include "utilities/check.hpp"
#include "nda/nda.hpp"
#include "itertools/itertools.hpp"
#include "utilities/concepts.hpp"
#include "utilities/symmetry.hpp"
#include "utilities/mpi_context.h"

namespace grids
{

/* counts the number of G vectors with kinetic energy below ecut */
long get_ngm(double ecut,
            nda::ArrayOfRank<1> auto const& fft_mesh,
            nda::ArrayOfRank<2> auto const& recv) {
  long cnt=0;
  long ni = fft_mesh(0)/2;
  long nj = fft_mesh(1)/2;
  long nk = fft_mesh(2)/2;
  for(long i = (ni-fft_mesh(0)+1); i <= ni; ++i )
  for(long j = (nj-fft_mesh(1)+1); j <= nj; ++j )
  for(long k = (nk-fft_mesh(2)+1); k <= nk; ++k ) {
    double gx = double(i)*recv(0,0)+double(j)*recv(1,0)+double(k)*recv(2,0);
    double gy = double(i)*recv(0,1)+double(j)*recv(1,1)+double(k)*recv(2,1);
    double gz = double(i)*recv(0,2)+double(j)*recv(1,2)+double(k)*recv(2,2);
    if( gx*gx+gy*gy+gz*gz <= 2.0*ecut ) cnt++;
  }
  return cnt;
}

namespace detail
{

// These routines can be drastically improved!!!
template<bool full>
auto check_boundary(nda::array<int,1> &n, double ecut, nda::ArrayOfRank<2> auto const& recv)
{
  using itertools::enumerate;
  using itertools::range;
  decltype(nda::range::all) all;
  int nmax = std::max(n(1),n(2)); 
  nda::array<double, 2> r(2*nmax,3);
  nda::array<double, 2> g(2*nmax,3);
  nda::array<bool,1> which(3,false);
  {
    double i0 = double(n(0)/2 - n(0) + 1); 
    double i1 = double(n(0)/2); 
    int p0 = n(2);
    bool found = false;
    for(int j=n(1)/2-n(1)+1; j<=n(1)/2; ++j) {
      for( auto [p,k] : enumerate(range(n(2)/2-n(2)+1,n(2)/2+1)) ) { 
        r(p,0) = i0;
        r(p0+p,0) = i1;
        r(p,1) = r(p0+p,1) = double(j);
        r(p,2) = r(p0+p,2) = double(k);
      }
      nda::blas::gemm(double(1.0),r(range(2*n(2)),all),recv,double(0.0),g(range(2*n(2)),all));
      auto it = g.data();
      for( int p = 0; p<2*p0; ++p, it+=3 ) 
        if( ecut >=  (*it)*(*it) + (*(it+1))*(*(it+1)) + (*(it+2))*(*(it+2)) ) {
          found=true;
          break; 
        } 
      if(found) break;
    }
    if constexpr (full) {
      which(0) = found;
    } else {
      if(found) return 1;
    } 
  }
  { 
    double j0 = double(n(1)/2 - n(1) + 1);
    double j1 = double(n(1)/2); 
    int p0 = n(2);
    bool found = false;
    for(int i=n(0)/2-n(0)+1; i<=n(0)/2; ++i) {
      for( auto [p,k] : enumerate(range(n(2)/2-n(2)+1,n(2)/2+1)) ) {
        r(p,0) = r(p0+p,0) = double(i);
        r(p,1) = j0;
        r(p0+p,1) = j1;
        r(p,2) = r(p0+p,2) = double(k);
      }
      nda::blas::gemm(double(1.0),r(range(2*n(2)),all),recv,double(0.0),g(range(2*n(2)),all));
      auto it = g.data();
      for( int p = 0; p<2*p0; ++p, it+=3 ) 
        if( ecut >=  (*it)*(*it) + (*(it+1))*(*(it+1)) + (*(it+2))*(*(it+2)) ) {
          found=true;
          break;
        }
      if(found) break;
    }
    if constexpr (full) {
      which(1) = found;
    } else {
      if(found) return 2;
    } 
  }
  { 
    double k0 = double(n(2)/2 - n(2) + 1);
    double k1 = double(n(2)/2); 
    int p0 = n(1);
    bool found = false;
    for(int i=n(0)/2-n(0)+1; i<=n(0)/2; ++i) {
      for( auto [p,j] : enumerate(range(n(1)/2-n(1)+1,n(1)/2+1)) ) {
        r(p,0) = r(p0+p,0) = double(i);
        r(p,1) = r(p0+p,1) = double(j);
        r(p,2) = k0;
        r(p0+p,2) = k1;
      }
      nda::blas::gemm(double(1.0),r(range(2*n(1)),all),recv,double(0.0),g(range(2*n(1)),all));
      auto it = g.data();
      for( int p = 0; p<2*p0; ++p, it+=3 ) 
        if( ecut >=  (*it)*(*it) + (*(it+1))*(*(it+1)) + (*(it+2))*(*(it+2)) ) {
          found=true;
          break;
        }
      if(found) break;
    }
    if constexpr (full) {
      which(2) = found;
    } else {
      if(found) return 3;
    }
  }
  if constexpr (full)
    return which;
  else
    return 0; 
}


void adjust_in(nda::array<int,1> &mesh, double ecut, nda::ArrayOfRank<2> auto const& recv)
{
  mesh -= 2;
  while( mesh(0) > 0 and mesh(1) > 0 and  mesh(2) > 0 ) {
    auto which = detail::check_boundary<true>(mesh,ecut,recv); 
    if( which(0) and which(1) and which(2) ) return;
    for( int p=0; p<3; ++p ) 
      if(not which(p)) mesh(p)-=2;
  }
  APP_ABORT("Error: Problems finding fft grid for ecut:{}",ecut); 
}

// moves it out until it is outside, if already outside, does not touch it.
// for best smallest mesh, need to call adjust_in after in case any mesh point was originally too large
void adjust_out(nda::array<int,1> &mesh, double ecut, nda::ArrayOfRank<2> auto const& recv)
{ 
  auto which = detail::check_boundary<true>(mesh,ecut,recv);
  while( which(0) or which(1) or which(2) ) { 
    for( int p=0; p<3; ++p ) 
      if(which(p)) mesh(p)+=2;
    which = detail::check_boundary<true>(mesh,ecut,recv);
  }
}

auto fft_mesh_initial_guess(double ecut, nda::ArrayOfRank<2> auto const& recv)
{
  nda::array<int,1> mesh(3);
  nda::array<double,1> r(3), g(3);
  for(int i=0; i<3; ++i)
  {
    r() = 0;
    r(i) = 1.0;
    while( true ) {
      nda::blas::gemv(double(1.0),nda::transpose(recv),r,double(0.0),g);
      if( ecut <  g(0)*g(0)+g(1)*g(1)+g(2)*g(2) ) break; 
       r(i) += 1.0;
    }
    mesh(i) = int(std::round(r(i)));
  }  
  return mesh;
}

}

/* 
 * Given an ecut and recv array, determines the smallest fft mesh that contains all
 * g vectors with energy smaller or equal too ecut.
 * The grid is adjusted to make it consistent with a list of symmetries.
 */
auto find_fft_mesh(utils::Communicator auto&& comm, 
                   double ecut, 
                   nda::ArrayOfRank<2> auto const& recv,
                   std::vector<utils::symm_op> const& symm_list) 
{
  utils::check(recv.extent(0) == 3 and recv.extent(1) == 3, "Shape mismatch.");
  utils::check(ecut > 0.0, "ecut must be finite.");
  // include factor of 2 here
  ecut *= 2.0;
  nda::array<int,1> mesh = detail::fft_mesh_initial_guess(ecut,recv);
  // make grid odd
  if(mesh(0)%2==0) mesh(0)++;
  if(mesh(1)%2==0) mesh(1)++;
  if(mesh(2)%2==0) mesh(2)++;
  // serial for now
  if( comm.root() ) {
    int b = detail::check_boundary<false>(mesh,ecut,recv);
    if( b > 0 ) {
      // need to move outwards
      detail::adjust_out(mesh,ecut,recv);
      // adjust_in 
      detail::adjust_in(mesh,ecut,recv);
    } else {
      // need to move inwards     
      detail::adjust_in(mesh,ecut,recv);
    }
    mesh = utils::generate_consistent_fft_mesh(mesh,symm_list,1e-4,"find_fft_mesh");
    mesh = utils::generate_consistent_fft_mesh(mesh,symm_list,1e-4,"find_fft_mesh",true);
  }
  comm.broadcast_n(mesh.data(),3,0);
  return mesh;  
}

namespace detail
{

// Label of the FFT slot with Miller index m0 (the slot's index in the box of truncated_g_grid) that lies in the sphere
// |G + dk|^2 <= 2 ecut: the one of m0 + t.mesh, t in {-1,0,1}^3, that does; aborts when two do.
// Returns (found, Miller label, G cart). When no alias lies in the sphere, found is false and the label is m0.
inline auto sphere_label_of_slot(std::array<long,3> const& m0, nda::ArrayOfRank<1> auto const& mesh,
                                 nda::ArrayOfRank<2> auto const& recv, double ecut2,
                                 nda::ArrayOfRank<1> auto const& dk)
{
  // 1. |G + dk|^2 with the component order of truncated_g_grid, so that dk = 0 reproduces its sphere bit for bit
  auto eval = [&](std::array<long,3> const& m, std::array<double,3>& g) {
    g[0] = double(m[0])*recv(0,0)+double(m[1])*recv(1,0)+double(m[2])*recv(2,0);
    g[1] = double(m[0])*recv(0,1)+double(m[1])*recv(1,1)+double(m[2])*recv(2,1);
    g[2] = double(m[0])*recv(0,2)+double(m[1])*recv(1,2)+double(m[2])*recv(2,2);
    double hx = g[0] + dk(0), hy = g[1] + dk(1), hz = g[2] + dk(2);
    return hx*hx + hy*hy + hz*hz <= ecut2;
  };
  std::array<double,3> g, gtry;
  // 2. the stored label and its 26 neighbouring aliases: the first in the sphere is the label; a second one means the
  // mesh is too small for this sphere (the check is exact, shifted_sphere_ecut_max is only sufficient)
  bool found = false;
  std::array<long,3> m = m0;
  for(long t0=-1; t0<=1; ++t0)
  for(long t1=-1; t1<=1; ++t1)
  for(long t2=-1; t2<=1; ++t2) {
    std::array<long,3> mt = {m0[0]+t0*long(mesh(0)), m0[1]+t1*long(mesh(1)), m0[2]+t2*long(mesh(2))};
    if(not eval(mt,gtry)) continue;
    utils::check(not found, "sphere_label_of_slot: FFT slot ({},{},{}) of mesh ({},{},{}) carries two G with "
                            "|G + dk|^2 <= 2 ecut (({},{},{}) and ({},{},{})): the mesh is too small for the sphere.",
                 m0[0], m0[1], m0[2], mesh(0), mesh(1), mesh(2), m[0], m[1], m[2], mt[0], mt[1], mt[2]);
    found = true; m = mt; g = gtry;
  }
  if(not found) { m = m0; eval(m0,g); }
  return std::make_tuple(found, m, g);
}

// Miller index of FFT slot n in the box -N/2..N/2 of truncated_g_grid
inline std::array<long,3> slot_miller(long n, nda::ArrayOfRank<1> auto const& mesh)
{
  long i2 = n % long(mesh(2));
  long i1 = (n / long(mesh(2))) % long(mesh(1));
  long i0 = n / (long(mesh(2))*long(mesh(1)));
  return {(i0 > long(mesh(0))/2 ? i0-long(mesh(0)) : i0),
          (i1 > long(mesh(1))/2 ? i1-long(mesh(1)) : i1),
          (i2 > long(mesh(2))/2 ? i2-long(mesh(2)) : i2)};
}

}

/*
 * Labels of the FFT slots `slots` in the shifted sphere |G + dk|^2 <= 2 ecut (dk is the vector passed to the
 * Coulomb potential: v(|G + dk|), dk = -Q for a q-centred sphere).
 * A slot of the THC mesh stands for all G = m + t.mesh (t integer vectors) because zeta(G) is the FFT of zeta(r) on
 * the mesh; its label is the alias that lies in the sphere. The label is unique when ecut < shifted_sphere_ecut_max.
 * Used by thc to sum V(q) over the q-centred sphere and by the xc kernel to attach G - q to a column of zeta.
 * Returns (Miller label (n,3), G cartesian (n,3), in_sphere (n)); a slot with no alias in the sphere carries its
 * stored label and in_sphere = false.
 * dk = 0 and slots = rho_g.gv_to_fft() reproduce rho_g.g_vectors() bit for bit.
 */
auto sphere_labels(nda::ArrayOfRank<1> auto const& slots,
                   nda::ArrayOfRank<1> auto const& mesh,
                   nda::ArrayOfRank<2> auto const& recv,
                   double ecut,
                   nda::ArrayOfRank<1> auto const& dk)
{
  utils::check(recv.extent(0) == 3 and recv.extent(1) == 3 and mesh.extent(0) == 3 and dk.extent(0) == 3,
               "sphere_labels: Shape mismatch.");
  long n = slots.extent(0);
  nda::array<long,2> miller(n,3);
  nda::array<double,2> gcart(n,3);
  nda::array<bool,1> in_sphere(n);
  for(long i=0; i<n; ++i) {
    auto [found,m,g] = detail::sphere_label_of_slot(detail::slot_miller(slots(i),mesh),mesh,recv,2.0*ecut,dk);
    in_sphere(i) = found;
    for(int a=0; a<3; ++a) { miller(i,a) = m[a]; gcart(i,a) = g[a]; }
  }
  return std::make_tuple(std::move(miller),std::move(gcart),std::move(in_sphere));
}

/*
 * Union of the slots of the shifted spheres |G + dk_i|^2 <= 2 ecut over the rows dk_i of dk_list, ordered as
 * `first_slots` (rho_g.gv_to_fft(): the sphere at dk = 0) followed by the remaining slots in ascending order.
 * The G = 0 slot keeps its position in first_slots. This is the G axis of the THC interpolating vectors when the
 * Coulomb sphere is centred on q (ecut_center = "q"); a per-q mask from sphere_labels selects S_q within it.
 */
auto sphere_union_slots(nda::ArrayOfRank<1> auto const& first_slots,
                        nda::ArrayOfRank<1> auto const& mesh,
                        nda::ArrayOfRank<2> auto const& recv,
                        double ecut,
                        nda::ArrayOfRank<2> auto const& dk_list)
{
  long nnr = long(mesh(0))*long(mesh(1))*long(mesh(2));
  nda::array<bool,1> used(nnr);
  used() = false;
  for(long i=0; i<first_slots.extent(0); ++i) used(first_slots(i)) = true;
  nda::array<long,1> all_slots(nnr);
  for(long n=0; n<nnr; ++n) all_slots(n) = n;
  nda::array<bool,1> in_union(nnr);
  in_union() = false;
  for(long iq=0; iq<dk_list.extent(0); ++iq) {
    nda::array<double,1> dk = dk_list(iq,nda::range::all);
    auto [miller,gcart,in_sphere] = sphere_labels(all_slots,mesh,recv,ecut,dk);
    for(long n=0; n<nnr; ++n) if(in_sphere(n)) in_union(n) = true;
  }
  long nfirst = first_slots.extent(0), nextra = 0;
  for(long n=0; n<nnr; ++n) if(in_union(n) and not used(n)) ++nextra;
  nda::array<long,1> U(nfirst+nextra);
  for(long i=0; i<nfirst; ++i) U(i) = first_slots(i);
  for(long n=0, c=nfirst; n<nnr; ++n) if(in_union(n) and not used(n)) U(c++) = n;
  return U;
}

/*
 * Largest ecut for which every slot of the THC mesh carries at most one G of any shifted sphere |G + dk|^2 <= 2 ecut:
 * two G of one sphere differ by less than 2 sqrt(2 ecut), so there is no collision if that is below the shortest
 * vector of the mesh superlattice {sum_i t_i N_i b_i, t != 0}, i.e. ecut < |L_N|_min^2 / 8.
 * The shortest vector is searched over |t_i| <= 4.
 */
double shifted_sphere_ecut_max(nda::ArrayOfRank<1> auto const& mesh, nda::ArrayOfRank<2> auto const& recv)
{
  utils::check(recv.extent(0) == 3 and recv.extent(1) == 3 and mesh.extent(0) == 3,
               "shifted_sphere_ecut_max: Shape mismatch.");
  double l2min = std::numeric_limits<double>::max();
  for(long t0=-4; t0<=4; ++t0)
  for(long t1=-4; t1<=4; ++t1)
  for(long t2=-4; t2<=4; ++t2) {
    if(t0==0 and t1==0 and t2==0) continue;
    double l2 = 0.0;
    for(int a=0; a<3; ++a) {
      double c = double(t0)*double(mesh(0))*recv(0,a) + double(t1)*double(mesh(1))*recv(1,a)
               + double(t2)*double(mesh(2))*recv(2,a);
      l2 += c*c;
    }
    l2min = std::min(l2min,l2);
  }
  return l2min/8.0;
}


/*
 * Enlarges the FFT mesh by 2 per axis (then made consistent with the symmetries `symm_list`) until
 * ecut < shifted_sphere_ecut_max(mesh), i.e. until every mesh slot carries at most one G of any sphere
 * |G + dk|^2 <= 2 ecut. Returns `mesh` itself when it already holds. Used by thc for ecut_center = "q", since
 * find_fft_mesh only boxes the origin-centred sphere (a simple-cubic cell whose sphere radius in units of |b| has a
 * fractional part above 1/2 gets N |b| < 2 sqrt(2 ecut)).
 */
nda::array<int,1> enlarge_mesh_for_shifted_sphere(nda::array<int,1> mesh,
                                                   double ecut,
                                                   nda::ArrayOfRank<2> auto const& recv,
                                                   std::vector<utils::symm_op> const& symm_list)
{
  while( ecut >= shifted_sphere_ecut_max(mesh,recv) ) {
    mesh += 2;
    mesh = utils::generate_consistent_fft_mesh(mesh,symm_list,1e-4,"enlarge_mesh_for_shifted_sphere");
    mesh = utils::generate_consistent_fft_mesh(mesh,symm_list,1e-4,"enlarge_mesh_for_shifted_sphere",true);
  }
  return mesh;
}

}

#endif
