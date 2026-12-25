/**
 * ==========================================================================
 * CoQuí: Correlated Quantum ínterface
 *
 * Copyright (c) 2022-2025 Simons Foundation & The CoQuí developer team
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

#include <cmath>

#include "configuration.hpp"
#include "IO/app_loggers.h"
#include "utilities/check.hpp"
#include "utilities/lr_utils.hpp"
#include "itertools/itertools.hpp"
#include "nda/nda.hpp"
#include "nda/blas.hpp"

#include "orbitals/eph_vertex.h"
#include "mean_field/symmetry/unfold_bz.h"
#include "hamiltonian/pseudo/pseudopot.h"

namespace orbitals
{

// Design note: hamilt::add_vloc (src/hamiltonian/add_vloc.hpp) also multiplies
// real-space orbitals by a real-space potential, but it cannot be reused here:
// it produces the operator image (V·psi) back in G-space and is diagonal in k
// (psi and hpsi share the same k-point). The local e-ph vertex instead needs the
// band-band matrix element <phi_{m,k+q}|dV|phi_{n,k}>, which couples k+q to k with
// the umklapp e^{iG0·r} phase — neither of which add_vloc expresses.
template<MEMORY_SPACE MEM>
auto eph_vertex_local(mf::MF& mf,
                      nda::array_const_view<ComplexType,2> dV,
                      nda::array_const_view<double,1> q_cryst,
                      std::vector<long> const& k_list)
  -> nda::array<ComplexType,5>
{
  using nda::range;
  decltype(range::all) all;

  auto& comm = mf.mpi()->comm;
  int nspin = mf.nspin();
  int nk    = k_list.empty() ? mf.nkpts() : int(k_list.size());  // k points of g: k_list, or all
  int nbnd  = mf.nbnd();
  int NX = mf.fft_grid_dim(0), NY = mf.fft_grid_dim(1), NZ = mf.fft_grid_dim(2);
  long nnr = long(NX)*NY*NZ;
  int nmodes = dV.shape(0);
  utils::check(dV.shape(1) == nnr,
               "eph_vertex_local: dV grid mismatch (nnr={}, dV.shape(1)={}).",
               nnr, dV.shape(1));
  utils::check(q_cryst.shape(0) == 3, "eph_vertex_local: q_cryst must have length 3.");

  auto kpts_crys = mf.kpts_crystal();
  nda::array<int,1> kpq_map(mf.nkpts());
  utils::calculate_kpq_map(kpts_crys, q_cryst, kpq_map);

  // Memory: the full vertex (nspin,nmodes,nk,nbnd,nbnd) is large. Rather than
  // building it on every rank (all_reduce) — which replicates it np times and
  // OOMs at high ranks-per-node — each rank computes only its contiguous block of
  // (k, mode) pairs into a small local buffer, then blocks are gathered to the root.
  // Pairs rather than k points are split, since there are often more ranks than k.
  // The result is returned full on the root and empty on every other rank (only the
  // root consumes it downstream).
  int rank = comm.rank(), np = comm.size();
  const long npairs = long(nk)*nmodes;            // pair = ik_local*nmodes + mode
  auto [p0, p1] = itertools::chunk_range(0, npairs, long(np), long(rank));
  const long npairs_loc = p1 - p0;

  auto gloc = nda::array<ComplexType,4>::zeros(
      std::array<long,4>{nspin, npairs_loc, nbnd, nbnd});

  // three (nbnd, nnr) arrays per rank: every rank with a pair holds them at the same time
  nda::array<ComplexType,2> psik(nbnd,nnr), psikq_conj(nbnd,nnr), B(nbnd,nnr);
  nda::array<ComplexType,1> phase(nnr), weight(nnr);
  double t_start = MPI_Wtime();

  for(int is=0; is<nspin; ++is) {
    long ik_read = -1;   // k (position in the list) whose orbitals and phase are in the buffers
    for(long ipl=0; ipl<npairs_loc; ++ipl) {
      const long ikl = (p0 + ipl) / nmodes;
      const int mode = int((p0 + ipl) % nmodes);
      if (ikl != ik_read) {
        ik_read = ikl;
        int ik = k_list.empty() ? int(ikl) : int(k_list[ikl]);
        int ikpq = kpq_map(ik);
        // umklapp reciprocal-lattice vector: k+q = kpq + G0 (integer crystal coords)
        int G0[3];
        for(int d=0; d<3; ++d)
          G0[d] = int(std::lround(kpts_crys(ik,d) + q_cryst(d) - kpts_crys(ikpq,d)));
        // phase(r) = exp(2πi G0·frac),  frac = (ix/NX, iy/NY, iz/NZ)
        for(int ix=0; ix<NX; ++ix)
          for(int iy=0; iy<NY; ++iy)
            for(int iz=0; iz<NZ; ++iz) {
              double ph = 2.0*M_PI*( double(G0[0])*ix/NX
                                   + double(G0[1])*iy/NY
                                   + double(G0[2])*iz/NZ );
              phase((long(ix)*NY+iy)*NZ+iz) = ComplexType(std::cos(ph), std::sin(ph));
            }
        mf.get_orbital_set('r', is, ik,   range(0,nbnd), psik);
        // A diagonal crystal-momentum transfer needs only one orbital read
        // and inverse FFT. Keep the umklapp phase for reciprocal shifts.
        if (ikpq == ik) {
          psikq_conj = nda::conj(psik);
        } else {
          mf.get_orbital_set('r', is, ikpq, range(0,nbnd), psikq_conj);
          for (auto& x : psikq_conj) x = std::conj(x);
        }
      }
      // Weight a contiguous row of the C-order orbital matrix at a time.
      for(long r=0; r<nnr; ++r) weight(r) = phase(r)*dV(mode,r);
      for(int n=0; n<nbnd; ++n)
        for(long r=0; r<nnr; ++r) B(n,r) = weight(r)*psik(n,r);
      // g(is,mode,ik,m,n) = (1/nnr) Σ_r conj(u_{m,kpq}(r)) e^{iG0r} dV(r) u_{n,k}(r)
      nda::blas::gemm(ComplexType(1.0/double(nnr)), psikq_conj, nda::transpose(B),
                      ComplexType(0.0), gloc(is,ipl,all,all));
    }
  }

  double t_compute = MPI_Wtime() - t_start;
  // Gather the per-rank blocks onto the root. Returned full on root, empty
  // elsewhere.
  nda::array<ComplexType,5> g;
  if(comm.root()) {
    g = nda::array<ComplexType,5>::zeros(
        std::array<long,5>{nspin, nmodes, nk, nbnd, nbnd});
    auto place = [&](auto const& block, long first) {
      for(int is=0; is<nspin; ++is)
        for(long ipl=0; ipl<block.extent(1); ++ipl)
          g(is, (first+ipl) % nmodes, (first+ipl) / nmodes, all, all) = block(is, ipl, all, all);
    };
    place(gloc, p0);
    for(int p=1; p<np; ++p) {
      auto [pp0, pp1] = itertools::chunk_range(0, npairs, long(np), long(p));
      if(pp1 == pp0) continue;
      nda::array<ComplexType,4> tmp(nspin, pp1 - pp0, nbnd, nbnd);
      comm.receive_n(tmp.data(), tmp.size(), p, 0);
      place(tmp, pp0);
    }
  } else if(npairs_loc > 0) {
    comm.send_n(gloc.data(), gloc.size(), 0, 0);
  }
  app_log(2, "eph_vertex_local (rank 0): {} of {} (k, mode) pairs, compute {:.3f} s, gather to root {:.3f} s",
          npairs_loc, npairs, t_compute, MPI_Wtime() - t_start - t_compute);
  return g;
}

template auto eph_vertex_local<HOST_MEMORY>(
    mf::MF&, nda::array_const_view<ComplexType,2>, nda::array_const_view<double,1>, std::vector<long> const&)
  -> nda::array<ComplexType,5>;

auto bare_eph_vertex(mf::MF& mf, nda::array_const_view<double,1> q_cryst, std::vector<long> const& k_list)
  -> nda::array<ComplexType,5>
{
  // Rank-0 wall time of each part, logged at its end
  double t_mark = MPI_Wtime();
  auto lap = [&](char const* part) {
    const double now = MPI_Wtime();
    app_log(2, "bare_eph_vertex: {:<32s} {:9.3f} s", part, now - t_mark);
    t_mark = now;
  };
  // A full_bz_view mf takes the pseudopotential (and its full-BZ projectors) of its symmetry-reduced parent
  if (mf.is_parent_unfold_view()) mf::check_full_bz_projectors(*mf.parent_mf());
  // 1. Local part from the ionic dV_loc on the FFT grid
  hamilt::pseudopot pp(mf.is_parent_unfold_view() ? *mf.parent_mf() : mf);
  lap("pseudopotential, constructor");
  auto dv = pp.build_dvloc_ion(mf, q_cryst);                     // (nmodes, nnr), Ha
  lap("pseudopotential, dV_loc");
  auto g = eph_vertex_local<HOST_MEMORY>(mf, dv(), q_cryst, k_list);
  lap("local part");
  // 2. Nonlocal part (root only, as the local part)
  g += pp.eph_vertex_nonlocal(mf, q_cryst, k_list);
  lap("nonlocal part");
  return g;
}

} // namespace orbitals
