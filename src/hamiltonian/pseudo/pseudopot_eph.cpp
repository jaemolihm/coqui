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

#include <fstream>
#include <filesystem>
#include <cmath>
#include <optional>
#include <vector>

#include "configuration.hpp"
#include "IO/app_loggers.h"
#include "arch/arch.h"
#include "utilities/check.hpp"
#include "utilities/fortran_utilities.h"
#include "utilities/kpoint_utils.hpp"
#include "utilities/lr_utils.hpp"
#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"
#include "h5/h5.hpp"
#include "nda/nda.hpp"
#include "nda/h5.hpp"
#include "nda/tensor.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/shared_array/nda.hpp"
#include "utilities/qe_utilities.hpp"
#include "utilities/mpi_context.h"
#include "mean_field/MF.hpp"
#include "mean_field/distributed_orbital_readers.hpp"
#include "hamiltonian/add_vloc.hpp"
#include "hamiltonian/v_h.hpp"
#include "hamiltonian/pseudo/pseudopot.h"
#include "numerics/nda_functions.hpp"
#include "numerics/fft/nda.hpp"
#include "nda/blas.hpp"
#include "itertools/itertools.hpp"

namespace hamilt
{

// The six symmetric Cartesian pairs for the second-derivative overlaps P2,
// packed as p = 0..5 -> (i,j) = (x,x),(y,y),(z,z),(x,y),(x,z),(y,z).
namespace {
  constexpr int d2_pair_i[6] = {0, 1, 2, 0, 0, 1};
  constexpr int d2_pair_j[6] = {0, 1, 2, 1, 2, 2};

  // Normalizes atomic_id to 0-based (mirrors read_vnl_h5; robust to 1-based files).
  void normalize_atomic_id(nda::array<int,1>& aid, std::string const& who) {
    int id_min = *std::min_element(aid.begin(), aid.end());
    utils::check(id_min==0 or id_min==1, "{}: invalid atomic_id array (min id:{}).", who, id_min);
    aid() -= id_min;
  }

  // The block-diagonal factorization of the nonlocal e-ph vertex uses only the diagonal D_ii. This is
  // exact for ONCV pseudos (diagonal dion) but drops off-diagonal D_ij (same-l
  // multi-projector NCPP). Abort if dion (nsp, nh, nh) has significant off-diagonal weight.
  // Called by eph_vertex_nonlocal, eph_vertex_nonlocal_d2 and valence_charges_of_atoms (early check of run_lr_efield).
  void check_dion_diagonal(nda::array_const_view<ComplexType,3> D) {
    long nsp = D.shape(0), nhm = D.shape(1);
    double maxdiag = 0.0, maxoff = 0.0;
    for(long it=0; it<nsp; ++it)
      for(long i=0; i<nhm; ++i)
        for(long j=0; j<nhm; ++j) {
          double a = std::abs(D(it,i,j));
          if(i==j) maxdiag = std::max(maxdiag, a);
          else     maxoff  = std::max(maxoff, a);
        }
    utils::check(maxoff <= 1e-6*(maxdiag+1e-30),
                 "pseudopot e-ph vertex: dion has significant off-diagonal "
                 "terms (max_offdiag={:.3e}, max_diag={:.3e}); only diagonal D "
                 "(e.g. ONCV) is supported.", maxoff, maxdiag);
  }

  // Checks that Hamiltonian/{pp_type} (`ncpp`) holds z_valence and vloc_radial/sp{it} for every species of the
  // 0-based `aid`, and returns z_valence. Called by load_vloc_geom and valence_charges_of_atoms.
  nda::array<double,1> read_z_valence_checked(h5::group& ncpp, nda::array<int,1> const& aid, std::string const& who,
                                              std::string const& file) {
    utils::check(ncpp.has_subgroup("vloc_radial") and ncpp.has_dataset("z_valence"),
                 "{}: the mean-field h5 '{}' is missing the "
                 "'vloc_radial' group / 'z_valence' dataset needed for the e-ph "
                 "local vertex. Regenerate the mean field with the updated pw2coqui "
                 "(which writes the per-species radial local pseudopotential).",
                 who, file);
    h5::group vrg = ncpp.open_group("vloc_radial");
    nda::array<double,1> zval;
    nda::h5_read(ncpp, "z_valence", zval);
    const long nsp = *std::max_element(aid.begin(), aid.end()) + 1;
    utils::check(zval.size() >= nsp, "{}: z_valence has {} entries, atomic_id needs {} species, in {}.", who,
                 zval.size(), nsp, file);
    for(long it=0; it<nsp; ++it)
      utils::check(vrg.has_subgroup("sp"+std::to_string(it)), "{}: missing vloc_radial/sp{} in {}.", who, it, file);
    return zval;
  }
}

void pseudopot::projector_overlaps_at_k(h5::group& grp, long ik_grp, int npw_k, nda::array_const_view<long,1> k2g_k,
                                        int npwx, nda::array_const_view<double,1> kcart,
                                        nda::array_const_view<int,2> mill_w, nda::array_const_view<double,2> recv,
                                        auto const& psi, auto&& P0, auto&& P1, auto&& P2)
{
  using nda::range;
  decltype(range::all) all;

  const long nb = psi.extent(0), ngm = psi.extent(1), nkb = P0.extent(0);
  const bool with_P2 = P2.extent(0) > 0;
  // 1. (k+G)_d psi and (k+G)_i (k+G)_j psi
  nda::array<ComplexType,3> psi_w(3, nb, ngm), psi_w2(with_P2 ? 6 : 0, nb, ngm);
  for( long g=0; g<ngm; ++g ) {
    double kpg[3];
    for( int d=0; d<3; ++d )
      kpg[d] = kcart(d)
             + double(mill_w(g,0))*recv(0,d)
             + double(mill_w(g,1))*recv(1,d)
             + double(mill_w(g,2))*recv(2,d);
    for( long ia=0; ia<nb; ++ia ) {
      ComplexType v = psi(ia,g);
      for( int d=0; d<3; ++d ) psi_w(d,ia,g) = kpg[d]*v;
      if( with_P2 )
        for( int p=0; p<6; ++p )
          psi_w2(p,ia,g) = kpg[d2_pair_i[p]]*kpg[d2_pair_j[p]]*v;
    }
  }
  // 2. overlaps with every projector
  nda::array<ComplexType,2> buff(1,npwx);
  nda::array<ComplexType,1> vkb(ngm);
  for( int ib=0; ib<nkb; ++ib ) {
    read_projector_vkb(grp, ik_grp, ib, npw_k, k2g_k, buff, vkb);
    nda::blas::gemv(ComplexType(1.0), psi, vkb, ComplexType(0.0), P0(ib,all));
    for( int d=0; d<3; ++d )
      nda::blas::gemv(ComplexType(1.0), psi_w(d,all,all), vkb, ComplexType(0.0), P1(d,ib,all));
    if( with_P2 )
      for( int p=0; p<6; ++p )
        nda::blas::gemv(ComplexType(1.0), psi_w2(p,all,all), vkb, ComplexType(0.0), P2(p,ib,all));
  }
}

template<typename MF_t>
void pseudopot::fullbz_overlaps_at_k(MF_t &mf, h5::group& fb_grp, long k, auto&& P0, auto&& P1, auto&& P2)
{
  using nda::range;

  // 1. the projector group's k point equal to k up to a reciprocal lattice vector G0
  int npwx = 0;
  h5::h5_read_attribute(fb_grp, "max_npw", npwx);
  nda::array<double, 2> k_qe;
  nda::array<int, 1> npw_qe;
  nda::h5_read(fb_grp, "kpoints", k_qe);
  nda::h5_read(fb_grp, "npw", npw_qe);
  auto kpts_crys = mf.kpts_crystal();
  long ik_qe = utils::find_kpoint(k_qe, kpts_crys(k, 0), kpts_crys(k, 1), kpts_crys(k, 2));
  utils::check(ik_qe >= 0, "fullbz_overlaps_at_k: k={} not found in fullbz kpoints.", k);
  std::array<int, 3> G0;
  for (int d = 0; d < 3; ++d) G0[d] = int(std::lround(kpts_crys(k, d) - k_qe(ik_qe, d)));

  // 2. projector Miller indices (of k_qe) -> 'w' grid index of the orbitals at k
  auto wfc_g = mf.wfc_truncated_grid();
  long ngm = wfc_g->size();
  long wfc_nnr = wfc_g->nnr();
  auto fft2gv = wfc_g->fft_to_gv();
  long NX = wfc_g->mesh(0), NY = wfc_g->mesh(1), NZ = wfc_g->mesh(2);
  nda::array<int, 2> mill_w(ngm, 3);
  utils::generate_miller_index(wfc_g->gv_to_fft(), mill_w, wfc_g->mesh());

  int npw_k = npw_qe(ik_qe);
  nda::array<int, 2> mill_qe(npw_k, 3);
  nda::h5_read(fb_grp, "miller_k" + std::to_string(ik_qe), mill_qe);
  nda::array<long, 1> k2g_k(npwx);
  for (int i = 0; i < npw_k; ++i) {
    long n1 = mill_qe(i, 0) - G0[0]; if (n1 < 0) n1 += NX;
    long n2 = mill_qe(i, 1) - G0[1]; if (n2 < 0) n2 += NY;
    long n3 = mill_qe(i, 2) - G0[2]; if (n3 < 0) n3 += NZ;
    utils::check(n1 >= 0 && n1 < NX && n2 >= 0 && n2 < NY && n3 >= 0 && n3 < NZ,
                 "fullbz_overlaps_at_k: shifted Miller out of bounds");
    long N = (n1 * NY + n2) * NZ + n3;
    utils::check(N >= 0 && N < wfc_nnr, "fullbz_overlaps_at_k: grid index out of bounds");
    k2g_k(i) = fft2gv(N);
    utils::check(k2g_k(i) >= 0 && k2g_k(i) < ngm, "fullbz_overlaps_at_k: unmapped G vector");
  }

  // 3. overlaps of the view's orbitals at k
  nda::array<ComplexType, 2> psi_k(mf.nbnd(), ngm);
  mf.get_orbital_set('w', 0, int(k), range(mf.nbnd()), psi_k);
  auto kcart = mf.kpts();
  auto recv_ = mf.recv();
  nda::array<double, 1> kc(3);
  for (int d = 0; d < 3; ++d) kc(d) = kcart(k, d);
  nda::array<double, 2> recv(3, 3);
  recv = recv_;
  projector_overlaps_at_k(fb_grp, ik_qe, npw_k, k2g_k, npwx, kc, mill_w, recv, psi_k, P0, P1, P2);
}

template<typename MF_t>
void pseudopot::eph_projector_overlaps(MF_t &mf, nda::array<ComplexType,5>& P,
                                       nda::array<ComplexType,5>* P2)
{
  using nda::range;
  decltype(range::all) all;

  utils::check(ptype == pp_ncpp_t,
               "pseudopot::eph_projector_overlaps: only NCPP is supported.");
  utils::check(input_file_type == mf::h5_input_type,
               "pseudopot::eph_projector_overlaps: only h5 input is supported "
               "(input_file_type must be h5).");
  utils::check(not mf.is_parent_unfold_view(),
               "pseudopot::eph_projector_overlaps: not available on a full_bz_view mean field (its projectors are "
               "read per k); use compute_bare_eph_vertex / eph_vertex_nonlocal.");
  utils::check(std::filesystem::exists(input_file_name),
               "pseudopot::eph_projector_overlaps: missing file: {}", input_file_name);

  long nk    = nkpts_ibz;
  long nbnd  = mf.nbnd();
  long nkb   = n_proj();

  // Output: P(d, s, k, mu*npol, a);  d=0 -> <beta|phi>, d=1..3 -> <beta|(k+G)_{x,y,z} phi>.
  P = nda::array<ComplexType,5>(4, nspin, nk, nkb*npol, nbnd);
  P() = ComplexType(0.0);
  if( P2 ) {
    // P2(p, s, k, mu*npol, a) -> <beta|(k+G)_i(k+G)_j phi>, p = 0..5 symmetric pair.
    *P2 = nda::array<ComplexType,5>(6, nspin, nk, nkb*npol, nbnd);
    (*P2)() = ComplexType(0.0);
  }
  if( nkb == 0 ) return;

  // 'w' truncated grid + (k+G) factors (Cartesian, 1/bohr)
  auto wfc_g = mf.wfc_truncated_grid();
  long ngm = wfc_g->size();
  nda::array<int,2> mill_w(ngm,3);
  utils::generate_miller_index(wfc_g->gv_to_fft(), mill_w, wfc_g->mesh());
  auto recv_ = mf.recv();
  auto kcart = mf.kpts_ibz();

  // open the pseudopotential group written next to the mean field
  h5::file file(input_file_name, 'r');
  h5::group grp0(file);
  h5::group grp1 = grp0.open_group("Hamiltonian");
  std::string type("");
  h5::h5_read_attribute(grp1, "pp_type", type);
  h5::group grp = grp1.open_group(type);

  int npwx;
  h5::h5_read_attribute(grp,"max_npw",npwx);
  nda::array<int,1> npw(nk);
  nda::h5_read(grp,"npw",npw);

  // k2g: projector miller (per k) -> 'w' truncated grid index
  sarray_t<nda::array_view<long,2>> sk2g(*mpi,{nk,npwx});
  auto k2g = sk2g.local();
  build_projector_k2g(mf, grp, npw(), k2g);

  // orbitals (band/kpt distributed, full G locally -- as in read_vnl_h5)
  using local_4Array_t = typename nda::array<ComplexType,4>;
  auto dPsia = mf::read_distributed_orbital_set_ibz<local_4Array_t>(mf,mpi->comm,'w');
  auto psi = dPsia.local();
  utils::check(psi.extent(3) == npol*ngm, "eph_projector_overlaps: shape mismatch.");
  auto bloc = dPsia.local_range(2);   // local band range

  nda::array<double,2> recv(3,3);
  recv = recv_;
  nda::array<double,1> kc(3);
  nda::array<ComplexType,5> P2_none(0, nspin, nk, nkb*npol, nbnd);
  auto& P2_out = P2 ? *P2 : P2_none;

  for( auto [is,s] : itertools::enumerate(dPsia.local_range(0)) ) {
    for( auto [ik,k] : itertools::enumerate(dPsia.local_range(1)) ) {
      for( int d=0; d<3; ++d ) kc(d) = kcart(k,d);
      // NOTE: P(0) = <beta|phi> duplicates the overlap read_vnl_h5 already computes into the member Pskna. It is
      // recomputed here because for some mf implementations the overlaps may not be available.
      for( int ip=0; ip<npol; ++ip ) {
        auto mu = range(ip, nkb*npol, npol);   // ib*npol+ip
        projector_overlaps_at_k(grp, k, npw(k), k2g(k,all), npwx, kc, mill_w, recv,
                                psi(is,ik,all,range(ip*ngm,(ip+1)*ngm)), P(0,s,k,mu,bloc),
                                P(range(1,4),s,k,mu,bloc), P2_out(all,s,k,mu,bloc));
      }
    }
  }
  mpi->comm.all_reduce_in_place_n(P.data(), P.size(), std::plus<>{});
  if( P2 ) mpi->comm.all_reduce_in_place_n(P2->data(), P2->size(), std::plus<>{});
}

template<typename MF_t>
auto pseudopot::eph_vertex_nonlocal(MF_t &mf, nda::array_const_view<double,1> q_cryst, std::vector<long> const& k_list)
  -> nda::array<ComplexType,5>
{
  using nda::range;
  decltype(range::all) all;

  if (mf.is_parent_unfold_view()) return eph_vertex_nonlocal_from_fullbz(mf, q_cryst, k_list);
  utils::check(npol == 1, "pseudopot::eph_vertex_nonlocal: only npol=1 supported.");
  // The Bmat/g_nl assembly below uses only spin-0 overlaps and replicates over
  // spin; that is valid only for nspin==1. For collinear spin (nspin==2) the
  // orbitals differ per spin, so the nonlocal vertex would be wrong for the
  // minority spin. Guard until per-spin assembly is implemented.
  utils::check(nspin == 1, "pseudopot::eph_vertex_nonlocal: only nspin=1 supported.");
  utils::check(q_cryst.shape(0) == 3, "eph_vertex_nonlocal: q_cryst must have length 3.");
  utils::check(mf.nkpts() == nkpts_ibz,
               "eph_vertex_nonlocal: requires a full-BZ k-grid (nkpts == nkpts_ibz).");

  long nk     = nkpts_ibz;
  long nb     = mf.nbnd();
  long nproj  = n_proj();
  long nat    = ityp.size();
  long nmodes = 3*nat;

  // projector overlaps: P(d, s, k, mu, a); P(0)=<beta|phi>, P(1..3)=<beta|(k+G)_d phi>
  nda::array<ComplexType,5> P;
  eph_projector_overlaps(mf, P);

  // k+q map (crystal coordinates)
  auto kpts_crys = mf.kpts_crystal();
  nda::array<double,1> q(3); q(0)=q_cryst(0); q(1)=q_cryst(1); q(2)=q_cryst(2);
  nda::array<int,1> kpq_map(nk);
  utils::calculate_kpq_map(kpts_crys, q, kpq_map);

  // projector -> (atom, projector-within-atom) maps
  nda::array<long,1> proj_atom(nproj), proj_ih(nproj);
  for(long ia=0; ia<nat; ++ia)
    for(int j=0; j<nh(ityp(ia)); ++j) { proj_atom(ofs(ia)+j)=ia; proj_ih(ofs(ia)+j)=j; }

  auto D = Dion();   // (nsp, nhm, nhm), Hartree
  check_dion_diagonal(D());
  long M = 6*nproj;
  double s2 = std::sqrt(2.0);

  // Bmat(k, m, mu') = (<beta_ip|phi_m,k> +/- i<beta_ip|(k+G)_d phi_m,k>)/sqrt(2),
  //   mu' = ip + nproj*idir (+ nproj*3 for the '-' block); QE alphap_QE = i*CoQui.
  nda::array<ComplexType,3> Bmat(nk, nb, M);
  for(long k=0; k<nk; ++k)
    for(long m=0; m<nb; ++m)
      for(long ip=0; ip<nproj; ++ip) {
        ComplexType b = P(0,0,k,ip,m);
        for(int idir=0; idir<3; ++idir) {
          ComplexType db = ComplexType(0.0,1.0)*P(1+idir,0,k,ip,m);
          Bmat(k,m, ip+nproj*idir)     = (b + db)/s2;
          Bmat(k,m, ip+nproj*(idir+3)) = (b - db)/s2;
        }
      }

  // D_thc(mu', mode): block-diagonal D-matrix, +Dii for the '+' block, -Dii for '-'
  nda::array<ComplexType,2> Dthc(M, nmodes); Dthc() = ComplexType(0.0);
  for(long ip=0; ip<nproj; ++ip) {
    ComplexType Dii = D(ityp(proj_atom(ip)), proj_ih(ip), proj_ih(ip));
    for(int idir=0; idir<3; ++idir) {
      long imode = proj_atom(ip)*3 + idir;
      Dthc(ip+nproj*idir,     imode) =  Dii;
      Dthc(ip+nproj*(idir+3), imode) = -Dii;
    }
  }

  // g(s,mode,k)[m,n] = sum_mu' conj(Bmat(kq,m,mu')) D_thc(mu',mode) Bmat(k,n,mu')
  // Memory: the full (nspin,nmodes,nk,nb,nb) vertex is large, so each rank builds
  // only its contiguous k-block into a small local buffer; the blocks are then
  // gathered to the root (Bmat, built from the replicated projector overlaps, is
  // small and kept whole so kq outside the local block is still available).
  // Returned full on the root and empty on every other rank.
  const long nk_g = k_list.empty() ? nk : k_list.size();  // k points of g: k_list, or all
  int rank = mpi->comm.rank(), np = mpi->comm.size();
  auto [k0, k1] = itertools::chunk_range(0L, nk_g, long(np), long(rank));
  long nk_loc = k1 - k0;
  nda::array<ComplexType,5> gloc(nspin, nmodes, nk_loc, nb, nb); gloc() = ComplexType(0.0);
  nda::array<ComplexType,2> W(nb, M);
  for(long kl=0; kl<nk_loc; ++kl) {
    long k = k_list.empty() ? k0 + kl : k_list[k0 + kl];
    long kq = kpq_map(k);
    for(long imode=0; imode<nmodes; ++imode) {
      for(long m=0; m<nb; ++m)
        for(long mu=0; mu<M; ++mu)
          W(m,mu) = std::conj(Bmat(kq,m,mu)) * Dthc(mu,imode);
      nda::blas::gemm(ComplexType(1.0), W, nda::transpose(Bmat(k,all,all)),
                      ComplexType(0.0), gloc(0,imode,kl,all,all));
    }
  }
  for(int is=1; is<nspin; ++is) gloc(is,all,all,all,all) = gloc(0,all,all,all,all);

  nda::array<ComplexType,5> g;
  if(mpi->comm.root()) {
    g = nda::array<ComplexType,5>(nspin, nmodes, nk_g, nb, nb); g() = ComplexType(0.0);
    if(nk_loc > 0) g(all,all,range(k0,k1),all,all) = gloc;
    for(int p=1; p<np; ++p) {
      auto [pk0, pk1] = itertools::chunk_range(0L, nk_g, long(np), long(p));
      long pnk = pk1 - pk0;
      if(pnk == 0) continue;
      nda::array<ComplexType,5> tmp(nspin, nmodes, pnk, nb, nb);
      mpi->comm.receive_n(tmp.data(), tmp.size(), p, 0);
      g(all,all,range(pk0,pk1),all,all) = tmp;
    }
  } else if(nk_loc > 0) {
    mpi->comm.send_n(gloc.data(), gloc.size(), 0, 0);
  }
  return g;
}

template<typename MF_t>
auto pseudopot::eph_vertex_nonlocal_from_fullbz(MF_t &mf, nda::array_const_view<double,1> q_cryst, std::vector<long> const& k_list)
  -> nda::array<ComplexType,5>
{
  using nda::range;
  decltype(range::all) all;

  utils::check(npol == 1 && nspin == 1, "eph_vertex_nonlocal_from_fullbz: only nspin=1, npol=1 supported.");
  utils::check(q_cryst.shape(0) == 3, "eph_vertex_nonlocal_from_fullbz: q_cryst must have length 3.");
  utils::check(ptype == pp_ncpp_t && input_file_type == mf::h5_input_type,
               "eph_vertex_nonlocal_from_fullbz: requires NCPP h5 input.");
  utils::check(mf.nkpts() == mf.nkpts_ibz(),
               "eph_vertex_nonlocal_from_fullbz: requires a full-BZ MF view.");

  long nk     = k_list.empty() ? mf.nkpts() : long(k_list.size());  // k points of g: k_list, or all
  long nb     = mf.nbnd();
  long nproj  = n_proj();
  long nat    = ityp.size();
  long nmodes = 3 * nat;

  // full-BZ projector group of the parent h5 file
  h5::file file(input_file_name, 'r');
  h5::group hgrp = h5::group(file).open_group("Hamiltonian");
  std::string pp_type;
  h5::h5_read_attribute(hgrp, "pp_type", pp_type);
  h5::group fb_grp = hgrp.open_group(pp_type + "/fullbz");

  // Diagonal D-matrix (Hartree)
  auto D = Dion();
  check_dion_diagonal(D());
  nda::array<long, 1> proj_atom(nproj), proj_ih(nproj);
  for (long ia = 0; ia < nat; ++ia)
    for (int j = 0; j < nh(ityp(ia)); ++j) {
      proj_atom(ofs(ia) + j) = ia;
      proj_ih(ofs(ia) + j) = j;
    }
  long M = 6 * nproj;
  double s2 = std::sqrt(2.0);
  nda::array<ComplexType, 2> Dthc(M, nmodes);
  Dthc() = ComplexType(0.0);
  for (long ip = 0; ip < nproj; ++ip) {
    ComplexType Dii = D(ityp(proj_atom(ip)), proj_ih(ip), proj_ih(ip));
    for (int idir = 0; idir < 3; ++idir) {
      long imode = proj_atom(ip) * 3 + idir;
      Dthc(ip + nproj * idir, imode) = Dii;
      Dthc(ip + nproj * (idir + 3), imode) = -Dii;
    }
  }

  // k+q map (crystal coordinates)
  auto kpts_crys = mf.kpts_crystal();
  nda::array<double, 1> q(3); q(0) = q_cryst(0); q(1) = q_cryst(1); q(2) = q_cryst(2);
  nda::array<int, 1> kpq_map(mf.nkpts());
  utils::calculate_kpq_map(kpts_crys, q, kpq_map);

  int rank = mpi->comm.rank(), np = mpi->comm.size();
  auto [k0, k1] = itertools::chunk_range(0L, nk, long(np), long(rank));
  long nk_loc = k1 - k0;
  nda::array<ComplexType, 5> gloc(nspin, nmodes, nk_loc, nb, nb);
  gloc() = ComplexType(0.0);

  // Bmat(m, mu') of one k (see eph_vertex_nonlocal), from the overlaps at that k alone
  nda::array<ComplexType, 2> P0(nproj, nb);
  nda::array<ComplexType, 3> P1(3, nproj, nb), P2(0, nproj, nb);
  auto fill_Bmat = [&](long k, nda::array<ComplexType, 2>& Bmat) {
    fullbz_overlaps_at_k(mf, fb_grp, k, P0, P1, P2);
    for (long m = 0; m < nb; ++m)
      for (long ip = 0; ip < nproj; ++ip) {
        ComplexType b = P0(ip, m);
        for (int idir = 0; idir < 3; ++idir) {
          ComplexType db = ComplexType(0.0, 1.0) * P1(idir, ip, m);
          Bmat(m, ip + nproj * idir) = (b + db) / s2;
          Bmat(m, ip + nproj * (idir + 3)) = (b - db) / s2;
        }
      }
  };

  // g(k)[m,n] = sum_mu' conj(Bmat(k+q)(m,mu')) D_thc(mu',mode) Bmat(k)(n,mu')
  nda::array<ComplexType, 2> Bmat_k(nb, M), Bmat_kq(nb, M), W(nb, M);
  for (long kl = 0; kl < nk_loc; ++kl) {
    long k = k_list.empty() ? k0 + kl : k_list[k0 + kl];
    long kq = kpq_map(k);
    fill_Bmat(k, Bmat_k);
    if (kq != k) fill_Bmat(kq, Bmat_kq);
    auto const& Bmat_bra = (kq == k) ? Bmat_k : Bmat_kq;

    for (long imode = 0; imode < nmodes; ++imode) {
      for (long m = 0; m < nb; ++m)
        for (long mu = 0; mu < M; ++mu)
          W(m, mu) = std::conj(Bmat_bra(m, mu)) * Dthc(mu, imode);
      nda::blas::gemm(ComplexType(1.0), W, nda::transpose(Bmat_k),
                      ComplexType(0.0), gloc(0, imode, kl, all, all));
    }
  }

  nda::array<ComplexType, 5> g;
  if (mpi->comm.root()) {
    g = nda::array<ComplexType, 5>(nspin, nmodes, nk, nb, nb);
    g() = ComplexType(0.0);
    if (nk_loc > 0) g(all, all, range(k0, k1), all, all) = gloc;
    for (int p = 1; p < np; ++p) {
      auto [pk0, pk1] = itertools::chunk_range(0L, nk, long(np), long(p));
      long pnk = pk1 - pk0;
      if (pnk == 0) continue;
      nda::array<ComplexType, 5> tmp(nspin, nmodes, pnk, nb, nb);
      mpi->comm.receive_n(tmp.data(), tmp.size(), p, 0);
      g(all, all, range(pk0, pk1), all, all) = tmp;
    }
  } else if (nk_loc > 0) {
    mpi->comm.send_n(gloc.data(), gloc.size(), 0, 0);
  }
  return g;
}

template<typename MF_t>
auto pseudopot::eph_vertex_nonlocal_d2(MF_t &mf)
  -> nda::array<ComplexType,7>
{
  using nda::range;
  decltype(range::all) all;

  utils::check(npol == 1, "pseudopot::eph_vertex_nonlocal_d2: only npol=1 supported.");
  utils::check(nspin == 1, "pseudopot::eph_vertex_nonlocal_d2: only nspin=1 supported.");
  const bool view = mf.is_parent_unfold_view();  // true: pp is that of the symmetry-reduced parent, projectors per k
  utils::check(view or mf.nkpts() == nkpts_ibz,
               "eph_vertex_nonlocal_d2: requires a full-BZ k-grid (nkpts == nkpts_ibz).");

  long nk     = mf.nkpts();
  long nb     = mf.nbnd();
  long nproj  = n_proj();
  long nat    = ityp.size();
  long nmodes = 3*nat;

  // projector overlaps at q=0: P(0)=<beta|phi>, P(1..3)=<beta|(k+G)_d phi>,
  // P2(p)=<beta|(k+G)_i(k+G)_j phi> for the 6 symmetric Cartesian pairs.
  nda::array<ComplexType,5> P, P2;
  std::optional<h5::file> file;  // a default-constructed h5::file is an in-memory file, so it is opened only for a view
  h5::group fb_grp;
  if( view ) {
    // Using the full-BZ projectors of the parent file, one k at a time
    utils::check(ptype == pp_ncpp_t and input_file_type == mf::h5_input_type,
                 "eph_vertex_nonlocal_d2: a full_bz_view requires NCPP h5 input.");
    file.emplace(input_file_name, 'r');
    h5::group hgrp = h5::group(*file).open_group("Hamiltonian");
    std::string pp_type;
    h5::h5_read_attribute(hgrp, "pp_type", pp_type);
    fb_grp = hgrp.open_group(pp_type + "/fullbz");
  } else {
    // Using the overlaps at every k of the full-BZ file
    eph_projector_overlaps(mf, P, &P2);
  }
  nda::array<ComplexType,3> Pk(4, nproj, nb), P2k(6, nproj, nb);   // overlaps at the current k

  // per-projector atom index and diagonal KB strength D_mu (Hartree, ONCV)
  auto D = Dion();   // (nsp, nhm, nhm)
  check_dion_diagonal(D);

  // maps 3x3 direction pair (i,j) -> symmetric pair index p (inverse of d2_pair_*)
  auto pair_of = [](int i, int j) {
    for(int p=0; p<6; ++p)
      if((d2_pair_i[p]==i && d2_pair_j[p]==j) || (d2_pair_i[p]==j && d2_pair_j[p]==i))
        return p;
    return 0;  // unreachable
  };

  // d^2 V_bare / dtau_kappa dtau_kappa' vanishes for kappa != kappa' (each ionic
  // term depends on a single atom), so g2 is block-diagonal in the atom index.
  // Store it compactly as (nspin, nat, 3, 3, nk, nb, nb) — dims (atom, cart_i,
  // cart_j) — with mode1 = 3*ka+i, mode2 = 3*ka+j, instead of the dense
  // (nspin, nmodes, nmodes, ...) which is nat times larger and mostly zero.
  // Memory: each rank builds only its contiguous k-block, gathered to the root;
  // returned full on the root and empty on every other rank.
  int rank = mpi->comm.rank(), np = mpi->comm.size();
  auto [k0, k1] = itertools::chunk_range(0L, nk, long(np), long(rank));
  long nk_loc = k1 - k0;
  nda::array<ComplexType,7> g2loc(nspin, nat, 3, 3, nk_loc, nb, nb);
  g2loc() = ComplexType(0.0);

  // D-scaled ket copies for atom kappa (rows mu in [ofs, ofs+nh)): D_mu * P
  nda::array<ComplexType,2> DP0, DP1[3], DP2[6];
  for(int d=0; d<3; ++d) DP1[d] = nda::array<ComplexType,2>();
  for(int p=0; p<6; ++p) DP2[p] = nda::array<ComplexType,2>();

  for(long k=k0; k<k1; ++k) {
    long kl = k - k0;
    if( view ) {
      auto P0k = Pk(0,all,all);
      auto P1k = Pk(range(1,4),all,all);
      fullbz_overlaps_at_k(mf, fb_grp, k, P0k, P1k, P2k);
    } else {
      Pk  = P(all,0,k,all,all);
      P2k = P2(all,0,k,all,all);
    }
    for(long ka=0; ka<nat; ++ka) {
      long off = ofs(ka), nmu = nh(ityp(ka));
      if(nmu == 0) continue;
      auto mu_rng = range(off, off+nmu);

      // scale kets by D_mu (row-wise)
      DP0 = nda::array<ComplexType,2>(nmu, nb);
      for(int d=0; d<3; ++d) DP1[d] = nda::array<ComplexType,2>(nmu, nb);
      for(int p=0; p<6; ++p) DP2[p] = nda::array<ComplexType,2>(nmu, nb);
      for(long j=0; j<nmu; ++j) {
        ComplexType Dj = D(ityp(ka), j, j);
        for(long m=0; m<nb; ++m) {
          DP0(j,m) = Dj * Pk(0,off+j,m);
          for(int d=0; d<3; ++d) DP1[d](j,m) = Dj * Pk(d+1,off+j,m);
          for(int p=0; p<6; ++p) DP2[p](j,m) = Dj * P2k(p,off+j,m);
        }
      }

      // bra blocks (unscaled), (nmu, nb) views
      auto P0b = Pk(0,mu_rng,all);

      for(int i=0; i<3; ++i) {
        for(int j=0; j<3; ++j) {
          int  pij   = pair_of(i,j);
          auto gout  = g2loc(0,ka,i,j,kl,all,all);
          auto P2b   = P2k(pij,mu_rng,all);
          auto P1i   = Pk(i+1,mu_rng,all);
          auto P1j   = Pk(j+1,mu_rng,all);
          // g2(m,n) = sum_mu D_mu [ -conj(P2_ij)_m P0_n - conj(P0)_m P2_ij_n
          //                         + conj(P1_i)_m P1_j_n + conj(P1_j)_m P1_i_n ]
          nda::blas::gemm(ComplexType(-1.0), nda::dagger(P2b), DP0,      ComplexType(0.0), gout);
          nda::blas::gemm(ComplexType(-1.0), nda::dagger(P0b), DP2[pij], ComplexType(1.0), gout);
          nda::blas::gemm(ComplexType( 1.0), nda::dagger(P1i), DP1[j],   ComplexType(1.0), gout);
          nda::blas::gemm(ComplexType( 1.0), nda::dagger(P1j), DP1[i],   ComplexType(1.0), gout);
        }
      }
    }
  }
  for(int is=1; is<nspin; ++is)
    g2loc(is,all,all,all,all,all,all) = g2loc(0,all,all,all,all,all,all);

  nda::array<ComplexType,7> g2;
  if(mpi->comm.root()) {
    g2 = nda::array<ComplexType,7>(nspin, nat, 3, 3, nk, nb, nb);
    g2() = ComplexType(0.0);
    if(nk_loc > 0) g2(all,all,all,all,range(k0,k1),all,all) = g2loc;
    for(int p=1; p<np; ++p) {
      auto [pk0, pk1] = itertools::chunk_range(0L, nk, long(np), long(p));
      long pnk = pk1 - pk0;
      if(pnk == 0) continue;
      nda::array<ComplexType,7> tmp(nspin, nat, 3, 3, pnk, nb, nb);
      mpi->comm.receive_n(tmp.data(), tmp.size(), p, 0);
      g2(all,all,all,all,range(pk0,pk1),all,all) = tmp;
    }
  } else if(nk_loc > 0) {
    mpi->comm.send_n(g2loc.data(), g2loc.size(), 0, 0);
  }
  return g2;
}

namespace {
  // Per-species radial data for the erf-compensated Simpson FT of vloc.
  struct vloc_radial_t {
    nda::array<double,1> r, wr, aux1;  // r; simpson_weight*rab; r*vloc + zp*erf(r)
    double zp = 0.0;
  };

  // Build the FT integrand pieces from the radial arrays (r, rab, vloc in Ha, zp).
  vloc_radial_t make_vloc_radial(nda::array_const_view<double,1> r,
                                 nda::array_const_view<double,1> rab,
                                 nda::array_const_view<double,1> vloc, double zp) {
    long len = r.size();
    long n = len - (1 - (len % 2));              // Simpson needs an odd point count
    vloc_radial_t v; v.zp = zp;
    v.r    = nda::array<double,1>(n);
    v.aux1 = nda::array<double,1>(n);
    v.wr   = nda::array<double,1>(n);
    for(long i=0;i<n;++i) {
      v.r(i)    = r(i);
      v.aux1(i) = r(i)*vloc(i) + zp*std::erf(r(i));   // cancels the -zp/r tail (Ha)
    }
    for(long i=0;i<n;++i) {
      double w = (i==0 or i==n-1) ? (1.0/3.0) : ((i%2==1) ? (4.0/3.0) : (2.0/3.0));
      v.wr(i) = w*rab(i);
    }
    return v;
  }

  // vloc(|G|) in Ha (QE vloc_of_g / setlocq); G in 1/bohr; G=0 -> 0 (the derivative
  // vertex has no G=0 term). Omega is the cell volume (bohr^3).
  double vloc_of_g(vloc_radial_t const& v, double G, double Omega) {
    if(G < 1e-10) return 0.0;
    double s = 0.0;
    long n = v.r.size();
    for(long i=0;i<n;++i) s += v.wr(i)*v.aux1(i)*std::sin(G*v.r(i));
    s /= G;
    s -= v.zp*std::exp(-G*G/4.0)/(G*G);
    return (4.0*M_PI/Omega)*s;
  }

  // System geometry + per-species radial local pseudopotential read from the MF
  // h5, shared by build_dvloc_ion (first derivative) and build_d2vloc_ion
  // (second derivative) so the radial FT input is single-sourced.
  struct vloc_geom_t {
    nda::array<double,2> recvv, tau;  // rows b_i (1/bohr); (nat,3) cart (bohr)
    nda::array<int,1>    aid;         // species per atom (0-based)
    double Omega = 0.0;              // cell volume (bohr^3)
    long   nat = 0, nsp = 0;
    std::vector<vloc_radial_t> vsp;   // per-species radial FT integrand
  };

  vloc_geom_t load_vloc_geom(std::string const& input_file_name) {
    vloc_geom_t G;
    h5::file file(input_file_name, 'r');
    h5::group grp0(file);
    h5::group sys = grp0.open_group("System");
    nda::array<double,2> latt;
    nda::h5_read(sys, "lattice_vectors",    latt);   // rows a_i (bohr)
    nda::h5_read(sys, "reciprocal_vectors", G.recvv);
    nda::h5_read(sys, "atomic_positions",   G.tau);
    nda::h5_read(sys, "atomic_id",          G.aid);
    G.nat = G.tau.shape(0);

    normalize_atomic_id(G.aid, "load_vloc_geom");

    G.Omega = std::abs(
        latt(0,0)*(latt(1,1)*latt(2,2)-latt(1,2)*latt(2,1))
      - latt(0,1)*(latt(1,0)*latt(2,2)-latt(1,2)*latt(2,0))
      + latt(0,2)*(latt(1,0)*latt(2,1)-latt(1,1)*latt(2,0)));

    h5::group ham = grp0.open_group("Hamiltonian");
    std::string type(""); h5::h5_read_attribute(ham, "pp_type", type);
    h5::group ncpp = ham.open_group(type);
    auto zval = read_z_valence_checked(ncpp, G.aid, "load_vloc_geom", input_file_name);
    h5::group vrg = ncpp.open_group("vloc_radial");
    for(long a=0;a<G.nat;++a) G.nsp = std::max(G.nsp, long(G.aid(a))+1);
    G.vsp.resize(G.nsp);
    for(long it=0; it<G.nsp; ++it) {
      h5::group sp = vrg.open_group("sp"+std::to_string(it));
      nda::array<double,1> r, rab, vloc;
      nda::h5_read(sp, "r",    r);
      nda::h5_read(sp, "rab",  rab);
      nda::h5_read(sp, "vloc", vloc);
      vloc *= 0.5;                                   // Ry -> Ha
      G.vsp[it] = make_vloc_radial(r, rab, vloc, zval(it));
    }
    return G;
  }
} // anonymous namespace

template<typename MF_t>
auto pseudopot::build_dvloc_ion(MF_t &mf, nda::array_const_view<double,1> q_cryst)
  -> nda::array<ComplexType,2>
{
  using nda::range;
  decltype(range::all) all;

  utils::check(ptype == pp_ncpp_t, "pseudopot::build_dvloc_ion: only NCPP is supported.");
  utils::check(q_cryst.shape(0) == 3, "build_dvloc_ion: q_cryst must have length 3.");

  // dense FFT grid eph_vertex_local works on
  long NX = mf.fft_grid_dim(0), NY = mf.fft_grid_dim(1), NZ = mf.fft_grid_dim(2);
  long nnr = NX*NY*NZ;

  // System geometry + per-species radial vloc, read from the MF h5
  auto geom = load_vloc_geom(input_file_name);
  auto const& recvv = geom.recvv;
  auto const& tau   = geom.tau;
  auto const& aid   = geom.aid;
  auto const& vsp   = geom.vsp;
  double Omega = geom.Omega;
  long nat = geom.nat, nsp = geom.nsp;
  long nmodes = 3*nat;

  // q in Cartesian (1/bohr): q_cart = sum_i q_cryst(i) b_i
  double qc[3];
  for(int d=0; d<3; ++d)
    qc[d] = q_cryst(0)*recvv(0,d) + q_cryst(1)*recvv(1,d) + q_cryst(2)*recvv(2,d);

  // dV(G) = -i (q+G)_d vloc_sp(|q+G|) e^{-i(q+G).tau_ka}  on the dense grid.
  // Create the FFT plan BEFORE filling dvG: the default FFT_MEASURE plan runs
  // trial transforms that clobber the buffer during planning (cf. read_vnl_h5).
  nda::array<ComplexType,4> dvG(nmodes, NX, NY, NZ);
  math::nda::fft<true> F(dvG);
  dvG() = ComplexType(0.0);
  std::vector<double> vGsp(nsp);
  for(long ix=0; ix<NX; ++ix) {
    long m0 = (ix < (NX+1)/2) ? ix : ix-NX;
    for(long iy=0; iy<NY; ++iy) {
      long m1 = (iy < (NY+1)/2) ? iy : iy-NY;
      for(long iz=0; iz<NZ; ++iz) {
        long m2 = (iz < (NZ+1)/2) ? iz : iz-NZ;
        double qG[3];
        for(int d=0; d<3; ++d)
          qG[d] = double(m0)*recvv(0,d) + double(m1)*recvv(1,d)
                + double(m2)*recvv(2,d) + qc[d];
        double qGm = std::sqrt(qG[0]*qG[0]+qG[1]*qG[1]+qG[2]*qG[2]);
        for(long it=0; it<nsp; ++it) vGsp[it] = vloc_of_g(vsp[it], qGm, Omega);
        for(long ka=0; ka<nat; ++ka) {
          double ph = -(qG[0]*tau(ka,0)+qG[1]*tau(ka,1)+qG[2]*tau(ka,2));
          ComplexType sf(std::cos(ph), std::sin(ph));
          ComplexType vsf = vGsp[aid(ka)] * sf;
          for(int d=0; d<3; ++d)
            dvG(3*ka+d, ix, iy, iz) = ComplexType(0.0,-1.0)*qG[d]*vsf;
        }
      }
    }
  }

  // G -> r (unnormalized inverse FFT == numpy ifftn * nnr), batched over modes
  F.backward(dvG);

  // flatten to (nmodes, nnr)
  nda::array<ComplexType,2> dv(nmodes, nnr);
  auto dvG2 = nda::reshape(dvG, std::array<long,2>{nmodes, nnr});
  for(long m=0;m<nmodes;++m)
    for(long r=0;r<nnr;++r) dv(m,r) = dvG2(m,r);
  return dv;
}

nda::array<double,1> valence_charges_of_atoms(mpi3::communicator& comm, std::string const& mf_h5_file)
{
  // 1. Root reads only the metadata: atomic_id, pp_type, z_valence, dion; the vloc_radial tables are left to the
  //    vertex build
  nda::array<double,1> Z;
  long nat = 0;
  if(comm.root()) {
    utils::check(std::filesystem::exists(mf_h5_file),
                 "valence_charges_of_atoms: the mean field has no h5 file '{}' (born_charges needs one).", mf_h5_file);
    h5::file file(mf_h5_file, 'r');
    h5::group grp0(file);
    nda::array<int,1> aid;
    nda::h5_read(grp0.open_group("System"), "atomic_id", aid);
    normalize_atomic_id(aid, "valence_charges_of_atoms");
    nat = aid.size();

    h5::group ham = grp0.open_group("Hamiltonian");
    std::string type(""); h5::h5_read_attribute(ham, "pp_type", type);
    // 2. The requirements of the vertex build: NCPP only, vloc_radial/z_valence present, diagonal D
    utils::check(type == "ncpp", "valence_charges_of_atoms: the e-ph vertex supports only NCPP, pp_type is '{}'.",
                 type);
    h5::group ncpp = ham.open_group(type);
    auto zval = read_z_valence_checked(ncpp, aid, "valence_charges_of_atoms", mf_h5_file);
    nda::array<double,3> dion;
    nda::h5_read(ncpp, "dion", dion);
    check_dion_diagonal(nda::array<ComplexType,3>(dion));
    Z.resize(nat);
    for(long a=0; a<nat; ++a) Z(a) = zval(aid(a));
  }
  // 3. Z_kappa to all ranks (a failed check above aborts the job on the root)
  comm.broadcast_n(&nat, 1, 0);
  if(!comm.root()) Z.resize(nat);
  comm.broadcast_n(Z.data(), nat, 0);
  return Z;
}

template<typename MF_t>
auto pseudopot::build_d2vloc_ion(MF_t &mf)
  -> nda::array<ComplexType,2>
{
  utils::check(ptype == pp_ncpp_t, "pseudopot::build_d2vloc_ion: only NCPP is supported.");

  // dense FFT grid eph_vertex_local works on
  long NX = mf.fft_grid_dim(0), NY = mf.fft_grid_dim(1), NZ = mf.fft_grid_dim(2);
  long nnr = NX*NY*NZ;

  // System geometry + per-species radial vloc, read from the MF h5
  auto geom = load_vloc_geom(input_file_name);
  auto const& recvv = geom.recvv;
  auto const& tau   = geom.tau;
  auto const& aid   = geom.aid;
  auto const& vsp   = geom.vsp;
  double Omega = geom.Omega;
  long nat = geom.nat, nsp = geom.nsp;
  long npair = 6*nat;   // 6 symmetric Cartesian pairs per atom

  // d2V(G) = -G_i G_j vloc_sp(|G|) e^{-iG.tau_ka}  on the dense grid (q=0).
  // Create the FFT plan BEFORE filling d2vG (cf. build_dvloc_ion).
  nda::array<ComplexType,4> d2vG(npair, NX, NY, NZ);
  math::nda::fft<true> F(d2vG);
  d2vG() = ComplexType(0.0);
  std::vector<double> vGsp(nsp);
  for(long ix=0; ix<NX; ++ix) {
    long m0 = (ix < (NX+1)/2) ? ix : ix-NX;
    for(long iy=0; iy<NY; ++iy) {
      long m1 = (iy < (NY+1)/2) ? iy : iy-NY;
      for(long iz=0; iz<NZ; ++iz) {
        long m2 = (iz < (NZ+1)/2) ? iz : iz-NZ;
        double Gc[3];
        for(int d=0; d<3; ++d)
          Gc[d] = double(m0)*recvv(0,d) + double(m1)*recvv(1,d) + double(m2)*recvv(2,d);
        double Gm = std::sqrt(Gc[0]*Gc[0]+Gc[1]*Gc[1]+Gc[2]*Gc[2]);
        for(long it=0; it<nsp; ++it) vGsp[it] = vloc_of_g(vsp[it], Gm, Omega);
        for(long ka=0; ka<nat; ++ka) {
          double ph = -(Gc[0]*tau(ka,0)+Gc[1]*tau(ka,1)+Gc[2]*tau(ka,2));
          ComplexType sf(std::cos(ph), std::sin(ph));
          ComplexType vsf = vGsp[aid(ka)] * sf;
          for(int p=0; p<6; ++p)
            d2vG(6*ka+p, ix, iy, iz) = -Gc[d2_pair_i[p]]*Gc[d2_pair_j[p]]*vsf;
        }
      }
    }
  }

  // G -> r (unnormalized inverse FFT == numpy ifftn * nnr), batched over fields
  F.backward(d2vG);

  // flatten to (6*nat, nnr)
  nda::array<ComplexType,2> d2v(npair, nnr);
  auto d2vG2 = nda::reshape(d2vG, std::array<long,2>{npair, nnr});
  for(long m=0;m<npair;++m)
    for(long r=0;r<nnr;++r) d2v(m,r) = d2vG2(m,r);
  return d2v;
}

// explicit template instantiations
template void pseudopot::eph_projector_overlaps(mf::MF &, nda::array<ComplexType,5>&,
                                                nda::array<ComplexType,5>*);
template auto pseudopot::eph_vertex_nonlocal(mf::MF &, nda::array_const_view<double,1>, std::vector<long> const&)
    -> nda::array<ComplexType,5>;
template auto pseudopot::eph_vertex_nonlocal_from_fullbz(mf::MF &, nda::array_const_view<double,1>, std::vector<long> const&)
    -> nda::array<ComplexType,5>;
template auto pseudopot::eph_vertex_nonlocal_d2(mf::MF &)
    -> nda::array<ComplexType,7>;
template auto pseudopot::build_dvloc_ion(mf::MF &, nda::array_const_view<double,1>)
    -> nda::array<ComplexType,2>;
template auto pseudopot::build_d2vloc_ion(mf::MF &)
    -> nda::array<ComplexType,2>;

} // namespace hamilt
