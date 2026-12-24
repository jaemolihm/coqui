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

#include <set>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <memory>
#include <filesystem>
#include <unordered_map>

#include "configuration.hpp"
#include "IO/AppAbort.hpp"
#include "IO/app_loggers.h"
#include "utilities/check.hpp"
#include "utilities/concepts.hpp"
#include "utilities/kpoint_utils.hpp"
#include "utilities/lr_utils.hpp"

#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"

#include "h5/h5.hpp"
#include "nda/nda.hpp"
#include "nda/h5.hpp"
#include "nda/blas.hpp"
#include "nda/linalg.hpp"
#include "numerics/nda_functions.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/distributed_array/nda_utils.hpp"
#include "numerics/shared_array/nda.hpp"
#include "grids/g_grids.hpp"
#include "mean_field/MF.hpp"
#include "mean_field/band_matrix_h5.hpp"
#include "mean_field/distributed_orbital_readers.hpp"
#include "hamiltonian/pseudo/pseudopot.h"
#include "hamiltonian/one_body_hamiltonian.hpp"
#include "itertools/itertools.hpp"

#include "orbitals/orbital_augmenter.h"

// δψ HDF5 reader (header-only, methods::detail): read_Deltapsi_k is a
// self-contained inline helper, and the deltapsi file format (MillerIndices +
// interleaved evc) is identical to the LR δψ files.
#include "methods/ERI/lr_psi_io.hpp"

namespace orbitals
{

using boost::mpi3::communicator;
using memory::darray_t;
using memory::host_array;

momentum_augmenter::momentum_augmenter(mf::MF& mf, std::vector<int> dirs)
  : _dirs(std::move(dirs))
{
  if(_dirs.empty()) _dirs = {0,1,2};
  for(int d : _dirs)
    utils::check(d >= 0 and d <= 2,
                 "momentum_augmenter: direction {} out of range (expected 0,1,2).", d);
  auto const& wfc_g = *mf.wfc_truncated_grid();
  long ngm = wfc_g.size();
  _miller = nda::array<int,2>(ngm,3);
  utils::generate_miller_index(wfc_g.gv_to_fft(), _miller, wfc_g.mesh());
  _recv = mf.recv();
  _kcart = mf.kpts_ibz();
  utils::check(_kcart.extent(0) == mf.nkpts_ibz() and _kcart.extent(1) == 3,
               "momentum_augmenter: kpts_ibz shape mismatch.");
}

void momentum_augmenter::generate_raw(int ispin, int ik, long g0,
                                      nda::array_const_view<ComplexType,2> psi_base,
                                      nda::array_view<ComplexType,2> raw_out) const
{
  (void) ispin;
  long nbnd_aug = psi_base.shape(0);
  long ng_loc = psi_base.shape(1);
  utils::check(g0 >= 0 and g0 + ng_loc <= _miller.shape(0),
               "momentum_augmenter: G slice [{},{}) out of range (ngm {}).",
               g0, g0+ng_loc, _miller.shape(0));
  long n_dir = long(_dirs.size());
  utils::check(raw_out.shape(0) == n_dir*nbnd_aug and raw_out.shape(1) == ng_loc,
               "momentum_augmenter: raw_out shape mismatch.");
  // Channel c indexes the selected directions (compact); alpha is the actual
  // Cartesian direction _dirs[c]. Raw states of band b for channel c are placed
  // at row c*nbnd_aug + b (matching add_augmentation's layout).
  for(long c=0; c<n_dir; ++c) {
    int alpha = _dirs[c];
    for(long ig=0; ig<ng_loc; ++ig) {
      long g = g0 + ig;
      double kpG = _kcart(ik,alpha)
                 + double(_miller(g,0)) * _recv(0,alpha)
                 + double(_miller(g,1)) * _recv(1,alpha)
                 + double(_miller(g,2)) * _recv(2,alpha);
      for(long b=0; b<nbnd_aug; ++b)
        raw_out(c*nbnd_aug + b, ig) = kpG * psi_base(b, ig);
    }
  }
}

std::shared_ptr<orbital_augmenter_t> make_augmenter(mf::MF& mf, ptree const& pt,
                                                    std::vector<int> const& dirs)
{
  auto type = io::get_value_with_default<std::string>(pt, "type", "momentum");
  io::tolower(type);
  if(type == "momentum") {
    return std::make_shared<momentum_augmenter>(mf, dirs);
  } else if(type == "dpsi") {
    APP_ABORT("make_augmenter: augment type 'dpsi' not implemented yet.");
  } else {
    APP_ABORT("make_augmenter: unknown augment type '{}'. Valid: 'momentum'.", type);
  }
  return nullptr;
}

namespace {

// True if the singular values s_hi >= s_lo are one multiplet: relative gap below aug_multiplet_rel_gap_tol.
// Used by orthonormalize_augmentation for the multiplet-closed cut and the per-multiplet fit weight.
bool same_multiplet(double s_hi, double s_lo) { return s_hi - s_lo < aug_multiplet_rel_gap_tol * s_hi; }

} // anonymous namespace

template<MEMORY_SPACE MEM, utils::Communicator comm_t>
auto orthonormalize_augmentation(
                    darray_t<memory::array<MEM, ComplexType, 4>, comm_t>& psi_orig,
                    darray_t<memory::array<MEM, ComplexType, 4>, comm_t>& raw_aug,
                    double epstol, bool closed_cut, nda::array<int, 1> const& n_orig_k)
  -> std::tuple<darray_t<memory::array<MEM, ComplexType, 4>, comm_t>,
                nda::array<double, 3>, nda::array<int, 1>>
{
  using larray = memory::array<MEM, ComplexType, 4>;
  decltype(nda::range::all) all;
  auto comm = psi_orig.communicator();

  long nspin_tot = psi_orig.global_shape()[0];
  long nkpts_tot = psi_orig.global_shape()[1];
  long nbnd      = psi_orig.global_shape()[2];
  long n_raw     = raw_aug.global_shape()[2];
  long ngm       = psi_orig.global_shape()[3];

  utils::check(psi_orig.grid()[2]==1 and raw_aug.grid()[2]==1,
               "orthonormalize_augmentation: band distribution not supported.");
  utils::check(raw_aug.global_shape()[0]==nspin_tot and raw_aug.global_shape()[1]==nkpts_tot
               and raw_aug.global_shape()[3]==ngm, "orthonormalize_augmentation: shape mismatch.");
  utils::check(psi_orig.grid()==raw_aug.grid(), "orthonormalize_augmentation: grid mismatch.");
  utils::check(psi_orig.local_range(3)==raw_aug.local_range(3),
               "orthonormalize_augmentation: G-range mismatch.");
  utils::check(n_raw>0 and nbnd>0, "orthonormalize_augmentation: empty input.");
  utils::check(n_orig_k.size() == 0 or n_orig_k.size() == nkpts_tot,
               "orthonormalize_augmentation: n_orig_k has {} entries for {} k-points.", n_orig_k.size(), nkpts_tot);
  // original bands per k: the leading M(k) rows of psi_orig, whose other rows are zero
  nda::array<long, 1> M_k(nkpts_tot);
  for(long ik=0; ik<nkpts_tot; ++ik) M_k(ik) = (n_orig_k.size() == 0) ? nbnd : long(n_orig_k(ik));

  long color = psi_orig.origin()[0]*nkpts_tot + psi_orig.origin()[1];
  auto k_comm = comm->split(color, comm->rank());

  auto s_range = psi_orig.local_range(0);
  auto k_range = psi_orig.local_range(1);
  long ns = s_range.size();
  long nk = k_range.size();

  auto orig_all = psi_orig.local();   // (ns, nk, nbnd, ng_loc)
  auto aug_all  = raw_aug.local();    // (ns, nk, n_raw, ng_loc)

  // pass 1: project against originals, form residual overlap, diagonalize
  std::vector<nda::array<ComplexType,2>> Vs;  // eigenvectors as rows, per local (is,ik)
  std::vector<nda::array<double,1>>      Es;   // eigenvalues (ascending), per local (is,ik)
  Vs.reserve(ns*nk); Es.reserve(ns*nk);

  nda::array<ComplexType,2> P0(n_raw, nbnd);
  nda::array<ComplexType,2> S1(n_raw, n_raw);
  long n_aug_max = 0;

  for(long is=0; is<ns; ++is) {
    for(long ik=0; ik<nk; ++ik) {
      auto orig_loc = orig_all(is,ik,all,all);   // (nbnd, ng_loc)
      auto aug_loc  = aug_all(is,ik,all,all);      // (n_raw, ng_loc)

      // projection coefficients P0[j,b] = Σ_G aug(j,G) conj(orig(b,G))
      nda::blas::gemm(aug_loc, nda::dagger(orig_loc), P0);
      k_comm.all_reduce_in_place_n(P0.data(), P0.size(), std::plus<>{});
      // A⊥ = aug - P0·orig   (overwrite aug_loc, local slice)
      nda::blas::gemm(ComplexType(-1.0), P0, orig_loc, ComplexType(1.0), aug_loc);

      // residual overlap S1[i,j] = Σ_G A⊥(i) conj(A⊥(j))
      nda::blas::gemm(aug_loc, nda::dagger(aug_loc), S1);
      k_comm.all_reduce_in_place_n(S1.data(), S1.size(), std::plus<>{});

      // diagonalize the true overlap transpose(S1) on one rank, broadcast result
      nda::array<double,1> v(n_raw);
      v() = 0.0;
      if(k_comm.rank()==0) {
        auto v_d = nda::linalg::detail::_eigen_element_impl(nda::transpose(S1),'V');
        v = nda::to_host(v_d);
      }
      k_comm.broadcast_n(S1.data(), S1.size(), 0);
      k_comm.broadcast_n(v.data(), v.size(), 0);

      // s = sqrt(lambda) is the singular value of the residual block; epstol
      // thresholds s (dimensionless once raw states are dtau_step-scaled)
      long cnt = 0;
      for(long i=0;i<n_raw;++i) if(v(i) >= epstol*epstol) ++cnt;
      n_aug_max = std::max(n_aug_max, cnt);
      Vs.push_back(S1);
      Es.push_back(v);
    }
  }

  n_aug_max = comm->all_reduce_value(n_aug_max, boost::mpi3::max<>{});
  utils::check(n_aug_max<=n_raw, "orthonormalize_augmentation: n_aug_max>n_raw (logic error).");
  // full singular-value spectrum, replicated on every rank: each (s,k) block is
  // filled by the root of its k-pool and summed. Es holds eigenvalues lambda in
  // ascending order; store s = sqrt(lambda) in descending order.
  auto sv_all = nda::array<double,3>::zeros({nspin_tot, nkpts_tot, n_raw});
  {
    long isk = 0;
    for(long is=0; is<ns; ++is) {
      for(long ik=0; ik<nk; ++ik, ++isk) {
        if(k_comm.rank() != 0) continue;
        auto const& v = Es[isk];
        for(long i=0; i<n_raw; ++i)
          sv_all(s_range.first()+is, k_range.first()+ik, i) = std::sqrt(std::max(v(n_raw-1-i), 0.0));
      }
    }
    comm->all_reduce_in_place_n(sv_all.data(), sv_all.size(), std::plus<>{});
  }

  // augmentation states kept per k: n_aug_max (the largest count above epstol) everywhere, or with closed_cut a
  // per-k cut that keeps multiplets of s whole
  nda::array<long,1> n_aug_k(nkpts_tot);
  n_aug_k() = n_aug_max;
  if(closed_cut) {
    // 1. cnt = #(s >= epstol); move the cut down while it falls inside a multiplet of s
    for(long ik=0; ik<nkpts_tot; ++ik) {
      auto s = sv_all(0, ik, nda::range::all);   // descending
      long cnt = std::count_if(s.begin(), s.end(), [epstol](double x) { return x >= epstol; });
      while(cnt > 0 and cnt < n_raw and same_multiplet(s(cnt-1), s(cnt))) --cnt;
      n_aug_k(ik) = cnt;
      app_log(2, "  Basis augmentation: k index {} keeps {} original bands and {} augmentation states "
                 "(multiplet-closed cuts).", ik, M_k(ik), cnt);
    }
    // 2. the largest count
    n_aug_max = *std::max_element(n_aug_k.begin(), n_aug_k.end());
  }
  app_log(2, "  Basis augmentation: raw states/k = {}, augmentation states kept per k in [{}, {}], "
             "epstol (singular value) = {:.3e}", n_raw, *std::min_element(n_aug_k.begin(), n_aug_k.end()),
          n_aug_max, epstol);
  if(n_aug_max == 0 and comm->root())
    app_warning("Basis augmentation: no states above epstol={:.3e}; returning the "
                "un-augmented basis ({} bands).", epstol, nbnd);
  // active bands per k, [originals M(k) | augmentation], and the array size; slots above are zero
  nda::array<int,1> nbnd_k_ibz(nkpts_tot);
  for(long ik=0; ik<nkpts_tot; ++ik) nbnd_k_ibz(ik) = int(M_k(ik) + n_aug_k(ik));
  long nbnd_tot = *std::max_element(nbnd_k_ibz.begin(), nbnd_k_ibz.end());
  {
    auto sv_line = [&](long is, long ik) {
      std::string line;
      for(long i=0; i<n_raw; ++i) {
        if(i == n_aug_k(ik)) line += " |";
        line += fmt::format(" {:.3e}", sv_all(is,ik,i));
      }
      return line;
    };
    app_log(2, "  Singular values (descending, '|' marks the kept/discarded cut):");
    app_log(2, "    is=0 ik=0:{}", sv_line(0,0));
    for(long is=0; is<nspin_tot; ++is)
      for(long ik=0; ik<nkpts_tot; ++ik) {
        if(is==0 and ik==0) continue;
        app_log(3, "    is={} ik={}:{}", is, ik, sv_line(is,ik));
      }
  }

  // per-band THC fit weights: 1 for the originals, min(s,1) for the kept augmentation states (averaged over each
  // multiplet of s if closed_cut; band M(k)+r pairs with the r-th smallest kept s), padded_band_weight above
  auto weights = nda::array<double,3>::zeros({nspin_tot, nkpts_tot, nbnd_tot});
  for(long is=0; is<nspin_tot; ++is)
    for(long ik=0; ik<nkpts_tot; ++ik) {
      long cnt = n_aug_k(ik), M = M_k(ik);
      weights(is, ik, nda::range(0,M)) = 1.0;
      // [i, j) = one multiplet of the descending singular values (a single value without closed_cut)
      for(long i=0, j=0; i<cnt; i=j) {
        double w = 0.0;
        for(j=i; j<cnt and (j==i or (closed_cut and same_multiplet(sv_all(is,ik,j-1), sv_all(is,ik,j)))); ++j)
          w += std::min(sv_all(is,ik,j), 1.0);
        for(long l=i; l<j; ++l) weights(is, ik, M + cnt-1-l) = w / double(j-i);
      }
      for(long b=M+cnt; b<nbnd_tot; ++b) weights(is, ik, b) = padded_band_weight;
    }

  // pass 2: assemble [originals | augmentation | zeros]
  auto psi_out = math::nda::make_distributed_array<larray>(*comm, psi_orig.grid(),
      {nspin_tot, nkpts_tot, nbnd_tot, ngm},
      {psi_orig.block_size()[0], psi_orig.block_size()[1], nbnd_tot, psi_orig.block_size()[3]});
  auto out_all = psi_out.local();

  nda::array<ComplexType,2> R(n_aug_max, n_raw);
  long isk = 0;
  for(long is=0; is<ns; ++is) {
    for(long ik=0; ik<nk; ++ik, ++isk) {
      auto orig_loc = orig_all(is,ik,all,all);
      auto aug_loc  = aug_all(is,ik,all,all);   // residual A⊥ (local slice)
      long M = M_k(k_range.first()+ik), cnt = n_aug_k(k_range.first()+ik);
      out_all(is,ik,all,all) = ComplexType(0.0);
      out_all(is,ik,nda::range(0,M),all) = orig_loc(nda::range(0,M),all);
      if(cnt == 0) continue;
      auto const& V = Vs[isk];
      auto const& v = Es[isk];
      for(long r=0;r<cnt;++r) {
        long src = n_raw - cnt + r;   // largest eigenvalues are last
        double lam = v(src);
        if(lam < 1e-10) {
          if(closed_cut) { // A null vector would enter the basis: abort
            utils::check(false, "Basis augmentation: epstol = {:.3e} keeps a null vector (overlap eigenvalue "
                         "{:.3e} < 1e-10) at spin {}, deposit k index {}. Raise epstol.", epstol, lam,
                         s_range.first()+is, k_range.first()+ik);
          } else if(comm->root()) { // Warn only
            app_warning("Basis augmentation: retaining near-null vector (overlap eigenvalue "
                        "{:.3e} < 1e-10). Consider lowering nbnd_aug or raising epstol.", lam);
          }
        }
        double inv = 1.0/std::sqrt(std::max(lam, 1e-300));
        for(long j=0;j<n_raw;++j) R(r,j) = V(src,j)*inv;
      }
      nda::blas::gemm(R(nda::range(0,cnt),all), aug_loc, out_all(is,ik,nda::range(M,M+cnt),all));
    }
  }
  comm->barrier();
  return std::make_tuple(std::move(psi_out), std::move(weights), std::move(nbnd_k_ibz));
}

template<MEMORY_SPACE MEM, utils::Communicator comm_t>
auto rayleigh_eigvals(mf::MF& mf,
                    darray_t<memory::array<MEM, ComplexType, 4>, comm_t>& psi)
  -> nda::array<double, 3>
{
  // Kinetic-energy diagonal <phi_i|T|phi_i> = sum_G 0.5*|k+G|^2 |phi_i(G)|^2 on the
  // 'w' truncated-G grid. This is a placeholder seed, not the basis's eigenvalues: it
  // exists only to give build_ks_matrix_ibz's provisional h5 an eigval of the right
  // shape so a pseudopotential can be rebuilt from it. Every augmented basis that is
  // actually emitted stores Re[H_KS(i,i)] instead, and nothing in the H0 / V_Hxc build
  // reads eigval, so only the shape matters here. The full <phi|H0|phi> cannot be
  // formed at this point because the base MF's pseudopotential is sized for the
  // original band count.
  auto comm = psi.communicator();
  long nspin_tot = psi.global_shape()[0];
  long nkpts_tot = psi.global_shape()[1];
  long nbnd_tot  = psi.global_shape()[2];

  auto const& wfc_g = *mf.wfc_truncated_grid();
  long ngm = wfc_g.size();
  nda::array<int,2> miller(ngm,3);
  utils::generate_miller_index(wfc_g.gv_to_fft(), miller, wfc_g.mesh());
  auto recv = mf.recv();          // (3,3) reciprocal vectors, recv(i,:) = i-th (Cartesian)
  auto kpts = mf.kpts_ibz();      // (nkpts_ibz,3) Cartesian; psi is over the IBZ
  utils::check(kpts.extent(0) >= nkpts_tot,
               "rayleigh_eigvals: kpts_ibz has {} < {} k-points.", kpts.extent(0), nkpts_tot);

  long g0 = psi.local_range(3).first();
  long ngloc = psi.local_shape()[3];
  auto s_range = psi.local_range(0);
  auto k_range = psi.local_range(1);
  auto ploc = psi.local();

  auto eig = nda::array<double,3>::zeros({nspin_tot, nkpts_tot, nbnd_tot});
  for(auto [is,s] : itertools::enumerate(s_range)) {
    for(auto [ik,k] : itertools::enumerate(k_range)) {
      for(long ig=0; ig<ngloc; ++ig) {
        long g = g0 + ig;
        double kx = kpts(k,0) + miller(g,0)*recv(0,0) + miller(g,1)*recv(1,0) + miller(g,2)*recv(2,0);
        double ky = kpts(k,1) + miller(g,0)*recv(0,1) + miller(g,1)*recv(1,1) + miller(g,2)*recv(2,1);
        double kz = kpts(k,2) + miller(g,0)*recv(0,2) + miller(g,1)*recv(1,2) + miller(g,2)*recv(2,2);
        double t = 0.5*(kx*kx + ky*ky + kz*kz);
        for(long b=0; b<nbnd_tot; ++b) {
          auto c = ploc(is,ik,b,ig);
          eig(s,k,b) += t*(std::real(c)*std::real(c) + std::imag(c)*std::imag(c));
        }
      }
    }
  }
  comm->all_reduce_in_place_n(eig.data(), eig.size(), std::plus<>{});
  return eig;
}

using sArray_4d_t = math::shm::shared_array<nda::array_view<ComplexType,4>>;

// Build the DFT Kohn-Sham matrix of the augmented basis,
//   H_KS(i,j) = <phi_i|H0|phi_j> + <phi_i|V_H + V_xc|phi_j>,
// evaluated in the augmented basis. Returns the KS diagonal eps_i = Re[H_KS(i,i)] over
// the IBZ, (nspin, nkpts_ibz, norb), on all ranks together with the hermitized matrix
// itself, (nspin, nkpts_ibz, norb, norb), present on every node. The matrix is the only
// valid one-body seed of a non-eigen basis, so a parent whose DFT V_Hxc is unavailable
// -- a meta-GGA/hybrid functional (no multiplicative V_xc) or a QE-xml parent (no
// exported vxc_with_nlcc) -- is refused, and the provisional h5 removed, rather than
// written out unusable. Requires a provisional write of the augmented h5 (`fn`) so a
// pseudopot for the augmented band count and the augmented orbitals can be read back;
// V_Hxc = svsc - svloc then follows from that pseudopot. (Hybrid functionals have no
// reliable exported signal yet and are not detected -- a known gap.)
template<class DArr>
std::pair<nda::array<double,3>, sArray_4d_t>
build_ks_matrix_ibz(mf::MF& mf, std::string const& fn, DArr const& psi,
                    nda::array<double,3> const& band_weights,
                    nda::array<double,3> const& kinetic_eig_ibz,
                    std::string const& augment_type,
                    nda::array<int,1> const& nbnd_k_ibz = {},
                    nda::array<int,1> const& nbnd_orig_k_ibz = {},
                    int nbnd_mf = -1)
{
  // Provisional write: build the augmented h5 with the kinetic seed so its pseudopot
  // (rebuilt for the augmented band count) and orbitals can be read back. The caller
  // then writes the h5 a second time with the KS seed -- this double write is
  // intentional: the pseudopot can only be rebuilt from the augmented h5, and
  // augmentation is a one-time setup step, so the extra write is acceptable.
  // no H_KS yet -- that is what this function is about to build
  auto aug_mf = mf::MF(mf::bdft::bdft_readonly(mf, fn, psi, kinetic_eig_ibz,
                                               augment_type, band_weights, nullptr, nbnd_k_ibz,
                                               nbnd_orig_k_ibz, nbnd_mf));
  auto psp = hamilt::make_pseudopot(aug_mf);
  if (not psp->has_local_vhxc()) {
    // What sits at `fn` is a complete-looking augmented basis carrying no H_KS_skij --
    // exactly the artifact an augmented basis must never be. Drop it before aborting.
    // has_local_vhxc() is rank-uniform, so every rank reaches this and then aborts.
    if (aug_mf.mpi()->comm.root()) std::filesystem::remove(fn);
    aug_mf.mpi()->comm.barrier();
    utils::check(false,
                 "Basis augmentation: the parent mean field ({} input, outdir '{}', "
                 "prefix '{}') exports no multiplicative DFT V_xc "
                 "(no Hamiltonian/*/vxc_with_nlcc), so the augmented Kohn-Sham matrix "
                 "cannot be built. An augmented basis is unusable without that matrix, "
                 "so the augmentation is refused and the partially written '{}' has been "
                 "removed. Expected for a QE-xml parent -- re-export it through the h5 "
                 "route -- and for a meta-GGA functional.",
                 mf.input_file_type() == mf::xml_input_type ? "QE xml" : "h5",
                 mf.outdir(), mf.prefix(), fn);
  }

  auto& mpi = *aug_mf.mpi();
  long nspin = aug_mf.nspin();
  long nkpts_ibz = aug_mf.nkpts_ibz();
  long norb = aug_mf.nbnd();
  using array_view_4d_t = nda::array_view<ComplexType,4>;

  // H_KS = H0 + V_Hxc in the augmented basis, assembled in place.
  auto sH_KS = math::shm::make_shared_array<array_view_4d_t>(mpi, {nspin, nkpts_ibz, norb, norb});
  hamilt::set_H0(aug_mf, psp.get(), sH_KS);

  auto dVHxc = hamilt::V_Hxc_aug<HOST_MEMORY>(aug_mf, mpi.comm, psp.get());
  auto sVHxc = math::shm::make_shared_array<array_view_4d_t>(mpi, {nspin, nkpts_ibz, norb, norb});
  math::nda::gather_to_shm(dVHxc, sVHxc);
  mpi.comm.barrier();

  // H <- (H + H^dag)/2: set_H0 is not hermitized and gen_V_Hxc_aug is hermitian
  // only to round-off, while every consumer of the stored matrix (update_MOs'
  // hermitian generalized eigensolver, update_G) reads a single triangle. The
  // discarded part bounds the V_Hxc projection error, so it is reported here --
  // once stored, the matrix is hermitian and the asymmetry is unmeasurable.
  auto all = nda::range::all;
  double diff2 = 0.0, tot2 = 0.0;
  if (sH_KS.node_comm()->root()) {
    auto H = sH_KS.local();
    H += sVHxc.local();
    for (long s = 0; s < nspin; ++s)
      for (long k = 0; k < nkpts_ibz; ++k) {
        nda::array<ComplexType,2> H0k = H(s,k,all,all);
        H(s,k,all,all) = 0.5*(H0k + nda::dagger(H0k));
        diff2 += std::pow(nda::frobenius_norm(H(s,k,all,all) - H0k), 2);
        tot2  += std::pow(nda::frobenius_norm(H0k), 2);
      }
  }
  sH_KS.node_sync();
  mpi.comm.broadcast_n(&diff2, 1, 0);
  mpi.comm.broadcast_n(&tot2, 1, 0);
  app_log(2, "  - H_KS change from hermitization: ||H_herm - H||/||H|| = {:.3e}",
          (tot2 > 0.0) ? std::sqrt(diff2/tot2) : 0.0);

  auto ks_eig_ibz = nda::array<double,3>::zeros({nspin, nkpts_ibz, norb});
  if (mpi.comm.root()) {
    auto H = sH_KS.local();
    for (long s = 0; s < nspin; ++s)
      for (long k = 0; k < nkpts_ibz; ++k)
        for (long i = 0; i < norb; ++i)
          ks_eig_ibz(s,k,i) = std::real(H(s,k,i,i));
  }
  mpi.comm.broadcast_n(ks_eig_ibz.data(), ks_eig_ibz.size(), 0);
  return std::make_pair(std::move(ks_eig_ibz), std::move(sH_KS));
}

template<MEMORY_SPACE MEM>
mf::MF add_augmentation(mf::MF& mf, std::string fn,
                        std::shared_ptr<orbital_augmenter_t> augmenter,
                        long nbnd_aug, double epstol, double dtau_step)
{
  using larray = typename memory::array<MEM,ComplexType,4>;
  decltype(nda::range::all) all;

  auto& mpi = *mf.mpi();
  long nspin = mf.nspin();
  long nspin_in_basis = mf.nspin_in_basis();
  long nkpts_ibz = mf.nkpts_ibz();
  long nbnd = mf.nbnd();
  long ngm = mf.wfc_truncated_grid()->size();

  utils::check(nspin == nspin_in_basis,
               "add_augmentation: nspin_in_basis != nspin not supported yet.");
  // generate_raw carries no polarization axis, and the augment writer sizes eigval
  // as (nspin, nkpts, norb) while the reader expects npol*nbnd -- the two
  // conventions only agree at npol == 1.
  utils::check(mf.npol() == 1,
               "add_augmentation: only npol == 1 is supported, got npol = {}.", mf.npol());
  utils::check(dtau_step > 0.0, "add_augmentation: dtau_step must be > 0, got {}.", dtau_step);
  if(nbnd_aug < 0 or nbnd_aug > nbnd) nbnd_aug = nbnd;
  // Source window [0, R(k)) of the bands the augmenter transforms. With keep_multiplets it holds whole multiplets:
  // moved up to the next gap of the base eigenvalues, within the nbnd_k(k) active bands. Rows n >= R(k) are zero.
  bool const closed = mf.keep_multiplets();
  nda::array<long,1> R_k(nkpts_ibz);
  R_k() = nbnd_aug;
  if(closed and nbnd_aug > 0) {
    auto eig = mf.eigval();
    for(long ik=0; ik<nkpts_ibz; ++ik) {
      long nb_k = mf.nbnd_k(int(ik));
      R_k(ik) = utils::degenerate_gap_up(eig(0,ik,nda::range(nb_k)), std::min(nbnd_aug, nb_k));
    }
    nbnd_aug = *std::max_element(R_k.begin(), R_k.end());
  }
  int n_raw_per = augmenter->n_raw_per_band();
  long n_raw = n_raw_per * nbnd_aug;

  app_log(2,"*****************************************************");
  app_log(2,"*               Basis augmentation:                 *");
  app_log(2,"*****************************************************");
  app_log(2,"  - file name of new BDFT system: {}", fn);
  app_log(2,"  - augmentation type           : {}", augmenter->type());
  app_log(2,"  - original bands (kept)       : {}", nbnd);
  app_log(2,"  - bands transformed (nbnd_aug): {}", nbnd_aug);
  app_log(2,"  - raw states per k            : {} ({} channels x {})", n_raw, n_raw_per, nbnd_aug);
  app_log(2,"  - dtau_step (bohr)            : {:.4e}", dtau_step);
  app_log(2,"  - singular-value cutoff       : {:.3e} (dimensionless, thresholds s)", epstol);
  // every active base band is an original at its k (nbnd_k(k) = nbnd without keep_multiplets)
  nda::array<int,1> M_k = mf.nbnd_k_ibz();

  /* 4d processor grid: {s, k, bnd, g}. Bands are not distributed. */
  std::array<long,4> pgrid;
  {
    long sz = mpi.comm.size();
    long pk = utils::find_proc_grid_max_npools(sz,nkpts_ibz,1.0);
    pgrid = {1,pk,1,sz/pk};
  }
  long gblk = std::max(1L, (ngm + pgrid[3] - 1)/pgrid[3]);
  std::array<long,4> bs_orig = {1,1,nbnd,gblk};
  std::array<long,4> bs_base = {1,1,nbnd_aug,gblk};
  std::array<long,4> bs_raw  = {1,1,n_raw,gblk};

  // originals (kept, orthonormal)
  auto psi_orig = mf::read_distributed_orbital_set<larray>(mf,mpi.comm,'w',pgrid,
                    {0,nspin},{0,nkpts_ibz},{0,nbnd},bs_orig);

  if(nbnd_aug == 0) {
    // No augmentation states: emit the original orbitals in the augmented bdft
    // format (DFT KS eigval seed + pseudopot, h0_source="compute") so a
    // zero-augmentation baseline runs through the same downstream pipeline. The
    // originals are true DFT eigenstates, so their KS diagonal reproduces the parent
    // eigenvalues.
    auto eig_ibz = rayleigh_eigvals<MEM>(mf, psi_orig);
    auto ks = build_ks_matrix_ibz(mf, fn, psi_orig, nda::array<double,3>{}, eig_ibz,
                                augmenter->type(), M_k, M_k, int(nbnd));
    auto H_KS = ks.second.local();
    return mf::MF(mf::bdft::bdft_readonly(mf, fn, psi_orig, ks.first, augmenter->type(),
                                          nda::array<double,3>{}, &H_KS, M_k, M_k, int(nbnd)));
  }

  // base block used to generate the raw augmentation states
  auto psi_base = mf::read_distributed_orbital_set<larray>(mf,mpi.comm,'w',pgrid,
                    {0,nspin},{0,nkpts_ibz},{0,nbnd_aug},bs_base);
  utils::check(psi_orig.local_range(3) == psi_base.local_range(3), "add_augmentation: G-range mismatch.");
  for(auto [ik,k] : itertools::enumerate(psi_base.local_range(1)))
    if(R_k(k) < nbnd_aug)   // nda cannot assign to a view with an empty axis
      psi_base.local()(all,ik,nda::range(R_k(k),nbnd_aug),all) = ComplexType(0.0);

  // raw (non-orthonormal) augmentation states, same grid/G-distribution
  auto raw_aug = math::nda::make_distributed_array<larray>(mpi.comm,pgrid,
                    {nspin,nkpts_ibz,n_raw,ngm},bs_raw);
  {
    long g0 = psi_base.local_range(3).first();
    auto base_loc = psi_base.local();
    auto raw_loc  = raw_aug.local();
    auto s_range  = psi_base.local_range(0);
    auto k_range  = psi_base.local_range(1);
    for(long is=0; is<s_range.size(); ++is)
      for(long ik=0; ik<k_range.size(); ++ik)
        augmenter->generate_raw(int(s_range.first()+is), int(k_range.first()+ik), g0,
                                base_loc(is,ik,all,all), raw_loc(is,ik,all,all));
    // raw states are dpsi/dtau (1/bohr); dtau_step (bohr) makes them
    // dimensionless displacement responses, setting the scale of the
    // singular values used for truncation and THC fit weights
    raw_aug.local() *= ComplexType(dtau_step);
  }

  // project against originals, SVD-truncate -> [originals | augmentation | zeros]
  auto [psi_full, band_weights, nbnd_k_ibz] = orthonormalize_augmentation<MEM>(psi_orig, raw_aug, epstol,
                                                                               closed, M_k);

  // DFT Kohn-Sham matrix seed for the (non-eigen) augmented basis.
  auto eig_ibz = rayleigh_eigvals<MEM>(mf, psi_full);
  auto ks = build_ks_matrix_ibz(mf, fn, psi_full, band_weights, eig_ibz, augmenter->type(), nbnd_k_ibz, M_k,
                                int(nbnd));
  auto H_KS = ks.second.local();
  return mf::MF(mf::bdft::bdft_readonly(mf, fn, psi_full, ks.first, augmenter->type(),
                                        band_weights, &H_KS, nbnd_k_ibz, M_k, int(nbnd)));
}

namespace {

// Screened e-ph vertex + eigenvalues + q-vector for one phonon iq, read from
// {elph_dir}/elph_bare.iq{iq}.h5. Everything is converted Ry→Ha on read. g_scr
// (the large array) is held in a node-shared window — the global root reads and
// decodes it, then it is broadcast once per node — so only one copy exists per
// node rather than one per rank (the vertex is identical across ranks). The
// small et_k/et_kq/xq are read on the root and broadcast to every rank.
struct elph_bare_data_t {
  math::shm::shared_array<nda::array_view<ComplexType,4>> g_scr;  // (nk,nmode,m,n) Ha
  nda::array<double,2>       et_k;   // (nk, N) Ha, e(n,k)
  nda::array<double,2>       et_kq;  // (nk, N) Ha, e(m,k+q)
  nda::array<double,2>       xk_cryst; // (nk, 3) k-points of the elph run, crystal coords
  nda::stack_array<double,3> xq;     // phonon wavevector, crystal coords
};

elph_bare_data_t read_elph_bare(
    utils::mpi_context_t<boost::mpi3::communicator,boost::mpi3::shared_communicator>& mpi_ctx,
    std::string const& elph_dir, long iq)
{
  constexpr double Ry2Ha = 0.5;
  std::string path = elph_dir + "/elph_bare.iq" + std::to_string(iq) + ".h5";

  // Dimensions (nk, nmode, N) from attributes: read on the global root and
  // broadcast, so only one rank opens the file (avoids an N-rank open on
  // shared filesystems), consistent with the et/xq broadcasts below.
  int nksqtot = 0, nmodes = 0, nbnd = 0;
  if(mpi_ctx.comm.root()) {
    h5::file f(path, 'r');
    h5::h5_read_attribute(f, "nksqtot", nksqtot);
    h5::h5_read_attribute(f, "nmodes",  nmodes);
    h5::h5_read_attribute(f, "nbnd",    nbnd);
  }
  mpi_ctx.comm.broadcast_n(&nksqtot, 1, 0);
  mpi_ctx.comm.broadcast_n(&nmodes,  1, 0);
  mpi_ctx.comm.broadcast_n(&nbnd,    1, 0);
  long nk = nksqtot, nm = nmodes, Nb = nbnd;

  auto g_scr = math::shm::make_shared_array<nda::array_view<ComplexType,4>>(
      mpi_ctx, {nk, nm, Nb, Nb});
  nda::array<double,2> et_k, et_kq, xk_cryst;
  nda::stack_array<double,3> xq;

  // Global root reads + decodes g_scr into its node's window and the small
  // et/xq arrays; node roots then broadcast g_scr across nodes.
  if(mpi_ctx.comm.root()) {
    h5::file f(path, 'r');
    // QE stores g_scr as (nk, nmode, n, 2*m): 3rd axis = KET band n (at k),
    // interleaved last axis = BRA band m (at k+q). Swap the band axes on read
    // (as qe_data.py does) so g_scr(ik,mode,m,n) = ⟨ψ_{m,k+q}|dV_scr|ψ_{n,k}⟩.
    nda::array<double,4> g_raw;
    nda::h5_read(f, "g_scr", g_raw);
    utils::check(g_raw.shape(0)==nk and g_raw.shape(1)==nm and g_raw.shape(2)==Nb
                 and g_raw.shape(3)==2*Nb,
                 "read_elph_bare: g_scr shape mismatch with attributes.");
    auto g = g_scr.local();
    for(long ik=0; ik<nk; ++ik)
      for(long im=0; im<nm; ++im)
        for(long m=0; m<Nb; ++m)      // bra band (k+q)
          for(long n=0; n<Nb; ++n)    // ket band (k)
            g(ik,im,m,n) = Ry2Ha * ComplexType{g_raw(ik,im,n,2*m),
                                                g_raw(ik,im,n,2*m+1)};

    nda::h5_read(f, "et_k",  et_k);   et_k()  *= Ry2Ha;
    nda::h5_read(f, "et_kq", et_kq);  et_kq() *= Ry2Ha;
    nda::h5_read(f, "xk_cryst", xk_cryst);
    utils::check(xk_cryst.shape(0) == nk and xk_cryst.shape(1) == 3,
                 "read_elph_bare: xk_cryst shape ({}, {}) != ({}, 3).",
                 xk_cryst.shape(0), xk_cryst.shape(1), nk);
    nda::array<double,1> xqr;
    nda::h5_read(f, "xq_cryst", xqr);
    utils::check(xqr.shape(0) == 3, "read_elph_bare: xq_cryst size {} != 3.", xqr.shape(0));
    xq(0)=xqr(0); xq(1)=xqr(1); xq(2)=xqr(2);
  } else {
    et_k  = nda::array<double,2>(nk, Nb);
    et_kq = nda::array<double,2>(nk, Nb);
    xk_cryst = nda::array<double,2>(nk, 3);
  }

  // g_scr: one broadcast per node (node roots), then intra-node ranks share it.
  if(g_scr.node_comm()->root())
    g_scr.internode_comm()->broadcast_n(g_scr.local().data(), g_scr.size(), 0);
  // et/xq are small: broadcast to every rank.
  mpi_ctx.comm.broadcast_n(et_k.data(),  et_k.size(),  0);
  mpi_ctx.comm.broadcast_n(et_kq.data(), et_kq.size(), 0);
  mpi_ctx.comm.broadcast_n(xk_cryst.data(), xk_cryst.size(), 0);
  mpi_ctx.comm.broadcast_n(xq.data(),    3,            0);
  mpi_ctx.comm.barrier();

  return elph_bare_data_t{std::move(g_scr), std::move(et_k), std::move(et_kq), std::move(xk_cryst), xq};
}

// The elph run must use the k list (and order) of the mean field, modulo G.
void check_elph_kpoints(elph_bare_data_t const& ed, nda::array<double,2> const& kpts_cr)
{
  long nk = kpts_cr.extent(0);
  utils::check(ed.xk_cryst.shape(0) == nk, "add_augmentation_dpsi: elph nk {} != nkpts_ibz {}.",
               ed.xk_cryst.shape(0), nk);
  for(long ik=0; ik<nk; ++ik)
    for(int d=0; d<3; ++d) {
      double dk = ed.xk_cryst(ik,d) - kpts_cr(ik,d);
      utils::check(std::abs(dk - std::round(dk)) < 1e-8,
                   "add_augmentation_dpsi: elph k-point {} = ({}, {}, {}) differs from the mean field's "
                   "({}, {}, {}) (crystal coords, mod G).", ik,
                   ed.xk_cryst(ik,0), ed.xk_cryst(ik,1), ed.xk_cryst(ik,2),
                   kpts_cr(ik,0), kpts_cr(ik,1), kpts_cr(ik,2));
    }
}

/**
 * The band count of the elph.x runs of iq_list: the nbnd attribute of elph_bare.iq*.h5, which QE's delta-psi is
 * orthogonalized against. add_augmentation_dpsi ends its buffer sum there. Aborts unless every iq has the same count.
 */
long read_elph_nbnd(utils::mpi_context_t<boost::mpi3::communicator,boost::mpi3::shared_communicator>& mpi,
                    std::string const& elph_dir, std::vector<long> const& iq_list)
{
  std::vector<int> nbnd(iq_list.size(), 0);
  if(mpi.comm.root())
    for(size_t i=0; i<iq_list.size(); ++i) {
      h5::file f(elph_dir + "/elph_bare.iq" + std::to_string(iq_list[i]) + ".h5", 'r');
      h5::h5_read_attribute(f, "nbnd", nbnd[i]);
    }
  mpi.comm.broadcast_n(nbnd.data(), nbnd.size(), 0);
  for(size_t i=1; i<iq_list.size(); ++i)
    utils::check(nbnd[i] == nbnd[0],
                 "add_augmentation_dpsi: the band count of the elph run differs between iq: {} at iq {}, {} at iq {}.",
                 nbnd[0], iq_list[0], nbnd[i], iq_list[i]);
  return nbnd[0];
}

/**
 * Bands [0, N_buf) of every IBZ k-point on the 'w' grid, distributed as pgrid {s, k, bnd = 1, g}, as stored in the
 * base file: unlike mf::read_distributed_orbital_set, bands the mean field does not activate (above nbnd, or zero
 * padded above nbnd_k) are returned too. add_augmentation_dpsi needs them for its buffer sum. Aborts when a band
 * is zero in the file, i.e. the file was written from a mean field with those bands already cut.
 */
template<class larray>
auto read_stored_bands(mf::MF& mf, std::array<long,4> pgrid, long N_buf, std::array<long,4> bsize)
{
  auto& mpi = *mf.mpi();
  long nspin = mf.nspin(), nkpts_ibz = mf.nkpts_ibz();
  // nothing to read past: the mean field activates every stored band
  if(N_buf == mf.nbnd() and not mf.has_padded_bands())
    return mf::read_distributed_orbital_set<larray>(mf,mpi.comm,'w',pgrid,{0,nspin},{0,nkpts_ibz},{0,N_buf},bsize);

  long ngm = mf.wfc_truncated_grid()->size();
  auto psi = math::nda::make_distributed_array<larray>(mpi.comm,pgrid,{nspin,nkpts_ibz,N_buf,ngm},bsize);
  nda::array<double,3> norm2(nspin,nkpts_ibz,N_buf);
  norm2() = 0.0;
  // 1. read the local k and G slices, the N_buf bands of each (s,k) at once
  nda::array<ComplexType,2> buf(N_buf, psi.local_range(3).size());
  for(auto [is,s] : itertools::enumerate(psi.local_range(0)))
    for(auto [ik,k] : itertools::enumerate(psi.local_range(1))) {
      mf.get_stored_orbital_set(int(s),int(k),nda::range(N_buf),buf(),psi.local_range(3));
      psi.local()(is,ik,nda::ellipsis{}) = buf;
      for(long m=0; m<N_buf; ++m)
        for(auto const& c : buf(m,nda::range::all)) norm2(s,k,m) += std::norm(c);
    }
  // 2. every stored band must be a real orbital
  mpi.comm.all_reduce_in_place_n(norm2.data(),norm2.size(),std::plus<>{});
  for(long s=0; s<nspin; ++s)
    for(long k=0; k<nkpts_ibz; ++k)
      for(long m=0; m<N_buf; ++m)
        utils::check(norm2(s,k,m) > 1e-8,
                     "add_augmentation_dpsi: band {} at k index {} is zero in the base file, which was written from a "
                     "mean field with cut bands; they cannot be recovered. Augment from the uncut base file.", m, k);
  return psi;
}

/**
 * Local row on the owned slice [g0, g0+ng_loc) of the 'w' grid for each plane wave of a per-k coefficient file
 * (δψ or r ψ), Miller indices shifted by G0; -1 if the plane wave is off the slice. fft2row maps an FFT-grid linear
 * index to the 'w' row.
 */
std::vector<long> wfc_local_rows(nda::array<int,2> const& miller, std::array<long,3> const& G0,
                                 nda::stack_array<long,3> const& mesh,
                                 std::unordered_map<long,long> const& fft2row, long g0, long ng_loc)
{
  long npw = miller.shape(0);
  std::vector<long> localrow(size_t(npw), -1);
  for(long ig=0; ig<npw; ++ig) {
    long n1=miller(ig,0)+G0[0], n2=miller(ig,1)+G0[1], n3=miller(ig,2)+G0[2];
    long m1=n1%mesh(0); if(m1<0)m1+=mesh(0);
    long m2=n2%mesh(1); if(m2<0)m2+=mesh(1);
    long m3=n3%mesh(2); if(m3<0)m3+=mesh(2);
    long lin=(m1*mesh(1)+m2)*mesh(2)+m3;
    auto it=fft2row.find(lin);
    if(it!=fft2row.end()) {
      long r=it->second;
      if(r>=g0 and r<g0+ng_loc) localrow[size_t(ig)] = r-g0;
    }
  }
  return localrow;
}

// out(local 'w' row) += band n of evc (interleaved re/im), with the rows of wfc_local_rows.
void add_scattered_band(nda::array<double,2> const& evc, long n, std::vector<long> const& localrow,
                        nda::array_view<ComplexType,1> out)
{
  for(long ig=0; ig<long(localrow.size()); ++ig) {
    long lr = localrow[size_t(ig)];
    if(lr >= 0)
      out(lr) += ComplexType{evc(n, 2*ig), evc(n, 2*ig+1)};
  }
}

// Sharp, continuous 1/x cutoff of the buffer denominators: 1/x for |x| > smearing, x/smearing^2 otherwise.
double buffer_reg(double dE, double smearing)
{
  return (std::abs(dE) > smearing) ? (1.0/dE) : (dE/(smearing*smearing));
}

/**
 * Velocity matrix <m|v_a|n> of the bands [0, N_buf), (nspin, nkpts_ibz, 3, N_buf, N_buf), one copy per node, for the
 * buffer sum of the r ψ states of add_augmentation_dpsi. Like read_stored_bands, and unlike MF::read_v0, it returns
 * the stored values of the bands the mean field does not activate (above nbnd, or padded above nbnd_k).
 */
auto read_stored_v0(mf::MF& mf, long N_buf)
{
  utils::check(mf.has_v0(),
               "add_augmentation_dpsi: nbnd_aug_rpsi > 0 needs the velocity matrix Orbitals/v0_skxij, which {} does "
               "not have. Add it with pw2coqui add_velocity.", mf.filename());
  auto sv0 = math::shm::make_shared_array<nda::array_view<ComplexType,5>>(
      *mf.mpi(), {mf.nspin(), mf.nkpts_ibz(), 3, N_buf, N_buf});
  if(mf.mpi()->node_comm.root()) {
    // MF::read_v0 handles every mean field that activates all N_buf bands (unfold views included)
    if(N_buf == mf.nbnd() and not mf.has_padded_bands()) {
      mf.read_v0(sv0.local());
    } else {
      nda::array<int,1> all_bands(mf.nkpts_ibz());
      all_bands() = int(N_buf);
      mf::read_band_matrix_dataset<5>(mf.filename(), "v0_skxij", sv0.local(), all_bands);
    }
  }
  sv0.node_sync();
  return sv0;
}

} // anonymous namespace

template<MEMORY_SPACE MEM>
mf::MF add_augmentation_dpsi(mf::MF& mf, std::string fn,
                             std::string deltapsi_dir, std::string elph_dir,
                             std::vector<long> const& iq_list, long nmodes_in,
                             std::vector<long> const& mode_list,
                             long nbnd_aug, long nbnd_mf,
                             double smearing, double epstol, double dtau_step,
                             long nbnd_aug_rpsi, double dk_step)
{
  using larray = typename memory::array<MEM,ComplexType,4>;
  decltype(nda::range::all) all;

  auto& mpi = *mf.mpi();
  long nspin = mf.nspin();
  long nspin_in_basis = mf.nspin_in_basis();
  long nkpts_ibz = mf.nkpts_ibz();
  long nkpts = mf.nkpts();
  long N = mf.nbnd();          // active band count of the base mean field
  // M = number of original bands kept in the augmented MF. Default (<=0 or >N)
  // keeps all N -> buffer range [M,N) is empty (dedicated-bundle behavior).
  long M = (nbnd_mf <= 0 or nbnd_mf > N) ? N : nbnd_mf;
  long ngm = mf.wfc_truncated_grid()->size();
  long natom = mf.number_of_atoms();
  long nmodes = (nmodes_in <= 0) ? 3*natom : nmodes_in;
  long nq = long(iq_list.size());

  // modes contributing raw states (1-based); empty selection = all nmodes
  std::vector<long> modes(mode_list);
  if(modes.empty()) {
    modes.resize(size_t(nmodes));
    for(long m=0; m<nmodes; ++m) modes[size_t(m)] = m+1;
  }
  for(auto m : modes)
    utils::check(m >= 1 and m <= nmodes,
                 "add_augmentation_dpsi: mode index {} outside [1, {}].", m, nmodes);
  long nmodes_sel = long(modes.size());

  utils::check(nspin == nspin_in_basis,
               "add_augmentation_dpsi: nspin_in_basis != nspin not supported yet.");
  // The elph eigenvalues/vertex read from elph_bare.iq*.h5 have no spin axis, so
  // the buffer-band correction would use the wrong dE/g_scr for a minority spin.
  utils::check(nspin == 1,
               "add_augmentation_dpsi: spin-polarized base MF (nspin==2) not "
               "supported; the elph data is spin-agnostic.");
  utils::check(mf.npol() == 1,
               "add_augmentation_dpsi: only npol==1 is supported.");
  // An IBZ base MF is rotated by the reader to the other star members (O_S δψ(k_ibz)), which spans
  // the δψ space of S·k_ibz only if every mode 1..3*natom is present exactly once; the q = Γ condition is checked
  // per iq below.
  {
    bool all_modes = (nmodes == 3*natom) and
                     (std::set<long>(modes.begin(), modes.end()).size() == size_t(3*natom)) and
                     (long(modes.size()) == 3*natom);   // all_modes: modes is a permutation of 1..3*natom
    utils::check(nkpts == nkpts_ibz or all_modes,
                 "add_augmentation_dpsi: an IBZ mean field (nkpts_ibz {} < nkpts {}) needs all {} modes, each once "
                 "(a mode subset is not invariant under the symmetry operations).",
                 nkpts_ibz, nkpts, 3*natom);
  }
  // With keep_multiplets (recorded in the base mean field) no cut may split a degenerate multiplet:
  // M(k) = the smallest gap >= M of the base eigenvalues (all nbnd_k(k) active bands if M keeps all N);
  // [M(k), N) is the buffer. Without it M(k) = M and the cuts are made as requested.
  bool closed = mf.keep_multiplets();
  nda::array<int,1> M_k(nkpts_ibz);
  M_k() = int(M);
  if(closed) {
    if(M < N) M_k = mf.closed_nbnd_k(M)(nda::range(nkpts_ibz));
    else M_k = mf.nbnd_k_ibz();
  }
  long M_max = *std::max_element(M_k.begin(), M_k.end());
  utils::check(nq > 0, "add_augmentation_dpsi: empty iq_list.");
  utils::check(dtau_step > 0.0, "add_augmentation_dpsi: dtau_step must be > 0, got {}.", dtau_step);
  utils::check(dk_step > 0.0, "add_augmentation_dpsi: dk_step must be > 0, got {}.", dk_step);

  // R = number of δψ bands used. -1 → all bands present in the first file;
  // 0 → no δψ states (baseline: originals in augmented bdft format, no file read).
  long R = nbnd_aug;
  long nbnd_file = 0;   // bands in the first δψ file
  if(nbnd_aug != 0) {
    std::string dprefix = deltapsi_dir + "/deltapsi_iq" + std::to_string(iq_list[0]) + "_mode1";
    nbnd_file = methods::detail::read_Deltapsi_k(dprefix, 0, mf.wfc_truncated_grid()->mesh()).nbnd;
    if(R < 0 or R > nbnd_file) R = nbnd_file;
  }
  // 1. Source window [0, R(k)) of δψ bands. closed: it holds whole multiplets, extended up to the next gap of
  //    the base eigenvalues and bounded by the nbnd_k(k) active bands; otherwise R(k) = R.
  //    Rows n >= R(k) of the raw array stay exactly zero.
  std::vector<long> R_k(size_t(nkpts_ibz), R);
  if(R > 0 and closed) {
    auto eig = mf.eigval();
    for(long ik=0; ik<nkpts_ibz; ++ik) {
      long nb_k = mf.nbnd_k(int(ik));
      R_k[size_t(ik)] = utils::degenerate_gap_up(eig(0,ik,nda::range(nb_k)), std::min(R, nb_k));
    }
  }
  // 2. The file must hold R(k) bands at every k (checked against the first file)
  for(long ik=0; ik<nkpts_ibz; ++ik)
    utils::check(R_k[size_t(ik)] <= nbnd_file,
                 "add_augmentation_dpsi: R(k) = {} at k index {} exceeds bands in δψ file ({}); lower nbnd_aug.",
                 R_k[size_t(ik)], ik, nbnd_file);
  long R_max = *std::max_element(R_k.begin(), R_k.end());   // row stride of the raw array per (iq, mode)
  long n_raw_per = nmodes_sel * nq;
  long n_dpsi = R_max * n_raw_per;

  // Source window [0, Rx(k)) of the r ψ bands (rpsi_dir{a} files), with the same rules as R(k)
  long Rx = nbnd_aug_rpsi;
  long nbnd_file_rpsi = 0;   // bands in the first r ψ file
  if(nbnd_aug_rpsi != 0) {
    nbnd_file_rpsi = methods::detail::read_Deltapsi_k(deltapsi_dir + "/rpsi_dir1", 0,
                                                      mf.wfc_truncated_grid()->mesh()).nbnd;
    if(Rx < 0 or Rx > nbnd_file_rpsi) Rx = nbnd_file_rpsi;
  }
  std::vector<long> Rx_k(size_t(nkpts_ibz), Rx);
  if(Rx > 0 and closed) {
    auto eig = mf.eigval();
    for(long ik=0; ik<nkpts_ibz; ++ik) {
      long nb_k = mf.nbnd_k(int(ik));
      Rx_k[size_t(ik)] = utils::degenerate_gap_up(eig(0,ik,nda::range(nb_k)), std::min(Rx, nb_k));
    }
  }
  for(long ik=0; ik<nkpts_ibz; ++ik)
    utils::check(Rx_k[size_t(ik)] <= nbnd_file_rpsi,
                 "add_augmentation_dpsi: Rx(k) = {} at k index {} exceeds bands in the r ψ file ({}); lower "
                 "nbnd_aug_rpsi.", Rx_k[size_t(ik)], ik, nbnd_file_rpsi);
  long Rx_max = *std::max_element(Rx_k.begin(), Rx_k.end());   // row stride of the r ψ states per direction
  long n_raw = n_dpsi + 3*Rx_max;   // raw rows: [δψ | r ψ]

  // 3. N_buf = the end of the buffer sum: the band count of the elph run, which δψ is orthogonalized against. The base
  //    file must hold these bands; bands above are not read. Originals and δψ source bands are bands of that run.
  //    Without augmentation states (R = Rx = 0) there is no buffer and only the originals are read.
  long N_buf = M_max;
  if(n_raw > 0) {
    N_buf = read_elph_nbnd(mpi, elph_dir, iq_list);
    utils::check(N_buf <= mf.nbnd_stored(),
                 "add_augmentation_dpsi: the elph run has {} bands, the base file stores only {}. The base mean field "
                 "must come from the nscf used for elph.x.", N_buf, mf.nbnd_stored());
    for(long ik=0; ik<nkpts_ibz; ++ik) {
      utils::check(M_k(ik) <= N_buf,
                   "add_augmentation_dpsi: M(k) = {} original bands at k index {} exceeds the {} bands of the elph run; "
                   "lower nbnd_mf.", M_k(ik), ik, N_buf);
      utils::check(R_k[size_t(ik)] <= N_buf,
                   "add_augmentation_dpsi: R(k) = {} source bands at k index {} exceeds the {} bands of the elph run; "
                   "lower nbnd_aug.", R_k[size_t(ik)], ik, N_buf);
      utils::check(Rx_k[size_t(ik)] <= N_buf,
                   "add_augmentation_dpsi: Rx(k) = {} source bands at k index {} exceeds the {} bands of the elph run; "
                   "lower nbnd_aug_rpsi.", Rx_k[size_t(ik)], ik, N_buf);
    }
  }

  app_log(2,"*****************************************************");
  app_log(2,"*            Basis augmentation (dpsi):             *");
  app_log(2,"*****************************************************");
  app_log(2,"  - file name of new BDFT system: {}", fn);
  app_log(2,"  - δψ directory                : {}", deltapsi_dir);
  app_log(2,"  - elph directory              : {}", elph_dir);
  app_log(2,"  - phonon iq list (size {})     : {}", nq, [&]{
            std::string s; for(auto q : iq_list) s += std::to_string(q)+" "; return s; }());
  app_log(2,"  - active bands (nbnd)         : {}", N);
  app_log(2,"  - bands of the base file      : {}", mf.nbnd_stored());
  app_log(2,"  - original bands kept (M)     : {}", M);
  app_log(2,"  - δψ bands used (R)           : {} (R_max = {})", R, R_max);
  app_log(2,"  - keep_multiplets (base)      : {}", closed);
  app_log(2,"  - modes per q                 : {} of {} ({})", nmodes_sel, nmodes, [&]{
            std::string s; for(auto m : modes) s += std::to_string(m)+" "; return s; }());
  app_log(2,"  - buffer bands m ∈ [M(k), {}) (elph band count): M(k) in [{}, {}]", N_buf,
          *std::min_element(M_k.begin(), M_k.end()), M_max);
  app_log(2,"  - buffer smearing (Ha)        : {:.4e}", smearing);
  app_log(2,"  - raw states per k            : {} ({} q·modes x R_max {} δψ + 3 x Rx_max {} r ψ)", n_raw, n_raw_per,
          R_max, Rx_max);
  for(long ik=0; ik<nkpts_ibz; ++ik)
    app_log(2,"  - R(k) at k index {} ({:.4f} {:.4f} {:.4f}): {}", ik, mf.kpts_crystal_ibz()(ik,0),
            mf.kpts_crystal_ibz()(ik,1), mf.kpts_crystal_ibz()(ik,2), R_k[size_t(ik)]);
  app_log(2,"  - dtau_step (bohr)            : {:.4e}", dtau_step);
  if(Rx_max > 0) {
    app_log(2,"  - r ψ bands used              : {} (Rx_max = {})", Rx, Rx_max);
    for(long ik=0; ik<nkpts_ibz; ++ik)
      app_log(2,"  - Rx(k) at k index {}          : {}", ik, Rx_k[size_t(ik)]);
    app_log(2,"  - dk_step (1/bohr)            : {:.4e}", dk_step);
  }
  app_log(2,"  - singular-value cutoff       : {:.3e} (dimensionless, thresholds s)", epstol);

  /* 4d processor grid: {s, k, bnd, g}. Bands are not distributed. */
  std::array<long,4> pgrid;
  {
    long sz = mpi.comm.size();
    long pk = utils::find_proc_grid_max_npools(sz,nkpts_ibz,1.0);
    pgrid = {1,pk,1,sz/pk};
  }
  long gblk = std::max(1L, (ngm + pgrid[3] - 1)/pgrid[3]);
  std::array<long,4> bs_all  = {1,1,N_buf,gblk};
  std::array<long,4> bs_orig = {1,1,M_max,gblk};
  std::array<long,4> bs_raw  = {1,1,n_raw,gblk};

  // Read the bands [0,N_buf) of the base file: [0,M) are the kept originals, [M,N_buf) supply the
  // buffer ψ(m,k+q). (Bands are not distributed, so band-axis slicing is local.)
  auto psi_all = read_stored_bands<larray>(mf,pgrid,N_buf,bs_all);

  // psi_orig = the kept originals, bands [0, M(k)), as its own distributed array (zero above M(k)).
  auto psi_orig = math::nda::make_distributed_array<larray>(mpi.comm,pgrid,
                    {nspin,nkpts_ibz,M_max,ngm},bs_orig);
  psi_orig.local() = psi_all.local()(all,all,nda::range(0,M_max),all);
  for(auto [ik,k] : itertools::enumerate(psi_orig.local_range(1)))
    if(M_k(k) < M_max)   // nda cannot assign to a view with an empty axis
      psi_orig.local()(all,ik,nda::range(M_k(k),M_max),all) = ComplexType(0.0);

  if(n_raw == 0) {
    // No augmentation states: emit the M kept originals in the augmented bdft format
    // (DFT KS eigval seed + pseudopot, h0_source="compute") so a zero-augmentation
    // baseline runs through the same downstream pipeline. The originals are true DFT
    // eigenstates, so their KS diagonal reproduces the parent eigenvalues. Mirrors the
    // momentum add_augmentation(nbnd_aug==0) baseline.
    auto eig_ibz = rayleigh_eigvals<MEM>(mf, psi_orig);
    auto ks = build_ks_matrix_ibz(mf, fn, psi_orig, nda::array<double,3>{}, eig_ibz,
                                std::string("dpsi"), M_k, M_k, int(M));
    auto H_KS = ks.second.local();
    return mf::MF(mf::bdft::bdft_readonly(mf, fn, psi_orig, ks.first, std::string("dpsi"),
                                          nda::array<double,3>{}, &H_KS, M_k, M_k, int(M)));
  }

  // 'w' grid Miller indices + FFT-linear → row lookup (for regridding δψ)
  auto const& wfc_g = *mf.wfc_truncated_grid();
  auto mesh = wfc_g.mesh();                       // stack_array<long,3>
  std::unordered_map<long,long> fft2row;
  fft2row.reserve(size_t(ngm)*2);
  for(long r=0; r<ngm; ++r) fft2row[wfc_g.gv_to_fft()(r)] = r;

  // k-point list of the deposit/source indices: the IBZ list (all k when nkpts == nkpts_ibz)
  nda::array<double,2> kpts_cr = mf.kpts_crystal_ibz();

  // raw (non-orthonormal) augmentation states on the 'w' grid, zeroed
  auto raw_aug = math::nda::make_distributed_array<larray>(mpi.comm,pgrid,
                    {nspin,nkpts_ibz,n_raw,ngm},bs_raw);
  raw_aug.local() = ComplexType(0.0);

  utils::check(psi_all.local_range(1) == raw_aug.local_range(1),
               "add_augmentation_dpsi: k-range mismatch.");
  utils::check(psi_all.local_range(3) == raw_aug.local_range(3),
               "add_augmentation_dpsi: G-range mismatch.");

  auto raw_loc  = raw_aug.local();
  auto all_loc  = psi_all.local();               // N_buf bands: originals [0,M) + buffer [M,N_buf)
  auto s_range  = raw_aug.local_range(0);
  auto k_range  = raw_aug.local_range(1);         // owned deposit indices j
  long g0       = raw_aug.local_range(3).first();
  long ng_loc   = raw_aug.local_range(3).size();

  for(long iq_idx=0; iq_idx<nq; ++iq_idx) {
    long iq = iq_list[iq_idx];
    auto ed = read_elph_bare(mpi, elph_dir, iq);
    auto g_loc = ed.g_scr.local();   // node-shared g_scr(ik,mode,m,n), Ha
    utils::check(g_loc.shape()[0] == nkpts_ibz,
                 "add_augmentation_dpsi: elph nk {} != nkpts_ibz {}.", g_loc.shape()[0], nkpts_ibz);
    check_elph_kpoints(ed, kpts_cr);
    utils::check(g_loc.shape()[1] >= nmodes,
                 "add_augmentation_dpsi: elph nmode {} < nmodes {}.", g_loc.shape()[1], nmodes);
    utils::check(ed.et_k.shape(1) == N_buf and ed.et_kq.shape(1) == N_buf,
                 "add_augmentation_dpsi: et_k/et_kq of iq {} do not have the {} bands of the elph run.", iq, N_buf);

    nda::array<double,1> qv(3); qv(0)=ed.xq(0); qv(1)=ed.xq(1); qv(2)=ed.xq(2);
    // Rotating the IBZ δψ to the star is valid only at q = Γ (e^{iq·L} = 1)
    utils::check(nkpts == nkpts_ibz or
                 (std::abs(qv(0) - std::round(qv(0))) < 1e-8 and std::abs(qv(1) - std::round(qv(1))) < 1e-8
                  and std::abs(qv(2) - std::round(qv(2))) < 1e-8),
                 "add_augmentation_dpsi: an IBZ mean field supports only q = Gamma; iq {} has "
                 "xq_cryst = ({}, {}, {}).", iq, qv(0), qv(1), qv(2));
    nda::array<int,1> kpq_map(nkpts_ibz);
    utils::calculate_kpq_map(kpts_cr, qv, kpq_map);
    // invert: deposit index j → source k (kpq_map(ik)=j)
    nda::array<int,1> inv_map(nkpts_ibz); inv_map() = -1;
    for(long ik=0; ik<nkpts_ibz; ++ik) inv_map(kpq_map(ik)) = int(ik);

    long n_dpsi_modes = (R_max > 0) ? nmodes_sel : 0;   // no δψ file is read when R = 0
    for(long jl=0; jl<k_range.size(); ++jl) {
      long j  = k_range.first()+jl;               // deposit index (global)
      long ik = inv_map(j);                        // source k
      utils::check(ik >= 0, "add_augmentation_dpsi: no source k for deposit index {}.", j);
      long Rk = R_k[size_t(ik)];                   // δψ source bands at the source k
      long Mj = M_k(j);                            // kept originals at the deposit k
      // umklapp G0 = round(k(ik)+q - k(j)); δψ Miller h → h+G0 in the k(j) frame
      std::array<long,3> G0;
      for(int d=0; d<3; ++d)
        G0[d] = std::lround(kpts_cr(ik,d)+qv(d)-kpts_cr(j,d));

      for(long im=0; im<n_dpsi_modes; ++im) {
        long mode = modes[size_t(im)] - 1;           // 0-based mode index
        std::string dprefix = deltapsi_dir + "/deltapsi_iq" + std::to_string(iq)
                            + "_mode" + std::to_string(mode+1);
        auto dk = methods::detail::read_Deltapsi_k(dprefix, ik, mesh);
        utils::check(dk.evc_raw.shape(0) >= Rk,
                     "add_augmentation_dpsi: δψ file (iq{},mode{},ik{}) has {} bands < R(k) {}.",
                     iq, mode+1, ik+1, dk.evc_raw.shape(0), Rk);

        // target local row on the 'w' grid for each δψ G (or -1 if off-slice)
        auto localrow = wfc_local_rows(dk.miller, G0, mesh, fft2row, g0, ng_loc);

        for(long is_l=0; is_l<s_range.size(); ++is_l) {
          long is = s_range.first()+is_l;
          (void) is;
          for(long n=0; n<Rk; ++n) {
            long row = (iq_idx*nmodes_sel + im)*R_max + n; // band index in raw_aug
            auto out = raw_loc(is_l, jl, row, all);    // (ng_loc)
            // (1) scatter δψ(n,k) coefficients onto the local 'w' grid slice
            add_scattered_band(dk.evc_raw, n, localrow, out);
            // (2) buffer bands m ∈ [M(k+q),N_buf): += ψ(m,k+q) g_scr(mode,m,n) reg(e(n,k)-e(m,k+q)).
            // These are the bands above the M(k+q) kept originals, up to the band count N_buf of the elph run,
            // which QE's δψ (⊥ all N_buf bands) excluded — adding them back makes the state the
            // response orthogonal to only the kept bands. That includes the bands the base mean field
            // does not activate (above nbnd, or padded above nbnd_k).
            // reg is a sharp, continuous 1/x cutoff: 1/x for |x|>σ, x/σ² for |x|≤σ.
            for(long m=Mj; m<N_buf; ++m) {
              ComplexType coef = g_loc(ik,mode,m,n) * buffer_reg(ed.et_k(ik,n) - ed.et_kq(ik,m), smearing);
              out += coef * all_loc(is_l, jl, m, all);
            }
          }
        }
      }
    }
  }

  // r ψ states at the same k (no q shift), row n_dpsi + α Rx_max + n:
  //   x_{nα} + Σ_{m=M(k)}^{N_buf-1} ψ(m,k) i v0(α,m,n) reg(e(n,k) - e(m,k)),
  // x_{nα} the part of r_α ψ(n,k) orthogonal to the N_buf bands of the elph run (rpsi_dir{α} files), and the sum
  // <m|r_α|n> = i <m|v_α|n> / (e_n - e_m) over the bands above the kept originals.
  if(Rx_max > 0) {
    // e(n,k) does not depend on q: take it (and check the k list) from the first iq
    auto ed = read_elph_bare(mpi, elph_dir, iq_list[0]);
    check_elph_kpoints(ed, kpts_cr);
    utils::check(ed.et_k.shape(1) == N_buf,
                 "add_augmentation_dpsi: et_k of iq {} does not have the {} bands of the elph run.", iq_list[0], N_buf);
    auto sv0 = read_stored_v0(mf, N_buf);
    auto v0 = sv0.local();   // (s,k,α,m,n)
    for(long jl=0; jl<k_range.size(); ++jl) {
      long ik = k_range.first()+jl;
      for(long a=0; a<3; ++a) {
        auto xk = methods::detail::read_Deltapsi_k(deltapsi_dir + "/rpsi_dir" + std::to_string(a+1), ik, mesh);
        utils::check(xk.nbnd >= Rx_k[size_t(ik)],
                     "add_augmentation_dpsi: r ψ file (dir{},ik{}) has {} bands < Rx(k) {}.",
                     a+1, ik+1, xk.nbnd, Rx_k[size_t(ik)]);
        auto localrow = wfc_local_rows(xk.miller, {0,0,0}, mesh, fft2row, g0, ng_loc);
        for(long is_l=0; is_l<s_range.size(); ++is_l) {
          long is = s_range.first()+is_l;
          for(long n=0; n<Rx_k[size_t(ik)]; ++n) {
            auto out = raw_loc(is_l, jl, n_dpsi + a*Rx_max + n, all);
            add_scattered_band(xk.evc_raw, n, localrow, out);
            for(long m=M_k(ik); m<N_buf; ++m) {
              ComplexType coef = ComplexType(0.0, 1.0) * v0(is,ik,a,m,n)
                                 * buffer_reg(ed.et_k(ik,n) - ed.et_k(ik,m), smearing);
              out += coef * all_loc(is_l, jl, m, all);
            }
          }
        }
      }
    }
  }

  // δψ rows are deltapsi/dtau (1/bohr) and r ψ rows are lengths (bohr): dtau_step (bohr) and dk_step (1/bohr) make
  // both dimensionless, setting the scale of the singular values used for truncation and THC fit weights
  if(n_dpsi > 0) raw_aug.local()(all,all,nda::range(0,n_dpsi),all) *= ComplexType(dtau_step);
  if(n_raw > n_dpsi) raw_aug.local()(all,all,nda::range(n_dpsi,n_raw),all) *= ComplexType(dk_step);

  // project against originals, SVD-truncate -> [originals | augmentation | zeros]
  auto [psi_full, band_weights, nbnd_k_ibz] = orthonormalize_augmentation<MEM>(psi_orig, raw_aug, epstol,
                                                                                    closed, M_k);

  // DFT Kohn-Sham matrix seed for the (non-eigen) augmented basis.
  auto eig_ibz  = rayleigh_eigvals<MEM>(mf, psi_full);
  auto ks = build_ks_matrix_ibz(mf, fn, psi_full, band_weights, eig_ibz, std::string("dpsi"), nbnd_k_ibz, M_k,
                                int(M));
  auto H_KS = ks.second.local();
  return mf::MF(mf::bdft::bdft_readonly(mf, fn, psi_full, ks.first, std::string("dpsi"),
                                        band_weights, &H_KS, nbnd_k_ibz, M_k, int(M)));
}

// explicit template instantiations
template mf::MF add_augmentation<HOST_MEMORY>(mf::MF&,std::string,std::shared_ptr<orbital_augmenter_t>,long,double,double);
template mf::MF add_augmentation_dpsi<HOST_MEMORY>(mf::MF&,std::string,std::string,std::string,std::vector<long> const&,long,std::vector<long> const&,long,long,double,double,double,long,double);
template nda::array<double, 3> rayleigh_eigvals<HOST_MEMORY,communicator>(mf::MF&, darray_t<host_array<ComplexType, 4>, communicator>&);
template std::tuple<darray_t<host_array<ComplexType, 4>, communicator>, nda::array<double, 3>, nda::array<int, 1>>
orthonormalize_augmentation(darray_t<host_array<ComplexType, 4>, communicator>&,
                            darray_t<host_array<ComplexType, 4>, communicator>&, double, bool,
                            nda::array<int, 1> const&);

} // orbitals
