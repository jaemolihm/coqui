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


#include <filesystem>
#include <algorithm>
#include <array>
#include <map>
#include <nda/h5.hpp>
#include "numerics/sparse/csr_blas.hpp"
#include "numerics/nda_functions.hpp"
#include "numerics/imag_axes_ft/iaft_utils.hpp"
#include "utilities/kpoint_utils.hpp"
#include "utilities/h5_utils.hpp"
#include "unfold_bz.h"

namespace methods {
  void unfold_bz(utils::mpi_context_t<mpi3::communicator> &context, mf::MF &mf, std::string scf_prefix) {
    std::string filename = scf_prefix + ".mbpt.h5";
    int iter;
    std::string scf_type;
    {
      h5::file file(filename, 'r');
      auto scf_grp = h5::group(file).open_group("scf");
      h5::h5_read(scf_grp, "final_iter", iter);
      auto iter_grp = scf_grp.open_group("iter" + std::to_string(iter));
      // F_skij marks a dyson scf; Sigma_tskij may be absent (== exactly zero, e.g. HF).
      if ( iter_grp.has_dataset("F_skij") )
        scf_type = "dyson";
      else if ( iter_grp.has_dataset("E_ska") )
        scf_type = "quasiparticle";
      else
        utils::check(false, "unfold_bz: incorrect dataset from {}", filename);
    }

    app_log(2, "Brillouin zone unfolding");
    app_log(2, "------------------------");
    app_log(2, "  - scf type: {}", scf_type);
    app_log(2, "  - Monkhorst-Pack mesh:  ({},{},{})", mf.kp_grid()(0), mf.kp_grid()(1), mf.kp_grid()(2));
    app_log(2, "  - number of k-points:   {}", mf.nkpts());
    app_log(2, "  - number of irreducible k-points: {}", mf.nkpts_ibz());
    app_log(2, "  - input/output scf h5 file: {}", filename);

    if (scf_type == "dyson")
      unfold_dyson_solution(context, mf, filename, iter);
    else if (scf_type == "quasiparticle")
      unfold_qp_solution(context, mf, filename, iter);
    else
      utils::check(false, "unfold_bz: incorrect scf type {}", scf_type);
  }

  void unfold_dyson_solution(utils::mpi_context_t<mpi3::communicator> &context,
                             mf::MF &mf, std::string filename, long iter) {
    auto sF_skij_full = unfold_1e_hamiltonian(context, mf, filename,
                                              "scf/iter"+std::to_string(iter)+"/F_skij");
    auto sSigma_skij_tskij_full = unfold_dynamic_hamiltonian(context, mf, filename,
                                                             "scf/iter"+std::to_string(iter)+"/Sigma_tskij");

    if (context.comm.root()) {
      h5::file file(filename, 'a');
      auto iter_grp = h5::group(file).open_group("scf/iter"+std::to_string(iter));
      nda::h5_write(iter_grp, "F_skij_unfold", sF_skij_full.local(), false);
      nda::h5_write(iter_grp, "Sigma_tskij_unfold", sSigma_skij_tskij_full.local(), false);
    }
  }

  void unfold_qp_solution(utils::mpi_context_t<mpi3::communicator> &context,
                          mf::MF &mf, std::string filename, long iter) {

    auto sE_ska_full = unfold_qp_energy(context, mf, filename, iter);
    auto sHeff_skij_full = unfold_1e_hamiltonian(context, mf,
                                                 filename, "scf/iter"+std::to_string(iter)+"/Heff_skij");

    if (context.comm.root()) {
      h5::file file(filename, 'a');
      auto iter_grp = h5::group(file).open_group("scf/iter"+std::to_string(iter));
      nda::h5_write(iter_grp, "E_ska_unfold", sE_ska_full.local(), false);
      nda::h5_write(iter_grp, "Heff_skij_unfold", sHeff_skij_full.local(), false);
    }
  }

  auto unfold_dynamic_hamiltonian(utils::mpi_context_t<mpi3::communicator> &context,
                                  mf::MF &mf, std::string filename, std::string dataset)
  -> math::shm::shared_array<nda::array_view<ComplexType,5>> {
    using math::shm::make_shared_array;
    using local_Array_view_5D_t = nda::array_view<ComplexType, 5>;

    int nts;
    {
      nda::array<double, 1> tau_mesh;
      h5::file file(filename, 'r');
      auto iaft_grp = h5::group(file).open_group("/imaginary_fourier_transform");
      auto tau_grp = iaft_grp.open_group("tau_mesh");
      nda::h5_read(tau_grp, "fermion", tau_mesh);
      nts = tau_mesh.shape(0);
    }
    auto ns = mf.nspin();
    auto nkpts = mf.nkpts();
    auto nkpts_ibz = mf.nkpts_ibz();
    auto nbnd  = mf.nbnd();

    auto sSigma_tskij = make_shared_array<local_Array_view_5D_t>(
        context.comm, context.internode_comm, context.node_comm,
        {nts, ns, nkpts_ibz, nbnd, nbnd});

    if (context.node_comm.root()) {
      h5::file file(filename, 'r');
      auto grp = h5::group(file);
      auto Sigma_loc = sSigma_tskij.local();
      // A missing dataset means Sigma is exactly zero (e.g. HF checkpoint).
      if (grp.has_dataset(dataset))
        nda::h5_read(grp, dataset, Sigma_loc);
      else
        Sigma_loc() = 0.0;
    }
    context.node_comm.barrier();

    if (nkpts == nkpts_ibz) return sSigma_tskij;

    auto sSigma_tskij_full = make_shared_array<local_Array_view_5D_t>(
        context.comm, context.internode_comm, context.node_comm,
        {nts, ns, nkpts, nbnd, nbnd});
    auto kp_to_ibz = mf.kp_to_ibz();
    auto kp_trev = mf.kp_trev();
    auto S_tsk_full = sSigma_tskij_full.local();
    auto S_tsk = sSigma_tskij.local();
    sSigma_tskij_full.win().fence();
    for (size_t itsk=context.node_comm.rank(); itsk<nts*ns*nkpts; itsk+=context.node_comm.size()) {
      size_t it = itsk/(ns*nkpts); // itsk = it*ns*nkpts + is*nkpts + ik
      size_t is = (itsk/nkpts) % ns;
      size_t ik = itsk%nkpts;
      size_t ik_ibz = kp_to_ibz(ik);

      if (kp_trev(ik))
        S_tsk_full(it, is, ik, nda::ellipsis{}) = nda::conj(S_tsk(it, is, ik_ibz, nda::ellipsis{}));
      else
        S_tsk_full(it, is, ik, nda::ellipsis{}) = S_tsk(it, is, ik_ibz, nda::ellipsis{});
    }
    sSigma_tskij_full.win().fence();
    return sSigma_tskij_full;
  }

  auto unfold_1e_hamiltonian(utils::mpi_context_t<mpi3::communicator> &context,
                             mf::MF &mf, std::string filename, std::string dataset,
                             bool include_H0)
  -> math::shm::shared_array<nda::array_view<ComplexType,4>> {
    using math::shm::make_shared_array;
    using local_Array_view_4D_t = nda::array_view<ComplexType, 4>;

    auto ns = mf.nspin();
    auto nkpts = mf.nkpts();
    auto nkpts_ibz = mf.nkpts_ibz();
    auto nbnd  = mf.nbnd();

    auto sHeff_skij = make_shared_array<local_Array_view_4D_t>(
        context.comm, context.internode_comm, context.node_comm,
        {ns, nkpts_ibz, nbnd, nbnd});

    if (context.node_comm.root()) {
      h5::file file(filename, 'r');
      auto grp = h5::group(file);
      auto Heff_loc = sHeff_skij.local();
      nda::h5_read(grp, dataset, Heff_loc);
      if (include_H0) {
        auto sys_grp = h5::group(file).open_group("system");
        nda::array<ComplexType, 4> H0_skij;
        nda::h5_read(sys_grp, "H0_skij", H0_skij);
        sHeff_skij.local() += H0_skij;
      }
    }
    context.node_comm.barrier();
    if (nkpts == nkpts_ibz)
      return sHeff_skij;

    auto sHeff_skij_full = make_shared_array<local_Array_view_4D_t>(
        context.comm, context.internode_comm, context.node_comm,
        {ns, nkpts, nbnd, nbnd});
    auto kp_to_ibz = mf.kp_to_ibz();
    auto kp_trev = mf.kp_trev();
    auto Heff = sHeff_skij.local();
    auto Heff_full = sHeff_skij_full.local();
    sHeff_skij_full.win().fence();
    for (size_t isk=context.node_comm.rank(); isk<ns*nkpts; isk+=context.node_comm.size()) {
      size_t is = isk/nkpts;
      size_t ik = isk%nkpts;
      size_t ik_ibz = kp_to_ibz(ik);

      if (kp_trev(ik))
        Heff_full(is, ik, nda::ellipsis{}) = nda::conj(Heff(is, ik_ibz, nda::ellipsis{}));
      else
        Heff_full(is, ik, nda::ellipsis{}) = Heff(is, ik_ibz, nda::ellipsis{});
    }
    sHeff_skij_full.win().fence();

    return sHeff_skij_full;
  }

  auto unfold_qp_energy(utils::mpi_context_t<mpi3::communicator> &context, mf::MF &mf, std::string filename, long iter)
  -> math::shm::shared_array<nda::array_view<ComplexType,3>> {
    using math::shm::make_shared_array;
    using local_Array_view_3D_t = nda::array_view<ComplexType, 3>;

    auto ns = mf.nspin();
    auto nkpts = mf.nkpts();
    auto nkpts_ibz = mf.nkpts_ibz();
    auto nbnd  = mf.nbnd();

    auto sE_ska = make_shared_array<local_Array_view_3D_t>(context.comm, context.internode_comm, context.node_comm,
                                                           {ns, nkpts_ibz, nbnd});
    if (context.node_comm.root()) {
      h5::file file(filename, 'r');
      auto iter_grp = h5::group(file).open_group("scf/iter"+std::to_string(iter));
      auto E_loc = sE_ska.local();
      if (iter_grp.has_subgroup("qp_approx"))
        nda::h5_read(iter_grp, "qp_approx/E_ska", E_loc);
      else
        nda::h5_read(iter_grp, "E_ska", E_loc);
    }
    context.node_comm.barrier();
    if (nkpts == nkpts_ibz)
      return sE_ska;

    auto sE_ska_full = make_shared_array<local_Array_view_3D_t>(context.comm, context.internode_comm, context.node_comm,
                                                                {ns, nkpts, nbnd});
    auto kp_to_ibz = mf.kp_to_ibz();
    auto kp_trev = mf.kp_trev();

    sE_ska_full.win().fence();
    for (size_t isk=context.comm.rank(); isk<ns*nkpts; isk+=context.comm.size()) {
      size_t is = isk/nkpts;
      size_t ik = isk%nkpts;
      size_t ik_ibz = kp_to_ibz(ik);
      if (kp_trev(ik))
        sE_ska_full.local()(is, ik, nda::range::all) = nda::conj(sE_ska.local()(is, ik_ibz, nda::range::all));
      else
        sE_ska_full.local()(is, ik, nda::range::all) = sE_ska.local()(is, ik_ibz, nda::range::all);
    }
    sE_ska_full.win().fence();
    sE_ska_full.all_reduce();

    return sE_ska_full;
  }

  void unfold_wfc(mf::MF &mf_sym, mf::MF &mf_nosym) {
    decltype(nda::range::all) all;
    utils::check(mf_sym.mf_type()==mf::mf_source_e::qe_source and mf_nosym.mf_type()==mf::mf_source_e::qe_source,
                 "unfold_wfc: mf_source != qe_source");
    utils::check(not mf_sym.has_padded_bands() and not mf_nosym.has_padded_bands(),
                 "unfold_wfc: not supported with keep_multiplets (k-dependent active band count)");
    utils::check(mf_sym.nkpts()==mf_nosym.nkpts(), "unfold_wfc: inconsistent nkpts between mf_sym and mf_nosym");
    utils::check(mf_sym.nspin()==mf_nosym.nspin(), "unfold_wfc: inconsistent nspin between mf_sym and mf_nosym");
    utils::check(mf_sym.nbnd()>=mf_nosym.nbnd(), "unfold_wfc: mf_sym.nbnd()<mf_nosym.nbnd()");
    utils::check(mf_sym.nbnd()>=mf_nosym.nbnd(), "unfold_wfc: mf_sym.nbnd()<mf_nosym.nbnd()");
    utils::check(mf_sym.mpi() == mf_nosym.mpi(),
                 "unfold_wfc: mf_sym and mf_nosym must have the same mpi context");

    auto mpi = mf_sym.mpi();

    size_t ns    = mf_sym.nspin();
    size_t nkpts = mf_sym.nkpts();
    size_t nbnd  = mf_sym.nbnd();
    size_t nbnd_nosym = mf_nosym.nbnd();
    auto wfc_g = mf_sym.wfc_truncated_grid();
    long ngm = wfc_g->size();
    auto fft2gv = wfc_g->fft_to_gv();  // maps index in fft grid to position in truncated grid

    // kpts_map between mf_sym and mf_nosym:
    // mf_nosym.kpts_crystal(ik) = mf_sym.kpts_crystal( kp_maps(ik) )
    nda::array<int, 1> kp_maps(nkpts);
    utils::calculate_kp_map(kp_maps, mf_nosym.kpts_crystal(), mf_sym.kpts_crystal());

    nda::array<ComplexType,1> *Xft = nullptr;
    nda::array<ComplexType,2> psi(nbnd,ngm);
    using view = nda::basic_array_view<RealType, 2, nda::C_layout, 'A', nda::default_accessor, nda::borrowed<>>;

    for (size_t isk2=mpi->comm.rank(); isk2<ns*nkpts; isk2+=mpi->comm.size()) {
      size_t is  = isk2 / nkpts;
      size_t ik2 = isk2 % nkpts;
      size_t ik2_sym = kp_maps(ik2);

      h5::file wfc_file(mf_nosym.outdir()+"/"+mf_nosym.prefix()+".save/wfc"+std::to_string(isk2+1)+".hdf5", 'a');
      auto grp = h5::group(wfc_file);

      // read miller indices for mf_nosym from file
      auto dset_info = h5::array_interface::get_dataset_info(grp,"/MillerIndices");
      long npw = dset_info.lengths[0]; 
      nda::array<int,2> mill(npw,3);
      nda::h5_read(grp, "/MillerIndices", mill);

      // index of miller indices in wfc_g fft grid
      nda::array<long,1> k2g(npw,0);
      utils::generate_k2g(mill,k2g,wfc_g->mesh());
      // shift k2g based on the difference between ik2 and ik2_sym
      utils::transform_k2g(false, mf_sym.symm_list(0),
                           mf_sym.kpts_crystal(ik2_sym)-mf_nosym.kpts_crystal(ik2),
                           wfc_g->mesh(), mf_sym.kpts(ik2_sym), k2g, Xft);

      // orbital at ik2_sym
      mf_sym.get_orbital_set('w', is, ik2_sym, nda::range(nbnd), psi(all, all));

      // move to the correct order provided by MillerIndices
      nda::array<ComplexType, 2> psi_k2(nbnd_nosym, npw);
      for ( auto [in,n] : itertools::enumerate(k2g) ) {
        long nn = fft2gv(n);
        utils::check(nn >= 0 and nn < ngm, 
                     "unfold_wfc: fail to map miller index to wfc_g truncated grid "); 
        psi_k2(all, in) = psi(nda::range(nbnd_nosym), nn);
      }

      // write orbitals to hdf5
      std::string attribute;
      view Ov({nbnd_nosym, 2*npw}, reinterpret_cast<RealType*>(psi_k2.data()) );
      {
        auto evc_ds = grp.open_dataset("/evc");
        h5::h5_read_attribute(evc_ds, "doc:", attribute);
      }
      nda::h5_write(grp, "/evc", Ov, false);
      {
        auto evc_ds = grp.open_dataset("/evc");
        h5::h5_write_attribute(evc_ds, "doc:", attribute);
      }
    }
    mpi->comm.barrier();
  }

  void check_is_G(double ni_d, double nj_d, double nk_d) {
    long ni_i = long(std::round(ni_d));
    long nj_i = long(std::round(nj_d));
    long nk_i = long(std::round(nk_d));

    utils::check(std::abs( ni_d - double(ni_i) ) < 1e-6, "check_is_G: not a G vector - ni: {}",ni_d);
    utils::check(std::abs( nj_d - double(nj_i) ) < 1e-6, "check_is_G: not a G vector - nj: {}",nj_d);
    utils::check(std::abs( nk_d - double(nk_i) ) < 1e-6, "check_is_G: not a G vector - nk: {}",nk_d);
  }


} // methods

namespace mf {
namespace {
  // Returns the pp_type of the pseudopotential of the h5 file of mf, whose group Hamiltonian/<pp_type>/fullbz holds the
  // projectors at every full-BZ k (written by pw2coqui add_pp_fullbz, or carried from the parent into an augmented h5).
  // Called by unfold_mf on every rank before it writes anything, so that a missing group (or a mean field that is not
  // an h5 file) aborts without a partial file.
  std::string read_full_bz_projector_type(MF const& mf) {
    bool from_h5 = mf.input_file_type() == mf::h5_input_type and mf.mf_type() != mf::pyscf_source;
    std::string fn = from_h5 ? mf.filename() : mf.outdir();

    // pp_type (attribute of Hamiltonian/) names the group that holds the projectors
    std::string pp_type;
    if (from_h5 and utils::h5_group_exists(fn, "Hamiltonian")) {
      h5::file f(fn, 'r');
      h5::group pp = h5::group(f).open_group("Hamiltonian");
      h5::h5_read_attribute(pp, "pp_type", pp_type);
    }

    utils::check(not pp_type.empty() and utils::h5_group_exists(fn, "Hamiltonian/" + pp_type + "/fullbz"),
                 "unfold_mf: {} has no full-BZ projectors (Hamiltonian/<pp_type>/fullbz); "
                 "rerun pw2coqui.x with add_pp_fullbz = .true.{}", fn,
                 mf.mf_type() != mf::bdft_source ? "" :
                 mf.is_augmented() ? " An augmented basis carries them from its parent: rebuild it from that "
                                     "pw2coqui h5." :
                                     " A bdft basis other than an augmented one does not carry them: unfold its "
                                     "parent.");
    return pp_type;
  }

  // Writes the nonlocal projectors of the unfolded mean field (number_of_kpoints, max_npw, npw, miller_k*, projector_k*
  // in out_grp) by copying, for every k of mf, those of the k_qe of qe_pp_grp with k = k_qe + G0. The stored projector
  // at k_qe with Miller index mill_qe is beta(k_qe + mill_qe), so at k it has
  // mill = mill_qe - G0 = mill_qe - (k - k_qe), so that mill + k = mill_qe + k_qe.
  //   mf        - the symmetry-reduced (IBZ) mean field; only its full k list (mf.kpts_crystal(), nkpts entries, the k
  //               of the unfolded mean field) is used
  //   qe_pp_grp - input: group Hamiltonian/<pp_type>/fullbz of the h5 file of mf (projectors at every
  //               full-BZ k_qe, in pw2coqui's own k order)
  //   out_grp   - output: group Hamiltonian/<pp_type> of the unfolded mean-field file
  // Called by unfold_mf on the root rank; there is no other source of the projectors at the unfolded k, because the
  // projectors of a rotated k are not obtained from the IBZ ones by the symmetry operations of the orbitals alone.
  void copy_full_bz_projectors(MF const& mf, h5::group& qe_pp_grp, h5::group& out_grp) {
    long nkpts = mf.nkpts();

    // k list (k_qe) and sizes of the pw2coqui full-BZ group
    int max_npw;
    nda::array<double,2> k_qe;
    nda::array<int,1> npw_qe;
    h5::h5_read_attribute(qe_pp_grp, "max_npw", max_npw);
    nda::h5_read(qe_pp_grp, "kpoints", k_qe);
    nda::h5_read(qe_pp_grp, "npw", npw_qe);
    h5::h5_write_attribute(out_grp, "number_of_kpoints", int(nkpts));
    h5::h5_write_attribute(out_grp, "max_npw", max_npw);

    nda::array<int,1> npw(nkpts);
    nda::array<int,2> mill_qe, mill;
    for (long ik=0; ik<nkpts; ++ik) {
      // k_qe equal to k modulo a reciprocal lattice vector G0 = k - k_qe
      nda::array<double,1> k(mf.kpts_crystal(ik));
      long ik_qe = utils::find_kpoint(k_qe, k(0), k(1), k(2));
      utils::check(ik_qe >= 0, "unfold_mf: k-point {} ({}, {}, {}) is not in the full-BZ k list of the projectors.",
                   ik, k(0), k(1), k(2));
      std::array<int,3> G0;
      for (int d=0; d<3; ++d) G0[d] = int(std::lround(k(d) - k_qe(ik_qe,d)));

      // mill = mill_qe - G0 (same plane waves: mill + k = mill_qe + k_qe); the projector values are copied unchanged
      nda::h5_read(qe_pp_grp, "miller_k"+std::to_string(ik_qe), mill_qe);
      mill.resize(mill_qe.shape());
      for (long i=0; i<mill.shape(0); ++i)
        for (int d=0; d<3; ++d) mill(i,d) = mill_qe(i,d) - G0[d];
      nda::h5_write(out_grp, "miller_k"+std::to_string(ik), mill);
      utils::h5_copy(qe_pp_grp, "projector_k"+std::to_string(ik_qe), out_grp, "projector_k"+std::to_string(ik));
      npw(ik) = npw_qe(ik_qe);
    }
    nda::h5_write(out_grp, "npw", npw);
  }

  /**
   * Cartesian rotation R of each symmetry operation of mf, x_cart -> R x_cart for k and r.
   * Called by unfold_velocity_matrix (v(k') = R v(k)) and by unfold_mf for the ParentSymmetry/ group.
   *
   *   1. crystal row vectors transform as (k+G)' = (k+G) Rinv (utils::transform_miller_indices), and
   *      x_cart = x_crys recv with recv(i,:) = b_i
   *   2. M = recv^{-1} Rinv recv, R = M^T
   */
  std::vector<nda::array<double,2>> cartesian_rotations(MF const& mf)
  {
    auto symm_list = mf.symm_list();
    nda::matrix<double> recv_inv(3,3);
    recv_inv = mf.recv();
    nda::inverse3_in_place(recv_inv);
    std::vector<nda::array<double,2>> R_cart;
    for (auto const& S : symm_list) {
      nda::array<double,2> M(3,3), R(3,3);
      for (int i=0; i<3; ++i)
        for (int j=0; j<3; ++j) {
          M(i,j) = 0.0;
          for (int a=0; a<3; ++a)
            for (int b=0; b<3; ++b)
              M(i,j) += recv_inv(i,a) * S.Rinv(a,b) * mf.recv(b,j);
          R(j,i) = M(i,j);
        }
      R_cart.emplace_back(R);
    }
    return R_cart;
  }

  /**
   * Velocity matrix v(k) = <m|-i[r_x,H0]|n> of the IBZ mean field `mf`, (nspin, nkpts, 3, nbnd, nbnd), at
   * every full-BZ k. Called by unfold_mf when mf.has_v0(), so that the unfolded file carries the v0 that
   * run_lr_efield reads. The orbital at k' = S k is the orbital at k_ibz with its plane-wave coefficients
   * moved from G to G' (conjugated at a time-reversal k'), so (k'+G')_cart = R (k+G)_cart gives
   *   v(k') = R v(k_ibz),   v(k') = -R conj(v(k_ibz)) at a time-reversal k'.
   */
  nda::array<ComplexType,5> unfold_velocity_matrix(MF const& mf)
  {
    long ns = mf.nspin(), nkpts = mf.nkpts(), nb = mf.nbnd();

    // 1. IBZ v0, as stored by pw2coqui
    nda::array<ComplexType,5> v0_ibz(ns, mf.nkpts_ibz(), 3, nb, nb);
    mf.read_v0(v0_ibz());

    // 2. Cartesian rotation of each symmetry
    auto R_cart = cartesian_rotations(mf);

    // 3. v(k') = R v(k_ibz), or -R conj(v(k_ibz)) at a time-reversal k'
    nda::array<ComplexType,5> v0_full(ns, nkpts, 3, nb, nb);
    auto kp_to_ibz = mf.kp_to_ibz();
    auto kp_trev = mf.kp_trev();
    auto kp_symm = mf.kp_symm();
    for (long is=0; is<ns; ++is)
      for (long ik=0; ik<nkpts; ++ik) {
        auto const& R = R_cart[kp_symm(ik)];
        bool trev = kp_trev(ik);  // k' = -S k_ibz
        for (long x=0; x<3; ++x)
          for (long m=0; m<nb; ++m)
            for (long n=0; n<nb; ++n) {
              ComplexType v = 0.0;
              for (long y=0; y<3; ++y) {
                ComplexType vy = v0_ibz(is, kp_to_ibz(ik), y, m, n);
                v += R(x,y) * (trev ? -std::conj(vy) : vy);
              }
              v0_full(is, ik, x, m, n) = v;
            }
      }
    return v0_full;
  }
} // anonymous

  long unfold_hks_matrix(MF const& parent, nda::array_view<ComplexType, 4> H_full) {
    long ns = parent.nspin(), nkpts = parent.nkpts(), nb = H_full.extent(2);
    utils::check(H_full.shape() == std::array<long, 4>{ns, nkpts, nb, nb}, "unfold_hks_matrix: shape mismatch");
    nda::array<ComplexType, 4> H_ibz(ns, parent.nkpts_ibz(), nb, nb);
    long nbnd_stored = parent.read_hks_matrix(H_ibz());
    auto kp_to_ibz = parent.kp_to_ibz();
    auto kp_trev = parent.kp_trev();
    for (long is = 0; is < ns; ++is)
      for (long ik = 0; ik < nkpts; ++ik) {
        if (kp_trev(ik))
          H_full(is, ik, nda::ellipsis{}) = nda::conj(H_ibz(is, kp_to_ibz(ik), nda::ellipsis{}));
        else
          H_full(is, ik, nda::ellipsis{}) = H_ibz(is, kp_to_ibz(ik), nda::ellipsis{});
      }
    return nbnd_stored;
  }

  void rotate_v0_to_full_bz(MF const& parent, nda::array_view<ComplexType, 5> v0_full) {
    long ns = parent.nspin(), nkpts = parent.nkpts(), nb = parent.nbnd();
    utils::check(v0_full.shape() == std::array<long, 5>{ns, nkpts, 3, nb, nb},
                 "rotate_v0_to_full_bz: shape mismatch");
    nda::array<ComplexType, 5> v0_ibz(ns, parent.nkpts_ibz(), 3, nb, nb);
    parent.read_v0(v0_ibz());
    auto R_cart = cartesian_rotations(parent);
    auto kp_to_ibz = parent.kp_to_ibz();
    auto kp_trev = parent.kp_trev();
    auto kp_symm = parent.kp_symm();
    for (long is = 0; is < ns; ++is)
      for (long ik = 0; ik < nkpts; ++ik) {
        auto const& R = R_cart[kp_symm(ik)];
        bool trev = kp_trev(ik);
        for (long x = 0; x < 3; ++x)
          for (long m = 0; m < nb; ++m)
            for (long n = 0; n < nb; ++n) {
              ComplexType v = 0.0;
              for (long y = 0; y < 3; ++y) {
                ComplexType vy = v0_ibz(is, kp_to_ibz(ik), y, m, n);
                v += R(x, y) * (trev ? -std::conj(vy) : vy);
              }
              v0_full(is, ik, x, m, n) = v;
            }
      }
  }

  // On a k mesh without Gamma a bz_symm generates its own q list, ordered as a grid and not as the q points of parent.
  // A full-BZ view or unfolded mean field takes the list and the q tables of parent, whose k order it has: q index j then
  // is the same point for both, as the THC view and the IBZ seeds of the response assume. Meshes with Gamma use the
  // k list as q list, the same for both, and are left as built. Called by make_identity_bz_symm and unfold_mf.
  void inherit_q_list(bz_symm& full, MF const& parent) {
    auto kpts = parent.kpts();
    for (long ik = 0; ik < kpts.extent(0); ++ik)
      if (nda::norm(kpts(ik, nda::range::all)) < 1e-6) return;
    full.Qpts = parent.Qpts();
    full.qk_to_k2 = parent.qk_to_k2();
    full.qminus = parent.qminus();
  }

  bz_symm make_identity_bz_symm(MF const& parent) {
    auto mpi = parent.mpi();
    nda::array<double, 2> latt(3, 3), recv(3, 3);
    latt() = parent.lattv();
    recv() = parent.recv();
    nda::array<double, 1> kp_grid(3);
    for (int i = 0; i < 3; ++i) kp_grid(i) = parent.kp_grid()(i);
    nda::array<double, 2> kpts(parent.kpts());
    nda::stack_array<double, 3, 3> E;
    E() = 0.0;
    for (int i = 0; i < 3; ++i) E(i, i) = 1.0;
    nda::stack_array<double, 3> ft;
    ft() = 0.0;
    std::vector<utils::symm_op> symm_list;
    symm_list.emplace_back(utils::symm_op{E, E, ft});
    bz_symm symm(mpi->comm, true, latt, recv, kp_grid, kpts, symm_list, false);
    inherit_q_list(symm, parent);
    return symm;
  }

  parent_symmetry_t parent_symmetry_from_mf(MF const& parent) {
    auto R_list = cartesian_rotations(parent);
    auto symm_list = parent.symm_list();
    long nsym = symm_list.size();
    parent_symmetry_t ps;
    ps.R_cart.resize(nsym, 3, 3);
    ps.ft.resize(nsym, 3);
    for (long g = 0; g < nsym; ++g) {
      ps.R_cart(g, nda::range::all, nda::range::all) = R_list[g];
      for (int a = 0; a < 3; ++a) ps.ft(g, a) = symm_list[g].ft(a);
    }
    return ps;
  }

  std::string check_full_bz_projectors(MF const& mf) {
    return read_full_bz_projector_type(mf);
  }

  void check_unfoldable(MF const& mf, std::string const& caller) {
    utils::check(mf.nkpts() != mf.nkpts_ibz(),
                 "{}: the mean-field system has no symmetry reduction (nkpts = nkpts_ibz = {}).", caller, mf.nkpts());
    utils::check(mf.nbnd_aux() == 0, "{}: nbnd_aux > 0 is not supported.", caller);
    utils::check(mf.npol() == 1, "{}: npol > 1 is not supported.", caller);
    utils::check(not mf.is_augmented() or mf.has_hks_matrix(), "{}: the augmented mean field {} has no Orbitals/H_KS_skij.",
                 caller, mf.filename());
  }

  void unfold_mf(MF &mf, std::string filename, bool store_parent_symmetry) {
    auto mpi = mf.mpi();
    auto& comm = mpi->comm;

    // Supported inputs; the full-BZ projectors are checked before anything is written
    check_unfoldable(mf, "unfold_mf");
    std::string pp_type = read_full_bz_projector_type(mf);

    // System of the unfolded mean field: full-BZ k list in the order of mf, identity as the only symmetry
    bdft::bdft_system sys(mf, filename, false);
    {
      nda::array<double,2> latt(3,3), recv(3,3);
      latt() = mf.lattv();
      recv() = mf.recv();
      nda::array<double,1> kp_grid(3);
      for (int i=0; i<3; ++i) kp_grid(i) = mf.kp_grid()(i);
      nda::array<double,2> kpts(mf.kpts());
      // Setup trivial symmetry (identity operation only)
      nda::stack_array<double,3,3> E;
      E() = 0.0;
      for (int i=0; i<3; ++i) E(i,i) = 1.0;
      nda::stack_array<double,3> ft;
      ft() = 0.0;
      std::vector<utils::symm_op> symm_list;
      symm_list.emplace_back(utils::symm_op{E, E, ft});
      sys._symm = bz_symm(mpi->comm, true, latt, recv, kp_grid, kpts, symm_list, false);
      inherit_q_list(sys._symm, mf);
    }
    // k_weight of mf is per IBZ k; the unfolded mean field has nkpts equivalent k
    sys.k_weight = nda::array<double,1>(mf.nkpts(), 1.0/double(mf.nkpts()));
    long nkpts = mf.nkpts();
    utils::check(sys._symm.nkpts == nkpts and sys._symm.nkpts_ibz == nkpts,
                 "unfold_mf: failed to build the full-BZ k list.");

    // Augmented mf: carry the flag and the per-band THC fit weights (full BZ), so that THC on the view
    // is weighted like the IBZ one and the view is read as an augmented basis
    if (mf.is_augmented()) {
      sys.augmented = true;
      sys.augment_type = mf.augment_type();
      sys.aug_band_weight = mf.augmented_band_weights();
    }

    // Write the file on the root (get_orbital_set and the source h5 reads are not collective)
    if (comm.root()) {
      h5::file file(filename, 'w');
      h5::group grp(file);
      sys.save(grp);

      // Orbitals/: plane-wave basis, and the orbitals rotated to every k (conjugated at time-reversal k)
      h5::group ogrp = grp.open_group("Orbitals");
      bdft::detail::write_wfc_metadata(ogrp, *mf.wfc_truncated_grid());
      bdft::detail::write_orbitals(mf, ogrp, nkpts, mf.nbnd());

      // Augmented mf: Kohn-Sham matrix of the basis at every k, by the rule of the orbitals above
      if (mf.is_augmented()) {
        nda::array<ComplexType,4> H_full(mf.nspin(), nkpts, mf.nbnd(), mf.nbnd());
        unfold_hks_matrix(mf, H_full());
        nda::h5_write(ogrp, "H_KS_skij", H_full, false);
      }

      // Velocity matrix Orbitals/v0_skxij: rotated to every k with the orbitals above
      if (mf.has_v0()) {
        auto v0_full = unfold_velocity_matrix(mf);
        nda::h5_write(ogrp, "v0_skxij", v0_full, false);
        auto v0_ds = ogrp.open_dataset("v0_skxij");
        h5::h5_write_attribute(v0_ds, "units", std::string("hartree_bohr"));
        h5::h5_write_attribute(v0_ds, "includes_nonlocal", 1);
      }

      // ParentSymmetry/: the point group of mf, which the identity-only symmetry of the file has dropped
      if (store_parent_symmetry) {
        auto symm_list = mf.symm_list();
        auto R_cart = cartesian_rotations(mf);
        nda::array<double,3> R_all(long(symm_list.size()), 3, 3);
        nda::array<double,2> ft_all(long(symm_list.size()), 3);
        for (size_t i=0; i<symm_list.size(); ++i)
          for (int a=0; a<3; ++a) {
            ft_all(i,a) = symm_list[i].ft(a);
            for (int b=0; b<3; ++b) R_all(i,a,b) = R_cart[i](a,b);
          }
        h5::group psgrp = grp.create_group("ParentSymmetry");
        nda::h5_write(psgrp, "R_cart", R_all, false);
        nda::h5_write(psgrp, "ft", ft_all, false);
      }

      // Hamiltonian/: local pseudopotential from the source file, nonlocal projectors from its full-BZ group
      grp.create_group("Hamiltonian");
      hamilt::pseudopot_to_h5(mf.fft_grid_dim(), grp, mf.filename(), mf::h5_input_type, false);
      h5::file file_qe_h5(mf.filename(), 'r');
      h5::group qe_pp_grp = h5::group(file_qe_h5).open_group("Hamiltonian").open_group(pp_type).open_group("fullbz");
      h5::group out_grp = grp.open_group("Hamiltonian").open_group(pp_type);
      copy_full_bz_projectors(mf, qe_pp_grp, out_grp);
    }
    comm.barrier();
  }

  parent_symmetry_t broadcast_parent_symmetry(boost::mpi3::communicator& comm, MF const& mf) {
    if (mf.is_parent_unfold_view()) return parent_symmetry_from_mf(*mf.parent_mf());
    mf::parent_symmetry_t ps;
    long nsym = 0;
    if (comm.root()) {
      if (auto stored = mf::read_parent_symmetry(mf.filename())) {
        ps = std::move(*stored);
        nsym = ps.R_cart.extent(0);
      }
    }
    comm.broadcast_n(&nsym, 1, 0);
    utils::check(nsym > 0,
                 "Parent symmetry reconstruction needs the point group of the mean field, which the file {} does not carry; "
                 "write it with unfold_mf(store_parent_symmetry=True).", mf.filename());
    if (!comm.root()) {
      ps.R_cart.resize(nsym, 3, 3);
      ps.ft.resize(nsym, 3);
    }
    comm.broadcast_n(ps.R_cart.data(), ps.R_cart.size(), 0);
    comm.broadcast_n(ps.ft.data(), ps.ft.size(), 0);
    return ps;
  }

  std::vector<utils::symm_op> parent_symmetry_ops(boost::mpi3::communicator& comm, MF const& mf) {
    auto ops = parent_symmetry_ops(broadcast_parent_symmetry(comm, mf), mf);
    // as bz_symm, drop the operations that do not map the k mesh onto itself (a file may store every operation of the
    // parent); no stored index refers to this list
    auto kp_grid = mf.kp_grid();
    auto shift = utils::half_shift(mf.kpts_crystal()(0, nda::range::all), kp_grid);
    std::erase_if(ops, [&](auto const& op) { return not utils::symmetries_keep_mesh(std::span(&op, 1), kp_grid, shift); });
    return ops;
  }

  std::vector<utils::symm_op> parent_symmetry_ops(parent_symmetry_t const& ps, MF const& mf) {
    nda::matrix<double> recv_inv(3, 3);
    recv_inv = mf.recv();
    nda::inverse3_in_place(recv_inv);
    // Invert cartesian_rotations: Rinv = recv C^T recv^-1, where C is orthogonal.
    std::vector<utils::symm_op> ops(ps.R_cart.extent(0));
    for (long g = 0; g < ps.R_cart.extent(0); ++g) {
      auto& op = ops[g];
      for (int i = 0; i < 3; ++i) {
        op.ft(i) = ps.ft(g, i);
        for (int j = 0; j < 3; ++j) {
          double r = 0.0, inv = 0.0;
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
              const double scale = mf.recv(i, a) * recv_inv(b, j);
              r += scale * ps.R_cart(g, a, b);
              inv += scale * ps.R_cart(g, b, a);
            }
          op.R(i, j) = std::round(r);
          op.Rinv(i, j) = std::round(inv);
          utils::check(std::abs(r - op.R(i, j)) < 1e-8 && std::abs(inv - op.Rinv(i, j)) < 1e-8,
                       "ParentSymmetry operation {} is not integral in crystal coordinates", g);
        }
      }
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          double v = 0.0;
          for (int a = 0; a < 3; ++a) v += op.R(i, a) * op.Rinv(a, j);
          utils::check(v == (i == j), "ParentSymmetry operation {} has inconsistent inverse", g);
        }
    }
    return ops;
  }

  std::optional<parent_symmetry_t> read_parent_symmetry(std::string const& filename) {
    // 1. The file's ParentSymmetry/ group, if any
    h5::file file(filename, 'r');
    h5::group grp(file);
    if (not grp.has_subgroup("ParentSymmetry")) return std::nullopt;
    h5::group psgrp = grp.open_group("ParentSymmetry");
    parent_symmetry_t ps;
    nda::h5_read(psgrp, "R_cart", ps.R_cart);
    nda::h5_read(psgrp, "ft", ps.ft);
    utils::check(ps.R_cart.extent(1) == 3 && ps.R_cart.extent(2) == 3 &&
                 ps.ft.extent(0) == ps.R_cart.extent(0) && ps.ft.extent(1) == 3,
                 "Malformed ParentSymmetry in {}: expected R_cart (nsym, 3, 3) and ft (nsym, 3)", filename);
    return ps;
  }
} // mf
