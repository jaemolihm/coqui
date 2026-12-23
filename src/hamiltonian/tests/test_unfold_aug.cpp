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
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>

#include "configuration.hpp"
#include "IO/app_loggers.h"
#include "utilities/mpi_context.h"
#include "utilities/test_common.hpp"
#include "utilities/kpoint_utils.hpp"

#include "nda/nda.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/shared_array/nda.hpp"

#include "mean_field/default_MF.hpp"
#include "mean_field/symmetry/unfold_bz.h"
#include "hamiltonian/pseudo/pseudopot.h"
#include "hamiltonian/matrix_elements.h"
#include "hamiltonian/one_body_hamiltonian.hpp"
#include "orbitals/orbital_augmenter.h"
#include "methods/SCF/scf_common.hpp"

namespace bdft_tests
{

template <int Rank> using shape_t = std::array<long, Rank>;
using mpi_context_t = utils::mpi_context_t<mpi3::communicator,mpi3::shared_communicator>;
using math::shm::make_shared_array;
using array_view_4d_t = nda::array_view<ComplexType, 4>;

// Correctness gate for the augmented DFT V_Hxc seed. On a NON-augmented (KS
// eigenstate) basis the seed
//   H_KS = H0 + <phi|svsc - svloc|phi> = H0 + V_H + V_xc
// must reproduce diag(KS eigenvalues) = hamilt::F(). This validates the
// svsc - svloc potential subtraction and the add_vloc projection independently of
// augmentation, using the eigenvalues as an external ground truth.
template<MEMORY_SPACE MEM>
void check_KS_seed(mpi_context_t& mpi, mf::MF& mfobj) {

  hamilt::pseudopot V(mfobj);
  long nspin = mfobj.nspin();
  long nkpts_ibz = mfobj.nkpts_ibz();
  long nbnd = mfobj.nbnd();

  // H0 + V_Hxc_aug, gathered into a shared array
  auto H0 = hamilt::H0<MEM>(mfobj, mpi.comm, &V);
  auto dHxc = hamilt::V_Hxc_aug<MEM>(mfobj, mpi.comm, &V);

  auto sSeed = make_shared_array<array_view_4d_t>(mpi, {nspin, nkpts_ibz, nbnd, nbnd});
  math::nda::gather_to_shm(H0, sSeed);
  auto sT = make_shared_array<array_view_4d_t>(mpi, {nspin, nkpts_ibz, nbnd, nbnd});
  math::nda::gather_to_shm(dHxc, sT);
  if(mpi.node_comm.root()) sSeed.local() += sT.local();
  mpi.node_comm.barrier();

  // reference: diag(KS eigenvalues)
  auto F = hamilt::F<MEM>(mfobj, mpi.comm, nda::range(nkpts_ibz), nda::range(nbnd));
  auto sF = make_shared_array<array_view_4d_t>(mpi, {nspin, nkpts_ibz, nbnd, nbnd});
  math::nda::gather_to_shm(F, sF);
  mpi.node_comm.barrier();

  auto Abs = nda::map([](ComplexType _x_) { return std::abs(_x_); });
  double norm = -1;
  if (sF.node_comm()->root()) {
    nda::array<RealType,4> res_abs(nspin, nkpts_ibz, nbnd, nbnd);
    res_abs = Abs(sSeed.local() - sF.local());
    norm = nda::max_element(res_abs);
  }
  sF.node_comm()->broadcast_n(&norm, 1, 0);
  app_log(2, "Norm of (H0 + V_Hxc_aug) - diag(eigval) = {}", norm);

  utils::ARRAY_EQUAL(sSeed.local(), sF.local(), 1e-4);
}

// Unfolded mean field written by mf::unfold_mf, whose nonlocal projectors are copied from the full-BZ projectors of
// pw2coqui (Hamiltonian/<pp_type>/fullbz, Miller indices shifted by -G0).
// (1) H0 of the unfolded mean field (set_H0 on the unfolded mean field, with its own pseudopotential) against H0 of the IBZ system, copied from
//     kp_to_ibz(k) and conjugated at time-reversal k. Without the conjugation at time-reversal k the comparison
//     fails at the size of Im H0 (qe_lih223_sym and qe_si333_sym have time-reversal k, qe_lih222_sym does not).
// (2) The per-atom projector weight N_b(k) = sum_{n in occ} sum_j |<beta_{b,j}|phi_{n,k}>|^2 of the unfolded mean field against that
//     of a no-symmetry calculation of the same system (separate QE run), k points matched by crystal coordinates. N_b
//     is invariant under unitary rotations of the occupied manifold.
// (3) An augmented IBZ mean field (momentum augmentation of qe_lih223_sym), whose h5 carries the full-BZ projectors
//     copied from its parent (without them unfold_mf aborts), is unfolded: the view is augmented, carries the IBZ band
//     weights (expanded by kp_to_ibz), its stored Orbitals/H_KS_skij is the IBZ one copied at kp_to_ibz(k) and
//     conjugated at time-reversal k, and H0 + V_Hxc rebuilt on the view reproduces that stored matrix.
TEST_CASE("unfold_mf_projectors", "[hamilt]") {
  auto& mpi = utils::make_unit_test_mpi_context();
  auto& comm = mpi->comm;

  auto check = [&](mf::MF& mf_sym, std::string prefix, bool has_trev, std::string nosym_name, double tol_H0) {
    long nspin = mf_sym.nspin(), nkpts = mf_sym.nkpts(), nkpts_ibz = mf_sym.nkpts_ibz(), nbnd = mf_sym.nbnd();
    long nat = mf_sym.number_of_atoms();

    // Unfolded mean field; H0 of the IBZ system and of the unfolded mean field, each with its own pseudopotential
    mf::unfold_mf(mf_sym, prefix + ".h5");
    comm.barrier();
    auto mf_unfold = mf::make_MF(mpi, mf::bdft_source, "./", prefix, mf::h5_input_type);

    // (3) augmented mean field: flag, band weights, stored H_KS, H0 + V_Hxc
    if (mf_sym.is_augmented()) {
      REQUIRE(mf_unfold.is_augmented());
      REQUIRE(mf_unfold.has_hks_matrix());
      REQUIRE(mf_unfold.augment_type() == mf_sym.augment_type());
      auto w_sym = mf_sym.augmented_band_weights();
      auto w_unfold = mf_unfold.augmented_band_weights();
      double err_w = 0.0;
      for (long is = 0; is < nspin; ++is)
        for (long ik = 0; ik < nkpts; ++ik)
          for (long i = 0; i < nbnd; ++i)
            err_w = std::max(err_w, std::abs(w_unfold(is,ik,i) - w_sym(is,mf_sym.kp_to_ibz(ik),i)));
      app_log(2, "unfold_mf_projectors {}: max|w_unfold - w_ibz(kp_to_ibz)| = {}", prefix, err_w);
      REQUIRE(err_w == 0.0);

      nda::array<ComplexType,4> Hks_sym(nspin, nkpts_ibz, nbnd, nbnd), Hks_unfold(nspin, nkpts, nbnd, nbnd);
      if (comm.root()) {
        mf_sym.read_hks_matrix(Hks_sym());
        mf_unfold.read_hks_matrix(Hks_unfold());
      }
      comm.broadcast_n(Hks_sym.data(), Hks_sym.size(), 0);
      comm.broadcast_n(Hks_unfold.data(), Hks_unfold.size(), 0);
      double err_hks = 0.0, err_hks_noconj = 0.0, nrm_hks = 0.0;
      for (long is = 0; is < nspin; ++is)
        for (long ik = 0; ik < nkpts; ++ik) {
          long iks = mf_sym.kp_to_ibz(ik);
          bool tr = mf_sym.kp_trev(ik);
          for (long i = 0; i < nbnd; ++i)
            for (long j = 0; j < nbnd; ++j) {
              ComplexType ref = tr ? std::conj(Hks_sym(is,iks,i,j)) : Hks_sym(is,iks,i,j);
              err_hks = std::max(err_hks, std::abs(Hks_unfold(is,ik,i,j) - ref));
              nrm_hks = std::max(nrm_hks, std::abs(ref));
              if (tr) err_hks_noconj = std::max(err_hks_noconj, std::abs(Hks_unfold(is,ik,i,j) - Hks_sym(is,iks,i,j)));
            }
        }
      app_log(2, "unfold_mf_projectors {}: max|H_KS_unfold - H_KS_ibz(copy/conj)| = {}, without conj at TR k = {}, "
              "max|H_KS| = {}", prefix, err_hks, err_hks_noconj, nrm_hks);
      REQUIRE(err_hks < 1e-12);
      if (has_trev) REQUIRE(err_hks_noconj > 1e-3);

      // H0 + V_Hxc rebuilt on the view, hermitized as in the augmenter (build_ks_matrix_ibz), against its stored H_KS
      auto psp_u = hamilt::make_pseudopot(mf_unfold);
      auto sHKS = make_shared_array<array_view_4d_t>(*mpi, shape_t<4>{nspin, nkpts, nbnd, nbnd});
      hamilt::set_H0(mf_unfold, psp_u.get(), sHKS);
      auto dV = hamilt::V_Hxc_aug<HOST_MEMORY>(mf_unfold, comm, psp_u.get());
      auto sV = make_shared_array<array_view_4d_t>(*mpi, shape_t<4>{nspin, nkpts, nbnd, nbnd});
      math::nda::gather_to_shm(dV, sV);
      comm.barrier();
      double err_rebuild = 0.0;
      if (mpi->node_comm.root()) {
        auto H = sHKS.local();
        auto V = sV.local();
        for (long is = 0; is < nspin; ++is)
          for (long ik = 0; ik < nkpts; ++ik)
            for (long i = 0; i < nbnd; ++i)
              for (long j = 0; j < nbnd; ++j) {
                ComplexType h = H(is,ik,i,j) + V(is,ik,i,j);
                ComplexType hh = H(is,ik,j,i) + V(is,ik,j,i);
                err_rebuild = std::max(err_rebuild, std::abs(0.5*(h + std::conj(hh)) - Hks_unfold(is,ik,i,j)));
              }
      }
      comm.all_reduce_in_place_n(&err_rebuild, 1, boost::mpi3::max<>{});
      app_log(2, "unfold_mf_projectors {}: max|(H0+V_Hxc)_unfold - H_KS_unfold(stored)| = {}", prefix, err_rebuild);
      REQUIRE(err_rebuild < tol_H0);
    }

    auto psp_sym = hamilt::make_pseudopot(mf_sym);
    auto psp_unfold = hamilt::make_pseudopot(mf_unfold);
    auto sH0_sym = make_shared_array<array_view_4d_t>(*mpi, shape_t<4>{nspin, nkpts_ibz, nbnd, nbnd});
    auto sH0_unfold = make_shared_array<array_view_4d_t>(*mpi, shape_t<4>{nspin, nkpts, nbnd, nbnd});
    hamilt::set_H0(mf_sym, psp_sym.get(), sH0_sym);
    hamilt::set_H0(mf_unfold, psp_unfold.get(), sH0_unfold);

    // k_weight of the unfolded mean field: 1/nkpts for every k
    REQUIRE(mf_unfold.k_weight().size() == nkpts);
    for (long ik = 0; ik < nkpts; ++ik) REQUIRE(std::abs(mf_unfold.k_weight(ik) - 1.0/double(nkpts)) < 1e-14);
    REQUIRE(mf_unfold.occ().shape(1) == nkpts);

    // (1) H0 against the IBZ H0 copied from kp_to_ibz(k), conjugated at time-reversal k
    double err = 0.0, err_noconj = 0.0, nrm = 0.0;
    if (mpi->node_comm.root()) {
      auto H_sym = sH0_sym.local();
      auto H_unfold = sH0_unfold.local();
      for (long is = 0; is < nspin; ++is)
        for (long ik = 0; ik < nkpts; ++ik) {
          long iks = mf_sym.kp_to_ibz(ik);
          bool tr = mf_sym.kp_trev(ik);
          for (long i = 0; i < nbnd; ++i)
            for (long j = 0; j < nbnd; ++j) {
              ComplexType ref = tr ? std::conj(H_sym(is, iks, i, j)) : H_sym(is, iks, i, j);
              err = std::max(err, std::abs(H_unfold(is, ik, i, j) - ref));
              nrm = std::max(nrm, std::abs(ref));
              // what copying without the conjugation at time-reversal k would give
              if (tr) err_noconj = std::max(err_noconj, std::abs(H_unfold(is, ik, i, j) - H_sym(is, iks, i, j)));
            }
        }
    }
    comm.all_reduce_in_place_n(&err, 1, boost::mpi3::max<>{});
    comm.all_reduce_in_place_n(&err_noconj, 1, boost::mpi3::max<>{});
    comm.all_reduce_in_place_n(&nrm, 1, boost::mpi3::max<>{});

    // (2) per-atom projector weights against the no-symmetry system (eph_projector_overlaps needs h5 input)
    double err_N = 0.0, nrm_N = 0.0;
    if (not nosym_name.empty()) {
      auto mf_nosym = mf::default_MF(mpi, nosym_name, mf::h5_input_type);
      REQUIRE(mf_nosym.nkpts() == nkpts);
      REQUIRE(mf_nosym.number_of_atoms() == nat);
      auto psp_nosym = hamilt::make_pseudopot(mf_nosym);
      nda::array<ComplexType,5> P_nosym, P_unfold;
      psp_unfold->eph_projector_overlaps(mf_unfold, P_unfold);
      psp_nosym->eph_projector_overlaps(mf_nosym, P_nosym);
      auto ofs = psp_nosym->proj_offset();
      auto nh = psp_nosym->proj_per_species();
      auto ityp = psp_nosym->species_of_atom();
      long nocc = 0;
      for (long n = 0; n < nbnd; ++n) if (mf_nosym.occ()(0,0,n) > 0.5) ++nocc;
      REQUIRE(nocc > 0);
      auto weight = [&](nda::array<ComplexType,5> const& P, long ik, long b) {
        double N = 0.0;
        for (long n = 0; n < nocc; ++n)
          for (long j = 0; j < nh(ityp(b)); ++j) N += std::norm(P(0, 0, ik, ofs(b)+j, n));
        return N;
      };
      for (long ik = 0; ik < nkpts; ++ik) {
        // k point of the no-symmetry system equal to the unfolded mean field's k modulo a reciprocal lattice vector
        long ikn = utils::find_kpoint(mf_nosym.kpts_crystal(), mf_unfold.kpts_crystal(ik, 0),
                                      mf_unfold.kpts_crystal(ik, 1), mf_unfold.kpts_crystal(ik, 2));
        REQUIRE(ikn >= 0);
        for (long b = 0; b < nat; ++b) {
          double N_unfold = weight(P_unfold, ik, b), Nn = weight(P_nosym, ikn, b);
          err_N = std::max(err_N, std::abs(N_unfold - Nn));
          nrm_N = std::max(nrm_N, Nn);
        }
      }
    }

    // Report and compare
    app_log(2, "unfold_mf_projectors {}: max|H0_unfold - H0_ibz(copy/conj)| = {}, without conj at TR k = {}, max|H0| = {}; "
            "per-atom weight vs no-symmetry: err = {}, max N = {}",
            prefix, err, err_noconj, nrm, err_N, nrm_N);
    // augmented case measured 4.78e-8: the IBZ H0 uses the IBZ projectors, the view the parent's fullbz ones (the
    // older-pw2coqui projector floor, as for the plain H0 checks)
    REQUIRE(err < tol_H0);
    if (has_trev) REQUIRE(err_noconj > 1e-3);
    if (not nosym_name.empty()) {
      REQUIRE(nrm_N > 1e-3);
      REQUIRE(err_N < 1e-7); // two QE runs; measured 4e-9 (cause not verified)
    }
    comm.barrier();
    if (comm.root()) remove((prefix + ".h5").c_str());
    comm.barrier();
  };

  // The IBZ projectors of the LiH fixtures were written by an older pw2coqui build than their fullbz group: the two
  // differ by 4.1e-8 in relative L2 norm (the fullbz group is identical to the new build's IBZ projectors to 6e-17),
  // so H0 agrees at 4.8e-8 instead of round-off. The Si fixture agrees to 8e-16.
  const double tol_H0_lih = 1e-7;
  SECTION("qe_h5_lih222") {
    auto mf_sym = mf::default_MF(mpi, "qe_lih222_sym", mf::h5_input_type);
    check(mf_sym, "unfold_mf_H0_h5_222", false, "qe_lih222", tol_H0_lih);
  }
  SECTION("qe_h5") {
    auto mf_sym = mf::default_MF(mpi, "qe_lih223_sym", mf::h5_input_type);
    check(mf_sym, "unfold_mf_H0_h5", true, "qe_lih223", tol_H0_lih);
  }
  SECTION("qe_h5_aug") {
    auto mf_parent = mf::default_MF(mpi, "qe_lih223_sym", mf::h5_input_type);
    auto augmenter = std::make_shared<orbitals::momentum_augmenter>(mf_parent);
    // 3 bands = complete multiplets at every IBZ k of this fixture (the R that closed_band_count gives in
    // aug_ibz_symmetry in test_orbitals.cpp; its log line prints R)
    auto mf_sym = orbitals::add_augmentation<HOST_MEMORY>(mf_parent, "unfold_mf_aug_ibz.h5", augmenter, 3, 1e-3, 1e-1);
    REQUIRE(mf_sym.is_augmented());
    check(mf_sym, "unfold_mf_H0_aug", true, "", tol_H0_lih);
    comm.barrier();
    if (comm.root()) remove("unfold_mf_aug_ibz.h5");
    comm.barrier();
  }
  SECTION("qe_h5_si333") {
    auto mf_sym = mf::default_MF(mpi, "qe_si333_sym", mf::h5_input_type);
    check(mf_sym, "unfold_mf_H0_si333", true, "", 1e-12);
  }
}

template<MEMORY_SPACE MEM>
void test_ks_seed_impl(std::shared_ptr<mpi_context_t> &mpi)
{
  SECTION("lih223")
  {
    auto qe_h5 = mf::default_MF(mpi, "qe_lih223", mf::h5_input_type);
    check_KS_seed<MEM>(*mpi, qe_h5);
  }

  SECTION("lih223_inv")
  {
    auto qe_h5 = mf::default_MF(mpi, "qe_lih223_inv", mf::h5_input_type);
    check_KS_seed<MEM>(*mpi, qe_h5);
  }

  SECTION("lih223_sym")
  {
    auto qe_h5 = mf::default_MF(mpi, "qe_lih223_sym", mf::h5_input_type);
    check_KS_seed<MEM>(*mpi, qe_h5);
  }

  SECTION("GaAs222_so")
  {
    auto qe_h5 = mf::default_MF(mpi, "qe_GaAs222_so", mf::h5_input_type);
    check_KS_seed<MEM>(*mpi, qe_h5);
  }
}

TEST_CASE("ks_seed", "[hamilt]") {
  auto& mpi = utils::make_unit_test_mpi_context();

  test_ks_seed_impl<HOST_MEMORY>(mpi);
#if defined(ENABLE_DEVICE)
  test_ks_seed_impl<DEVICE_MEMORY>(mpi);
  test_ks_seed_impl<UNIFIED_MEMORY>(mpi);
#endif
}

// Read path of the augmented Kohn-Sham matrix, through set_fock and its two
// exclude_H0 branches. The fixture is a zero-augmentation basis, which IS the
// parent eigenbasis, so the stored matrix has an external ground truth:
// diag(eps_QE). This also covers the LR "mf_dft" G0 seed, which is get_mf_MOs on
// top of the same set_fock call.
TEST_CASE("aug_hks_set_fock", "[hamilt]") {
  auto& mpi = utils::make_unit_test_mpi_context();
  auto qe_mf = mf::default_MF(mpi, "qe_lih223", mf::h5_input_type);

  auto augmenter = std::make_shared<orbitals::momentum_augmenter>(qe_mf);
  auto aug_mf = orbitals::add_augmentation<HOST_MEMORY>(qe_mf, "dummy_hks.h5", augmenter,
                                                        0, 1e-6, 1e-2);
  REQUIRE(aug_mf.is_augmented());
  REQUIRE(aug_mf.has_hks_matrix());

  long nspin = qe_mf.nspin();
  long nkpts_ibz = qe_mf.nkpts_ibz();
  long nbnd = qe_mf.nbnd();
  auto all = nda::range::all;
  auto ref = qe_mf.eigval()(all, nda::range(nkpts_ibz), all);
  auto psp = hamilt::make_pseudopot(aug_mf);
  shape_t<4> sh = {nspin, nkpts_ibz, nbnd, nbnd};

  auto sF = make_shared_array<array_view_4d_t>(*mpi, sh);
  hamilt::set_fock(aug_mf, psp.get(), sF, false);
  // exclude_H0 subtracts the caller-supplied H0 from the stored matrix, and the
  // result is visible on every rank of the node (node_sync)
  auto sH0 = make_shared_array<array_view_4d_t>(*mpi, sh);
  hamilt::set_H0(aug_mf, psp.get(), sH0);
  auto sFx = make_shared_array<array_view_4d_t>(*mpi, sh);
  hamilt::set_fock(aug_mf, psp.get(), sFx, true, &sH0);

  double e_diag = 0.0, e_x = 0.0, den = 0.0;
  {
    auto F = sF.local(); auto Fx = sFx.local(); auto H0 = sH0.local();
    for (long s = 0; s < nspin; ++s)
      for (long k = 0; k < nkpts_ibz; ++k)
        for (long i = 0; i < nbnd; ++i) {
          for (long j = 0; j < nbnd; ++j) {
            if (mpi->node_comm.root())
              e_diag += std::norm(F(s,k,i,j) - ((i==j) ? ComplexType(ref(s,k,i)) : ComplexType(0.0)));
            e_x += std::norm(Fx(s,k,i,j) - (F(s,k,i,j) - H0(s,k,i,j)));
          }
          if (mpi->node_comm.root()) den += ref(s,k,i)*ref(s,k,i);
        }
  }
  mpi->comm.broadcast_n(&e_diag, 1, 0);
  mpi->comm.broadcast_n(&den, 1, 0);
  mpi->comm.all_reduce_in_place_n(&e_x, 1, boost::mpi3::max<>{});
  double nrm = std::sqrt(den);
  app_log(2, "aug_hks_set_fock: ||set_fock - diag(eps_QE)||/||eps_QE||      = {}",
          std::sqrt(e_diag)/nrm);
  app_log(2, "aug_hks_set_fock: ||F_noH0 - (F - H0)||/||eps_QE||            = {}",
          std::sqrt(e_x)/nrm);
  utils::VALUE_EQUAL(std::sqrt(e_diag)/nrm, 0.0, 1e-4);
  utils::VALUE_EQUAL(std::sqrt(e_x)/nrm, 0.0, 1e-8);

  // LR "mf_dft" seed: the MO energies of the stored matrix are the parent eigenvalues
  {
    auto [sMO_skia, sE_ska] = methods::get_mf_MOs(*mpi, aug_mf);
    double e_mo = 0.0;
    if (mpi->node_comm.root()) {
      auto E = sE_ska.local();
      for (long s = 0; s < nspin; ++s)
        for (long k = 0; k < nkpts_ibz; ++k)
          for (long i = 0; i < nbnd; ++i)
            e_mo += std::norm(E(s,k,i) - ref(s,k,i));
    }
    mpi->comm.broadcast_n(&e_mo, 1, 0);
    app_log(2, "aug_hks_set_fock: ||get_mf_MOs energies - eps_QE||/||eps_QE|| = {}",
            std::sqrt(e_mo)/nrm);
    utils::VALUE_EQUAL(std::sqrt(e_mo)/nrm, 0.0, 1e-4);
  }

  mpi->comm.barrier();
  if(mpi->comm.root()) remove("dummy_hks.h5");
  mpi->comm.barrier();
}

} // namespace bdft_tests
