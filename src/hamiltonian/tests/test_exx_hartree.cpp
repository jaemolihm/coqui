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

#include <array>
#include <memory>
#include <string>

#include "configuration.hpp"
#include "IO/app_loggers.h"
#include "utilities/mpi_context.h"
#include "utilities/test_common.hpp"

#include "nda/nda.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/shared_array/nda.hpp"

#include "mean_field/default_MF.hpp"
#include "hamiltonian/pseudo/pseudopot.h"
#include "hamiltonian/matrix_elements.h"
#include "hamiltonian/one_body_hamiltonian.hpp"
#include "methods/ERI/eri_utils.hpp"
#include "methods/SCF/mb_solver_t.h"
#include "methods/SCF/scf_common.hpp"

namespace bdft_tests
{

using mpi_context_t = utils::mpi_context_t<mpi3::communicator,mpi3::shared_communicator>;
using math::shm::make_shared_array;
using math::shm::shared_array;
using array_view_4d_t = nda::array_view<ComplexType, 4>;
using array_view_3d_t = nda::array_view<ComplexType, 3>;

void get_density_ovlp(mpi_context_t& mpi, mf::MF &mf,
                      hamilt::pseudopot& psp, double beta,
                      shared_array<array_view_4d_t> &sDm_skij,
                      shared_array<array_view_4d_t> &sS_skij) {
  double mu = 0.0;
  {
    auto sHeff_skij = make_shared_array<array_view_4d_t>(
        mpi.comm, mpi.internode_comm, mpi.node_comm, {mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()});
    auto sMO_skia = make_shared_array<array_view_4d_t>(
        mpi.comm, mpi.internode_comm, mpi.node_comm, {mf.nspin(), mf.nkpts_ibz(), mf.nbnd(), mf.nbnd()});
    auto sE_ska = make_shared_array<array_view_3d_t>(
        mpi.comm, mpi.internode_comm, mpi.node_comm, {mf.nspin(), mf.nkpts_ibz(), mf.nbnd()});
    hamilt::set_ovlp(mf, sS_skij);
    hamilt::set_fock(mf, &psp, sHeff_skij, false);

    // Obtains MO coefficients and energies from the given mean-field object
    methods::update_MOs(sMO_skia, sE_ska, sHeff_skij, sS_skij, mf.nbnd_k_ibz());
    mu = methods::update_mu(mu, mf, sE_ska, beta);
    methods::update_Dm(sDm_skij, sMO_skia, sE_ska, mu, beta);
  }
  mpi.comm.barrier();
}

// should only be called with HF calculations or hybrid DFT
template<MEMORY_SPACE MEM>
void check_K(mpi_context_t& mpi, std::shared_ptr<mf::MF> &mfobj, double x) {

  // checks that F = H0 + J + K + Vxc
  hamilt::pseudopot V(*mfobj);
  auto all = nda::range::all;
  long nspin = mfobj->nspin();
  long nkpts_ibz = mfobj->nkpts_ibz();
  long nbnd = mfobj->nbnd();
  auto mfocc = mfobj->occ();

  auto sK = make_shared_array<array_view_4d_t>(mpi, {nspin, nkpts_ibz, nbnd, nbnd});
  {
    auto F = hamilt::F<MEM>(*mfobj, mpi.comm);
    auto H0 = hamilt::H0<MEM>(*mfobj, mpi.comm, &V);
    auto Vxc = hamilt::Vxc<MEM>(*mfobj, mpi.comm);

    nda::array<ComplexType,3> occ(nspin,nkpts_ibz,nbnd);
    occ() = mfocc(all,nda::range(nkpts_ibz),all);
    auto J = hamilt::Vhartree<MEM>(*mfobj, mpi.comm, &V, occ);

    //F.local() -= ( H0.local() + J.local() + Vxc.local());
    nda::tensor::add(ComplexType(1.0),H0.local(),ComplexType(1.0),J.local());
    nda::tensor::add(ComplexType(1.0),Vxc.local(),ComplexType(1.0),J.local());
    nda::tensor::add(ComplexType(-1.0),J.local(),ComplexType(1.0),F.local());
    math::nda::gather_to_shm(F, sK);
  }
  mpi.node_comm.barrier();

  auto sK2 = make_shared_array<array_view_4d_t>(
      mpi.comm, mpi.internode_comm, mpi.node_comm, {nspin, nkpts_ibz, nbnd, nbnd});
  {
    methods::thc_reader_t thc(mfobj,
                              methods::make_thc_reader_ptree(0.0, "", "incore", "test.h5", "bdft",
                                                             1e-8, mfobj->ecutrho(), 1, 1024));
    methods::solvers::hf_t hf("ignore_g0");

    auto sS_skij = make_shared_array<array_view_4d_t>(
        mpi.comm, mpi.internode_comm, mpi.node_comm, {nspin, nkpts_ibz, nbnd, nbnd});
    hamilt::set_ovlp(*mfobj, sS_skij);

    nda::array<ComplexType,4> occ4d(nspin,nkpts_ibz,nbnd,nbnd);
    occ4d() = ComplexType(0.0);
    for( int s=0; s<nspin; s++ )
      for( int k=0; k<nkpts_ibz; k++ ) {
        for( int a=0; a<nbnd; a++ )
          occ4d(s,k,a,a) = mfocc(s,k,a);
      }
    hf.evaluate(sK2, occ4d, thc, sS_skij.local(), false, true);
    mpi.node_comm.barrier();
    if(mpi.node_comm.root()) 
      sK2.local() *= ComplexType(x); 
  }
  mpi.node_comm.barrier();

  auto Abs = nda::map([](ComplexType _x_) { return std::abs(_x_); });
  double norm = -1;
  if (sK.node_comm()->root()) {
    nda::array<RealType,4> res_abs(nspin, nkpts_ibz, nbnd, nbnd);
    res_abs = Abs(sK.local() - sK2.local());
    norm = nda::max_element(res_abs);
  }
  sK.node_comm()->broadcast_n(&norm, 1, 0);
  app_log(2, "Norm of K - K2 = {}", norm);

  utils::ARRAY_EQUAL(sK.local(), sK2.local(), 1e-4);
}

template<MEMORY_SPACE MEM>
void check_Hartree(mpi_context_t& mpi, std::shared_ptr<mf::MF> &mfobj, bool diag_dm=false) {
  hamilt::pseudopot V(*mfobj);
  long nspin = mfobj->nspin();
  long nkpts_ibz = mfobj->nkpts_ibz();
  long nbnd = mfobj->nbnd();
  std::array<long,4> shape = {nspin,nkpts_ibz,nbnd,nbnd};
  auto sDm_skij = make_shared_array<array_view_4d_t>(
      mpi.comm, mpi.internode_comm, mpi.node_comm, shape);
  auto sS_skij = make_shared_array<array_view_4d_t>(
      mpi.comm, mpi.internode_comm, mpi.node_comm, shape);
  get_density_ovlp(mpi, *mfobj, V, 1000, sDm_skij, sS_skij);

  // Hartree from ERI
  auto sJ_skij = make_shared_array<array_view_4d_t>(
      mpi.comm, mpi.internode_comm, mpi.node_comm, shape); 
  methods::thc_reader_t thc(mfobj,
                            methods::make_thc_reader_ptree(0, "", "incore", "", "coqui", 1e-9,
                                                           mfobj->ecutrho(), 1, 1024));
  methods::solvers::hf_t hf;
  hf.evaluate(sJ_skij, sDm_skij.local(), thc, sS_skij.local(), true, false);
  mpi.comm.barrier();

  // Hartree from PW
  auto sJ2_skij = make_shared_array<array_view_4d_t>(
      mpi.comm, mpi.internode_comm, mpi.node_comm, shape); 
  if (diag_dm) {
    memory::array<MEM, ComplexType, 3> Dm_ski(nspin, nkpts_ibz, nbnd);
    for (long s=0; s<mfobj->nspin(); ++s) {
      for (long k=0; k<mfobj->nkpts_ibz(); ++k) {
        auto Dm_sk = sDm_skij.local()(s,k,nda::range::all,nda::range::all);
        Dm_ski(s,k,nda::range::all) = nda::diagonal(Dm_sk);
      }
    }
    auto dJ2 = hamilt::Vhartree<MEM>(*mfobj, mpi.comm, &V, Dm_ski, nda::range(nkpts_ibz),nda::range(nbnd));
    math::nda::gather_to_shm(dJ2, sJ2_skij);
  } else {
    auto dJ2 = hamilt::Vhartree<MEM>(*mfobj, mpi.comm, &V, sDm_skij.local(), nda::range(nkpts_ibz),nda::range(nbnd));
    math::nda::gather_to_shm(dJ2, sJ2_skij);
  }
  sJ2_skij.communicator()->barrier();

  auto Abs = nda::map([](ComplexType _x_) { return std::abs(_x_); });
  double norm = -1;
  if (sJ_skij.node_comm()->root()) {
    nda::array<RealType,4> res_abs(nspin, nkpts_ibz, nbnd, nbnd);
    res_abs = Abs(sJ_skij.local() - sJ2_skij.local());
    norm = nda::max_element(res_abs);
  }
  sJ_skij.node_comm()->broadcast_n(&norm, 1, 0);
  app_log(2, "Norm of J - J2 = {}", norm);

  utils::ARRAY_EQUAL(sJ_skij.local(), sJ2_skij.local(), 1e-5);
}

template<MEMORY_SPACE MEM>
void test_exx_impl(std::shared_ptr<mpi_context_t> &mpi)
{
  SECTION("lih222_hf") 
  {
    auto qe_h5 = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih222_hf", mf::h5_input_type));
    check_K<MEM>(*mpi, qe_h5, 1.00);
  }

  SECTION("GaAs222_hf") 
  {
    auto qe_h5 = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_GaAs222_hf", mf::h5_input_type));
    check_K<MEM>(*mpi, qe_h5, 1.00);
  }

  SECTION("GaAs222_so_hf") 
  {
    auto qe_h5 = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_GaAs222_so_hf", mf::h5_input_type));
    check_K<MEM>(*mpi, qe_h5, 0.25);
  }
}

TEST_CASE("exx", "[hamilt]") {
  auto& mpi = utils::make_unit_test_mpi_context();

  test_exx_impl<HOST_MEMORY>(mpi);
#if defined(ENABLE_DEVICE)
  test_exx_impl<DEVICE_MEMORY>(mpi);
  test_exx_impl<UNIFIED_MEMORY>(mpi);
#endif
}

template<MEMORY_SPACE MEM>
void test_hartree_impl(std::shared_ptr<mpi_context_t> &mpi)
{

  SECTION("lih223") 
  {
    auto qe_h5 = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih223", mf::h5_input_type));
    check_Hartree<MEM>(*mpi, qe_h5);
  }

  SECTION("lih223_inv") 
  {
    auto qe_h5 = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih223_inv", mf::h5_input_type));
    check_Hartree<MEM>(*mpi, qe_h5);
  }

  SECTION("lih223_sym") 
  {
    auto qe_h5 = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih223_sym", mf::h5_input_type));
    check_Hartree<MEM>(*mpi, qe_h5);
  }

  SECTION("lih223_sym_diag") 
  {
    auto qe_h5 = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_lih223_sym", mf::h5_input_type));
    check_Hartree<MEM>(*mpi, qe_h5, true); // diagonal density as the input
  }

  SECTION("GaAs222_so")
  {
    auto qe_h5 = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_GaAs222_so", mf::h5_input_type));
    check_Hartree<MEM>(*mpi, qe_h5, true); // diagonal density as the input
  }

  // Diamond Si with force_symmorphic: the symmetry list has no inversion, so half
  // the BZ is reached by time reversal, and the inversion center is off the FFT
  // grid origin. This exercises the time-reversal branch of v_h (both the full-
  // density and diagonal-density paths), which the LiH/GaAs fixtures do not.
  SECTION("si333_sym")
  {
    auto qe_h5 = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_si333_sym", mf::h5_input_type));
    check_Hartree<MEM>(*mpi, qe_h5);
  }

  SECTION("si333_sym_diag")
  {
    auto qe_h5 = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_si333_sym", mf::h5_input_type));
    check_Hartree<MEM>(*mpi, qe_h5, true); // diagonal density as the input
  }
}

TEST_CASE("hartree", "[hamilt]") {
  auto& mpi = utils::make_unit_test_mpi_context();

  test_hartree_impl<HOST_MEMORY>(mpi);
#if defined(ENABLE_DEVICE)
  test_hartree_impl<DEVICE_MEMORY>(mpi);
  test_hartree_impl<UNIFIED_MEMORY>(mpi);
#endif
}

} // namespace bdft_tests
