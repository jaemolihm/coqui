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
#include "configuration.hpp"
#include <complex>
#include "stdio.h"
#include <filesystem>

#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"
#include "mpi3/shared_communicator.hpp"

#include "IO/AppAbort.hpp"
#include "IO/app_loggers.h"
#include "utilities/test_common.hpp"
#include "utilities/symmetry.hpp"

#include "nda/nda.hpp"
#include "nda/blas.hpp"
#include "numerics/fft/nda.hpp"
#include "numerics/distributed_array/nda.hpp"

#include "grids/r_grids.hpp"
#include "grids/g_grids.hpp"
#include "mean_field/distributed_orbital_readers.hpp"
#include "mean_field/MF.hpp"
#include "mean_field/default_MF.hpp"
#include "mean_field/mf_utils.hpp"
#include "mean_field/properties.hpp"
#include "mean_field/active_bands.hpp"

#include "mean_field/symmetry/bz_symmetry.hpp"
#include "mean_field/symmetry/unfold_bz.h"
//#include "hamiltonian/one_body_hamiltonian.hpp"

namespace bdft_tests
{

using utils::VALUE_EQUAL;
using utils::ARRAY_EQUAL;
template<int N>
using shape_t = std::array<long,N>;

TEST_CASE("mf_xml", "[mean_field]") {
  auto& mpi = utils::make_unit_test_mpi_context(); 
  auto [outdir,prefix] = utils::utest_filename(mf::qe_source);
  {
    mf::qe::qe_readonly qe(mpi,outdir, prefix);
    mf::MF mfobj(qe);
  }
  auto mfobj = mf::make_MF(mpi, mf::qe_source, outdir, prefix);

  REQUIRE(mfobj.nelec() > 0);
  { auto b = mfobj.nspin(); REQUIRE(b>=0); REQUIRE(b<2);} 
  { [[maybe_unused]] auto b = mfobj.noncolin(); }
  { [[maybe_unused]] auto b = mfobj.spinorbit(); }

  REQUIRE(mfobj.fft_grid_size() > 0); 
  REQUIRE(mfobj.fft_grid_dim()(0) > 0);

  REQUIRE(mfobj.lattv().shape()[0] == 3);
  REQUIRE(mfobj.recv().shape()[0] == 3);
  REQUIRE(mfobj.ecutrho() > 0.0);

  REQUIRE(mfobj.nkpts() > 0);
  REQUIRE(mfobj.kpts().shape()[0] == mfobj.nkpts());
  REQUIRE(mfobj.k_weight().shape()[0] == mfobj.nkpts());
  REQUIRE(mfobj.Qpts().shape()[0] == mfobj.nkpts());
  REQUIRE(mfobj.qk_to_k2().shape()[0] == mfobj.nkpts());
  REQUIRE(mfobj.qminus().shape()[0] == mfobj.nkpts());

  REQUIRE(mfobj.nbnd() > 0);
  REQUIRE(mfobj.occ().shape()[0] > 0);
  REQUIRE(mfobj.eigval().shape()[0] > 0);

  {
    auto wfc_g = mfobj.wfc_truncated_grid();
    long ngm = wfc_g->size();
    nda::array<ComplexType, 1> Orb(ngm);
    mfobj.get_orbital('w',0,0,0,Orb(nda::range::all));
    ComplexType ov = 0.0;
    for( auto& v: Orb )
      ov += v * std::conj(v);
    VALUE_EQUAL(ov, 1.0);
  }

  {
    auto wfc_g = mfobj.wfc_truncated_grid();
    long ngm = wfc_g->size();
    nda::array<ComplexType, 3> Og(1,2,mfobj.fft_grid_size());
    nda::array<ComplexType, 3> Ow(1,2,ngm);
    mfobj.get_orbital_set('g',0,{0,1},{0,2},Og);
    mfobj.get_orbital_set('w',0,{0,1},{0,2},Ow);

    nda::array<ComplexType, 2> OwC(2,ngm);
    OwC = nda::dagger(Ow(0,nda::ellipsis{}));
    nda::array<ComplexType, 2> ov(2,2);
    nda::blas::gemm(1.0, Ow(0,nda::ellipsis{}),
                         OwC, 0.0, ov);

    for(int i=0; i<2; ++i)
      for(int j=0; j<2; ++j)
        if(i==j)
          VALUE_EQUAL(ov(i,j),1.0);
        else
          VALUE_EQUAL(ov(i,j),0.0);

    nda::array<ComplexType, 2> OgC(2,mfobj.fft_grid_size());
    OgC = nda::dagger(Og(0,nda::ellipsis{}));
    nda::blas::gemm(1.0, Og(0,nda::ellipsis{}),
                         OgC, 0.0, ov);

    for(int i=0; i<2; ++i)
      for(int j=0; j<2; ++j)
        if(i==j)
          VALUE_EQUAL(ov(i,j),1.0);
        else
          VALUE_EQUAL(ov(i,j),0.0);
  }
  mfobj.close();

}

TEST_CASE("qe_orbs", "[mean_field]") {
  auto& mpi = utils::make_unit_test_mpi_context(); 
  auto [outdir,prefix] = utils::utest_filename(mf::qe_source);
  auto mfobj = mf::make_MF(mpi, mf::qe_source, outdir, prefix);

  using local_Array_t = memory::array<HOST_MEMORY, ComplexType, 4>;
  auto dPsi_k = mf::read_distributed_orbital_set<local_Array_t>(mfobj, mpi->comm, 'w');
  auto dPsi_g = mf::read_distributed_orbital_set<local_Array_t>(mfobj, mpi->comm, 'g');
  auto dPsi_r = mf::read_distributed_orbital_set<local_Array_t>(mfobj, mpi->comm, 'r');

  //h5::file file("Orb_qe.h5", 'w');
  //h5::group grp(file);
  //nda::h5_write(grp, "Orb_k", dPsi_k.local(), false);
  //nda::h5_write(grp, "Orb_g", dPsi_g.local(), false);
  //nda::h5_write(grp, "Orb_r", dPsi_r.local(), false);
}

TEST_CASE("qe_orbs_pw_split", "[mean_field]") {
  // read_distributed_orbital_set on PW-split grids (read on spin/k/band, then redistributed) vs
  // a direct get_orbital_set of each rank's slice; then at most one wfc file left open per rank
  auto& mpi = utils::make_unit_test_mpi_context();
  auto [outdir,prefix] = utils::utest_filename(mf::qe_source);
  auto mfobj = mf::make_MF(mpi, mf::qe_source, outdir, prefix);
  long np = mpi->comm.size();
  long nspin = mfobj.nspin(), nk = mfobj.nkpts_ibz(), nb = mfobj.nbnd(), npol = mfobj.npol();
  long ngm = mfobj.wfc_truncated_grid()->size();
  REQUIRE(npol == 1);

  nda::array<ComplexType,4> Psi(nspin,nk,nb,ngm);
  for( long s=0; s<nspin; ++s )
    mfobj.get_orbital_set('w',s,{0,nk},{0,nb},Psi(s,nda::ellipsis{}));

  {
    auto dPsi = mf::read_distributed_orbital_set<memory::array<HOST_MEMORY,ComplexType,5>>(
                  mfobj,mpi->comm,'w',{1,1,1,1,np},{0,nspin},{0,nk},{0,nb},{1,1,1,1,1});
    auto s = dPsi.local_range(0), k = dPsi.local_range(1), b = dPsi.local_range(2), g = dPsi.local_range(4);
    REQUIRE(dPsi.grid() == std::array<long,5>{1,1,1,1,np});
    REQUIRE(nda::max_element(nda::abs(dPsi.local()(nda::range::all,nda::range::all,nda::range::all,0,nda::range::all)
                                       - Psi(s,k,b,g))) == 0.0);
  }
  {
    auto dPsi = mf::read_distributed_orbital_set<memory::array<HOST_MEMORY,ComplexType,4>>(
                  mfobj,mpi->comm,'w',{1,1,1,np},{0,nspin},{0,nk},{0,nb},{1,1,1,1});
    auto s = dPsi.local_range(0), k = dPsi.local_range(1), b = dPsi.local_range(2), g = dPsi.local_range(3);
    REQUIRE(dPsi.grid() == std::array<long,4>{1,1,1,np});
    REQUIRE(nda::max_element(nda::abs(dPsi.local() - Psi(s,k,b,g))) == 0.0);
  }
  {
    auto dPsi = mf::read_distributed_orbital_set<memory::array<HOST_MEMORY,ComplexType,2>>(
                  mfobj,mpi->comm,'w',{1,np},{0,nspin},{0,nk},{0,nb},{1,1});
    auto i = dPsi.local_range(0), g = dPsi.local_range(1);
    REQUIRE(dPsi.grid() == std::array<long,2>{1,np});
    auto Psi2D = nda::reshape(Psi, std::array<long,2>{nspin*nk*nb,ngm});
    REQUIRE(nda::max_element(nda::abs(dPsi.local() - Psi2D(i,g))) == 0.0);
  }

  long nopen = 0;
  for( auto const& e : std::filesystem::directory_iterator("/proc/self/fd") ) {
    std::error_code ec;
    auto f = std::filesystem::read_symlink(e.path(), ec).filename().string();
    if( not ec and f.starts_with("wfc") and f.ends_with(".hdf5") ) ++nopen;
  }
  REQUIRE(nopen <= 1);
  mfobj.close();
}

TEST_CASE("qe_rho", "[mean_field]") {
  auto& mpi = utils::make_unit_test_mpi_context(); 
  auto [outdir,prefix] = utils::utest_filename(mf::qe_source);
  auto mfobj = mf::make_MF(mpi, mf::qe_source, outdir, prefix);

  grids::distributed_r_grid g(mfobj.fft_grid_dim(), mfobj.lattv(), mpi->comm,{mpi->comm.size(),1,1});
  // charge density
  auto rho = mf::distributed_charge_density(mfobj,g);
}

TEST_CASE("pyscf_h5", "[mean_field]") {
  auto& mpi = utils::make_unit_test_mpi_context(); 
  auto [outdir,prefix] = utils::utest_filename(mf::pyscf_source);
  {
    mf::pyscf::pyscf_readonly pyscf(mpi, outdir, prefix);
    mf::MF mfobj(pyscf);
  }
  auto mfobj = mf::make_MF(mpi, mf::pyscf_source, outdir, prefix);
  // unit cell info
  REQUIRE(mfobj.nelec() > 0);
  auto a = mfobj.lattv();
  auto b = mfobj.recv();
  REQUIRE( a.shape() == shape_t<2>{3,3} );
  REQUIRE( b.shape() == shape_t<2>{3,3} );
  REQUIRE(mfobj.volume() > 0);
  REQUIRE(mfobj.madelung() > 0);

  // BZ info
  auto nkpts = mfobj.nkpts();
  REQUIRE(nkpts > 0);
  REQUIRE( mfobj.kpts().shape() == shape_t<2>{nkpts, 3} );
  REQUIRE( mfobj.Qpts().shape() == shape_t<2>{nkpts, 3} );
  REQUIRE( mfobj.qk_to_k2().shape() == shape_t<2>{nkpts, nkpts} );
  REQUIRE(mfobj.qminus().shape(0) == nkpts);

  // basis info
  auto nbnd = mfobj.nbnd();
  REQUIRE(nbnd > 0);
  auto fft_mesh = mfobj.fft_grid_dim();
  REQUIRE(mfobj.fft_grid_size() == fft_mesh(0)*fft_mesh(1)*fft_mesh(2) );
}

TEST_CASE("pyscf_orbs", "[mean_field]") {
  auto& mpi = utils::make_unit_test_mpi_context(); 

  auto [outdir,prefix] = utils::utest_filename(mf::pyscf_source);
  auto mfobj = mf::make_MF(mpi, mf::pyscf_source, outdir, prefix);

  using local_Array_t = memory::array<HOST_MEMORY, ComplexType, 4>;
  auto dPsi_g = mf::read_distributed_orbital_set<local_Array_t>(mfobj, mpi->comm, 'g');
  auto dPsi_r = mf::read_distributed_orbital_set<local_Array_t>(mfobj, mpi->comm, 'r');
}

TEST_CASE("pyscf_rho", "[mean_field]") {
  auto& mpi = utils::make_unit_test_mpi_context(); 
  auto [outdir,prefix] = utils::utest_filename(mf::pyscf_source);
  auto mfobj = mf::make_MF(mpi, mf::pyscf_source, outdir, prefix);

  grids::distributed_r_grid g(mfobj.fft_grid_dim(), mfobj.lattv(), mpi->comm,{mpi->comm.size(),1,1});
  // charge density
  auto rho = mf::distributed_charge_density(mfobj,g);

  //h5::file file("rho_pyscf.h5", 'w');
  //h5::group grp(file);
  //nda::h5_write(grp, "rho", rho.local(), false);
}

TEST_CASE("bz_symm", "[mean_field]") 
{
  auto world = boost::mpi3::environment::get_world_instance();
  if(world.root()) {
    h5::file file("dummy_symm.h5", 'w');
    h5::group grp(file);
    h5::group sgrp = grp.create_group("System");
    mf::bz_symm::gamma_point_h5(sgrp);
  }
  world.barrier();
  {
    h5::file file("dummy_symm.h5", 'r');
    h5::group grp(file);
    h5::group sgrp = grp.open_group("System");
    REQUIRE( mf::bz_symm::can_init_from_h5(sgrp) );
  }
  world.barrier();
  mf::bz_symm s("dummy_symm.h5"); 
  REQUIRE( s.nkpts == 1 );
  REQUIRE( s.nqpts == 1 );
  REQUIRE( s.kpts == nda::array<double,2>{{0,0,0}} );
  REQUIRE( s.Qpts == nda::array<double,2>{{0,0,0}} );
  REQUIRE( s.symm_list.size() == 1 );
  world.barrier();
  if(world.root()) {
    remove("dummy_symm.h5");
  }
  world.barrier();
 
  auto s1 = mf::bz_symm::gamma_point_instance();
  REQUIRE( s1.nkpts == 1 );
  REQUIRE( s1.nqpts == 1 );
  REQUIRE( s1.kpts == nda::array<double,2>{{0,0,0}} );
  REQUIRE( s1.Qpts == nda::array<double,2>{{0,0,0}} );
  REQUIRE( s1.symm_list.size() == 1 );
  world.barrier(); 
}

// qk_to_k2 / qminus of QE mean fields (built by utils::calculate_Qpt_maps) against the brute-force search
TEST_CASE("qpt_maps_qe", "[mean_field]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  for(std::string src : {"qe_lih222", "qe_lih222_sym", "qe_lih223", "qe_lih223_sym", "qe_si333_sym"}) {
    auto mf = mf::default_MF(mpi, src);
    long nk = mf.nkpts();
    // crystal coordinates: x_crys(d) = sum_j lattv(d,j) x(j) / (2 pi)
    nda::array<double,2> Q_crys(nk, 3);
    for(long iq=0; iq<nk; ++iq)
      for(int d=0; d<3; ++d) {
        Q_crys(iq,d) = 0.0;
        for(int j=0; j<3; ++j) Q_crys(iq,d) += mf.lattv(d,j)*mf.Qpts(iq,j)/(2.0*M_PI);
      }
    nda::array<double,2> k_crys = mf.kpts_crystal();
    nda::array<int,2> qk_ref(nk, nk);
    nda::array<int,1> qm_ref(nk);
    utils::calculate_Qpt_maps_bruteforce(mpi->comm, k_crys, Q_crys, qk_ref, qm_ref);
    nda::array<int,2> qk_fast(nk, nk);
    nda::array<int,1> qm_fast(nk);
    // all five are complete Gamma-centred grids
    bool fast = utils::calculate_Qpt_maps_regular_grid(mf.kp_grid(), k_crys, Q_crys, qk_fast, qm_fast);
    app_log(2, "qpt_maps_qe: {} nk = {} regular-grid path = {}", src, nk, fast);
    REQUIRE( fast );
    REQUIRE( qk_fast == qk_ref );
    REQUIRE( qm_fast == qm_ref );
    REQUIRE( nda::array<int,2>(mf.qk_to_k2()) == qk_ref );
    REQUIRE( nda::array<int,1>(mf.qminus()) == qm_ref );
  }
}


TEST_CASE("model_mf", "[mean_field]")
{
  auto& mpi = utils::make_unit_test_mpi_context(); 

  std::string prefix = "dummy.model";
  int ns = 1;
  int nk = 1;
  int nb = 4;
  double nel = 2.0;
  { // construct through h5
    if(mpi->comm.root()) {

      h5::file file("dummy_symm.h5", 'w');
      h5::group grp(file);
      h5::group sgrp = grp.create_group("System");
      mf::bz_symm::gamma_point_h5(sgrp);
      mf::bz_symm symm("dummy_symm.h5");

      auto h = nda::array<ComplexType,4>::zeros({ns,nk,nb,nb});
      auto d = nda::array<ComplexType,4>::zeros({ns,nk,nb,nb});
      auto f = nda::array<ComplexType,4>::zeros({ns,nk,nb,nb});

      mf::model::model_system m(mpi,"./",prefix,symm,ns,1,nel,h,d,f);
      m.save(prefix+".h5");
      remove("dummy_symm.h5");
    }
    mpi->comm.barrier();

    mf::model::model_readonly m(mpi,"./",prefix,-1);
    mf::MF mf(m);

    REQUIRE(mf.nspin() == ns);
    REQUIRE(mf.nbnd() == nb);
    REQUIRE(mf.nelec() == nel);
    mpi->comm.barrier();

    if(mpi->comm.root())
      remove("dummy.model.h5");
    mpi->comm.barrier();
  }

  { // construct directly
    auto symm = mf::bz_symm::gamma_point_instance();

    auto h = nda::array<ComplexType,4>::zeros({ns,nk,nb,nb});
    auto d = nda::array<ComplexType,4>::zeros({ns,nk,nb,nb});
    auto f = nda::array<ComplexType,4>::zeros({ns,nk,nb,nb});

    mf::model::model_system m_sys(mpi,"./",prefix,symm,ns,1,nel,h,d,f);
    mf::MF mf(mf::model::model_readonly{m_sys});

    REQUIRE(mf.nspin() == ns);
    REQUIRE(mf.nbnd() == nb);
    REQUIRE(mf.nelec() == nel);
    mpi->comm.barrier();
  }

}

TEST_CASE("symmetry_tools", "[mean_field]")
{
  auto& mpi = utils::make_unit_test_mpi_context(); 

  SECTION("transform_k2g")
  {
    auto mf = mf::default_MF(mpi, "qe_lih223_sym", mf::h5_input_type);
   
    auto wfc_g = mf.wfc_truncated_grid();
    auto mesh = mf.fft_grid_dim(); 
    long ngm = wfc_g->size();
    nda::array<long,1> k2g(ngm,0);
    grids::map_truncated_grid_to_fft_grid(*wfc_g, mesh, k2g);
    auto symm_list = mf.symm_list();
    nda::array<ComplexType,1> *Xft = nullptr;
    nda::stack_array<double, 3> Gs;
    Gs() = 0; // Gs = ??? , these should be stored in sys! 

    nda::array<long,1> k2g_h(k2g);
    utils::transform_k2g(false,symm_list[1],Gs,mesh,mf.kpts(0),k2g_h,Xft);

#if defined(ENABLE_DEVICE)
    auto k2g_d = memory::to_memory_space<DEVICE_MEMORY>(k2g);
    utils::transform_k2g(false,symm_list[1],Gs,mesh,mf.kpts(0),k2g_d,Xft);
    auto k2g_d_h = nda::to_host(k2g_d); 
    ARRAY_EQUAL(k2g_d_h,k2g_h); 
#endif
  }
}


// mf::unfold_mf: the unfolded mean field written from a symmetry-reduced mean field and reloaded as bdft against the
// mean field it came from. Orbitals of the unfolded mean field at every k equal get_orbital_set of the parent
// bitwise (rotated at symmetry k, conjugated at time-reversal k), the k list and eigenvalues are the parent's,
// and the unfolded mean field has the identity as its only symmetry. qe_lih222_sym has no time-reversal k;
// qe_lih223_sym and qe_si333_sym do. This is a round trip (the writer is get_orbital_set), so it tests the writer
// and loader plumbing; the gauge rule itself is tested by the THC collocation, H0 and HF restart comparisons on the unfolded mean field.
TEST_CASE("unfold_mf", "[mean_field]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto& comm = mpi->comm;

  auto check_unfold = [&](mf::MF& mf_sym, std::string prefix, bool has_trev) {
    long nkpts = mf_sym.nkpts();
    long nbnd = mf_sym.nbnd();
    long nspin = mf_sym.nspin();
    long ngm = mf_sym.wfc_truncated_grid()->size();
    REQUIRE( mf_sym.nkpts_ibz() < nkpts );
    // only the fixtures with time-reversal k exercise the conjugation
    auto trev = mf_sym.kp_trev();
    REQUIRE( std::any_of(trev.begin(), trev.end(), [](bool b) { return b; }) == has_trev );

    // Unfolded mean field, reloaded as bdft
    mf::unfold_mf(mf_sym, prefix + ".h5");
    comm.barrier();
    auto mf_unfold = mf::make_MF(mpi, mf::bdft_source, "./", prefix, mf::h5_input_type);

    // Sizes, symmetry, k weights, k list and eigenvalues against the parent
    REQUIRE( mf_unfold.nkpts() == nkpts );
    REQUIRE( mf_unfold.nkpts_ibz() == nkpts );
    REQUIRE( mf_unfold.nspin() == nspin );
    REQUIRE( mf_unfold.nbnd() == nbnd );
    REQUIRE( mf_unfold.symm_list().size() == 1 );
    // the unfolded mean field has nkpts equivalent k: its k_weight is 1/nkpts at every k (the parent's is per IBZ k)
    REQUIRE( mf_unfold.k_weight().size() == nkpts );
    for(long ik=0; ik<nkpts; ++ik) VALUE_EQUAL( mf_unfold.k_weight(ik), 1.0/double(nkpts), 1e-14 );
    REQUIRE( mf_unfold.occ().shape(1) == nkpts );
    REQUIRE( mf_unfold.wfc_truncated_grid()->size() == ngm );
    auto kv = mf_unfold.kp_trev();
    REQUIRE( not std::any_of(kv.begin(), kv.end(), [](bool b) { return b; }) );
    for(long ik=0; ik<nkpts; ++ik)
      for(int i=0; i<3; ++i) {
        VALUE_EQUAL( mf_unfold.kpts_crystal(ik,i), mf_sym.kpts_crystal(ik,i), 1e-10 );
        VALUE_EQUAL( mf_unfold.kpts(ik,i), mf_sym.kpts(ik,i), 1e-10 );
      }
    for(long is=0; is<nspin; ++is)
      for(long ik=0; ik<nkpts; ++ik)
        for(long n=0; n<nbnd; ++n)
          REQUIRE( mf_unfold.eigval()(is,ik,n) == mf_sym.eigval()(is,ik,n) );

    // Orbitals at every k against get_orbital_set of the parent
    nda::array<ComplexType,2> psi_sym(nbnd, ngm), psi_unfold(nbnd, ngm);
    double max_diff = 0.0, max_conj_gap = 0.0;
    for(long is=0; is<nspin; ++is)
      for(long ik=0; ik<nkpts; ++ik) {
        mf_sym.get_orbital_set('w', is, ik, nda::range(nbnd), psi_sym);
        mf_unfold.get_orbital_set('w', is, ik, nda::range(nbnd), psi_unfold);
        max_diff = std::max(max_diff, nda::max_element(nda::abs(psi_sym - psi_unfold)));
        // size of the error a missing conjugation at time-reversal k would give
        if(mf_sym.kp_trev(ik))
          max_conj_gap = std::max(max_conj_gap, nda::max_element(nda::abs(nda::conj(psi_sym) - psi_sym)));
      }
    REQUIRE( max_diff == 0.0 );
    if(has_trev) REQUIRE( max_conj_gap > 1e-2 );
    comm.barrier();
    if(comm.root()) std::filesystem::remove(prefix + ".h5");
    comm.barrier();
  };

  SECTION("qe_h5_lih222") {
    auto mf_sym = mf::default_MF(mpi, "qe_lih222_sym", mf::h5_input_type);
    check_unfold(mf_sym, "unfold_mf_qe_h5_222", false);
  }
  SECTION("qe_h5") {
    auto mf_sym = mf::default_MF(mpi, "qe_lih223_sym", mf::h5_input_type);
    check_unfold(mf_sym, "unfold_mf_qe_h5", true);
  }
  SECTION("qe_h5_si333") {
    auto mf_sym = mf::default_MF(mpi, "qe_si333_sym", mf::h5_input_type);
    check_unfold(mf_sym, "unfold_mf_qe_si333", true);
  }
}

// drop_split_multiplets=true against the cut-window control (false): per-k nbnd_k star-invariance, zero-padded
// orbitals/eigenvalues/occupations, D-matrix unitarity, and unfold_mf round-trip persistence of Orbitals/nbnd_k.
// Tolerances: the D-matrix unitarity error of closed multiplets is <= 3e-7 on qe_si333_sym (loose QE convergence of
// the fixture) -> 1e-6, and round-off on qe_lih222_sym -> 1e-12.
TEST_CASE("drop_split_multiplets", "[mean_field]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto& comm = mpi->comm;

  auto max_dmat_unitarity_err = [](mf::MF const& m) {
    long nqsym = m.qsymms().extent(0);
    long nk_ibz = m.nkpts_ibz();
    long nb = m.nbnd();
    double max_err = 0.0;
    for(long s = 1; s < nqsym; ++s) {
      for(long ik = 0; ik < nk_ibz; ++ik) {
        auto [cjg, Dp] = m.symmetry_rotation(s, ik);
        nda::matrix<ComplexType> D(nb, nb);
        D() = ComplexType(0.0);
        for(long r = 0; r < nb; ++r) {
          auto row = (*Dp)[r];
          auto cols = row.columns();
          auto vals = row.values();
          for(long p = 0; p < cols.size(); ++p) D(r, cols(p)) = vals(p);
        }
        max_err = std::max(max_err, utils::max_unitary_deviation(D));
      }
    }
    return max_err;
  };

  auto check_padding = [](mf::MF& m) {
    long nb = m.nbnd();
    long nk = m.nkpts();
    long ngm = m.wfc_truncated_grid()->size();
    nda::array<ComplexType, 2> psi(nb, ngm);
    for(long ik = 0; ik < nk; ++ik) {
      int nb_k = m.nbnd_k(ik);
      REQUIRE(nb_k == m.nbnd_k(m.kp_to_ibz(ik)));
      m.get_orbital_set('w', 0, ik, nda::range(nb), psi);
      for(int ib = nb_k; ib < nb; ++ib) {
        REQUIRE(m.eigval(0, ik, ib) == 0.0);
        REQUIRE(m.occ(0, ik, ib) == 0.0);
        REQUIRE(nda::max_element(nda::abs(psi(ib, nda::range::all))) == 0.0);
      }
    }
  };

  // si333 nbnd=6: the window cut splits a multiplet at ik=0,1 (control: false, D not unitary), against
  // drop_split_multiplets=true (nbnd_k closed per IBZ k; D unitary to the fixture's convergence)
  SECTION("si333_nb6_drop") {
    auto [outdir, prefix] = utils::utest_filename("qe_si333_sym");

    auto mf_none = mf::make_MF(mpi, mf::qe_source, outdir, prefix, mf::h5_input_type, 0.0, 6, false);
    REQUIRE(not mf_none.has_padded_bands());
    REQUIRE(mf_none.nbnd() == 6);
    REQUIRE(max_dmat_unitarity_err(mf_none) > 1e-2);

    auto mf_drop = mf::make_MF(mpi, mf::qe_source, outdir, prefix, mf::h5_input_type, 0.0, 6, true);
    REQUIRE(mf_drop.has_padded_bands());
    REQUIRE(mf_drop.nbnd() == 6);
    REQUIRE(mf_drop.nbnd_k(0) == 4);
    REQUIRE(mf_drop.nbnd_k(1) == 5);
    REQUIRE(mf_drop.nbnd_k(2) == 6);
    REQUIRE(mf_drop.nbnd_k(3) == 6);
    REQUIRE(max_dmat_unitarity_err(mf_drop) < 1e-6);
    check_padding(mf_drop);

    // unfold_mf round trip keeps Orbitals/nbnd_k and the zero-padded orbitals
    std::string unf = "unfold_drop_split_multiplets_si333";
    mf::unfold_mf(mf_drop, unf + ".h5");
    comm.barrier();
    auto mf_unf = mf::make_MF(mpi, mf::bdft_source, "./", unf, mf::h5_input_type);
    REQUIRE(mf_unf.has_padded_bands());
    REQUIRE(mf_unf.nbnd() == mf_drop.nbnd());
    for(int ik = 0; ik < mf_drop.nkpts(); ++ik)
      REQUIRE(mf_unf.nbnd_k(ik) == mf_drop.nbnd_k(ik));
    check_padding(mf_unf);
    comm.barrier();
    if(comm.root()) std::filesystem::remove(unf + ".h5");
    comm.barrier();
  }

  // lih222 nbnd=7 with drop_split_multiplets=true: D unitary to round-off and zero padding
  SECTION("lih222_nb7_drop") {
    auto [outdir, prefix] = utils::utest_filename("qe_lih222_sym");

    auto mf_drop = mf::make_MF(mpi, mf::qe_source, outdir, prefix, mf::h5_input_type, 0.0, 7, true);
    REQUIRE(mf_drop.has_padded_bands());
    REQUIRE(mf_drop.nbnd() == 7);
    REQUIRE(max_dmat_unitarity_err(mf_drop) < 1e-12);
    check_padding(mf_drop);
  }

  // si333 with all 8 file bands (nbnd=-1): the pair 6,7 at ik=2 (gap 2.9e-8) is a complete doublet, so the
  // unitarity of D on the top group is 2e-7 (loose QE convergence, tolerance 1e-6) and nothing is dropped:
  // nbnd_k = 8 everywhere (control that the unitarity stage keeps closed top multiplets)
  SECTION("si333_file_top_closed_doublet") {
    auto [outdir, prefix] = utils::utest_filename("qe_si333_sym");
    auto mf_drop = mf::make_MF(mpi, mf::qe_source, outdir, prefix, mf::h5_input_type, 0.0, -1, true);
    REQUIRE(not mf_drop.has_padded_bands());
    REQUIRE(mf_drop.nbnd() == 8);
    REQUIRE(max_dmat_unitarity_err(mf_drop) < 1e-6);
  }

  // drop_nonunitary_top_multiplets on the 6-band qe_si333_sym window (drop_split_multiplets=false): no band lies
  // above the window, so the eigenvalue stage (mf::nbnd_k_from_eigvals) keeps 6 everywhere, and only the unitarity of D
  // on the top group drops the cut multiplets: nbnd_k = {4, 5, 6, 6}. The test builds the 6-band eigenvalue window by
  // hand from the qe_readonly(nbnd=6) eigenvalues, so the eigenvalue stage cannot see bands 6 and 7 of the file.
  SECTION("file_top_unitarity") {
    auto [outdir, prefix] = utils::utest_filename("qe_si333_sym");
    mf::qe::qe_readonly ro(mpi, outdir, prefix, 0.0, 6, mf::h5_input_type, false);

    nda::array<double, 3> eigval(1, ro.nkpts_ibz(), ro.nbnd());
    for(long ik = 0; ik < ro.nkpts_ibz(); ++ik)
      for(long ib = 0; ib < ro.nbnd(); ++ib) eigval(0, ik, ib) = ro.get_sys().eigval(0, ik, ib);
    auto nbnd_k_eig = mf::nbnd_k_from_eigvals(eigval, ro.nkpts_ibz(), ro.nbnd());
    for(long ik = 0; ik < ro.nkpts_ibz(); ++ik) REQUIRE(nbnd_k_eig(ik) == 6);

    auto nbnd_k_unitarity = mf::drop_nonunitary_top_multiplets(ro, ro.bz().symm_list);
    REQUIRE(nbnd_k_unitarity(0) == 4);
    REQUIRE(nbnd_k_unitarity(1) == 5);
    REQUIRE(nbnd_k_unitarity(2) == 6);
    REQUIRE(nbnd_k_unitarity(3) == 6);
  }

  // bdft reader on a file without Orbitals/nbnd_k: the unfolded 8-band qe_si333_sym (drop_split_multiplets=false)
  // read with nbnd=6 and drop_split_multiplets=true gives the same nbnd_k as the qe reader ({4, 5, 6, 6})
  SECTION("bdft_read_drop_without_file_nbnd_k") {
    auto [outdir, prefix] = utils::utest_filename("qe_si333_sym");
    auto mf_qe = mf::make_MF(mpi, mf::qe_source, outdir, prefix, mf::h5_input_type, 0.0, -1, false);
    std::string unf = "unfold_bdft_drop_si333";
    mf::unfold_mf(mf_qe, unf + ".h5");
    comm.barrier();

    auto mf_drop = mf::make_MF(mpi, mf::bdft_source, "./", unf, mf::h5_input_type, 0.0, 6, true);
    REQUIRE(mf_drop.has_padded_bands());
    REQUIRE(mf_drop.nbnd() == 6);
    REQUIRE(mf_drop.nbnd_k(0) == 4);
    REQUIRE(mf_drop.nbnd_k(1) == 5);
    REQUIRE(mf_drop.nbnd_k(2) == 6);
    REQUIRE(mf_drop.nbnd_k(3) == 6);
    check_padding(mf_drop);

    auto mf_none = mf::make_MF(mpi, mf::bdft_source, "./", unf, mf::h5_input_type, 0.0, 6, false);
    REQUIRE(not mf_none.has_padded_bands());
    comm.barrier();
    if(comm.root()) std::filesystem::remove(unf + ".h5");
    comm.barrier();
  }
}

// Pure functions of the band-layout policy on eigenvalue arrays. Each block compares a function against the
// band count (or group list) worked out by hand.
TEST_CASE("active_band_policy", "[mean_field]")
{
  double tol = utils::degenerate_eigval_tol;

  // degenerate_group_bounds: three levels spaced 0.75 tol (total spread 1.5 tol) are one group, the next level
  // 10 tol above starts another
  SECTION("chained_levels_form_one_group") {
    nda::array<double, 1> ev = {-1.0, 0.0, 0.75 * tol, 1.5 * tol, 10.0};
    auto bounds = utils::degenerate_group_bounds(ev);
    REQUIRE(bounds == std::vector<int>{0, 1, 4, 5});
  }

  // nbnd_k_from_eigvals on the chained spectrum: a target of 3 cuts the chain (bands 1..3), so it backs up to 1;
  // a target of 4 ends the chain and is kept. Control: the dense spectrum with no chain keeps the target.
  SECTION("cutoff_follows_chain") {
    nda::array<double, 3> ev(1, 1, 5);
    ev(0, 0, nda::range::all) = nda::array<double, 1>{-1.0, 0.0, 0.75 * tol, 1.5 * tol, 10.0};
    REQUIRE(mf::nbnd_k_from_eigvals(ev, 1, 3)(0) == 1);
    REQUIRE(mf::nbnd_k_from_eigvals(ev, 1, 4)(0) == 4);
    REQUIRE(mf::nbnd_k_from_eigvals(ev, 1, 5)(0) == 5);
  }

  // nbnd_k_from_eigvals on a stored active spectrum [-1, 0] zero-padded to [-1, 0, 0, 0], with the stored active
  // count 2 given: a target of 3 keeps the 2 stored bands (the padding is not a level); the same call without the
  // stored count reads the padding as a degenerate partner of band 1 and backs up to 1 band.
  SECTION("cutoff_capped_at_stored_active_count") {
    nda::array<double, 3> ev(1, 1, 4);
    ev(0, 0, nda::range::all) = nda::array<double, 1>{-1.0, 0.0, 0.0, 0.0};
    nda::array<int, 1> n_active = {2};
    REQUIRE(mf::nbnd_k_from_eigvals(ev, 1, 3, n_active)(0) == 2);
    REQUIRE(mf::nbnd_k_from_eigvals(ev, 1, 3)(0) == 1);
  }

  // active_count_after_dropping_open_groups on groups {0}, {1,2,3}, {4}: the probe tests whole groups only,
  // top first. Closed top group keeps 5 bands; an open top group falls to the chain end 4; when the chain is
  // open too the count falls to 1; when even the lowest group is open the answer is 0 (the caller aborts).
  SECTION("probe_tests_whole_groups_down_to_the_lowest") {
    std::vector<int> bounds = {0, 1, 4, 5};
    std::vector<std::pair<int, int>> tested;
    auto closed_if = [&](std::vector<std::pair<int, int>> closed_groups) {
      return [&tested, closed_groups](int b, int e) {
        tested.emplace_back(b, e);
        return std::find(closed_groups.begin(), closed_groups.end(), std::make_pair(b, e)) != closed_groups.end();
      };
    };
    REQUIRE(mf::active_count_after_dropping_open_groups(bounds, closed_if({{4, 5}})) == 5);
    REQUIRE(mf::active_count_after_dropping_open_groups(bounds, closed_if({{1, 4}})) == 4);
    REQUIRE(mf::active_count_after_dropping_open_groups(bounds, closed_if({{0, 1}})) == 1);
    REQUIRE(mf::active_count_after_dropping_open_groups(bounds, closed_if({})) == 0);
    for(auto [b, e] : tested) REQUIRE(std::find(bounds.begin(), bounds.end(), b) != bounds.end());
    // a single remaining band that is not closed
    REQUIRE(mf::active_count_after_dropping_open_groups({0, 1}, closed_if({})) == 0);
  }

  // nbnd_k_mismatch: stored layout against the layout in use. A missing stored layout (empty array) is a
  // legacy all-active file: it matches a dense mean field and not a padded one; a padded file does not match a
  // dense mean field; two layouts of the same shape that differ at one k do not match.
  SECTION("layout_compatibility") {
    nda::array<int, 1> dense = {4, 4, 4};
    nda::array<int, 1> padded = {4, 3, 4};
    nda::array<int, 1> padded2 = {3, 4, 4};
    nda::array<int, 1> missing;
    REQUIRE(mf::nbnd_k_mismatch(missing, dense, 4).empty());
    REQUIRE(not mf::nbnd_k_mismatch(missing, padded, 4).empty());
    REQUIRE(not mf::nbnd_k_mismatch(padded, dense, 4).empty());
    REQUIRE(not mf::nbnd_k_mismatch(dense, padded, 4).empty());
    REQUIRE(mf::nbnd_k_mismatch(padded, padded, 4).empty());
    REQUIRE(not mf::nbnd_k_mismatch(padded, padded2, 4).empty());
    nda::array<int, 1> wrong_size = {4, 4};
    REQUIRE(not mf::nbnd_k_mismatch(wrong_size, dense, 4).empty());
  }
}


} // bdft_tests
