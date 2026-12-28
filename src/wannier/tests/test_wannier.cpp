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
#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"

#include "nda/nda.hpp"
#include "nda/h5.hpp"

#include "utilities/mpi_context.h"
#include "utilities/test_common.hpp"
#include "IO/ptree/ptree_utilities.hpp"
#include "mean_field/default_MF.hpp"
#include "wannier/wan90.h"
#include <filesystem>
#include <fstream>

namespace wannier_tests {

  using utils::VALUE_EQUAL;
  using utils::ARRAY_EQUAL;
  namespace mpi3 = boost::mpi3;
  using namespace wannier;

  TEST_CASE("wannier90_library_mode_svo", "[wannier][library_mode]") {
    auto& mpi = utils::make_unit_test_mpi_context();

    auto test_library_mode = [&](std::shared_ptr<mf::MF> &mf, std::string test_name) {
      auto [outdir, prefix] = utils::utest_filename(test_name);

      // Create temporary outdir under current working directory and copy seedname.win there.
      // relative: Wannier90 limits outdir/prefix to 50 characters
      auto tmp_outdir = std::filesystem::path("wannier_tmp_" + prefix);
      auto source_win = std::filesystem::path(outdir) / ".." / "mlwf_dp" / (prefix + ".win");
      auto dest_win = tmp_outdir / (prefix + ".win");
      
      if (mpi->comm.root()) {
        if (std::filesystem::exists(tmp_outdir)) {
          std::filesystem::remove_all(tmp_outdir);
        }
        std::filesystem::create_directories(tmp_outdir);
        std::filesystem::copy_file(source_win, dest_win,
                                   std::filesystem::copy_options::overwrite_existing);
      }
      mpi->comm.barrier();
      
      // Build Wannier90 input parameters from wann.toml (mlwf_dp reference)
      ptree pt;
      pt.put("outdir", tmp_outdir.string());
      pt.put("prefix", prefix);  // CoQuí resolves seedname as outdir + "/" + prefix

      auto make_array_node = [](std::initializer_list<long> values) {
        ptree node;
        for(auto v : values) {
          ptree child;
          child.put_value<long>(v);
          node.push_back(std::make_pair("", child));
        }
        return node;
      };
      pt.add_child("shells.atoms", make_array_node({0L, 1L, 2L, 3L}));
      pt.add_child("shells.sort", make_array_node({0L, 1L, 1L, 1L}));
      pt.add_child("shells.l", make_array_node({2L, 1L, 1L, 1L}));
      pt.add_child("shells.dim", make_array_node({5L, 3L, 3L, 3L}));
      pt.add_child("shells.SO", make_array_node({0L, 0L, 0L, 0L}));
      pt.add_child("shells.irrep", make_array_node({0L, 0L, 0L, 0L}));

      // Sanity check: ensure shells are present in pt
      auto shell_atoms = io::get_array_with_default<long>(pt, "shells.atoms", {});
      REQUIRE(shell_atoms.size() == 4);
      auto shell_dim = io::get_array_with_default<long>(pt, "shells.dim", {});
      REQUIRE(shell_dim.size() == 4);
      
      wannier90_library_mode(*mf, pt);
      mpi->comm.barrier();

      // Load the generated output file
      auto output_file = tmp_outdir / (prefix + ".mlwf.h5");
      nda::array<ComplexType, 4> hopping_out;
      nda::array<ComplexType, 5> proj_mat_out;
      nda::array<double, 3> wan_centres_out;

      {
        h5::file file(output_file.string(), 'r');
        auto grp = h5::group(file).open_group("dft_input");
        nda::h5_read(grp, "hopping", hopping_out);
        nda::h5_read(grp, "proj_mat", proj_mat_out);
        nda::h5_read(grp, "wan_centres", wan_centres_out);
      }

      // Load the reference file (disentangled reference in mlwf_dp)
      std::string reference_file = outdir + "/../mlwf_dp/" + prefix + ".mlwf.h5";
      nda::array<ComplexType, 4> hopping_ref;
      nda::array<ComplexType, 5> proj_mat_ref;
      nda::array<double, 3> wan_centres_ref;

      {
        h5::file file(reference_file, 'r');
        auto grp = h5::group(file).open_group("dft_input");
        nda::h5_read(grp, "hopping", hopping_ref);
        nda::h5_read(grp, "proj_mat", proj_mat_ref);
        nda::h5_read(grp, "wan_centres", wan_centres_ref);
      }

      // Compare shapes
      REQUIRE(hopping_out.shape() == hopping_ref.shape());
      REQUIRE(proj_mat_out.shape() == proj_mat_ref.shape());
      REQUIRE(wan_centres_out.shape() == wan_centres_ref.shape());

      // Compare data with appropriate tolerances
      // Projection matrix comparison with relaxed tolerance due to numerical precision
      ARRAY_EQUAL(proj_mat_out, proj_mat_ref, 1e-6, 1e-8);

      // Hopping/eigenvalue comparison (should be very close)
      ARRAY_EQUAL(hopping_out, hopping_ref, 1e-6, 1e-8);

      // Wannier centres comparison
      ARRAY_EQUAL(wan_centres_out, wan_centres_ref, 1e-6, 1e-8);

      app_log(0, "wannier_tests: Successfully compared generated {}.mlwf.h5 with reference", prefix);
      mpi->comm.barrier();
      
      // Clean up: remove the temporary output directory and all generated Wannier90 files.
      if (mpi->comm.root()) {
        if (std::filesystem::exists(tmp_outdir)) {
          std::filesystem::remove_all(tmp_outdir);
        }
      }
      mpi->comm.barrier();
    };

    SECTION("sym_svo") {
      auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_svo222_sym"));
      test_library_mode(mf, "qe_svo222_sym");
    }

    // keep_multiplets mean field with padded bands above the Wannier window (bands 12-30) vs the same reference as without padding
    SECTION("sym_svo_keep_multiplets") {
      auto [outdir, prefix] = utils::utest_filename("qe_svo222_sym");
      auto mf = std::make_shared<mf::MF>(mf::make_MF(mpi, mf::qe_source, outdir, prefix, mf::h5_input_type, 0.0, 39, /*keep_multiplets=*/true));
      REQUIRE(mf->has_padded_bands());
      test_library_mode(mf, "qe_svo222_sym");
    }
  }

  /**
   * Library mode writes proj_mat in the full num_bands basis when the outer
   * disentanglement window excludes the lowest bands at some k-points.
   *
   * SrVO3 2x2x2 with the outer window starting at 5.7 eV, above the lowest band at
   * 4 of the 8 k-points (nfirstwin > 1 there). Inside the library, Wannier90 stores
   * u_matrix_opt in the basis of the bands inside the outer window at each k; its
   * own _u_dis.mat writer pads that back to the full num_bands basis. The proj_mat
   * from library mode is compared with the one built from the _u.mat/_u_dis.mat
   * files written by the same run (mlwf_h5_from_wannier90_output). 
   */
  TEST_CASE("wannier90_library_mode_outer_window", "[wannier][library_mode]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    auto mf = std::make_shared<mf::MF>(mf::default_MF(mpi, "qe_svo222_sym"));
    auto [outdir, prefix] = utils::utest_filename("qe_svo222_sym");

    auto tmp_outdir = std::filesystem::path("wannier_tmp_outer_window_" + prefix);
    auto source_win = std::filesystem::path(outdir) / ".." / "mlwf_outer_window" / (prefix + ".win");
    if (mpi->comm.root()) {
      if (std::filesystem::exists(tmp_outdir)) std::filesystem::remove_all(tmp_outdir);
      std::filesystem::create_directories(tmp_outdir);
      std::filesystem::copy_file(source_win, tmp_outdir / (prefix + ".win"),
                                 std::filesystem::copy_options::overwrite_existing);
    }
    mpi->comm.barrier();

    auto read_proj_mat = [](std::filesystem::path const& fname) {
      nda::array<ComplexType, 5> proj_mat;
      h5::file file(fname.string(), 'r');
      auto grp = h5::group(file).open_group("dft_input");
      nda::h5_read(grp, "proj_mat", proj_mat);
      return proj_mat;
    };

    ptree pt;
    pt.put("outdir", tmp_outdir.string());
    pt.put("prefix", prefix);
    wannier90_library_mode(*mf, pt);
    mpi->comm.barrier();

    // Read proj_mat directly from the Wannier90 outputs. 
    auto ref_file = tmp_outdir / (prefix + ".from_files.mlwf.h5");
    ptree pt_ref;
    pt_ref.put("outdir", tmp_outdir.string());
    pt_ref.put("prefix", prefix);
    pt_ref.put("h5_filename", ref_file.string());
    mlwf_h5_from_wannier90_output(*mf, pt_ref);
    mpi->comm.barrier();

    auto proj_mat = read_proj_mat(tmp_outdir / (prefix + ".mlwf.h5"));
    auto proj_mat_ref = read_proj_mat(ref_file);
    REQUIRE(proj_mat.shape() == proj_mat_ref.shape());

    // the lowest band lies below the outer window at some k
    auto all = nda::range::all;
    long nk_below = 0;
    for (long ik = 0; ik < proj_mat_ref.extent(0); ++ik)
      if (nda::max_element(nda::abs(proj_mat_ref(ik, all, all, all, 0))) == 0.0) ++nk_below;
    REQUIRE(nk_below > 0);

    ARRAY_EQUAL(proj_mat, proj_mat_ref, 1e-8, 1e-8);
    mpi->comm.barrier();

    if (mpi->comm.root()) std::filesystem::remove_all(tmp_outdir);
    mpi->comm.barrier();
  }

  /**
   * Bands dropped by keep_multiplets inside the Wannier window (SrVO3 2x2x2, 14 Wannier functions, bands from 12 up).
   * 1. Outer window up to 30 eV: 39 bands with keep_multiplets vs all 40 bands. The dropped bands lie above 30 eV, so the Wannier functions are
   *    the same.
   * 2. No dis_win_max: the dropped bands have no weight and proj_mat is orthonormal at every k-point.
   */
  TEST_CASE("wannier90_library_mode_padded_window", "[wannier][library_mode]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    auto all = nda::range::all;
    auto [outdir, prefix] = utils::utest_filename("qe_svo222_sym");
    auto tmp_outdir = std::filesystem::path("wannier_tmp_padded_" + prefix);

    auto run = [&, outdir = outdir, prefix = prefix](int nbnd, bool keep_multiplets, std::string win_max) {
      mf::MF mf = mf::make_MF(mpi, mf::qe_source, outdir, prefix, mf::h5_input_type, 0.0, nbnd, keep_multiplets);
      if (mpi->comm.root()) {
        std::filesystem::remove_all(tmp_outdir);
        std::filesystem::create_directories(tmp_outdir);
        std::ofstream win(tmp_outdir / (prefix + ".win"));
        win << "num_wann = 14\nnum_bands = " << nbnd - 11 << "\nexclude_bands : 1-11\n"
            << "begin projections\nV:dxz,dyz,dxy\nV:dz2,dx2-y2\nO:p\nend projections\n"
            << "dis_win_min = 2.0\n" << win_max << "dis_froz_min = 2.0\ndis_froz_max = 15.5\ndis_num_iter = 200\nnum_iter = 50\n";
      }
      mpi->comm.barrier();
      ptree pt;
      pt.put("outdir", tmp_outdir.string());
      pt.put("prefix", prefix);
      wannier90_library_mode(mf, pt);
      mpi->comm.barrier();
      nda::array<ComplexType, 5> proj_mat;   // (nk, nspin, shell, wannier, band)
      {
        h5::file file((tmp_outdir / (prefix + ".mlwf.h5")).string(), 'r');
        auto grp = h5::group(file).open_group("dft_input");
        nda::h5_read(grp, "proj_mat", proj_mat);
      }
      mpi->comm.barrier();
      if (mpi->comm.root()) std::filesystem::remove_all(tmp_outdir);
      mpi->comm.barrier();
      return std::make_tuple(proj_mat, mf.nbnd_k(), mf.eigval()(0, all, all));
    };

    auto [P, nbnd_k, e] = run(39, true, "dis_win_max = 30.0\n");
    auto [P_ref, nbnd_k_ref, e_ref] = run(40, false, "dis_win_max = 30.0\n");
    long n_dropped = 0;
    for (long ik = 0; ik < nbnd_k.size(); ++ik)
      for (long n = nbnd_k(ik); n < 39; ++n) {
        ++n_dropped;
        REQUIRE(e_ref(ik, n) / 3.674932540e-2 > 30.0);
      }
    REQUIRE(n_dropped > 0);
    ARRAY_EQUAL(P, nda::make_regular(P_ref(all, all, all, all, nda::range(28))), 1e-6, 1e-8);

    auto [P2, nbnd_k2, e2] = run(39, true, "");
    for (long ik = 0; ik < P2.extent(0); ++ik) {
      for (long n = nbnd_k2(ik); n < 39; ++n) REQUIRE(nda::max_element(nda::abs(P2(ik, 0, 0, all, n - 11))) == 0.0);
      nda::matrix<ComplexType> p = P2(ik, 0, 0, all, all);
      nda::matrix<ComplexType> pp = p * nda::dagger(p);
      ARRAY_EQUAL(pp, nda::matrix<ComplexType>(nda::eye<ComplexType>(14)), 1e-8, 1e-8);
    }
  }

  /**
   * The k-points of the .win file in reversed order vs no kpoints block (mean-field order), SrVO3 2x2x2, isolated t2g bands 21-23:
   * kpts, hopping and proj_mat of mlwf.h5 belong to the same k-point in both, from library mode and from the Wannier90 output files.
   */
  TEST_CASE("wannier90_kpoint_order", "[wannier][library_mode]") {
    auto& mpi = utils::make_unit_test_mpi_context();
    auto [outdir, prefix] = utils::utest_filename("qe_svo222_sym");
    auto mf = mf::default_MF(mpi, "qe_svo222_sym");
    auto kpts = mf.kpts_crystal();
    auto tmp_outdir = std::filesystem::path("wannier_tmp_korder_" + prefix);

    struct result_t { nda::array<double, 2> kpts; nda::array<ComplexType, 4> hopping; nda::array<ComplexType, 5> proj_mat; };
    // {library mode, from the output files of the same run}
    auto run = [&, prefix = prefix](bool reversed) {
      if (mpi->comm.root()) {
        std::filesystem::remove_all(tmp_outdir);
        std::filesystem::create_directories(tmp_outdir);
        std::ofstream win(tmp_outdir / (prefix + ".win"));
        win << "num_wann = 3\nnum_bands = 3\nexclude_bands : 1-20,24-40\nbegin projections\nV:dxz,dyz,dxy\nend projections\n"
            << "num_iter = 50\nwrite_u_matrices = true\nwrite_xyz = true\n";
        if (reversed) {
          win << "begin kpoints\n" << std::setprecision(12) << std::fixed;
          for (long ik = kpts.extent(0) - 1; ik >= 0; --ik) win << kpts(ik, 0) << " " << kpts(ik, 1) << " " << kpts(ik, 2) << "\n";
          win << "end kpoints\n";
        }
      }
      mpi->comm.barrier();
      ptree pt;
      pt.put("outdir", tmp_outdir.string());
      pt.put("prefix", prefix);
      wannier90_library_mode(mf, pt);
      mpi->comm.barrier();
      auto files_h5 = tmp_outdir / (prefix + ".from_files.mlwf.h5");
      pt.put("h5_filename", files_h5.string());
      mlwf_h5_from_wannier90_output(mf, pt);
      mpi->comm.barrier();
      auto read = [](std::filesystem::path const& name) {
        result_t r;
        h5::file file(name.string(), 'r');
        auto grp = h5::group(file).open_group("dft_input");
        nda::h5_read(grp, "kpts", r.kpts);
        nda::h5_read(grp, "hopping", r.hopping);
        nda::h5_read(grp, "proj_mat", r.proj_mat);
        return r;
      };
      std::array<result_t, 2> r = {read(tmp_outdir / (prefix + ".mlwf.h5")), read(files_h5)};
      mpi->comm.barrier();
      if (mpi->comm.root()) std::filesystem::remove_all(tmp_outdir);
      mpi->comm.barrier();
      return r;
    };

    auto ref = run(false), rev = run(true);
    for (int i = 0; i < 2; ++i) {
      auto diff = [](auto const& a, auto const& b) {
        double d = 0.0, n = 0.0;
        for (long j = 0; j < a.size(); ++j) { d += std::norm(a.data()[j] - b.data()[j]); n += std::norm(b.data()[j]); }
        return std::sqrt(d / n);
      };
      double dk = diff(rev[i].kpts, ref[i].kpts), dh = diff(rev[i].hopping, ref[i].hopping), dp = diff(rev[i].proj_mat, ref[i].proj_mat);
      app_log(1, "wannier90_kpoint_order, {}: reversed vs mean-field order: kpts {:.2e}, hopping {:.2e}, proj_mat {:.2e}",
              i == 0 ? "library mode" : "output files", dk, dh, dp);
      CHECK(dk < 1e-10);
      CHECK(dh < 1e-8);
      CHECK(dp < 1e-6);
    }
  }

} // wannier_tests
