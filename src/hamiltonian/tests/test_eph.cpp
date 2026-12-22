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

#include <filesystem>
#include <complex>
#include <cmath>
#include <string>
#include <vector>

#include "configuration.hpp"
#include "IO/AppAbort.hpp"
#include "IO/app_loggers.h"
#include "utilities/mpi_context.h"

#include "h5/h5.hpp"
#include "nda/nda.hpp"
#include "nda/h5.hpp"
#include "utilities/test_common.hpp"

#include "mean_field/mf_utils.hpp"
#include "hamiltonian/pseudo/pseudopot.h"
#include "orbitals/eph_vertex.h"
#include "mean_field/default_MF.hpp"
#include "mean_field/symmetry/unfold_bz.h"
#include "utilities/lr_utils.hpp"

namespace bdft_tests
{

/**
 * End-to-end validation of the bare electron-phonon vertex assembled from CoQuí
 * quantities only (the C++ side of coqui.compute_bare_eph_vertex), against the
 * g_bare that Quantum ESPRESSO stores in its elph file.
 *
 * The vertex is reassembled exactly as Mf::compute_bare_eph_vertex does:
 *     dv = pseudopot::build_dvloc_ion(mf, q)     // ionic (NLCC-free) dvloc, Ha
 *     g  = orbitals::eph_vertex_local(mf, dv, q) // local part
 *     g += pseudopot::eph_vertex_nonlocal(mf, q) // nonlocal projector part
 * giving g(nspin, nmode, nk, nb, nb) in Hartree.
 *
 * Units/layout conventions (identical to the validate_gbare_allq.py reference
 * script): QE g_bare is Rydberg and column-major in the band pair, so the
 * reference is  ref(mode,k,m,n) = 0.5 * gqe(k,mode,n,m)  with the interleaved
 * complex decoded as raw[...,2j]+i*raw[...,2j+1]. The compared quantity is the
 * relative error ||g - ref|| / ||ref|| over the first-min(nb) band block, with
 * NO fitting.
 *
 * Fixture (see tests/unit_test_files/qe/si_eph/README.md):
 *   - <prefix>.coqui.h5 : QE MF carrying the "vloc_radial" group (written by the
 *                         patched pw2coqui); loaded with mf::h5_input_type.
 *   - elph_bare.iq{N}.h5 : QE reference per q-point, datasets "xq_cryst" (3) and
 *                          "g_bare" (nk, nmode, nb, 2*nb) interleaved real (Ry).
 * The fixture may not be committed yet; the test skips cleanly if it is absent
 * so the suite stays green until the reference data is provided.
 */
TEST_CASE("eph_bare_vertex", "[eph]")
{
  auto& mpi = utils::make_unit_test_mpi_context();

  std::string source_path = PROJECT_SOURCE_DIR;
  std::string dir    = source_path + "/tests/unit_test_files/qe/si_eph/";
  std::string prefix = "Si";

  std::string mf_h5 = dir + prefix + ".coqui.h5";
  if(not std::filesystem::exists(mf_h5)) {
    WARN("eph fixture not found (" << mf_h5 << "); skipping eph vertex test.");
    return;
  }

  // Enumerate the committed reference q-points elph_bare.iq{N}.h5 (contiguous from 1).
  std::vector<std::string> elph_files;
  for(int iq = 1; ; ++iq) {
    std::string f = dir + "elph_bare.iq" + std::to_string(iq) + ".h5";
    if(std::filesystem::exists(f)) elph_files.push_back(std::move(f));
    else break;
  }
  if(elph_files.empty()) {
    WARN("no elph_bare.iq*.h5 reference under " << dir << "; skipping eph vertex test.");
    return;
  }

  // QE MF; needs h5 input so build_dvloc_ion can read the "vloc_radial" group.
  auto mf = mf::make_MF(mpi, mf::qe_source, dir, prefix, mf::h5_input_type);
  long nb = mf.nbnd();

  const double RY_TO_HA = 0.5;
  const double tol      = 1e-6;

  hamilt::pseudopot pp(mf);

  for(auto const& fname : elph_files) {
    // phonon wavevector in crystal coordinates
    nda::array<double,1> q_cryst;
    {
      h5::file fin(fname, 'r');
      h5::group gin(fin);
      nda::h5_read(gin, "xq_cryst", q_cryst);
    }

    // Assemble g = g_loc + g_nl (collective) exactly as compute_bare_eph_vertex.
    auto dv = pp.build_dvloc_ion(mf, q_cryst());                    // (nmode,nnr) Ha
    auto g  = orbitals::eph_vertex_local<HOST_MEMORY>(mf, dv(), q_cryst());
    g += pp.eph_vertex_nonlocal(mf, q_cryst());                     // (nspin,nmode,nk,nb,nb)

    if(not mpi->comm.root()) continue;

    // QE reference g_bare: (nk, nmode, nb_ref, 2*nb_ref) interleaved real, Rydberg.
    nda::array<double,4> raw;
    {
      h5::file fin(fname, 'r');
      h5::group gin(fin);
      nda::h5_read(gin, "g_bare", raw);
    }
    long nk = raw.shape(0), nmode = raw.shape(1), nb_ref = raw.shape(2);
    long nc = std::min(nb, nb_ref);   // compared band block

    // rel err over the first-nc band block:
    //   pred(mode,k,m,n) = g(0,mode,k,m,n)
    //   ref (mode,k,m,n) = 0.5 * gqe(k,mode,n,m)   (Ry->Ha, Fortran (m,n) transpose)
    double num2 = 0.0, den2 = 0.0;
    for(long mode = 0; mode < nmode; ++mode)
      for(long k = 0; k < nk; ++k)
        for(long m = 0; m < nc; ++m)
          for(long n = 0; n < nc; ++n) {
            std::complex<double> pred = g(0, mode, k, m, n);
            std::complex<double> ref  = RY_TO_HA *
                std::complex<double>(raw(k, mode, n, 2*m), raw(k, mode, n, 2*m + 1));
            num2 += std::norm(pred - ref);
            den2 += std::norm(ref);
          }
    double rel = (den2 > 0.0) ? std::sqrt(num2 / den2) : std::sqrt(num2);
    app_log(2, "  eph g_bare  q=({:.3f},{:.3f},{:.3f})  rel err = {:.3e}",
            q_cryst(0), q_cryst(1), q_cryst(2), rel);
    CHECK(rel < tol);
  }
}

// Local bare vertex at q against the one at q + G0 for reciprocal lattice vectors G0: equal, since k+q and k+q+G0 are the
// same stored k-point. The FFT grid of qe_si333_sym (15,15,15) is tight: with G taken from the box centred at G = 0 instead of
// the one with the smallest |q+G| the difference is 9.5e-6. The mean field is unfolded, since the vertex needs the full BZ.
TEST_CASE("eph_local_vertex_q_periodic", "[eph]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto mf_sym = mf::default_MF(mpi, "qe_si333_sym", mf::h5_input_type);
  std::string prefix = "unfold_eph_local_q_periodic";
  mf::unfold_mf(mf_sym, prefix + ".h5");
  mpi->comm.barrier();
  auto mf = mf::make_MF(mpi, mf::bdft_source, "./", prefix, mf::h5_input_type);
  hamilt::pseudopot pp(mf);
  auto g_local = [&](nda::array<double,1> const& q) {
    auto dv = pp.build_dvloc_ion(mf, q());
    return orbitals::eph_vertex_local<HOST_MEMORY>(mf, dv(), q());
  };

  auto kpts = mf.kpts_crystal();
  int const G0[4][3] = {{-1,0,0}, {1,0,0}, {-1,-1,-1}, {1,-1,0}};
  double err_max = 0.0;
  // 1. q = k - k_0 for every k-point: all q of the mesh
  for(long ik=0; ik<mf.nkpts(); ++ik) {
    nda::array<double,1> q(3), qG(3);
    for(int d=0; d<3; ++d) q(d) = kpts(ik,d) - kpts(0,d);
    auto g = g_local(q);
    for(auto const& G : G0) {
      for(int d=0; d<3; ++d) qG(d) = q(d) + G[d];
      auto gG = g_local(qG);
      if(not mpi->comm.root()) continue;
      // 2. ||g(q+G0) - g(q)|| / ||g(q)||
      double num2 = 0.0, den2 = 0.0;
      for(long i=0; i<g.size(); ++i) {
        num2 += std::norm(gG.data()[i] - g.data()[i]);
        den2 += std::norm(g.data()[i]);
      }
      err_max = std::max(err_max, std::sqrt(num2/den2));
    }
  }
  app_log(2, "  eph local vertex: max_q,G0 |g(q+G0) - g(q)| / |g(q)| = {:.3e}, FFT grid ({},{},{})", err_max,
          mf.fft_grid_dim(0), mf.fft_grid_dim(1), mf.fft_grid_dim(2));
  if(mpi->comm.root()) {
    CHECK(err_max < 1e-11);
    std::filesystem::remove(prefix + ".h5");
  }
}

/**
 * Bare e-ph vertex on the unfolded mean field of a symmetric system (mf::unfold_mf, projectors copied from the pw2coqui
 * full-BZ group with the Miller shift -G0) against the one on a no-symmetry calculation of the same system (separate QE
 * run, so its orbital gauge, band phases and k order are its own), at q = 0 and q != 0. Compared through the correlation
 * matrix of the modes
 *   C(mode1,mode2) = sum_{s,k} sum_{m,n in occ} conj(g(s,mode1,k,m,n)) g(s,mode2,k,m,n)
 * which is invariant under unitary rotations of the occupied manifold at k and k+q and under the k order. The full
 * matrix is compared, including the cross-atom blocks (Li-H). Nonlocal part only: no symmetric fixture carries the
 * vloc_radial group that the local part needs, so the local part of the unfolded mean field (compute_bare_eph_vertex)
 * is not tested here.
 * The rel err of C is 7.5e-9 to 9e-9 (cause not verified); the tolerances are 1e-7.
 * Measured negative controls (rel err of C at q = 0, lih222 / lih223): unfold_mf without the Miller shift -G0 (4 of the 8
 * k of lih222 and 1 of the 12 k of lih223 have G0 != 0): 0.17 / 0.068; unfold_mf copying the projectors of the IBZ k
 * instead of those of the matched full-BZ k: 0.078 / 0.092.
 * At q != 0 the number of k whose k and k+q have different symmetry operations is required to be non-zero.
 */
TEST_CASE("unfold_mf_eph_vertex", "[eph]")
{
  auto& mpi = utils::make_unit_test_mpi_context();
  auto& comm = mpi->comm;

  // correlation matrix C of the modes of g (root only), broadcast
  auto correlation = [&](nda::array<ComplexType,5> const& g, long nocc) {
    long nmodes = 0;
    if(comm.root()) nmodes = g.shape(1);
    comm.broadcast_n(&nmodes, 1, 0);
    nda::array<ComplexType,2> C = nda::zeros<ComplexType>(nmodes, nmodes);
    if(comm.root()) {
      for(long s=0; s<g.shape(0); ++s)
        for(long k=0; k<g.shape(2); ++k)
          for(long m=0; m<nocc; ++m)
            for(long n=0; n<nocc; ++n)
              for(long a=0; a<nmodes; ++a)
                for(long b=0; b<nmodes; ++b)
                  C(a,b) += std::conj(g(s,a,k,m,n)) * g(s,b,k,m,n);
    }
    comm.broadcast_n(C.data(), C.size(), 0);
    return C;
  };

  auto frobenius = [](nda::array<ComplexType,2> const& A) {
    double x = 0.0;
    for(auto const& v : A) x += std::norm(v);
    return std::sqrt(x);
  };

  auto run = [&](std::string src_sym, std::string src_nosym, mf::mf_input_file_type_e ft, std::string prefix,
                 std::vector<std::array<double,3>> qs) {
    // Symmetric and no-symmetry systems; occupied bands of the latter
    auto mf_sym = mf::default_MF(mpi, src_sym, ft);
    auto mf_nosym = mf::default_MF(mpi, src_nosym, ft);
    long nocc = 0;
    for(long n=0; n<mf_nosym.nbnd(); ++n) if(mf_nosym.occ()(0,0,n) > 0.5) ++nocc;
    REQUIRE(nocc > 0);

    // Unfolded mean field and its pseudopotential
    mf::unfold_mf(mf_sym, prefix + ".h5");
    comm.barrier();
    auto mf_unfold = mf::make_MF(mpi, mf::bdft_source, "./", prefix, mf::h5_input_type);
    REQUIRE(mf_unfold.nkpts() == mf_nosym.nkpts());
    hamilt::pseudopot pp(mf_unfold);
    for(auto const& qa : qs) {
      // Reference C of the no-symmetry system
      nda::array<double,1> q = {qa[0], qa[1], qa[2]};
      hamilt::pseudopot pp_n(mf_nosym);
      auto C_n = correlation(pp_n.eph_vertex_nonlocal(mf_nosym, q()), nocc);
      double nC = frobenius(C_n);
      REQUIRE(nC > 1e-6);
      bool q0 = (std::abs(qa[0]) + std::abs(qa[1]) + std::abs(qa[2]) < 1e-12);

      // number of k whose k and k+q are unfolded by different operations
      nda::array<int,1> kpq(mf_sym.nkpts());
      auto kc = mf_sym.kpts_crystal();
      utils::calculate_kpq_map(kc, q, kpq);
      long n_diff_ops = 0;
      for(long ik=0; ik<mf_sym.nkpts(); ++ik) if(mf_sym.kp_symm(ik) != mf_sym.kp_symm(kpq(ik))) ++n_diff_ops;

      // C of the unfolded mean field and its error, in total and in the cross-atom block
      auto C_unfold = correlation(pp.eph_vertex_nonlocal(mf_unfold, q()), nocc);
      double eC = frobenius(nda::array<ComplexType,2>(C_unfold - C_n)) / nC;
      // cross-atom block: the largest |C(a,b)| with a, b on different atoms
      double x_n = 0.0, x_err = 0.0;
      for(long a=0; a<C_n.shape(0); ++a)
        for(long b=0; b<C_n.shape(1); ++b)
          if(a/3 != b/3) { x_n = std::max(x_n, std::abs(C_n(a,b))); x_err = std::max(x_err, std::abs(C_unfold(a,b) - C_n(a,b))); }
      app_log(2, "unfold_mf_eph_vertex {} q=({},{},{}): rel err of C = {:.3e}, |C| = {:.3e}; cross-atom: max|C| = {:.3e}, max err = {:.3e}; k,k+q with different ops: {}/{}",
              prefix, qa[0], qa[1], qa[2], eC, nC, x_n, x_err, n_diff_ops, mf_sym.nkpts());
      if(q0) REQUIRE(x_n > 1e-6 * nC); // the cross-atom block is not zero at q = 0 (it is ~1e-10 at the q != 0 points below)
      else REQUIRE(n_diff_ops > 0);
      REQUIRE(eC < 1e-7);
      REQUIRE(x_err < 1e-7 * nC);
    }
    comm.barrier();
    if(comm.root()) std::filesystem::remove(prefix + ".h5");
    comm.barrier();
  };

  SECTION("lih222") { run("qe_lih222_sym", "qe_lih222", mf::h5_input_type, "unfold_mf_eph_lih222",
                          {{0,0,0}, {0.5,0,0}, {0.5,0.5,0}, {0,0.5,0.5}, {0.5,0.5,0.5}}); }
  SECTION("lih223") { run("qe_lih223_sym", "qe_lih223", mf::h5_input_type, "unfold_mf_eph_lih223",
                          {{0,0,0}, {0.5,0,0}, {0.5,0.5,1.0/3.0}, {0,0.5,1.0/3.0}, {0.5,0,2.0/3.0}}); }
}

/**
 * Regression test for the bare second-order electron-phonon vertex g2_bare
 * (q=0), the C++ side of coqui.compute_bare_eph_vertex_d2. There is no external
 * QE reference for g2, so this compares against a committed gold reference
 * (g2_bare_ref.h5) frozen from a validated run: it guards against regressions in
 * the compact atom-diagonal assembly and the k-distributed gather.
 *
 * The vertex is assembled exactly as Mf::compute_bare_eph_vertex_d2:
 *     g2  = pseudopot::eph_vertex_nonlocal_d2(mf)   // (nspin,nat,3,3,nk,nb,nb)
 *     d2v = pseudopot::build_d2vloc_ion(mf)         // (6*nat, nnr) local d2V at q=0
 *     gp  = orbitals::eph_vertex_local(mf, d2v, 0)  // local part
 *     g2(s,ka,i,j) += gp(s,6*ka+p)  (+ transpose for i!=j)   // scatter on root
 * All three are root-only (full on rank 0, empty elsewhere), so the assembly and
 * comparison happen on rank 0. If the gold reference is missing it is generated
 * with nda::h5_write and the test WARNs (rerun to validate) — the same
 * skip-cleanly convention as the g_bare test above.
 */
TEST_CASE("eph_bare_vertex_d2", "[eph]")
{
  auto& mpi = utils::make_unit_test_mpi_context();

  std::string source_path = PROJECT_SOURCE_DIR;
  std::string dir    = source_path + "/tests/unit_test_files/qe/si_eph/";
  std::string prefix = "Si";

  std::string mf_h5 = dir + prefix + ".coqui.h5";
  if(not std::filesystem::exists(mf_h5)) {
    WARN("eph fixture not found (" << mf_h5 << "); skipping eph g2 vertex test.");
    return;
  }

  auto mf = mf::make_MF(mpi, mf::qe_source, dir, prefix, mf::h5_input_type);
  hamilt::pseudopot pp(mf);

  // Assemble g2 = nonlocal + local d2 part, exactly as compute_bare_eph_vertex_d2.
  auto g2  = pp.eph_vertex_nonlocal_d2(mf);      // (nspin,nat,3,3,nk,nb,nb) root only
  auto d2v = pp.build_d2vloc_ion(mf);            // (6*nat, nnr) Ha
  nda::array<double,1> q0(3); q0() = 0.0;
  auto gp  = orbitals::eph_vertex_local<HOST_MEMORY>(mf, d2v(), q0());
  static constexpr int pi[6] = {0, 1, 2, 0, 0, 1};
  static constexpr int pj[6] = {0, 1, 2, 1, 2, 2};
  if(g2.size() > 0) {   // root only; non-root arrays are empty
    long nspin = g2.shape(0), nat = g2.shape(1), nk = g2.shape(4), nb = g2.shape(5);
    for(long s=0; s<nspin; ++s)
      for(long ka=0; ka<nat; ++ka)
        for(int p=0; p<6; ++p) {
          int i = pi[p], j = pj[p];
          for(long k=0; k<nk; ++k)
            for(long m=0; m<nb; ++m)
              for(long n=0; n<nb; ++n) {
                ComplexType v = gp(s, 6*ka+p, k, m, n);
                g2(s, ka, i, j, k, m, n) += v;
                if(i != j) g2(s, ka, j, i, k, m, n) += v;
              }
        }
  }

  if(not mpi->comm.root()) return;

  const double tol = 1e-8;
  std::string ref = dir + "g2_bare_ref.h5";
  if(not std::filesystem::exists(ref)) {
    h5::file fout(ref, 'w');
    h5::group gout(fout);
    nda::h5_write(gout, "g2_bare", g2);
    WARN("generated g2 gold reference " << ref << "; rerun to validate.");
    return;
  }

  nda::array<ComplexType,7> g2ref;
  {
    h5::file fin(ref, 'r');
    h5::group gin(fin);
    nda::h5_read(gin, "g2_bare", g2ref);
  }
  REQUIRE(g2.shape() == g2ref.shape());

  double num2 = 0.0, den2 = 0.0;
  for(long i=0; i<g2.size(); ++i) {
    num2 += std::norm(g2.data()[i] - g2ref.data()[i]);
    den2 += std::norm(g2ref.data()[i]);
  }
  double rel = (den2 > 0.0) ? std::sqrt(num2 / den2) : std::sqrt(num2);
  app_log(2, "  eph g2_bare (q=0)  rel err vs gold = {:.3e}", rel);
  CHECK(rel < tol);
}

} // namespace bdft_tests
