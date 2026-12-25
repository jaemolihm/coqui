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

/**
 * Mean fields with fractional translations, each against its twin without symmetry (the same QE input with
 * nosym and noinv, whose orbitals at every k are computed by QE):
 *  - qe_he3_p3121: He3 in P3_121 (screws t = 1/3, 2/3 along c, R != R^-1), 3x3x2 mesh; some k are reached by time
 *    reversal followed by an operation with a translation
 *  - qe_si222_oh:  Si in Fd-3m with all 48 operations (24 with t), 2x2x2 mesh
 * Only quantities summed over whole degenerate multiplets are compared.
 */

#undef NDEBUG

#include <map>

#include "catch2/catch.hpp"

#include "utilities/mpi_context.h"
#include "utilities/test_common.hpp"
#include "utilities/symmetry.hpp"
#include "utilities/fortran_utilities.h"
#include "numerics/sparse/sparse.hpp"
#include "methods/tests/test_common.hpp"

#include "mean_field/MF.hpp"
#include "mean_field/default_MF.hpp"
#include "hamiltonian/one_body_hamiltonian.hpp"
#include "hamiltonian/pseudo/pseudopot.h"
#include "methods/ERI/eri_utils.hpp"
#include "methods/ERI/thc_reader_t.hpp"
#include "methods/ERI/pivot_symmetry.hpp"

namespace bdft_tests
{
using namespace methods;

namespace {

using mpi_ptr = std::shared_ptr<utils::mpi_context_t<boost::mpi3::communicator>>;

// A pair of mean fields with the first nb bands, a set of whole multiplets at every k
struct twins_t {
  std::shared_ptr<mf::MF> sym, nosym;
  long nb = 0;
};

// nb is the largest band count below the file's at which no k of the twin splits a degenerate multiplet
twins_t load_twins(mpi_ptr& mpi, std::string const& name) {
  auto full = mf::default_MF(mpi, name + "_nosym", mf::h5_input_type);
  long nb = full.nbnd() - 1;
  auto split = [&](long n) {
    for (long k = 0; k < full.nkpts(); ++k)
      if (full.eigval()(0, k, n) - full.eigval()(0, k, n - 1) < 1e-3) return true;
    return false;
  };
  while (nb > 1 and split(nb)) --nb;
  auto load = [&](std::string const& key) {
    auto [outdir, prefix] = utils::utest_filename(key);
    return std::make_shared<mf::MF>(mf::make_MF(mpi, mf::qe_source, outdir, prefix, mf::h5_input_type, 0.0, int(nb)));
  };
  twins_t t{load(name), load(name + "_nosym"), nb};
  // k points reached by time reversal followed by an operation with a translation
  long ntr = 0;
  for (long k = 0; k < t.sym->nkpts(); ++k)
    if (t.sym->kp_trev(k) and utils::has_translation(t.sym->symm_list()[t.sym->kp_symm(k)])) ++ntr;
  app_log(0, "{}: {} bands of {}, {} operations, {} IBZ k of {}, {} k with time reversal and a translation", name, nb,
          full.nbnd(), t.sym->symm_list().size(), t.sym->nkpts_ibz(), t.sym->nkpts(), ntr);
  // every test of this file that uses He3 covers time reversal combined with a translation (Si 2x2x2 has only TRIM)
  if (name == "qe_he3_p3121") REQUIRE(ntr > 0);
  REQUIRE(utils::has_translation(t.sym->symm_list()));
  REQUIRE(t.sym->nkpts_ibz() < t.sym->nkpts());
  REQUIRE(t.nosym->nkpts_ibz() == t.sym->nkpts());
  return t;
}

// index of the k (or q) of `list` equal to x modulo a reciprocal lattice vector, and G0 = list(i) - x
std::pair<long, std::array<long, 3>> find_point(nda::array<double, 2> const& list, nda::array<double, 1> const& x) {
  for (long i = 0; i < list.extent(0); ++i) {
    std::array<long, 3> G0{0, 0, 0};
    bool same = true;
    for (int d = 0; d < 3; ++d) {
      G0[d] = std::lround(list(i, d) - x(d));
      same = same and std::abs(list(i, d) - x(d) - double(G0[d])) < 1e-6;
    }
    if (same) return {i, G0};
  }
  FAIL("point not found");
  return {-1, {0, 0, 0}};
}

// first band of every degenerate multiplet at k, and the end nb
std::vector<long> multiplets(mf::MF const& mf, long k, long nb) {
  std::vector<long> m{0};
  for (long n = 1; n < nb; ++n)
    if (mf.eigval()(0, k, n) - mf.eigval()(0, k, n - 1) > 1e-4) m.push_back(n);
  m.push_back(nb);
  return m;
}

// Density cutoff for which both mean fields get the same THC mesh. The mesh of a mean field with translations must be
// commensurate with them (generate_consistent_fft_mesh), so it can be larger than the twin's at the same cutoff, and
// the pivots are grid indices. Same steps as the THC grid construction with ecut_center = "q".
double common_thc_ecut(mpi_ptr& mpi, twins_t const& t) {
  auto mesh = [&](mf::MF& m, double ecut) {
    nda::array<int, 1> n(3);
    if (std::abs(ecut - m.ecutrho()) < 1e-3) {
      for (int i = 0; i < 3; ++i) n(i) = int(m.fft_grid_dim()(i));
    } else {
      n = grids::find_fft_mesh(mpi->comm, ecut, m.recv(), m.symm_list());
      auto wfc = m.wfc_truncated_grid()->mesh();
      if (n(0) < wfc(0) or n(1) < wfc(1) or n(2) < wfc(2))
        for (int i = 0; i < 3; ++i) n(i) = int(wfc(i));
    }
    auto e = grids::enlarge_mesh_for_shifted_sphere(n, ecut, m.recv(), m.symm_list());
    return std::array<long, 3>{e(0), e(1), e(2)};
  };
  for (double f : {0.6, 0.65, 0.55, 0.7, 0.5, 0.75, 0.45, 0.8, 0.4, 0.85, 0.9, 1.0}) {
    double ecut = f * t.sym->ecutrho();
    if (mesh(*t.sym, ecut) == mesh(*t.nosym, ecut)) return ecut;
  }
  FAIL("no cutoff with a common THC mesh");
  return 0.0;
}

}  // namespace

// The qe xml, coqui.h5 and bdft readers give the same operations (R, ft), k maps and orbitals at every k: the bdft
// copy (written from the coqui.h5 mean field) rotates its stored IBZ orbitals itself. Orbital tolerance: round-off.
TEST_CASE("nonsymmorphic_save_load", "[methods][nonsymmorphic]") {
  auto& mpi = utils::make_unit_test_mpi_context();
  for (std::string name : {"qe_he3_p3121", "qe_si222_oh"}) {
    auto h5 = mf::default_MF(mpi, name, mf::h5_input_type);
    auto xml = mf::default_MF(mpi, name, mf::xml_input_type);
    std::string out = name + "_copy";
    nda::array<std::pair<long, double>, 2> no_orbitals(h5.nkpts_ibz(), 0);
    { auto written = mf::MF(mf::bdft::bdft_readonly(h5, out + ".h5", h5.nbnd(), no_orbitals)); }
    mpi->comm.barrier();
    auto bdft = mf::make_MF(mpi, mf::bdft_source, "./", out, mf::h5_input_type);
    long nk = h5.nkpts(), nb = h5.nbnd(), ngm = h5.wfc_truncated_grid()->size();
    for (auto* other : {&xml, &bdft}) {
      auto a = h5.symm_list();
      auto b = other->symm_list();
      REQUIRE(a.size() == b.size());
      for (long s = 0; s < long(a.size()); ++s) {
        REQUIRE(nda::max_element(nda::abs(a[s].R - b[s].R)) < 1e-10);
        REQUIRE(nda::max_element(nda::abs(a[s].ft - b[s].ft)) < 1e-10);
      }
      for (long k = 0; k < nk; ++k) {
        REQUIRE(h5.kp_symm(k) == other->kp_symm(k));
        REQUIRE(h5.kp_to_ibz(k) == other->kp_to_ibz(k));
        REQUIRE(h5.kp_trev(k) == other->kp_trev(k));
      }
      REQUIRE(other->wfc_truncated_grid()->size() == ngm);
      nda::array<ComplexType, 2> x(nb, ngm), y(nb, ngm);
      double err = 0.0;
      for (long k = 0; k < nk; ++k) {
        h5.get_orbital_set('w', 0, k, nda::range(nb), x);
        other->get_orbital_set('w', 0, k, nda::range(nb), y);
        err = std::max(err, nda::max_element(nda::abs(x - y)));
      }
      app_log(0, "{}: orbitals against the coqui.h5 mean field: {:.3e}", name, err);
      REQUIRE(err < 1e-12);
    }
    mpi->comm.barrier();
    if (mpi->comm.root()) std::remove((out + ".h5").c_str());
    mpi->comm.barrier();
  }
}

// Orbitals at every k, rotated by the reader, against the twin: the overlap matrix of the nb bands (whole multiplets)
// is unitary. Tolerance 1e-6: convergence of the QE diagonalizations. A wrong translation gives O(1).
TEST_CASE("nonsymmorphic_orbitals", "[methods][nonsymmorphic]") {
  auto& mpi = utils::make_unit_test_mpi_context();
  for (std::string name : {"qe_he3_p3121", "qe_si222_oh"}) {
    auto t = load_twins(mpi, name);
    auto const& gs = *t.sym->wfc_truncated_grid();
    auto const& gn = *t.nosym->wfc_truncated_grid();
    nda::array<int, 2> ms(gs.size(), 3), mn(gn.size(), 3);
    utils::generate_miller_index(gs.gv_to_fft(), ms, gs.mesh());
    utils::generate_miller_index(gn.gv_to_fft(), mn, gn.mesh());
    std::map<std::array<long, 3>, long> in_sym;
    for (long i = 0; i < gs.size(); ++i) in_sym[{ms(i, 0), ms(i, 1), ms(i, 2)}] = i;
    nda::array<double, 2> kn = t.nosym->kpts_crystal();
    nda::array<ComplexType, 2> x(t.nb, gs.size()), y(t.nb, gn.size());
    double err = 0.0;
    for (long k = 0; k < t.sym->nkpts(); ++k) {
      auto [kk, G0] = find_point(kn, nda::array<double, 1>(t.sym->kpts_crystal()(k, nda::range::all)));
      t.sym->get_orbital_set('w', 0, k, nda::range(t.nb), x);
      t.nosym->get_orbital_set('w', 0, kk, nda::range(t.nb), y);
      // c_{k+G0}(G) = c_k(G+G0)
      nda::array<ComplexType, 2> M(t.nb, t.nb);
      M() = ComplexType(0.0);
      for (long i = 0; i < gn.size(); ++i) {
        auto it = in_sym.find({mn(i, 0) + G0[0], mn(i, 1) + G0[1], mn(i, 2) + G0[2]});
        if (it == in_sym.end()) continue;
        for (long a = 0; a < t.nb; ++a)
          for (long b = 0; b < t.nb; ++b) M(a, b) += std::conj(x(a, it->second)) * y(b, i);
      }
      err = std::max(err, utils::max_unitary_deviation(nda::matrix<ComplexType>(M)));
      for (long n = 0; n < t.nb; ++n) REQUIRE(std::abs(t.sym->eigval()(0, k, n) - t.nosym->eigval()(0, kk, n)) < 1e-6);
    }
    app_log(0, "{}: max |M M^+ - 1| of the orbital overlaps with the twin: {:.3e}", name, err);
    REQUIRE(err < 1e-6);
  }
}

// D(s,k) of the mean field is unitary on the nb bands for every operation and every k. Tolerance 1e-6 as above.
TEST_CASE("nonsymmorphic_dmatrix", "[methods][nonsymmorphic]") {
  auto& mpi = utils::make_unit_test_mpi_context();
  for (std::string name : {"qe_he3_p3121", "qe_si222_oh"}) {
    auto t = load_twins(mpi, name);
    double err = 0.0;
    for (long s = 1; s < t.sym->qsymms().extent(0); ++s)
      for (long k = 0; k < t.sym->nkpts(); ++k) {
        auto [cjg, Dp] = t.sym->symmetry_rotation(s, k);
        nda::matrix<ComplexType> D(t.nb, t.nb);
        D() = ComplexType(0.0);
        for (long r = 0; r < t.nb; ++r) {
          auto row = (*Dp)[r];
          auto cols = row.columns();
          auto vals = row.values();
          for (long p = 0; p < cols.size(); ++p) D(r, cols(p)) = vals(p);
        }
        err = std::max(err, utils::max_unitary_deviation(D));
      }
    app_log(0, "{}: max |D D^+ - 1|: {:.3e}", name, err);
    REQUIRE(err < 1e-6);
  }
}

// Plane-wave Hartree matrix (both v_h paths: diagonal and full density) of the occupations, traced over every
// multiplet, against the twin at the same k. Tolerance 1e-6 relative to the largest trace: QE convergence.
TEST_CASE("nonsymmorphic_hartree", "[methods][nonsymmorphic]") {
  auto& mpi = utils::make_unit_test_mpi_context();
  for (std::string name : {"qe_he3_p3121", "qe_si222_oh"}) {
    auto t = load_twins(mpi, name);
    auto hartree = [&](mf::MF& m, bool full) {
      hamilt::pseudopot V(m);
      long nk = m.nkpts_ibz();
      nda::array<ComplexType, 3> occ(1, nk, t.nb);
      occ(0, nda::range::all, nda::range::all) = m.occ()(0, nda::range(nk), nda::range(t.nb));
      auto sJ = math::shm::make_shared_array<nda::array_view<ComplexType, 4>>(
          mpi->comm, mpi->internode_comm, mpi->node_comm, {1, nk, t.nb, t.nb});
      if (full) {
        nda::array<ComplexType, 4> Dm(1, nk, t.nb, t.nb);
        Dm() = ComplexType(0.0);
        for (long k = 0; k < nk; ++k)
          for (long n = 0; n < t.nb; ++n) Dm(0, k, n, n) = occ(0, k, n);
        auto J = hamilt::Vhartree<HOST_MEMORY>(m, mpi->comm, &V, Dm, nda::range(nk), nda::range(t.nb));
        math::nda::gather_to_shm(J, sJ);
      } else {
        auto J = hamilt::Vhartree<HOST_MEMORY>(m, mpi->comm, &V, occ, nda::range(nk), nda::range(t.nb));
        math::nda::gather_to_shm(J, sJ);
      }
      mpi->comm.barrier();
      return nda::array<ComplexType, 4>(sJ.local());
    };
    nda::array<double, 2> kn = t.nosym->kpts_crystal();
    for (bool full : {false, true}) {
      auto Js = hartree(*t.sym, full);
      auto Jn = hartree(*t.nosym, full);
      double err = 0.0, scale = 0.0;
      for (long k = 0; k < t.sym->nkpts_ibz(); ++k) {
        auto [kk, G0] = find_point(kn, nda::array<double, 1>(t.sym->kpts_crystal()(k, nda::range::all)));
        auto m = multiplets(*t.sym, k, t.nb);
        for (long i = 0; i + 1 < long(m.size()); ++i) {
          ComplexType a = 0.0, b = 0.0;
          for (long n = m[i]; n < m[i + 1]; ++n) { a += Js(0, k, n, n); b += Jn(0, kk, n, n); }
          err = std::max(err, std::abs(a - b));
          scale = std::max(scale, std::abs(b));
        }
      }
      app_log(0, "{}: Hartree multiplet traces ({} density): {:.3e} relative to {:.3e}", name,
              full ? "full" : "diagonal", err / scale, scale);
      REQUIRE(err < 1e-6 * scale);
    }
  }
}

// Orbit-closed THC pivots exist, the collocation matrix obeys X(k) = phase X(k_ibz)[perm] at every k
// (pivot_collocation_defect, 1e-10 = pivot_collocation_tol), and Z(q) of the symmetry-reduced mean field equals Z(q)
// of the twin on the same pivots, for the two ISDF builds: T(k) at every k (orbitals scattered with the translation
// phases) and isdf_pivot_symmetry (T(k_ibz,u,r) rotated by the grid map).
TEST_CASE("nonsymmorphic_thc", "[methods][nonsymmorphic]") {
  auto& mpi = utils::make_unit_test_mpi_context();
  for (std::string name : {"qe_he3_p3121", "qe_si222_oh"}) {
    auto t = load_twins(mpi, name);
    double ecut = common_thc_ecut(mpi, t);
    // Si at 1e-4 gives 368 pivots and a singular C(q=0) (9 eigenvalues below 1e-10 of the largest), where zeta and Z
    // are not determined; 1e-2 gives 198. He3 at 1e-4: smallest eigenvalue 6e-9 of the largest.
    double thresh = (name == "qe_si222_oh") ? 1e-2 : 1e-4;
    for (bool rotate_T : {false, true}) {
      std::string pivots = name + "_pivots.h5";
      auto pp = make_thc_ptree(ecut, 8, 1024, thresh);
      pp.put("save", pivots);
      pp.put("ecut_center", "q");
      pp.put("pivot_selection", "orbit_closed");
      make_thc_pivots(t.sym, pp);
      mpi->comm.barrier();
      auto make_pt = [&](bool isdf_symm) {
        auto pt = make_thc_reader_ptree(0, "", "incore", "", "bdft", thresh, ecut, 8, 1024);
        pt.put("pivot_file", pivots);
        pt.put("ecut_center", "q");
        if (isdf_symm) pt.put("isdf_pivot_symmetry", true);
        return pt;
      };
      thc_reader_t thc_s(t.sym, make_pt(rotate_T));
      thc_reader_t thc_n(t.nosym, make_pt(false));
      REQUIRE(thc_s.Np() == thc_n.Np());

      nda::array<long, 1> r(thc_s.ri());
      REQUIRE(pivots_are_closed(*t.sym, r, thc_s.rho_g().mesh()));
      auto ps = make_pivot_symmetry(*t.sym, r, thc_s.rho_g().mesh(), &mpi->node_comm);
      double defect = pivot_collocation_defect(*t.sym, ps, thc_s.X(), mpi->comm);

      nda::array<double, 2> Qs = t.sym->Qpts(), Qn = t.nosym->Qpts();
      double err = 0.0;
      for (long iq = 0; iq < t.sym->nqpts_ibz(); ++iq) {
        long jq = -1;
        for (long j = 0; j < t.nosym->nqpts(); ++j)
          if (nda::max_element(nda::abs(Qn(j, nda::range::all) - Qs(iq, nda::range::all))) < 1e-6) jq = j;
        REQUIRE(jq >= 0);
        auto Zs = thc_s.Z(iq);
        auto Zn = thc_n.Z(jq);
        err = std::max(err, nda::frobenius_norm(Zs - Zn) / nda::frobenius_norm(Zn));
      }
      app_log(0, "{}: isdf_pivot_symmetry {}: Np = {}, collocation defect {:.3e}, max ||Z_sym - Z_nosym||/||Z|| = {:.3e}",
              name, rotate_T, thc_s.Np(), defect, err);
      REQUIRE(defect <= 1e-10);
      REQUIRE(err < 1e-6);
      mpi->comm.barrier();
      if (mpi->comm.root()) std::remove(pivots.c_str());
      mpi->comm.barrier();
    }
  }
}

} // bdft_tests
