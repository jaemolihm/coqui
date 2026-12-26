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
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include "configuration.hpp"
#include "IO/app_loggers.h"
#include "utilities/mpi_context.h"
#include "utilities/test_common.hpp"
#include "mean_field/default_MF.hpp"
#include "mean_field/mf_utils.hpp"
#include "mean_field/symmetry/unfold_bz.h"
#include "orbitals/eph_vertex.h"
#include "methods/SCF/born_charge_form.hpp"

namespace bdft_tests {

using namespace methods;

/**
 * add_partner_born_charge with the bare vertex at the star representatives (bare_eph_vertex with a k list) vs the direct
 * sum -spin Σ_k w_k Tr[g_κβ(k) D(k)] with the vertex at every k, on the unfolded Si 3x3x3 mean field.
 *
 * D(k) is the vertex of the ẑ displacement of atom 0 in the occupied bands: like the density response to a field along
 * ẑ it is a z-vector, D(Sk) = χ(S) u† D(k) u with the band rotation u of the unfolded orbitals, and even under time
 * reversal. It is the response of the partner v_z of a one-dimensional irrep of the z-stabilizer H, with χ = R_zz, one
 * coset and C(z) = 1, so that add_partner_born_charge gives the z row. vertex_trace_defect checks that the traces at the
 * representatives have the covariance of the partner under the operations that keep k up to sign.
 * The operations fix both atoms, so D^ph is R on each atom.
 * Tolerance 1e-5: the stored occupied orbitals of an IBZ k are closed under its little group only to 0.7e-6 to 5.6e-6
 * (convergence of the DFT eigensolver). Wrong rules give order one: without χ, with the inverse rotation or with the two
 * atoms exchanged.
 */
TEST_CASE("born_charge_star_sum", "[born_charges]") {
  auto& mpi = utils::make_unit_test_mpi_context();
  decltype(nda::range::all) all;

  const std::string prefix = "born_star_si333";
  // 1. Unfolded mean field; the operations with R ẑ = ±ẑ, atoms fixed
  auto mf_sym = mf::default_MF(mpi, "qe_si333_sym", mf::h5_input_type);
  mf::unfold_mf(mf_sym, prefix + ".h5");
  mpi->comm.barrier();
  auto mf = mf::make_MF(mpi, mf::bdft_source, "./", prefix, mf::h5_input_type);
  auto group = mf::parent_symmetry_from_mf(mf_sym);
  auto group_ops = mf::parent_symmetry_ops(group, mf);
  std::vector<utils::symm_op> ops;
  std::vector<nda::array<double, 2>> rotations;
  for (long g = 0; g < long(group_ops.size()); ++g) {
    nda::array<double, 2> R(group.R_cart(g, all, all));
    if (std::abs(std::abs(R(2, 2)) - 1.0) > 1e-8) continue;
    ops.push_back(group_ops[g]);
    rotations.push_back(R);
  }
  const long n_h = ops.size();
  mesh_stars stars(nda::array<double, 2>(mf.kpts_crystal()), ops, {0.0, 0.0, 0.0});
  const long nk = mf.nkpts(), nr = stars.representatives.size();
  REQUIRE(nr < nk);
  // Seeded with its own representatives (one seed per star, as the IBZ points of a symmetry-reduced parent), the stars are the same
  // (a seed in an already seeded star aborts, see mesh_stars::add_star)
  mesh_stars seeded(nda::array<double, 2>(mf.kpts_crystal()), ops, {0.0, 0.0, 0.0}, stars.representatives);
  REQUIRE(seeded.representatives == stars.representatives);

  // 2. The vertex at every k and at the representatives
  nda::array<double, 1> q = {0.0, 0.0, 0.0};
  auto g_full = orbitals::bare_eph_vertex(mf, q());
  auto g_reps = orbitals::bare_eph_vertex(mf, q(), stars.representatives);
  mf::irrep_partners_t irrep;
  irrep.dim = 1;
  irrep.coset = {0};
  irrep.C = nda::zeros<ComplexType>(1, 1, 3);
  irrep.C(0, 0, 2) = 1.0;
  nda::array<ComplexType, 3> D_ph = nda::zeros<ComplexType>(n_h, 6, 6);
  for (long h = 0; h < n_h; ++h) {
    irrep.subgroup.push_back(h);
    irrep.chi.push_back(rotations[h](2, 2));
    for (long kappa = 0; kappa < 2; ++kappa) D_ph(h, nda::range(3 * kappa, 3 * kappa + 3), nda::range(3 * kappa, 3 * kappa + 3)) = rotations[h];
  }
  // relative error of the z row, |t_xy|/|t| and the vertex_trace_defect; computed on the root, checked on every rank
  std::array<double, 3> result = {1.0, 0.0, 1.0};
  if (mpi->comm.root() && g_reps.extent(2) == nr) {
    long nocc = 0;
    for (long n = 0; n < mf_sym.nbnd(); ++n)
      if (mf_sym.occ()(0, 0, n) > 0.5) ++nocc;
    // 3. t_κβ(k) = Σ_mn^occ g_κβ(k, m, n) D(k, n, m), D = g_{0z}
    auto trace = [&](nda::array<ComplexType, 5> const& g, long mode, long j, long ik) {
      ComplexType t = 0.0;
      for (long m = 0; m < nocc; ++m)
        for (long n = 0; n < nocc; ++n) t += g(0, mode, j, m, n) * g_full(0, 2, ik, n, m);
      return t;
    };
    nda::array<double, 1> k_weight(mf.k_weight());
    nda::array<ComplexType, 3> Z_full = nda::zeros<ComplexType>(2, 3, 3), Z = Z_full;
    double t2 = 0.0, xy = 0.0;
    for (long mode = 0; mode < 6; ++mode)
      for (long ik = 0; ik < nk; ++ik) {
        const ComplexType t = trace(g_full, mode, ik, ik);
        Z_full(mode / 3, 2, mode % 3) -= 2.0 * k_weight(ik) * t;
        t2 += std::norm(t);
        if (mode % 3 != 2) xy += std::norm(t);
      }
    // 4. The partner form: t_n = Σ_slot w t_n(k_r)
    nda::array<ComplexType, 1> t_n = nda::zeros<ComplexType>(6);
    nda::array<ComplexType, 2> t_nr(6, nr);
    nda::array<double, 1> slot_weight(nr);
    for (long r = 0; r < nr; ++r) {
      const long k = stars.representatives[r];
      slot_weight(r) = k_weight(k) * double(stars.star_size[k]);
    }
    for (long mode = 0; mode < 6; ++mode)
      for (long r = 0; r < nr; ++r) {
        t_nr(mode, r) = trace(g_reps, mode, r, stars.representatives[r]);
        t_n(mode) += slot_weight(r) * t_nr(mode, r);
      }
    const double defect = vertex_trace_defect(stars, star_character{irrep.chi, 1}, D_ph, t_nr, slot_weight);
    add_partner_born_charge(irrep, 0, D_ph, t_n, 2.0, Z);
    double diff2 = 0.0, ref2 = 0.0;
    for (long i = 0; i < Z.size(); ++i) {
      diff2 += std::norm(Z.data()[i] - Z_full.data()[i]);
      ref2 += std::norm(Z_full.data()[i]);
    }
    result = {std::sqrt(diff2 / ref2), std::sqrt(xy / t2), defect};
    app_log(1, "born_charge_star_sum: {} ops, {} / {} k, Z relL2 {:.3e}, |t_xy|/|t| {:.3e}, vertex_trace_defect {:.3e}", n_h, nr,
            nk, result[0], result[1], result[2]);
  }
  mpi->comm.broadcast_n(result.data(), result.size(), 0);
  REQUIRE(result[0] <= 1e-5);
  REQUIRE(result[1] > 1e-3);  // the x, y components, which R mixes, are not zero
  REQUIRE(result[2] <= 1e-5);
  mpi->comm.barrier();
  if (mpi->comm.root()) std::filesystem::remove(prefix + ".h5");
  mpi->comm.barrier();
}

} // namespace bdft_tests
