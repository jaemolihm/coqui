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
 * sum_vertex_trace_over_stars with the bare vertex at the star representatives (bare_eph_vertex with a k list) vs the
 * direct sum Σ_k w_k Tr[g_κβ(k) D(k)] with the vertex at every k, on the unfolded Si 3x3x3 mean field.
 *
 * D(k) is the vertex of the ẑ displacement of atom 0 in the occupied bands: like the density response to a field along
 * ẑ it is a z-vector, D(Sk) = χ(S) u† D(k) u with the band rotation u of the unfolded orbitals, and even under time
 * reversal. t_κβ(k) at each image k is compared too, since the sum alone hides errors that cancel over a star.
 * The operations fix both atoms, so the atom map is the identity here.
 * Tolerance 1e-5: the stored occupied orbitals of an IBZ k are closed under its little group only to 0.7e-6 to 5.6e-6
 * (convergence of the DFT eigensolver); the per-k error is 2.7e-6. Per-k error of wrong rules: 1.2 without χ, 0.11 with
 * the inverse rotation, 2.0 with the two atoms exchanged. A complex conjugation of t at the time-reversal images is
 * not detected: t is real for a Hermitian D.
 */
TEST_CASE("born_charge_star_sum", "[born_charges]") {
  auto& mpi = utils::make_unit_test_mpi_context();
  decltype(nda::range::all) all;

  const std::string prefix = "born_star_si333";
  for (bool time_reversal : {false, true}) {
    // 1. Unfolded mean field; the operations with R ẑ = ±ẑ and no translation, atoms fixed
    auto mf_sym = mf::default_MF(mpi, "qe_si333_sym", mf::h5_input_type);
    mf::unfold_mf(mf_sym, prefix + ".h5");
    mpi->comm.barrier();
    auto mf = mf::make_MF(mpi, mf::bdft_source, "./", prefix, mf::h5_input_type);
    auto group = mf::parent_symmetry_from_mf(mf_sym);
    auto group_ops = mf::parent_symmetry_ops(group, mf);
    std::vector<utils::symm_op> ops;
    std::vector<double> characters;
    field_symmetry_t z_sym;
    for (long g = 0; g < long(group_ops.size()); ++g) {
      nda::array<double, 2> R(group.R_cart(g, all, all));
      if (std::abs(std::abs(R(2, 2)) - 1.0) > 1e-8) continue;
      if (std::abs(group.ft(g, 0)) + std::abs(group.ft(g, 1)) + std::abs(group.ft(g, 2)) > 1e-8) continue;
      ops.push_back(group_ops[g]);
      characters.push_back(std::copysign(1.0, R(2, 2)));
      z_sym.op.push_back(g);
      z_sym.R.push_back(R);
      z_sym.axis.push_back(2);
      z_sym.atom_map.push_back({0, 1});
    }
    // The guard of run_lr_efield_calc: atoms fixed by every operation pass; one operation that exchanges the atoms is
    // reported with its parent-group index, the atom and its image, whatever the axis of its R ẑ
    REQUIRE_FALSE(first_atom_moved_by_op(z_sym).has_value());
    auto z_sym_swap = z_sym;
    z_sym_swap.atom_map.back() = {1, 0};
    auto moved = first_atom_moved_by_op(z_sym_swap);
    REQUIRE(moved.has_value());
    REQUIRE((*moved) == std::array<long, 3>{z_sym.op.back(), 0, 1});
    z_sym_swap.axis.back() = 0;  // an operation that maps ẑ to x̂ is checked too
    REQUIRE(first_atom_moved_by_op(z_sym_swap).has_value());
    field_stars stars(nda::array<double, 2>(mf.kpts_crystal()), ops, characters, time_reversal);
    const long nk = mf.nkpts(), nr = stars.representatives.size();
    REQUIRE(nr < nk);
    // The guard of the symmetry-reduced parent path: the star representatives are one seed per star; adding any other
    // member of a star as a seed puts two seeds in one star
    nda::array<double, 2> pts(mf.kpts_crystal());
    REQUIRE_FALSE(two_seeds_in_one_star(pts, ops, stars.representatives, time_reversal).has_value());
    long member = 0;
    while (stars.rep(member) == member) ++member;  // a point that is not its star's representative
    auto seeds_two = stars.representatives;
    seeds_two.push_back(member);
    auto pair = two_seeds_in_one_star(pts, ops, seeds_two, time_reversal);
    REQUIRE(pair.has_value());
    REQUIRE(((*pair)[0] == stars.rep(member) || (*pair)[1] == stars.rep(member)));

    // 2. The vertex at every k and at the representatives
    nda::array<double, 1> q = {0.0, 0.0, 0.0};
    auto g_full = orbitals::bare_eph_vertex(mf, q());
    auto g_reps = orbitals::bare_eph_vertex(mf, q(), stars.representatives);
    // relative errors of the sum and of t(k), and |t_xy|/|t|; computed on the root, checked on every rank
    std::array<double, 3> result = {1.0, 1.0, 0.0};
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
      nda::array<ComplexType, 2> t_full(6, nk), t_reps(6, nr);
      nda::array<ComplexType, 1> sum_full = nda::zeros<ComplexType>(6);
      for (long mode = 0; mode < 6; ++mode) {
        for (long ik = 0; ik < nk; ++ik) {
          t_full(mode, ik) = trace(g_full, mode, ik, ik);
          sum_full(mode) += k_weight(ik) * t_full(mode, ik);
        }
        for (long r = 0; r < nr; ++r) t_reps(mode, r) = trace(g_reps, mode, r, stars.representatives[r]);
      }
      // 4. The star sum, with all weights and with the weight of one k only (t at that k)
      const double scale = nda::frobenius_norm(t_full);
      auto sum_reps = sum_vertex_trace_over_stars(t_reps, stars, z_sym, k_weight);
      const double sum_norm = std::sqrt(std::real(nda::blas::dotc(sum_full, sum_full)));
      double err_sum = 0.0, err_k = 0.0, xy = 0.0;
      for (long mode = 0; mode < 6; ++mode) err_sum += std::norm(sum_reps(mode) - sum_full(mode));
      for (long ik = 0; ik < nk; ++ik) {
        nda::array<double, 1> one_k = nda::zeros<double>(nk);
        one_k(ik) = 1.0;
        auto t_k = sum_vertex_trace_over_stars(t_reps, stars, z_sym, one_k);
        for (long mode = 0; mode < 6; ++mode) {
          err_k += std::norm(t_k(mode) - t_full(mode, ik));
          if (mode % 3 != 2) xy += std::norm(t_full(mode, ik));
        }
      }
      result = {std::sqrt(err_sum) / sum_norm, std::sqrt(err_k) / scale, std::sqrt(xy) / scale};
      app_log(1, "born_charge_star_sum TR {}: {} ops, {} / {} k, sum relL2 {:.3e}, per-k relL2 {:.3e}, |t_xy|/|t| {:.3e}",
              time_reversal, ops.size(), nr, nk, result[0], result[1], result[2]);
    }
    mpi->comm.broadcast_n(result.data(), result.size(), 0);
    REQUIRE(result[0] <= 1e-5);
    REQUIRE(result[1] <= 1e-5);
    REQUIRE(result[2] > 1e-3);  // the x, y components, which R mixes, are not zero
    mpi->comm.barrier();
    if (mpi->comm.root()) std::filesystem::remove(prefix + ".h5");
    mpi->comm.barrier();
  }
}

} // namespace bdft_tests
