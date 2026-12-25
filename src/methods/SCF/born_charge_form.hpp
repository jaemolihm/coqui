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

#ifndef COQUI_BORN_CHARGE_FORM_HPP
#define COQUI_BORN_CHARGE_FORM_HPP

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "IO/app_loggers.h"
#include <h5/h5.hpp>
#include <nda/nda.hpp>
#include <nda/h5.hpp>

#include "mean_field/symmetry/irrep_partners.hpp"
#include "methods/ERI/response_stars.hpp"

namespace methods {

/// The number of field directions x, y, z.
constexpr long n_dirs = 3;

/// One form of the Born charges (eq:Zforms), index (κ, α, β): field direction α, displacement β.
struct born_charge_form {
  nda::array<double, 3> el, star;  ///< (n_atom, 3, 3) Z^el and Z* = Z_κ δ_αβ + Z^el; empty if the form was not computed
  nda::array<double, 2> sum_rule = nda::zeros<double>(n_dirs, n_dirs);  ///< Σ_κ Z*_κ (3, 3), zero for the exact Z*
};

/**
 * The Born charges of one form from its Z^el: Z*(κ, α, β) = Z_κ δ_αβ + Z^el(κ, α, β) and the sum rule Σ_κ Z*_κ.
 *
 * Called by run_lr_efield_calc for the field form Z_E and by run_phonon_calc for Z_ph and Z_sym, so that the three
 * share one definition of Z* and of the sum-rule diagnostic.
 *
 * @param Z_el  - [INPUT] (n_atom, 3, 3) Z^el of the form
 * @param Z_ion - [INPUT] (n_atom) ionic valence charges Z_κ
 */
inline born_charge_form make_born_charge_form(nda::array<double, 3> Z_el, nda::array<double, 1> const& Z_ion) {
  born_charge_form form;
  form.el = std::move(Z_el);
  form.star = nda::zeros<double>(form.el.shape());
  for (long kappa = 0; kappa < form.el.extent(0); ++kappa)
    for (long a = 0; a < n_dirs; ++a)
      for (long b = 0; b < n_dirs; ++b) {
        // 1. Z* = Z_κ δ_αβ + Z^el;  2. sum rule Σ_κ Z*
        form.star(kappa, a, b) = (a == b ? Z_ion(kappa) : 0.0) + form.el(kappa, a, b);
        form.sum_rule(a, b) += form.star(kappa, a, b);
      }
  return form;
}

/**
 * Writes the datasets Z_<tag>el, Z_<tag>star, Z_<tag>sum_rule of one Born charge form to `grp`.
 *
 * Called on the global root by write_efield_results (tag "", the field form Z_E) and by run_phonon_calc (tags "ph_" and
 * "sym_", appended to the linear_response_efield/ group that run_lr_efield_calc wrote).
 *
 * @param grp  - [INPUT] open linear_response_efield/ group
 * @param tag  - [INPUT] "" | "ph_" | "sym_"
 * @param form - [INPUT] the form to write
 */
inline void write_born_charge_form(h5::group& grp, std::string const& tag, born_charge_form const& form) {
  nda::h5_write(grp, fmt::format("Z_{}el", tag), form.el, false);
  nda::h5_write(grp, fmt::format("Z_{}star", tag), form.star, false);
  nda::h5_write(grp, fmt::format("Z_{}sum_rule", tag), form.sum_rule, false);
}

/// Logs one line per atom with Z*_κ,xx, Z*_κ,yy, Z*_κ,zz of `form`, labelled `label` ("Z*", "Z_ph*", "Z_sym*").
/// Called on the global root by run_lr_efield_calc (Z_E) and run_phonon_calc (Z_ph, Z_sym).
inline void log_born_charge_stars(std::string const& label, born_charge_form const& form) {
  for (long kappa = 0; kappa < form.star.extent(0); ++kappa)
    app_log(1, "  {} atom {} (xx, yy, zz) = {:.6f}  {:.6f}  {:.6f}", label, kappa, form.star(kappa, 0, 0),
            form.star(kappa, 1, 1), form.star(kappa, 2, 2));
}

/// max |Σ_κ Z*_κ,αβ| of `form`, the sum-rule diagnostic that the callers log.
inline double max_abs_sum_rule(born_charge_form const& form) {
  double sum_rule_max = 0.0;
  for (double z : form.sum_rule) sum_rule_max = std::max(sum_rule_max, std::abs(z));
  return sum_rule_max;
}

/**
 * The point-group operations that let run_lr_efield_calc solve the field along z only (field_ibz).
 *
 * An operation g with the Cartesian rotation R maps the response to a field along ẑ to the response to R ẑ. The
 * operations used are those that map ẑ to ±x̂, ±ŷ or ±ẑ (R ẑ = sign e_axis); the Born charge of the field e_axis
 * follows from that of ẑ by Z_{g(κ)}(e_axis, β') = sign Σ_β R(β', β) Z_κ(ẑ, β).
 */
struct field_symmetry_t {
  std::vector<long> op;                     ///< index of each used operation in the parent group
  std::vector<nda::array<double, 2>> R;     ///< R of each used operation, (3, 3)
  std::vector<long> axis;                   ///< R ẑ = sign e_axis
  std::vector<std::vector<long>> atom_map;  ///< atom_map[i][κ] = atom at R r_κ, filled if the atoms are mapped
};

/**
 * Σ_k w_k t_κβ(k) over the full BZ from t_κβ(k_r) = Tr[g_κβ(k_r) ΔDm(k_r)] at the star representatives k_r, for the
 * response ΔDm to a field along ẑ.
 *
 * Called by add_born_charge_direction (lr_efield.cpp) with field_ibz, so that the bare vertex g is computed at the
 * representatives only. At an image k = ±S k_r (- for time reversal) the bands are φ_k = (S φ_kr) u, conjugated for
 * time reversal, with a unitary u (response_stars::sewing_right), and with χ = (S ẑ)_z = ±1
 *   ΔDm(k) = χ u† ΔDm(k_r) u,   g_{Sκ,β}(k) = Σ_β' S_ββ' u† g_κβ'(k_r) u   (ΔDm and g transposed for time reversal,
 *   under which the electric response and the ionic potential are even; g is Hermitian at q = 0),
 * so u and the transpose drop out of the trace:
 *   t_{Sκ,β}(k) = χ Σ_β' S_ββ' t_κβ'(k_r).
 *
 * @param t_mr     - [INPUT] t (3 n_atom, number of representatives), mode m = 3κ + β
 * @param stars    - [INPUT] k stars of the operations z_sym, with or without time reversal
 * @param z_sym    - [INPUT] R and atom maps of the operations of `stars`, in their order
 * @param k_weight - [INPUT] weights w_k of the full-BZ k points (nk)
 * @return Σ_k w_k t (3 n_atom)
 */
inline nda::array<ComplexType, 1> sum_vertex_trace_over_stars(nda::array_const_view<ComplexType, 2> t_mr,
                                                              mesh_stars const& stars, field_symmetry_t const& z_sym,
                                                              nda::array<double, 1> const& k_weight) {
  const long n_atom = t_mr.extent(0) / 3;
  nda::array<ComplexType, 1> t_sum = nda::zeros<ComplexType>(t_mr.extent(0));
  for (long ik = 0; ik < stars.rep.size(); ++ik) {
    // 1. k = ±S k_r with S = R of operation g and χ = (S ẑ)_z
    const long g = stars.operation[ik], r = stars.slot[ik];
    const double weight = k_weight(ik) * std::copysign(1.0, z_sym.R[g](2, 2));
    // 2. t_{Sκ,β}(k) = χ Σ_β' S_ββ' t_κβ'(k_r), added with w_k
    for (long kappa = 0; kappa < n_atom; ++kappa)
      for (int b = 0; b < 3; ++b)
        for (int b2 = 0; b2 < 3; ++b2)
          t_sum(3 * z_sym.atom_map[g][kappa] + b) += weight * z_sym.R[g](b, b2) * t_mr(3 * kappa + b2, r);
  }
  return t_sum;
}

/**
 * The electronic Born charges of one copy α of an irrep, from the response of its first partner,
 *   Z^el_{κβ,a} -= spin Σ_i C(α, i, a) [D^ph(T_i) P_χ t_α]_{κβ},   P_χ = 1/|H| Σ_{S in H} χ(S)* D^ph(S),
 *   t_{nα} = Σ_slot w tr[g_n ΔDm_α],  n = 3κ + β,
 * summed by the caller over every copy of every irrep. P_χ completes the sum over the slots of H to the full-BZ sum,
 * D^ph(T_i) gives the other partners. Without symmetry (trivial_partners) both are 1.
 *
 * Called by run_lr_efield_calc on the global root.
 *
 * @param p    - [INPUT] the irrep
 * @param alpha - [INPUT] the copy α
 * @param D_ph - [INPUT] (n_g, 3 n_atom, 3 n_atom), mf::displacement_representation of the operations of the group
 * @param t_n  - [INPUT] t_{nα} of this copy (3 n_atom)
 * @param Z_el_kab - [IN/OUT] (n_atom, a, β)
 */
inline void add_partner_born_charge(mf::irrep_partners_t const& p, long alpha, nda::array_const_view<ComplexType, 3> D_ph,
                                    nda::array_const_view<ComplexType, 1> t_n, double spin,
                                    nda::array<ComplexType, 3>& Z_el_kab) {
  const long n_disp = t_n.extent(0), n_h = p.subgroup.size();
  // 1. P_χ t
  nda::array<ComplexType, 1> Pt = nda::zeros<ComplexType>(n_disp);
  for (long h = 0; h < n_h; ++h)
    for (long n = 0; n < n_disp; ++n)
      for (long m = 0; m < n_disp; ++m) Pt(n) += std::conj(p.chi[h]) * D_ph(p.subgroup[h], n, m) * t_n(m) / double(n_h);
  // 2. Z^el_{κβ,a} -= spin C(α, i, a) [D^ph(T_i) P_χ t]_{κβ}
  for (long i = 0; i < long(p.coset.size()); ++i)
    for (long n = 0; n < n_disp; ++n) {
      ComplexType x = 0.0;
      for (long m = 0; m < n_disp; ++m) x += D_ph(p.coset[i], n, m) * Pt(m);
      for (long a = 0; a < p.C.extent(2); ++a) Z_el_kab(n / 3, a, n % 3) -= spin * p.C(alpha, i, a) * x;
    }
}

/**
 * How well the vertex traces t_n(k) = tr[g_n ΔDm](k) at the representatives obey the law of the partner under the
 * operations that keep k up to sign, which tests the atom maps of D^ph (the acoustic sum rule cannot: it is invariant
 * under any permutation of the atoms):
 *
 *   sqrt(Σ_slot w ‖t(k0) - P_stab t(k0)‖² / Σ_slot w ‖t(k0)‖²),   P_stab = average of χ(S)* D^ph(S) over S k0 = ±k0.
 *
 * Called by run_lr_efield_calc on the global root; 0 without symmetry.
 *
 * @param stars     - [INPUT] the stars of the subgroup H of the partner
 * @param character - [INPUT] χ of the partner, per operation of `stars`
 * @param D_ph      - [INPUT] (|H|, 3 n_atom, 3 n_atom), in the order of the operations of `stars`
 * @param t_nr      - [INPUT] (3 n_atom, number of representatives)
 * @param k_weight_slot - [INPUT] weight of each slot
 */
inline double vertex_trace_defect(response_stars const& stars, star_character const& character,
                                  nda::array_const_view<ComplexType, 3> D_ph, nda::array_const_view<ComplexType, 2> t_nr,
                                  nda::array<double, 1> const& k_weight_slot) {
  auto const& k = stars.k;
  const long n_disp = t_nr.extent(0), n_points = k.rep.size(), n_h = D_ph.extent(0);
  double diff2 = 0.0, norm2 = 0.0;
  for (long r = 0; r < t_nr.extent(1); ++r) {
    const long k0 = k.representatives[r];
    // 1. the S of H with S k0 = ±k0: the identity and the stabilizers listed after the first n_points entries
    std::vector<bool> keeps(n_h, false);
    keeps[k.operation[k0]] = true;
    for (long i = n_points; i < long(k.target.size()); ++i)
      if (k.target[i] == k0) keeps[k.operation[i]] = true;
    const double n_keep = std::count(keeps.begin(), keeps.end(), true);
    // 2. P_stab t
    nda::array<ComplexType, 1> Pt = nda::zeros<ComplexType>(n_disp);
    for (long h = 0; h < n_h; ++h)
      if (keeps[h])
        for (long n = 0; n < n_disp; ++n)
          for (long m = 0; m < n_disp; ++m) Pt(n) += std::conj(character.chi[h]) * D_ph(h, n, m) * t_nr(m, r) / n_keep;
    for (long n = 0; n < n_disp; ++n) {
      diff2 += k_weight_slot(r) * std::norm(t_nr(n, r) - Pt(n));
      norm2 += k_weight_slot(r) * std::norm(t_nr(n, r));
    }
  }
  return norm2 > 0.0 ? std::sqrt(diff2 / norm2) : 0.0;
}

} // namespace methods

#endif // COQUI_BORN_CHARGE_FORM_HPP
