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

#ifndef COQUI_LR_EFIELD_HPP
#define COQUI_LR_EFIELD_HPP

#include <vector>

#include "configuration.hpp"
#include "methods/ERI/response_stars.hpp"
#include "methods/SCF/scf_common.hpp"
#include "numerics/imag_axes_ft/IAFT.hpp"
#include "utilities/mpi_context.h"

namespace methods {

/// Terms 2 and 3 of chi2 between the field sources of one contraction, (n_field, n_field) complex, unsymmetrized, with
/// the 1/4 and 1/Ω applied.
struct efield_trace_terms {
  nda::array<ComplexType, 2> chi2_vGpvGp;  ///< 1/4 Tr[v_a* G' v_b G'] / Ω
  nda::array<ComplexType, 2> chi2_Sigma2;  ///< 1/4 Tr[Σ'' G v_a* G v_b G] / Ω, averaged over the two orders of v_a*, v_b
};

/**
 * Terms 2 and 3 of chi2, the two Matsubara traces that are products of four or five band matrices at one (iω, k), for the
 * field sources v_α (the partners of the copies of one irrep, or the three directions on every k):
 *
 *   term 2_ab = 1/(4Ω) (1/β) Σ_n spin Σ_slot w tr[v_a* G' v_b G'](iω_n),   G' = -G B G,   v_a*(iω_n) = v_a(-iω_n)†
 *   term 3_ab = 1/(4Ω) (1/β) Σ_n spin Σ_slot w 1/2 {t(v_a*, v_b) + t(v_b, v_a*)},   t(x, y) = tr[Σ'' G x G y G]
 *
 * Called by run_lr_efield_calc after phase X, while B, v and Σ'' are alive. The flattened (n, s, slot) is striped over
 * the global communicator, the traces are reduced and each column goes through imag_axes_ft::matsubara_sum (fermion,
 * w_weighted), the sum that the hessian's Tr_ω closes with.
 *
 * @param sG_wskij      - [INPUT] unperturbed G(iω), on every k, or on the IBZ with ibz_map
 * @param sB_wskij      - [INPUT] B(iω) = S - Σ' on the slots
 * @param sv_wskij      - [INPUT] v_α(iω) of the sources on the slots
 * @param sSigma2_wskij - [INPUT] Σ''(iω) on the slots
 * @param k_weight_slot - [INPUT] weight of each slot, summing to 1
 * @param spin_factor   - [INPUT] 2 for ns = 1, npol = 1, else 1
 * @param volume        - [INPUT] cell volume Ω
 * @param stars         - [INPUT] the stars of the slots; nullptr: the slots are every k
 * @param ibz_map       - [INPUT] the map of the unperturbed G kept on the IBZ; nullptr: G is on every k
 *
 * Collective on the global communicator; every rank returns the same terms.
 */
efield_trace_terms contract_efield_terms(utils::mpi_context_t<mpi3::communicator>& mpi, imag_axes_ft::IAFT const& FT,
                                         sArray_t<Array_view_5D_t> const& sG_wskij,
                                         sArray_t<Array_view_5D_t> const& sB_wskij,
                                         std::vector<sArray_t<Array_view_5D_t> const*> const& sv_wskij,
                                         sArray_t<Array_view_5D_t> const& sSigma2_wskij,
                                         nda::array<double, 1> const& k_weight_slot, double spin_factor, double volume,
                                         response_stars const* stars = nullptr, ibz_G_map_t const* ibz_map = nullptr);

}  // namespace methods

#endif  // COQUI_LR_EFIELD_HPP
