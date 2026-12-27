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

#ifndef COQUI_THC_DZ_LAYOUT_HPP
#define COQUI_THC_DZ_LAYOUT_HPP

#include <array>
#include <optional>

#include "utilities/check.hpp"
#include "methods/ERI/detail/concepts.hpp"

namespace methods {

/**
 * Z(q, P, Q) of every local q of a (w, q, P, Q) distributed array X, on the (q, P, Q) layout of X, from one
 * thc.dZ redistribute. Called by scr_coulomb_t::dyson_W_in_place, lr_precompute_W_full and
 * gw_t::thc_rpa_energy_all_impl in place of their loop of thc.Z(iq, P_rng, Q_rng, ...), which gathers and
 * all-reduces the whole Z(q) once per q; it returns the same values (each element is the stored one).
 * Returns nullopt, and the caller keeps its per-q thc.Z loop, unless
 *   - the w axis of X is undivided, so that its (q, P, Q) grid tiles the communicator thc.dZ redistributes over, and
 *   - Z is in core (out of core, thc.dZ reads every Z(q) whole on every rank).
 * Both conditions are the same on every rank, so all ranks take the same branch.
 */
template<typename darray_4D_t>
auto dZ_on_wqPQ_layout(const darray_4D_t& dX_wqPQ, THC_ERI auto& thc)
    -> std::optional<decltype(thc.dZ(std::array<long, 3>{}))>
{
  std::optional<decltype(thc.dZ(std::array<long, 3>{}))> dZ_qPQ;
  auto pgrid = dX_wqPQ.grid();
  auto bsize = dX_wqPQ.block_size();
  if (pgrid[0] != 1 or not thc.dZ_incore()) return dZ_qPQ;
  dZ_qPQ.emplace(thc.dZ({pgrid[1], pgrid[2], pgrid[3]}, {bsize[1], bsize[2], bsize[3]}));
  utils::check(dZ_qPQ->global_shape()[0] == dX_wqPQ.global_shape()[1] and
               dZ_qPQ->local_range(0) == dX_wqPQ.local_range(1) and
               dZ_qPQ->local_range(1) == dX_wqPQ.local_range(2) and
               dZ_qPQ->local_range(2) == dX_wqPQ.local_range(3),
               "dZ_on_wqPQ_layout: layout of Z differs from the (q, P, Q) layout of the (w, q, P, Q) array");
  return dZ_qPQ;
}

} // namespace methods

#endif // COQUI_THC_DZ_LAYOUT_HPP
