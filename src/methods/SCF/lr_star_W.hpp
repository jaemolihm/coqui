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

#ifndef COQUI_LR_STAR_W_HPP
#define COQUI_LR_STAR_W_HPP

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "configuration.hpp"
#include "methods/ERI/response_stars.hpp"
#include "methods/ERI/thc_reader_t.hpp"
#include "methods/SCF/lr_driver.hpp"
#include "methods/scr_coulomb/lr_w_irrep.hpp"

namespace methods {

/**
 * The equilibrium W operands of the star sets of a run on the full-BZ view (lr_W_operands: W_c(t,R), W_full(iω),
 * W_c(iν=0), response head), from one W Dyson solve on the parent IBZ q points. The constructor solves the Dyson equation
 * and builds what does not depend on the star set (W_c(iν=0) and the heads); pack() writes the pivot pairs and
 * representatives of one star set. With a block cache the ΔW Dyson equation reads the irrep blocks of W on the parent IBZ
 * q points (lr_w_parent_blocks, built once) instead of W_full matrices of the representatives. Built by run_lr_efield_calc and
 * run_lr_partners, which call pack once per star set.
 */
class star_W_builder {
public:
  /**
   * @param parent_thc    - [INPUT] the THC of the symmetry-reduced mean field
   * @param view_thc      - [INPUT] the THC of its full-BZ view
   * @param G_ibz_tau     - [INPUT] unperturbed G(τ) on the parent IBZ k points; not read after the constructor
   * @param div_treatment - [INPUT] that of the ground state, for the head of W
   * @param group         - [INPUT] stars of the parent group, seeded with the parent IBZ k and q points; must outlive the builder
   * @param with_W_full   - [INPUT] build W_full(iω) too (the ΔW rung reads it)
   * @param ops           - [OUTPUT] W_c(iν=0) and the response heads; pack() adds the star-dependent operands
   * The symmetry of W under `group`, of which the star sets of pack are subgroups, is not checked here: pack() checks that
   * W_c(t,R) is real and, when the legs are read from the parent blocks, that W(q) has the symmetry of its little group.
   * Collective on mpi.comm.
   */
  star_W_builder(utils::mpi_context_t<mpi3::communicator>& mpi, thc_reader_t& parent_thc, thc_reader_t& view_thc,
                 imag_axes_ft::IAFT const& ft, nda::array_view<ComplexType, 5> G_ibz_tau, std::string const& div_treatment,
                 response_stars const& group, bool with_W_full, lr_W_operands& ops);

  /**
   * Writes the W operands of `stars`, a subgroup of the parent group, into `ops`: dW_tR_orbits, the real W_c(t,R) on the
   * parent-group orbits of the pair columns of the stars with the reader of those columns and the tile, and,
   * with_W_full, W_full(iω) on their q representatives, into the frequency layout of
   * `cache` (where lr_setup reads it) if the cache is given and that layout applies, else into ops.dW_full_wqPQ. With a
   * cache and at most one rank per (iω, representative) matrix, the operands get the layout only, without elements, and
   * cache->parent gets the blocks from which the legs are read. These two
   * replace those of the call before. At Q != 0 the same is written at q+Q into ops.dW_full_qpQ_wqPQ, on the layout of the
   * first. `last` releases W(τ) of the parent after packing it, after which pack must not be
   * called again. Collective on mpi.comm.
   */
  void pack(response_stars const& stars, solvers::lr_w_irrep_cache* cache, lr_W_operands& ops, bool last);

private:
  /// phase phase^* mat[perm, perm] of the parent operation that maps the parent IBZ q to q_full (transposed if antiunitary)
  ComplexType image_element(auto const& mat, long q_full, long a, long b) const;
  auto Wc(long key) const { return _Wc->local()(_position[key], nda::ellipsis{}); }
  /// full(iω, j) += / = W_c(iω, q_slots[j]) as the image of its parent IBZ matrix; add_bare_Z adds Z(q_slots[j])
  void scatter_W_full(std::vector<long> const& q_slots, lr_W_operands::dArr_4D_t& full);
  /// Sets _parent_blocks: the irrep blocks of W_c(q_p, iω) + Z(q_p), computed by the owners of W_c. Collective
  void build_parent_blocks();
  void add_bare_Z(std::vector<long> const& q_slots, lr_W_operands::dArr_4D_t& full);

  utils::mpi_context_t<mpi3::communicator>& _mpi;
  thc_reader_t& _view_thc;
  response_stars const& _group;
  bool _with_W_full;
  long _n, _nk, _nh;                                    ///< Np, full-BZ k points, stored τ/ω of the bosonic half grid
  double _W_floor = 0.0;                                ///< round-off of W_c(R) = (W - V)(R): 1e-13 x the RMS element of V(q)
  std::vector<std::vector<long>> _parent_q_star;        ///< full-BZ q of every parent IBZ q
  std::vector<int> _owner;                              ///< (q_p, iω): the rank that solved the matrix
  std::optional<math::shm::shared_array<nda::array_view<ComplexType, 3>>> _Wc;  ///< W_c(q_p, iω) solved on this node
  std::vector<long> _position;                          ///< (q_p, iω): index of the matrix in _Wc of its owner's node
  std::vector<long> _node_of;                           ///< node of every rank, named by the world rank of its root
  std::optional<math::shm::shared_array<nda::array_view<ComplexType, 3>>> _parent_Z;  ///< Z(q_p) of the parent IBZ q
  std::shared_ptr<solvers::lr_w_parent_blocks const> _parent_blocks;  ///< shared by the caches of all star sets
  std::optional<lr_W_operands::dArr_4D_t> _dW_tau;      ///< W_c(τ) of the parent IBZ q
  std::optional<pair_orbit_selection_t> _selection;     ///< block pairs of _dW_tau that are computed
};

} // namespace methods

#endif
