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

#ifndef COQUI_IJK_CHAIN_HPP
#define COQUI_IJK_CHAIN_HPP

#include <vector>

#include "configuration.hpp"
#include "nda/nda.hpp"

namespace methods {
namespace solvers {

/**
 * Row sets and interpolation matrices of the I/J/K chain of the LR-GW kernel (experimental, approximate derivative).
 *
 * Built once per W build from ground-state data only (lr_run_inputs.cpp, build_ijk_chain), read by lr_rpa_pi,
 * lr_scr_coulomb_t and lr_gw. The three steps sample the kernel on a subset of its grid:
 *   I: ΔΠ at the half-τ rows `rows_I`; ΔΠ(ν_J) = Twt[J,:] C_Π ΔΠ(τ_I)           (`F_JU`)
 *   J: the ΔW sandwich at the half-ν rows `rows_J`; ΔW(τ) = Ttw C_W ΔW(ν_J)      (`D_UJ`, `M_head_tJ`)
 *   K: ΔΣ at the fermion-τ rows `rows_K`; ΔΣ(τ) = C_Σ ΔΣ(τ_K)                  (`C_Sigma_tK`)
 * A step whose count is the full extent is not sampled (identity interpolant).
 *
 * Every τ-side array of the kernel (ΔΠ, ΔW(τ), W_c(t,R,P,Q), the G^R cache) carries only the half-τ rows
 * U = I ∪ K_b (`t_rows`), K_b = {min(t, nt_f-1-t) : t in rows_K}: its global τ extent is |U| and its local row r is
 * half-τ index t_rows[r]. ΔW(ν) on W_full's slot carries the J rows.
 */
struct ijk_chain_t {
  long I = 0, J = 0, K = 0;                 ///< requested counts
  long nt_half = 0, nw_half = 0, nt_f = 0;  ///< full extents of the three axes
  std::vector<long> rows_I, rows_J, rows_K; ///< sorted half-τ, half-ν and fermion-τ indices
  std::vector<long> t_rows;                 ///< U: sorted half-τ rows carried by the τ-side arrays
  std::vector<char> Pi_row;                 ///< (|U|) 1 if row r of U is in I (ΔΠ is computed there)
  std::vector<char> Sigma_out;              ///< (nt_f) 1 if fermion τ is in K (ΔΣ is computed there)
  nda::matrix<ComplexType> F_JU;            ///< J × |U|: ΔΠ(τ_U) → ΔΠ(ν_J); zero columns on U \ I
  nda::matrix<ComplexType> D_UJ;            ///< |U| × J: ΔW(ν_J) → ΔW(τ_U)
  nda::matrix<ComplexType> M_head_tJ;       ///< nt_half × J: ΔW(ν_J) → ΔW(τ) on every half τ (divergence head)
  nda::matrix<ComplexType> C_Sigma_tK;      ///< nt_f × K: ΔΣ(τ_K) → ΔΣ(τ); empty if K == nt_f

  long n_rows() const { return long(t_rows.size()); }
  bool sigma_interpolated() const { return K < nt_f; }
};

}  // namespace solvers
}  // namespace methods

#endif  // COQUI_IJK_CHAIN_HPP
