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


#ifndef COQUI_DIIS_T_HPP
#define COQUI_DIIS_T_HPP

#include <algorithm>
#include <cctype>
#include <string>

#include "configuration.hpp"
#include "utilities/check.hpp"
#include "IO/app_loggers.h"

#include "numerics/iter_scf/iter_scf_type_e.hpp"

namespace iter_scf {
  /// Default restart threshold of the DIIS history (diis_t::restart_cond).
  inline constexpr double default_diis_restart_cond = 1e4;
  /// Default stall ratio of the DIIS restart (diis_t::restart_stall).
  inline constexpr double default_diis_restart_stall = 0.9;

  /**
   * Parameters of DIIS: the damping factor of the warmup and fallback steps, the number
   * of stored (trial, residual) entries, the number of damping-only steps, the residual
   * definition ("commutator" or "vector_diff"), and the restart threshold restart_cond: a step
   * whose cond(Jacobi-scaled residual overlap matrix) exceeds it keeps only the newest entry and
   * damps (<= 0: never), provided the residual has stopped decreasing, |r_newest| >= restart_stall |r_prev|
   * (restart_stall <= 0: cond alone); a restart needs at least 3 entries, so a slow
   * linear mode is not locked into damping and max_subsp_size = 2 never restarts. The history lives in iter_scf::mixing_state.
   */
  struct diis_t {
    static constexpr iter_alg_e iter_alg = DIIS;
    static constexpr iter_alg_e get_iter_alg() { return iter_alg; }

    diis_t() = default;
    diis_t(double mixing_, size_t max_subsp_size_, size_t warmup_iter_,
           std::string residual_type_ = "commutator", double restart_cond_ = default_diis_restart_cond,
           double restart_stall_ = default_diis_restart_stall):
        mixing(mixing_),
        max_subsp_size(max_subsp_size_),
        warmup_iter(warmup_iter_),
        residual_type(normalize_residual_type(std::move(residual_type_))),
        restart_cond(restart_cond_),
        restart_stall(restart_stall_) {}

    void metadata_log() const {
      app_log(2, "\nIterative algorithm for SCF");
      app_log(2, "-----------------------------");
      // Dyson SCF: frequency-dependent commutator residual; qp SCF: residual_type
      app_log(2, "  * algorithm: DIIS");
      app_log(2, "    Dyson SCF: frequency-dependent commutator DIIS\n"
                 "               P. Pokhilko, C.-N. Yeh, D. Zgid. J. Chem. Phys., 2022, 156, 094101\n"
                 "               https://doi.org/10.1063/5.0082586");
      app_log(2, "  * DIIS parameters: ");
      app_log(2, "    mixing                   = {}", mixing);
      app_log(2, "    max subspace size        = {}", max_subsp_size);
      app_log(2, "    warmup iteration         = {}", warmup_iter);
      app_log(2, "    residual type (qp SCF)   = {}", residual_type);
      app_log(2, "    restart cond (Jacobi B)  = {}", restart_cond);
      app_log(2, "    restart stall ratio      = {}\n", restart_stall);
    }

    double mixing = 0.2;
    size_t max_subsp_size = 5;
    size_t warmup_iter = 5;
    std::string residual_type = "commutator";
    double restart_cond = default_diis_restart_cond;
    double restart_stall = default_diis_restart_stall;

  private:
    static std::string normalize_residual_type(std::string residual_type) {
      std::transform(residual_type.begin(), residual_type.end(), residual_type.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      utils::check(residual_type == "commutator" or residual_type == "vector_diff",
                   "diis_t::normalize_residual_type: unknown residual_type = {}. Valid options are \"commutator\" and \"vector_diff\"",
                   residual_type);
      return residual_type;
    }
  };
} // iter_scf

#endif //COQUI_DIIS_T_HPP
