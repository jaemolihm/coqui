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


#include "mpi3/communicator.hpp"
#include "nda/nda.hpp"
#include "nda/blas.hpp"
#include "numerics/shared_array/nda.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/nda_functions.hpp"
#include "numerics/sparse/csr_blas.hpp"
#include "numerics/shared_array/nda.hpp"

#include "IO/app_loggers.h"
#include "utilities/Timer.hpp"
#include "utilities/kpoint_utils.hpp"

#include "mean_field/MF.hpp"
#include "methods/ERI/detail/concepts.hpp"
#include "methods/HF/thc_solver_comm.hpp"
#include "methods/GW/g0_div_utils.hpp"

#include "methods/ERI/thc_reader_t.hpp"
#include "methods/GW/gw_t.h"
#include "methods/GW/thc_gw.icc"

namespace methods {
  namespace solvers {
    void gw_t::evaluate(MBState &mb_state, THC_ERI auto const& thc, bool verbose) {
      if (verbose) {
        //http://patorjk.com/software/taag/#p=display&f=Calvin%20S&t=COQUI%20thc-gw
        app_log(2, "\n"
                   "╔═╗╔═╗╔═╗ ╦ ╦╦  ┌┬┐┬ ┬┌─┐ ┌─┐┬ ┬\n"
                   "║  ║ ║║═╬╗║ ║║   │ ├─┤│───│ ┬│││\n"
                   "╚═╝╚═╝╚═╝╚╚═╝╩   ┴ ┴ ┴└─┘ └─┘└┴┘\n");
        //utils::check(scr_eri!=nullptr, "gw_t::evaluate: scr_eri is missing in thc_gw solver.");
        app_log(2, "  Screening type                = {}\n"
                   "  Number of bands               = {}\n"
                   "  Number of THC auxiliary basis = {}\n"
                   "  K-points                      = {} total, {} in the IBZ\n"
                   "  Divergent treatment at q->0   = {}\n",
                mb_state.screen_type,
                thc.MF()->nbnd(), thc.Np(), thc.MF()->nkpts(), thc.MF()->nkpts_ibz(),
                _div_treatment);
        _ft->metadata_log(2);
      }
      utils::check(mb_state.mpi == thc.mpi(),
                   "gw_t::evaluate: THC_ERI and MBState should have the same MPI context.");
      utils::check(mb_state.sG_tskij.has_value(),
                   "gw_t::evaluate: sG_tskij is not initialized in MBState.");
      utils::check(mb_state.sSigma_tskij.has_value(),
                     "gw_t::evaluate: sSigma_tskij is not initialized in MBState.");
      utils::check(mb_state.dW_tqPQ.has_value(),
                   "gw_t::evaluate: dW_tqPQ is not initialized in MBState.");
      utils::check(_ft->nt_f() == _ft->nt_b(),
                   "thc-gw: We assume nt_f == nt_b at least for now. \n"
                   "        And we assume tau sampling for fermions and bosons are the same.");
      { // Check if tau_mesh is symmetric w.r.t. beta/2
        auto tau_mesh = _ft->tau_mesh();
        long nts = tau_mesh.shape(0);
        for (size_t it = 0; it < nts; ++it) {
          size_t imt = nts - it - 1;
          double diff = std::abs(tau_mesh(it)) - std::abs(tau_mesh(imt));
          utils::check(diff <= 1e-6, "thc-gw: IAFT grid is not compatible with particle-hole symmetry. {}, {}",
                       tau_mesh(it), tau_mesh(imt));
        }
      }

      for( auto& v: {"TOTAL",
                     "PI_PRIM_TO_AUX", "SIGMA_PRIM_TO_AUX", "SIGMA_AUX_TO_PRIM",
                     "EVALUATE_PI_K", "PI_ALLOC_K", "PI_HADPROD_K",
                     "EVALUATE_PI_R", "PI_ALLOC_R", "PI_FT_R", "PI_HADPROD_R",
                     "EVALUATE_W",
                     "EVALUATE_SIGMA_K", "SIGMA_ALLOC_K", "SIGMA_HADPROD_K",
                     "EVALUATE_SIGMA_R", "SIGMA_ALLOC_R", "SIGMA_TRANSPOSE_R", "SIGMA_FT_R", "SIGMA_HADPROD_R",
                     "IMAG_FT_TtoW", "IMAG_FT_WtoT", "FT_REDISTRIBUTE",
                     "SIGMA_PROJECT_SETUP", "SIGMA_PROJECT_G", "SIGMA_PERM_W", "SIGMA_PERM_G", "SIGMA_UNPACK_ORBITS", "SIGMA_A2P_K", "SIGMA_A2P_STAGEA", "SIGMA_A2P_STAGEB", "SIGMA_Y_REDUCE", "SIGMA_C_REDUCE", "SIGMA_LIFT_STAGE1", "SIGMA_LIFT_SYNC", "SIGMA_TREDUCE_K", "SIGMA_SYM_FINAL", "SIGMA_FINAL_REDUCE",
                     "SIGMA_DIV"} ) {
        _Timer.add(v);
      }

      _Timer.start("TOTAL");
      utils::check(mb_state.sS_skij.has_value(),
                   "gw_t::evaluate: sS_skij (overlap matrix) is not initialized in MBState.");
      utils::check(mb_state.dW_unordered_pair_orbits == _pivot_permutation,
                   "gw_t::evaluate: W has unordered pair orbits = {} but gw_t has pivot_permutation = {} (both come from "
                   "scr_coulomb_t/gw_t(pivot_permutation) with the same value; the W of a split tau axis is dense).",
                   mb_state.dW_unordered_pair_orbits, _pivot_permutation);
      thc_gw_Xqindep(mb_state.sG_tskij.value().local(), mb_state.sSigma_tskij.value(),
                     mb_state.sS_skij.value().local(),
                     thc, mb_state.dW_tqPQ.value(), mb_state.eps_inv_head.value(), std::addressof(mb_state.G_R_reps));
      _Timer.stop("TOTAL");

      print_thc_gw_timers();
      thc.print_timers();
      mb_state.mpi->comm.barrier();
    }


    template<nda::MemoryArray Array_5D_t, nda::MemoryArray Array_4D_t, typename communicator_t>
    void gw_t::eval_Sigma_all(const nda::MemoryArrayOfRank<5> auto &G_tskij,
                        memory::darray_t<Array_4D_t, communicator_t> &dW_tqPQ,
                        sArray_t<Array_5D_t> &sSigma_tskij,
                        THC_ERI auto &thc,
                        std::string alg,
                        std::optional<MBState::G_R_reps_t> *G_R_reps) {
      sSigma_tskij.set_zero();
      if (alg != "R") {
        // reduce_scatter_add adds a slab of the layout (ns, nkpts_ibz, nbnd, nbnd) at every tau of sSigma_tskij
        auto MF = thc.MF();
        utils::check(sSigma_tskij.shape()[1] == long(G_tskij.shape(1)) and sSigma_tskij.shape()[2] == long(MF->nkpts_ibz()) and
                     sSigma_tskij.shape()[3] == long(MF->nbnd()) and sSigma_tskij.shape()[4] == long(MF->nbnd()),
                     "gw_t: sSigma_tskij shape does not match the partial Sigma_ij (ns, nkpts_ibz, nbnd, nbnd) = ({}, {}, {}, {})",
                     G_tskij.shape(1), MF->nkpts_ibz(), MF->nbnd(), MF->nbnd());
      }
      if (alg == "R") {
        auto [tpools, qpools, np_P, np_Q] = dW_tqPQ.grid();
        app_log(2, "  Evaluation of GW self-energy:");
        app_log(2, "    - processor grid for G: (t, k, P, Q) = ({}, {}, {}, {})", tpools, qpools, np_P, np_Q);
        app_log(2, "    - processor grid for W: (t, q, P, Q) = ({}, {}, {}, {})\n", tpools, qpools, np_P, np_Q);

        eval_Sigma_all_Rspace<false, true>(G_tskij, dW_tqPQ, sSigma_tskij, thc, false);
        eval_Sigma_all_Rspace<true, false>(G_tskij, dW_tqPQ, sSigma_tskij, thc, true);
      } else if (alg == "k") {
        auto [tpools, qpools, np_P, np_Q] = dW_tqPQ.grid();
        app_log(2, "  Evaluation of GW self-energy:");
        app_log(2, "    - processor grid for W: (t, q, P, Q) = ({}, {}, {}, {})\n", tpools, qpools, np_P, np_Q);

        eval_Sigma_all_kspace(G_tskij, dW_tqPQ, sSigma_tskij, thc, false);
        eval_Sigma_all_kspace(G_tskij, dW_tqPQ, sSigma_tskij, thc, true);
        // collect terms from all processors
        _Timer.start("SIGMA_FINAL_REDUCE");
        sSigma_tskij.all_reduce_parallel();
        _Timer.stop("SIGMA_FINAL_REDUCE");
      } else if (alg == "perm") {
        auto [tpools, qpools, np_P, np_Q] = dW_tqPQ.grid();
        app_log(2, "  Evaluation of GW self-energy:");
        app_log(2, "    - processor grid for W: (t, q, P, Q) = ({}, {}, {}, {})\n", tpools, qpools, np_P, np_Q);

        // t and beta-t of every local tau in one call: the IBZ W is permuted once per tau
        eval_Sigma_all_perm(G_tskij, dW_tqPQ, sSigma_tskij, thc, G_R_reps);
        // collect terms from all processors
        _Timer.start("SIGMA_FINAL_REDUCE");
        sSigma_tskij.all_reduce_parallel();
        _Timer.stop("SIGMA_FINAL_REDUCE");
      } else {
        utils::check(false, "Unkown algorithm for GW self-energy: {}. either \"R\", \"k\" or \"perm\"", alg);
      }
    }

    // instantiations
    using Arr4D = nda::array<ComplexType, 4>;
    using Arr = nda::array<ComplexType, 5>;
    using Arrv = nda::array_view<ComplexType, 5>;
    using Arrv2 = nda::array_view<ComplexType, 5, nda::C_layout>;

    using Arrv4D = nda::array_view<ComplexType, 4>;

    template void gw_t::evaluate(MBState&, const thc_reader_t&, bool);

    template void gw_t::eval_Sigma_all(const Arr &, memory::darray_t<Arr4D, mpi3::communicator> &, sArray_t<Arrv> &,
          thc_reader_t&, std::string, std::optional<MBState::G_R_reps_t> *);
    template void gw_t::eval_Sigma_all(const Arrv &, memory::darray_t<Arr4D, mpi3::communicator> &, sArray_t<Arrv> &,
          thc_reader_t&, std::string, std::optional<MBState::G_R_reps_t> *);
    template void gw_t::eval_Sigma_all(const Arrv2 &, memory::darray_t<Arr4D, mpi3::communicator> &, sArray_t<Arrv> &,
          thc_reader_t&, std::string, std::optional<MBState::G_R_reps_t> *);

    template void gw_t::Sigma_div_correction(sArray_t<Arrv> &, const Arr &, const Arrv4D &, thc_reader_t &,
          const nda::array<ComplexType, 1> &);
    template void gw_t::Sigma_div_correction(sArray_t<Arrv> &, const Arrv &, const Arrv4D &, thc_reader_t &,
          const nda::array<ComplexType, 1> &);

  }
}
