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


#ifndef COQUI_SCR_COULOMB_T_H
#define COQUI_SCR_COULOMB_T_H

#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#include <functional>
#include "configuration.hpp"
#include "nda/nda.hpp"
#include "nda/h5.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/shared_array/nda.hpp"

#include "utilities/mpi_context.h"
#include "utilities/Timer.hpp"
#include "utilities/proc_grid_partition.hpp"
#include "utilities/kpoint_utils.hpp"
#include "IO/app_loggers.h"

#include "mean_field/MF.hpp"
#include "methods/embedding/projector_boson_t.h"
#include "methods/scr_coulomb/scr_coulomb_fourier_t.h"
#include "numerics/fft/fft_kR.hpp"
#include "numerics/imag_axes_ft/iaft_utils.hpp"
#include "methods/mb_state/mb_state.hpp"
#include "methods/ERI/detail/concepts.hpp"
#include "methods/ERI/little_group_basis.hpp"
#include "methods/scr_coulomb/wq_weighted_balance.hpp"
#include "methods/ERI/pivot_symmetry.hpp"

namespace methods {
namespace solvers {
  // TODO
  //    1. timer
  /**
   * @brief scr_coulomb_t class
   *
   * This class handles the computation of screened Coulomb interactions for RPA and beyond theories.
   *
   * The RPA-beyond corrections are controlled by the `screen_type` based on
   * whether certain keywords appear in the `screen_type` string.
   *
   * Meaningful keywords in `screen_type` include:
   *   - "crpa"  - Subtracting q-dependent RPA polarization function within an active subspace
   *   - "edmft" - Adding EDMFT correction to the RPA polarization function
   *
   * For examples:
   *   1) screen_type = "ABC" will return RPA polarization function
   *   2) screen_type = "crpa" will return cRPA polarization function
   *   3) screen_type = "edmft" or "gw_edmft" or "edmft_ABC" will all return EDMFT-corrected RPA polarization function
   *   4) screen_type = "crpa_edmft" will return cRPA polarization function with EDMFT correction
   *
   * Usage:
   *   scr_coulomb_t scr_eri(..., screen_type, ...);
   *
   *   // compute the screened interaction
   *   scr_eri.compute(...);
   *
   *   // compute polarzability
   *   auto Pi = scr_eri.eval_Pi_qdep(...);
   */
  class scr_coulomb_t {
  public:
    using mpi_context_t = utils::mpi_context_t<mpi3::communicator>;
    template<nda::MemoryArray Array_base_t>
    using sArray_t = math::shm::shared_array<Array_base_t>;
    template<nda::MemoryArray Array_base_t>
    using dsArray_t = math::shm::distributed_shared_array<Array_base_t>;
    template<int N>
    using shape_t = std::array<long,N>;

  public:
    /**
     * @param pivot_permutation - opt-in (screen_type "rpa" only): the tau-side Pi and W are laid out on (P, Q) blocks
     *                            cut at closed pivot blocks (Pi_tau_orbit_block), and Pi (eval_Pi_rpa_perm) lifts G at
     *                            the IBZ k-points only, runs the k<->R FFTs on one pair per orbit of the space group
     *                            and unpacks the other pairs (pivot_symmetry_t, pair_orbit_maps_t). The layout gw_t's
     *                            "perm" self-energy needs; requires orbit-contiguous closed THC pivots.
     * @param W_ranks_per_matrix - opt-in: ranks of the SLATE grid of each W Dyson matrix (W_omega_balanced_proc_grid),
     *                            0: the number of W_omega_proc_grid. W changes at round-off; the (w, q) matrices are
     *                            balanced over all nproc / W_ranks_per_matrix pools either way.
     * @param cache_G_R_reps    - opt-in (needs pivot_permutation): Pi keeps G(tau) and G(beta-tau) in R space on the
     *                            representatives in MBState::G_R_reps for gw_t's "perm" self-energy of the same G, which
     *                            then skips its own lift, permutation and k -> R FFT. Costs
     *                            nt_loc*2*ns*nk*nrep complex numbers per rank until the self-energy is evaluated.
     * @param w_irrep_blocks    - opt-in (needs pivot_permutation, in-core Z): the W Dyson step of dyson_W_from_Pi_tau is
     *                            solved in the irrep blocks of the magnetic little group (unitary and antiunitary
     *                            elements) of each IBZ q (dyson_W_in_place_irreps), one rank per matrix, with Z of the same
     *                            blocks (its little-group average, so for a THC whose Z is not exactly symmetric W differs
     *                            from the dense solve by that asymmetry). Matrices
     *                            are balanced over the ranks by their block cost. W_ranks_per_matrix must be 0 or 1.
     * @param unordered_pair_orbits - opt-in (needs w_irrep_blocks, the tau-side branch of dyson_W_from_Pi_tau): Pi and W(tau) are
     *                            Hermitian in the pivot basis, so only one of the blocks (o, o') and (o', o) of closed pivot blocks
     *                            is computed (pair_orbit_selection_t): Pi on the representatives of the selected block pairs, the
     *                            irrep-block entries of the selected block pairs are transformed and exchanged, the unselected
     *                            entries are filled from their conjugate transposes before the block solve, and W(tau) holds the
     *                            selected block pairs only (the rest of the tile is zero). Aborts where the dense W tile is needed.
     *                            Changes results at the anti-Hermitian part of Pi and W.
     * @param real_pair_orbits  - opt-in (needs unordered_pair_orbits): Pi works in real R space on the representatives: G(tau), G(beta-tau)
     *                            and Pi are real there (time reversal), so the k <-> R transforms are real transforms of the half spectrum
     *                            (fft_kR_t::half_to_real, real_to_half), the Hadamard product is real and the G_R_reps cache is real.
     *                            Changes results at the imaginary part of the R-space values (round-off).
     */
    scr_coulomb_t(
        const imag_axes_ft::IAFT *ft,
        std::string screen_type,
      std::string div = "gygi",
      bool pivot_permutation = false,
      bool cache_G_R_reps = false,
      long W_ranks_per_matrix = 0,
      bool w_irrep_blocks = false,
      bool unordered_pair_orbits = false,
      bool real_pair_orbits = false);

    scr_coulomb_t(scr_coulomb_t const&) = default;
    scr_coulomb_t(scr_coulomb_t &&) = default;
    scr_coulomb_t& operator=(const scr_coulomb_t &) = default;
    scr_coulomb_t& operator=(scr_coulomb_t &&) = default;

    ~scr_coulomb_t() {}

    /**
     * Compute the dynamic screened interaction and store it in the MBState.
     * @param mb_state  - [INPUT/OUTPUT] MBState object to store the results
     * @param thc       - [INPUT] THC bare Coulomb interaction
     */
    void update_w(MBState &mb_state, THC_ERI auto &thc, long h5_iter=-1);
    void update_w(MBState &mb_state, Cholesky_ERI auto &chol, long h5_iter=-1);

    /**
     * Evaluate the screened interaction from a imaginary-time polarizability
     * @tparam w_out - true: output W(iw); false: output W(t)
     * @param dPi_tqPQ_pos - [INPUT] Polarization function with particle-hole symmetry
     * @param thc          - [INPUT] THC ERI
     * @param reset_input  - [INPUT] free the memory of dPi_tqPQ_pos
     * @param w_pgrid      - [OPTIONAL] processor grid for W(iw); default W_omega_balanced_proc_grid
     * @param w_bsize      - [OPTIONAL] block size for W(iw)
     * @return - Screened interaction W in the THC product basis
     */
    template<bool w_out, nda::MemoryArrayOfRank<4> local_Array_t, typename communicator_t>
    auto dyson_W_from_Pi_tau(memory::darray_t<local_Array_t, communicator_t> &dPi_tqPQ_pos,
                             THC_ERI auto &thc, bool reset_input,
                             std::array<long, 4> w_pgrid = {0, 0, 0, 0},
                             std::array<long, 4> w_bsize = {0, 0, 0, 0})
    -> memory::darray_t<local_Array_t, mpi3::communicator>;

    /// Square (P, Q) block size of W(iω): at least one full block per task, at most 1024
    static long W_omega_PQ_block_size(long Np, long np_P, long np_Q) {
      return std::max(std::min({(long)1024, Np / np_P, Np / np_Q}), 1L);
    }

    static auto W_omega_proc_grid(long nproc, long nqpts_ibz, long nw_b, long Np)
    -> std::tuple<std::array<long, 4>, std::array<long, 4>> {
      // setup pgrid for Pi_wPQ: maximize nqpools: a) nqpts = i * b; b) np = i * bb
      // not sure if this is the optimal configuration
      long np = nproc;
      long nw_half = (nw_b%2==0)? nw_b/2 : nw_b/2 + 1;

      long nqpools = utils::find_proc_grid_max_npools(np, nqpts_ibz, 0.2);
      np /= nqpools;
      long nwpools = utils::find_proc_grid_max_npools(np, nw_half, 0.2);
      np /= nwpools;
      long np_P = utils::find_proc_grid_min_diff(np, 1, 1);
      long np_Q = np / np_P;
      utils::check(nqpools > 0 and nqpools <= nqpts_ibz,
                   "scr_coulomb_t:: nqpools <= 0 or nqpools > nqpts_ibz. nqpools = {}", nqpools);
      utils::check(nqpools > 0 and nwpools <= nw_half,
                   "scr_coulomb_t:: nwpools <= 0 or nwpools > nw_half. nwpools = {}", nwpools);
      utils::check(nproc % nqpools == 0, "gw_t:: gcomm.size() % nqpools != 0");
      utils::check(nproc % (nqpools * nwpools) == 0, "gw_t:: gcomm.size() & (nqpools*nwpools) != 0");


      std::array<long, 4> w_pgrid = {nwpools, nqpools, np_P, np_Q}; // (w, q, P, Q)

      // Setup square block size: make sure block sizes produce at least one full block per task
      std::array<long, 4> w_bsize;
      w_bsize.fill(1);
      w_bsize[2] = W_omega_PQ_block_size(Np, w_pgrid[2], w_pgrid[3]);
      w_bsize[3] = w_bsize[2];

      return std::make_tuple(w_pgrid, w_bsize);
    }

    /**
     * Processor grid and block size of W(iω) for the Dyson step of dyson_W_from_Pi_tau: the (P, Q) grid and block size
     * of W_omega_proc_grid, i.e. the same SLATE grid for every matrix, with the ω axis undivided and all remaining
     * ranks on the q axis, (1, nproc / (np_P np_Q), np_P, np_Q). The q pools can outnumber the q points (the
     * pools beyond the last q hold no matrix); dyson_W_in_place then balances the (ω, q) matrices over all pools
     * (wq_tail_balance_t) and takes Z(q) from one redistribute (dZ_on_wqPQ_layout), both of which need the undivided ω axis.
     * Out-of-core Z has no such redistribute: dyson_W_from_Pi_tau then keeps W_omega_proc_grid.
     * Every matrix is computed on a grid of np_P np_Q ranks with the same block size, so the result equals that of
     * W_omega_proc_grid. With ranks_per_matrix > 0 the (P, Q) grid has that many ranks instead (opt-in: a different
     * grid changes the summation order of each matrix, so W changes at round-off).
     * @return {pgrid, bsize} over the (w, q, P, Q) axes.
     */
    static auto W_omega_balanced_proc_grid(long nproc, long nqpts_ibz, long nw_b, long Np, long ranks_per_matrix = 0)
    -> std::tuple<std::array<long, 4>, std::array<long, 4>> {
      utils::check(ranks_per_matrix >= 0, "W_omega_balanced_proc_grid: ranks_per_matrix = {} < 0", ranks_per_matrix);
      auto [pgrid, bsize] = W_omega_proc_grid(nproc, nqpts_ibz, nw_b, Np);
      if (ranks_per_matrix > 0) {
        // Own number of ranks per matrix: a (P, Q) grid of ranks_per_matrix ranks, with the block size rule of W_omega_proc_grid
        utils::check(nproc % ranks_per_matrix == 0, "W_omega_balanced_proc_grid: nproc = {} is not a multiple of "
                     "ranks_per_matrix = {}", nproc, ranks_per_matrix);
        pgrid[2] = utils::find_proc_grid_min_diff(ranks_per_matrix, 1, 1);
        pgrid[3] = ranks_per_matrix / pgrid[2];
        bsize[2] = W_omega_PQ_block_size(Np, pgrid[2], pgrid[3]);
        bsize[3] = bsize[2];
      }
      long np_PQ = pgrid[2] * pgrid[3];
      return std::make_tuple(std::array<long, 4>{1, nproc / np_PQ, pgrid[2], pgrid[3]}, bsize);
    }

    /**
     * Processor grid and block size for the τ-side auxiliary arrays: Π(t,q,P,Q) as
     * allocated in eval_Pi_rpa_Rspace / eval_Pi_rpa_perm, and by inheritance W(τ) (same grid) and the
     * (q,t) transpose W(q,t,P,Q) (axes 0↔1 swapped). The whole τ-side family, plus
     * the t-pool sub-communicator size np_P*np_Q, comes from here, so the SCF
     * memory/distribution report predicts exactly what the allocator builds.
     * @return {pgrid, bsize} over the (t, q, P, Q) axes.
     */
    static auto Pi_tau_proc_grid(long nproc, long nt_half, long nqpts_ibz, long ns, long nkpts)
    -> std::tuple<std::array<long, 4>, std::array<long, 4>> {
      // CNY: Memory for intermediate objects scales with ntpools.
      // Therefore, we restrict ntpools*ns*nkpts*Np*Np*2 < nt_half*nqpts_ibz*Np*Np
      long ntpools_max = std::max(long(nt_half * nqpts_ibz / (ns * nkpts * 2)), 1L);
      while (nproc % ntpools_max != 0) ntpools_max -= 1;
      long ntpools = utils::find_proc_grid_max_npools(nproc, nt_half, 0.2);
      if (ntpools > ntpools_max) ntpools = ntpools_max;
      long np_PQ = nproc / ntpools;
      long np_P = utils::find_proc_grid_min_diff(np_PQ, 1, 1);
      long np_Q = np_PQ / np_P;

      return std::make_tuple(std::array<long, 4>{ntpools, 1, np_P, np_Q},
                             std::array<long, 4>{1, 1, 1, 1});
    }

    /**
     * (origin, local shape) over the (t, q, P, Q) axes of rank `rank` on the tau-side grid t_pgrid (Pi_tau_proc_grid)
     * when the P and Q axes are cut at P_cuts and Q_cuts (pivot_block_cuts) instead of evenly: the orbit-aligned
     * layout of pivot_permutation, under which every pivot permutation is rank-local. Ranks are ordered as in
     * make_distributed_array for C-order arrays (Q fastest, then P, then t); the t axis is chunked as there
     * (block size 1) and q is whole. Called by eval_Pi_rpa_perm.
     */
    static auto Pi_tau_orbit_block(long rank, std::array<long, 4> t_pgrid, std::array<long, 4> gshape,
                                   std::vector<long> const& P_cuts, std::vector<long> const& Q_cuts)
    -> std::pair<std::array<long, 4>, std::array<long, 4>> {
      utils::check(t_pgrid[1] == 1, "Pi_tau_orbit_block: q axis must be undivided (pgrid[1] = {})", t_pgrid[1]);
      long it = rank / (t_pgrid[3] * t_pgrid[2]);
      auto [t0, t1] = itertools::chunk_range(0, gshape[0], t_pgrid[0], it);
      auto [P0, NP, Q0, NQ] = pivot_orbit_block(rank, t_pgrid[2], t_pgrid[3], P_cuts, Q_cuts);
      std::array<long, 4> origin = {t0, 0, P0, Q0};
      std::array<long, 4> lshape = {t1 - t0, gshape[1], NP, NQ};
      return {origin, lshape};
    }

    /**
     * Transform path of each leg of eval_Pi_rpa_Rspace (blocked FFT or dense gemm).
     */
    struct Pi_transform_paths_t {
      bool k_fft;  // G(k) -> G(R) legs by FFT; else gemm with sf_Rk and X_R_PQ staging
      bool q_fft;  // Pi(R) -> Pi(q_ibz) by FFT on the full q mesh (first nqpts_ibz rows kept); else gemm with sf_qR
    };

    /**
     * Decide the transform path of the k legs and of the q leg independently.
     * Shared by eval_Pi_rpa_Rspace and the SCF memory report so the prediction
     * matches what is allocated. The k legs need MF->kpts() to be the full
     * Gamma-centered MP mesh; the q leg needs nqpts_ibz == nkpts (no q reduction),
     * or the temporary COQUI_JML_PI_QFFT switch, which takes FFT on the full q mesh
     * and keeps the first nqpts_ibz rows (Qpts_ibz() is a prefix of Qpts()).
     * @param kpts_cart - [INPUT] MF->kpts() in Cartesian coordinates
     * @param lattv     - [INPUT] lattice vectors as rows
     * @param kp_grid   - [INPUT] MP mesh dimensions
     * @param nqpts_ibz - [INPUT] number of irreducible q-points
     */
    static Pi_transform_paths_t Pi_transform_paths(
        [[maybe_unused]] ::nda::ArrayOfRank<2> auto const& kpts_cart,
        [[maybe_unused]] ::nda::ArrayOfRank<2> auto const& lattv,
        [[maybe_unused]] ::nda::ArrayOfRank<1> auto const& kp_grid,
        [[maybe_unused]] long nqpts_ibz) {
#if defined(ENABLE_FFTW)
      const long nkpts = kpts_cart.shape(0);
      const bool fft_allowed = (nkpts != 1) && !utils::debug_gemm_ft();
      // JML: temporary switch to time FFT + IBZ-row gather against gemm for the q leg
      const bool q_fft_requested = (std::getenv("COQUI_JML_PI_QFFT") != nullptr);
      return {fft_allowed && math::fft::fft_kR_t::is_full_mp_mesh(kpts_cart, lattv, kp_grid),
              fft_allowed && (nqpts_ibz == nkpts || q_fft_requested)};
#else
      return {false, false};
#endif
    }

    /**
     * Evaluate the screened interaction W in place from a Matsubara polarizability
     * @param dPi_wqPQ - [INPUT/OUTPUT] polarizability / screened interaction: (nw, nqpts_ibz, Np, Np)
     * @param thc      - [INTPUT] THC ERI object
     */
    template<nda::MemoryArray Array_4D_t, typename communicator_t>
    void dyson_W_in_place(memory::darray_t<Array_4D_t, communicator_t> &dPi_wqPQ,
                          THC_ERI auto &thc);

    /**
     * Evaluate the screened interaction W in place from a Matsubara polarizability, with every matrix solved in the irrep
     * blocks of the little group of its IBZ q (w_irrep_blocks): W_c = Z (I - Pi Z)^{-1} - Z per block, one rank per matrix
     * (the (w, q, P, Q) grid of W_omega_balanced_proc_grid with ranks_per_matrix = 1), the matrices balanced over the ranks by
     * their block cost (wq_weighted_balance_t). On the first call it builds the bases of all IBZ q on rank 0 (broadcast) and
     * the Z blocks of all IBZ q in a node-shared store (build_w_irrep_cache); later calls reuse them.
     * @param dPi_wqPQ - [INPUT/OUTPUT] polarizability / screened interaction: (nw, nqpts_ibz, Np, Np)
     * @param thc      - [INPUT] THC ERI object
     */
    template<nda::MemoryArray Array_4D_t, typename communicator_t>
    void dyson_W_in_place_irreps(memory::darray_t<Array_4D_t, communicator_t> &dPi_wqPQ,
                                 THC_ERI auto &thc);

    /**
     * Evaluate W(tau) from Pi(tau) with the irrep-block Dyson step and the tau <-> omega transforms on the irrep blocks (w_irrep_blocks):
     * every rank transforms its (P, Q) tile of Pi(t, q) to the entries of the irrep blocks it owns (the tile lies in closed pivot blocks, so
     * the transform is rank-local), Fourier transforms only those entries, sends them to the rank that solves the matrix (w, q)
     * (wq_weighted_balance_t), and gets the blocks of W back to expand its tile of W(t, q). Needs the tau axis whole on every rank
     * (t_pgrid[0] == 1) and the orbit-aligned (P, Q) layout of pivot_permutation. Called by dyson_W_from_Pi_tau when those hold.
     * @param dPi_tqPQ    - [INPUT/OUTPUT] polarizability on the orbit-aligned layout: (nt, nqpts_ibz, Np, Np); reset if reset_input
     * @param thc         - [INPUT] THC ERI object
     * @param reset_input - [INPUT] free Pi(tau) once its blocks are extracted
     * @return W(tau) on the layout of Pi(tau)
     */
    template<nda::MemoryArray Array_4D_t, typename communicator_t>
    auto dyson_W_tau_irreps(memory::darray_t<Array_4D_t, communicator_t> &dPi_tqPQ,
                            THC_ERI auto &thc, bool reset_input)
    -> memory::darray_t<Array_4D_t, mpi3::communicator>;

    // Optional RPA sink. The caller consumes one distributed τ plane
    // before it is reused. G(t) is still lifted once per physical τ.
    using pi_plane_t = memory::darray_t<nda::array<ComplexType,4>,mpi3::communicator>;
    using pi_sink_t = std::function<void(long,pi_plane_t const&)>;
    void set_pi_sink(pi_sink_t sink) { _pi_sink = std::move(sink); }

    // Optional W_c(iω) sink invoked once per solved (q_ibz, iw) matrix in
    // dyson_W_tau_irreps (B3) and dyson_W_in_place_irreps (B2).
    using w_omega_sink_t = std::function<void(long, long, nda::array_const_view<ComplexType, 2>)>;
    void set_w_omega_sink(w_omega_sink_t sink) { _w_omega_sink = std::move(sink); }

    /**
     * Evaluate q-dependent polarization function
     *
     * @param G_tskij         - [INPUT] Green's function in primary basis: (nts, ns, nkpts_ibz, nbnd, nbnd)
     * @param thc             - [INPUT] THC-ERI instance
     * @param screen_type     - [INPUT] method for polarizability
     * @param proj            - [INPUT] bosonic projector (optional)
     * @param coqui_h5_prefix - [INPUT] prefix for CoQui h5 where pi_imp/pi_dc are stored (optional)
     * @param pi_imp          - [INPUT] impurity polarizability (optional)
     * @param pi_dc           - [INPUT] double-counting polarizability (optional)
     * @return - Polarization function in k space: (nts, nqpts_ibz, Np, Np)
     */
    auto eval_Pi_qdep(const nda::MemoryArrayOfRank<5> auto &G_tskij, THC_ERI auto &thc,
                      const projector_boson_t* proj=nullptr,
                      const nda::array_view<ComplexType, 5> *pi_imp=nullptr,
                      const nda::array_view<ComplexType, 5> *pi_dc=nullptr)
    -> memory::darray_t<memory::array<HOST_MEMORY, ComplexType, 4>, mpi3::communicator>;

    auto eval_Pi_qdep(MBState &mb_state, THC_ERI auto &thc)
    -> memory::darray_t<memory::array<HOST_MEMORY, ComplexType, 4>, mpi3::communicator>;

    // TODO function to return Pi(w) directly

    /**
     * compute the Green's function on the THC interpolating points on a specific time point
     * @param it       - [INPUT] time index
     * @param G_tskij - [INPUT] Green's function in a primary basis on shared memory
     * @param dG_skPQ  - [OUTPUT] Green's function on THC interpolating points at it in a distributed array
     * @param thc      - [INPUT] THC-ERI instance
     * @param minus_t  - [INPUT] false: compute G at tau=(0,beta/2); true: compute G at tau=(0,-beta/2)
     */

    /**
     * Specialized version of FT function for distributed array along (tau, w)-axes
     */
    template<nda::MemoryArrayOfRank<4> local_Array_t, typename communicator_t>
    auto tau_to_w(memory::darray_t<local_Array_t, communicator_t> &dPi_tqPQ_pos,
                  std::array<long, 4> w_pgrid_out,
                  std::array<long, 4> w_bsize_out = {},
                  bool reset_input = false)
    -> memory::darray_t<local_Array_t, mpi3::communicator>;

    template<nda::MemoryArrayOfRank<4> local_Array_t, typename communicator_t>
    auto w_to_tau(memory::darray_t<local_Array_t, communicator_t> &dW_wqPQ_pos,
                  std::array<long, 4> t_pgrid_out,
                  std::array<long, 4> t_bsize_out = {},
                  bool reset_input = false,
                  std::optional<std::pair<std::array<long, 4>, std::array<long, 4>>> t_block_out = std::nullopt)
    -> memory::darray_t<local_Array_t, mpi3::communicator>;

    template<typename comm_t>
    void dump_eps_inv_head(const nda::ArrayOfRank<2> auto &eps_inv_head_tq,
                           const nda::ArrayOfRank<1> auto &eps_inv_head_t,
                           std::string coqui_h5_prefix, long iter,
                           comm_t &comm, mf::MF &mf);

  private:
    pi_sink_t _pi_sink;
    w_omega_sink_t _w_omega_sink;
    /**
     * Evaluate polarization function by computing the convolution on the R space
     * @param G_tskij - [INPUT] Green's function in a primary basis on shared memory:
     *                   (nts, ns , nkpts_ibz, nbnd, nbnd)
     * @param thc      - [INPUT] THC-ERI instance
     * @return - Polarization function in k space: (nts, nqpts_ibz, Np, Np)
     */
    auto eval_Pi_rpa_Rspace(const nda::MemoryArrayOfRank<5> auto &G_tskij, THC_ERI auto &thc)
    -> memory::darray_t<memory::array<HOST_MEMORY, ComplexType, 4>, mpi3::communicator>;

    /**
     * Evaluate polarization function by computing the convolution on the R space of one representative pivot pair
     * per orbit of the space group, then unpacking Pi(q_ibz) of every pair (pivot_permutation; see
     * eval_Pi_rpa_perm in rpa_pi.icc). The Pi_transform_paths and utils::debug_gemm_ft() options of
     * eval_Pi_rpa_Rspace are not read: the k <-> R transforms are always the strided mesh-ordered FFTs.
     * @param G_tskij - [INPUT] Green's function in a primary basis on shared memory:
     *                   (nts, ns , nkpts_ibz, nbnd, nbnd)
     * @param thc      - [INPUT] THC-ERI instance
     * @param G_R_reps - [OUTPUT] if not null: G(tau) and G(beta-tau) of the representatives in R space (MBState::G_R_reps)
     * @return - Polarization function in k space on the orbit-aligned layout: (nts, nqpts_ibz, Np, Np)
     */
    auto eval_Pi_rpa_perm(const nda::MemoryArrayOfRank<5> auto &G_tskij, THC_ERI auto &thc,
                          std::optional<MBState::G_R_reps_t> *G_R_reps = nullptr)
    -> memory::darray_t<memory::array<HOST_MEMORY, ComplexType, 4>, mpi3::communicator>;

    /**
     * Evaluate polarization function by computing the convolution on the k space
     * @param G_tskij - [INPUT] Green's function in a primary basis on shared memory:
     *                   (nts, ns , nkpts_ibz, nbnd, nbnd)
     * @param thc      - [INPUT] THC-ERI instance
     * @return - Polarization function in k space: (nts, nqpts_ibz, Np, Np)
     */
    auto eval_Pi_rpa_kspace(const nda::MemoryArrayOfRank<5> auto &G_tskij, THC_ERI auto &thc)
    -> memory::darray_t<memory::array<HOST_MEMORY, ComplexType, 4>, mpi3::communicator>;

    // details of eval_Pi_all_kspace
    template<nda::MemoryArray Array_5D_t, nda::MemoryArray Array_4D_t, typename communicator_t>
    void eval_Pi_rpa_k_impl(const memory::darray_t<Array_5D_t, communicator_t> &dGp_sktPQ_c,
                            const memory::darray_t<Array_5D_t, communicator_t> &dGn_sktPQ,
                            memory::darray_t<Array_4D_t, communicator_t> &dPi_qtPQ,
                            THC_ERI auto &thc);

    auto eval_Pi_rpa_active(const nda::ArrayOfRank<5> auto &G_tskij, THC_ERI auto &thc,
                            const projector_t &proj, int scheme)
    -> memory::darray_t<memory::array<HOST_MEMORY, ComplexType, 4>, mpi3::communicator>;

    auto upfold_pi_local(
        const nda::MemoryArrayOfRank<5> auto &Pi_loc_tabcd,
        THC_ERI auto &thc,
        const projector_boson_t &proj,
        std::array<long, 4> pgrid, std::array<long, 4> bsize)
    -> memory::darray_t<memory::array<HOST_MEMORY, ComplexType, 4>, mpi3::communicator>;

  private:
    const imag_axes_ft::IAFT* _ft = nullptr;

    std::string _screen_type = "";

    std::string _div_treatment;
    bool _pivot_permutation = false;
    bool _cache_G_R_reps = false;
    long _W_ranks_per_matrix = 0;
    bool _w_irrep_blocks = false;
    bool _unordered_pair_orbits = false;
    bool _real_pair_orbits = false;
    utils::TimerManager _Timer;
    double _W_irrep_t_transform = 0.0, _W_irrep_t_solve = 0.0;   // seconds of this rank in the irrep transforms / block solves

    /// Bases of the little groups and the node-shared Z blocks of every IBZ q, built by build_w_irrep_cache
    struct w_irrep_cache_t {
      std::vector<little_group_basis_t> basis;             // per IBZ q
      std::vector<long> z_offset;                          // per IBZ q: offset of its blocks in sZ_blocks
      std::vector<double> cost;                            // per IBZ q: block cost in units of one dense matrix
      std::optional<sArray_t<nda::array_view<ComplexType, 1>>> sZ_blocks;   // Z_i of every q, node-shared
    };
    /// Entries of the irrep blocks of every q split over the (P, Q) tiles of the tau layout, and the matrices this rank solves
    /// (dyson_W_tau_irreps); valid for the tile geometry it was built for
    struct w_tile_cache_t {
      std::vector<std::array<long, 4>> tiles;                  // (P0, NP, Q0, NQ) of every rank
      std::vector<std::vector<long>> len;                      // [q][tile]: entries of q of the tile
      std::vector<long> q_off;                                 // offset of q in the entries of this rank's tile; the last is the total
      std::vector<std::vector<int>> own_pos;                   // [q]: positions of the entries of this rank's tile
      std::map<long, std::vector<std::vector<int>>> solved_pos;   // [q solved here][tile]: positions of its entries
      std::shared_ptr<wq_weighted_balance_t> balance;          // who solves which (w, q)
      std::vector<long> solved;                                // ids (q nw + w) of the matrices solved here
      std::vector<long> slot_off;                              // offset of each solved matrix in its store; the last is the total
      std::optional<pair_orbit_selection_t> selection;         // unordered pair orbits: the selected block pairs of the tile layout
    };
    std::shared_ptr<w_tile_cache_t> _w_tile_cache;
    std::shared_ptr<w_irrep_cache_t> _w_irrep_cache;       // shared between copies of this object
    /// w_pgrid, w_bsize: the (w, q, P, Q) layout of one rank per matrix, on which the Z blocks of the q are computed
    void build_w_irrep_cache(std::array<long, 4> w_pgrid, std::array<long, 4> w_bsize, THC_ERI auto &thc);

    // Distributed bosonic τ↔ω FT engine. The public tau_to_w / w_to_tau
    // delegate to this; it owns the FT timers and the leak-check gate.
    scr_coulomb_fourier_t _scr_fourier;

    // Blocked-FFT engines for the spatial k<->R transform in eval_Pi_rpa_Rspace.
    // Built lazily; _fft_k transforms the kpts-indexed G, _fft_q the Qpts-indexed Pi.
    // Used per leg as decided by Pi_transform_paths.
    std::optional<math::fft::fft_kR_t> _fft_k, _fft_q;
  public:
    utils::TimerManager& timer() { return _Timer; }

    /**
     * Print the RPA polarizability (Π) and screened-interaction (W) timers.
     * These are recorded by eval_Pi_qdep / dyson_W_in_place and the bosonic
     * FT engine but were previously never surfaced, leaving the dominant scGW
     * cost invisible. Called at the end of update_w.
     */
    void print_timers(int level = 2);

    std::string div_treatment() const { return _div_treatment; }
    bool pivot_permutation() const { return _pivot_permutation; }
    bool cache_G_R_reps() const { return _cache_G_R_reps; }
    long W_ranks_per_matrix() const { return _W_ranks_per_matrix; }
    bool w_irrep_blocks() const { return _w_irrep_blocks; }
    bool unordered_pair_orbits() const { return _unordered_pair_orbits; }
    bool real_pair_orbits() const { return _real_pair_orbits; }
    std::string& screen_type() { return _screen_type; };
    std::string screen_type() const { return _screen_type; };

  }; // scr_coulomb_t
} // solvers
}// methods

#endif //COQUI_SCR_COULOMB_T_H
