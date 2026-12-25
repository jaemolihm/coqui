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


#ifndef COQUI_THC_SOLVER_COMMON_HPP
#define COQUI_THC_SOLVER_COMMON_HPP

#include <algorithm>
#include <numeric>
#include <optional>
#include <span>
#include <vector>
#include "mpi3/communicator.hpp"
#include "mpi3/shared_window.hpp"
#include "nda/nda.hpp"
#include "utilities/proc_grid_partition.hpp"
#include "numerics/nda_functions.hpp"
#include "numerics/gemm_guard.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "numerics/shared_array/nda.hpp"
#include "numerics/shared_array/detail/concepts.hpp"

#include "methods/ERI/detail/concepts.hpp"

namespace methods {
  namespace solvers {
    /**
     * A collection of functions for basis transformation
     * between the primary basis and the auxiliary basis
     * Still in design stage...
     */
    struct thc_solver_comm {
      template<nda::MemoryArray local_Array_t>
      using dArray_t = math::nda::distributed_array<local_Array_t, mpi3::communicator>;
      template<nda::MemoryArray Array_base_t>
      using sArray_t = math::shm::shared_array<Array_base_t>;
      template<int N>
      using shape_t = std::array<long, N>;

      /**
       * Basis transformation from the primary basis to the THC auxiliary basis
       * [array type]: normal array -> normal array
       * @param ip      - [INPUT] polarization index.
       * @param iq      - [INPUT] polarization index.
       * @param O_Iab   - [INPUT] tensor in the primary basis:
       *                  (nts, ns, nkpts_ibz, nbnd, nbnd) or (ns, nkpts_ibz, Np, Np)
       * @param O_IPQ   - [OUTPUT] tensor in the auxiliary basis for polarization (ip,iq):
       *                  (nts, ns, nkpts_ibz, Np, Np) or (ns, nkpts_ibz, Np, Np)
       * @param thc     - [INPUT] THC-ERI instance
       * @param kp_map  - [INPUT] mapping of k-point indices to their symmetry-related ones inside IBZ
       * @param kp_trev - [INPUT] whether time-reversal symmetry is needed in combination
       *                  with space group symmetry
       */
      template<nda::MemoryArray Array_primary_t, nda::MemoryArray Array_aux_t, THC_ERI thc_t>
      static void primary_to_aux(int ip, int iq, const Array_primary_t &O_Iab,
                                 Array_aux_t &O_IPQ,
                                 thc_t &thc,
                                 nda::ArrayOfRank<1> auto const& kp_map,
                                 nda::ArrayOfRank<1> auto const& kp_trev) {
        _primary_to_aux_impl(ip,iq,O_Iab, O_IPQ, thc, kp_map, kp_trev, 1, 0, 1);
      }

      /**
       * Basis transformation from the primary basis to the THC auxiliary basis
       * [array type]: normal array -> shared array
       * @param ip      - [INPUT] polarization index.
       * @param iq      - [INPUT] polarization index
       * @param O_Iab   - [INPUT] tensor in the primary basis:
       *                  (nts, ns, nkpts_ibz, nbnd, nbnd) or (ns, nkpts_ibz, Np, Np)
       * @param O_IPQ   - [OUTPUT] tensor in the auxiliary basis for polarization ip:
       *                  (nts, ns, nkpts_ibz, Np, Np) or (ns, nkpts_ibz, Np, Np)
       * @param thc     - [INPUT] THC-ERI instance
       * @param kp_map  - [INPUT] mapping of k-point indices to their symmetry-related ones inside IBZ
       * @param kp_trev - [INPUT] whether time-reversal symmetry is needed in combination
       *                  with space group symmetry
       * @param nbatch  - [INPUT] batch size of temporary objects
       */
      template<nda::MemoryArray Array_primary_t, nda::MemoryArray Array_aux_t, THC_ERI thc_t>
      static void primary_to_aux(int ip, int iq,  const Array_primary_t &O_Iab,
                                 sArray_t<Array_aux_t> &O_IPQ,
                                 thc_t &thc,
                                 nda::ArrayOfRank<1> auto const& kp_map,
                                 nda::ArrayOfRank<1> auto const& kp_trev,
                                 long nbatch = -1) {
        int rank = O_IPQ.communicator()->rank();
        int comm_size = O_IPQ.communicator()->size();
        O_IPQ.win().fence();
        _primary_to_aux_impl(ip,iq,O_Iab, O_IPQ.local(), thc, kp_map, kp_trev, nbatch,
                             rank, comm_size);
        O_IPQ.win().fence();
        O_IPQ.all_reduce();
      }

      /**
       * Basis transformation from the primary basis to the THC auxiliary basis
       * [array type]: normal array -> distributed array
       * @param ip      - [INPUT] polarization index.
       * @param iq      - [INPUT] polarization index
       * @param O_Iab   - [INPUT] tensor in the primary basis:
       *                  (nts, ns, nkpts_ibz, nbnd, nbnd) or (ns, nkpts_ibz, nbnd, nbnd)
       * @param O_IPQ   - [OUTPUT] tensor in the auxiliary basis for polarization ip:
       *                  (nts, ns, nkpts_ibz, Np, Np) or (ns, nkpts_ibz, Np, Np)
       * @param thc     - [INPUT] THC-ERI instance
       * @param kp_map  - [INPUT] mapping of k-point indices to their symmetry-related ones inside IBZ
       * @param kp_trev - [INPUT] whether time-reversal symmetry is needed in combination
       *                  with space group symmetry
       * @param k_out_row - [INPUT] rank-4 O_Iab only: row of O_IPQ's k axis that receives k-point k,
       *                  for the first k_out_row.size() k-points only (empty: all k, row k).
       *                  eval_Pi_rpa_Rspace lifts G(k) into its lexicographic FFT mesh slot with it.
       */
      template<nda::MemoryArray Array_primary_t, nda::MemoryArray Array_aux_t, THC_ERI thc_t, typename communicator_t>
      static void primary_to_aux(int ip, int iq, const Array_primary_t &O_Iab,
                                 memory::darray_t<Array_aux_t, communicator_t> &O_IPQ,
                                 thc_t &thc,
                                 nda::ArrayOfRank<1> auto const& kp_map,
                                 nda::ArrayOfRank<1> auto const& kp_trev,
                                 std::span<const long> k_out_row = {}) {
        constexpr int rank = ::nda::get_rank<Array_primary_t>;

        if constexpr (rank == 5) {
          // O_Iab = O_tskab, O_IPQ = O_tskPQ
          utils::check(k_out_row.empty(), "primary_to_aux: k_out_row is supported for rank 4 only.");
          auto t_loc_rng = O_IPQ.local_range(0);
          auto P_offset = O_IPQ.origin()[3];
          auto Q_offset = O_IPQ.origin()[4];

          auto O_tskab_loc = O_Iab(t_loc_rng, nda::ellipsis{});
          auto O_tskPQ_loc = O_IPQ.local();
          utils::check(O_IPQ.global_shape()[2] == O_IPQ.local_shape()[2], "primary_to_aux: Does not support mpi distributed along k-axis.");

          // execute locally
          _primary_to_aux_impl(ip,iq,O_tskab_loc, O_tskPQ_loc, thc, kp_map, kp_trev, 1,
                               0, 1, P_offset, Q_offset);
        } else if constexpr (rank == 4) {
          // O_Iab = O_skab, O_IPQ = O_skPQ
          auto P_offset = O_IPQ.origin()[2];
          auto Q_offset = O_IPQ.origin()[3];

          auto O_skPQ_loc = O_IPQ.local();
          utils::check(O_IPQ.global_shape()[1] == O_IPQ.local_shape()[1], "primary_to_aux: Does not support mpi distributed along k-axis.");

          // execute locally
          _primary_to_aux_impl(ip,iq,O_Iab, O_skPQ_loc, thc, kp_map, kp_trev, 1,
                               0, 1, P_offset, Q_offset, k_out_row);
        } else {
          static_assert(rank == 4 or rank == 5, "thc_solver_comm::primary_to_aux: Rank != 5 or 4");
        }
      }

      /**
       * Basis transformation from the primary basis to the THC auxiliary basis
       * [array type]: shared array -> distributed array
       * @param ip      - [INPUT] polarization index.
       * @param O_Iab   - [INPUT] tensor in the primary basis:
       *                  (nts, ns, nkpts_ibz, nbnd, nbnd) or (ns, nkpts_ibz, Np, Np)
       * @param O_IPQ   - [OUTPUT] tensor in the auxiliary basis for polarization ip:
       *                  (nts, ns, nkpts_ibz, Np, Np) or (ns, nkpts_ibz, Np, Np)
       * @param thc     - [INPUT] THC-ERI instance
       * @param kp_map  - [INPUT] mapping of k-point indices to their symmetry-related ones inside IBZ
       * @param kp_trev - [INPUT] whether time-reversal symmetry is needed in combination
       *                  with space group symmetry
       */
      template<nda::MemoryArray Array_primary_t, nda::MemoryArray Array_aux_t, THC_ERI thc_t, typename communicator_t>
      static void primary_to_aux(int ip, int iq, const sArray_t<Array_primary_t> &O_Iab,
                                 memory::darray_t<Array_aux_t, communicator_t> &O_IPQ,
                                 thc_t &thc,
                                 nda::ArrayOfRank<1> auto const& kp_map,
                                 nda::ArrayOfRank<1> auto const& kp_trev) {
        primary_to_aux(ip,iq,O_Iab.local(), O_IPQ, thc, kp_map, kp_trev);
      }

      /**
       * Basis transformation from the THC auxiliary basis to the primary basis
       * [array type]: nda array -> nda array
       * @param ip      - [INPUT] polarization index.
       * @param O_IPQ  - [INPUT] tensor in the auxiliary basis:
       *                 (nts, ns, nkpts_ibz, Np, Np) or (ns, nkpts_ibz, Np, Np)
       * @param O_Iab  - [OUTPUT] tensor in the primary basis for polarization ip:
       *                 (nts, ns, nkpts_ibz, nbnd, nbnd) or (ns, nkpts_ibz, Np, Np)
       * @param thc    - [INPUT] THC-ERI instance
       * @param kp_map - [INPUT] mapping of k-points based on a given symmetry operation
       */
      template<nda::MemoryArray Array_aux_t, nda::MemoryArray Array_primary_t, THC_ERI thc_t>
      static void aux_to_primary(int ip, int iq, ComplexType scl, const Array_aux_t &O_IPQ,
                                 Array_primary_t &O_Iab,
                                 thc_t &thc,
                                 nda::ArrayOfRank<1> auto const& kp_map) {
        _aux_to_primary_impl(ip,iq,scl,O_IPQ, O_Iab, thc, kp_map, 1, 0, 1);
      }

      /**
       * Basis transformation from the THC auxiliary basis to the primary basis
       * [arrary type]: distributed array -> shared memory array
       * @param ip      - [INPUT] polarization index.
       * @param iq      - [INPUT] polarization index.
       * @param scl     - [INPUT] Multiplicative scalar. 
       * @param O_IPQ   - [INPUT] tensor in the auxiliary basis for polarization ip::
       *                 (nts, ns, nkpts_ibz, Np, Np) or (ns, nkpts_ibz, Np, Np)
       * @param O_Iab   - [OUTPUT] tensor in the primary basis:
       *                 (nts, ns, nkpts_ibz, nbnd, nbnd) or (ns, nkpts_ibz, nbnd, nbnd)
       * @param thc    - [INPUT] THC-ERI instance
       * @param kp_map - [INPUT] mapping of k-points based on a given symmetry operation
       */
      template<nda::MemoryArray Array_aux_t, nda::MemoryArray Array_primary_t, THC_ERI thc_t, typename communicator_t>
      static void aux_to_primary(int ip, int iq, 
                                 ComplexType scl,
                                 const memory::darray_t<Array_aux_t, communicator_t> &O_IPQ,
                                 sArray_t<Array_primary_t> &O_Iab,
                                 thc_t &thc,
                                 nda::ArrayOfRank<1> auto const& kp_map) {
        constexpr int rank = nda::get_rank<Array_primary_t>;
        static_assert(nda::get_rank<Array_aux_t> == nda::get_rank<Array_primary_t>,
                      "thc_solver_comm::aux_to_primay: rank mismatches!");
        static_assert(rank==4 or rank==5, "thc_solver_comm::aux_to_primary: Rank != 5 or 4");
        using value_type = typename std::decay_t<Array_primary_t>::value_type;

        // to compensate for reduction (node_sync: O_Iab may be a striped array, which has no MPI window)
        O_Iab.node_sync();
        O_Iab.communicator()->barrier();
        if(O_Iab.node_comm()->root())
          O_Iab.local() /= value_type(O_Iab.internode_comm()->size());
        O_Iab.node_comm()->barrier();

        if constexpr (rank == 5) {
          auto pgrid = O_IPQ.grid();
          auto t_rng = O_IPQ.local_range(0);
          auto s_rng = O_IPQ.local_range(1);
          auto k_rng = O_IPQ.local_range(2);

          auto [t_org, s_org, k_org, P_org, Q_org] = O_IPQ.origin();
          auto [nt, ns, nkpts, NP, NQ] = O_IPQ.global_shape();
          utils::check(nkpts == O_IPQ.local_shape()[2], "aux_to_primary: Does not support mpi distributed along k-axis.");

          auto O_tskab_loc = O_Iab.local()(t_rng, s_rng, k_rng, nda::ellipsis{});
          auto O_tskPQ_loc = O_IPQ.local();

          // Setup wq_intra_comm
          communicator_t *gcomm = O_IPQ.communicator();
          int color = t_org * ns * nkpts + s_org * nkpts + k_org;
          int key = gcomm->rank();
          communicator_t dim0_intra_comm = gcomm->split(color, key);
          utils::check(dim0_intra_comm.size() == pgrid[3] * pgrid[4], "dim0_intra_comm.size() != pgrid[3]*pgrid[4]");

          _aux_to_primary_impl(ip,iq,dim0_intra_comm, scl, O_tskPQ_loc, O_tskab_loc, thc, kp_map, k_org, P_org, Q_org);
        } else if constexpr (rank == 4) {
          auto pgrid = O_IPQ.grid();
          auto s_rng = O_IPQ.local_range(0);
          auto k_rng = O_IPQ.local_range(1);

          auto [s_org, k_org, P_org, Q_org] = O_IPQ.origin();
          auto [ns, nkpts, NP, NQ] = O_IPQ.global_shape();
          utils::check(nkpts == O_IPQ.local_shape()[1], "aux_to_primary: Does not support mpi distributed along k-axis.");

          auto O_tskab_loc = O_Iab.local()(s_rng, k_rng, nda::ellipsis{});
          auto O_tskPQ_loc = O_IPQ.local();

          // Setup q_intra_comm
          communicator_t *gcomm = O_IPQ.communicator();
          int color = s_org * nkpts + k_org;
          int key = gcomm->rank();
          communicator_t dim0_intra_comm = gcomm->split(color, key);
          utils::check(dim0_intra_comm.size() == pgrid[2]*pgrid[3], "dim0_intra_comm.size() != pgrid[2]*pgrid[3]");

          _aux_to_primary_impl(ip,iq,dim0_intra_comm, scl, O_tskPQ_loc, O_tskab_loc, thc, kp_map,  k_org, P_org, Q_org);
        }
        // reduce
        O_Iab.node_sync();
        O_Iab.all_reduce();
      }

      /**
       * Basis transformation from the THC auxiliary basis to the primary basis
       * [array type]: shared array -> normal array
       * @param ip      - [INPUT] polarization index.
       * @param iq      - [INPUT] polarization index.
       * @param scl     - [INPUT] Multiplicative scalar. 
       * @param O_IPQ   - [INPUT] tensor in the auxiliary basis for polarization ip::
       *                 (nts, ns, nkpts_ibz, Np, Np) or (ns, nkpts_ibz, Np, Np)
       * @param O_Iab   - [OUTPUT] tensor in the primary basis:
       *                 (nts, ns, nkpts_ibz, nbnd, nbnd) or (ns, nkpts_ibz, nbnd, nbnd)
       * @param thc    - [INPUT] THC-ERI instance
       * @param kp_map - [INPUT] mapping of k-points based on a given symmetry operation
       * @param nbatch - [OPTIONAL] batch size for temporary objects
       */
      template<nda::MemoryArray Array_aux_t, nda::MemoryArray Array_primary_t, THC_ERI thc_t>
      static void aux_to_primary(int ip, int iq, 
                                 ComplexType scl,
                                 const sArray_t<Array_aux_t> &O_IPQ,
                                 Array_primary_t &O_Iab,
                                 thc_t &thc,
                                 nda::ArrayOfRank<1> auto const& kp_map,
                                 long nbatch = -1) {
        int rank = O_IPQ.communicator()->rank();
        int comm_size = O_IPQ.communicator()->size();
        using value_type = typename std::decay_t<Array_primary_t>::value_type;
        // to compensate for reduction
        O_Iab() /= value_type(O_IPQ.communicator()->size());
        _aux_to_primary_impl(ip,iq,scl,O_IPQ.local(), O_Iab, thc, kp_map, nbatch,
                            rank, comm_size);
        O_IPQ.communicator()->all_reduce_in_place_n(O_Iab.data(), O_Iab.size(), std::plus<>{});
      }

      /**
       * The P rows read by the ranks of one node: the distinct row ranges [P_origin, P_origin + NP_loc) of its ranks, ascending, and the
       * first row of each in the node-shared buffer of lift_left_factor_node.
       */
      struct node_rows_t {
        std::vector<std::array<long, 2>> segments;   // (first global P row, number of rows) of each distinct range
        long nrows = 0;                              // total number of rows of the node buffer
        /// Row of the node buffer that holds global P row P.
        long row_of(long P) const {
          long r = 0;
          for (auto const& [p0, n] : segments) {
            if (P >= p0 and P < p0 + n) return r + P - p0;
            r += n;
          }
          utils::check(false, "thc_solver_comm::node_rows_t::row_of: P row {} is not read by this node", P);
          return -1;
        }
      };

      /**
       * Collects the P row ranges of the ranks of node_comm (Pi and Sigma tiles: ranks of one P chunk hold the same range).
       * Collective on node_comm. Called once per evaluation, before lift_left_factor_node.
       */
      static node_rows_t make_node_rows(mpi3::shared_communicator& node_comm, long P_origin, long NP_loc) {
        std::array<long, 2> mine{P_origin, NP_loc};
        std::vector<long> all_ranges(2 * node_comm.size());
        MPI_Allgather(mine.data(), 2, MPI_LONG, all_ranges.data(), 2, MPI_LONG, node_comm.get());
        std::vector<std::array<long, 2>> ranges;
        for (int r = 0; r < node_comm.size(); ++r) ranges.push_back({all_ranges[2 * r], all_ranges[2 * r + 1]});
        std::sort(ranges.begin(), ranges.end());
        ranges.erase(std::unique(ranges.begin(), ranges.end()), ranges.end());
        node_rows_t rows;
        for (auto const& rg : ranges) {
          // Distinct tiles of one grid row never overlap
          utils::check(rows.segments.empty() or rows.segments.back()[0] + rows.segments.back()[1] <= rg[0],
                       "thc_solver_comm::make_node_rows: overlapping P row ranges on one node");
          rows.segments.push_back(rg);
          rows.nrows += rg[1];
        }
        return rows;
      }

      /**
       * Stage 1 of the primary -> auxiliary lift, once per node instead of once per rank of a P row:
       *     A(s,k,r,b) = sum_a X(s,k)(rows(r),a) O(s,kp_map(k))(a,b),  O^T for a time-reversal image of the IBZ k-point,
       * for the node's P rows. The (s, k, row) entries are split evenly over the ranks of the node and written into the node-shared
       * sA_skrb, which primary_to_aux_row_groups reads (A_skrb) to form stage 2, A conj(X(Q run))^T. The ranks of the node
       * that share a P chunk would otherwise each form the same A.
       * No synchronization: the caller calls sA_skrb.node_sync() before any rank reads A. Called by the unordered-pair-orbit Pi and Sigma
       * for each lift of G(tau); two buffers used alternately need one node_sync per lift (a rank that passes the node_sync of lift j has
       * every rank done with its reads of lift j-1).
       * @param O_Iab    - [INPUT] (ns, nkpts_ibz, nbnd, nbnd) tensor in the primary basis
       * @param rows     - [INPUT] P rows of the node (make_node_rows)
       * @param sA_skrb  - [OUTPUT] node-shared (ns, nkpts_ibz, rows.nrows, nbnd), fully written
       */
      template<nda::MemoryArray Array_primary_t, nda::MemoryArray Array_A_t, THC_ERI thc_t>
      static void lift_left_factor_node(const Array_primary_t& O_Iab,
                                        thc_t& thc,
                                        nda::ArrayOfRank<1> auto const& kp_map,
                                        nda::ArrayOfRank<1> auto const& kp_trev,
                                        node_rows_t const& rows,
                                        math::shm::shared_array<Array_A_t>& sA_skrb) {
        static_assert(nda::get_rank<Array_primary_t> == 4 and nda::get_rank<Array_A_t> == 4,
                      "thc_solver_comm::lift_left_factor_node: rank 4 only");
        decltype(nda::range::all) all;
        auto A = sA_skrb.local();
        long ns = A.shape(0), nkpts = A.shape(1), nR = A.shape(2);
        utils::check(nR == rows.nrows and A.shape(3) == O_Iab.shape(2) and O_Iab.shape(0) == ns,
                     "thc_solver_comm::lift_left_factor_node: buffer shape does not match the rows or O_Iab");
        // 1. This rank's share of the flattened (s, k, node row) index
        auto [f0, f1] = itertools::chunk_range(0, ns * nkpts * nR, sA_skrb.node_comm()->size(), sA_skrb.node_comm()->rank());
        for (long f = f0; f < f1;) {
          long sk = f / nR, r0 = f % nR, r1 = std::min(nR, r0 + (f1 - f));
          long s = sk / nkpts, k = sk % nkpts;
          auto X_Pa = thc.X(s, 0, k);
          // 2. A(r0:r1) = X(rows) O, one gemm per segment of rows that the piece covers
          long seg_first = 0;
          for (auto const& [p0, n] : rows.segments) {
            long a = std::max(r0, seg_first), b = std::min(r1, seg_first + n);
            if (a < b) {
              nda::range X_rows(p0 + a - seg_first, p0 + b - seg_first);
              auto A_rows = A(s, k, nda::range(a, b), all);
              if (kp_trev(k))
                math::detail::gemm_guarded(X_Pa(X_rows, all), nda::transpose(O_Iab(s, kp_map(k), all, all)), A_rows);
              else
                math::detail::gemm_guarded(X_Pa(X_rows, all), O_Iab(s, kp_map(k), all, all), A_rows);
            }
            seg_first += n;
          }
          f += r1 - r0;
        }
      }

      /**
       * Node-shared lift of G(tau) on the selected block pairs: owns the node rows, the two node-shared buffers of
       * lift_left_factor_node and the synchronization between lifts. Used by the unordered-pair-orbit Pi (setup_G_R) and by the Sigma lift
       * without the G_R_reps cache, one object per evaluation; every rank of node_comm must construct it and call lift() the same number of times.
       * One lift = (1) stage 1 into buffer b = count % 2, (2) node_sync, (3) stage 2 reading buffer b. Two buffers need one node_sync per lift:
       * a rank that has passed the node_sync of lift j has seen every rank finish its stage 2 of lift j-1, so the stage 1 of lift j+1,
       * which overwrites the buffer of lift j-1, cannot disturb a reader.
       */
      class node_lift_t {
      public:
        /// node_comm outlives this object. The buffers hold (ns, nkpts_ibz, rows of the node, nbnd) and are not zeroed.
        node_lift_t(mpi3::shared_communicator& node_comm, long P_origin, long NP_loc, long ns, long nkpts_ibz, long nbnd)
          : _rows(make_node_rows(node_comm, P_origin, NP_loc)),
            _A_row0(NP_loc > 0 ? _rows.row_of(P_origin) : 0) {
          _sA.reserve(2);
          for (int i = 0; i < 2; ++i)
            _sA.emplace_back(std::addressof(node_comm), std::array<long, 4>{ns, nkpts_ibz, _rows.nrows, nbnd}, false);
          _bytes = 2.0 * ns * nkpts_ibz * _rows.nrows * nbnd * sizeof(ComplexType);
        }
        /// Bytes of the two node-shared buffers (one copy per node).
        double bytes() const { return _bytes; }

        /// Same result as the dense primary_to_aux on the entries named by row_groups. timer receives start/stop of
        /// stage 1 (name_stage1) and of the node_sync (name_sync); the lift as a whole is timed by the caller.
        template<nda::MemoryArray Array_primary_t, nda::MemoryArray Array_aux_t, THC_ERI thc_t, typename communicator_t, typename row_groups_t, typename timer_t>
        void lift(const Array_primary_t& O_Iab,
                  memory::darray_t<Array_aux_t, communicator_t>& O_IPQ,
                  thc_t& thc,
                  nda::ArrayOfRank<1> auto const& kp_map,
                  nda::ArrayOfRank<1> auto const& kp_trev,
                  row_groups_t const& row_groups,
                  timer_t& timer, char const* name_stage1, char const* name_sync) {
          auto& sA = _sA[_count++ % 2];
          timer.start(name_stage1);
          lift_left_factor_node(O_Iab, thc, kp_map, kp_trev, _rows, sA);
          timer.stop(name_stage1);
          timer.start(name_sync);
          sA.node_sync();
          timer.stop(name_sync);
          primary_to_aux_row_groups(O_IPQ, thc, row_groups, sA.local(), _A_row0);
        }
      private:
        node_rows_t _rows;
        long _A_row0 = 0;   // row of the node buffers that holds the first local P row
        std::vector<math::shm::shared_array<nda::array<ComplexType, 4>>> _sA;
        long _count = 0;    // number of lifts so far
        double _bytes = 0.0;
      };

      /**
       * k-points projected by two_stage_a2p_t, in the order of the output: for list entry j, the k index of the Sigma_PQ tile (k_aux), of the X on
       * the left (k_left, the conjugated one) and on the right (k_right); the window holds the list entries in order (nk_out slots).
       * The ground state projects the nk k-points of the IBZ (identity); the linear response projects its field representatives (or the whole BZ)
       * with X(k+q) on the left and X(k) on the right.
       */
      struct a2p_k_list_t {
        std::vector<long> k_aux, k_left, k_right;
        long nk_out = 0;           // extent of the k axis of the window
        static a2p_k_list_t identity(long nk) {
          a2p_k_list_t l;
          l.k_aux.resize(nk);
          std::iota(l.k_aux.begin(), l.k_aux.end(), 0L);
          l.k_left = l.k_aux;
          l.k_right = l.k_aux;
          l.nk_out = nk;
          return l;
        }
      };

      /**
       * Sigma_uv -> Sigma_ij of the (P,Q) tile, with the k-points of a P row split between its ranks. Used by eval_Sigma_all_perm (ground state: unordered
       * pair orbits; one object per evaluation), by lr_gw (pair mask; one object per run) and by lr_hf (field lift: the whole tile, one object per phase). Every rank of t_intra_comm must construct it and call
       * project() the same number of times. One projection of the local tile at one tau and one spin loop, for each batch of k-points of the list:
       *   (a) Y(P,b;k) = sum_{runs} Sigma_PQ(k) X_right(Q run,b;k) of the rows of every row group
       *   (b) Y summed over the ranks of the P row (Q blocks), each rank keeping its chunk [k0, k0 + nk_loc) of the batch: with the row inside one
       *       node, Y lives in a node window (one segment per rank, kept as long as the object) and each rank adds the chunk of the other
       *       segments into its own; else MPI_Reduce_scatter
       *   (c) C(a,b;k) = X_left(P,a;k)^H Y(P,b;k) at the k-points of this rank only
       *   (d) C summed over the node ranks of the Q column (P blocks) and added to the node-shared Sigma_ij (reduce_scatter_add)
       * The rank in the P row communicator (key: column index) is the index of the Q block of this rank, so the k chunk it receives in (b) is the one it
       * projects in (c). The caller completes the projection from C of the selected block pairs (ground state: C + C^H after the tau loop;
       * linear response: _recover_pair_masked_sigma).
       * The batches bound Y at Y_budget elements (Y_budget = 0: one batch with the whole list): Y holds NP_loc rows per k against nb of the result.
       */
      class two_stage_a2p_t {
      public:
        /// t_intra_comm outlives this object; its rank is iP * np_Q + iQ on the (P,Q) grid of the tile
        /// [P_origin, P_origin + NP_loc) x [Q_origin, ...) of the Np x Np auxiliary matrix (the origins index X, the grid position the communicators).
        two_stage_a2p_t(mpi3::communicator& t_intra_comm, long np_Q, long P_origin, long Q_origin, long NP_loc, long ns, long nbnd,
                        a2p_k_list_t k_list, long Y_budget = 0)
          : _P_row_comm(t_intra_comm.split(t_intra_comm.rank() / np_Q, t_intra_comm.rank() % np_Q)),
            _Q_column_node_comm(t_intra_comm.split(t_intra_comm.rank() % np_Q, t_intra_comm.rank() / np_Q).split_shared()),
            _P_origin(P_origin), _Q_origin(Q_origin), _NP_loc(NP_loc), _ns(ns), _nbnd(nbnd), _k(std::move(k_list)) {
          utils::check(np_Q > 0 and t_intra_comm.size() % np_Q == 0, "thc_solver_comm::two_stage_a2p_t: {} ranks on a grid with np_Q = {}", t_intra_comm.size(), np_Q);
          utils::check(_k.k_left.size() == _k.k_aux.size() and _k.k_right.size() == _k.k_aux.size(),
                       "thc_solver_comm::two_stage_a2p_t: the k lists differ in length");
          // 1. batches of the list, equal in size, with Y of one batch within the budget; the same batches on every rank (the ranks of a Q column
          //    share the C reduce and may differ in NP_loc): the tile with the most rows sets their number
          long nk = long(_k.k_aux.size());
          long NP_loc_max = t_intra_comm.all_reduce_value(NP_loc, mpi3::max<>{});
          long nk_batch_max = (Y_budget > 0) ? std::max(1L, Y_budget / std::max(1L, ns * NP_loc_max * nbnd)) : std::max(nk, 1L);
          long n_batch = (nk + nk_batch_max - 1) / nk_batch_max;
          // 2. this rank's chunk of every batch and the counts of the Y reduce
          int np_row = _P_row_comm.size();
          for (long ib = 0; ib < n_batch; ++ib) {
            auto [b0, b1] = itertools::chunk_range(0, nk, n_batch, ib);
            batch_t b{b0, b1, 0, 0, std::vector<int>(np_row)};
            for (int p = 0; p < np_row; ++p) {
              auto [kb, ke] = itertools::chunk_range(0, b1 - b0, long(np_row), long(p));
              b.counts[p] = int((ke - kb) * ns * NP_loc * nbnd);
              if (p == _P_row_comm.rank()) { b.k0 = b0 + kb; b.nk_loc = ke - kb; }
            }
            _len_max = std::max(_len_max, b1 - b0);
            _nk_loc_max = std::max(_nk_loc_max, b.nk_loc);
            _batches.push_back(std::move(b));
          }
          // 3. true if the whole P row is on one node (the same on every rank of the row): Y is summed in shared memory
          auto row_node = _P_row_comm.split_shared();
          if (row_node.size() == _P_row_comm.size()) _P_row_node.emplace(std::move(row_node));
          // else Y is summed by MPI, whose counts are int
          utils::check(_P_row_node or _len_max * ns * NP_loc * nbnd <= long(std::numeric_limits<int>::max()),
                       "thc_solver_comm::two_stage_a2p_t: Y has {} elements, more than the 2^31-1 of an MPI count",
                       _len_max * ns * NP_loc * nbnd);
        }

        /// Free the work arrays Y (the node window too) and C; the next project allocates them again. Communicators and batches are kept.
        /// Collective on the P row where Y is in a node window.
        void release_buffers() {
          _Y_ksPb = nda::array<ComplexType, 4>();
          _Y_win.reset();
          _C_skab = nda::array<ComplexType, 4>();
        }

        /**
         * Adds C of the tile to the slab of sSigma_tskij at the tau index it_global, for the k-points of the list of this rank.
         * Collective on t_intra_comm. timer receives start/stop of the four steps under the names given (once per batch).
         * @param Sigma_aux_skPQ - [INPUT] (ns, nk_aux, NP_loc, NQ_loc) tile, valid on the selected block pairs
         * @param row_groups     - [INPUT] row groups of the tile: row0, nrow and the runs [r0, r1) of local columns of each
         *                         (pair_orbit_selection_t::row_groups, or pivot_pair_mask_t::a2p_groups)
         * @param sSigma_tskij   - [INPUT/OUTPUT] node-shared (nt, ns, nk_out, nbnd, nbnd), the slab it_global gets C added; or (ns, nk_out, nbnd, nbnd)
         *                         without the tau axis (the linear-response Fock matrix; it_global = 0)
         */
        template<nda::MemoryArray Array_4D_t, THC_ERI thc_t, typename row_groups_t, nda::MemoryArray Array_window_t, typename timer_t>
        void project(const Array_4D_t& Sigma_aux_skPQ, thc_t& thc, row_groups_t const& row_groups,
                     math::shm::shared_array<Array_window_t>& sSigma_tskij, long it_global, timer_t& timer,
                     char const* name_stageA, char const* name_Yreduce, char const* name_stageB, char const* name_Creduce,
                     char const* name_Cwait = nullptr) {
          decltype(nda::range::all) all;
          nda::range P_rng(_P_origin, _P_origin + _NP_loc);
          long nb2 = _nbnd * _nbnd;
          // 1. the tile and the window are those of the constructor
          utils::check(Sigma_aux_skPQ.shape(0) == _ns and Sigma_aux_skPQ.shape(2) == _NP_loc and
                       (_k.k_aux.empty() or Sigma_aux_skPQ.shape(1) > *std::max_element(_k.k_aux.begin(), _k.k_aux.end())),
                       "thc_solver_comm::two_stage_a2p_t::project: the tile ({}, {}, {}, {}) does not hold ns = {}, NP_loc = {} and its k-points",
                       Sigma_aux_skPQ.shape(0), Sigma_aux_skPQ.shape(1), Sigma_aux_skPQ.shape(2), Sigma_aux_skPQ.shape(3), _ns, _NP_loc);
          constexpr int R = nda::get_rank<Array_window_t>;
          static_assert(R == 4 or R == 5, "thc_solver_comm::two_stage_a2p_t::project: the window is (ns, nk, nb, nb) or (nt, ns, nk, nb, nb)");
          auto const& wshape = sSigma_tskij.shape();
          const long nt_window = (R == 5) ? wshape[0] : 1;
          utils::check(wshape[R - 4] == _ns and wshape[R - 3] == _k.nk_out and wshape[R - 2] == _nbnd and
                       wshape[R - 1] == _nbnd and it_global >= 0 and it_global < nt_window,
                       "thc_solver_comm::two_stage_a2p_t::project: the window ({}, {}, {}, {}) is not (>{}, {}, {}, {}) in its last four axes",
                       wshape[R - 4], wshape[R - 3], wshape[R - 2], wshape[R - 1], it_global, _ns, _k.nk_out, _nbnd);
          // work arrays: allocated here in the first call and after release_buffers
          const long Y_size = _len_max * _ns * _NP_loc * _nbnd;
          if (_P_row_node) {
            // Y in the node window of the P row, this rank's segment (collective on the row)
            if (!_Y_win) _Y_win.emplace(*_P_row_node, Y_size);
          } else if (_Y_ksPb.size() == 0) _Y_ksPb = nda::array<ComplexType, 4>(_len_max, _ns, _NP_loc, _nbnd);
          ComplexType* Y_data = _P_row_node ? _Y_win->base(_P_row_node->rank()) : _Y_ksPb.data();
          nda::array_view<ComplexType, 4> Y_ksPb({_len_max, _ns, _NP_loc, _nbnd}, Y_data);
          // rows of Y that no row group writes (a group without a selected column block): set to zero, the others are overwritten
          std::vector<char> row_written(_NP_loc, 0);
          for (auto const& g : row_groups)
            if (!g.runs.empty()) std::fill_n(row_written.begin() + g.row0, g.nrow, 1);
          if (_C_skab.size() == 0) _C_skab = nda::array<ComplexType, 4>(_ns, _nk_loc_max, _nbnd, _nbnd);
          for (auto const& batch : _batches) {
            long len = batch.b1 - batch.b0;
            timer.start(name_stageA);
            for (long ik = 0; ik < len; ++ik) {
              long j = batch.b0 + ik;
              for (long is = 0; is < _ns; ++is) {
                for (long p = 0; p < _NP_loc; ++p)
                  if (!row_written[p]) Y_ksPb(ik, is, p, all) = ComplexType(0.0);
                auto X_Pa = thc.X(is, 0, _k.k_right[j]);
                for (auto const& g : row_groups) {
                  bool first_run = true;
                  for (auto const& run : g.runs) {
                    math::detail::gemm_guarded(ComplexType(1.0), Sigma_aux_skPQ(is, _k.k_aux[j], nda::range(g.row0, g.row0 + g.nrow), nda::range(run[0], run[1])),
                                               X_Pa(nda::range(_Q_origin + run[0], _Q_origin + run[1]), all),
                                               ComplexType(first_run ? 0.0 : 1.0), Y_ksPb(ik, is, nda::range(g.row0, g.row0 + g.nrow), all));
                    first_run = false;
                  }
                }
              }
            }
            timer.stop(name_stageA);

            timer.start(name_Yreduce);
            long y0 = 0;   // row of Y_ksPb that holds the first k of this rank's chunk after the sum
            if (_P_row_node) {
              // Sum in shared memory: the chunk of this rank stays in place in its own segment
              y0 = batch.k0 - batch.b0;
              sum_row_segments(y0 * _ns * _NP_loc * _nbnd, batch.nk_loc * _ns * _NP_loc * _nbnd);
            } else {
              // In place: the k chunk of this rank lands at the start of Y_ksPb
              MPI_Reduce_scatter(MPI_IN_PLACE, Y_data, batch.counts.data(), MPI_CXX_DOUBLE_COMPLEX, MPI_SUM, _P_row_comm.get());
            }
            timer.stop(name_Yreduce);

            timer.start(name_stageB);
            for (long ik = 0; ik < batch.nk_loc; ++ik) {
              for (long is = 0; is < _ns; ++is) {
                auto X_Pa = thc.X(is, 0, _k.k_left[batch.k0 + ik]);
                math::detail::gemm_guarded(nda::dagger(X_Pa(P_rng, all)), Y_ksPb(y0 + ik, is, all, all), _C_skab(is, ik, all, all));
              }
            }
            timer.stop(name_stageB);

            if (name_Cwait) {   // true if the caller times the wait for the slower P rows apart from the reduction
              timer.start(name_Cwait);
              _Q_column_node_comm.barrier();
              timer.stop(name_Cwait);
            }
            timer.start(name_Creduce);
            for (long is = 0; is < _ns; ++is) {
              // Window slab of this (tau, spin); the list positions are contiguous in it
              long spin_offset = (it_global * _ns + is) * _k.nk_out * nb2;
              ComplexType* C = _C_skab.data() + is * _C_skab.shape(1) * nb2;
              math::shm::reduce_scatter_add(sSigma_tskij, _Q_column_node_comm, C, spin_offset + batch.k0 * nb2, batch.nk_loc * nb2, ComplexType(1.0));
            }
            timer.stop(name_Creduce);
          }
        }
      private:
        /// Adds the elements [offset, offset + n) of the other segments of the Y window into this rank's segment. Other ranks read this segment
        /// only outside that range, and the two barriers separate the writing of the segments from the sum and the sum from the next writing.
        /// Called by project for the k chunk of this rank; collective on the P row.
        void sum_row_segments(long offset, long n) {
          auto sync = [&]() { _Y_win->sync(); _P_row_node->barrier(); _Y_win->sync(); };
          sync();
          const long me = _P_row_node->rank(), nranks = _P_row_node->size();
          constexpr long block = 2048;   // 32 kB
          ComplexType* mine = n > 0 ? _Y_win->base(me) + offset : nullptr;
          std::vector<ComplexType const*> others;
          for (long q = 0; q < nranks and n > 0; ++q)
            if (q != me) others.push_back(_Y_win->base(q) + offset);
          for (long i0 = 0; i0 < n; i0 += block)
            for (auto const* src : others)
              for (long i = i0; i < std::min(n, i0 + block); ++i) mine[i] += src[i];
          sync();
        }

        /// list positions [b0, b1) of one batch, this rank's chunk [k0, k0 + nk_loc) of it, and the elements of the chunk of every rank of the P row in the Y reduce
        struct batch_t { long b0, b1, k0, nk_loc; std::vector<int> counts; };
        mpi3::communicator _P_row_comm;                  // ranks of t_intra_comm of one grid row: their Sigma_PQ X(Q) are summed
        mpi3::shared_communicator _Q_column_node_comm;   // node ranks of t_intra_comm of one grid column: their C_P are summed
        std::optional<mpi3::shared_communicator> _P_row_node;       // the P row as a node communicator; engaged if the row is on one node
        std::optional<mpi3::shared_window<ComplexType>> _Y_win;     // Y of every rank of the row (declared after _P_row_node)
        long _P_origin, _Q_origin, _NP_loc, _ns, _nbnd;
        long _len_max = 0, _nk_loc_max = 0;              // k rows of Y (longest batch) and of C (largest chunk of this rank)
        a2p_k_list_t _k;
        std::vector<batch_t> _batches;
        nda::array<ComplexType, 4> _Y_ksPb;              // (k of the batch, s, P_loc, b): sum_{runs} Sigma_PQ X(Q run,:) before / after the Q-row sum,
                                                         // only if the P row spans nodes (else _Y_win)
        nda::array<ComplexType, 4> _C_skab;              // (s, k of this rank's chunk, a, b): X(P)^H Y of this rank's k-points
      };

      /**
       * Stage 2 of the primary -> auxiliary lift on selected sub-blocks of the local (P, Q) tile only
       * [array type]: node-shared stage 1 -> distributed array, (ns, nkpts_ibz, rows, nbnd) -> (ns, nkpts_ibz, Np, Np)
       * Same result as the rank-4 primary_to_aux (ip = iq = 0) on the entries named by the row groups; the other entries of O_IPQ are
       * not written (undefined). Called by node_lift_t::lift for the unordered-pair-orbit Pi and Sigma, whose consumers read the selected
       * block pairs only. For each row group (the rows of one closed pivot block) A conj(X(Q run))^T is formed once per run of selected
       * columns, which costs nb (selected area) instead of nb NP NQ; A = X O is read from lift_left_factor_node.
       * row_groups_t is a template parameter to avoid including pivot_symmetry.hpp here (it is pair_orbit_selection_t::row_group_t).
       * @param O_IPQ      - [OUTPUT] (ns, nkpts_ibz, NP_loc, NQ_loc) tile of the auxiliary basis, written on the selected entries
       * @param row_groups - [INPUT] groups with .row0, .nrow (local rows) and .runs (local column ranges [c0, c1)),
       *                     pair_orbit_selection_t::row_groups
       * @param A_skrb     - [INPUT] A(s,k,r,b) = sum_a X(s,k)(rows(r),a) O(s,kp_map(k))(a,b) of lift_left_factor_node (rows of the node)
       * @param A_row0     - [INPUT] row of A_skrb that holds the first local P row (P_origin)
       */
      template<nda::MemoryArray Array_aux_t, THC_ERI thc_t, typename communicator_t, typename row_groups_t>
      static void primary_to_aux_row_groups(memory::darray_t<Array_aux_t, communicator_t> &O_IPQ,
                                            thc_t &thc,
                                            row_groups_t const& row_groups,
                                            nda::array_view<const ComplexType, 4> A_skrb,
                                            long A_row0) {
        static_assert(nda::get_rank<Array_aux_t> == 4, "thc_solver_comm::primary_to_aux_row_groups: rank 4 only");
        decltype(nda::range::all) all;
        long Q_offset = O_IPQ.origin()[3];
        utils::check(O_IPQ.global_shape()[1] == O_IPQ.local_shape()[1],
                     "primary_to_aux_row_groups: Does not support mpi distributed along k-axis.");
        auto O_skPQ = O_IPQ.local();
        long ns = A_skrb.shape(0);
        long nkpts = O_skPQ.shape(1);
        utils::check(A_skrb.shape(0) == O_skPQ.shape(0) and A_skrb.shape(1) == nkpts,
                     "primary_to_aux_row_groups: A_skrb shape ({}, {}, {}, {}) does not match (ns, nkpts) = ({}, {}) of O_IPQ",
                     A_skrb.shape(0), A_skrb.shape(1), A_skrb.shape(2), A_skrb.shape(3), O_skPQ.shape(0), nkpts);
        for (auto const& g : row_groups)
          utils::check(A_row0 + g.row0 + g.nrow <= A_skrb.shape(2),
                       "primary_to_aux_row_groups: rows [{}, {}) of A_skrb exceed its {} rows", A_row0 + g.row0, A_row0 + g.row0 + g.nrow, A_skrb.shape(2));

        for (long s = 0; s < ns; ++s) {
          for (long k = 0; k < nkpts; ++k) {
            auto X_Pa = thc.X(s, 0, k);
            for (auto const& g : row_groups) {
              // 1. A = X(P rows, :) O of the node, from the node-shared buffer
              auto A = A_skrb(s, k, nda::range(A_row0 + g.row0, A_row0 + g.row0 + g.nrow), all);
              // 2. O_PQ(P rows, run) = A conj(X(Q run, :))^T for each run of selected columns
              for (auto const& run : g.runs)
                math::detail::gemm_guarded(A, nda::dagger(X_Pa(nda::range(Q_offset + run[0], Q_offset + run[1]), all)),
                                           O_skPQ(s, k, nda::range(g.row0, g.row0 + g.nrow), nda::range(run[0], run[1])));
            }
          }
        }
      }

    private:
      /**
       * Internal implementation of transformation from a primary basis to a THC auxiliary basis:
       *         O_tskPQ += scl * X_skPa * O_tskab * conj(X_skQb), where the t dimension is optional.
       * This function does not take care of MPI reduction, and therefore should never be used externally.
       * Users should provide proper reduction instructions after calling this function.
       *
       * This function assumes
       *   - O_tskab contains k-points only in the IBZ
       *
       * @param ip        - [INPUT] polarization index.
       * @param iq        - [INPUT] polarization index.
       * @param scl       - [INPUT] Multiplicative scalar. 
       * @param O_tskab   - [INPUT] input tensor in the primary basis
       * @param O_tskPQ   - [OUTPUT] output tensor in the THC auxiliary basis
       * @param thc       - [INPUT] THC-ERI instance
       * @param kp_map    - [INPUT] mapping of k-point indices to their symmetry-related ones inside IBZ
       * @param kp_trev   - [INPUT] whether time-reversal symmetry is needed in combination with space group symmetry
       * @param nbatch    - [INPUT] batch number for auxiliary indices
       * @param rank      - [INPUT] local processor rank
       * @param comm_size - [INPUT] size of the mpi communicator
       * @param P_offset  - [INPUT] local offset for P index
       * @param Q_offset  - [INPUT] local offset for Q index
       * @param k_out_row - [INPUT] row of O_tskPQ's k axis that receives k-point k, for the first
       *                    k_out_row.size() k-points only (empty: all k, row k)
       */
      template<nda::Array Array_primary_t, nda::Array Array_aux_t, THC_ERI thc_t>
      static void _primary_to_aux_impl(int ip, int iq,
                                       const Array_primary_t& O_tskab,
                                       Array_aux_t& O_tskPQ,
                                       thc_t &thc,
                                       nda::ArrayOfRank<1> auto const& kp_map,
                                       nda::ArrayOfRank<1> auto const& kp_trev,
                                       long nbatch,
                                       int rank, int comm_size,
                                       long P_offset = 0, long Q_offset = 0,
                                       std::span<const long> k_out_row = {}) {
        static_assert(nda::get_rank<Array_primary_t> == nda::get_rank<Array_aux_t>,
                      "thc_solver_comm::primary_to_aux_impl: Rank mismatch");
        static_assert(nda::get_rank<Array_primary_t> >= 4, "thc_solver_comm::primary_to_aux_impl: Rank < 4");

        decltype(nda::range::all) all;
        constexpr int N = nda::get_rank<Array_primary_t>;
        size_t ns         = O_tskab.shape(N-4);
        size_t nkpts_ibz  = O_tskab.shape(N-3);
        size_t nbnd       = O_tskab.shape(N-2);
        size_t nk_out     = O_tskPQ.shape(N-3);
        size_t nkpts      = k_out_row.empty() ? nk_out : k_out_row.size();   // k-points lifted
        size_t NP_loc     = O_tskPQ.shape(N-2);
        size_t NQ_loc     = O_tskPQ.shape(N-1);
        utils::check(NP_loc+P_offset <= thc.Np(), "thc_solver_comm::primary_to_aux_impl: NP_loc+P_offset > thc.Np()");
        utils::check(NQ_loc+Q_offset <= thc.Np(), "thc_solver_comm::primary_to_aux_impl: NQ_loc+Q_offset > thc.Np()");
        utils::check(nkpts <= nk_out, "thc_solver_comm::primary_to_aux_impl: k_out_row.size() > number of output k rows");

        // dim_i = (t, s) or (s)
        size_t dim_i = std::accumulate(O_tskPQ.shape().begin(), O_tskPQ.shape().end()-3, (size_t)1, std::multiplies<>{});
        utils::check(dim_i == std::accumulate(O_tskab.shape().begin(), O_tskab.shape().end()-3, (size_t)1, std::multiplies<>{}),
                     "thc_solver_comm::primary_to_aux_impl: dim_i mismatched");

        auto O_ikPQ_4D = nda::reshape(O_tskPQ, shape_t<4>{dim_i, nk_out, NP_loc, NQ_loc});
        auto O_ikab_4D = nda::reshape(O_tskab, shape_t<4>{dim_i, nkpts_ibz, nbnd, nbnd});

        if (nbatch < 0) nbatch = utils::find_min_col(comm_size, dim_i*nkpts);
        utils::check(comm_size % nbatch == 0, "primary_to_aux_impl: comm_size % nbatch != 0");
        auto [origin, end] = itertools::chunk_range(0, NP_loc, nbatch, rank % nbatch);
        int batch_size = end - origin;
        int n_large_batch = NP_loc - nbatch * (NP_loc / nbatch);
        int offset = (rank % nbatch < n_large_batch)? 0 : 0 + n_large_batch;

        nda::array<ComplexType, 2> Ask_Pb(batch_size, nbnd);
        //nda::matrix<ComplexType> Xsk_bQ_conj(nbnd, NQ_loc);

        for (size_t ikP = rank; ikP < dim_i*nkpts*nbatch; ikP += comm_size) {
          // ikP = (i * nkpts + k) * nbatch + PP
          size_t i = ikP / (nkpts*nbatch);
          size_t s = i % ns; // i = it * ns + is
          size_t k = (ikP / nbatch) % nkpts;
          size_t PP = ikP % nbatch;
          nda::range X_P_rng(PP*batch_size + offset + P_offset, (PP+1)*batch_size + offset + P_offset);
          nda::range O_P_rng(PP*batch_size + offset, (PP+1)*batch_size + offset);
          nda::range O_Q_rng(Q_offset, Q_offset + NQ_loc);

          // Ask_Pb = Xsk_Pa * Osk_ab
          auto Xsk_Pa_l = thc.X(s, ip, k);
          auto Xsk_Pa_r = thc.X(s, iq, k);
          
          if(kp_trev(k)) {
            math::detail::gemm_guarded(Xsk_Pa_l(X_P_rng, all), nda::transpose(O_ikab_4D(i, kp_map(k), all, all)), Ask_Pb);
          } else {
            math::detail::gemm_guarded(Xsk_Pa_l(X_P_rng, all), O_ikab_4D(i, kp_map(k), all, all), Ask_Pb);
          }

          // Osk_PQ = Ask_Pb * conj(Xsk_Qb)
          //Xsk_bQ_conj = nda::conj(nda::transpose(Xsk_Pa(O_Q_rng, all)));
          const long k_out = k_out_row.empty() ? long(k) : k_out_row[k];
          math::detail::gemm_guarded(Ask_Pb, nda::dagger(Xsk_Pa_r(O_Q_rng, all)), O_ikPQ_4D(i, k_out, O_P_rng, all));
        }
      }

      /**
       * Internal implementation of transformation from a THC auxiliary basis to a primary basis:
       *         O_tskab += scl * conj(X_skPa) * O_tskPQ * X_skQb, where the t dimension is optional.
       * This function does not take care of MPI reduction, and therefore should never be used externally.
       * Users should provide proper reduction instructions after calling this function.
       */
      template<nda::Array Array_aux_t, nda::Array Array_primary_t, THC_ERI thc_t>
      static void _aux_to_primary_impl(int ip, int iq,
                                       ComplexType scl,
                                       const Array_aux_t &O_tskPQ,
                                       Array_primary_t &O_tskab,
                                       thc_t &thc,
                                       nda::ArrayOfRank<1> auto const& kp_map,
                                       long nbatch,
                                       int rank,
                                       int comm_size) {
        static_assert(nda::get_rank<Array_primary_t> == nda::get_rank<Array_aux_t>,
                      "thc_solver_comm::aux_to_primary_impl: Rank mismatch");
        static_assert(nda::get_rank<Array_primary_t> >= 4, "thc_solver_comm::aux_to_primary_impl: Rank < 4");

        decltype(nda::range::all) all;

        constexpr int N = nda::get_rank<Array_primary_t>;
        size_t nbnd = O_tskab.shape(N-2);
        size_t nkpts = O_tskab.shape(N-3);
        size_t ns = O_tskab.shape(N-4);
        size_t dim_i = std::accumulate(O_tskPQ.shape().begin(), O_tskPQ.shape().end()-2, (size_t)1, std::multiplies<>{});

        auto O_iPQ_3D = nda::reshape(O_tskPQ, shape_t<3>{dim_i, thc.Np(), thc.Np()});
        auto O_iab_3D = nda::reshape(O_tskab, shape_t<3>{dim_i, nbnd, nbnd});

        if (nbatch < 0) {
          nbatch = utils::find_min_col(comm_size, dim_i);
        }
        utils::check(comm_size % nbatch == 0, "aux_to_primary_impl: comm_size % nbatch != 0");
        long origin, end;
        std::tie(origin, end) = itertools::chunk_range(0, nbnd, nbatch, rank % nbatch);
        int batch_size = end - origin;
        int n_large_batch = nbnd - nbatch * (nbnd / nbatch);
        int offset = (rank % nbatch < n_large_batch)? 0 : n_large_batch;


        nda::array<ComplexType, 2> Ask_aQ(batch_size, thc.Np());
        //nda::matrix<ComplexType> Xsk_Pa_conj(thc.Np(), batch_size);

        for (size_t ia = rank; ia < dim_i*nbatch; ia += comm_size) {
          // ia = i * nbatch + aa
          size_t i  = ia / nbatch;
          size_t aa = ia % nbatch;
          // i = (it * ns + is) * nkpts + ik
          size_t s = (i / nkpts) % ns;
          size_t k = i % nkpts;

          nda::range a_range(aa * batch_size + offset, (aa + 1) * batch_size + offset);

          // Ask_aQ = conj(Xsk_Pa) * Osk_PQ
          auto Xsk_Pa_l = thc.X(s, ip, kp_map(k)); 
          auto Xsk_Pa_r = ( ip==iq ? Xsk_Pa_l : thc.X(s, iq, kp_map(k))); 
          //Xsk_Pa_conj = nda::conj(Xsk_Pa(all, a_range));
          math::detail::gemm_guarded(nda::dagger(Xsk_Pa_l(all, a_range)), O_iPQ_3D(i, all, all), Ask_aQ);

          // Osk_ab = Ask_aQ * Xsk_Qb
          math::detail::gemm_guarded(scl, Ask_aQ, Xsk_Pa_r, 
                          ComplexType(1.0), O_iab_3D(i, a_range, all));
        }
      }

      /**
       * Internal implementation of transformation from a THC auxiliary basis to a primary basis:
       *         O_tskab += scl * conj(X_skPa) * O_tskPQ * X_skQb, where the t dimension is optional.
       * This function does not take care of MPI reduction, and therefore should never be used externally.
       * Users should provide proper reduction instructions after calling this function.
       *
       * @param ip        - [INPUT] polarization index.
       * @param iq        - [INPUT] polarization index.
       * @param scl       - [INPUT] Multiplicative scalar. 
       * @param dim0_comm - [INPUT] communicator for dimension 0: (t,s,k) or (s,k)
       * @param O_tskPQ   - [INPUT] input tensor in the THC auxiliary basis
       * @param O_tskab   - [OUTPUT] output tensor in the primary basis
       * @param thc       - [INPUT] THC-ERI instance
       * @param kp_map    - [INPUT] mapping of k-point indices to their rotated ones based on a symmetry operation
       * @param P_offset  - [INPUT] local offset for P index
       * @param Q_offset  - [INPUT] local offset for Q index
       */
      template<nda::Array Array_aux_t, nda::Array Array_primary_t, THC_ERI thc_t, typename communicator_t>
      static void _aux_to_primary_impl(int ip, int iq,
                                       communicator_t &dim0_comm,
                                       ComplexType scl,
                                       const Array_aux_t &O_tskPQ,
                                       Array_primary_t &O_tskab,
                                       thc_t &thc,
                                       nda::ArrayOfRank<1> auto const& kp_map,
                                       long k_offset, long P_offset, long Q_offset) {
        static_assert(nda::get_rank<Array_primary_t> == nda::get_rank<Array_aux_t>,
                      "thc_solver_comm::aux_to_primary_impl: Rank mismatch");
        static_assert(nda::get_rank<Array_primary_t> >= 4, "thc_solver_comm::aux_to_primary_impl: Rank < 4");

        decltype(nda::range::all) all;

        constexpr int N = nda::get_rank<Array_primary_t>;

        size_t nbnd = O_tskab.shape(N-2);
        size_t ns_loc = O_tskPQ.shape(N-4);
        size_t nk_loc = O_tskPQ.shape(N-3);
        size_t NP_loc = O_tskPQ.shape(N-2);
        size_t NQ_loc = O_tskPQ.shape(N-1);
        nda::range P_rng(P_offset, P_offset+NP_loc);
        nda::range Q_rng(Q_offset, Q_offset+NQ_loc);
        utils::check(NP_loc+P_offset <= thc.Np(), "thc_solver_comm::aux_to_primary_impl: NP_loc+P_offset > thc.Np()");
        utils::check(NQ_loc+Q_offset <= thc.Np(), "thc_solver_comm::aux_to_primary_impl: NQ_loc+Q_offset > thc.Np()");

        size_t dim0 = std::accumulate(O_tskPQ.shape().begin(), O_tskPQ.shape().end()-2, (size_t)1, std::multiplies<>{});

        auto O_iPQ_3D = nda::reshape(O_tskPQ, shape_t<3>{dim0, NP_loc, NQ_loc});
        auto O_iab_3D = nda::reshape(O_tskab, shape_t<3>{dim0, nbnd, nbnd});

        nda::array<ComplexType, 2> Ask_aQ(nbnd, NQ_loc);
        //nda::matrix<ComplexType> Xsk_Pa_conj(NP_loc, nbnd);
        nda::array<ComplexType, 2> Oab_buffer(nbnd, nbnd);

        for (size_t i = 0; i < dim0; ++i) {
          // i = (it * ns_loc + is) * nk_loc + ik
          size_t s = (i / nk_loc) % ns_loc;
          size_t k = i % nk_loc + k_offset;

          // Ask_aQ = conj(Xsk_Pa) * Osk_PQ
          auto Xsk_Pa_l = thc.X(s, ip, kp_map(k)); 
          auto Xsk_Pa_r = ( ip==iq ? Xsk_Pa_l : thc.X(s, iq, kp_map(k))); 
          //Xsk_Pa_conj = nda::conj(Xsk_Pa(P_rng, all));
          math::detail::gemm_guarded(nda::dagger(Xsk_Pa_l(P_rng, all)), O_iPQ_3D(i, all, all), Ask_aQ);

          // Osk_ab = Ask_aQ * Xsk_Qb
          math::detail::gemm_guarded(Ask_aQ, Xsk_Pa_r(Q_rng, all), Oab_buffer);
          dim0_comm.reduce_in_place_n(Oab_buffer.data(), Oab_buffer.size(), std::plus<>{}, 0);
          if (dim0_comm.root()) {
            O_iab_3D(i, all, all) += scl*Oab_buffer;
          }
        } // i
      } // _aux_to_primary_impl

    }; // thc_solver_comm
  } // solvers
} // methods



#endif //COQUI_THC_SOLVER_COMMON_HPP
