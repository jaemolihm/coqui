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


#include "scr_coulomb_fourier_t.h"
#include "utilities/proc_meminfo.hpp"

namespace methods {
namespace solvers {

  namespace {
  /**
   * Distributed array of global shape gshape on the grid pgrid with this rank's block given explicitly (origin,
   * local shape), and the block size make_distributed_array stores for (pgrid, gshape, bsize). Called by tau_to_w
   * (ω-side buffer on the input's block) and w_to_tau (output on t_block_out): a τ-side layout that is not the
   * chunk layout of its grid (the orbit-aligned one of pivot_permutation) passes through the τ↔ω FT unchanged.
   */
  template<nda::MemoryArrayOfRank<4> local_Array_t>
  auto make_array_on_block(mpi3::communicator *comm, std::array<long, 4> pgrid, std::array<long, 4> gshape,
                           std::array<long, 4> origin, std::array<long, 4> lshape, std::array<long, 4> bsize)
  -> memory::darray_t<local_Array_t, mpi3::communicator> {
    for (int n = 0; n < 4; ++n) bsize[n] = std::max(1L, std::min(std::max(1L, bsize[n]), gshape[n] / pgrid[n]));
    return memory::darray_t<local_Array_t, mpi3::communicator>(comm, pgrid, gshape, lshape, origin, bsize);
  }
  } // namespace

  template<nda::MemoryArrayOfRank<4> local_Array_t, typename communicator_t>
  auto scr_coulomb_fourier_t::tau_to_w(
      memory::darray_t<local_Array_t, communicator_t> &dPi_tqPQ_pos,
      std::array<long, 4> w_pgrid_out, std::array<long, 4> w_bsize_out,
      bool reset_input, bool check_leakage)
  -> memory::darray_t<local_Array_t, mpi3::communicator>
  {
    using math::nda::make_distributed_array;

    _Timer.start("IMAG_FT_TtoW");
    auto comm = dPi_tqPQ_pos.communicator();
    long npts = dPi_tqPQ_pos.global_shape()[1];
    long Np = dPi_tqPQ_pos.global_shape()[3];
    long nw_half = (_ft->nw_b()%2==0)? _ft->nw_b()/2 : _ft->nw_b()/2 + 1;
    std::array<long, 4> w_gshape = {nw_half, npts, Np, Np};
    std::array<long, 4> t_gshape = dPi_tqPQ_pos.global_shape();

    // Single-rank fast path: the whole array is already local, so axis 0 (τ)
    // needs no redistribution — FT in place, skipping all staging buffers.
    if (dPi_tqPQ_pos.communicator()->size() == 1) {
      if (check_leakage) {
        _ft->check_leakage(dPi_tqPQ_pos, imag_axes_ft::boson, "polarizability", true);
      }
      auto dPi_wqPQ = make_distributed_array<local_Array_t>(
          *comm, {1, 1, 1, 1}, w_gshape, dPi_tqPQ_pos.block_size());
      auto Pi_ti_loc = dPi_tqPQ_pos.local();
      auto Pi_wi_loc = dPi_wqPQ.local();
      _ft->tau_to_w_PHsym(Pi_ti_loc, Pi_wi_loc);
      if (reset_input) dPi_tqPQ_pos.reset();
      _Timer.stop("IMAG_FT_TtoW");
      return dPi_wqPQ;
    }
    // redistribute to cover (tau, w)-axes locally -> FT locally -> redistribute back
    // Buffer distributes over q AND PQ (tau/omega axis 0 stays undivided for FT).
    auto [b_pgrid, b_bsize] = ft_buffer_dist(comm->size(), t_gshape);

    // τ axis already rank-local in the input and the output not on the buffer
    // distribution: FT on the input's own distribution, then one redistribute into
    // the output, instead of one into the τ-side buffer and one out of the ω-side one.
    if (dPi_tqPQ_pos.grid()[0] == 1 and not (w_pgrid_out == b_pgrid && w_bsize_out == b_bsize)) {
      if (check_leakage) {
        _ft->check_leakage(dPi_tqPQ_pos, imag_axes_ft::boson, "polarizability", true);
      }
      auto in_pgrid = dPi_tqPQ_pos.grid();
      auto in_bsize = dPi_tqPQ_pos.block_size();
      // ω-side buffer on the input's (q, P, Q) block, ω axis whole (the input's τ axis is whole)
      auto buf_origin = dPi_tqPQ_pos.origin();
      auto buf_lshape = dPi_tqPQ_pos.local_shape();
      buf_origin[0] = 0;
      buf_lshape[0] = nw_half;
      auto buffer_wi = make_array_on_block<local_Array_t>(comm, in_pgrid, w_gshape, buf_origin, buf_lshape, in_bsize);
      {
        auto Pi_ti_loc = dPi_tqPQ_pos.local();
        auto buf_wi_loc = buffer_wi.local();
        _ft->tau_to_w_PHsym(Pi_ti_loc, buf_wi_loc);
      }
      if (reset_input) dPi_tqPQ_pos.reset();
      if (w_pgrid_out == in_pgrid && w_bsize_out == in_bsize) {
        _Timer.stop("IMAG_FT_TtoW");
        return buffer_wi;
      }
      auto dPi_wqPQ = make_distributed_array<local_Array_t>(*comm, w_pgrid_out, w_gshape, w_bsize_out);
      _Timer.start("FT_REDISTRIBUTE");
      math::nda::redistribute(buffer_wi, dPi_wqPQ);
      _Timer.stop("FT_REDISTRIBUTE");
      buffer_wi.reset();
      _Timer.stop("IMAG_FT_TtoW");
      return dPi_wqPQ;
    }

    // τ-side staging buffer: the input keeps τ distributed, the local FT needs it
    // rank-local. Released as soon as the FT has consumed it.
    auto buffer_ti = make_distributed_array<local_Array_t>(*comm, b_pgrid, t_gshape, b_bsize);

    _Timer.start("FT_REDISTRIBUTE");
    math::nda::redistribute(dPi_tqPQ_pos, buffer_ti);
    _Timer.stop("FT_REDISTRIBUTE");
    if (reset_input) dPi_tqPQ_pos.reset();
    if (check_leakage) {
      _ft->check_leakage(buffer_ti, imag_axes_ft::boson, "polarizability", true);
    }

    if (w_pgrid_out == b_pgrid && w_bsize_out == b_bsize) {
      // Output distribution == buffer distribution: FT straight into the
      // output, no ω-side staging buffer and no final redistribute.
      auto dPi_wqPQ = make_distributed_array<local_Array_t>(
          *comm, w_pgrid_out, w_gshape, w_bsize_out);
      auto buf_ti_loc = buffer_ti.local();
      auto Pi_wi_loc = dPi_wqPQ.local();
      _ft->tau_to_w_PHsym(buf_ti_loc, Pi_wi_loc);
      buffer_ti.reset();
      _Timer.stop("IMAG_FT_TtoW");
      return dPi_wqPQ;
    }

    // Output distribution differs from the buffer distribution: FT into the
    // ω-side staging buffer, then redistribute into the output. The output is
    // allocated only once the τ-side buffer is gone, so the τ and ω grids never
    // coexist three at a time.
    auto buffer_wi = make_distributed_array<local_Array_t>(*comm, b_pgrid, w_gshape, b_bsize);
    {
      auto buf_ti_loc = buffer_ti.local();
      auto buf_wi_loc = buffer_wi.local();
      _ft->tau_to_w_PHsym(buf_ti_loc, buf_wi_loc);
    }
    buffer_ti.reset();

    auto dPi_wqPQ = make_distributed_array<local_Array_t>(
        *comm, w_pgrid_out, w_gshape, w_bsize_out);

    _Timer.start("FT_REDISTRIBUTE");
    math::nda::redistribute(buffer_wi, dPi_wqPQ);
    _Timer.stop("FT_REDISTRIBUTE");
    buffer_wi.reset();

    _Timer.stop("IMAG_FT_TtoW");
    return dPi_wqPQ;
  }

  template<nda::MemoryArrayOfRank<4> local_Array_t, typename communicator_t>
  auto scr_coulomb_fourier_t::w_to_tau(
      memory::darray_t<local_Array_t, communicator_t> &dW_wqPQ_pos,
      std::array<long, 4> t_pgrid_out, std::array<long, 4> t_bsize_out,
      bool reset_input, bool check_leakage,
      std::optional<std::pair<std::array<long, 4>, std::array<long, 4>>> t_block_out)
  -> memory::darray_t<local_Array_t, mpi3::communicator>
  {
    using math::nda::make_distributed_array;

    _Timer.start("IMAG_FT_WtoT");
    auto comm = dW_wqPQ_pos.communicator();
    long npts = dW_wqPQ_pos.global_shape()[1];
    long Np = dW_wqPQ_pos.global_shape()[3];
    auto w_gshape = dW_wqPQ_pos.global_shape();
    size_t nt_half = (_ft->nt_b()%2==0)? _ft->nt_b() / 2 : _ft->nt_b() / 2 + 1;
    std::array<long, 4> t_gshape = {(long)nt_half, npts, Np, Np};

    // Single-rank fast path: the whole array is already local, so axis 0 (ω)
    // needs no redistribution — FT in place, skipping all staging buffers.
    if (dW_wqPQ_pos.communicator()->size() == 1) {
      auto dW_tqPQ = make_distributed_array<local_Array_t>(
          *comm, {1, 1, 1, 1}, t_gshape);
      auto W_wi_loc = dW_wqPQ_pos.local();
      auto W_ti_loc = dW_tqPQ.local();
      _ft->w_to_tau_PHsym(W_wi_loc, W_ti_loc);
      if (reset_input) dW_wqPQ_pos.reset();
      if (check_leakage) {
        _ft->check_leakage(dW_tqPQ, imag_axes_ft::boson, "screened interaction", true);
      }
      _Timer.stop("IMAG_FT_WtoT");
      return dW_tqPQ;
    }

    // redistribute to cover (tau, w)-axes locally -> FT locally -> redistribute back
    // Buffer distributes over q AND PQ (tau/omega axis 0 stays undivided for FT).
    auto [b_pgrid, b_bsize] = ft_buffer_dist(comm->size(), t_gshape);

    // τ-side output (or, with gshape = w_gshape, its ω-side twin) on t_pgrid_out: the chunk layout of
    // (t_pgrid_out, t_bsize_out), or the block t_block_out, whose τ/ω axis is whole when t_pgrid_out[0] == 1
    auto make_t_side = [&](std::array<long, 4> gshape) {
      if (not t_block_out.has_value())
        return make_distributed_array<local_Array_t>(*comm, t_pgrid_out, gshape, t_bsize_out);
      auto [origin, lshape] = t_block_out.value();
      if (t_pgrid_out[0] == 1) {
        origin[0] = 0;
        lshape[0] = gshape[0];
      }
      utils::check(origin[0] + lshape[0] <= gshape[0], "w_to_tau: t_block_out exceeds the τ/ω extent {}", gshape[0]);
      return make_array_on_block<local_Array_t>(comm, t_pgrid_out, gshape, origin, lshape, t_bsize_out);
    };

    // τ axis rank-local in the output and the input not on the buffer distribution:
    // one redistribute of the input onto the output's distribution, then FT straight
    // into the output, instead of one redistribute into the ω-side buffer and one out
    // of the τ-side one.
    if (t_pgrid_out[0] == 1 and not (dW_wqPQ_pos.grid() == b_pgrid && dW_wqPQ_pos.block_size() == b_bsize)) {
      auto buffer_wi = make_t_side(w_gshape);
      _Timer.start("FT_REDISTRIBUTE");
      math::nda::redistribute(dW_wqPQ_pos, buffer_wi);
      _Timer.stop("FT_REDISTRIBUTE");
      if (reset_input) dW_wqPQ_pos.reset();
      auto dW_tqPQ = make_t_side(t_gshape);
      {
        auto buf_wi_loc = buffer_wi.local();
        auto W_ti_loc = dW_tqPQ.local();
        _ft->w_to_tau_PHsym(buf_wi_loc, W_ti_loc);
      }
      buffer_wi.reset();
      if (check_leakage) {
        _ft->check_leakage(dW_tqPQ, imag_axes_ft::boson, "screened interaction", true);
      }
      _Timer.stop("IMAG_FT_WtoT");
      return dW_tqPQ;
    }

    // τ-side staging buffer: the FT needs τ rank-local, while t_pgrid_out keeps τ
    // distributed, so the result cannot be written straight into dW_tqPQ. Released
    // as soon as the FT output has been copied out, and allocated only once the FT
    // input is in place, so it is not resident across the input redistribute.
    memory::darray_t<local_Array_t, mpi3::communicator> buffer_ti;

    if (dW_wqPQ_pos.grid() == b_pgrid && dW_wqPQ_pos.block_size() == b_bsize) {
      // Input distribution == buffer distribution: FT straight from the input,
      // no ω-side staging buffer and no input redistribute.
      buffer_ti = make_distributed_array<local_Array_t>(*comm, b_pgrid, t_gshape, b_bsize);
      auto buf_wi_loc = dW_wqPQ_pos.local();
      auto buf_ti_loc = buffer_ti.local();
      _ft->w_to_tau_PHsym(buf_wi_loc, buf_ti_loc);
      if (reset_input) dW_wqPQ_pos.reset();
    } else {
      // Input distribution differs from the buffer distribution: redistribute
      // the input into the ω-side staging buffer, then FT.
      auto buffer_wi = make_distributed_array<local_Array_t>(*comm, b_pgrid, w_gshape, b_bsize);

      _Timer.start("FT_REDISTRIBUTE");
      math::nda::redistribute(dW_wqPQ_pos, buffer_wi);
      _Timer.stop("FT_REDISTRIBUTE");
      if (reset_input) dW_wqPQ_pos.reset();

      buffer_ti = make_distributed_array<local_Array_t>(*comm, b_pgrid, t_gshape, b_bsize);
      {
        auto buf_wi_loc = buffer_wi.local();
        auto buf_ti_loc = buffer_ti.local();
        _ft->w_to_tau_PHsym(buf_wi_loc, buf_ti_loc);
      }
      buffer_wi.reset();
    }

    if (check_leakage) {
      _ft->check_leakage(buffer_ti, imag_axes_ft::boson, "screened interaction", true);
    }

    auto dW_tqPQ = make_t_side(t_gshape);

    _Timer.start("FT_REDISTRIBUTE");
    math::nda::redistribute(buffer_ti, dW_tqPQ);
    _Timer.stop("FT_REDISTRIBUTE");
    buffer_ti.reset();

    _Timer.stop("IMAG_FT_WtoT");
    return dW_tqPQ;
  }

  // template instantiations
  using Arr4D = nda::array<ComplexType, 4>;

  template memory::darray_t<Arr4D, mpi3::communicator>
  scr_coulomb_fourier_t::tau_to_w(memory::darray_t<Arr4D, mpi3::communicator> &,
                 std::array<long, 4>, std::array<long, 4>, bool, bool);

  template memory::darray_t<Arr4D, mpi3::communicator>
  scr_coulomb_fourier_t::w_to_tau(memory::darray_t<Arr4D, mpi3::communicator> &,
                 std::array<long, 4>, std::array<long, 4>, bool, bool,
                 std::optional<std::pair<std::array<long, 4>, std::array<long, 4>>>);

}  // solvers
}  // methods
