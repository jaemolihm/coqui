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


#ifndef NUMERICS_SHARED_ARRAY_NDA_HPP
#define NUMERICS_SHARED_ARRAY_NDA_HPP

#include <algorithm>
#include <atomic>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>
#include "configuration.hpp"
#include "mpi3/communicator.hpp"
#include "mpi3/shared_window.hpp"
#include "nda/nda.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "utilities/mpi_context.h"
#include "numerics/shared_array/striped_shm.hpp"

#include "utilities/check.hpp"

namespace math {
  namespace shm {

    namespace mpi3 = boost::mpi3;

    /**
     * Sum x[0,n) in place over the ranks of `inter`: Alltoallv of n/p pieces, each rank sums its piece over the ranks in
     * rank order, Allgatherv of the sums. Called by shared_array::all_reduce_parallel and reduce_representatives for the
     * node-to-node step.
     *
     * Every rank of `inter` must pass the same n. It moves 2(p-1)/p of the array per rank as MPI_Allreduce does, but in
     * one exchange each way instead of the recursive halving of Open MPI, which for 3 and 5 nodes first hands the whole
     * array of some nodes to another one. The sum is done by one rank per element and distributed, so all ranks hold the
     * same bits. For p = 1 nothing is done, for p = 2 it is a + b, as in MPI_Allreduce; for p >= 3 the order of the
     * additions is the rank order, which may differ from MPI_Allreduce in the last digit.
     * The array is cut into windows of `window` elements (a count below 2^31 bytes, and a scratch of one window).
     */
    template<typename T>
    void internode_sum_in_place(mpi3::communicator& inter, T* x, long n, long window = 1L << 21) {
      static_assert(std::is_trivially_copyable_v<T>, "internode_sum_in_place: T must be trivially copyable");
      const long p = inter.size(), me = inter.rank();
      if (p == 1 or n == 0) return;
      std::vector<T> scratch;
      std::vector<int> send_bytes(p), send_displ(p), recv_bytes(p), recv_displ(p);
      for (long w0 = 0; w0 < n; w0 += window) {
        const long len = std::min(window, n - w0);
        T* xw = x + w0;
        // 1. Piece j of this window is [lo_j, hi_j), the last pieces may be empty if len < p
        const long m = (len + p - 1) / p;
        auto piece = [&](long j) { return std::pair<long, long>{std::min(j * m, len), std::min((j + 1) * m, len)}; };
        auto [my_lo, my_hi] = piece(me);
        const long my_len = my_hi - my_lo;
        for (long j = 0; j < p; ++j) {
          auto [lo, hi] = piece(j);
          send_bytes[j] = int((hi - lo) * sizeof(T));
          send_displ[j] = int(lo * sizeof(T));
          recv_bytes[j] = int(my_len * sizeof(T));
          recv_displ[j] = int(j * my_len * sizeof(T));
        }
        // 2. Rank j gets piece j of every rank; own piece is summed in rank order, 3. then sent to all
        scratch.resize(p * my_len);
        utils::check(MPI_Alltoallv(xw, send_bytes.data(), send_displ.data(), MPI_BYTE, scratch.data(), recv_bytes.data(),
                                   recv_displ.data(), MPI_BYTE, inter.get()) == MPI_SUCCESS,
                     "internode_sum_in_place: MPI_Alltoallv failed");
        for (long e = 0; e < my_len; ++e) {
          T s = scratch[e];
          for (long j = 1; j < p; ++j) s += scratch[j * my_len + e];
          xw[my_lo + e] = s;
        }
        utils::check(MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_BYTE, xw, send_bytes.data(), send_displ.data(), MPI_BYTE,
                                    inter.get()) == MPI_SUCCESS,
                     "internode_sum_in_place: MPI_Allgatherv failed");
      }
    }

    // TODO
    //   - merge this with distributed array
    /**
     * A simple wrapper for nda arrays and MPI shared memory (from boost::mpi3)
     * still in design stage...
     */
    // nda::Array or nda::MemoryArray?
    template<::nda::MemoryArray Array_base_t>
    class shared_array {
    public:
      using Array_view_t = decltype(std::declval<std::decay_t < Array_base_t>>()());
      static constexpr int rank = ::nda::get_rank<Array_view_t>;
      using value_type = typename std::decay_t<Array_view_t>::value_type;

      static constexpr bool is_stride_order_Fortran() noexcept {
        return Array_view_t::layout_t::is_stride_order_Fortran();
      }
      static constexpr bool is_stride_order_C() noexcept {
        return Array_view_t::layout_t::is_stride_order_C();
      }

    private:
      using darray_t = math::nda::detail::darray<rank, mpi3::communicator>;
      static_assert ( Array_view_t::layout_t::is_stride_order_Fortran()
        or Array_view_t::layout_t::is_stride_order_C(), "Ordering mismatch.");
    public:
      shared_array(mpi3::shared_communicator* node_comm,
                   std::array<long, rank> shape, bool zero_init = true, bool striped = false) :
          _node_comm(node_comm),
          _size(std::accumulate(shape.cbegin(), shape.cend(), (mpi3::size_t)1, std::multiplies<>{})),
          _shape(shape),
          _striped(striped)
      {
        allocate();
        check_and_init(zero_init);
      }

      shared_array(mpi3::communicator *gcomm,
                   mpi3::communicator *internode_comm,
                   mpi3::shared_communicator *node_comm,
                   std::array<long, rank> shape, bool zero_init = true, bool striped = false):
          _gcomm(gcomm), _internode_comm(internode_comm), _node_comm(node_comm),
          _size(std::accumulate(shape.cbegin(), shape.cend(), (mpi3::size_t)1, std::multiplies<>{})),
          _shape(shape),
          _striped(striped)
      {
        allocate();
        check_and_init(zero_init);
      }

      shared_array(utils::mpi_context_t<mpi3::communicator,mpi3::shared_communicator> &ctxt,
                   std::array<long, rank> shape, bool zero_init = true, bool striped = false):
          _gcomm(std::addressof(ctxt.comm)),
          _internode_comm(std::addressof(ctxt.internode_comm)),
          _node_comm(std::addressof(ctxt.node_comm)),
          _size(std::accumulate(shape.cbegin(), shape.cend(), (mpi3::size_t)1, std::multiplies<>{})),
          _shape(shape),
          _striped(striped)
      {
        allocate();
        check_and_init(zero_init);
      }

      shared_array(const shared_array &other) :
          _gcomm(other.communicator()), 
          _internode_comm(other.internode_comm()), 
          _node_comm(other.node_comm()),
          _size(other.size()),
          _shape(other.shape()),
          _striped(other._striped)
      {
        allocate();
        check_and_init();
        node_sync();
        if (_node_comm->root()) 
          this->local() = other.local(); 
        node_sync(); 
      } 
      shared_array(shared_array &&other) = default;

      shared_array& operator=(const shared_array &other) {
        _gcomm = other.communicator();
        _internode_comm = other.internode_comm();
        _node_comm = other.node_comm();
        _size = other.size();
        _shape = other.shape();
        _reduce_nchunks = -1;
        _striped = other._striped;
        _win.reset();
        _striped_mem.reset();
        allocate();
        node_sync();
        if (_node_comm->root()) 
          this->local() = other.local(); 
        node_sync(); 
        return *this;
      }
      shared_array& operator=(shared_array &&other) = default;

      ~shared_array() = default; 

      /// Creates the node-shared storage: an MPI shared window, or striped /dev/shm files if
      /// striped (see striped_shm_t). _data points at its first element on every rank.
      void allocate() {
        if (_striped) {
          // Striped files: page allocation proceeds in parallel over the files
          _striped_mem = std::make_unique<striped_shm_t>(*_node_comm, size_t(_size) * sizeof(value_type));
          _data = static_cast<value_type*>(_striped_mem->data());
        } else {
          // One MPI shared window (a single file)
          _win = std::make_unique<mpi3::shared_window<value_type>>(*_node_comm, (_node_comm->root()) ? _size : 0);
          _data = static_cast<value_type*>(_win->base(0));
        }
      }

      void check_and_init(bool zero_init = true) {
        utils::check(_data != nullptr, "shm::shared_array: data == nullptr");
        if (_win) {
          utils::check(_win->size(0) == _size, "shm::shared_array: win.size(0) has incorrect dimension");
          if (_node_comm->size() > 1) {
            utils::check(_win->size(1) == 0, "shm::shared_array: win.size(!=0) has incorrect dimension");
          }
        }
        // initialize array to 0.0, unless the caller opts out (buffer fully written before read)
        if (zero_init)
          set_zero();
      }

      void set_zero() {
        node_sync();
        auto[origin_i, end_i] = itertools::chunk_range(0, _size, _node_comm->size(), _node_comm->rank());
        ::nda::range i_range(origin_i, end_i);
        auto _array = Array_view_t(_shape, _data);
        auto array_1D = ::nda::reshape(_array, std::array<long, 1>{_size});
        array_1D(i_range) = value_type(0.0);
        node_sync();
      }

      void all_reduce() {
        node_sync();
        if (_node_comm->root()) {
          // split all_reduce() to avoid mpi count overflow
          for (size_t shift=0; shift<_size; shift+=size_t(1e9)) {
            value_type *start = _data + shift;
            size_t count = (shift+size_t(1e9) < _size)? size_t(1e9) : _size-shift;
            _internode_comm->all_reduce_in_place_n(start, count, std::plus<>{});
          }
        }
        node_sync();
      }

      /**
       * Internode all_reduce with the buffer split across the ranks of a node.
       *
       * all_reduce() runs the whole reduction on the node root, so a single core moves
       * the entire array between nodes. Here each node-local rank reduces a disjoint
       * chunk over its own internode communicator: make_mpi_context splits by
       * node_comm.rank(), so every rank — not only the root — belongs to a communicator
       * that spans the nodes, and rank r cooperates with rank r of every other node.
       *
       * Equivalent to all_reduce(); only performance differs. Requires the internode
       * communicator to be comm.split(node_comm.rank(), ...), checked below.
       */
      void all_reduce_parallel() {
        utils::check(_internode_comm != nullptr and _gcomm != nullptr,
                     "shm::shared_array::all_reduce_parallel: array was built without a "
                     "global/internode communicator; use all_reduce().");
        // A communicator whose color exceeds some node's rank count does not span every
        // node, so its chunk would go unreduced. Chunk by the smallest node in the job.
        // Depends only on the communicators, so it is resolved once per array: every
        // rank takes this branch on the same call, which keeps the collective matched.
        if (_reduce_nchunks < 0) {
          _reduce_nchunks = _gcomm->all_reduce_value(long(_node_comm->size()), mpi3::min<>{});
          // The chunking is only a partition if _internode_comm was split by node rank
          // (make_mpi_context does). One built some other way can span fewer than all
          // nodes, which would silently leave its chunk unreduced. Checked in the same
          // one-time block so the steady state stays collective-free.
          long nnodes = _gcomm->all_reduce_value(long(_node_comm->root() ? 1 : 0), std::plus<>{});
          utils::check(_node_comm->rank() >= _reduce_nchunks or
                       long(_internode_comm->size()) == nnodes,
                       "shm::shared_array::all_reduce_parallel: internode_comm (size {}) does "
                       "not span all {} nodes; it must be built as "
                       "comm.split(node_comm.rank(), ...).", _internode_comm->size(), nnodes);
        }
        long nchunks = _reduce_nchunks;
        node_sync();
        if (_node_comm->rank() < nchunks) {
          auto [origin_i, end_i] =
              itertools::chunk_range(0, _size, nchunks, _node_comm->rank());
          internode_sum_in_place(*_internode_comm, _data + origin_i, end_i - origin_i);
        }
        node_sync();
      }

      void broadcast_to_nodes(int src_node) {
        node_sync();
        if (_node_comm->root()) {
          for (size_t shift=0; shift<_size; shift+=size_t(1e9)) {
            value_type *start = _data + shift;
            size_t count = (shift+size_t(1e9) < _size) ? size_t(1e9) : _size-shift;
            _internode_comm->broadcast_n(start, count, src_node);
          }
        }
        node_sync();
      }

      /// Makes this rank's writes to the window visible to the node and picks up
      /// everyone else's, so callers that wrote into it need no fence of their own.
      /// Both syncs are needed: a bare barrier orders the ranks but publishes nothing.
      void node_sync() {
        if (_win) {
          _win->sync();
          _node_comm->barrier();
          _win->sync();
        } else {
          // Striped mapping: the ranks share coherent memory, a fence on each side of the barrier orders the accesses
          std::atomic_thread_fence(std::memory_order_seq_cst);
          _node_comm->barrier();
          std::atomic_thread_fence(std::memory_order_seq_cst);
        }
      }

      mpi3::shared_communicator* node_comm() const { return _node_comm; }
      mpi3::communicator* communicator() const { return _gcomm; }
      mpi3::communicator* internode_comm() const { return _internode_comm; }
      /// true if the storage is striped /dev/shm files (no MPI window)
      bool is_striped() const { return _striped; }
      mpi3::shared_window<value_type>& win() {
        utils::check(_win != nullptr, "shm::shared_array::win: a striped array has no MPI window");
        return *_win;
      }

      auto const& shape() const { return _shape; }
      // for ::nda::get_rank() interface
      auto const& global_shape() const { return _shape; }
      auto size() const { return _size; }

      auto local() { return Array_view_t(_shape, _data); }
      auto local() const { return Array_view_t(_shape, _data); }

    protected:
      mpi3::communicator *_gcomm = nullptr;
      mpi3::communicator *_internode_comm = nullptr;
      mpi3::shared_communicator *_node_comm = nullptr;
      mpi3::size_t _size;
      std::array<long, rank> _shape;
      bool _striped = false;  // true: storage is _striped_mem (no MPI window)
      std::unique_ptr<mpi3::shared_window<value_type>> _win;
      std::unique_ptr<striped_shm_t> _striped_mem;
      value_type* _data = nullptr;  // first element of the node-shared storage
      // Chunk count used by all_reduce_parallel; < 0 until resolved. Follows the
      // communicators, so it must be invalidated whenever those are replaced.
      long _reduce_nchunks = -1;

    };

    template<::nda::MemoryArray Array_base_t>
    class distributed_shared_array : public shared_array<Array_base_t> {
    public:
      using Array_view_t = decltype(std::declval<std::decay_t < Array_base_t>>()());
      static constexpr int rank = ::nda::get_rank<Array_view_t>;
      using value_type = typename std::decay_t<Array_view_t>::value_type;

    private:
      using darray_t = math::nda::detail::darray<rank, mpi3::communicator>;

    public:
      /**
       * Constructor for distributed array among nodes
       */
      distributed_shared_array(mpi3::communicator *gcomm,
                               mpi3::communicator *internode_comm,
                               mpi3::shared_communicator *node_comm,
                               std::array<long, rank> grid,    // processor grid
                               std::array<long, rank> gshape,  // global shape
                               std::array<long, rank> lshape,  // local shape
                               std::array<long, rank> origin): // index origin of local array
          shared_array<Array_base_t>(gcomm, internode_comm, node_comm, lshape),
          _base(internode_comm, grid, gshape, origin, lshape) {
      }

      ~distributed_shared_array() = default;

      std::array<long, rank> const& global_shape() const { return _base.gextents; }
      std::array<long, rank> const& origin() const { return _base.lorigin; }
      std::array<long, rank> const& grid() const { return _base.grid; }

      auto const& local_shape() const { return this->_shape; }
      auto local_range(int dim) const {
        utils::check(dim >= 0 and dim < rank, "shared_array::range: Out or range d:{}", dim);
        return ::nda::range(_base.lorigin[dim], _base.lorigin[dim] + this->_shape[dim]);
      }

      void reset_loc_origin(int dim, long new_origin) {
        _base.lorigin[dim] = new_origin;
      }

      bool full_coverage() const { return _base.full_coverage_impl(this->_shape);}

    protected:
      darray_t _base;
    };

    /**
     * Shared memory array, one copy per node
     */
    template<::nda::MemoryArray Array_base_t>
    auto make_shared_array(mpi3::communicator &gcomm,
             mpi3::communicator &internode_comm,
             mpi3::shared_communicator &node_comm,
             std::array<long, ::nda::get_rank<std::decay_t<Array_base_t>>> shape) {
      using Array_t = shared_array<Array_base_t>;

      return Array_t(std::addressof(gcomm),
                     std::addressof(internode_comm),
                     std::addressof(node_comm),
                     shape);
    }

    /**
     * Shared memory array, one copy per node.
     *
     * striped = true backs the array with one /dev/shm file per node rank (striped_shm_t), so that the first touch of
     * a large array runs in parallel. A striped array has no MPI window: synchronise it with node_sync(), not
     * win().fence().
     */
    template<::nda::MemoryArray Array_base_t>
    auto make_shared_array(utils::mpi_context_t<mpi3::communicator,mpi3::shared_communicator> &ctxt,
             std::array<long, ::nda::get_rank<std::decay_t<Array_base_t>>> shape, bool striped = false) {
      using Array_t = shared_array<Array_base_t>;

      return Array_t(std::addressof(ctxt.comm),
                     std::addressof(ctxt.internode_comm),
                     std::addressof(ctxt.node_comm),
                     shape, true, striped);
    }    

    /**
     * Shared memory array, one copy per node.
     * This should only be used for read-only array, i.e. no all_reduce between nodes.
     */
    template<::nda::MemoryArray Array_base_t>
    auto make_shared_array(mpi3::shared_communicator &node_comm,
                           std::array<long, ::nda::get_rank<std::decay_t<Array_base_t>>> shape) {
      using Array_t = shared_array<Array_base_t>;
      return Array_t(std::addressof(node_comm), shape);
    }

    /**
     * Distributed array among nodes.
     * Local arrays are stored in shared memory on each node.
     */
    template<::nda::MemoryArray Array_base_t>
    auto make_distributed_shared_array(mpi3::communicator &gcomm,
             mpi3::communicator &internode_comm,
             mpi3::shared_communicator &node_comm,
             std::array<long, ::nda::get_rank<std::decay_t<Array_base_t>>> grid,
             std::array<long, ::nda::get_rank<std::decay_t<Array_base_t>>> gshape) {
      static constexpr int rank = ::nda::get_rank<Array_base_t>;
      using Array_t = distributed_shared_array<Array_base_t>;

      std::array<long, rank> origin, lshape;
      long np = std::accumulate(grid.cbegin(), grid.cend(), 1, std::multiplies<>{});
      utils::check(internode_comm.size() == np,
                   "distributed_shared_array: Number of nodes does not match grid: nodes:{}, grid:{}",
                   internode_comm.size(), np);
      for (int n = 0; n < rank; n++) {
        utils::check(gshape[n] >= grid[n],
                     "distributed_shared_array: Too many processors i:{}, shape:{}, grid:{}",
                     n, gshape[n], grid[n]);
      }
      long ip = long(internode_comm.rank());
      // row major over proc grid for all other cases
      for(int n = rank - 1; n >= 0; n--) {
        std::tie(origin[n], lshape[n]) =
            itertools::chunk_range(0, gshape[n],grid[n],ip%grid[n]);
        lshape[n] -= origin[n];
        ip /= grid[n];
      }
      return Array_t(std::addressof(gcomm),
                     std::addressof(internode_comm),
                     std::addressof(node_comm),
                     grid, gshape, lshape, origin);
    }

    /**
     * Sums the n-element per-rank buffer `partial` over `comm`; rank r of `comm` adds
     * scl · (its stripe r of the sum) into the window at flat offset
     * `offset + stripe_begin`. The write half of the pair whose other half is
     * shared_array::all_reduce_parallel().
     *
     * `comm` holds ranks of sA's node only: sA.node_comm() itself (overload below), or
     * a sub-communicator of it such as the node split of a pool communicator. Several
     * disjoint such communicators may write disjoint [offset, offset + n) ranges of the
     * same window between one set_zero() and the reduction.
     *
     * Collective on `comm`. No window sync and no internode reduction: the caller's
     * single all_reduce_parallel() publishes the writes and sums the per-node
     * partials. Repeated calls between one set_zero() and that reduction accumulate
     * into the same stripes.
     *
     * Stripes are element-granular, itertools::chunk_range over each chunk of `chunk`
     * elements. The chunking bounds the MPI accumulation temporaries and keeps every
     * count below 2^31. `partial` is clobbered.
     * If block_ids is nonempty, partial packs equal-sized blocks in increasing
     * destination order. Indices are relative to offset, measured in blocks.
     */
    template<::nda::MemoryArray Array_base_t>
    void reduce_scatter_add(shared_array<Array_base_t>& sA,
                            mpi3::shared_communicator& comm,
                            typename shared_array<Array_base_t>::value_type* partial,
                            long offset, long n,
                            typename shared_array<Array_base_t>::value_type scl,
                            long chunk = 1L << 22, std::span<const long> block_ids = {}) {
      using value_type = typename shared_array<Array_base_t>::value_type;
      static_assert(std::is_same_v<value_type, std::complex<double>> or
                    std::is_same_v<value_type, double>,
                    "reduce_scatter_add: value_type must be double or std::complex<double>");
      MPI_Datatype dtype = std::is_same_v<value_type, double> ? MPI_DOUBLE
                                                              : MPI_CXX_DOUBLE_COMPLEX;
      utils::check(offset >= 0 and n >= 0 and offset + n <= long(sA.size()),
                   "reduce_scatter_add: range [{}, {}) exceeds the window size {}",
                   offset, offset + n, sA.size());
      utils::check(chunk > 0 and chunk <= long(std::numeric_limits<int>::max()),
                   "reduce_scatter_add: chunk {} outside (0, 2^31)", chunk);
      utils::check(comm.size() <= sA.node_comm()->size(),
                   "reduce_scatter_add: communicator of size {} exceeds the window's node "
                   "communicator ({})", comm.size(), sA.node_comm()->size());

      long block_size = 0;
      if (!block_ids.empty()) {
        utils::check(n > 0 and n % long(block_ids.size()) == 0, "reduce_scatter_add: uneven packed blocks");
        block_size = n / long(block_ids.size());
        long capacity = (long(sA.size()) - offset) / block_size;
        long last = -1;
        for (long id : block_ids) {
          utils::check(last < id and id < capacity, "reduce_scatter_add: invalid block index {}", id);
          last = id;
        }
      }

      int np = comm.size();
      int r = comm.rank();
      std::vector<int> counts(np);
      value_type* win = sA.local().data();
      for (long c0 = 0; c0 < n; c0 += chunk) {
        long len = std::min(chunk, n - c0);
        for (int p = 0; p < np; ++p) {
          auto [b, e] = itertools::chunk_range(0, len, np, p);
          counts[p] = int(e - b);
        }
        // In place: the whole chunk is read from partial + c0, and this rank's stripe
        // of the sum lands at partial + c0, not at its offset within the chunk.
        MPI_Reduce_scatter(MPI_IN_PLACE, partial + c0, counts.data(), dtype, MPI_SUM,
                           comm.get());
        long i0 = itertools::chunk_range(0, len, np, r).first;
        const value_type* src = partial + c0;
        if (block_ids.empty()) {
          value_type* dst = win + offset + c0 + i0;
          for (long i = 0; i < counts[r]; ++i) dst[i] += scl * src[i];
        } else {
          // Both the MPI chunk and this rank's stripe may split a block.
          for (long i = 0; i < counts[r];) {
            long pos = c0 + i0 + i, in_block = pos % block_size;
            long len_here = std::min<long>(counts[r] - i, block_size - in_block);
            auto* dst = win + offset + block_ids[pos / block_size] * block_size + in_block;
            for (long j = 0; j < len_here; ++j) dst[j] += scl * src[i + j];
            i += len_here;
          }
        }
      }
    }

    /// reduce_scatter_add over the window's own node communicator.
    template<::nda::MemoryArray Array_base_t>
    void reduce_scatter_add(shared_array<Array_base_t>& sA,
                            typename shared_array<Array_base_t>::value_type* partial,
                            long offset, long n,
                            typename shared_array<Array_base_t>::value_type scl,
                            long chunk = 1L << 22) {
      reduce_scatter_add(sA, *sA.node_comm(), partial, offset, n, scl, chunk);
    }

  } // shm
} // math

#endif // NUMERICS_SHARED_ARRAY_NDA_HPP
