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


#ifndef NUMERICS_SHARED_ARRAY_STRIPED_SHM_HPP
#define NUMERICS_SHARED_ARRAY_STRIPED_SHM_HPP

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <string>
#include <vector>

#include <mpi.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include "mpi3/communicator.hpp"
#include "mpi3/shared_communicator.hpp"
#include "utilities/check.hpp"

#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23   // Linux >= 5.14
#endif

namespace math {
  namespace shm {

    /**
     * Node-shared byte range backed by several /dev/shm files mapped back to back.
     *
     * Used by shared_array(..., striped=true) for very large arrays. tmpfs allocates the
     * pages of one file under that file's lock, so ranks that first-touch disjoint slices
     * of one MPI shared window (a single file) are serialized; with the range split over
     * one file per node rank the allocation proceeds in parallel (46 GiB, 96 ranks: 13.7 s
     * -> 0.8 s). An MPI window cannot be split this way, hence this class.
     *
     * Construction is collective on node_comm. The node root creates n = node_comm.size()
     * files with unique names (root pid + a per-process counter), each page-aligned (the
     * last one takes the remainder), and broadcasts the names; every rank reserves one
     * address range and maps all files into it with MAP_SHARED|MAP_FIXED. Once every rank has
     * mapped (or one has failed), the root unlinks every file, so the mappings are the only
     * references and nothing stays in /dev/shm if a rank dies or aborts later, also when
     * the pre-faulting below fails. If the root fails while creating the files it removes
     * the ones it created before it aborts. Then each rank populates the pages of its own
     * stripe (madvise MADV_POPULATE_WRITE, see the constructor), so the pages are allocated in
     * parallel before the first touch.
     *
     * Destruction is collective on a private duplicate of node_comm made at construction, like the
     * MPI_Win_free of the non-striped shared_array: a node barrier (no rank reads the range any more), then
     * each rank punches the pages of its own stripe (madvise MADV_REMOVE), then every rank unmaps. Without
     * the punch, the rank that drops the last mapping of a file frees all its pages alone (~9 GB/s: 163 GB
     * took 19 s, 333 GB 39 s while the other ranks waited); with it the node frees in parallel. The duplicate
     * keeps the barrier from pairing with a barrier of the caller, and node_comm need not outlive the object.
     * All node ranks must destroy (or move-assign over) their striped arrays in the same order. If MPI is
     * already finalized, the pages are left to the plain unmap.
     */
    class striped_shm_t {
    public:
      striped_shm_t(mpi3::shared_communicator& node_comm, size_t nbytes) {
        utils::check(nbytes > 0, "striped_shm_t: empty range");
        const size_t page = size_t(sysconf(_SC_PAGESIZE));
        const size_t nstripes_max = size_t(node_comm.size());
        size_t stripe = ((nbytes + nstripes_max - 1) / nstripes_max + page - 1) / page * page;
        size_t nstripes = (nbytes + stripe - 1) / stripe;  // < node size if the range is tiny
        _map_size = (nbytes + page - 1) / page * page;
        _stripe = stripe;
        MPI_Comm_dup(node_comm.get(), &_release_comm);

        // 1. Node root creates the files (names are unique per root pid and per construction); on a failure it removes
        //    the files already created, then aborts
        static std::atomic<long> counter{0};
        std::vector<char> names(nstripes * NAME_LEN, '\0');
        if (node_comm.root()) {
          size_t ncreated = 0;
          auto remove_created = [&]() {
            for (size_t i = 0; i < ncreated; ++i) ::unlink(names.data() + i * NAME_LEN);
          };
          // ftruncate of sparse files succeeds beyond the tmpfs capacity; a shortage would surface as SIGBUS at first touch
          struct statvfs vfs;
          utils::check(::statvfs("/dev/shm", &vfs) == 0, "striped_shm_t: statvfs(/dev/shm) failed: {}", std::strerror(errno));
          utils::check(size_t(vfs.f_bavail) * size_t(vfs.f_frsize) >= nbytes,
                       "striped_shm_t: /dev/shm has {} bytes available, {} needed",
                       size_t(vfs.f_bavail) * size_t(vfs.f_frsize), nbytes);
          long id = counter++;
          for (size_t i = 0; i < nstripes; ++i) {
            std::string path = "/dev/shm/coqui_stripe_" + std::to_string(long(getpid())) + "_" +
                               std::to_string(id) + "_" + std::to_string(i);
            utils::check(path.size() < NAME_LEN, "striped_shm_t: file name too long");
            std::memcpy(names.data() + i * NAME_LEN, path.c_str(), path.size() + 1);
            size_t len = std::min(stripe, nbytes - i * stripe);
            int fd = ::open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
            int err = errno;
            if (fd < 0) remove_created();
            utils::check(fd >= 0, "striped_shm_t: open({}) failed: {}", path, std::strerror(err));
            ++ncreated;
            const bool truncated = ::ftruncate(fd, off_t(len)) == 0;
            err = errno;
            ::close(fd);
            if (!truncated) remove_created();
            utils::check(truncated, "striped_shm_t: ftruncate({}, {}) failed: {}", path, len, std::strerror(err));
          }
        }
        node_comm.broadcast_n(names.data(), names.size(), 0);

        // 2. Every rank reserves one range and maps the files into it back to back; a failure is reported only after
        //    step 3, so that the root can still remove the files
        std::string map_error;
        void* base = ::mmap(nullptr, _map_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (base == MAP_FAILED) {
          map_error = "address range reservation of " + std::to_string(_map_size) + " bytes failed: " + std::strerror(errno);
        } else {
          _base = static_cast<char*>(base);
          for (size_t i = 0; i < nstripes and map_error.empty(); ++i) {
            const char* path = names.data() + i * NAME_LEN;
            size_t len = std::min(stripe, nbytes - i * stripe);
            len = (len + page - 1) / page * page;
            int fd = ::open(path, O_RDWR);
            if (fd < 0) { map_error = std::string("open(") + path + ") failed: " + std::strerror(errno); break; }
            void* r = ::mmap(_base + i * stripe, len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0);
            if (r != static_cast<void*>(_base + i * stripe))
              map_error = std::string("mmap(") + path + ") failed: " + std::strerror(errno);
            ::close(fd);
          }
        }

        // 3. All ranks hold their mappings (or one failed): the root drops the names; a failed rank aborts only now
        node_comm.barrier();
        if (node_comm.root()) {
          for (size_t i = 0; i < nstripes; ++i) ::unlink(names.data() + i * NAME_LEN);
        }
        node_comm.barrier();
        utils::check(map_error.empty(), "striped_shm_t: {}", map_error);

        // 4. Each rank allocates the pages of its own stripe (file r = rank r) now, in parallel, instead of one write
        //    fault per 4 KiB page at the first touch inside the compute loop. The pages are then allocated by the rank
        //    that frees them in the destructor. EINVAL (kernel < 5.14, no MADV_POPULATE_WRITE) leaves the pages
        //    unallocated: they are faulted at the first touch, as without this step, and read zero either way, so
        //    the result is unchanged. A full /dev/shm (ENOMEM; the same shortage is a SIGBUS at a first touch, reported
        //    here as EFAULT) aborts here with its cause; the names are already gone, so the pages are freed with the
        //    mappings.
        {
          const size_t begin = size_t(node_comm.rank()) * stripe;
          if (begin < _map_size) {
            const size_t len = std::min(stripe, _map_size - begin);
            if (::madvise(_base + begin, len, MADV_POPULATE_WRITE) != 0) {
              const int err = errno;
              utils::check(err != ENOMEM && err != EFAULT,
                           "striped_shm_t: populating the stripe {} ({} bytes) of /dev/shm failed: {} (/dev/shm full?)",
                           node_comm.rank(), len, std::strerror(err));
            }
          }
        }
      }

      striped_shm_t(striped_shm_t const&) = delete;
      striped_shm_t& operator=(striped_shm_t const&) = delete;

      ~striped_shm_t() {
        if (_base == nullptr) return;
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized) {
          // 1. No rank reads the range any more
          MPI_Barrier(_release_comm);
          // 2. Each rank frees the pages of its own stripe (the stripe of rank r is file r, so ranks never
          //    share a tmpfs inode lock); a failure only means the unmap below frees the pages serially
          int rank = 0;
          MPI_Comm_rank(_release_comm, &rank);
          size_t begin = size_t(rank) * _stripe;
          if (begin < _map_size) ::madvise(_base + begin, std::min(_stripe, _map_size - begin), MADV_REMOVE);
          MPI_Comm_free(&_release_comm);
        }
        // 3. Drop the mappings
        ::munmap(_base, _map_size);
      }

      void* data() const { return _base; }
      size_t stripe_bytes() const { return _stripe; }

    private:
      static constexpr size_t NAME_LEN = 128;
      char* _base = nullptr;
      size_t _map_size;
      size_t _stripe;   // bytes per file (page multiple); rank r owns [r*_stripe, (r+1)*_stripe)
      MPI_Comm _release_comm = MPI_COMM_NULL;  // duplicate of the node communicator, used only by the destructor
    };

  } // shm
} // math

#endif // NUMERICS_SHARED_ARRAY_STRIPED_SHM_HPP
