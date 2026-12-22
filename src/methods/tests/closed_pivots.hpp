#ifndef METHODS_TESTS_CLOSED_PIVOTS_HPP
#define METHODS_TESTS_CLOSED_PIVOTS_HPP

#include <algorithm>
#include <set>
#include <string>
#include <vector>

#include "nda/nda.hpp"
#include "nda/h5.hpp"
#include "utilities/symmetry.hpp"
#include "methods/ERI/eri_utils.hpp"
#include "methods/tests/test_common.hpp"

namespace methods {

/**
 * Pivots of the IBZ fit of an MF with symmetry, closed under the space group: the orbit of every pivot of the seed fit
 * (nIpts_seed points), listed orbit by orbit, written to pivot_file (pivot_permutation needs them) with the seed fit in pivot_seed.
 * Collective over mpi->comm. Used by the unit tests of the pivot-permutation paths (thc_hf_pivot_permutation_qe,
 * thc_gw_pivot_permutation_qe) on qe_lih222_sym.
 */
template<typename mpi_t>
inline void write_closed_pivots(mpi_t& mpi, std::shared_ptr<mf::MF> const& mf, int nIpts_seed,
                                std::string const& pivot_file, std::string const& pivot_seed) {
  auto pt = methods::make_thc_reader_ptree(nIpts_seed, "", "incore", "", "bdft", 0.0, 0.4*mf->ecutrho());
  pt.put("save", pivot_seed);
  methods::make_thc_pivots(mf, pt);
  nda::array<long, 1> pivots_closed, mesh;
  {
    nda::array<long, 1> seed;
    h5::file file(pivot_seed, 'r');
    h5::group grp(file);
    nda::h5_read(grp, "interpolating_points", seed);
    nda::h5_read(grp, "fft_grid", mesh);
    pivots_closed = close_pivots_under_symmetry(*mf, seed, mesh);
    if (mpi->comm.root()) {
      h5::file out(pivot_file, 'w');
      h5::group og(out);
      h5::h5_write(og, "Np", (int)pivots_closed.size());
      nda::h5_write(og, "interpolating_points", pivots_closed, false);
      h5::h5_write(og, "ecut", 0.0);
      nda::h5_write(og, "fft_grid", mesh, false);
    }
    mpi->comm.barrier();
  }
}

} // namespace methods

#endif // METHODS_TESTS_CLOSED_PIVOTS_HPP
