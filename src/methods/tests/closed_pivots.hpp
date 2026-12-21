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

namespace methods {

/**
 * Pivots of the IBZ fit of an MF with symmetry, closed under the space group: the orbit of every pivot of the seed fit
 * (nIpts_seed points), listed orbit by orbit, written to pivot_file (pivot_permutation needs them) with the seed fit in pivot_seed.
 * Collective over mpi->comm. Used by the unit tests of the pivot-permutation paths (thc_hf_pivot_permutation_qe,
 * thc_gw_unordered_pair_orbits_qe) on qe_lih222_sym.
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
    auto symm_list = mf->symm_list();
    std::vector<std::vector<long>> img(symm_list.size());   // img[g][p] = grid index of S_g^-1 r_seed(p)
    for (size_t g = 0; g < symm_list.size(); ++g) {
      utils::symm_op Sinv{symm_list[g].Rinv, symm_list[g].R, symm_list[g].ft};
      nda::array<long, 1> r(seed);
      utils::transform_r(Sinv, nda::array<long, 1>::zeros({3}), mesh, r);
      img[g].assign(r.data(), r.data() + r.size());
    }
    std::vector<long> ordered;
    std::set<long> listed;
    std::vector<long> sorted_seed(seed.data(), seed.data() + seed.size());
    std::sort(sorted_seed.begin(), sorted_seed.end());
    for (long p : sorted_seed) {
      if (listed.count(p)) continue;
      // orbit of p: S_g^-1 p for every g, listed once
      std::set<long> orbit;
      long ip = std::find(seed.data(), seed.data() + seed.size(), p) - seed.data();
      for (size_t g = 0; g < symm_list.size(); ++g) orbit.insert(img[g][ip]);
      for (long q : orbit) { listed.insert(q); ordered.push_back(q); }
    }
    pivots_closed = nda::array<long, 1>(ordered.size());
    for (size_t i = 0; i < ordered.size(); ++i) pivots_closed(i) = ordered[i];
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
