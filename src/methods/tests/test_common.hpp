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


#ifndef METHODS_TESTS_TEST_COMMON_HPP
#define METHODS_TESTS_TEST_COMMON_HPP

#include "configuration.hpp"

#include <algorithm>
#include <set>
#include <vector>

#include "nda/nda.hpp"
#include "mean_field/MF.hpp"
#include "utilities/symmetry.hpp"
#include "numerics/shared_array/nda.hpp"

namespace methods {
  using utils::VALUE_EQUAL;
  using utils::ARRAY_EQUAL;

  namespace mpi3 = boost::mpi3;

  template<nda::Array Array_base_t>
  using sArray_t = math::shm::shared_array<Array_base_t>;
  template<int N>
  using shape_t = std::array<long,N>;

  /**
   * Pivot set closed under the space group of mf, listed orbit by orbit: the pivots of seed (FFT-grid indices on the
   * mesh) in increasing order, each followed by the images S_g^-1 r of its orbit that are not yet listed. Used by the
   * tests of the pivot-permutation paths, whose THC pivots must be closed.
   */
  inline nda::array<long,1> close_pivots_under_symmetry(mf::MF const& mf, nda::array<long,1> const& seed,
                                                        nda::array<long,1> const& mesh) {
    auto symm_list = mf.symm_list();
    std::vector<std::vector<long>> img(symm_list.size());   // img[g][p] = grid index of S_g^-1 r_seed(p)
    for (size_t g = 0; g < symm_list.size(); ++g) {
      utils::symm_op Sinv{symm_list[g].Rinv, symm_list[g].R, symm_list[g].ft};
      nda::array<long,1> r(seed);
      utils::transform_r(Sinv, nda::array<long,1>::zeros({3}), mesh, r);
      img[g].assign(r.data(), r.data() + r.size());
    }
    std::vector<long> ordered;
    std::set<long> listed;
    std::vector<long> sorted_seed(seed.data(), seed.data() + seed.size());
    std::sort(sorted_seed.begin(), sorted_seed.end());
    for (long p : sorted_seed) {
      if (listed.count(p)) continue;
      std::set<long> orbit;
      long ip = std::find(seed.data(), seed.data() + seed.size(), p) - seed.data();
      for (size_t g = 0; g < symm_list.size(); ++g) orbit.insert(img[g][ip]);
      for (long q : orbit) { listed.insert(q); ordered.push_back(q); }
    }
    nda::array<long,1> closed(ordered.size());
    for (size_t i = 0; i < ordered.size(); ++i) closed(i) = ordered[i];
    return closed;
  }
} // methods

#endif // METHODS_TESTS_TEST_COMMON_HPP
