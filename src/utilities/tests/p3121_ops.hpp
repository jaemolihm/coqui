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

#ifndef UTILITIES_TESTS_P3121_OPS_HPP
#define UTILITIES_TESTS_P3121_OPS_HPP

#include <array>
#include <vector>

#include "utilities/symmetry.hpp"

namespace utils::test {

// P3_121, 3a sites (x,0,1/3), (0,x,2/3), (-x,-x,0): r -> R r + t in crystal coordinates. The list holds ft = -t, as
// the QE and CoQui files do. ft_sign = -1 writes +t into ft instead (the negative control of the convention).
inline std::vector<utils::symm_op> p3121_ops(double ft_sign = 1.0) {
  struct op_t { std::array<int, 9> R; double t_z; };
  const std::array<op_t, 6> ops = {op_t{{1, 0, 0, 0, 1, 0, 0, 0, 1}, 0.0},
                                   op_t{{0, -1, 0, 1, -1, 0, 0, 0, 1}, 1.0 / 3.0},
                                   op_t{{-1, 1, 0, -1, 0, 0, 0, 0, 1}, 2.0 / 3.0},
                                   op_t{{0, 1, 0, 1, 0, 0, 0, 0, -1}, 0.0},
                                   op_t{{1, -1, 0, 0, -1, 0, 0, 0, -1}, 2.0 / 3.0},
                                   op_t{{-1, 0, 0, -1, 1, 0, 0, 0, -1}, 1.0 / 3.0}};
  std::vector<utils::symm_op> list;
  for (auto const& op : ops) {
    nda::stack_array<double, 3, 3> R;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) R(i, j) = op.R[3 * i + j];
    nda::stack_array<double, 3> ft;
    ft() = 0.0;
    ft(2) = -ft_sign * op.t_z;
    utils::append_symm_op(list, R, ft);
  }
  return list;
}

} // utils::test

#endif
