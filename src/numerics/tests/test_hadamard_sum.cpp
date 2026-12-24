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


#undef NDEBUG

#include <complex>
#include <random>
#include <vector>

#include "catch2/catch.hpp"

#include "numerics/hadamard_sum.hpp"

// std::complex products are written without FMA contraction, as in had_sum
#pragma STDC FP_CONTRACT OFF

namespace {
  using cplx = std::complex<double>;

  // Reference: S(i) = [S(i) +] sum_t conj_result?(x_t(i) * conj_y?(y_t(i) * sc?)) * factor, with the std::complex
  // operators, the terms summed in order from t = 0
  std::vector<cplx> had_sum_reference(std::vector<cplx> S, const std::vector<math::had_sum_term_t> &terms,
                                      long n, double factor, bool accumulate) {
    for (long i = 0; i < n; ++i) {
      cplx acc = accumulate ? S[i] : cplx(0.0, 0.0);
      for (auto const &t : terms) {
        cplx y = t.y[i];
        if (t.has_y_scale) y = y * t.y_scale;
        if (t.conj_y) y = std::conj(y);
        cplx p = (t.x[i] * y) * factor;
        if (t.conj_result) p = std::conj(p);
        acc += p;
      }
      S[i] = acc;
    }
    return S;
  }

  bool bitwise_equal(const std::vector<cplx> &A, const std::vector<cplx> &B) {
    for (size_t i = 0; i < A.size(); ++i)
      if (A[i].real() != B[i].real() or A[i].imag() != B[i].imag()) return false;
    return true;
  }
}

// math::had_sum (AVX2 tiles + scalar tail) and math::detail::had_sum_tile_scalar vs the std::complex reference
// loops, bitwise, for sizes that are odd, at, and across the 256-element tile, 0..3 terms, every term flag
// (conj_y, y_scale, conj_result), and accumulate on/off.
TEST_CASE("had_sum_vs_std_complex", "[numerics][hadamard_sum]") {
  std::mt19937 gen(7);
  std::normal_distribution<double> dist(0.0, 1.0);
  for (long n : {1L, 2L, 3L, 255L, 256L, 257L, 513L, 1000L}) {
    std::vector<cplx> x[3], y[3];
    for (int t = 0; t < 3; ++t) {
      x[t].resize(n); y[t].resize(n);
      for (long i = 0; i < n; ++i) { x[t][i] = {dist(gen), dist(gen)}; y[t][i] = {dist(gen), dist(gen)}; }
    }
    std::vector<cplx> S0(n);
    for (auto &v : S0) v = {dist(gen), dist(gen)};
    for (int nterms = 0; nterms <= 3; ++nterms) {
      for (int flags = 0; flags < 8; ++flags) {
        std::vector<math::had_sum_term_t> terms;
        for (int t = 0; t < nterms; ++t) {
          // each term takes the three flags from the bits of (flags + t), so the terms differ
          int f = (flags + t) % 8;
          terms.push_back({x[t].data(), y[t].data(), bool(f & 1), bool(f & 2), cplx(0.6, -1.3), bool(f & 4)});
        }
        for (bool accumulate : {false, true}) {
          auto ref = had_sum_reference(S0, terms, n, -0.25, accumulate);
          auto S = S0;
          math::had_sum(S.data(), terms.data(), nterms, n, -0.25, accumulate);
          CHECK(bitwise_equal(S, ref));
          auto S_scalar = S0;
          if (nterms == 0) {
            if (not accumulate) std::fill(S_scalar.begin(), S_scalar.end(), cplx(0.0, 0.0));
          } else {
            math::detail::had_sum_tile_scalar(reinterpret_cast<double*>(S_scalar.data()), terms.data(), nterms,
                                              0, n, -0.25, accumulate);
          }
          CHECK(bitwise_equal(S_scalar, ref));
        }
      }
    }
  }
}
