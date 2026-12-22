#ifndef COQUI_NUMERICS_HADAMARD_SUM_HPP
#define COQUI_NUMERICS_HADAMARD_SUM_HPP

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdlib>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace math {

/**
 * One term of a Hadamard sum: x(i) * y'(i), with y' = y * y_scale when has_y_scale (a complex scalar), then
 * conj(y') when conj_y; the product (and the factor of the sum) is conjugated when conj_result.
 */
struct had_sum_term_t {
  const std::complex<double> *x;
  const std::complex<double> *y;
  bool conj_y = false;
  bool has_y_scale = false;
  std::complex<double> y_scale = 1.0;
  bool conj_result = false;
};

namespace detail {

#if defined(__x86_64__) || defined(_M_X64)
/**
 * S(i) = [S(i) +] (x*y)(i) * factor for one term, the four term flags as template parameters: y scaled by
 * (sc_re, sc_im) when HasScale, conjugated when ConjY, product conjugated when ConjResult, S assigned when Assign
 * (else accumulated). Called by had_sum_tile_avx2 once per term; the flags are template parameters so that the
 * element loop carries no per-element branch.
 */
template <bool HasScale, bool ConjY, bool ConjResult, bool Assign>
__attribute__((target("avx2")))
inline void had_term_avx2(double *S, const double *x_ptr, const double *y_ptr, long n, __m256d f_vec,
                          __m256d sc_re, __m256d sc_im) {
  const __m256d odd_sign = _mm256_set_pd(-0.0, 0.0, -0.0, 0.0);   // flips the sign of the imaginary parts
  for (long i = 0; i < 2*n; i += 4) {
    __m256d x = _mm256_loadu_pd(x_ptr + i);
    __m256d y = _mm256_loadu_pd(y_ptr + i);
    if constexpr (HasScale) {
      // y*sc = (yr*scr - yi*sci, yi*scr + yr*sci)
      __m256d y_swap = _mm256_permute_pd(y, 0x5);
      y = _mm256_addsub_pd(_mm256_mul_pd(y, sc_re), _mm256_mul_pd(y_swap, sc_im));
    }
    if constexpr (ConjY) y = _mm256_xor_pd(y, odd_sign);
    __m256d y_re = _mm256_movedup_pd(y);              // (yr, yr)
    __m256d y_im = _mm256_permute_pd(y, 0xF);         // (yi, yi)
    __m256d x_swap = _mm256_permute_pd(x, 0x5);       // (xi, xr)
    __m256d prod = _mm256_addsub_pd(_mm256_mul_pd(x, y_re), _mm256_mul_pd(x_swap, y_im));
    prod = _mm256_mul_pd(prod, f_vec);
    if constexpr (ConjResult) prod = _mm256_xor_pd(prod, odd_sign);
    if constexpr (Assign) _mm256_storeu_pd(S + i, prod);
    else _mm256_storeu_pd(S + i, _mm256_add_pd(_mm256_loadu_pd(S + i), prod));
  }
}

/**
 * S(i) = [S(i) +] sum_terms (x*y)(i) * factor for the n elements i of S, term elements i0+i, n even, terms
 * summed in order from 0. Called by had_sum_tile when the CPU has AVX2. No FMA is used, so every product is
 * the std::complex one (ac-bd, ad+bc with each real product rounded separately), then multiplied by factor.
 * Each term goes to the had_term_avx2 instance of its flags.
 */
__attribute__((target("avx2")))
inline void had_sum_tile_avx2(double *S, const had_sum_term_t *terms, long nterms, long i0, long n,
                              double factor, bool accumulate) {
  const __m256d f_vec = _mm256_set1_pd(factor);
  for (long iterm = 0; iterm < nterms; ++iterm) {
    const double *x_ptr = reinterpret_cast<const double*>(terms[iterm].x + i0);
    const double *y_ptr = reinterpret_cast<const double*>(terms[iterm].y + i0);
    const __m256d sc_re = _mm256_set1_pd(terms[iterm].y_scale.real());
    const __m256d sc_im = _mm256_set1_pd(terms[iterm].y_scale.imag());
    const bool assign = (iterm == 0 and not accumulate);   // the first term of a non-accumulating sum is stored
    // flags -> instance index (HasScale, ConjY, ConjResult, Assign) = bits (8, 4, 2, 1)
    const int flags = (terms[iterm].has_y_scale ? 8 : 0) | (terms[iterm].conj_y ? 4 : 0) |
                      (terms[iterm].conj_result ? 2 : 0) | (assign ? 1 : 0);
    switch (flags) {
#define COQUI_HAD_TERM_CASE(k)                                                                          \
      case k:                                                                                           \
        had_term_avx2<bool(k & 8), bool(k & 4), bool(k & 2), bool(k & 1)>(S, x_ptr, y_ptr, n, f_vec, sc_re, sc_im); \
        break;
      COQUI_HAD_TERM_CASE(0)  COQUI_HAD_TERM_CASE(1)  COQUI_HAD_TERM_CASE(2)  COQUI_HAD_TERM_CASE(3)
      COQUI_HAD_TERM_CASE(4)  COQUI_HAD_TERM_CASE(5)  COQUI_HAD_TERM_CASE(6)  COQUI_HAD_TERM_CASE(7)
      COQUI_HAD_TERM_CASE(8)  COQUI_HAD_TERM_CASE(9)  COQUI_HAD_TERM_CASE(10) COQUI_HAD_TERM_CASE(11)
      COQUI_HAD_TERM_CASE(12) COQUI_HAD_TERM_CASE(13) COQUI_HAD_TERM_CASE(14) COQUI_HAD_TERM_CASE(15)
#undef COQUI_HAD_TERM_CASE
    }
  }
}
#endif

/**
 * Same sum as had_sum_tile_avx2, written on the real and imaginary parts. Called by had_sum_tile for the
 * elements the AVX2 kernel did not do (all of them without AVX2, or the odd last one). Contraction into FMA is
 * off, so the bits do not depend on the CPU (STDC pragma: honoured by clang, not by gcc).
 */
inline void had_sum_tile_scalar(double *S, const had_sum_term_t *terms, long nterms, long i0, long n,
                                double factor, bool accumulate) {
#pragma STDC FP_CONTRACT OFF
  for (long iterm = 0; iterm < nterms; ++iterm) {
    const double *x = reinterpret_cast<const double*>(terms[iterm].x + i0);
    const double *y = reinterpret_cast<const double*>(terms[iterm].y + i0);
    const bool assign = (iterm == 0 and not accumulate);
    const double scr = terms[iterm].y_scale.real(), sci = terms[iterm].y_scale.imag();
    for (long i = 0; i < n; ++i) {
      double xr = x[2*i], xi = x[2*i+1], yr = y[2*i], yi = y[2*i+1];
      if (terms[iterm].has_y_scale) {
        double zr = yr*scr - yi*sci, zi = yi*scr + yr*sci;
        yr = zr; yi = zi;
      }
      if (terms[iterm].conj_y) yi = -yi;
      double re = xr*yr - xi*yi, im = xi*yr + xr*yi;
      re *= factor; im *= factor;
      if (terms[iterm].conj_result) im = -im;
      if (assign) { S[2*i] = re; S[2*i+1] = im; }
      else        { S[2*i] += re; S[2*i+1] += im; }
    }
  }
}

} // namespace detail

/**
 * S(i) = [S(i) +] sum_t (x_t(i0+i) * y_t(i0+i)) * factor for the n elements i of S (S points at the first
 * of them): one tile of had_sum. Called by had_sum for each tile, and by the K-space GW self-energy for its
 * (isym, s, k, tile) blocks. Dispatches the complex pairs to the AVX2 kernel when the CPU has it and the odd
 * last element to the scalar kernel, which compute the same bits.
 * @param terms      - [INPUT] the (x, y) pairs, summed in the order of the terms
 * @param i0         - [INPUT] offset of S's first element in the term arrays
 * @param accumulate - [INPUT] false: S = sum of the terms (zero for no term); true: S += the terms
 */
inline void had_sum_tile(std::complex<double> *S, const had_sum_term_t *terms, long nterms, long i0, long n,
                         double factor, bool accumulate) {
  double *S_d = reinterpret_cast<double*>(S);
  if (nterms == 0) {
    if (not accumulate) std::fill(S_d, S_d + 2*n, 0.0);
    return;
  }
  long n_done = 0;   // complex elements done by the AVX2 kernel
#if defined(__x86_64__) || defined(_M_X64)
  static const bool has_avx2 = __builtin_cpu_supports("avx2");   // evaluated once
  if (has_avx2) {
    n_done = n - n % 2;
    detail::had_sum_tile_avx2(S_d, terms, nterms, i0, n_done, factor, accumulate);
  }
#endif
  if (n_done < n)
    detail::had_sum_tile_scalar(S_d + 2*n_done, terms, nterms, i0 + n_done, n - n_done, factor, accumulate);
}

/**
 * S(i) = [S(i) +] sum_t (x_t(i) * y_t(i)) * factor for i in [0, n): the Hadamard sum of the (x, y) pairs in
 * `terms`, summed in the order of the terms, where each y may be scaled by a complex scalar and conjugated,
 * and each product conjugated. Called by the LR polarization and the LR-GW self-energy for the R-space
 * products of every tau. The elements are traversed in tiles that stay in the L1 cache while all terms are
 * applied, so S is written once, and the products are those of the std::complex operator* (x*y)*factor,
 * rounded alike on every CPU.
 * @param accumulate - [INPUT] false: S = sum of the terms; true: S += the terms
 */
inline void had_sum(std::complex<double> *S, const had_sum_term_t *terms, long nterms, long n, double factor,
                    bool accumulate = false) {
  constexpr long tile = 256;
  for (long i0 = 0; i0 < n; i0 += tile)
    had_sum_tile(S + i0, terms, nterms, i0, std::min(tile, n - i0), factor, accumulate);
}

} // namespace math

#endif
