#ifndef COQUI_LR_W_LEG_HPP
#define COQUI_LR_W_LEG_HPP
#include <algorithm>
#include "methods/ERI/little_group_basis.hpp"
#include "utilities/Timer.hpp"

namespace methods::solvers {
namespace detail {

/**
 * dst(i, j) = sum_k C(i, k) src(k, j) for j < nj, the rows of one orbit block of the plan mapped by a dense s x s matrix, with
 * C(i, k) = M[i s + k] (trans = false) or M[k s + i] (trans = true), src(k, j) = src[sidx[k] srs + j scs] and
 * dst(i, j) = dst[didx[i] drs + j dcs]. Called by lr_w_leg::apply for the transforms U^H and U of the left and right leg.
 * Steps: s <= 4: accumulate in registers, each element read once and written once; s > 4: 1. gather src into a
 * contiguous s x nj buffer, 2. one zgemm, 3. scatter. `work` holds the 2 s nj elements of the buffers.
 */
template<bool trans>
inline void lr_block_map(ComplexType const* M, long s, long const* sidx, ComplexType const* src, long srs, long scs, long const* didx,
                         ComplexType* dst, long drs, long dcs, long nj, std::vector<ComplexType>& work) {
  auto coef = [&](long i, long k) { return trans ? M[k * s + i] : M[i * s + k]; };
  if (s <= 4) {
    ComplexType const* sp[4];
    ComplexType* dp[4];
    double cr[16], ci[16];
    for (long k = 0; k < s; ++k) sp[k] = src + sidx[k] * srs;
    for (long i = 0; i < s; ++i) {
      dp[i] = dst + didx[i] * drs;
      for (long k = 0; k < s; ++k) { cr[i * 4 + k] = coef(i, k).real(); ci[i * 4 + k] = coef(i, k).imag(); }
    }
    for (long i = 0; i < s; ++i)
      for (long j = 0; j < nj; ++j) {
        double re = 0.0, im = 0.0;
        for (long k = 0; k < s; ++k) {
          const double xr = sp[k][j * scs].real(), xi = sp[k][j * scs].imag();
          re += cr[i * 4 + k] * xr - ci[i * 4 + k] * xi;
          im += cr[i * 4 + k] * xi + ci[i * 4 + k] * xr;
        }
        dp[i][j * dcs] = ComplexType(re, im);
      }
    return;
  }
  work.resize(2 * s * nj);
  ComplexType* G = work.data();
  ComplexType* H = G + s * nj;
  // 1. G(k, :) = src row k
  for (long k = 0; k < s; ++k) {
    ComplexType const* sk = src + sidx[k] * srs;
    for (long j = 0; j < nj; ++j) G[k * nj + j] = sk[j * scs];
  }
  // 2. H = C G
  nda::array_view<ComplexType, 2> Mv({s, s}, const_cast<ComplexType*>(M)), Gv({s, nj}, G), Hv({s, nj}, H);
  if constexpr (trans) nda::blas::gemm(ComplexType(1), nda::transpose(Mv), Gv, ComplexType(0), Hv);
  else nda::blas::gemm(ComplexType(1), Mv, Gv, ComplexType(0), Hv);
  // 3. dst row i = H(i, :)
  for (long i = 0; i < s; ++i) {
    ComplexType* di = dst + didx[i] * drs;
    for (long j = 0; j < nj; ++j) di[j * dcs] = H[i * nj + j];
  }
}

} // namespace detail

/// W = sum_{irrep i, row r} F_ir B_i F_ir^H of the magnetic-little-group average of W. Project only equilibrium W.
/// All columns of the response (including inter-irrep transitions) remain present.
/// Block kinds (little_group_basis.hpp): lg_real blocks are exactly real (stored only in real_blocks, one dgemm per block
/// product), lg_pair_conj blocks are conj of their partner's, lg_complex blocks are complex.
struct lr_w_leg {
  little_group_basis_t const* basis = nullptr;
  std::vector<ComplexType> blocks;          // B_i of the irreps that are not lg_real, back to back in irrep order (block_offset)
  std::vector<double> real_blocks;          // B_i of the lg_real irreps (exactly real), back to back in irrep order (real_offset)
  std::vector<long> block_offset, real_offset;   // offset of irrep i in blocks / real_blocks (-1 if i is of the other kind)
  nda::array<ComplexType, 2> dense_W;
  /// Leg of an image W(Sq) (use_shared): the blocks are those of the parent matrix, stored in node-shared memory at these
  /// addresses in the layout of `blocks` and `real_blocks`, which stay empty
  ComplexType const* shared_blocks = nullptr;
  double const* shared_real = nullptr;
  bool transposed = false;  ///< true: every block of the leg is B_i^T (antiunitary image)

  bool has_real() const {
    return std::any_of(real_offset.begin(), real_offset.end(), [](long o) { return o >= 0; });
  }

  /// Offsets of the blocks of the irreps of b in `blocks` and `real_blocks`; returns the two sizes
  std::pair<long, long> set_offsets(little_group_basis_t const& b) {
    block_offset.assign(b.n_irrep(), -1);
    real_offset.assign(b.n_irrep(), -1);
    long n_complex = 0, n_real = 0;
    for (long i = 0; i < b.n_irrep(); ++i) {
      long m2 = b.irrep_mult[i] * b.irrep_mult[i];
      if (b.irrep_kind[i] == lg_real) { real_offset[i] = n_real; n_real += m2; }
      else { block_offset[i] = n_complex; n_complex += m2; }
    }
    return {n_complex, n_real};
  }

  /// Sizes `blocks`, `real_blocks` and the offsets for the irreps of b. Called by setup and, for a leg whose blocks are
  /// received from another rank, before the receive.
  void allocate_blocks(little_group_basis_t const& b) {
    auto [n_complex, n_real] = set_offsets(b);
    blocks.resize(n_complex);
    real_blocks.resize(n_real);
  }

  /// Leg on the basis b of an image point with the shared blocks of the parent (lr_w_parent_blocks::set_leg)
  void use_shared(little_group_basis_t const& b, ComplexType const* cplx, double const* real, bool transpose) {
    basis = &b;
    set_offsets(b);
    shared_blocks = cplx;
    shared_real = real;
    transposed = transpose;
  }

  double setup(little_group_basis_t const& b, auto const& W, std::vector<ComplexType>& tmp,
               nda::array<ComplexType,2>& projected) {
    if (b.trivial()) return 0;
    // 1. B_i of the magnetic average in a full flat store: Re B_i^0 for lg_real, (B_i^0 + conj B_{i'}^0)/2 for lg_pair_first
    std::vector<ComplexType> full(b.z_block_offset.back());
    for (long i = 0; i < long(b.irrep_mult.size()); ++i) {
      long m = b.irrep_mult[i];
      nda::array_view<ComplexType, 2> B({m,m}, full.data()+b.z_block_offset[i]);
      to_irrep_block_magnetic(i, W, b, B, tmp, true);
    }
    // 2. B_{i'} = conj(B_i) for the conjugate partner of a pair
    for (long i = 0; i < long(b.irrep_mult.size()); ++i)
      if (b.irrep_kind[i] == lg_pair_conj) {
        long m2 = b.irrep_mult[i] * b.irrep_mult[i];
        for (long e = 0; e < m2; ++e)
          full[b.z_block_offset[i] + e] = std::conj(full[b.z_block_offset[b.irrep_partner[i]] + e]);
      }
    // Direct subtraction avoids the sqrt(epsilon) floor of subtracting two squared norms.
    // Check every matrix, including symmetry elements fixing q, before using the projected operand.
    from_irrep_blocks(full.data(), b, projected, tmp);
    double num = 0, den = 0;
    for (long p = 0; p < b.Np; ++p)
      for (long q = 0; q < b.Np; ++q) {
        num += std::norm(projected(p,q) - W(p,q));
        den += std::norm(W(p,q));
      }
    utils::check(std::isfinite(num) && std::isfinite(den), "Nonfinite W in the LR irrep projection");
    double error = den == 0 ? 0 : std::sqrt(num / den);
    if (error > 1e-7) return error;
    // 3. keep the real blocks as doubles and the others as complex
    basis = &b;
    allocate_blocks(b);
    for (long i = 0; i < long(b.irrep_mult.size()); ++i) {
      long m2 = b.irrep_mult[i] * b.irrep_mult[i];
      for (long e = 0; e < m2; ++e) {
        if (real_offset[i] >= 0) real_blocks[real_offset[i] + e] = full[b.z_block_offset[i] + e].real();
        else blocks[block_offset[i] + e] = full[b.z_block_offset[i] + e];
      }
    }
    return error;
  }

  /// Y = W X (right = false) or Y = X W (right = true) with W = U B U^H the projected W of the leg; X is overwritten. T is an
  /// Np x Np scratch matrix, `work` a scratch vector. Called per matrix by lr_scr_coulomb_t::lr_dyson_W_in_place; W is the
  /// projected W of the leg only, so the product keeps every column of X (inter-irrep transitions included).
  /// Left (X rows are the pivot index of W):
  ///   1. T(cols_g, :) = F_g^H X(rows_g, :) per block g of the plan          (U^H X, rows of T in irrep order)
  ///   2. X(c0 + m r + [0, m), :) = B_i T(c0 + m r + [0, m), :) per irrep i, row r   (lg_real: B_i real, dgemm on doubles)
  ///   3. Y(rows_g, :) = F_g X(cols_g, :)                                   (U (B U^H X))
  /// Right (Y^T = W^T X^T): the same steps on the transpose, T(c, j) = (X U)(j, c) kept transposed so that step 2 is B_i^T T:
  ///   1. T(cols_g, j) = F_g^T X(j, rows_g)     2. X(c-range, :) = B_i^T T(c-range, :)     3. Y(j, rows_g) = conj(F_g) X(cols_g, j)
  /// Steps 1 and 3 touch each element once (a gather and one small matrix product per block, lr_block_map); the right leg works
  /// in strips of jb rows of X so that the strip stays in cache.
  template<bool right>
  void apply(auto&& X, auto&& Y, auto& T, std::vector<ComplexType>& work, utils::TimerManager& timer) {
    auto const& b = *basis;
    auto const& pl = b.plan;
    const long n = b.Np;
    constexpr long jb = 16;
    auto rows_of = [&](long g) { return pl.rows.data() + pl.rows_ptr[g]; };
    auto cols_of = [&](long g) { return pl.cols.data() + pl.cols_ptr[g]; };
    auto size_of = [&](long g) { return pl.rows_ptr[g + 1] - pl.rows_ptr[g]; };
    auto const* F = pl.F.data();
    auto const* Fh = pl.Fh.data();
    timer.start("LR_W_BASIS");
    if constexpr (!right) {
      // 1. T(cols_g, :) = F_g^H X(rows_g, :)
      for (long g = 0; g < pl.n_blocks(); ++g)
        detail::lr_block_map<false>(Fh + pl.F_offset[g], size_of(g), rows_of(g), X.data(), n, 1, cols_of(g), T.data(), n, 1, n, work);
    } else {
      // 1. T(cols_g, j) = sum_p F_g(p, t) X(j, rows_g(p)) for the rows j of a strip
      for (long j0 = 0; j0 < n; j0 += jb)
        for (long g = 0; g < pl.n_blocks(); ++g)
          detail::lr_block_map<true>(F + pl.F_offset[g], size_of(g), rows_of(g), X.data() + j0 * n, 1, n, cols_of(g), T.data() + j0, n, 1,
                                     std::min(jb, n - j0), work);
    }
    timer.stop("LR_W_BASIS");
    timer.start("LR_W_BLOCK_MULT");
    ComplexType* cplx = shared_blocks ? const_cast<ComplexType*>(shared_blocks) : blocks.data();
    double* real = shared_real ? const_cast<double*>(shared_real) : real_blocks.data();
    // the right leg multiplies with B^T, and a transposed leg with the transpose of that
    const bool trans = right != transposed;
    for (long i = 0; i < long(b.irrep_mult.size()); ++i) {
      long m = b.irrep_mult[i];
      if (b.irrep_kind[i] == lg_real) {
        // B_i is real: one dgemm on the rows viewed as 2n doubles
        nda::array_view<double, 2> Br({m,m}, real+real_offset[i]);
        for (long r = 0; r < b.irrep_dim[i]; ++r) {
          long c = b.col0[i]+m*r;
          // 2. out = B t or B^T t
          nda::array_view<double, 2> t({m, 2*n}, reinterpret_cast<double*>(T.data() + c*n));
          nda::array_view<double, 2> out({m, 2*n}, reinterpret_cast<double*>(X.data() + c*n));
          if (trans) nda::blas::gemm(1.0, nda::transpose(Br), t, 0.0, out);
          else nda::blas::gemm(1.0, Br, t, 0.0, out);
        }
      } else {
        nda::array_view<ComplexType, 2> B({m,m}, cplx+block_offset[i]);
        for (long r = 0; r < b.irrep_dim[i]; ++r) {
          long c = b.col0[i]+m*r;
          // 2. out = B t or B^T t
          auto t = T(nda::range(c,c+m), nda::range::all);
          auto out = X(nda::range(c,c+m), nda::range::all);
          if (trans) nda::blas::gemm(ComplexType(1), nda::transpose(B), t, ComplexType(0), out);
          else nda::blas::gemm(ComplexType(1), B, t, ComplexType(0), out);
        }
      }
    }
    timer.stop("LR_W_BLOCK_MULT");
    timer.start("LR_W_BASIS");
    if constexpr (!right) {
      // 3. Y(rows_g, :) = F_g X(cols_g, :)
      for (long g = 0; g < pl.n_blocks(); ++g)
        detail::lr_block_map<false>(F + pl.F_offset[g], size_of(g), cols_of(g), X.data(), n, 1, rows_of(g), Y.data(), n, 1, n, work);
    } else {
      // 3. Y(j, rows_g(p)) = sum_t conj(F_g(p, t)) X(cols_g(t), j)
      for (long j0 = 0; j0 < n; j0 += jb)
        for (long g = 0; g < pl.n_blocks(); ++g)
          detail::lr_block_map<true>(Fh + pl.F_offset[g], size_of(g), cols_of(g), X.data() + j0, n, 1, rows_of(g), Y.data() + j0 * n, 1, n,
                                     std::min(jb, n - j0), work);
    }
    timer.stop("LR_W_BASIS");
  }
};

} // namespace methods::solvers
#endif
