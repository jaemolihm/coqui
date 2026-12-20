#ifndef COQUI_LR_W_LEG_HPP
#define COQUI_LR_W_LEG_HPP
#include "methods/ERI/little_group_basis.hpp"
#include "utilities/Timer.hpp"

namespace methods::solvers {
/// W = sum_{irrep i, row r} F_ir B_i F_ir^H of the magnetic-little-group average of W. Project only equilibrium W.
/// All columns of the response (including inter-irrep transitions) remain present.
/// Block kinds (little_group_basis.hpp): lg_real blocks are exactly real (kept also in real_blocks, one dgemm per block
/// product), lg_pair_conj blocks are conj of their partner's, lg_complex blocks are complex.
struct lr_w_leg {
  little_group_basis_t const* basis = nullptr;
  long n_H = 1, n_anti = 0;                 // |H_x| and antiunitary elements of the basis of the last setup (diagnostics)
  std::vector<ComplexType> blocks;
  std::vector<double> real_blocks;          // Re B_i of the lg_real irreps, stored back to back in irrep order
  std::vector<long> real_offset;            // offset of irrep i in real_blocks (-1 if i is not lg_real)
  nda::array<ComplexType, 2> dense_W;

  /// Fills real_blocks from the lg_real blocks of `blocks`. Called by setup and, for a leg whose blocks were received from
  /// another rank, after the receive.
  void make_real_blocks() {
    auto const& b = *basis;
    real_offset.assign(b.n_irrep(), -1);
    long n_real = 0;
    for (long i = 0; i < b.n_irrep(); ++i)
      if (b.irrep_kind[i] == lg_real) { real_offset[i] = n_real; n_real += b.irrep_mult[i] * b.irrep_mult[i]; }
    real_blocks.resize(n_real);
    for (long i = 0; i < b.n_irrep(); ++i)
      if (real_offset[i] >= 0)
        for (long e = 0; e < b.irrep_mult[i] * b.irrep_mult[i]; ++e) real_blocks[real_offset[i] + e] = blocks[b.z_block_offset[i] + e].real();
  }

  double setup(little_group_basis_t const& b, auto const& W, std::vector<ComplexType>& tmp,
               nda::array<ComplexType,2>& projected) {
    n_H = b.n_H;
    n_anti = b.n_anti;
    if (b.trivial()) return 0;
    basis = &b;
    blocks.resize(b.z_block_offset.back());
    // 1. B_i of the magnetic average: Re B_i^0 for lg_real, (B_i^0 + conj B_{i'}^0)/2 for lg_pair_first
    for (long i = 0; i < long(b.irrep_mult.size()); ++i) {
      long m = b.irrep_mult[i];
      nda::array_view<ComplexType, 2> B({m,m}, blocks.data()+b.z_block_offset[i]);
      to_irrep_block_magnetic(i, W, b, B, tmp, true);
    }
    // 2. B_{i'} = conj(B_i) for the conjugate partner of a pair
    for (long i = 0; i < long(b.irrep_mult.size()); ++i)
      if (b.irrep_kind[i] == lg_pair_conj) {
        long m2 = b.irrep_mult[i] * b.irrep_mult[i];
        for (long e = 0; e < m2; ++e)
          blocks[b.z_block_offset[i] + e] = std::conj(blocks[b.z_block_offset[b.irrep_partner[i]] + e]);
      }
    // Direct subtraction avoids the sqrt(epsilon) floor of subtracting two squared norms.
    // Check every matrix, including symmetry elements fixing q, before using the projected operand.
    from_irrep_blocks(blocks.data(), b, projected, tmp);
    double num = 0, den = 0;
    for (long p = 0; p < b.Np; ++p)
      for (long q = 0; q < b.Np; ++q) {
        num += std::norm(projected(p,q) - W(p,q));
        den += std::norm(W(p,q));
      }
    utils::check(std::isfinite(num) && std::isfinite(den), "Nonfinite W in the LR irrep projection");
    double error = den == 0 ? 0 : std::sqrt(num / den);
    if (error > 1e-7) {
      basis = nullptr;
      std::vector<ComplexType>().swap(blocks);
    } else
      make_real_blocks();
    return error;
  }

  // Left: F^H X, then B, then F. Right: transpose the problem and use
  // conjugated F and B^T, with no Hermiticity assumption on W or X.
  template<bool right>
  void apply(auto&& X, auto&& Y, auto& T, utils::TimerManager& timer) {
    auto const& b = *basis;
    const long n = b.Np;
    timer.start("LR_W_BASIS");
    if constexpr (!right) {
      auto const* x_ptr = X.data();
      for (long c = 0; c < n; ++c) {
        auto* t = T.data() + c * n;
        const long e0 = b.col_ptr[c], e1 = b.col_ptr[c + 1], nnz = e1 - e0;
        if (nnz == 1) {
          const auto v0 = std::conj(b.val[e0]);
          auto const* x0 = x_ptr + b.row[e0] * n;
          for (long j = 0; j < n; ++j) t[j] = v0 * x0[j];
        } else if (nnz == 2) {
          const auto v0 = std::conj(b.val[e0]), v1 = std::conj(b.val[e0 + 1]);
          auto const* x0 = x_ptr + b.row[e0] * n;
          auto const* x1 = x_ptr + b.row[e0 + 1] * n;
          for (long j = 0; j < n; ++j) t[j] = v0 * x0[j] + v1 * x1[j];
        } else if (nnz == 4) {
          const auto v0 = std::conj(b.val[e0]), v1 = std::conj(b.val[e0 + 1]),
                     v2 = std::conj(b.val[e0 + 2]), v3 = std::conj(b.val[e0 + 3]);
          auto const* x0 = x_ptr + b.row[e0] * n;
          auto const* x1 = x_ptr + b.row[e0 + 1] * n;
          auto const* x2 = x_ptr + b.row[e0 + 2] * n;
          auto const* x3 = x_ptr + b.row[e0 + 3] * n;
          for (long j = 0; j < n; ++j) t[j] = v0 * x0[j] + v1 * x1[j] + v2 * x2[j] + v3 * x3[j];
        } else {
          std::fill_n(t, n, ComplexType{});
          for (long e = e0; e < e1; ++e) {
            const auto v = std::conj(b.val[e]);
            auto const* xp = x_ptr + b.row[e] * n;
            for (long j = 0; j < n; ++j) t[j] += v * xp[j];
          }
        }
      }
    } else {
      // Tile j in strips of jb=16 rows (~290 KB for n=1133) so X(j0..j1, :) stays L2-resident.
      constexpr long jb = 16;
      auto const* x_ptr = X.data();
      for (long j0 = 0; j0 < n; j0 += jb) {
        const long j1 = std::min(n, j0 + jb);
        for (long c = 0; c < n; ++c) {
          const long e0 = b.col_ptr[c], e1 = b.col_ptr[c + 1];
          auto* t = T.data() + c * n;
          for (long j = j0; j < j1; ++j) {
            auto const* xj = x_ptr + j * n;
            ComplexType acc{};
            for (long e = e0; e < e1; ++e) acc += b.val[e] * xj[b.row[e]];
            t[j] = acc;
          }
        }
      }
    }
    timer.stop("LR_W_BASIS");
    timer.start("LR_W_BLOCK_MULT");
    for (long i = 0; i < long(b.irrep_mult.size()); ++i) {
      long m = b.irrep_mult[i];
      const bool is_real = b.irrep_kind[i] == lg_real;   // true if B_i is real: one dgemm on the rows viewed as 2n doubles
      nda::array_view<ComplexType, 2> B({m,m}, blocks.data()+b.z_block_offset[i]);
      nda::array_view<double, 2> Br({m,m}, is_real ? real_blocks.data()+real_offset[i] : nullptr);
      for (long r = 0; r < b.irrep_dim[i]; ++r) {
        long c = b.col0[i]+m*r;
        if (is_real) {
          // 3. out = B t (left) or B^T t (right) with B real, on the doubles of the complex rows
          nda::array_view<double, 2> t({m, 2*n}, reinterpret_cast<double*>(T.data() + c*n));
          nda::array_view<double, 2> out({m, 2*n}, reinterpret_cast<double*>(X.data() + c*n));
          if constexpr (right) nda::blas::gemm(1.0, nda::transpose(Br), t, 0.0, out);
          else nda::blas::gemm(1.0, Br, t, 0.0, out);
          continue;
        }
        // 3. out = B t (left) or B^T t (right), complex
        auto t = T(nda::range(c,c+m), nda::range::all);
        auto out = X(nda::range(c,c+m), nda::range::all);
        if constexpr (right) nda::blas::gemm(ComplexType(1), nda::transpose(B), t, ComplexType(0), out);
        else nda::blas::gemm(ComplexType(1), B, t, ComplexType(0), out);
      }
    }
    timer.stop("LR_W_BLOCK_MULT");
    timer.start("LR_W_BASIS");
    Y = ComplexType{};
    if constexpr (!right) {
      auto* y_ptr = Y.data();
      auto const* x_ptr = X.data();
      for (long c = 0; c < n; ++c) {
        auto const* xc = x_ptr + c * n;
        for (long e = b.col_ptr[c]; e < b.col_ptr[c + 1]; ++e) {
          const auto v = b.val[e];
          auto* yp = y_ptr + b.row[e] * n;
          for (long j = 0; j < n; ++j) yp[j] += v * xc[j];
        }
      }
    } else {
      constexpr long jb = 16;
      auto* y_ptr = Y.data();
      auto const* x_ptr = X.data();
      for (long j0 = 0; j0 < n; j0 += jb) {
        const long j1 = std::min(n, j0 + jb);
        for (long c = 0; c < n; ++c) {
          const long e0 = b.col_ptr[c], e1 = b.col_ptr[c + 1];
          auto const* xc = x_ptr + c * n;
          for (long j = j0; j < j1; ++j) {
            const auto xcj = xc[j];
            auto* yj = y_ptr + j * n;
            for (long e = e0; e < e1; ++e) yj[b.row[e]] += std::conj(b.val[e]) * xcj;
          }
        }
      }
    }
    timer.stop("LR_W_BASIS");
  }
};

} // namespace methods::solvers
#endif
