#ifndef COQUI_LR_W_LEG_HPP
#define COQUI_LR_W_LEG_HPP
#include "methods/ERI/little_group_basis.hpp"
#include "utilities/Timer.hpp"

namespace methods::solvers {
/// W = sum_{irrep i, row r} F_ir B_i F_ir^H. Project only equilibrium W.
/// All columns of the response (including inter-irrep transitions) remain present.
struct lr_w_leg {
  little_group_basis_t const* basis = nullptr;
  std::vector<ComplexType> blocks;
  nda::array<ComplexType, 2> dense_W;

  double setup(little_group_basis_t const& b, auto const& W, std::vector<ComplexType>& tmp,
               nda::array<ComplexType,2>& projected) {
    if (b.n_H == 1) return 0;
    basis = &b;
    blocks.resize(b.z_block_offset.back());
    for (long i = 0; i < long(b.irrep_mult.size()); ++i) {
      long m = b.irrep_mult[i];
      nda::array_view<ComplexType, 2> B({m,m}, blocks.data()+b.z_block_offset[i]);
      to_irrep_block_average(i, W, b, B, tmp);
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
    }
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
      nda::array_view<ComplexType, 2> B({m,m}, blocks.data()+b.z_block_offset[i]);
      for (long r = 0; r < b.irrep_dim[i]; ++r) {
        long c = b.col0[i]+m*r;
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
