#ifndef COQUI_LR_FIELD_DIAGNOSTICS_HPP
#define COQUI_LR_FIELD_DIAGNOSTICS_HPP

#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "IO/app_loggers.h"
#include "nda/nda.hpp"
#include "utilities/Timer.hpp"
#include "configuration.hpp"

namespace methods {

/// Hermiticity and reality diagnostic of the Γ electric-field LR kernels (option `field_symmetry_diagnostics`).
///
/// Every field array A obeys A(k,τ)† = A(k,τ) in the pivot basis (the sources are Hermitian, G is Hermitian), and for a
/// TR-even phase its R-space columns are real (TR-odd: imaginary). The unordered-pair and r2c variants of the Π/Σ
/// kernels impose exactly these two relations. This object accumulates, per array, the squared norms
///   ‖A − A†‖² and ‖A‖²  (Hermiticity of a dense pivot-basis matrix, summed over its slots),
///   ‖Im X‖² and ‖Re X‖²  (reality of R-space columns),
/// and prints the relative norms once per kernel call. It is armed by lr_efield before a solve (`arm`); the first kernel
/// call of the solve that sees a nonzero ΔG reports and disarms that kernel. Which kernels are sampled: Π, Σ and the
/// equilibrium G^R build. The accumulation is rank-local; `report` is collective over the comm it is given.
struct field_diag_t {
  enum key_t { dG_k, dG_R, dPi_R, dPi_q, dW_q, dW_R, dSigma_R, dSigma_k, G_k, G_R, W_R, W_q, nkeys };
  enum kernel_t { kernel_Pi, kernel_Sigma, kernel_G, kernel_W, nkernels };
  static constexpr const char* names[nkeys] = {
      "dG(k,tau)      pivot basis ", "dG^R(tau)      columns     ", "dPi^R(tau)     columns     ",
      "dPi(q,tau)     pivot basis ", "dW(q,tau)      pivot basis ", "dW^R(tau)      columns     ",
      "dSigma^R(tau)  columns     ", "dSigma(k,tau)  pivot basis ", "G(k,tau)       pivot basis ",
      "G^R(tau)       columns     ", "W^R(tau)       columns     ", "W(q,iw)        pivot basis "};
  static constexpr const char* kernel_names[nkernels] = {"LR Pi", "LR Sigma", "equilibrium G^R", "equilibrium W"};

  std::string label;                                   // phase of the armed solve
  bool armed = false;
  std::array<bool, nkernels> done{};
  // per key: ‖A−A†‖², ‖A‖² (Hermiticity); ‖Im‖², ‖Re‖² (reality)
  std::array<std::array<double, 4>, nkeys> acc{};

  /// Called by lr_efield before the solve `phase` (A1, v_z, Sigma'', A2): every kernel samples once in that solve.
  void arm(std::string const& phase) { label = phase; armed = true; done.fill(false); acc = {}; }

  /// True if `kernel` should accumulate in this call. Uniform over the ranks (set by lr_efield on all ranks).
  bool active(kernel_t kernel) const { return armed && !done[kernel]; }

  void add_hermiticity(key_t key, double num2, double den2) { acc[key][0] += num2; acc[key][1] += den2; }

  /// ‖Im x‖², ‖Re x‖² of n complex numbers.
  void add_reality(key_t key, ComplexType const* x, long n) {
    double im2 = 0., re2 = 0.;
    for (long i = 0; i < n; ++i) { im2 += x[i].imag() * x[i].imag(); re2 += x[i].real() * x[i].real(); }
    acc[key][2] += im2;
    acc[key][3] += re2;
  }

  /// ‖A − A†‖² and ‖A‖² of the square dense matrix A (NP × NP, row-major).
  void add_hermiticity_dense(key_t key, ComplexType const* a, long np) {
    double num2 = 0., den2 = 0.;
    for (long p = 0; p < np; ++p)
      for (long q = 0; q < np; ++q) {
        num2 += std::norm(a[p * np + q] - std::conj(a[q * np + p]));
        den2 += std::norm(a[p * np + q]);
      }
    add_hermiticity(key, num2, den2);
  }

  /// Reduce the `keys` over `comm`, print one line per key with data, clear them. Returns true if any key carried
  /// data (a nonzero array), in which case the kernel is done for this solve.
  bool report(auto& comm, kernel_t kernel, std::vector<key_t> const& keys) {
    std::vector<double> buf;
    for (auto k : keys) buf.insert(buf.end(), acc[k].begin(), acc[k].end());
    comm.all_reduce_in_place_n(buf.data(), long(buf.size()), std::plus<>{});
    bool informative = false;
    auto rel = [](double num2, double den2) { return den2 > 0 ? std::sqrt(num2 / den2) : -1.0; };
    for (size_t i = 0; i < keys.size(); ++i) {
      double const* v = buf.data() + 4 * i;
      const double herm = rel(v[0], v[1]), im = rel(v[2], v[2] + v[3]), re = rel(v[3], v[2] + v[3]);
      if (v[1] > 0 || v[2] + v[3] > 0) {
        informative = true;
        app_log(2, "field_sym_diag [{}] {}: {} ||A-A^dag||/||A|| = {}  ||Im||/||.|| = {}  ||Re||/||.|| = {}", label,
                kernel_names[kernel], names[keys[i]], herm < 0 ? std::string("n/a") : fmt::format("{:.3e}", herm),
                im < 0 ? std::string("n/a") : fmt::format("{:.3e}", im),
                re < 0 ? std::string("n/a") : fmt::format("{:.3e}", re));
      }
      acc[keys[i]] = {};
    }
    if (informative) done[kernel] = true;
    return informative;
  }
};

/// Sub-timers and the optional diagnostic that the field pair kernels (lift_field_pairs, lr_field_pairs::inverse) report
/// into. Both members may be null.
struct field_probe_t {
  utils::TimerManager* timer = nullptr;
  field_diag_t* diag = nullptr;
  field_diag_t::key_t key_k = field_diag_t::dG_k;   // key of the lifted pivot-basis matrices
  void start(const char* name) const { if (timer) timer->start(name); }
  void stop(const char* name) const { if (timer) timer->stop(name); }
};

/// Names of the field-kernel sub-timers added by `field_probe_t` users; register them in the kernel's TimerManager.
inline constexpr const char* field_subtimer_names[] = {"FIELD_FFT", "FIELD_UNPACK", "FIELD_W_SLAB", "FIELD_W_GATHER",
                                                       "P2A_GEMM", "P2A_SYNC", "P2A_GATHER"};

/// ‖A − A†‖² and ‖A‖² of the full NP × NP matrices of the slots `slots` of a tile array `tile` (nslot, NP_loc, NQ_loc)
/// whose pool (`pool`, the ranks that hold the other tiles of the same τ) is a communicator over disjoint tiles.
/// Each slot is assembled by a zero-fill and an all-reduce over the pool and checked by one rank of the pool.
/// Collective over `pool`; `slots` must be the same on every rank of it.
inline void add_tile_hermiticity(auto& pool, field_diag_t& diag, field_diag_t::key_t key, auto const& tile,
                                 std::vector<long> const& slots, long p0, long q0, long np) {
  nda::array<ComplexType, 2> full(np, np);
  const long NP_loc = tile.extent(1), NQ_loc = tile.extent(2);
  long n = 0;
  for (long slot : slots) {
    full = ComplexType(0.0);
    for (long p = 0; p < NP_loc; ++p)
      for (long q = 0; q < NQ_loc; ++q) full(p0 + p, q0 + q) = tile(slot, p, q);
    pool.all_reduce_in_place_n(reinterpret_cast<double*>(full.data()), 2 * np * np, std::plus<>{});
    if (n++ % pool.size() == pool.rank()) diag.add_hermiticity_dense(key, full.data(), np);
  }
}

}  // namespace methods

#endif
