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

#ifndef COQUI_SCREENED_HEAD_HPP
#define COQUI_SCREENED_HEAD_HPP

#include <numbers>
#include <regex>

#include "nda/nda.hpp"
#include "nda/blas.hpp"
#include "numerics/distributed_array/nda.hpp"

#include "IO/app_loggers.h"
#include "utilities/check.hpp"
#include "utilities/madelung_utils.hpp"

#include "methods/ERI/little_group_basis.hpp"
#include "methods/GW/g0_div_utils.hpp"
#include "methods/mb_state/mb_state.hpp"

/*
 * q = 0 term of W with a screened head, div_treatment "yukawa".
 *
 * With v_q = vbar + v0 h h^H, v0 = 4 pi / (Omega q^2), Wbar = (vbar^{-1} - Pi)^{-1} and w = (1 + Wbar Pi) h,
 *   W_q = Wbar_q + 4 pi / (Omega (a_0 + eps_inf q^2 + ...)) w w^H,     a_0 = -(4 pi / Omega) h^H Pi(q=0) w,
 * exactly. a_0 > 0 is the charge that can move (metal), a_0 = 0 an insulator. The part that the sum over the N_q points of
 * the mesh misses, minus the part M h h^H that the exchange has already (hf_div_treatment "gygi"), is
 *   D(iw) = F w w^H - M h h^H,     F = M(kappa^2) / eps_inf,     kappa^2 = a_0 / eps_inf,     M = M(0) = madelung().
 * h, w and a_0 come from the Dyson step of scr_coulomb_t, eps_inf and F from eval_screened_head_factor. The
 * self-energy takes D = (F - M) h h^H + F (w w^H - h h^H) in two parts. The first is the head eps^-1 - 1 = F / M - 1
 * of gw_t::Sigma_div_correction, -M (F / M - 1) S G S, which like the exchange head -M S Dm S acts with the overlap S
 * on G and Dm as they are. The second is in W(tau) (add_screened_head), which the fast symmetry path contracts with G
 * projected onto the little group: a part of G that breaks the symmetry feels only the small F, not the bare M of the
 * exchange. The downfolded W_loc takes all of D (embed_eri_t::W_div_correction).
 *
 * The Dyson step in irrep blocks (fast symmetry path) takes the totally symmetric part of h: the symmetry operations leave
 * the head invariant, but the h of a THC fit breaks the invariance, strongly for an ill-conditioned fit, in parts that the
 * collocation matrix barely sees, and the pair-orbit paths take W(gP, gQ) = W(P, Q). With h invariant, p, w and a_0 are in
 * the block of the invariant irrep of q = 0 (invariant_block_t).
 */
namespace methods {
  namespace solvers {

    /**
     * True if div_treatment asks for the screened head: "yukawa" with any of the suffixes "_closed", "_order_<N>".
     * Another name that starts with "yukawa" is an error: the formula is that of three dimensions ('_2d' has another
     * Coulomb interaction) and covers metals and insulators alike (no '_metal'). Used by every check of the option.
     */
    inline bool is_screened_head(std::string const& div_treatment) {
      if (not div_treatment.starts_with("yukawa")) return false;
      static const std::regex names("yukawa(_closed|_order_[0-9]+)*");
      utils::check(std::regex_match(div_treatment, names),
                   "unknown div_treatment '{}': 'yukawa' takes the suffixes '_closed' and '_order_<N>' only. "
                   "It is for three-dimensional systems ('_2d' is not implemented), and it needs no '_metal'.",
                   div_treatment);
      return true;
    }

    /**
     * h = conj(basis_head()(0,:)), the G = 0 vector on the pivots, for the two Dyson steps of scr_coulomb_t. A THC without
     * it (basis_head = 0: LS-THC from "cd_dir") would give D = 0, while the exchange keeps its unscreened q = 0 term:
     * refused.
     */
    inline nda::array<ComplexType, 1> screened_head_vector(THC_ERI auto& thc) {
      nda::array<ComplexType, 1> h = nda::conj(thc.basis_head()(0, nda::range::all));
      utils::check(thc.MF()->madelung() == 0.0 or nda::max_element(nda::abs(h)) > 0.0,
                   "div_treatment = \"yukawa\" needs the G = 0 component of the interpolating vectors, which this "
                   "THC does not have (basis_head = 0, as with \"cd_dir\"): use an ISDF THC, or div_treatment = "
                   "\"ignore_g0\".");
      return h;
    }

    /// y(n, P0 + p) += sum_Q A(p, Q) x(ix, Q0 + Q) for one (P, Q) block A of a matrix; x(ix, :) is row ix of x
    template<nda::ArrayOfRank<2> Array_A_t>
    void add_block_times_row(Array_A_t const& A, long P0, long Q0, nda::array_const_view<ComplexType, 2> x, long ix,
                             nda::array<ComplexType, 2>& y, long n) {
      auto [nP, nQ] = A.shape();
      if (nP == 0 or nQ == 0) return;
      nda::array<ComplexType, 1> x_loc = x(ix, nda::range(Q0, Q0 + nQ));
      nda::array<ComplexType, 1> y_loc(nP);
      math::detail::gemv_guarded(A, x_loc, y_loc);
      y(n, nda::range(P0, P0 + nP)) += y_loc;
    }

    /**
     * y(w, P) = sum_Q A(w, q=0, P, Q) x(w, Q) for a distributed array A(w, q, P, Q); collective, y whole on all ranks.
     * x has one row per frequency, or one row for all. Called by dyson_W_in_place for p = Pi(q=0) h and Wbar_c p.
     */
    template<typename darray_t>
    nda::array<ComplexType, 2> apply_at_q0(darray_t const& A_wqPQ, nda::array_const_view<ComplexType, 2> x) {
      auto [nw, nq, NP, NQ] = A_wqPQ.global_shape();
      auto [w0, q0, P0, Q0] = A_wqPQ.origin();
      auto [nw_loc, nq_loc, NP_loc, NQ_loc] = A_wqPQ.local_shape();
      utils::check(x.shape(1) == NQ and (x.shape(0) == 1 or x.shape(0) == nw), "apply_at_q0: x has shape ({}, {})",
                   x.shape(0), x.shape(1));
      nda::array<ComplexType, 2> y(nw, NP);
      y() = 0.0;
      if (nq_loc > 0 and q0 == 0) {
        auto A_loc = A_wqPQ.local();
        for (long n = 0; n < nw_loc; ++n)
          add_block_times_row(A_loc(n, 0, nda::ellipsis{}), P0, Q0, x, x.shape(0) == 1 ? 0 : w0 + n, y, w0 + n);
      }
      A_wqPQ.communicator()->all_reduce_in_place_n(y.data(), y.size(), std::plus<>{});
      return y;
    }

    /**
     * The block of the invariant irrep of q = 0 in a flat store of the irrep blocks of one matrix (w_irrep_cache: blocks of
     * z_block_offset; the whole Np x Np matrix for a trivial basis), and the coefficients of an invariant vector h in its
     * columns F: h = F c. A matrix M with the little-group symmetry acts on h as F B c, B this block, so that w and a_0
     * of the screened head need no dense matrix. Built by dyson_W_tau_irreps.
     */
    struct invariant_block_t {
      little_group_basis_t const* basis = nullptr;
      long irrep = -1;                    // -1: trivial basis, F = 1
      long offset = 0, m = 0;             // the m x m block, row major, at offset of the flat store
      nda::array<ComplexType, 1> c;       // c_j = F_j^H h

      invariant_block_t(little_group_basis_t const& b, nda::array<ComplexType, 1> const& h) : basis(&b) {
        if (b.trivial()) {
          m = b.Np;
          c = h;
          return;
        }
        // the invariant irrep is the one-dimensional one that holds h
        const double h2 = std::pow(nda::norm(h), 2);
        for (long i = 0; i < b.n_irrep(); ++i) {
          if (b.irrep_dim[i] != 1) continue;
          nda::array<ComplexType, 1> ci(b.irrep_mult[i]);
          ci() = 0.0;
          for (long j = 0; j < ci.size(); ++j)
            for (long e = b.col_ptr[b.col0[i] + j]; e < b.col_ptr[b.col0[i] + j + 1]; ++e)
              ci(j) += std::conj(b.val[e]) * h(b.row[e]);
          if (std::pow(nda::norm(ci), 2) > 0.5 * h2) {
            irrep = i;
            c = std::move(ci);
          }
        }
        utils::check(irrep >= 0 and std::abs(std::pow(nda::norm(c), 2) - h2) <= 1e-8 * h2,
                     "invariant_block_t: the symmetrized head vector is not in one one-dimensional irrep of q = 0");
        utils::check(b.irrep_kind[irrep] == lg_real or b.irrep_kind[irrep] == lg_complex,
                     "invariant_block_t: the invariant irrep is of a conjugate pair");
        offset = b.z_block_offset[irrep];
        m = b.irrep_mult[irrep];
      }

      /**
       * y = B x, B the block of this irrep in `store`. real_part: take Re B, the average of a raw block of Pi over the
       * antiunitary elements for a block of real type, as the block solve does (solve_W_irrep_blocks_core).
       */
      nda::array<ComplexType, 1> apply(ComplexType const* store, nda::array<ComplexType, 1> const& x,
                                       bool real_part = false) const {
        nda::array<ComplexType, 2> B = nda::array_const_view<ComplexType, 2>({m, m}, store + offset);
        if (real_part and irrep >= 0 and basis->irrep_kind[irrep] == lg_real)
          for (auto& z : B) z = z.real();
        nda::array<ComplexType, 1> y(m);
        math::detail::gemv_guarded(B, x, y);
        return y;
      }

      /// F x, the vector on the pivots with coefficients x
      nda::array<ComplexType, 1> on_pivots(nda::array<ComplexType, 1> const& x) const {
        if (basis->trivial()) return x;
        auto const& b = *basis;
        nda::array<ComplexType, 1> v(b.Np);
        v() = 0.0;
        for (long j = 0; j < m; ++j)
          for (long e = b.col_ptr[b.col0[irrep] + j]; e < b.col_ptr[b.col0[irrep] + j + 1]; ++e)
            v(b.row[e]) += b.val[e] * x(j);
        return v;
      }
    };

    /**
     * The head of the q = 0 matrices of one Dyson step: w = h + Z(0) p + Wbar_c p and a_0 = -(4 pi / Omega) Re(p^H w) with
     * p = Pi(q=0) h (Pi is Hermitian, so p^H w = h^H Pi w). eps_infty_w and factor_w are left empty
     * (eval_screened_head_factor). Called by the two Dyson steps of scr_coulomb_t.
     * @param h_P    - [INPUT] h of the step
     * @param p_wP   - [INPUT] p at [w >= 0][P]
     * @param w_wP   - [INPUT] w at [w >= 0][P]
     * @param volume - [INPUT] unit-cell volume Omega (bohr^3)
     */
    inline MBState::screened_head_t make_screened_head(nda::array<ComplexType, 1> h_P,
                                                       nda::array<ComplexType, 2> const& p_wP,
                                                       nda::array<ComplexType, 2> w_wP, double volume) {
      MBState::screened_head_t head;
      head.a_0_w = nda::array<double, 1>::zeros({p_wP.shape(0)});
      for (long n = 0; n < p_wP.shape(0); ++n)
        for (long P = 0; P < p_wP.shape(1); ++P)
          head.a_0_w(n) -= 4.0 * std::numbers::pi / volume * (std::conj(p_wP(n, P)) * w_wP(n, P)).real();
      head.h_P = std::move(h_P);
      head.w_wP = std::move(w_wP);
      return head;
    }

    /**
     * eps_inf(iw) and the factor F(iw) of D = F w w^H - M h h^H, from eps^-1 on the q mesh and head.a_0_w.
     *
     * Along each direction of the head fit of "gygi" (head_fit_directions), y(q) = eps(q) - a_0/q^2 is extrapolated to
     * q = 0 with the same polynomial in q^2: eps_inf,d = y(0). F = average over d of F_d, F_d = M(kappa_d^2) / eps_inf,d,
     * kappa_d^2 = a_0 / eps_inf,d; for eps_inf,d <= 0 the limit 4 pi / (N_q Omega a_0), and 0 if a_0 = 0 too.
     * a_0 < 0 (noise of THC, or a Pi that does not describe a physical system) is taken as 0. In F, and only there,
     * a_0 -> a_0 w_max^2 / (w^2 + w_max^2), w_max of the frequency mesh: a Pi that does not conserve charge has
     * a_0 ~ 1/w^2, and the 1/w tail of D that follows cannot be represented on the mesh.
     * With a_0 = 0 and one point per direction this is "gygi".
     *
     * Called by eval_screened_head_factor with the mesh of the mean field (and by tests with a mesh of their own).
     *
     * @param head          - [INPUT/OUTPUT] a_0_w is read; eps_infty_w and factor_w are set
     * @param eps_inv_wq    - [INPUT] eps^-1 - 1 at [w][q_col]
     * @param omega         - [INPUT] bosonic Matsubara frequencies (Ha) of the rows of eps_inv_wq
     * @param wmax          - [INPUT] cutoff w_max of the frequency mesh (Ha)
     * @param Qpts          - [INPUT] all q points of the mesh, cartesian
     * @param lattv         - [INPUT] lattice vectors as rows
     * @param q_to_col      - [INPUT] column of eps_inv_wq with the value at Qpts(iq)
     * @param mesh          - [INPUT] q-mesh divisions
     * @param M             - [INPUT] madelung() of the mesh; F = 0 if M = 0
     * @param div_treatment - [INPUT] "yukawa[_closed][_order_<N>]"
     */
    inline void screened_head_factor_on_mesh(MBState::screened_head_t& head,
                                             nda::array_const_view<ComplexType, 2> eps_inv_wq,
                                             nda::array<double, 1> const& omega, double wmax,
                                             nda::array<double, 2> const& Qpts, nda::matrix<double> const& lattv,
                                             nda::array<int, 1> const& q_to_col, nda::array<int, 1> const& mesh, double M,
                                             std::string const& div_treatment) {
      utils::check(is_screened_head(div_treatment), "screened_head_factor_on_mesh: div_treatment '{}'", div_treatment);
      long nw = eps_inv_wq.shape(0);
      utils::check(head.a_0_w.size() == nw and omega.size() == nw,
                   "screened_head_factor_on_mesh: a_0 on {} and omega on {} frequencies, eps^-1 on {}",
                   head.a_0_w.size(), omega.size(), nw);
      const long N_q = long(mesh(0)) * mesh(1) * mesh(2);
      const double volume = std::abs(nda::determinant(lattv));

      // 1. fit directions and their points closest to q = 0, as for "gygi"
      int fit_order = 10;
      if (auto pos = div_treatment.find("order_"); pos != std::string::npos)
        fit_order = std::stoi(div_treatment.substr(pos + 6));
      auto directions = div_utils::head_fit_directions(Qpts, lattv, div_treatment.find("closed") != std::string::npos);
      auto closest = div_utils::find_n_closest_per_direction(Qpts, lattv, fit_order + 1, directions);

      head.eps_infty_w = nda::array<double, 1>::zeros({nw});
      head.factor_w = nda::array<double, 1>::zeros({nw});
      long n_negative_a0 = 0, n_nonpositive_eps = 0;
      double min_a0 = 0.0, min_eps = 0.0;
      for (long n = 0; n < nw; ++n) {
        double a0 = head.a_0_w(n);
        if (a0 < 0.0) {
          ++n_negative_a0;
          min_a0 = std::min(min_a0, a0);
          a0 = 0.0;
        }
        const double a0_in_F = a0 * wmax * wmax / (omega(n) * omega(n) + wmax * wmax);
        long n_dir = 0;
        for (auto const& points : closest) {
          if (points.empty()) continue;
          // 2. eps_inf = [eps(q) - a_0/q^2] at q -> 0, eps = 1 / (1 + Re(eps^-1 - 1))
          nda::array<ComplexType, 1> q2(points.size()), y(points.size());
          for (auto [i, iq] : itertools::enumerate(points)) {
            double x = Qpts(iq, 0) * Qpts(iq, 0) + Qpts(iq, 1) * Qpts(iq, 1) + Qpts(iq, 2) * Qpts(iq, 2);
            q2(i) = x;
            y(i) = 1.0 / (1.0 + eps_inv_wq(n, q_to_col(iq)).real()) - a0 / x;
          }
          const double eps_inf = div_utils::extrapolate_to_q0(q2, y, int(points.size()) - 1).real();
          // 3. F_d = M(a_0 / eps_inf) / eps_inf, or its limit for eps_inf <= 0
          double F = 0.0;
          if (eps_inf <= 0.0) {
            ++n_nonpositive_eps;
            min_eps = std::min(min_eps, eps_inf);
            if (a0_in_F > 0.0) F = 4.0 * std::numbers::pi / (N_q * volume * a0_in_F);
          } else {
            F = (a0_in_F > 0.0 ? utils::yukawa_madelung(a0_in_F / eps_inf, lattv, mesh) : M) / eps_inf;
          }
          head.eps_infty_w(n) += eps_inf;
          head.factor_w(n) += M != 0.0 ? F : 0.0;
          ++n_dir;
        }
        utils::check(n_dir > 0, "screened_head_factor_on_mesh: no q point along any fit direction");
        head.eps_infty_w(n) /= double(n_dir);
        head.factor_w(n) /= double(n_dir);
      }

      // 4. clipped values
      if (n_negative_a0 > 0)
        app_log(1, "  [WARNING] screened head: a_0 < 0 at {} of {} frequencies (smallest {:.3e} bohr^-2), taken as 0.",
                n_negative_a0, nw, min_a0);
      if (n_nonpositive_eps > 0)
        app_log(1, "  [WARNING] screened head: eps_inf <= 0 in {} cases (frequency x direction; smallest {:.3e}), "
                   "F = 4 pi / (N_q Omega a_0) there (0 if a_0 = 0).", n_nonpositive_eps, min_eps);
    }

    /**
     * screened_head_factor_on_mesh with the q mesh, lattice and madelung() of the mean field and the positive bosonic
     * frequencies of the imaginary-axis mesh, and the log of the static values: a_0, eps_inf, F, and F - M / eps_inf, the
     * part that a_0 adds at w = 0. A conserving Pi of an insulator has a_0 = 0 up to the error of THC, which shows there.
     * Called by scr_coulomb_t::update_w and by embed_eri_t before the q = 0 correction of W_loc.
     *
     * @param head       - [INPUT/OUTPUT] a_0_w is read; eps_infty_w and factor_w are set
     * @param eps_inv_wq - [INPUT] eps^-1 - 1 at [w >= 0][q_ibz] (div_utils::eval_eps_inv_q, on the frequency axis)
     */
    inline void eval_screened_head_factor(MBState::screened_head_t& head, nda::array_const_view<ComplexType, 2> eps_inv_wq,
                                          mf::MF& mf, imag_axes_ft::IAFT const& ft, std::string const& div_treatment) {
      auto wn = ft.wn_mesh_b();
      nda::array<double, 1> omega(eps_inv_wq.shape(0));
      for (long n = 0; n < omega.size(); ++n) omega(n) = ft.omega(wn(ft.nw_b() / 2 + n)).imag();
      nda::array<double, 2> Qpts = mf.Qpts();
      nda::matrix<double> lattv = mf.lattv();
      nda::array<int, 1> qp_to_ibz(mf.nqpts());
      for (long iq = 0; iq < mf.nqpts(); ++iq) qp_to_ibz(iq) = mf.qp_to_ibz(iq);
      nda::array<int, 1> mesh = mf.kp_grid();

      screened_head_factor_on_mesh(head, eps_inv_wq, omega, ft.wmax(), Qpts, lattv, qp_to_ibz, mesh, mf.madelung(),
                                   div_treatment);

      app_log(2, "  Screened head of W at q -> 0 (div_treatment = {}):", div_treatment);
      app_log(2, "    - w = 0: a_0 = {:.6e} bohr^-2, eps_inf = {:.6f}, F = {:.8f} Ha, madelung = {:.8f} Ha",
              head.a_0_w(0), head.eps_infty_w(0), head.factor_w(0), mf.madelung());
      if (head.eps_infty_w(0) > 0.0)
        app_log(2, "    - w = 0: F - madelung / eps_inf = {:.6e} Ha, the part that a_0 adds",
                head.factor_w(0) - mf.madelung() / head.eps_infty_w(0));
    }

    /**
     * eps^-1 - 1 at q = 0 as the mesh sum sees it, F(iw) / M - 1 (0 if M = madelung() = 0): the head of "yukawa" where the
     * other treatments have their extrapolated head, reported and applied to Sigma (gw_t::Sigma_div_correction).
     */
    inline nda::array<ComplexType, 1> screened_eps_inv_head_w(MBState::screened_head_t const& head, double M) {
      nda::array<ComplexType, 1> head_w(head.factor_w.size());
      for (long n = 0; n < head_w.size(); ++n) head_w(n) = M != 0.0 ? head.factor_w(n) / M - 1.0 : 0.0;
      return head_w;
    }

    /**
     * eps^-1 - 1 of the W of a Dyson step on the frequency axis: at the q points of the mesh and at q = 0, and, if the step
     * has set a screened head ("yukawa"), that head with eps_inf and F. The q = 0 value is extrapolated (div_treatment) or,
     * with a screened head, F / M - 1. Called by embed_eri_t for the W of its own Dyson step.
     *
     * @param head    - [INPUT] scr_coulomb_t::screened_head() of the step
     * @param dW_wqPQ - [INPUT] W_c(iw) of the step
     * @return {eps^-1 - 1 at [w][q_ibz], at q = 0 [w], head (empty without a screened head)}
     */
    template<typename darray_t>
    auto eps_inv_head_of_dyson_step(std::optional<MBState::screened_head_t> head, darray_t& dW_wqPQ, THC_ERI auto& thc,
                                    mf::MF& mf, imag_axes_ft::IAFT const& ft, std::string const& div_treatment) {
      nda::array<ComplexType, 2> eps_inv_wq;
      nda::array<ComplexType, 1> eps_inv_w;
      if (head) {
        eps_inv_wq = div_utils::eval_eps_inv_q(dW_wqPQ, thc, mf);
        eval_screened_head_factor(*head, eps_inv_wq, mf, ft, div_treatment);
        eps_inv_w = screened_eps_inv_head_w(*head, mf.madelung());
      } else {
        std::tie(eps_inv_wq, eps_inv_w) = div_utils::eps_inv_head_w(dW_wqPQ, thc, mf, div_treatment);
      }
      return std::make_tuple(std::move(eps_inv_wq), std::move(eps_inv_w), std::move(head));
    }

    /**
     * Totally symmetric part of vectors on the pivots, x_P -> (1/N_g) sum_g x_{gP} (op_perm: the pivot permutation of every
     * symmetry operation). The vectors are the rows of x. Used for h by dyson_W_tau_irreps.
     */
    inline nda::array<ComplexType, 2> symmetric_part_on_pivots(nda::array_const_view<ComplexType, 2> x,
                                                               pivot_symmetry_t const& ps) {
      auto const& perm = ps.op_perm;
      utils::check(perm.shape(0) > 0 and perm.shape(1) == x.shape(1),
                   "symmetric_part_on_pivots: permutations of {} pivots, vectors on {}", perm.shape(1), x.shape(1));
      auto y = nda::array<ComplexType, 2>::zeros(x.shape());
      for (long n = 0; n < x.shape(0); ++n)
        for (long g = 0; g < perm.shape(0); ++g)
          for (long P = 0; P < x.shape(1); ++P) y(n, P) += x(n, perm(g, P)) / double(perm.shape(0));
      return y;
    }

    /**
     * Add to W(tau) the part of the q = 0 term of the screened head that w differs from h in:
     * dW(t, q=0, P, Q) += N_q R_PQ(t), R(iw) = F(iw) [w(iw) w(iw)^H - h h^H], transformed with the particle-hole
     * symmetric w -> tau matrix. The rest, (F - M) h h^H, is applied with S by gw_t::Sigma_div_correction from
     * eps^-1 - 1 = F / M - 1. With a selection of pivot pairs (fast symmetry path) only the selected entries of the
     * tile are filled; the readers of W(tau) weight them. No communication. Called by scr_coulomb_t::update_w.
     */
    template<typename darray_t>
    void add_screened_head(darray_t& dW_tqPQ, MBState::screened_head_t const& head, THC_ERI auto& thc,
                           imag_axes_ft::IAFT const& ft, pair_orbit_selection_t const* selection) {
      auto [nt_loc, nq_loc, NP_loc, NQ_loc] = dW_tqPQ.local_shape();
      auto [t0, q0, P0, Q0] = dW_tqPQ.origin();
      if (nq_loc == 0 or q0 != 0 or NP_loc == 0 or NQ_loc == 0) return;   // no q = 0 block on this rank
      const double N_q = double(thc.MF()->nqpts());
      auto T = ft.Ttw_bb_PHsym();     // [tau][w >= 0]
      long nw = head.factor_w.size();
      utils::check(T.shape(0) == dW_tqPQ.global_shape()[0] and T.shape(1) == nw,
                   "add_screened_head: {} frequencies of the head, w -> tau matrix ({}, {})", nw, T.shape(0), T.shape(1));
      // 1. h and w of the Dyson step
      auto const& h_P = head.h_P;
      auto const& w_wP = head.w_wP;

      nda::matrix<ComplexType> w_P(NP_loc, nw), w_Q(nw, NQ_loc), D(NP_loc, NQ_loc);
      for (long n = 0; n < nw; ++n)
        for (long P = 0; P < NP_loc; ++P) w_P(P, n) = w_wP(n, P0 + P);
      auto W_loc = dW_tqPQ.local();
      for (long it = 0; it < nt_loc; ++it) {
        long t = t0 + it;
        // 2. R_PQ(t) = sum_w w_P(w) [T(t, w) F(w) conj(w_Q(w))] - [sum_w T(t, w) F(w)] h_P conj(h_Q)
        ComplexType F_t = 0.0;
        for (long n = 0; n < nw; ++n) {
          F_t += T(t, n) * head.factor_w(n);
          for (long Q = 0; Q < NQ_loc; ++Q) w_Q(n, Q) = T(t, n) * head.factor_w(n) * std::conj(w_wP(n, Q0 + Q));
        }
        math::detail::gemm_guarded(w_P, w_Q, D);
        for (long P = 0; P < NP_loc; ++P)
          for (long Q = 0; Q < NQ_loc; ++Q) {
            if (selection and not (*selection)(P0 + P, Q0 + Q)) continue;
            W_loc(it, 0, P, Q) += N_q * (D(P, Q) - F_t * h_P(P0 + P) * std::conj(h_P(Q0 + Q)));
          }
      }
    }

  } // solvers
} // methods

#endif // COQUI_SCREENED_HEAD_HPP
