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

#include "catch2/catch.hpp"

#include "configuration.hpp"
#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"
#include "mpi3/shared_communicator.hpp"

#include "utilities/test_common.hpp"

#include "nda/nda.hpp"
#include "nda/h5.hpp"

#include "utilities/mpi_context.h"
#include "mean_field/MF.hpp"
#include "mean_field/mf_utils.hpp"
#include "methods/SCF/scf_common.hpp"
#include "methods/SCF/simple_dyson.h"
#include "methods/SCF/lr_dyson.hpp"
#include "hamiltonian/pseudo/pseudopot.h"

namespace lr_dyson_tests {

  using utils::mpi_context_t;
  using utils::VALUE_EQUAL;
  using utils::ARRAY_EQUAL;
  namespace mpi3 = boost::mpi3;
  using namespace methods;

  TEST_CASE("lr_dyson_init", "[methods_scf]") {
    auto& context = utils::make_unit_test_mpi_context();
    std::string source_path = PROJECT_SOURCE_DIR;
    std::string filepath = source_path + "/tests/unit_test_files/pyscf/si_kp222_krhf/";

    double beta = 1000;
    double wmax = 1.2;
    auto mf = mf::make_MF(context, mf::pyscf_source, filepath, "pyscf");
    imag_axes_ft::IAFT ft(beta, wmax, imag_axes_ft::ir_basis);
    simple_dyson dyson(std::addressof(mf), std::addressof(ft));

    // Test with q = 0 (Gamma point)
    nda::array<double, 1> q_vec{0.0, 0.0, 0.0};
    lr_dyson lr_dys(dyson, q_vec);

    // Check that k+q mapping is identity for q=0
    CHECK(lr_dys.is_q_gamma() == true);
    auto kpq_map = lr_dys.kpq_map();
    for (int ik = 0; ik < mf.nkpts(); ++ik) {
      CHECK(kpq_map(ik) == ik);
    }
    context->comm.barrier();
  }

  TEST_CASE("lr_dyson_fixed_sigma_q0", "[methods_scf]") {
    /**
     * Test LR Dyson equation: ΔG = G @ ΔH0 @ G for q=0
     *
     * Validation: Compare with finite difference:
     *   ΔG_fd = (G[H0+ε·ΔH0] - G[H0-ε·ΔH0]) / (2ε)
     */
    auto& context = utils::make_unit_test_mpi_context();
    std::string source_path = PROJECT_SOURCE_DIR;
    std::string filepath = source_path + "/tests/unit_test_files/pyscf/si_kp222_krhf/";

    double beta = 100;  // Lower beta for faster test
    double wmax = 4.0;
    auto mf = mf::make_MF(context, mf::pyscf_source, filepath, "pyscf");
    imag_axes_ft::IAFT ft(beta, wmax, imag_axes_ft::ir_basis);

    int ns = mf.nspin();
    int nk = mf.nkpts_ibz();
    int nb = mf.nbnd();
    int nt = ft.nt_f();

    // Create simple_dyson and lr_dyson
    simple_dyson dyson(std::addressof(mf), std::addressof(ft));
    nda::array<double, 1> q_vec{0.0, 0.0, 0.0};
    lr_dyson lr_dys(dyson, q_vec);

    // Create shared arrays
    sArray_t<Array_view_4D_t> F(math::shm::make_shared_array<Array_view_4D_t>(
        *context, {ns, nk, nb, nb}));
    sArray_t<Array_view_5D_t> G(math::shm::make_shared_array<Array_view_5D_t>(
        *context, {nt, ns, nk, nb, nb}));
    sArray_t<Array_view_5D_t> Sigma(math::shm::make_shared_array<Array_view_5D_t>(
        *context, {nt, ns, nk, nb, nb}));
    sArray_t<Array_view_4D_t> Dm(math::shm::make_shared_array<Array_view_4D_t>(
        *context, {ns, nk, nb, nb}));
    sArray_t<Array_view_4D_t> DeltaH0(math::shm::make_shared_array<Array_view_4D_t>(
        *context, {ns, nk, nb, nb}));
    sArray_t<Array_view_5D_t> DeltaG(math::shm::make_shared_array<Array_view_5D_t>(
        *context, {nt, ns, nk, nb, nb}));
    sArray_t<Array_view_4D_t> DeltaDm(math::shm::make_shared_array<Array_view_4D_t>(
        *context, {ns, nk, nb, nb}));

    // Initialize F (Fock matrix from non-interacting system)
    hamilt::pseudopot psp(mf);
    hamilt::set_fock(mf, std::addressof(psp), F, true);

    // Get converged G at mu=0 with zero self-energy
    if (context->node_comm.root()) {
      Sigma.local()() = 0.0;
    }
    context->comm.barrier();

    double mu = update_mu(0.0, dyson, mf, ft, F, Sigma);
    auto sG_wskij = math::shm::make_shared_array<Array_view_5D_t>(*context, {ft.nw_f(), ns, nk, nb, nb});
    update_G(dyson, mf, ft, Dm, G, F, Sigma, mu, true, &sG_wskij);
    context->comm.barrier();

    // Create a random Hermitian perturbation
    if (context->node_comm.root()) {
      std::srand(42);
      auto DH0_loc = DeltaH0.local();
      for (int is = 0; is < ns; ++is) {
        for (int ik = 0; ik < nk; ++ik) {
          for (int i = 0; i < nb; ++i) {
            for (int j = 0; j <= i; ++j) {
              double re = 0.01 * (std::rand() / double(RAND_MAX) - 0.5);
              double im = (i == j) ? 0.0 : 0.01 * (std::rand() / double(RAND_MAX) - 0.5);
              DH0_loc(is, ik, i, j) = ComplexType(re, im);
              DH0_loc(is, ik, j, i) = ComplexType(re, -im);
            }
          }
        }
      }
    }
    context->comm.barrier();

    // Create zero ΔF for LR Dyson call (no ΔΣ)
    sArray_t<Array_view_4D_t> DeltaF(math::shm::make_shared_array<Array_view_4D_t>(
        *context, {ns, nk, nb, nb}));
    if (context->node_comm.root()) {
      DeltaF.local() = ComplexType(0.0);
    }
    context->comm.barrier();

    // Pass the exact Dyson G(iω) kept by update_G to lr_dyson before solving
    lr_dys.set_cached_G_omega(&sG_wskij, false);

    // Compute ΔG using LR Dyson (no ΔΣ, fix_density=false)
    lr_dys.solve_lr_dyson(DeltaDm, DeltaH0.local(), DeltaF,
                          static_cast<const sArray_t<Array_view_5D_t>*>(nullptr), false);
    lr_dys.materialize_DeltaG_tau(DeltaG);
    context->comm.barrier();

    // Compute ΔG using finite difference
    double eps = 1e-5;
    sArray_t<Array_view_5D_t> G_plus(math::shm::make_shared_array<Array_view_5D_t>(
        *context, {nt, ns, nk, nb, nb}));
    sArray_t<Array_view_5D_t> G_minus(math::shm::make_shared_array<Array_view_5D_t>(
        *context, {nt, ns, nk, nb, nb}));
    sArray_t<Array_view_4D_t> Dm_tmp(math::shm::make_shared_array<Array_view_4D_t>(
        *context, {ns, nk, nb, nb}));

    // G[H0 + eps*DeltaH0]
    {
      // Temporarily modify H0
      auto H0_orig = dyson.sH0_skij().local();
      auto DH0_loc = DeltaH0.local();
      if (context->node_comm.root()) {
        for (int is = 0; is < ns; ++is) {
          for (int ik = 0; ik < nk; ++ik) {
            for (int i = 0; i < nb; ++i) {
              for (int j = 0; j < nb; ++j) {
                H0_orig(is, ik, i, j) += eps * DH0_loc(is, ik, i, j);
              }
            }
          }
        }
      }
      context->comm.barrier();

      update_G(dyson, mf, ft, Dm_tmp, G_plus, F, Sigma, mu, true);

      // Restore H0
      if (context->node_comm.root()) {
        for (int is = 0; is < ns; ++is) {
          for (int ik = 0; ik < nk; ++ik) {
            for (int i = 0; i < nb; ++i) {
              for (int j = 0; j < nb; ++j) {
                H0_orig(is, ik, i, j) -= eps * DH0_loc(is, ik, i, j);
              }
            }
          }
        }
      }
      context->comm.barrier();
    }

    // G[H0 - eps*DeltaH0]
    {
      auto H0_orig = dyson.sH0_skij().local();
      auto DH0_loc = DeltaH0.local();
      if (context->node_comm.root()) {
        for (int is = 0; is < ns; ++is) {
          for (int ik = 0; ik < nk; ++ik) {
            for (int i = 0; i < nb; ++i) {
              for (int j = 0; j < nb; ++j) {
                H0_orig(is, ik, i, j) -= eps * DH0_loc(is, ik, i, j);
              }
            }
          }
        }
      }
      context->comm.barrier();

      update_G(dyson, mf, ft, Dm_tmp, G_minus, F, Sigma, mu, true);

      // Restore H0
      if (context->node_comm.root()) {
        for (int is = 0; is < ns; ++is) {
          for (int ik = 0; ik < nk; ++ik) {
            for (int i = 0; i < nb; ++i) {
              for (int j = 0; j < nb; ++j) {
                H0_orig(is, ik, i, j) += eps * DH0_loc(is, ik, i, j);
              }
            }
          }
        }
      }
      context->comm.barrier();
    }

    // Compute finite difference: (G_plus - G_minus) / (2*eps)
    double max_error = 0.0;
    double max_DeltaG = 0.0;
    if (context->node_comm.root()) {
      auto DG_lr = DeltaG.local();
      auto Gp = G_plus.local();
      auto Gm = G_minus.local();

      for (int it = 0; it < nt; ++it) {
        for (int is = 0; is < ns; ++is) {
          for (int ik = 0; ik < nk; ++ik) {
            for (int i = 0; i < nb; ++i) {
              for (int j = 0; j < nb; ++j) {
                ComplexType DG_fd = (Gp(it, is, ik, i, j) - Gm(it, is, ik, i, j)) / (2.0 * eps);
                ComplexType diff = DG_lr(it, is, ik, i, j) - DG_fd;
                max_error = std::max(max_error, std::abs(diff));
                max_DeltaG = std::max(max_DeltaG, std::abs(DG_lr(it, is, ik, i, j)));
              }
            }
          }
        }
      }
    }
    context->comm.barrier();

    // Broadcast max_error to all processes
    context->comm.broadcast_value(max_error, 0);
    context->comm.broadcast_value(max_DeltaG, 0);

    // Check that error is small (should be O(eps^2) for central difference)
    double rel_error = max_error / (max_DeltaG + 1e-15);
    INFO("Max |ΔG_lr - ΔG_fd| = " << max_error);
    INFO("Max |ΔG_lr| = " << max_DeltaG);
    INFO("Relative error = " << rel_error);
    CHECK(max_error < 1e-4);  // Should be much smaller due to O(eps^2)
    CHECK(rel_error < 1e-3);
    context->comm.barrier();
  }

  TEST_CASE("lr_dyson_dm_hermiticity_q0", "[methods_scf]") {
    /**
     * ΔDm must be Hermitian for a Hermitian ΔH0, whatever processor grid the LR
     * Dyson equation picks.
     *
     * The grid splits the band axes of ΔG (np_i > 1) whenever the (ω, k) pools
     * cannot absorb the rank count; each rank then owns only a block of ΔG, and
     * storing the full nbnd x nbnd product into that block instead of the rank's
     * own slice leaves ΔDm ~100% non-Hermitian. That path is NOT reachable here:
     * this system has nbnd = 8, which caps np_i, and nk_ibz = 8 absorbs every
     * leftover rank at unit-test rank counts (the grid logged below is always
     * (np,1,1,1,1)). Band-distributed coverage therefore needs a larger system
     * and a rank count the pools cannot absorb.
     */
    auto& context = utils::make_unit_test_mpi_context();
    std::string source_path = PROJECT_SOURCE_DIR;
    std::string filepath = source_path + "/tests/unit_test_files/pyscf/si_kp222_krhf/";

    double beta = 100;
    double wmax = 4.0;
    auto mf = mf::make_MF(context, mf::pyscf_source, filepath, "pyscf");
    imag_axes_ft::IAFT ft(beta, wmax, imag_axes_ft::ir_basis);

    int ns = mf.nspin();
    int nk = mf.nkpts_ibz();
    int nb = mf.nbnd();
    int nt = ft.nt_f();

    // Report the grid the LR Dyson equation will use, so it is visible whether
    // this rank count actually exercises the band-distributed path. Queried from
    // the helper the solver itself allocates with, not re-derived here.
    {
      auto [pg, bs] = lr_dyson_omega_pgrid(context->comm.size(), ft.nw_f(), nk, nb);
      app_log(2, "lr_dyson_dm_hermiticity_q0: nw = {}, nk_ibz = {}, nbnd = {}, "
                 "LR pgrid (w,s,k,i,j) = ({},{},{},{},{}), band bsize = {}",
              ft.nw_f(), nk, nb, pg[0], pg[1], pg[2], pg[3], pg[4], bs[3]);
    }

    simple_dyson dyson(std::addressof(mf), std::addressof(ft));
    nda::array<double, 1> q_vec{0.0, 0.0, 0.0};
    lr_dyson lr_dys(dyson, q_vec);

    sArray_t<Array_view_4D_t> F(math::shm::make_shared_array<Array_view_4D_t>(
        *context, {ns, nk, nb, nb}));
    sArray_t<Array_view_5D_t> G(math::shm::make_shared_array<Array_view_5D_t>(
        *context, {nt, ns, nk, nb, nb}));
    sArray_t<Array_view_5D_t> Sigma(math::shm::make_shared_array<Array_view_5D_t>(
        *context, {nt, ns, nk, nb, nb}));
    sArray_t<Array_view_4D_t> Dm(math::shm::make_shared_array<Array_view_4D_t>(
        *context, {ns, nk, nb, nb}));
    sArray_t<Array_view_4D_t> DeltaH0(math::shm::make_shared_array<Array_view_4D_t>(
        *context, {ns, nk, nb, nb}));
    sArray_t<Array_view_4D_t> DeltaF(math::shm::make_shared_array<Array_view_4D_t>(
        *context, {ns, nk, nb, nb}));
    sArray_t<Array_view_5D_t> DeltaG(math::shm::make_shared_array<Array_view_5D_t>(
        *context, {nt, ns, nk, nb, nb}));
    sArray_t<Array_view_4D_t> DeltaDm(math::shm::make_shared_array<Array_view_4D_t>(
        *context, {ns, nk, nb, nb}));

    hamilt::pseudopot psp(mf);
    hamilt::set_fock(mf, std::addressof(psp), F, true);

    if (context->node_comm.root()) Sigma.local()() = 0.0;
    context->comm.barrier();

    double mu = update_mu(0.0, dyson, mf, ft, F, Sigma);
    auto sG_wskij = math::shm::make_shared_array<Array_view_5D_t>(*context, {ft.nw_f(), ns, nk, nb, nb});
    update_G(dyson, mf, ft, Dm, G, F, Sigma, mu, true, &sG_wskij);
    context->comm.barrier();

    // Hermitian ΔH0, zero ΔF
    if (context->node_comm.root()) {
      std::srand(42);
      auto DH0_loc = DeltaH0.local();
      DeltaF.local() = ComplexType(0.0);
      for (int is = 0; is < ns; ++is) {
        for (int ik = 0; ik < nk; ++ik) {
          for (int i = 0; i < nb; ++i) {
            for (int j = 0; j <= i; ++j) {
              double re = 0.01 * (std::rand() / double(RAND_MAX) - 0.5);
              double im = (i == j) ? 0.0 : 0.01 * (std::rand() / double(RAND_MAX) - 0.5);
              DH0_loc(is, ik, i, j) = ComplexType(re, im);
              DH0_loc(is, ik, j, i) = ComplexType(re, -im);
            }
          }
        }
      }
    }
    context->comm.barrier();

    lr_dys.set_cached_G_omega(&sG_wskij, false);
    lr_dys.solve_lr_dyson(DeltaDm, DeltaH0.local(), DeltaF,
                          static_cast<const sArray_t<Array_view_5D_t>*>(nullptr), false);
    lr_dys.materialize_DeltaG_tau(DeltaG);
    context->comm.barrier();

    double nonherm = 0.0, max_dDm = 0.0, dm_err = 0.0;
    if (context->node_comm.root()) {
      auto dDm = DeltaDm.local();
      for (int is = 0; is < ns; ++is) {
        for (int ik = 0; ik < nk; ++ik) {
          for (int i = 0; i < nb; ++i) {
            for (int j = 0; j < nb; ++j) {
              nonherm = std::max(nonherm,
                                 std::abs(dDm(is, ik, i, j) - std::conj(dDm(is, ik, j, i))));
              max_dDm = std::max(max_dDm, std::abs(dDm(is, ik, i, j)));
            }
          }
        }
      }

      // ΔDm is built from the *distributed* ΔG(τ), on a 4-D processor grid asserted
      // to reproduce the 5-D grid's rank->(k, i, j) block map. Recompute it from the
      // gathered ΔG instead, where no such correspondence is involved: a mismatch in
      // that map would land whole blocks on the wrong rank, which the reduction in
      // gather_to_shm would silently accept.
      nda::array<ComplexType, 4> DeltaDm_ref(ns, nk, nb, nb);
      ft.tau_to_beta(DeltaG.local(), DeltaDm_ref);
      DeltaDm_ref *= -1.0;
      auto Abs = nda::map([](ComplexType _x_) { return std::abs(_x_); });
      nda::array<RealType, 4> res_abs(ns, nk, nb, nb);
      res_abs = Abs(DeltaDm_ref - dDm);
      dm_err = nda::max_element(res_abs);
    }
    context->comm.broadcast_value(nonherm, 0);
    context->comm.broadcast_value(max_dDm, 0);
    context->comm.broadcast_value(dm_err, 0);

    INFO("max |ΔDm| = " << max_dDm);
    INFO("max |ΔDm - ΔDm^H| = " << nonherm);
    INFO("max |ΔDm + ΔG(β⁻)| = " << dm_err);
    CHECK(max_dDm > 1e-12);  // a zero ΔDm would make the check vacuous
    CHECK(nonherm / (max_dDm + 1e-15) < 1e-8);
    CHECK(dm_err / (max_dDm + 1e-15) < 1e-12);
    context->comm.barrier();
  }

  TEST_CASE("lr_dyson_dm_only_vs_full", "[methods_scf]") {
    /**
     * solve_lr_dyson_dm_only against the ΔDm of solve_lr_dyson on the same RHS:
     * (a) X = ΔH0 + ΔF, (b) X = ΔH0 + ΔF + ΔΣ, with the ΔΣ part handed in as the
     * source ΔDm of a solve_lr_dyson with ΔΣ alone, (c) both with fix_density at
     * q = Γ. The two share G(iω) but not the ΔG(iω) → ΔG(τ) → ΔDm route, so they
     * agree to round-off.
     *
     * The (block, ω) pairs of the dm_only pass are dealt out in contiguous runs, and a block is cut
     * between ranks unless the run length is a multiple of nw (8 blocks at 8 ranks: never cut; at 16
     * ranks every block is cut in two). The case is therefore also run on sub-communicators of 3 and
     * 5 ranks, on one node and on two synthetic nodes, where the cut blocks are combined within a
     * node and between nodes.
     */
    auto check_dm_only = [](std::shared_ptr<mpi_context_t<mpi3::communicator>> context) {
      std::string source_path = PROJECT_SOURCE_DIR;
      std::string filepath = source_path + "/tests/unit_test_files/pyscf/si_kp222_krhf/";

      double beta = 100;
      double wmax = 4.0;
      auto mf = mf::make_MF(context, mf::pyscf_source, filepath, "pyscf");
      imag_axes_ft::IAFT ft(beta, wmax, imag_axes_ft::ir_basis);

      int ns = mf.nspin();
      int nk = mf.nkpts_ibz();
      int nb = mf.nbnd();
      int nt = ft.nt_f();
      {
        auto [pg, bs] = lr_dyson_omega_pgrid(context->comm.size(), ft.nw_f(), nk, nb);
        app_log(2, "lr_dyson_dm_only_vs_full: nw = {}, nk_ibz = {}, nbnd = {}, "
                   "LR pgrid (w,s,k,i,j) = ({},{},{},{},{})",
                ft.nw_f(), nk, nb, pg[0], pg[1], pg[2], pg[3], pg[4]);
      }

      simple_dyson dyson(std::addressof(mf), std::addressof(ft));
      auto make4 = [&]() {
        return math::shm::make_shared_array<Array_view_4D_t>(*context, {ns, nk, nb, nb});
      };
      auto make5 = [&]() {
        return math::shm::make_shared_array<Array_view_5D_t>(*context, {nt, ns, nk, nb, nb});
      };
      sArray_t<Array_view_4D_t> F(make4()), Dm(make4()), DeltaH0(make4()), DeltaF(make4());
      sArray_t<Array_view_4D_t> Dm_full(make4()), Dm_only(make4()), Dm_src(make4());
      sArray_t<Array_view_4D_t> Zero(make4());
      Zero.set_zero();
      sArray_t<Array_view_5D_t> G(make5()), Sigma(make5()), DeltaSigma(make5());

      hamilt::pseudopot psp(mf);
      hamilt::set_fock(mf, std::addressof(psp), F, true);
      if (context->node_comm.root()) Sigma.local()() = 0.0;
      context->comm.barrier();
      double mu = update_mu(0.0, dyson, mf, ft, F, Sigma);
      auto sG_wskij = math::shm::make_shared_array<Array_view_5D_t>(*context, {ft.nw_f(), ns, nk, nb, nb});
      update_G(dyson, mf, ft, Dm, G, F, Sigma, mu, true, &sG_wskij);
      context->comm.barrier();

      if (context->node_comm.root()) {
        std::srand(7);
        auto rnd = []() { return 0.01 * (std::rand() / double(RAND_MAX) - 0.5); };
        // Hermitian in the band indices, ΔΣ at every τ.
        auto fill = [&](auto&& A) {
          for (int is = 0; is < ns; ++is)
            for (int ik = 0; ik < nk; ++ik)
              for (int i = 0; i < nb; ++i)
                for (int j = 0; j <= i; ++j) {
                  double re = rnd(), im = (i == j) ? 0.0 : rnd();
                  A(is, ik, i, j) = ComplexType(re, im);
                  A(is, ik, j, i) = ComplexType(re, -im);
                }
        };
        fill(DeltaH0.local());
        fill(DeltaF.local());
        for (int it = 0; it < nt; ++it) fill(DeltaSigma.local()(it, nda::ellipsis{}));
      }
      context->comm.barrier();

      auto fro = [](auto const& a, auto const& b, double sb) {
        double d = 0.0;
        for (long n = 0; n < a.size(); ++n) d += std::norm(a.data()[n] - sb * b.data()[n]);
        return std::sqrt(d);
      };
      auto norm = [&](auto const& a) { return fro(a, a, 0.0); };
      auto rel = [&](auto const& a, auto const& b) { return fro(a, b, 1.0) / norm(b); };

      for (auto q : {std::array<double, 3>{0.0, 0.0, 0.0}, std::array<double, 3>{0.5, 0.0, 0.0}}) {
        nda::array<double, 1> q_vec{q[0], q[1], q[2]};
        lr_dyson lr_dys(dyson, q_vec);
        lr_dys.set_cached_G_omega(&sG_wskij, lr_dys.is_q_gamma());

        for (bool fd : {false, true}) {
          if (fd and not lr_dys.is_q_gamma()) continue;
          for (bool with_sigma : {false, true}) {
            const sArray_t<Array_view_5D_t>* pS = with_sigma ? &DeltaSigma : nullptr;
            ComplexType mu_full = lr_dys.solve_lr_dyson(Dm_full, DeltaH0.local(), DeltaF, pS, fd);
            if (with_sigma) lr_dys.solve_lr_dyson(Dm_src, /*DeltaH0_skij=*/std::nullopt, Zero, &DeltaSigma, false);
            ComplexType mu_only = lr_dys.solve_lr_dyson_dm_only(Dm_only, DeltaH0.local(), DeltaF,
                                                           with_sigma ? &Dm_src : nullptr, fd);
            context->comm.barrier();
            double err = rel(Dm_only.local(), Dm_full.local());
            app_log(2, "[TEST] dm_only vs full: q = ({},{},{}) fix_density = {} ΔΣ = {}: "
                       "rel ΔDm = {:.3e}, Δμ = {:.6e}, |ΔΔμ| = {:.3e}",
                    q[0], q[1], q[2], fd, with_sigma, err, mu_full.real(), std::abs(mu_only - mu_full));
            INFO("q = (" << q[0] << "," << q[1] << "," << q[2] << ") fd = " << fd
                 << " sigma = " << with_sigma);
            CHECK(norm(Dm_full.local()) > 1e-8);
            CHECK(err < 1e-12);
            // Δμ = −ΔN(0)/(dN/dμ), and ΔN(0) is a small trace of ΔDm: compare in ΔN,
            // against the size of ΔDm.
            if (fd)
              CHECK(std::abs(mu_only - mu_full) * std::abs(lr_dys.dN_dmu()) <
                    1e-12 * norm(Dm_full.local()));
          }
        }
      }
      context->comm.barrier();
    };

    auto& world_context = utils::make_unit_test_mpi_context();
    check_dm_only(world_context);
    auto& world = world_context->comm;
    for (int n_active : {3, 5})
      for (int n_nodes : {1, 2}) {
        if (world.size() < n_active) continue;
        // Ranks 0..n_active-1 form the sub-communicator, the others skip the case
        mpi3::communicator sub = world.split(world.rank() < n_active ? 0 : mpi3::undefined, world.rank());
        if (world.rank() >= n_active) continue;
        // n_nodes synthetic nodes of contiguous ranks inside the shared-memory node of the sub-communicator
        auto phys = sub.split_shared();
        auto node = phys.split(sub.rank() * n_nodes / sub.size(), sub.rank());
        auto inter = sub.split(node.rank(), sub.rank());
        check_dm_only(std::make_shared<mpi_context_t<mpi3::communicator>>(std::move(sub), std::move(node), std::move(inter)));
      }
    world.barrier();
  }

  TEST_CASE("lr_dyson_fix_density_complex_source", "[methods_scf]") {
    /**
     * fix_density at q = Γ with a non-Hermitian source X = X_H + i X_A (X_H, X_A Hermitian):
     * solve_lr_dyson is C-linear in the source, so Δμ(X) = Δμ(X_H) + i Δμ(X_A) and
     * ΔDm(X) = ΔDm(X_H) + i ΔDm(X_A), and ΔN(X) = 0 with the complex Δμ. The shifts 0.05 S and 0.03 S
     * make Δμ(X_H) and Δμ(X_A) nonzero, so a real Δμ (Re ΔN only) fails the Im parts.
     */
    auto& context = utils::make_unit_test_mpi_context();
    std::string source_path = PROJECT_SOURCE_DIR;
    std::string filepath = source_path + "/tests/unit_test_files/pyscf/si_kp222_krhf/";

    auto mf = mf::make_MF(context, mf::pyscf_source, filepath, "pyscf");
    imag_axes_ft::IAFT ft(100.0, 4.0, imag_axes_ft::ir_basis);
    int ns = mf.nspin();
    int nk = mf.nkpts_ibz();
    int nb = mf.nbnd();
    int nt = ft.nt_f();

    simple_dyson dyson(std::addressof(mf), std::addressof(ft));
    auto make4 = [&]() {
      return math::shm::make_shared_array<Array_view_4D_t>(*context, {ns, nk, nb, nb});
    };
    auto make5 = [&]() {
      return math::shm::make_shared_array<Array_view_5D_t>(*context, {nt, ns, nk, nb, nb});
    };
    sArray_t<Array_view_4D_t> F(make4()), Dm(make4()), Zero(make4());
    sArray_t<Array_view_4D_t> X_H(make4()), X_A(make4()), X(make4());
    sArray_t<Array_view_4D_t> Dm_H(make4()), Dm_A(make4()), Dm_X(make4());
    Zero.set_zero();
    sArray_t<Array_view_5D_t> G(make5()), Sigma(make5());

    hamilt::pseudopot psp(mf);
    hamilt::set_fock(mf, std::addressof(psp), F, true);
    if (context->node_comm.root()) Sigma.local()() = 0.0;
    context->comm.barrier();
    double mu = update_mu(0.0, dyson, mf, ft, F, Sigma);
    auto sG_wskij = math::shm::make_shared_array<Array_view_5D_t>(*context, {ft.nw_f(), ns, nk, nb, nb});
    update_G(dyson, mf, ft, Dm, G, F, Sigma, mu, true, &sG_wskij);
    context->comm.barrier();

    // X_H = random Hermitian + 0.05 S, X_A = random Hermitian + 0.03 S, X = X_H + i X_A
    if (context->node_comm.root()) {
      std::srand(11);
      auto rnd = []() { return 0.01 * (std::rand() / double(RAND_MAX) - 0.5); };
      auto S_loc = dyson.sS_skij().local();
      auto fill = [&](auto&& A, double shift) {
        for (int is = 0; is < ns; ++is)
          for (int ik = 0; ik < nk; ++ik)
            for (int i = 0; i < nb; ++i)
              for (int j = 0; j <= i; ++j) {
                double re = rnd(), im = (i == j) ? 0.0 : rnd();
                A(is, ik, i, j) = ComplexType(re, im);
                A(is, ik, j, i) = ComplexType(re, -im);
              }
        A += shift * S_loc;
      };
      fill(X_H.local(), 0.05);
      fill(X_A.local(), 0.03);
      X.local() = X_H.local() + ComplexType(0.0, 1.0) * X_A.local();
    }
    context->comm.barrier();

    nda::array<double, 1> q_vec{0.0, 0.0, 0.0};
    lr_dyson lr_dys(dyson, q_vec);
    lr_dys.set_cached_G_omega(&sG_wskij, true);

    ComplexType mu_H = lr_dys.solve_lr_dyson(Dm_H, X_H.local(), Zero, static_cast<const sArray_t<Array_view_5D_t>*>(nullptr), true);
    ComplexType mu_A = lr_dys.solve_lr_dyson(Dm_A, X_A.local(), Zero, static_cast<const sArray_t<Array_view_5D_t>*>(nullptr), true);
    ComplexType mu_X = lr_dys.solve_lr_dyson(Dm_X, X.local(), Zero, static_cast<const sArray_t<Array_view_5D_t>*>(nullptr), true);
    context->comm.barrier();

    auto fro = [](auto const& a, auto const& b, ComplexType cb) {
      double d = 0.0;
      for (long n = 0; n < a.size(); ++n) d += std::norm(a.data()[n] - cb * b.data()[n]);
      return std::sqrt(d);
    };
    // ΔDm(X) - (ΔDm_H + i ΔDm_A), relative to ΔDm(X)
    nda::array<ComplexType, 4> Dm_comb = Dm_H.local() + ComplexType(0.0, 1.0) * Dm_A.local();
    double err_Dm = fro(Dm_X.local(), Dm_comb, 1.0) / fro(Dm_X.local(), Dm_X.local(), 0.0);
    ComplexType mu_comb = mu_H + ComplexType(0.0, 1.0) * mu_A;
    // ΔN(X) against the size of its terms spin Σ_k w_k ||S ΔDm(k)||_F
    double N_scale = 0.0;
    {
      auto k_weight = mf.k_weight();
      auto S_loc = dyson.sS_skij().local();
      double spin_factor = (ns == 1 && mf.npol() == 1) ? 2.0 : 1.0;
      nda::matrix<ComplexType> buf(nb, nb);
      for (int is = 0; is < ns; ++is)
        for (int ik = 0; ik < nk; ++ik) {
          nda::blas::gemm(ComplexType(1.0), S_loc(is, ik, nda::range::all, nda::range::all),
                          Dm_X.local()(is, ik, nda::range::all, nda::range::all), ComplexType(0.0), buf);
          N_scale += spin_factor * k_weight(ik) * fro(buf, buf, 0.0);
        }
    }
    double dN_X = std::abs(lr_dys.compute_lr_Nelec(Dm_X));
    // Δμ = -ΔN_0/κ comes from a trace of ΔDm that cancels against the size N_scale of its terms, so its
    // round-off is compared in ΔN = κ·δΔμ against N_scale
    double err_mu = std::abs(mu_X - mu_comb) * std::abs(lr_dys.dN_dmu()) / N_scale;
    app_log(2, "[TEST] fix_density complex source: Δμ_H = {:.6e} {:+.6e}i, Δμ_A = {:.6e} {:+.6e}i, "
               "Δμ_X = {:.6e} {:+.6e}i; rel ΔDm = {:.3e}, κ|δΔμ|/scale = {:.3e}, |ΔN(X)|/scale = {:.3e}",
            mu_H.real(), mu_H.imag(), mu_A.real(), mu_A.imag(), mu_X.real(), mu_X.imag(),
            err_Dm, err_mu, dN_X / N_scale);
    CHECK(std::abs(mu_A) > 1e-3);   // the 0.03 S shift makes Δμ_A nonzero, so Im Δμ_X is tested
    CHECK(err_Dm < 1e-12);
    CHECK(err_mu < 1e-11);
    CHECK(dN_X / N_scale < 1e-11);
    context->comm.barrier();
  }

  TEST_CASE("lr_dyson_omega_pgrid_no_band_split", "[methods_scf]") {
    /**
     * lr_dyson_omega_pgrid is a pure function, so the rank counts and system sizes
     * that matter in production can be checked without running on them — which is
     * the only way to cover them, since the band-split path is unreachable at
     * unit-test rank counts (see lr_dyson_dm_hermiticity_q0 above).
     *
     * A split band axis makes ΔΣ unusable and LR-GW aborts, so whenever some
     * nwpools*nkpools == nproc exists with nwpools <= nw and nkpools <= nk, the
     * grid must use it. nw = 40 at 960 ranks is the case that regressed: ω
     * saturates at 40, k takes 12 of the remaining 24, and 2 ranks hit the bands.
     */
    auto has_factorisation = [](long nproc, long nw, long nk) {
      for (long a = 1; a <= std::min(nproc, nw); ++a)
        if (nproc % a == 0 and nproc / a <= nk) return true;
      return false;
    };

    for (long nw : {40L, 72L}) {
      for (long nk : {8L, 64L}) {
        for (long nproc : {1L, 2L, 8L, 12L, 64L, 192L, 384L, 768L, 960L, 1920L}) {
          auto [pgrid, bsize] = methods::lr_dyson_omega_pgrid(nproc, nw, nk, 130);
          INFO("nproc=" << nproc << " nw=" << nw << " nk=" << nk << " -> ("
               << pgrid[0] << "," << pgrid[1] << "," << pgrid[2] << ","
               << pgrid[3] << "," << pgrid[4] << ")");

          // The grid must always cover exactly the rank count.
          CHECK(pgrid[0] * pgrid[1] * pgrid[2] * pgrid[3] * pgrid[4] == nproc);
          // Pools can never exceed the axis they divide.
          CHECK(pgrid[0] <= nw);
          CHECK(pgrid[2] <= nk);
          CHECK(bsize[3] >= 1);
          CHECK(bsize[4] >= 1);

          if (has_factorisation(nproc, nw, nk)) {
            CHECK(pgrid[3] * pgrid[4] == 1);   // bands undivided => LR-GW usable
          }
        }
      }
    }
  }

  TEST_CASE("lr_dyson_omega_pgrid_tie_break", "[methods_scf]") {
    /**
     * The cost model ceil(nw/nwpools) * ceil(nk/nkpools) cannot separate every
     * factorisation: nw = 40, nk = 64 at 960 ranks admits both (15, 64) and (40, 24)
     * at max per-rank work 3. The tie is broken towards more k pools so that the
     * ΔG(iω) redistribute, whose target grid maximises k pools first, keeps its
     * all-to-all inside one k column. Pinned here because nothing downstream fails
     * if it silently flips — it only gets slower.
     */
    auto [pgrid, bsize] = methods::lr_dyson_omega_pgrid(960, 40, 64, 130);
    CHECK(pgrid[0] == 15);
    CHECK(pgrid[2] == 64);
    CHECK(pgrid[3] * pgrid[4] == 1);

    auto [pgrid2, bsize2] = methods::lr_dyson_omega_pgrid(1920, 40, 64, 130);
    CHECK(pgrid2[0] == 30);
    CHECK(pgrid2[2] == 64);
    CHECK(pgrid2[3] * pgrid2[4] == 1);
  }

  TEST_CASE("lr_dyson_dN_dmu_q0", "[methods_scf]") {
    /**
     * dN/dmu is taken from the Delta_mu response of the LR solution:
     *   dN/dmu = spin * sum_k w_k Tr[S(k) . (dDeltaDm/dDelta_mu)(k)],
     * with dDeltaDm/dDelta_mu produced by one Dyson pass at X = -S.
     *
     * Validation: the independent closed form in frequency space,
     *   dN/dmu = spin * sum_k w_k Tr[S . (G.S.G)(beta-)],
     * evaluated here per k with a serial FT. The two share no code path: the
     * solver route goes through the distributed Dyson kernel, the distributed
     * w_to_tau/tau_to_beta and a gather; this one is a local loop.
     */
    auto& context = utils::make_unit_test_mpi_context();
    std::string source_path = PROJECT_SOURCE_DIR;
    std::string filepath = source_path + "/tests/unit_test_files/pyscf/si_kp222_krhf/";

    double beta = 100;
    double wmax = 4.0;
    auto mf = mf::make_MF(context, mf::pyscf_source, filepath, "pyscf");
    imag_axes_ft::IAFT ft(beta, wmax, imag_axes_ft::ir_basis);

    int ns = mf.nspin();
    int nk = mf.nkpts_ibz();
    int nb = mf.nbnd();
    int nt = ft.nt_f();
    int nw = ft.nw_f();

    simple_dyson dyson(std::addressof(mf), std::addressof(ft));
    nda::array<double, 1> q_vec{0.0, 0.0, 0.0};
    lr_dyson lr_dys(dyson, q_vec);

    sArray_t<Array_view_4D_t> F(math::shm::make_shared_array<Array_view_4D_t>(
        *context, {ns, nk, nb, nb}));
    sArray_t<Array_view_5D_t> G(math::shm::make_shared_array<Array_view_5D_t>(
        *context, {nt, ns, nk, nb, nb}));
    sArray_t<Array_view_5D_t> Sigma(math::shm::make_shared_array<Array_view_5D_t>(
        *context, {nt, ns, nk, nb, nb}));
    sArray_t<Array_view_4D_t> Dm(math::shm::make_shared_array<Array_view_4D_t>(
        *context, {ns, nk, nb, nb}));

    hamilt::pseudopot psp(mf);
    hamilt::set_fock(mf, std::addressof(psp), F, true);
    if (context->node_comm.root()) Sigma.local()() = 0.0;
    context->comm.barrier();

    double mu = update_mu(0.0, dyson, mf, ft, F, Sigma);
    auto sG_wskij = math::shm::make_shared_array<Array_view_5D_t>(*context, {ft.nw_f(), ns, nk, nb, nb});
    update_G(dyson, mf, ft, Dm, G, F, Sigma, mu, true, &sG_wskij);
    context->comm.barrier();

    // --- under test: dN/dmu from the Delta_mu response ---
    lr_dys.set_cached_G_omega(&sG_wskij, true);
    double dN_dmu = lr_dys.dN_dmu();

    // --- reference: Tr[S . (G.S.G)(beta-)], serial per (s, k) ---
    auto k_weight = mf.k_weight();
    auto S_loc = dyson.sS_skij().local();
    auto G_w = sG_wskij.local();
    double spin_factor = (ns == 1 && mf.npol() == 1) ? 2.0 : 1.0;
    decltype(nda::range::all) all;

    ComplexType dN_dmu_ref(0.0);
    nda::array<ComplexType, 3> GSG_w(nw, nb, nb);
    nda::array<ComplexType, 3> GSG_t(nt, nb, nb);
    nda::matrix<ComplexType> GSG_beta(nb, nb), tmp(nb, nb), buf(nb, nb);

    int rank = context->comm.rank();
    int size = context->comm.size();
    for (int i = rank; i < ns * nk; i += size) {
      int is = i / nk;
      int ik = i % nk;
      auto S_k = S_loc(is, ik, all, all);
      for (int n = 0; n < nw; ++n) {
        auto G_w_k = G_w(n, is, ik, all, all);
        auto GSG_w_k = GSG_w(n, all, all);
        nda::blas::gemm(ComplexType(1.0), S_k, G_w_k, ComplexType(0.0), tmp);
        nda::blas::gemm(ComplexType(1.0), G_w_k, tmp, ComplexType(0.0), GSG_w_k);
      }
      ft.w_to_tau(GSG_w, GSG_t, imag_axes_ft::fermion);
      ft.tau_to_beta(GSG_t, GSG_beta);
      nda::blas::gemm(ComplexType(1.0), S_k, GSG_beta, ComplexType(0.0), buf);
      dN_dmu_ref += k_weight(ik) * nda::trace(buf);
    }
    dN_dmu_ref *= spin_factor;
    dN_dmu_ref = context->comm.all_reduce_value(dN_dmu_ref);

    // Si at beta = 100 is gapped, so dN/dmu is small; guard against the test
    // passing by comparing two zeros, then compare relatively.
    REQUIRE(std::abs(dN_dmu_ref.real()) > 1e-8);
    double rel_err = std::abs(dN_dmu - dN_dmu_ref.real()) / std::abs(dN_dmu_ref.real());
    app_log(2, "[TEST] dN/dmu: response = {:.12e}, reference = {:.12e}, rel. err = {:.3e}",
            dN_dmu, dN_dmu_ref.real(), rel_err);
    REQUIRE(rel_err < 1e-10);

  }

  TEST_CASE("simple_dyson_G_w_dlr", "[methods_scf]") {
    /**
     * simple_dyson::solve_dyson(..., G_w) on a DLR grid vs a serial inverse.
     *
     * G_w of a solve with a nonzero Sigma(tau) = 0.05 G0(tau) is compared, at four Matsubara nodes and all
     * (s, k), with the serial [(iw + mu) S - H0 - F - Sigma(iw)]^-1 (Sigma(iw) by the serial tau_to_w). The
     * distributed Dyson kernel, the redistribute and the gather to shared memory share no code with that reference.
     * A solve with G_w == nullptr must give the same G(tau) to round-off.
     */
    auto& context = utils::make_unit_test_mpi_context();
    std::string source_path = PROJECT_SOURCE_DIR;
    std::string filepath = source_path + "/tests/unit_test_files/pyscf/si_kp222_krhf/";

    double beta = 100;
    double wmax = 4.0;
    auto mf = mf::make_MF(context, mf::pyscf_source, filepath, "pyscf");
    imag_axes_ft::IAFT ft(beta, wmax, imag_axes_ft::dlr_basis);

    int ns = mf.nspin();
    int nk = mf.nkpts_ibz();
    int nb = mf.nbnd();
    int nt = ft.nt_f();
    int nw = ft.nw_f();

    simple_dyson dyson(std::addressof(mf), std::addressof(ft));
    sArray_t<Array_view_4D_t> F(math::shm::make_shared_array<Array_view_4D_t>(*context, {ns, nk, nb, nb}));
    sArray_t<Array_view_4D_t> Dm(math::shm::make_shared_array<Array_view_4D_t>(*context, {ns, nk, nb, nb}));
    sArray_t<Array_view_5D_t> G(math::shm::make_shared_array<Array_view_5D_t>(*context, {nt, ns, nk, nb, nb}));
    sArray_t<Array_view_5D_t> G_no_out(math::shm::make_shared_array<Array_view_5D_t>(*context, {nt, ns, nk, nb, nb}));
    sArray_t<Array_view_5D_t> Sigma(math::shm::make_shared_array<Array_view_5D_t>(*context, {nt, ns, nk, nb, nb}));
    auto sG_wskij = math::shm::make_shared_array<Array_view_5D_t>(*context, {nw, ns, nk, nb, nb});

    hamilt::pseudopot psp(mf);
    hamilt::set_fock(mf, std::addressof(psp), F, true);
    if (context->node_comm.root()) Sigma.local()() = 0.0;
    context->comm.barrier();
    double mu = update_mu(0.0, dyson, mf, ft, F, Sigma);

    // Sigma(tau) = 0.05 G0(tau), with G0 the Sigma = 0 solution
    update_G(dyson, mf, ft, Dm, G, F, Sigma, mu, true);
    if (context->node_comm.root()) Sigma.local() = 0.05 * G.local();
    context->comm.barrier();

    update_G(dyson, mf, ft, Dm, G, F, Sigma, mu, true, &sG_wskij);
    update_G(dyson, mf, ft, Dm, G_no_out, F, Sigma, mu, true);
    context->comm.barrier();
    ARRAY_EQUAL(G.local(), G_no_out.local(), 1e-14);

    decltype(nda::range::all) all;
    auto S_loc = dyson.sS_skij().local();
    auto H0_loc = dyson.H0();
    auto F_loc = F.local();
    auto Sigma_loc = Sigma.local();
    auto G_w = sG_wskij.local();
    nda::array<ComplexType, 3> Sigma_t(nt, nb, nb), Sigma_w(nw, nb, nb);
    double err2 = 0.0, ref2 = 0.0;
    for (int is = 0; is < ns; ++is) {
      for (int ik = 0; ik < nk; ++ik) {
        Sigma_t = Sigma_loc(all, is, ik, all, all);
        ft.tau_to_w(Sigma_t, Sigma_w, imag_axes_ft::fermion);
        for (int n : {0, nw / 3, nw / 2, nw - 1}) {
          ComplexType z = ft.omega(ft.wn_mesh()(n)) + mu;
          nda::matrix<ComplexType> X(nb, nb);
          X = z * S_loc(is, ik, all, all) - H0_loc(is, ik, all, all) - F_loc(is, ik, all, all) - Sigma_w(n, all, all);
          nda::matrix<ComplexType> G_ref = nda::inverse(X);
          for (int i = 0; i < nb; ++i) {
            for (int j = 0; j < nb; ++j) {
              err2 += std::norm(G_w(n, is, ik, i, j) - G_ref(i, j));
              ref2 += std::norm(G_ref(i, j));
            }
          }
        }
      }
    }
    double rel_err = std::sqrt(err2 / ref2);
    app_log(2, "[TEST] G_w vs serial Dyson inverse (DLR): rel. err = {:.3e}", rel_err);
    REQUIRE(rel_err < 1e-12);
  }

  TEST_CASE("update_G_omega_vs_dyson_G_w", "[methods_scf]") {
    /**
     * update_G_omega (run_lr's mf_dft path) on a DLR grid vs the Dyson G(iw) of the same mean field.
     *
     * (1) update_G_omega(MOs, e, mu) vs G_w of a Sigma = 0 solve_dyson at the same mu with F = F_KS - H0, so that
     *     H0 + F = F_KS: both are [(iw + mu) S - F_KS]^-1, one from the eigendecomposition, one from a matrix inverse.
     * (2) update_G_omega vs tau_to_w of update_G(tau) of the same MOs: equal only to the DLR representation accuracy of
     *     the tau -> w round trip, which is why mf_dft LR keeps the exact G(iw).
     */
    auto& context = utils::make_unit_test_mpi_context();
    std::string source_path = PROJECT_SOURCE_DIR;
    std::string filepath = source_path + "/tests/unit_test_files/pyscf/si_kp222_krhf/";

    double beta = 100;
    double wmax = 4.0;
    auto mf = mf::make_MF(context, mf::pyscf_source, filepath, "pyscf");
    imag_axes_ft::IAFT ft(beta, wmax, imag_axes_ft::dlr_basis);

    int ns = mf.nspin();
    int nk = mf.nkpts_ibz();
    int nb = mf.nbnd();
    int nt = ft.nt_f();
    int nw = ft.nw_f();

    // MOs and mu as in run_lr_calc for unperturbed = "mf_dft"
    auto [sMO_skia, sE_ska] = get_mf_MOs(*context, mf);
    double mu = update_mu(0.0, mf, sE_ska, ft.beta());
    auto sG_wskij_mf = math::shm::make_shared_array<Array_view_5D_t>(*context, {nw, ns, nk, nb, nb});
    update_G_omega(sG_wskij_mf, sMO_skia, sE_ska, mu, ft);

    // (1) Dyson reference with Sigma = 0 and H0 + F = F_KS
    simple_dyson dyson(std::addressof(mf), std::addressof(ft));
    sArray_t<Array_view_4D_t> F_KS(math::shm::make_shared_array<Array_view_4D_t>(*context, {ns, nk, nb, nb}));
    sArray_t<Array_view_4D_t> F(math::shm::make_shared_array<Array_view_4D_t>(*context, {ns, nk, nb, nb}));
    sArray_t<Array_view_4D_t> Dm(math::shm::make_shared_array<Array_view_4D_t>(*context, {ns, nk, nb, nb}));
    sArray_t<Array_view_5D_t> G(math::shm::make_shared_array<Array_view_5D_t>(*context, {nt, ns, nk, nb, nb}));
    sArray_t<Array_view_5D_t> Sigma(math::shm::make_shared_array<Array_view_5D_t>(*context, {nt, ns, nk, nb, nb}));
    auto sG_wskij_dyson = math::shm::make_shared_array<Array_view_5D_t>(*context, {nw, ns, nk, nb, nb});
    hamilt::set_fock(mf, nullptr, F_KS, false);
    if (context->node_comm.root()) {
      F.local() = F_KS.local() - dyson.H0();
      Sigma.local()() = 0.0;
    }
    context->comm.barrier();
    update_G(dyson, mf, ft, Dm, G, F, Sigma, mu, true, &sG_wskij_dyson);
    context->comm.barrier();

    auto fro_rel = [](auto const& a, auto const& b) {
      double d = 0.0, r = 0.0;
      for (long n = 0; n < a.size(); ++n) {
        d += std::norm(a.data()[n] - b.data()[n]);
        r += std::norm(b.data()[n]);
      }
      return std::sqrt(d / r);
    };
    double err_dyson = fro_rel(sG_wskij_mf.local(), sG_wskij_dyson.local());
    app_log(2, "[TEST] update_G_omega vs Dyson G_w (DLR): rel. err = {:.3e}", err_dyson);
    REQUIRE(err_dyson < 1e-12);

    // (2) tau_to_w of update_G(tau)
    auto sG_tskij = math::shm::make_shared_array<Array_view_5D_t>(*context, {nt, ns, nk, nb, nb});
    update_G(sG_tskij, sMO_skia, sE_ska, mu, ft);
    decltype(nda::range::all) all;
    nda::array<ComplexType, 3> G_t(nt, nb, nb), G_w(nw, nb, nb), G_w_mf(nw, nb, nb);
    double d2 = 0.0, r2 = 0.0;
    for (int is = 0; is < ns; ++is) {
      for (int ik = 0; ik < nk; ++ik) {
        G_t = sG_tskij.local()(all, is, ik, all, all);
        ft.tau_to_w(G_t, G_w, imag_axes_ft::fermion);
        G_w_mf = sG_wskij_mf.local()(all, is, ik, all, all);
        for (long n = 0; n < G_w.size(); ++n) {
          d2 += std::norm(G_w.data()[n] - G_w_mf.data()[n]);
          r2 += std::norm(G_w_mf.data()[n]);
        }
      }
    }
    double err_tau = std::sqrt(d2 / r2);
    app_log(2, "[TEST] update_G_omega vs tau_to_w(update_G(tau)) (DLR): rel. err = {:.3e}", err_tau);
    REQUIRE(err_tau < 1e-8);
  }

} // lr_dyson_tests
