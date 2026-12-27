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


#ifndef COQUI_CHKPT_UTILS_H
#define COQUI_CHKPT_UTILS_H

#include <optional>

#include "configuration.hpp"
#include "mpi3/communicator.hpp"

#include "numerics/shared_array/nda.hpp"
#include "mean_field/MF.hpp"
#include "utilities/mpi_context.h"
#include "numerics/imag_axes_ft/IAFT.hpp"

namespace methods {
  namespace chkpt {
  template<nda::Array Array_base_t>
  using sArray_t = math::shm::shared_array<Array_base_t>;
  using Array_view_2D_t = nda::array_view<ComplexType, 2>;
  using Array_view_3D_t = nda::array_view<ComplexType, 3>;
  using Array_view_4D_t = nda::array_view<ComplexType, 4>;
  using Array_view_5D_t = nda::array_view<ComplexType, 5>;

  /**
   * Write metadata to a SCF checkpoint file.
   * @param comm     - [INPUT] MPI communicator
   * @param mf       - [INPUT] Mean-field instance
   * @param ft       - [INPUT] Imaginary Fourier transform driver
   * @param sH0_skij - [INPUT] Non-interacting Hamiltonian (nspins, nkpts, nbnds, nbnds)
   * @param sS_skij  - [INPUT] Overlap matrices for the primary basis (nspins, nkpts, nbnds, nbnds)
   * @param output   - [INPUT] Prefix for the checkpoint file: output.mbpt.h5.
   */
  template<typename communicator_t>
  void write_metadata(communicator_t &comm, const mf::MF &mf, const imag_axes_ft::IAFT &ft,
                       const sArray_t<Array_view_4D_t> &sH0_skij, const sArray_t<Array_view_4D_t> &sS_skij,
                       std::string output);

  /**
   * Abort unless the band layout (system/nbnd_k) stored in output.mbpt.h5 equals that of mf. A file without the
   * dataset is a legacy all-active one (see mf::check_nbnd_k_compatible). Call before reading tensors from a
   * checkpoint into arrays shaped by mf: SCF/QP restarts, checkpoint-backed LR, checkpoint H0 and overlap.
   * @param comm   - [INPUT] MPI communicator; rank 0 reads the file and broadcasts
   * @param mf     - [INPUT] Mean-field instance the tensors are read for
   * @param output - [INPUT] Prefix of the checkpoint file: output.mbpt.h5.
   */
  void check_nbnd_k(mpi3::communicator &comm, const mf::MF &mf, std::string output);

  template <typename communicator_t, typename X_t, typename Xt_t>
  void dump_scf(communicator_t &comm, long iter,
                const X_t &Dm, const Xt_t &G, const X_t &F, const Xt_t &Sigma,
                double mu, std::string output = "bdft",
                std::string input_grp="scf", long input_iter=-1,
                bool slim=false, const X_t *K=nullptr);

  template<typename communicator_t, typename X_4D_t, typename X_3D_t>
  void dump_scf(communicator_t &comm, long iter,
                const X_4D_t &Dm_skij, const X_4D_t &Heff_skij,
                const X_4D_t &MO_skia, const X_3D_t &E_ska,
                double mu, std::string output = "bdft");

  template<typename X_t, typename Xt_t>
  long read_scf(mpi3::shared_communicator node_comm,
                X_t &F, Xt_t &Sigma, double &mu,
                std::string output, std::string h5_grp="scf", long iter=-1);

  template<typename shared_array_t>
  void read_H0(mpi3::shared_communicator node_comm, std::string output, shared_array_t &H0);

  template<typename shared_array_t>
  void read_ovlp(mpi3::shared_communicator node_comm, std::string output, shared_array_t &S);

  template<typename shared_array_t>
  void read_dm(mpi3::shared_communicator node_comm, std::string output, long iter, shared_array_t &Dm);

  /**
   * Write a full-BZ checkpoint from a dyson-type checkpoint of a calculation on the IBZ.
   *
   * out_prefix.mbpt.h5 has the standard layout, with one iteration scf/iter{N} (N = final_iter of the input)
   * holding Dm, G, F, Sigma and mu unfolded to the k list of mf_unfold, plus the IAFT group,
   * system/H0_skij, system/S_skij (unfolded from the input) and scf/div_treatment, scf/hf_div_treatment if present.
   * Matrices are copied from the IBZ k and conjugated at time-reversal k (see unfold_1e_hamiltonian).
   * It requires mf_unfold to be the unfolded mean field of mf_ibz written by mf::unfold_mf.
   * Called by methods::unfold_checkpoint (Python post_proc.unfold_checkpoint).
   * The checkpoint carries no screened interaction, so a run_lr on it needs recompute_W=True.
   *
   * @param ctx        - [INPUT] MPI context
   * @param mf_ibz     - [INPUT] mean-field instance of the IBZ calculation
   * @param mf_unfold  - [INPUT] unfolded mean field of mf_ibz (mf::unfold_mf)
   * @param in_prefix  - [INPUT] prefix of the IBZ checkpoint: in_prefix.mbpt.h5
   * @param out_prefix - [INPUT] prefix of the full-BZ checkpoint: out_prefix.mbpt.h5
   */
  void unfold_scf_checkpoint(utils::mpi_context_t<mpi3::communicator> &ctx, mf::MF &mf_ibz, mf::MF &mf_unfold,
                             std::string in_prefix, std::string out_prefix);

  template<typename X_4D_t>
  long read_qpscf(mpi3::shared_communicator node_comm,
                  X_4D_t &Heff_skij, double &mu, std::string output);

  /**
   * Read the frozen QP eigenbasis (MO coefficients + energies) stored by a qpGW
   * run in "scf/iter{iter}" (datasets MO_skia / E_ska; see the dump_scf qp
   * overload). Fills the shared arrays sMO_skia (ns,nk,nb,nb) and sE_ska
   * (ns,nk,nb). iter=-1 selects final_iter. Errors if the datasets are absent.
   */
  template<typename X_4D_t, typename X_3D_t>
  void read_qp_MOs(mpi3::shared_communicator node_comm,
                   X_4D_t &sMO_skia, X_3D_t &sE_ska,
                   std::string output, std::string h5_grp="scf", long iter=-1);

  template<typename X_4D_t, typename X_3D_t>
  void write_qpgw_results(std::string filename, long gw_iter,
                          const X_3D_t &sE_ska,
                          const X_4D_t &sMO_skia,
                          const X_4D_t &sVcorr_skij,
                          double mu);

  template<typename X_4D_t>
  void read_qp_hamilt_components(X_4D_t &Vhf_skij,
                                 X_4D_t &Vcorr_skij,
                                 double &mu,
                                 std::string filename,
                                 long gw_iter);

  /**
   * Write the SCF run status into the "scf" group of output.mbpt.h5.
   *
   * Called once, after the SCF loop has exited, so a checkpoint carrying no
   * "scf_status" dataset comes from a run that was killed mid-flight (or from a
   * run that predates the marker). Readers must use has_dataset and treat the
   * absence as unknown; see read_scf_status.
   *
   * @param comm   - [INPUT] MPI communicator; only the root writes
   * @param output - [INPUT] Prefix for the checkpoint file: output.mbpt.h5
   * @param status - [INPUT] "converged" or "max_iter"
   */
  void write_scf_status(mpi3::communicator &comm, std::string output, std::string status);

  /// SCF run status stored by write_scf_status; "unknown" when absent.
  std::string read_scf_status(std::string filename);

  auto read_input_iterations(std::string filename) -> std::tuple<long, long, long, long>;

  bool is_qp_selfenergy(std::string filename);

  bool read_sigma_local(nda::array<ComplexType, 5> &Sigma_imp_wsIab,
                        nda::array<ComplexType, 4> &Vhf_imp_sIab,
                        std::string filename, long weiss_f_iter);

  bool read_sigma_local(nda::array<ComplexType, 5> &Sigma_imp_wsIab,
                        nda::array<ComplexType, 4> &Vcorr_dc_sIab,
                        nda::array<ComplexType, 4> &Vhf_imp_sIab,
                        nda::array<ComplexType, 4> &Vhf_dc_sIab,
                        std::string filename, long weiss_f_iter);

  bool read_sigma_local(nda::array<ComplexType, 5> &Sigma_imp_wsIab,
                        nda::array<ComplexType, 5> &Sigma_dc_wsIab,
                        nda::array<ComplexType, 4> &Vhf_imp_sIab,
                        nda::array<ComplexType, 4> &Vhf_dc_sIab,
                        std::string filename, long weiss_f_iter);

  template<typename shared_array_t>
  bool read_pi_local(shared_array_t &sPi_imp, shared_array_t &sPi_dc,
                     std::string filename, long weiss_b_iter=-1);

  /**
   * Write unified LR results to HDF5 checkpoint file.
   *
   * Always writes ΔG and ΔDm. Writes ΔF only if include_hartree || include_exchange.
   * Writes ΔΣ, and include_gw_sigma = 1, only if sDeltaSigma_tskij is non-null.
   *
   * @param comm              - [INPUT] MPI communicator
   * @param filename          - [INPUT] HDF5 file path (e.g., "coqui.mbpt.h5")
   * @param q_vec             - [INPUT] perturbation wavevector
   * @param sDeltaG_tskij     - [INPUT] LR Green's function
   * @param sDeltaDm_skij     - [INPUT] LR density matrix
   * @param sDeltaF_skij      - [INPUT] LR Fock matrix
   * @param sDeltaSigma_tskij - [INPUT] LR self-energy (nullptr if not used)
   * @param Delta_mu          - [INPUT] chemical potential shift (can be complex for a non-Hermitian source)
   * @param niter             - [INPUT] number of SCF iterations
   * @param include_hartree   - [INPUT] whether Hartree was included
   * @param include_exchange  - [INPUT] whether Exchange was included
   * @param sDeltaSigma2_tskij - [INPUT] optional G0·dW0 term for split-term
   *   one-shot G0W0 output. When non-null, sDeltaSigma_tskij holds the total ΔΣ
   *   and this holds the G0·dW0 piece, written as "DeltaSigma_GdW_tskij".
   *   Nullptr for the standard fused output.
   * @param imode          - [INPUT] perturbation index. Unset writes into
   *   "linear_response/"; set writes
   *   "linear_response/mode{imode}/", for a run covering several perturbations.
   * @param save_DeltaG    - [INPUT] write DeltaG_tskij. ΔG is the
   *   single largest LR dataset, so a batched run that only needs ΔDm/ΔF can drop
   *   it. The one reader, python `coqui.mbpt.read_lr_results`, then returns None
   *   for it.
   * @param nbnd_save      - [INPUT] keep only the leading nbnd_save x nbnd_save
   *   band block of the imaginary-time arrays (DeltaG_tskij, DeltaSigma_tskij,
   *   DeltaSigma_GdW_tskij); unset writes them whole. Must be in
   *   [0, nbnd]. Each trimmed dataset carries an "nbnd_save" HDF5 attribute —
   *   the only thing on disk that distinguishes a protected-band block from a
   *   full-basis array, so any reader must check for it. The one-time-slice
   *   arrays (DeltaDm_skij, DeltaF_skij, DeltaVcorr_skij) are never trimmed.
   * @param gw_mode        - [INPUT] GW self-energy mode of the kernel that was
   *   applied ("none"/"fixed_W"/"full"). It refines include_gw_sigma, which
   *   cannot tell fixed_W from full.
   * @param precond_method - [INPUT] static kernel that preconditioned the
   *   iteration and gave its start ("Hartree"/"HF"/"HSEX"), written as
   *   "precond_method" when non-empty. It changes the convergence rate only, not
   *   the result of a converged run.
   * @param exclude_hartree_head - [INPUT] the Hartree rung used V̄ (no G = 0 term of
   *   v(q+G)); written as "exclude_hartree_head" next to include_hartree.
   * @param save_response  - [INPUT] false: the response arrays DeltaDm_skij, DeltaF_skij, DeltaSigma_tskij,
   *   DeltaSigma_GdW_tskij and DeltaVcorr_skij are not written, and not read from the arguments; everything else,
   *   DeltaG_tskij under save_DeltaG included, is. The response arrays and DeltaG_tskij that an earlier run wrote into the
   *   group are deleted in either case.
   */
  template<typename communicator_t, typename G_t, typename Dm_t, typename F_t, typename Sigma_t>
  void dump_lr(communicator_t& comm,
               std::string filename,
               nda::array<double, 1> const& q_vec,
               G_t const& sDeltaG_tskij,
               Dm_t const& sDeltaDm_skij,
               F_t const& sDeltaF_skij,
               Sigma_t const* sDeltaSigma_tskij,
               ComplexType Delta_mu,
               int niter,
               bool include_hartree,
               bool include_exchange,
               Sigma_t const* sDeltaSigma2_tskij,
               F_t const* sDeltaVcorr_skij,
               std::optional<long> imode,
               bool save_DeltaG,
               std::optional<long> nbnd_save,
               std::string const& gw_mode,
               std::string const& precond_method,
               std::optional<double> exchange_static_W_head,
               bool exclude_hartree_head,
               bool save_response = true);

  /// Write the imaginary-axis grid ft to the new group "imaginary_fourier_transform" of an open checkpoint; imag_axes_ft::read_iaft reads it.
  void write_iaft(h5::group grp, imag_axes_ft::IAFT const& ft);

  /**
   * Deletes the groups linear_response/ and linear_response_efield/ that earlier run_lr, run_lr_efield or run_phonon
   * calls left in `output`.mbpt.h5, and writes the grid ft of the new results if the file has none (collective; the root
   * writes). Called for run_phonon only, right before its first result is written (by run_lr_calc, run_lr_partners or the
   * per-solve callback with efield), so that a rejected or aborted run leaves the file as it was.
   */
  void drop_lr_result_groups(mpi3::communicator& comm, std::string const& output, imag_axes_ft::IAFT const& ft);

  /// The "linear_response" group of an open checkpoint, or its "mode{imode}"
  /// subgroup, each created if absent.
  h5::group lr_group(h5::file& file, std::optional<long> imode = std::nullopt);

  /**
   * Write the qpGW analytic-continuation parameters into the SCF checkpoint
   * ("scf/qp_params"), so a later LR-qpGW run can statify ΔΣ with exactly the
   * parameters the unperturbed qpGW run used. Also stashes div_treatment on the
   * top-level "scf" group so the divergence head is reconstructed consistently.
   */
  template<typename communicator_t>
  void dump_qp_params(communicator_t& comm, std::string filename,
                      std::string const& off_diag_mode, double eta,
                      std::string const& ac_alg, int Nfit,
                      std::string const& div_treatment);

  /**
   * Stash the HF exchange divergence treatment on the "scf" group, so a later
   * LR run applies the exchange Madelung term exactly when the ground state
   * did. Same convention as div_treatment: written once, first writer wins.
   */
  template<typename communicator_t>
  void dump_hf_div_treatment(communicator_t& comm, std::string filename,
                             std::string const& hf_div_treatment);

  /**
   * Record on the group `grp_name` ("scf" or "embed", the groups LR reads) that the
   * ground state was run at a fixed chemical potential (dataset "fixed_mu", a.u.), so
   * that LR can refuse fix_density on it. Written only when `mu` has a value; without
   * one, a stale "fixed_mu" of an earlier run of the same checkpoint is removed and
   * nothing is written otherwise.
   */
  template<typename communicator_t>
  void dump_fixed_mu(communicator_t& comm, std::string filename, std::optional<double> mu,
                     std::string const& grp_name = "scf");

  /**
   * Read the qpGW AC parameters written by dump_qp_params. Returns true and
   * fills the outputs if "scf/qp_params" is present; returns false (leaving
   * the outputs untouched) otherwise.
   */
  template<typename communicator_t>
  bool read_qp_params(communicator_t& comm, std::string filename,
                      std::string& off_diag_mode, double& eta,
                      std::string& ac_alg, int& Nfit);

  }; // chkpt

} // methods

#endif //COQUI_CHKPT_UTILS_H
