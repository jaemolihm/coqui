/**
 * ==========================================================================
 * CoQuí: Correlated Quantum ínterface
 *
 * Copyright (c) 2022-2025 Simons Foundation & The CoQuí developer team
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

#ifndef ORBITALS_ORBITAL_AUGMENTER_H
#define ORBITALS_ORBITAL_AUGMENTER_H

#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "configuration.hpp"
#include "nda/nda.hpp"
#include "mpi3/communicator.hpp"
#include "numerics/distributed_array/nda.hpp"
#include "mean_field/MF.hpp"
#include "IO/ptree/ptree_utilities.hpp"

namespace orbitals
{

// Two consecutive singular values s_i >= s_{i+1} of the augmentation residual are one multiplet when
// (s_i - s_{i+1})/s_i < aug_multiplet_rel_gap_tol. Measured splitting inside multiplets: <= 8.4e-8 for delta-psi states
// (Si 2x2x2, diamond 4x4x4), <= 1.2e-5 with r psi states (GaP 4x4x4, Gamma only: QE's d beta/dk, used for v0_skxij and
// for the r psi files, breaks the symmetry on the z axis). Distinct values can be closer than any tolerance (closest
// seen: 2.2e-5) and are then treated as one multiplet, which keeps the basis closed; a split multiplet does not.
constexpr double aug_multiplet_rel_gap_tol = 2e-5;
// THC fit weight of a zero-padded slot (k-dependent augmentation count). Its orbital is zero, so only the positivity
// check of thc needs it nonzero; being tiny it does not count in the effective band number of the THC metric.
constexpr double padded_band_weight = 1e-12;

/**
 * Strategy that turns a block of base orbitals into raw (non-orthonormal)
 * augmentation states, expressed on the SAME 'w' truncated-G grid as the base
 * orbitals. This is the only augmentation-specific step: everything downstream
 * (projection against the originals, SVD truncation, zero padding to one band count) is generic
 * and lives in add_augmentation / orthonormalize_augmentation.
 */
struct orbital_augmenter_t
{
  virtual ~orbital_augmenter_t() = default;

  // Number of raw states produced per augmented band (3 for momentum, nmodes for dpsi).
  virtual int n_raw_per_band() const = 0;

  // Provenance tag stored in the resulting mean-field file.
  virtual std::string type() const = 0;

  // For a given (ispin, ik): given the local G-slice psi_base (nbnd_aug, ng_loc)
  // starting at global G index g0, fill raw_out (n_raw_per_band()*nbnd_aug,
  // ng_loc). Raw states of band b for channel c are placed at row c*nbnd_aug+b.
  // The G distribution gives each rank a contiguous slice [g0, g0+ng_loc).
  virtual void generate_raw(int ispin, int ik, long g0,
                            nda::array_const_view<ComplexType,2> psi_base,
                            nda::array_view<ComplexType,2> raw_out) const = 0;
};

/**
 * Momentum augmentation: raw states are p̂_α ψ_b = (k+G)_α ψ_b(G) for the
 * selected Cartesian directions α, evaluated on the wavefunction G-grid (same
 * support as ψ_b, so no regridding). k and G must share the Cartesian
 * convention taken from the mean-field object. The raw states carry units of
 * 1/bohr and are scaled by dtau_step (bohr) in add_augmentation, so their
 * overall scale matters: it sets the singular values used for truncation and
 * the THC fit weights.
 *
 * `dirs` selects which Cartesian directions contribute (a subset of {0,1,2} =
 * {x,y,z}); the default {0,1,2} reproduces the full three-direction momentum
 * augmentation. A single direction (e.g. {0}) yields a direction-specific
 * augmentation p̂_x ψ only, used for phonon-mode-resolved studies where the
 * mode (κ, d) is augmented with p̂_d only.
 */
struct momentum_augmenter : orbital_augmenter_t
{
  momentum_augmenter(mf::MF& mf, std::vector<int> dirs = {0,1,2});

  int n_raw_per_band() const override { return int(_dirs.size()); }
  std::string type() const override { return "momentum"; }

  void generate_raw(int ispin, int ik, long g0,
                    nda::array_const_view<ComplexType,2> psi_base,
                    nda::array_view<ComplexType,2> raw_out) const override;

private:
  std::vector<int> _dirs;                  // Cartesian directions in {0,1,2} to include
  nda::array<int,2> _miller;               // (ngm, 3) Miller indices of the wfc grid
  nda::stack_array<double,3,3> _recv;      // reciprocal vectors, recv(i,:) = i-th vector (Cartesian)
  nda::array<double,2> _kcart;             // (nkpts_ibz, 3) IBZ k-points (Cartesian)
};

// Build an augmenter from an input block. `type` selects the transform. For the
// momentum augmenter, `dirs` selects the Cartesian directions (subset of
// {0,1,2}); an empty `dirs` means all three (x,y,z).
std::shared_ptr<orbital_augmenter_t> make_augmenter(mf::MF& mf, ptree const& pt,
                                                    std::vector<int> const& dirs = {});

// Augment the mean-field basis: keep the original nbnd bands and append the
// orthonormalized augmentation states produced by `augmenter` from the first
// nbnd_aug bands, truncated with singular-value cutoff epstol (uniform band
// count across k). The raw states are derivatives dψ/dτ with respect to an
// atomic displacement (units 1/bohr) and are scaled by dtau_step (bohr) before
// truncation, so epstol thresholds the dimensionless residual amplitude
// s = ||dtau_step·(dψ)⊥||. Returns a new bdft mean-field flagged as augmented,
// carrying per-band THC fit weights min(s,1) (1 for the originals).
// nbnd_aug = -1 transforms all bands; nbnd_aug = 0 adds no states and returns
// the original orbitals in the augmented bdft format (baseline). With
// keep_multiplets of mf no cut splits a multiplet: nbnd_aug is moved up to the
// next gap at each k, the epstol cut down to the previous gap of s, the count
// may depend on k, and the originals are the nbnd_k(k) active bands of mf.
template<MEMORY_SPACE MEM = HOST_MEMORY>
mf::MF add_augmentation(mf::MF& mf, std::string fn,
                        std::shared_ptr<orbital_augmenter_t> augmenter,
                        long nbnd_aug, double epstol, double dtau_step = 0.1);

// Augment the mean-field basis with DFPT response wavefunctions (δψ) read from
// per-(iq,mode,ik) HDF5 files. The base mf carries N = mf.nbnd() h5/nscf bands;
// nbnd_mf (=M, <=0 or >N means keep all N) selects how many are kept as the
// originals of the augmented system. For each requested phonon iq (q read from
// the matching elph_bare.iq{iq}.h5), each mode, and each source k, the response
// δψ(n,k) — which carries crystal momentum k+q — is placed on the 'w' grid at
// the deposit index j = kpq_map(ik) (with the umklapp G0 shift), for the first
// R(k) bands of the source k.
//
// All band cuts follow the base mean field's keep_multiplets. With it (nspin = 1) no cut splits a multiplet:
//  - the base bands are already cut per k (mf nbnd_k(k));
//  - originals: M(k) = the first gap >= M of the base eigenvalues at k (MF::closed_nbnd_k; all of nbnd_k(k) if M = nbnd);
//  - augmentation: the singular-value cut of orthonormalize_augmentation moves down to the previous gap;
// and the basis is checked to be closed under symmetry when it is written. The slots are packed
// [originals M(k) | augmentation | zeros]; nbnd_k(k) and M(k) are stored. Without it M(k) = M and the number of
// augmentation states is the same at every k.
//
// Source window: the first R(k) bands of the source k. With keep_multiplets it is extended up to the next gap,
// e_B(k) - e_{B-1}(k) >= utils::degenerate_eigval_tol (1e-4 Ha, the grouping tolerance of generate_dmatrix), and
// bounded by nbnd_k(k), so that the source span is closed under the little group of k (it selects inputs; it is not
// a cut of the basis). Without it R(k) = nbnd_aug (=R). The raw array has R_max = max_k R(k) rows per (iq, mode);
// rows n >= R(k) at k are exactly zero (no δψ, no buffer term) and add nothing above epstol. R(k) is an error if it
// exceeds the bands in the δψ file. nbnd_aug = -1 (all file bands) follows the same rule; nbnd_aug = 0 reads no δψ.
//
// QE orthogonalizes δψ against all N nscf bands of the elph.x run, so the
// contribution of the bands m ∈ [M, N) above the kept originals is added back:
//   δψ(n,k) += Σ_{m=M(k+q)}^{N-1} ψ(m,k+q) g_scr(mode,m,n) reg(e(n,k) - e(m,k+q)),
// making the state the response orthogonal to only the kept bands. N is the nbnd attribute
// of elph_bare.iq*.h5, the same for every iq, with and without keep_multiplets; it is not the
// nbnd the mean field was opened with. The base file must hold these N bands (bands above the
// mean field's nbnd, and bands zero-padded above nbnd_k(k), are read from the file for this
// sum; an error if the file stores fewer than N bands or holds zeros there), i.e. the base
// must come from the nscf used for elph.x. Bands of the file above N are not read, and M(k)
// and R(k) may not exceed N.
// reg is a sharp, continuous 1/x cutoff (1/x for |x|>smearing, x/smearing² otherwise);
// with it the augmentation is independent of N (any elph run with enough
// bands gives the same result). All energies/vertices are converted Ry→Ha at
// read. mode_list selects which modes contribute (1-based indices into the
// nmodes modes of each iq; empty = all modes 1..nmodes). The
// R·|mode_list|·nq raw states per k are scaled by dtau_step (bohr, they
// are δψ/δτ responses with units 1/bohr), orthonormalized against the
// originals and SVD-truncated at the dimensionless singular-value cutoff epstol
// (shared tail with add_augmentation). Requires npol==1. The δψ files and
// elph_bare.iq*.h5 are indexed by the k list of mf (its IBZ list when nkpts_ibz < nkpts; the
// elph xk_cryst is checked against it). An IBZ mf is accepted only if every iq is Γ and all
// modes are used; the δψ at the other k of each star are those the bdft reader (get_orbital_set) produces by rotating
// the IBZ basis, as for every orbital at a k outside the IBZ.
//
// r ψ states (nbnd_aug_rpsi = Rx != 0; 0 = off): for each IBZ k and Cartesian direction α, the first Rx(k) bands
// (Rx(k) from Rx by the rule of R(k); -1 = all file bands) of {deltapsi_dir}/rpsi_dir{α}_ik{ik}.hdf5, which holds
// x(n,α) = the part of r_α ψ(n,k) orthogonal to the N bands of the elph.x run (bohr), at the same k (no q shift):
//   x(n,α) + Σ_{m=M(k)}^{N-1} ψ(m,k) i v0(α,m,n) reg(e(n,k) - e(m,k)),   v0(α,m,n) = <m|v_α|n>,
// reg and smearing as above, N and e(n,k) from elph_bare.iq{iq_list[0]}.h5. v0 is Orbitals/v0_skxij of the base
// file (all N bands, also those the mean field does not activate; an error if the file has none). The states are
// scaled by dk_step (1/bohr) and orthonormalized and cut together with the δψ states, with the same epstol and
// weights. nbnd_aug = 0 gives a basis augmented by r ψ only.
template<MEMORY_SPACE MEM = HOST_MEMORY>
mf::MF add_augmentation_dpsi(mf::MF& mf, std::string fn,
                             std::string deltapsi_dir, std::string elph_dir,
                             std::vector<long> const& iq_list, long nmodes_in,
                             std::vector<long> const& mode_list,
                             long nbnd_aug, long nbnd_mf,
                             double smearing, double epstol,
                             double dtau_step = 0.1,
                             long nbnd_aug_rpsi = 0, double dk_step = 0.1);

/**
 * Orthonormalize an augmentation block against a fixed set of originals.
 * `psi_orig` (nspin, nkpts_ibz, nbnd, ngm) are the originals, assumed already
 * orthonormal and kept unchanged. `raw_aug` (nspin, nkpts_ibz, n_raw, ngm) are
 * the raw (non-orthonormal) augmentation states, already scaled by dtau_step.
 * For every k independently we
 *   1. project raw_aug onto the orthogonal complement of psi_orig,
 *   2. diagonalize the residual overlap (eigenvalues λ = s², with s the
 *      singular value of the residual block) and keep the vectors with
 *      s = √λ >= `epstol`.
 * closed_cut (nspin = 1 only): the cut at each k is moved down to the previous gap when it falls inside a multiplet
 * of s (see aug_multiplet_rel_gap_tol), dropping the split multiplet, so k keeps cnt(k) states; each multiplet has
 * one fit weight, the mean of min(s,1) over it; a kept vector with overlap eigenvalue < 1e-10 (epstol below ~1e-5)
 * is an error.
 * Otherwise cnt(k) = n_aug_max = max_k (#kept) and the top n_aug_max vectors are retained at every k, adding
 * sub-cut vectors at k with fewer (a near-null one only logs a warning); the weight is min(s,1) per state.
 * `n_orig_k` (nkpts_ibz), if given, is the number M(k) of originals at k: the leading rows of psi_orig, whose other
 * rows are zero; otherwise M(k) = nbnd, the row count of psi_orig.
 * Singular values are logged at verbosity >= 2 (k=0) and >= 3 (all k). Returns, with nbnd_tot = max_k M(k)+cnt(k),
 *   - the assembled basis [originals | augmentation | zeros], (nspin, nkpts_ibz, nbnd_tot, ngm), distributed as
 *     psi_orig;
 *   - per-band THC fit weights (nspin, nkpts_ibz, nbnd_tot), replicated on every rank: 1 for the originals,
 *     padded_band_weight for the zero slots;
 *   - the active band count M(k) + cnt(k) per k, (nkpts_ibz).
 * `raw_aug` is overwritten (holds the projected residual on return).
 */
template<MEMORY_SPACE MEM = HOST_MEMORY, utils::Communicator comm_t>
auto orthonormalize_augmentation(
                    memory::darray_t<memory::array<MEM, ComplexType, 4>, comm_t>& psi_orig,
                    memory::darray_t<memory::array<MEM, ComplexType, 4>, comm_t>& raw_aug,
                    double epstol, bool closed_cut = false,
                    nda::array<int, 1> const& n_orig_k = {})
  -> std::tuple<memory::darray_t<memory::array<MEM, ComplexType, 4>, comm_t>,
                nda::array<double, 3>, nda::array<int, 1>>;

/**
 * Kinetic-energy diagonal ⟨φ_i|T|φ_i⟩ = Σ_G ½|k+G|²|φ_i(G)|² on the 'w' grid,
 * (nspin, nkpts_ibz, nbnd), stored as the augmented (non-eigen) basis's
 * eigenvalues. Provides a finite estimate of the single-particle energy scale
 * (e.g. to bound the imaginary-axis frequency grid / wmax). The full ⟨φ|H0|φ⟩
 * cannot be formed here (the base MF's pseudopotential is sized for the original
 * band count); with h0_source="compute" the SCF still rebuilds the full H0.
 */
template<MEMORY_SPACE MEM = HOST_MEMORY, utils::Communicator comm_t>
auto rayleigh_eigvals(mf::MF& mf,
                    memory::darray_t<memory::array<MEM, ComplexType, 4>, comm_t>& psi)
  -> nda::array<double, 3>;

} // orbitals

#endif // ORBITALS_ORBITAL_AUGMENTER_H
