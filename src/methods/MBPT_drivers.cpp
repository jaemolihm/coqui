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



#include <string>

#include <filesystem>

#include "configuration.hpp"
#include "mpi3/environment.hpp"
#include "mpi3/communicator.hpp"
#include "cxxopts.hpp"

#include "IO/AppAbort.hpp"
#include "IO/app_loggers.h"
#include "IO/ptree/ptree_utilities.hpp"

#include "hamiltonian/pseudo/pseudopot.h"
#include "orbitals/eph_vertex.h"
#include "utilities/mpi_context.h"
#include "mean_field/MF.hpp"
#include "mean_field/mf_utils.hpp"
#include "methods/ERI/mb_eri_context.h"
#include "methods/mb_state/mb_state.hpp"
#include "methods/SCF/born_charge_form.hpp"
#include "methods/SCF/lr_driver.hpp"
#include "methods/SCF/lr_hessian.hpp"
#include "methods/SCF/lr_run_inputs.hpp"
#include "methods/SCF/lr_partners.hpp"
#include "methods/embedding/local_projection.hpp"
#include "methods/embedding/hybridization_response.hpp"
#include "methods/embedding/permut_symm.hpp"
#include "methods/SCF/lr_precompute.hpp"
#include "methods/HF/lr_thc_comm.hpp"
#include "methods/GW/lr_gw.hpp"
#include "methods/GW/g0_div_utils.hpp"
#include "methods/scr_coulomb/screened_head.hpp"
#include "methods/scr_coulomb/lr_rpa_pi.hpp"
#include "methods/scr_coulomb/lr_scr_coulomb_t.hpp"
#include "methods/tools/chkpt_utils.h"
#include "numerics/shared_array/shared_array_io.hpp"
#include "utilities/lr_utils.hpp"
#include "utilities/proc_meminfo.hpp"
#include "utilities/Timer.hpp"
#include "methods/SCF/dca_dyson.h"
#include "methods/SCF/simple_dyson.h"
#include "methods/embedding/embed_t.h"
#include "methods/embedding/embed_eri_t.h"
#include "numerics/imag_axes_ft/IAFT.hpp"
#include "numerics/iter_scf/iter_scf_utils.hpp"

#include "SCF/scf_driver.hpp"
#include "MBPT_drivers.h"

namespace mpi3 = boost::mpi3;
namespace methods
{

inline std::string resolve_mbpt_output_stem(ptree const& pt) {
  auto output_opt = pt.get_optional<std::string>("output");
  if (output_opt and !output_opt->empty()) return output_opt.value();

  std::string err = std::string("Incorrect input - ");
  auto outdir = io::get_value_with_default<std::string>(pt, "outdir", "./");
  auto prefix = io::get_value<std::string>(pt,"prefix",err+"prefix");
  if (prefix.empty()) {
    utils::check(false, "Incorrect input - prefix cannot be empty string.");
  }
  return outdir + "/" + prefix;
}

/**
 * Write the converged W to <output dir>/thc_screened_interaction.h5.
 *
 * W is held in (t,q,P,Q); the on-disk dataset keeps its (q,t,P,Q) ordering, so
 * the transposed copy is built here and released as soon as it is written.
 *
 * The file records div_treatment: with "yukawa" the q = 0 matrix of W_qtPQ holds N_q F (w w^H - h h^H) of the screened
 * head, and the rest of its q = 0 term is the head eps^-1 - 1 = F / madelung() - 1 (eps_inv_head of the checkpoint),
 * which a reader adds as with the other treatments; with those the q = 0 matrix is without a head term.
 */
inline void dump_W_to_h5(MBState& mb_state, const std::string& output, std::string const& div_treatment) {
  auto W_qtPQ = utils::transpose_axes_01(mb_state.dW_tqPQ.value(), mb_state.mpi->comm);
  auto w_path = (std::filesystem::path(output).parent_path() / "thc_screened_interaction.h5").string();
  if (mb_state.mpi->comm.root()) {
    h5::file file(w_path, 'w');
    h5::group grp(file);
    nda::h5_write(grp, "tau_mesh", mb_state.ft->tau_mesh_f(), false); // checked by load_W_and_eps_inv_head
    math::nda::h5_write(grp, "W_qtPQ", W_qtPQ);
    h5::h5_write(grp, "div_treatment", div_treatment);
  } else {
    h5::group grp;
    math::nda::h5_write(grp, "W_qtPQ", W_qtPQ);
  }
  W_qtPQ.reset();
}

/**
 * Record the imaginary-axis grid of a linear-response run in its output file, before the solve (collective).
 *
 * The output holds arrays on the grid of the ground state, and two DLR grids with different nodes have the same shapes.
 * So the program aborts if the file has data on another grid, or linear-response results without a grid (files of older
 * versions, on the cppdlr nodes) while ft has value_based nodes. Called by run_lr_calc and run_phonon_calc.
 *
 * @param prefix - [INPUT] stem of the ground-state checkpoint. Nothing is done if it is `output`: ft was read from that file
 * @param output - [INPUT] stem of the output file, which must exist
 * @param ft     - [INPUT] grid of the ground state
 * @param replaces_results - [INPUT] the run will delete the results the file holds (run_phonon_calc). The call then only
 *   checks: results without a grid are accepted, data on another grid is not (the grid may also describe other groups of
 *   the file). chkpt::drop_lr_result_groups writes it after the deletion
 */
template<typename mpi_context_t>
static void record_lr_grid(mpi_context_t& mpi, std::string const& prefix, std::string const& output, imag_axes_ft::IAFT const& ft,
                           bool replaces_results) {
  if (output == prefix) return;
  const std::string filename = output + ".mbpt.h5";
  const std::string advice = "Use a new output file.";
  mpi.comm.barrier();  // the ranks may still have the ground state open, and it can be the same file under another name
  if (mpi.comm.root()) {
    utils::check(std::filesystem::exists(filename), "Linear response: output {} must exist (the results are appended to it).", filename);
    bool has_grid = false, has_results = false;
    {
      h5::file file(filename, 'r');
      h5::group grp(file);
      has_grid = grp.has_subgroup("imaginary_fourier_transform");
      has_results = grp.has_subgroup("linear_response");
    }
    if (has_grid) {
      auto old = imag_axes_ft::read_iaft(filename, false);
      auto same = [](auto const& a, auto const& b) { return a.size() == b.size() and std::equal(a.begin(), a.end(), b.begin()); };
      utils::check(old.beta() == ft.beta() and same(old.tau_mesh_f(), ft.tau_mesh_f()) and same(old.wn_mesh_f(), ft.wn_mesh_f())
                       and same(old.wn_mesh_b(), ft.wn_mesh_b()),
                   "Linear response: output {} holds data on another imaginary-axis grid than the ground state {}.mbpt.h5. {}",
                   filename, prefix, advice);
    } else if (not replaces_results) {
      utils::check(not has_results or ft.dlr_nodes() != "value_based",
                   "Linear response: output {} holds results of an older version without their imaginary-axis grid. {}", filename, advice);
      h5::file file(filename, 'a');
      chkpt::write_iaft(h5::group(file), ft);
    }
  }
  mpi.comm.barrier();
}

/**
 * Compute a 4D processor grid for nproc ranks and a given global shape.
 * Axes 0 and 1 get pool-style splits; the remainder goes to axes 2 and 3.
 * Axes flagged in skip_axes stay undivided.
 *
 * @return processor grid {n0, n1, n2, n3} with n0*n1*n2*n3 == nproc
 */
inline std::array<long, 4> compute_proc_grid_4D(long nproc, std::array<long, 4> shape,
                                                 std::array<bool, 4> skip_axes = {false, false, false, false}) {
  long np = nproc;
  std::array<long, 4> grid = {1, 1, 1, 1};
  for (int ax = 0; ax < 2; ++ax) {
    if (!skip_axes[ax]) {
      grid[ax] = utils::find_proc_grid_max_npools(np, shape[ax], 0.2);
      np /= grid[ax];
    }
  }
  if (!skip_axes[2] && !skip_axes[3]) {
    grid[2] = utils::find_proc_grid_min_diff(np, shape[2], shape[3]);
    grid[3] = np / grid[2];
  } else if (!skip_axes[2]) {
    grid[2] = np;
  } else if (!skip_axes[3]) {
    grid[3] = np;
  }
  return grid;
}

// Optional input "mu" (a.u.): fixed chemical potential. Every Dyson solve uses it, including the first one after a
// restart, instead of searching for the number of electrons of the mean-field.
inline void set_fixed_mu(simple_dyson& dyson, ptree const& pt) {
  if (pt.get_child_optional("mu"))
    dyson.fixed_mu() = io::get_value<double>(pt, "mu", "fixed chemical potential (a.u.)");
}

// Solvers without a fixed-mu Dyson solve reject the input "mu".
inline void reject_fixed_mu(ptree const& pt, std::string const& solver) {
  utils::check(!pt.get_child_optional("mu"), "\"mu\" (fixed chemical potential) is not supported by {}", solver);
}

// Helper function to prepare checkpoint file for downfold_coulomb
inline void ensure_checkpoint(std::shared_ptr<mf::MF> mf, std::string const& output, 
                              std::string const& greens_func_source, ptree const& pt) {
  
  if (greens_func_source == "mf" and std::filesystem::exists(output+".mbpt.h5")) {
    
    app_log(1, "");
    app_log(1, "╔═════════════════════════════════════════════════════════════╗");
    app_log(1, "║ [ NOTE ]                                                    ║");
    app_log(1, "║ greens_func_source is set to \"mf\", while a CoQuí checkpoint ║");
    app_log(1, "║ HDF5 with the same prefix has been detected. CoQuí will     ║");
    app_log(1, "║ read \"scf/iter0\" h5 group as the input, which should be     ║");
    app_log(1, "║ equivalent to the mean-field solution.                      ║");
    app_log(1, "╚═════════════════════════════════════════════════════════════╝\n");

  } else if (greens_func_source == "mf" and not std::filesystem::exists(output+".mbpt.h5")) {
    
    imag_axes_ft::IAFT ft(pt, false, mf::wmax_from_mf(*mf));
    hamilt::pseudopot psp(*mf);
    write_mf_data(*mf, ft, psp, output);
  
  } else if (greens_func_source == "scf" or greens_func_source == "embed") {
  
    utils::check(std::filesystem::exists(output+".mbpt.h5"),
                 "MBPT_drivers::ensure_checkpoint: greens_func_source == \"{}\" while the coqui h5, {}.mbpt.h5, does not exist!", 
                 greens_func_source, output);

  } else {

    utils::check(false, "MBPT_drivers::ensure_checkpoint: invalid greens_func_source = {}. Valid options are \"mf\", \"scf\", and \"embed\".", 
                 greens_func_source);

  }
}

/**
 * The q = 0 term of div_treatment "yukawa" is F w w^H - M h h^H: its second part takes the madelung() h h^H out of the
 * exchange, so the bare term (`key`: "hf_div_treatment" or "bare_div_treatment") has to hold it, i.e. be "gygi".
 * Called where the pair is read.
 */
static void check_bare_div_treatment(std::string const& div_treatment, std::string const& bare, const std::string& key) {
  if (not solvers::is_screened_head(io::tolower_copy(div_treatment))) return;
  utils::check(io::tolower_copy(bare) == "gygi",
               "mbpt: div_treatment = \"{}\" needs {} = \"gygi\", got \"{}\": the q = 0 term of the screened head "
               "replaces the exchange term that {} puts there.", div_treatment, key, bare, key);
}

/**
 * The divergence treatment `key` ("div_treatment" or "hf_div_treatment") of a ground-state run that restarts from
 * `chkpt_file`. scf/<key> is written once, by the first run on the checkpoint that evaluates W (div_treatment) or
 * the HF term (hf_div_treatment), so a restart inherits it; an explicit value that would run differently runs one
 * treatment under a checkpoint labelled with another, and is an error. A checkpoint without the dataset leaves the
 * value to `pt` (default "gygi").
 */
template<typename mpi_context_t>
std::string restart_div_treatment(mpi_context_t& mpi, ptree const& pt, const std::string& chkpt_file,
                                  const std::string& key)
{
  auto value = io::tolower_copy(io::get_value_with_default<std::string>(pt, key, "gygi"));
  auto stored = read_scf_string(mpi, chkpt_file, "scf", key);
  if (!stored) return value;
  *stored = io::tolower_copy(*stored);
  // hf_t stores the value it runs with: anything but "ignore_g0" is coerced to "gygi"
  auto as_run = (key == "hf_div_treatment" and value != "ignore_g0") ? std::string("gygi") : value;
  utils::check(!io::check_child_exists(pt, key) or as_run == *stored,
               "mbpt: restart from {} with {} = \"{}\", but the checkpoint was run with \"{}\" (scf/{}). "
               "Pass {} = \"{}\" (or omit it) to continue, or start a new checkpoint to change it.",
               chkpt_file, key, value, *stored, key, key, *stored);
  if (*stored != value)
    app_log(1, "  restart: {} = \"{}\" from {}", key, *stored, chkpt_file);
  return *stored;
}

/// thc_symmetry = True in the run's parameters: every THC of eri must have the symmetry (thc_reader_t::check_V_symmetry).
/// Called by both mbpt overloads and run_lr_calc before anything else is computed.
template<typename eri_t>
static void check_thc_symmetry(eri_t& eri, ptree const& pt) {
  if (not io::get_value_with_default<bool>(pt, "thc_symmetry", false)) return;
  auto check = [](auto& slot) {
    if constexpr (requires { slot->get().check_V_symmetry(); })
      if (slot) slot->get().check_V_symmetry();
  };
  check(eri.corr_eri);
  check(eri.hf_eri);
  check(eri.hartree_eri);
  check(eri.exchange_eri);
}

/// pivot_permutation option of a GW, HF or downfolding run (default: thc_symmetry). If true, the THC pivots must be cut into the chunks of the
/// (P, Q) grid of the ranks, since the HF exchange has no dense fallback. Called by both mbpt overloads and downfold_coulomb_impl.
template<typename corr_eri_t>
static bool read_pivot_permutation(corr_eri_t& corr_eri, ptree const& pt) {
  auto pivot_permutation = io::get_value_with_default<bool>(pt, "pivot_permutation",
                                                            io::get_value_with_default<bool>(pt, "thc_symmetry", false));
  if (pivot_permutation) {
    if constexpr (requires { corr_eri.pivot_symmetry(); })
      solvers::scr_coulomb_t::check_closed_blocks_fit_grid(corr_eri.mpi()->comm.size(), corr_eri.pivot_symmetry().block_start.size());
    else utils::check(false, "pivot_permutation needs a THC ERI (closed pivot blocks).");
  }
  return pivot_permutation;
}

/// Whether Pi, W (and Sigma) of a run with pivot_permutation use the fast symmetry path: true where it can run, else false (the dense path)
/// with the reason in the log. Called by both mbpt overloads and downfold_coulomb_impl.
template<typename corr_eri_t>
static bool use_fast_symmetry_path(corr_eri_t& corr_eri, bool pivot_permutation, std::string const& screen_type, bool dump_w_to_h5) {
  if (not pivot_permutation) return false;
  utils::check(screen_type == "rpa" or screen_type.starts_with("gw_edmft"),
               "pivot_permutation requires screen_type = \"rpa\" or \"gw_edmft*\" (got \"{}\").", screen_type);
  bool dZ_incore = false;   // true if the THC Coulomb kernel of the correlated THC is in core (a Cholesky ERI has none)
  if constexpr (requires { corr_eri.dZ_incore(); }) dZ_incore = corr_eri.dZ_incore();
  auto why_not = solvers::scr_coulomb_t::pivot_permutation_ineligibility(*corr_eri.MF(), dZ_incore, dump_w_to_h5);
  if (why_not.empty()) app_log(1, "pivot_permutation: Pi and W (and Sigma of a GW run) use the fast symmetry path.");
  else app_log(1, "pivot_permutation: {}; Pi and W (and Sigma of a GW run) use the dense path; the HF exchange keeps the permutation.", why_not);
  return why_not.empty();
}

/// Abort a ground-state solver on a full_bz_view mean field, which only the linear-response drivers expand.
static void reject_full_bz_view(mf::MF const& mf, std::string const& solver_type) {
  utils::check(not mf.is_parent_unfold_view(),
               "mbpt: solver {} on a full_bz_view mean field; a view is for linear response only (run_lr, run_phonon, run_lr_efield). Run "
               "the ground state on the symmetry-reduced or unfolded set.", solver_type);
}

/**
 * Many-body perturbation calculations from a given mean-field and ERI objects with arguments in property tree.
 * Optional arguments (with default values):
 *  - beta: "1000" Inverse temperature (a.u.)
 *  - wmax: Optional. Frequency cutoff for the IAFT grids (a.u.).
 *          If not provided, wmax is estimated from mean_field. 
 *  - iaft_prec: "high" Precision of IAFT grids. {choices: "high", "medium", "low"}
 *  - div_treatment: "gygi" Divergent treatment for Coulomb kernel. {choices: "ignore_g0", "gygi", "yukawa"}
 *                   "yukawa": the q = 0 term of W from the screened head (methods/scr_coulomb/screened_head.hpp).
 *  - hf_div_treatment: "gygi" Divergent treatment for Coulomb kernel in HF. {choices: "ignore_g0", "gygi"}
 *  - niter: "1" Number of iterations in the self-consistent loop.
 *  - conv_thr: "1e-9" Convergence threshold for the self-consistent loop.
 *  - const_mu: "false" Fix the chemical potential during the self-consistent loop.
 *  - mu: Optional. Fixed chemical potential (a.u.), also on restart; the number of electrons then follows.
 *  - output: Optional legacy output flag. If present, this is used directly.
 *  - outdir: "./" Output directory used when output is not provided.
 *  - prefix: "bdft.mbpt" Prefix used when output is not provided.
 *  - restart: "false" Restart from a previous bdft.scf calculation. div_treatment and hf_div_treatment are taken from
 *             the checkpoint when it stores them; a value that would run differently is an error.
 *  - thc_symmetry: "false" Default of pivot_permutation; the same key turns on the symmetry of the THC points in the THC build.
 *  - pivot_permutation: thc_symmetry. Opt-in (gw, IBZ THC, screen_type "rpa"): Pi and the self-energy lift G at the IBZ
 *             k-points only and permute it to the full BZ, and the self-energy sums the full-BZ q at the IBZ k-points
 *             with W permuted from the IBZ q, all on a (P, Q) layout cut at pivot orbits so that every permutation is
 *             rank-local. The HF exchange of the IBZ k-points is evaluated the same way, with Z in place of W and the
 *             density matrix in place of G (also for solver "hf"). Requires THC pivots closed under the space group
 *             and listed orbit by orbit (pivot_selection = "orbit_closed", a pivot_file, or relabel_thc_orbits.py for an
 *             existing THC file); aborts otherwise.
 *             For solver gw (screen_type "rpa") the switch also selects the fast path of Pi, W and Sigma: the W Dyson step of every IBZ q
 *             is solved in the irrep blocks of the magnetic little group of q (its unitary and antiunitary elements; W is then
 *             symmetric, it differs from the dense solve by the little-group asymmetry of Pi and Z; HF exchange keeps the unsymmetrized Z),
 *             Pi, W(tau) and Sigma are Hermitian in the pivot pair so only one of the blocks (o, o') and (o', o) of closed pivot blocks
 *             is computed (unordered pair orbits), the k <-> R transforms of the representative pairs are real transforms of the half
 *             spectrum (time reversal), the lift of G is formed once per node, and Pi keeps G in R space for the self-energy when that
 *             cache and the other arrays alive with it fit in the memory left on every node (logged with the numbers). Changes results at round-off and at
 *             the little-group asymmetry of the THC data. The fast path needs nspin = npol = 1, no dump_w_to_h5 and the THC Coulomb kernel in
 *             core; when one of these fails the GW step runs the dense path (the reason is logged) and only the HF exchange uses the
 *             permutation. Aborts with screen_type other than "rpa", and if the THC has fewer closed pivot blocks than ranks along an
 *             axis of the (P, Q) grid (use a rank count whose most-square grid has at most that many ranks per axis).
 *             Before the pair orbits, the density matrix and Z of the IBZ points are projected onto the pair law of their
 *             little group (project_little_group), as are G(k_ibz) in Pi and Sigma and W(q_ibz) in Sigma. For npol = 1 (any
 *             nspin: without spin-orbit coupling every spin block is real) the little group is the magnetic one (its
 *             antiunitary elements g T with R_g^T x = -x mod G, the time-reversal law of the stored matrices); otherwise
 *             the unitary one. The magnetic projection was
 *             gated on a q-centred THC only; with an origin-centred THC its law at the TRIM is not measured.
 *             The Hartree term uses Dm and Z unprojected. The flag acts on every THC
 *             the HF step evaluates (the correlation THC, and hf_eri / hartree_eri / exchange_eri when given, which then
 *             must be closed too) and on solvers "rpa" and "gf2".
 *  - t_prescreen_thresh: "0.0" Threshold for prescreening in time (GF2 only for now)
 */
template<typename eri_t>
void mbpt(std::string solver_type, eri_t &eri, ptree const& pt)
{
  auto mf = eri.corr_eri->get().MF();
  auto& mpi = eri.corr_eri->get().mpi();
  if (mpi->comm.size()%mpi->node_comm.size()!=0) {
    APP_ABORT("MBPT: number of processors on each node should be the same.");
  }
  reject_full_bz_view(*mf, solver_type);
  check_thc_symmetry(eri, pt);
  // "mu" (fixed chemical potential) is applied by the Dyson solve of these solvers only
  if (solver_type != "hf" and solver_type != "gw" and solver_type != "rpa" and solver_type != "gf2")
    reject_fixed_mu(pt, "solver " + solver_type + " (supported: hf, gw, rpa, gf2)");
  std::string err = std::string("mbpt - Incorrect input - ");
  auto div_treatment = io::get_value_with_default<std::string>(pt, "div_treatment", "gygi");
  auto hf_div_treatment = io::get_value_with_default<std::string>(pt, "hf_div_treatment", "gygi");
  io::tolower(div_treatment);
  io::tolower(hf_div_treatment);

  auto niter = io::get_value_with_default<int>(pt,"niter",1);
  auto conv_thr = io::get_value_with_default<double>(pt,"conv_thr",1e-8);
  auto const_mu = io::get_value_with_default<bool>(pt,"const_mu",false);
  auto mu_tol = io::get_value_with_default<double>(pt,"mu_tolerance", 1e-9);
  auto output = resolve_mbpt_output_stem(pt);
  auto mu_update_alg = io::get_value_with_default<std::string>(pt, "mu_update_alg", "midpoint");
  auto compute_exchange = io::get_value_with_default<bool>(pt,"compute_exchange",true);
  // Opt-in: additionally write the exchange-only Fock K_skij (F = J + K) to the
  // checkpoint for every iteration F is written. Default (false) leaves output unchanged.
  auto dump_exchange = io::get_value_with_default<bool>(pt,"dump_exchange",false);
  // Opt-in slim checkpoint: skip frequency-dependent Sigma_tskij and G_tskij on
  // non-final SCF iterations (and skip zero Sigma). Default (false) writes the
  // full old dataset layout.
  auto chkpt_slim = io::get_value_with_default<bool>(pt,"chkpt_slim",false);
  auto h0_source = io::get_value_with_default<std::string>(pt, "h0_source", "compute");
  io::tolower(h0_source);
  utils::check(h0_source == "compute" || h0_source == "checkpoint",
      "mbpt: unknown h0_source=\"{}\". Valid options: \"compute\", \"checkpoint\"", h0_source);

  auto restart = io::get_value_with_default<bool>(pt,"restart",false);
  auto greens_func_source = io::get_value_with_default<std::string>(pt,"greens_func_source", "scf");
  auto greens_func_iteration = io::get_value_with_default<long>(pt, "greens_func_iteration", -1);

  bool chkpt_exist = std::filesystem::exists(output + ".mbpt.h5");
  if (restart and !chkpt_exist) {
    restart = false;
    app_log(1, "");
    app_log(1, "╔══════════════════════════════════════════════════════════╗");
    app_log(1, "║ [ WARNING ]                                              ║");
    app_log(1, "║ Running in restart mode while the checkpoint HDF5 does   ║");
    app_log(1, "║ not exist. Switching to the start-from-scratch mode.     ║");
    app_log(1, "╚══════════════════════════════════════════════════════════╝\n");
  } else if (not restart and chkpt_exist) {
    app_log(1, "");
    app_log(1, "╔══════════════════════════════════════════════════════════╗");
    app_log(1, "║ [ WARNING ]                                              ║");
    app_log(1, "║ An existing CoQuí checkpoint HDF5 with the same prefix   ║");
    app_log(1, "║ has been detected even though CoQuí is running in the    ║");
    app_log(1, "║ start-from-scratch mode. --> The old checkpoint will be  ║");
    app_log(1, "║ overwritten. Considering move the old HDF5 or change the ║");
    app_log(1, "║ prefix next time.                                        ║");
    app_log(1, "╚══════════════════════════════════════════════════════════╝\n");
  }

  if (restart) {
    div_treatment = restart_div_treatment(*mpi, pt, output + ".mbpt.h5", "div_treatment");
    hf_div_treatment = restart_div_treatment(*mpi, pt, output + ".mbpt.h5", "hf_div_treatment");
  }
  check_bare_div_treatment(div_treatment, hf_div_treatment, "hf_div_treatment");

  imag_axes_ft::IAFT ft(
    !restart ? imag_axes_ft::IAFT(pt, false, mf::wmax_from_mf(*mf))
             : imag_axes_ft::read_iaft(output+".mbpt.h5", false)
  );

  std::unique_ptr<iter_scf::iter_scf_t> iter_solver;

  using namespace solvers;
  bool pivot_permutation = read_pivot_permutation(eri.corr_eri->get(), pt);
  hf_t hf(hf_div_treatment, pivot_permutation);
  if(solver_type == "rpa") {

    simple_dyson dyson = make_dyson_with_h0_source(h0_source, mf.get(), &ft, output, mu_tol, mu_update_alg);
    set_fixed_mu(dyson, pt);
    gw_t gw(&ft, div_treatment, output);
    MBState mb_state(mpi, ft, output);
    rpa_loop(mb_state, dyson, eri, ft, mb_solver_t(&hf,&gw));

  } else if(solver_type == "hf") {

    simple_dyson dyson = make_dyson_with_h0_source(h0_source, mf.get(), &ft, output, mu_tol, mu_update_alg);
    set_fixed_mu(dyson, pt);
    if (io::get_value_with_default<bool>(pt,"iter_alg.enable", true)) {
      iter_solver = std::make_unique<iter_scf::iter_scf_t>(iter_scf::make_iter_scf(pt));
    } else {
      iter_solver = nullptr;
    }
    MBState mb_state(mpi, ft, output);
    scf_loop(mb_state, dyson, eri, ft, mb_solver_t(&hf),
             iter_solver.get(), niter, restart, conv_thr, const_mu,
             greens_func_source, greens_func_iteration, 
             /*eval_thermodynamics=*/io::get_value_with_default<bool>(pt, "eval_thermodynamics", false),
             /*compute_exchange=*/compute_exchange, /*keep_w=*/false, /*chkpt_slim=*/chkpt_slim, /*dump_exchange=*/dump_exchange);

  } else if(solver_type == "gw") {

    auto screen_type = io::get_value_with_default<std::string>(pt,"screen_type", "rpa");

    simple_dyson dyson = make_dyson_with_h0_source(h0_source, mf.get(), &ft, output, mu_tol, mu_update_alg);
    set_fixed_mu(dyson, pt);
    if (io::get_value_with_default<bool>(pt,"iter_alg.enable", true)) {
      iter_solver = std::make_unique<iter_scf::iter_scf_t>(iter_scf::make_iter_scf(pt));
    } else {
      iter_solver = nullptr;
    }
    auto dump_w_to_h5 = io::get_value_with_default<bool>(pt, "dump_w_to_h5", false);
    // Options of the former separate switches of the fast symmetry path: pivot_permutation alone selects it now
    for (std::string name : {"w_irrep_blocks", "unordered_pair_orbits", "real_pair_orbits", "cache_G_R_reps", "W_ranks_per_matrix"})
      utils::check(not pt.get_child_optional(name),
                   "The option \"{}\" of the GW solver has been removed; the fast symmetry path of Pi, W and Sigma is selected by "
                   "\"pivot_permutation\" alone.", name);
    // the fast path of Pi, W and Sigma where it can run, else the dense path (the HF exchange keeps the permutation)
    bool gw_pivot_permutation = use_fast_symmetry_path(eri.corr_eri->get(), pivot_permutation, screen_type, dump_w_to_h5);
    solvers::scr_coulomb_t scr_eri(&ft, screen_type, div_treatment, gw_pivot_permutation);
    solvers::gw_t gw(&ft, div_treatment, output, gw_pivot_permutation);
    if (screen_type.substr(0,8)=="gw_edmft") {

      auto wannier_file = io::get_value<std::string>(pt,"wannier_file",err+"wannier_file");
      auto trans_home_cell = io::get_value_with_default<bool>(pt,"translate_home_cell",false);

      MBState mb_state(ft, output, mf, wannier_file, trans_home_cell);
      scf_loop(mb_state, dyson, eri, ft, mb_solver_t(&hf, &gw, &scr_eri),
               iter_solver.get(), niter, restart, conv_thr, const_mu,
               greens_func_source, greens_func_iteration, 
               /*eval_thermodynamics=*/io::get_value_with_default<bool>(pt, "eval_thermodynamics", false),
               /*compute_exchange=*/compute_exchange, /*keep_w=*/dump_w_to_h5,
               /*chkpt_slim=*/chkpt_slim, /*dump_exchange=*/dump_exchange);

      if (dump_w_to_h5) dump_W_to_h5(mb_state, output, div_treatment);

    } else {

      MBState mb_state(mpi, ft, output);
      scf_loop(mb_state, dyson, eri, ft, mb_solver_t(&hf, &gw, &scr_eri),
               iter_solver.get(), niter, restart, conv_thr, const_mu,
               greens_func_source, greens_func_iteration, 
               /*eval_thermodynamics=*/io::get_value_with_default<bool>(pt, "eval_thermodynamics", false),
               /*compute_exchange=*/compute_exchange, /*keep_w=*/dump_w_to_h5,
               /*chkpt_slim=*/chkpt_slim, /*dump_exchange=*/dump_exchange);

      if (dump_w_to_h5) dump_W_to_h5(mb_state, output, div_treatment);
    }

  } else if(solver_type == "gf2") {

    auto gf2_direct_type = io::get_value_with_default<std::string>(pt,"gf2_direct_type","gf2");
    auto gf2_exchange_alg = io::get_value_with_default<std::string>(pt,"gf2_exchange_alg","orb");
    auto gf2_exchange_type = io::get_value_with_default<std::string>(pt,"gf2_exchange_type","gf2");
    auto gf2_save_C = io::get_value_with_default<bool>(pt,"gf2_save_C",true);
    auto gf2_sosex_save_memory = io::get_value_with_default<bool>(pt,"gf2_sosex_save_memory",true);
    auto t_prescreen_thresh = io::get_value_with_default<double>(pt,"t_prescreen_thresh",0.0);

    auto eval_thermodynamics = io::get_value_with_default<bool>(pt, "eval_thermodynamics", false);
    if (eval_thermodynamics) {
      utils::check(false, "thermodynamic-property (grand potential) evaluation is not yet supported for the GF2 solver.");
    }

    simple_dyson dyson = make_dyson_with_h0_source(h0_source, mf.get(), &ft, output, mu_tol, mu_update_alg);
    set_fixed_mu(dyson, pt);
    if (io::get_value_with_default<bool>(pt,"iter_alg.enable", true)) {
      iter_solver = std::make_unique<iter_scf::iter_scf_t>(iter_scf::make_iter_scf(pt));
    } else {
      iter_solver = nullptr;
    }
    utils::check(not solvers::is_screened_head(div_treatment),
                 "mbpt: the GF2 solver has no q = 0 term of the screened head; use div_treatment = \"gygi\" instead of \"{}\".",
                 div_treatment);
    solvers::gf2_t gf2(mf.get(), &ft, div_treatment,
                       gf2_direct_type, gf2_exchange_alg, gf2_exchange_type, output,
                       gf2_save_C, gf2_sosex_save_memory);
    gf2.t_thresh() = t_prescreen_thresh;

    MBState mb_state(mpi, ft, output);

    if (gf2_direct_type == "gf2") {
      scf_loop(mb_state, dyson, eri, ft, mb_solver_t(&hf, &gf2),
               iter_solver.get(), niter, restart, conv_thr, const_mu,
               greens_func_source, greens_func_iteration,
               /*eval_thermodynamics=*/eval_thermodynamics, /*compute_exchange=*/compute_exchange,
               /*keep_w=*/false, /*chkpt_slim=*/chkpt_slim, /*dump_exchange=*/dump_exchange);
    } else {
      solvers::scr_coulomb_t scr_eri(&ft, "rpa", div_treatment);
      scf_loop(mb_state, dyson, eri, ft, mb_solver_t(&hf, &gf2, &scr_eri),
               iter_solver.get(), niter, restart, conv_thr, const_mu,
               greens_func_source, greens_func_iteration,
               /*eval_thermodynamics=*/eval_thermodynamics, /*compute_exchange=*/compute_exchange,
               /*keep_w=*/false, /*chkpt_slim=*/chkpt_slim, /*dump_exchange=*/dump_exchange);
    }

  } else if(solver_type == "gw_dca") {

    utils::check(false, "mbpt: gw_dca is not implemented!");
    /*ptree dca_pt = io::find_child(pt, "gw_mean_field");
    std::string mf_type = (mf.mf_type()==mf::qe_source)?
        "qe" : (mf.mf_type()==mf::pyscf_source)? "pyscf" : "bdft";
    mf::MF dca_mf(mf::make_MF(mpi, dca_pt, mf_type));
    dca_dyson dyson(mpi, &mf, &ft, dca_mf);
    solvers::gw_t gw(&ft, div_treatment, output);
    scf_loop(dyson, eri, ft, mb_solver_t(&hf,&gw), nullptr,
             output, niter, restart, conv_thr, const_mu);*/

  } else if (solver_type == "qphf") {

    if (io::get_value_with_default<bool>(pt,"iter_alg.enable", true)) {
      iter_solver = std::make_unique<iter_scf::iter_scf_t>(iter_scf::make_iter_scf(pt));
    } else {
      iter_solver = nullptr;
    }
    MBState mb_state(mpi, ft, output);
    qp_params_t qp_params;
    qp_params.mu_tolerance = mu_tol;
    qp_params.mu_update_alg = mu_update_alg;
    qp_scf_loop(mb_state, eri, ft, qp_params, mb_solver_t(&hf), iter_solver.get(),
                niter, restart, conv_thr, /*compute_exchange=*/compute_exchange);

  } else if (solver_type == "evgw") {

    auto keep_scr_coulomb_fixed = io::get_value_with_default<bool>(pt,"keep_scr_coulomb_fixed", false);
    auto qp_type = io::get_value_with_default<std::string>(pt,"qp_type","sc");
    auto ac_alg  = io::get_value_with_default<std::string>(pt,"ac_alg","pade");
    auto eta     = io::get_value_with_default<double>(pt,"eta", M_PI/ft.beta());
    auto Nfit    = io::get_value_with_default<int>(pt,"Nfit",18);
    io::tolower(ac_alg);
    io::tolower(qp_type);
    qp_params_t qp_params(qp_type, ac_alg, Nfit, eta, conv_thr, "evscf", keep_scr_coulomb_fixed,
                          "fermi", mu_tol, mu_update_alg);
    if (io::get_value_with_default<bool>(pt,"iter_alg.enable", true)) {
      iter_solver = std::make_unique<iter_scf::iter_scf_t>(iter_scf::make_iter_scf(pt, 0.7, true));
    } else {
      iter_solver = nullptr;
    }
    solvers::scr_coulomb_t scr_eri(&ft, "rpa", div_treatment);
    solvers::gw_t gw(&ft, div_treatment, output);
    MBState mb_state(mpi, ft, output);
    qp_scf_loop(mb_state, eri, ft, qp_params, mb_solver_t(&hf,&gw,&scr_eri), iter_solver.get(),
                niter, restart, conv_thr, /*compute_exchange=*/compute_exchange);

  } else if (solver_type == "qpgw") {

    auto ac_alg  = io::get_value_with_default<std::string>(pt,"ac_alg","pade");
    auto eta     = io::get_value_with_default<double>(pt,"eta", M_PI/ft.beta());
    auto Nfit    = io::get_value_with_default<int>(pt,"Nfit",18);
    auto off_diag_mode = io::get_value_with_default<std::string>(pt,"off_diag_mode","fermi");
    io::tolower(ac_alg);
    io::tolower(off_diag_mode);
    utils::check(off_diag_mode=="fermi" or off_diag_mode=="qp_energy",
                 "unknown off_diag_mode: {}. Valid options are \"fermi\" and \"qp_energy\"");
    qp_params_t qp_params("sc", ac_alg, Nfit, eta, 1e-8, "qpscf", false, off_diag_mode,
                          mu_tol, mu_update_alg);
    if (io::get_value_with_default<bool>(pt,"iter_alg.enable", true)) {
      iter_solver = std::make_unique<iter_scf::iter_scf_t>(iter_scf::make_iter_scf(pt));
    } else {
      iter_solver = nullptr;
    }
    solvers::scr_coulomb_t scr_eri(&ft, "rpa", div_treatment);
    solvers::gw_t gw(&ft, div_treatment, output);
    MBState mb_state(mpi, ft, output);
    qp_scf_loop(mb_state, eri, ft, qp_params, mb_solver_t(&hf,&gw,&scr_eri), iter_solver.get(),
                niter, restart, conv_thr, /*compute_exchange=*/compute_exchange, h0_source);

    // Always persist the qp params + div_treatment so a later LR-qpGW run can
    // statify ΔΣ with exactly the continuation this qpGW run used.
    chkpt::dump_qp_params(mpi->comm, output + ".mbpt.h5",
                          off_diag_mode, eta, ac_alg, Nfit, div_treatment);

  } else
    APP_ABORT("mbpt: Unknown solver type: {}",solver_type);
}


template<typename eri_t>
void mbpt(std::string solver_type, eri_t &eri, ptree const& pt,
          nda::array<ComplexType, 5> const& projector_ksIai,
          nda::array<long, 3> const& band_window,
          nda::array<RealType, 2> const& kpts_crys,
          std::optional<std::map<std::string, nda::array<ComplexType, 5> > > local_polarizabilities)
{
  auto mf = eri.corr_eri->get().MF();
  auto& mpi = eri.corr_eri->get().mpi();
  if (mpi->comm.size()%mpi->node_comm.size()!=0) {
    APP_ABORT("MBPT: number of processors on each node should be the same.");
  }
  reject_full_bz_view(*mf, solver_type);
  check_thc_symmetry(eri, pt);
  std::string err = std::string("mbpt - Incorrect input - ");
  auto div_treatment = io::get_value_with_default<std::string>(pt, "div_treatment", "gygi");
  auto hf_div_treatment = io::get_value_with_default<std::string>(pt, "hf_div_treatment", "gygi");
  io::tolower(div_treatment);
  io::tolower(hf_div_treatment);

  auto niter = io::get_value_with_default<int>(pt,"niter",1);
  auto conv_thr = io::get_value_with_default<double>(pt,"conv_thr",1e-8);
  auto const_mu = io::get_value_with_default<bool>(pt,"const_mu",false);
  auto mu_tol = io::get_value_with_default<double>(pt,"mu_tolerance", 1e-9);
  auto output = resolve_mbpt_output_stem(pt);
  auto mu_update_alg = io::get_value_with_default<std::string>(pt, "mu_update_alg", "midpoint");
  auto compute_exchange = io::get_value_with_default<bool>(pt,"compute_exchange",true);
  // Opt-in: additionally write the exchange-only Fock K_skij (F = J + K) to the
  // checkpoint for every iteration F is written. Default (false) leaves output unchanged.
  auto dump_exchange = io::get_value_with_default<bool>(pt,"dump_exchange",false);
  // Opt-in slim checkpoint: skip frequency-dependent Sigma_tskij and G_tskij on
  // non-final SCF iterations (and skip zero Sigma). Default (false) writes the
  // full old dataset layout.
  auto chkpt_slim = io::get_value_with_default<bool>(pt,"chkpt_slim",false);
  auto h0_source = io::get_value_with_default<std::string>(pt, "h0_source", "compute");
  io::tolower(h0_source);
  utils::check(h0_source == "compute" || h0_source == "checkpoint",
      "mbpt: unknown h0_source=\"{}\". Valid options: \"compute\", \"checkpoint\"", h0_source);

  auto restart = io::get_value_with_default<bool>(pt,"restart",false);
  auto greens_func_source = io::get_value_with_default<std::string>(pt,"greens_func_source", "scf");
  auto greens_func_iteration = io::get_value_with_default<long>(pt, "greens_func_iteration", -1);
  bool chkpt_exist = std::filesystem::exists(output + ".mbpt.h5");
  if (restart and !chkpt_exist) {
    restart = false;
    app_log(1, "");
    app_log(1, "╔══════════════════════════════════════════════════════════╗");
    app_log(1, "║ [ WARNING ]                                              ║");
    app_log(1, "║ Running in restart mode while the checkpoint HDF5 does   ║");
    app_log(1, "║ not exist. Switching to the start-from-scratch mode.     ║");
    app_log(1, "╚══════════════════════════════════════════════════════════╝\n");
  } else if (not restart and chkpt_exist) {
    app_log(1, "");
    app_log(1, "╔══════════════════════════════════════════════════════════╗");
    app_log(1, "║ [ WARNING ]                                              ║");
    app_log(1, "║ An existing CoQuí checkpoint HDF5 with the same prefix   ║");
    app_log(1, "║ has been detected even though CoQuí is running in the    ║");
    app_log(1, "║ start-from-scratch mode. --> The old checkpoint will be  ║");
    app_log(1, "║ overwritten. Considering move the old HDF5 or change the ║");
    app_log(1, "║ prefix next time.                                        ║");
    app_log(1, "╚══════════════════════════════════════════════════════════╝\n");
  }

  auto trans_home_cell = io::get_value_with_default<bool>(pt,"translate_home_cell",false);

  if (restart) {
    div_treatment = restart_div_treatment(*mpi, pt, output + ".mbpt.h5", "div_treatment");
    hf_div_treatment = restart_div_treatment(*mpi, pt, output + ".mbpt.h5", "hf_div_treatment");
  }
  check_bare_div_treatment(div_treatment, hf_div_treatment, "hf_div_treatment");

  imag_axes_ft::IAFT ft(
    !restart ? imag_axes_ft::IAFT(pt, false, mf::wmax_from_mf(*mf))
             : imag_axes_ft::read_iaft(output+".mbpt.h5", false)
  );

  std::unique_ptr<iter_scf::iter_scf_t> iter_solver;

  using namespace solvers;
  bool pivot_permutation = read_pivot_permutation(eri.corr_eri->get(), pt);
  hf_t hf(hf_div_treatment, pivot_permutation);
  if (solver_type == "gw") {

    auto screen_type = io::get_value_with_default<std::string>(pt,"screen_type", "rpa");

    simple_dyson dyson = make_dyson_with_h0_source(h0_source, mf.get(), &ft, output, mu_tol, mu_update_alg);
    set_fixed_mu(dyson, pt);
    if (io::get_value_with_default<bool>(pt,"iter_alg.enable", true)) {
      iter_solver = std::make_unique<iter_scf::iter_scf_t>(iter_scf::make_iter_scf(pt));
    } else {
      iter_solver = nullptr;
    }
    bool gw_pivot_permutation = use_fast_symmetry_path(eri.corr_eri->get(), pivot_permutation, screen_type, /*dump_w_to_h5=*/false);
    solvers::scr_coulomb_t scr_eri(&ft, screen_type, div_treatment, gw_pivot_permutation);
    solvers::gw_t gw(&ft, div_treatment, output, gw_pivot_permutation);
    MBState mb_state(ft, output, mf, projector_ksIai, band_window, kpts_crys, trans_home_cell, false);
    if (local_polarizabilities) {
      mb_state.set_local_polarizabilities(std::move(local_polarizabilities.value()));
      local_polarizabilities.reset();
    }

    // save_w_loc: V_loc and W_loc of the W of this GW step, written as by downfold_coulomb (group <source>/iter<n>/downfolded_model of the
    // input G) with the iteration of this GW step in "gw_step_iter"; on the dense path it is skipped, and downfold_coulomb has to be called
    bool save_w_loc = io::get_value_with_default<bool>(pt, "save_w_loc", false) and gw_pivot_permutation;
    std::optional<embed_eri_t> embed_eri;
    if (save_w_loc) {
      utils::check(niter == 1 and greens_func_iteration >= 0, "save_w_loc needs niter = 1 and an explicit greens_func_iteration.");
      embed_eri.emplace(*mf, div_treatment, "gygi", "default", /*pivot_permutation=*/true);
      if constexpr (requires { eri.corr_eri->get().dZ_incore(); }) embed_eri->start_local_w(mb_state, eri.corr_eri->get(), ft, scr_eri);
    }

    scf_loop(mb_state, dyson, eri, ft, mb_solver_t(&hf, &gw, &scr_eri),
             iter_solver.get(), niter, restart, conv_thr, const_mu,
             greens_func_source, greens_func_iteration, 
             /*eval_thermodynamics=*/io::get_value_with_default<bool>(pt, "eval_thermodynamics", false),
             /*compute_exchange=*/compute_exchange, /*keep_w=*/false, /*chkpt_slim=*/chkpt_slim, /*dump_exchange=*/dump_exchange);
    if (save_w_loc) {
      if constexpr (requires { eri.corr_eri->get().dZ_incore(); })
        embed_eri->compute_downfolded_coulomb_tensors(eri.corr_eri->get(), mb_state, screen_type, /*permut_symm=*/true, /*force_real=*/true, &ft,
                                                     greens_func_source, greens_func_iteration, /*write_to_hdf5=*/true);
      if (mpi->comm.root()) {
        h5::file file(output + ".mbpt.h5", 'a');
        long gw_iter;
        h5::h5_read(h5::group(file).open_group("scf"), "final_iter", gw_iter);
        auto grp = h5::group(file).open_group(greens_func_source + "/iter" + std::to_string(greens_func_iteration) + "/downfolded_model");
        h5::h5_write(grp, "gw_step_iter", gw_iter);
      }
      mpi->comm.barrier();
    }

  } else
    APP_ABORT("mbpt: Unknown solver type: {}",solver_type);
}

// FIXME this function requires HDF5_USE_FILE_LOCKING=FALSE.
void downfolding_1e(std::shared_ptr<mf::MF> mf, ptree const& pt) {
  std::string err = std::string("downfolding_1e - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt,"prefix",err+"prefix");
  auto outdir = io::get_value_with_default<std::string>(pt,"outdir","./");
  auto wannier_file = io::get_value<std::string>(pt,"wannier_file",err+"wannier_file");
  auto trans_home_cell = io::get_value_with_default<bool>(pt,"translate_home_cell",false);
  auto qp_selfenergy = io::get_value_with_default<bool>(pt,"qp_selfenergy",false);

  embed_t embed(*mf, wannier_file, trans_home_cell);

  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(outdir+"/"+prefix+".mbpt.h5", false));

  MBState mb_state(ft, outdir+"/"+prefix, mf, wannier_file, trans_home_cell, false);

  if (qp_selfenergy) {
    reject_fixed_mu(pt, "downfold_1e with qp_selfenergy = true");
    auto ac_alg  = io::get_value_with_default<std::string>(pt,"ac_alg","pade");
    auto off_diag_mode = io::get_value_with_default<std::string>(pt,"off_diag_mode","qp_energy");
    io::tolower(ac_alg);
    io::tolower(off_diag_mode);
    utils::check(off_diag_mode=="fermi" or off_diag_mode=="qp_energy",
                 "unknown off_diag_mode: {}. Valid options are \"fermi\" and \"qp_energy\"");
    qp_params_t qp_params("sc", ac_alg,
                io::get_value_with_default<int>(pt,"Nfit",30),
                io::get_value_with_default<double>(pt,"eta", M_PI/ft.beta()),
                1e-8, "qpscf", false, off_diag_mode);
    embed.downfolding(mb_state, pt, &qp_params);
  } else {
    embed.downfolding(mb_state, pt);
  }
}

auto downfold_gloc_impl(std::shared_ptr<mf::MF> mf,
                        MBState&& mb_state,
                        ptree const& pt)
-> std::tuple<nda::array<ComplexType, 4>, nda::array<ComplexType, 5>> {
  std::string err = std::string("downfold_gloc_impl - Incorrect input - ");
  auto greens_func_source = io::get_value<std::string>(pt, "greens_func_source", err+"greens_func_source");
  auto greens_func_iteration = io::get_value_with_default<long>(pt, "greens_func_iteration", -1);
  auto force_real = io::get_value_with_default<bool>(pt, "force_real", true);
  embed_t embed(*mf);
  return embed.downfold_gloc(mb_state, force_real, greens_func_source, greens_func_iteration);
}

auto downfold_gloc(std::shared_ptr<mf::MF> mf, ptree const& pt,
                  nda::array<ComplexType, 5> const& projector_ksIai,
                  nda::array<long, 3> const& band_window,
                  nda::array<RealType, 2> const& kpts_crys)
  -> std::tuple<nda::array<ComplexType, 4>, nda::array<ComplexType, 5>> {
  std::string err = std::string("downfold_gloc - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt, "prefix", err+"prefix");
  auto outdir = io::get_value_with_default<std::string>(pt, "outdir", "./");
  auto trans_home_cell = io::get_value_with_default<bool>(pt, "translate_home_cell", false);
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(outdir+"/"+prefix+".mbpt.h5", false));
  return downfold_gloc_impl(
      mf, MBState(ft, outdir+"/"+prefix, mf, projector_ksIai, band_window, kpts_crys, trans_home_cell, false), pt);
}

auto downfold_gloc_w_impl(std::shared_ptr<mf::MF> mf,
                          MBState&& mb_state,
                          ptree const& pt)
-> nda::array<ComplexType, 5> {
  std::string err = std::string("downfold_gloc_w_impl - Incorrect input - ");
  auto greens_func_source = io::get_value<std::string>(pt, "greens_func_source", err+"greens_func_source");
  auto greens_func_iteration = io::get_value_with_default<long>(pt, "greens_func_iteration", -1);
  auto force_real = io::get_value_with_default<bool>(pt, "force_real", true);
  embed_t embed(*mf);
  return embed.downfold_gloc_w(mb_state, force_real, greens_func_source, greens_func_iteration);
}

auto downfold_gloc_w(std::shared_ptr<mf::MF> mf, ptree const& pt,
                     nda::array<ComplexType, 5> const& projector_ksIai,
                     nda::array<long, 3> const& band_window,
                     nda::array<RealType, 2> const& kpts_crys)
-> nda::array<ComplexType, 5> {
  std::string err = std::string("downfold_gloc_w - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt, "prefix", err+"prefix");
  auto outdir = io::get_value_with_default<std::string>(pt, "outdir", "./");
  auto trans_home_cell = io::get_value_with_default<bool>(pt, "translate_home_cell", false);
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(outdir+"/"+prefix+".mbpt.h5", false));
  return downfold_gloc_w_impl(
      mf, MBState(ft, outdir+"/"+prefix, mf, projector_ksIai, band_window, kpts_crys, trans_home_cell, false), pt);
}

auto downfold_gloc_w_with_projector_from_h5(std::shared_ptr<mf::MF> mf, ptree const& pt)
-> nda::array<ComplexType, 5> {
  std::string err = std::string("downfold_gloc_w - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt, "prefix", err+"prefix");
  auto outdir = io::get_value_with_default<std::string>(pt, "outdir", "./");
  auto wannier_file = io::get_value<std::string>(pt,"wannier_file",err+"wannier_file");
  auto trans_home_cell = io::get_value_with_default<bool>(pt, "translate_home_cell", false);
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(outdir+"/"+prefix+".mbpt.h5", false));
  return downfold_gloc_w_impl(
      mf, MBState(ft, outdir+"/"+prefix, mf, wannier_file, trans_home_cell, false), pt);
}

auto lr_downfold_gloc(std::shared_ptr<mf::MF> mf, ptree const& pt,
                      nda::array<ComplexType, 5> const& projector_ksIai,
                      nda::array<long, 3> const& band_window,
                      nda::array<RealType, 2> const& kpts_crys,
                      std::optional<nda::array<ComplexType, 5>> const& DeltaG_tskij_root,
                      nda::array<double, 1> const& q_vec)
-> nda::array<ComplexType, 5> {
  auto trans_home_cell = io::get_value_with_default<bool>(pt, "translate_home_cell", false);
  auto mpi = mf->mpi();
  projector_t proj(*mf, projector_ksIai, band_window, kpts_crys, trans_home_cell);

  auto sDeltaG_tskij = math::shm::make_shared_from_root_input<ComplexType, 5>(*mpi, DeltaG_tskij_root);
  nda::array<long, 1> kpq_map(mf->nkpts());
  utils::calculate_kpq_map(mf->kpts_crystal(), q_vec, kpq_map);
  return proj.lr_downfold_loc(sDeltaG_tskij.local(), mpi->comm, kpq_map);
}

auto downfold_gloc_with_projector_from_h5(std::shared_ptr<mf::MF> mf, ptree const& pt)
-> std::tuple<nda::array<ComplexType, 4>, nda::array<ComplexType, 5>> {
  std::string err = std::string("downfold_gloc - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt, "prefix", err+"prefix");
  auto outdir = io::get_value_with_default<std::string>(pt, "outdir", "./");
  auto wannier_file = io::get_value<std::string>(pt,"wannier_file",err+"wannier_file");
  auto trans_home_cell = io::get_value_with_default<bool>(pt, "translate_home_cell", false);
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(outdir+"/"+prefix+".mbpt.h5", false));
  return downfold_gloc_impl(
      mf, MBState(ft, outdir+"/"+prefix, mf, wannier_file, trans_home_cell, false), pt);
}

template<typename eri_t>
std::tuple<nda::array<ComplexType, 4>, nda::array<ComplexType, 5> >
downfold_coulomb_impl(eri_t &eri, MBState&& mb_state, ptree const& pt, 
                   std::optional<std::map<std::string, nda::array<ComplexType, 5> > > local_polarizabilities) {
  std::string err = std::string("downfold_coulomb_impl - Incorrect input - ");
  auto greens_func_source = io::tolower_copy(io::get_value<std::string>(pt, "greens_func_source"));
  greens_func_source = (greens_func_source == "mf") ? "scf" : greens_func_source;
  auto greens_func_iteration = io::get_value_with_default<long>(pt, "greens_func_iteration", -1);
  auto screen_type = io::get_value<std::string>(
      pt, "screen_type", err+"screen_type. This parameter determines the type of screened interactions for the downfolded Hamiltonian. "
                             "Valid types are \"crpa\", \"crpa_ks\", \"crpa_vasp\", "
                             "\"gw_edmft\", \"gw_edmft_rpa\", and \"gw_edmft_density\"");
  io::tolower(screen_type);
  auto permut_symm = io::get_value_with_default<bool>(pt, "permut_symm", true);
  auto force_real = io::get_value_with_default<bool>(pt, "force_real", true);
  auto div_treatment = io::tolower_copy(io::get_value_with_default<std::string>(pt, "div_treatment", "gygi"));
  auto bare_div_treatment = io::tolower_copy(io::get_value_with_default<std::string>(pt, "bare_div_treatment", "gygi"));
  check_bare_div_treatment(div_treatment, bare_div_treatment, "bare_div_treatment");
  auto output_in_tau = io::get_value_with_default<bool>(pt, "output_in_tau", false);
  bool write_to_hdf5 = io::get_value_with_default<bool>(pt, "write_to_hdf5", true);
  bool q_dependent_output = io::get_value_with_default<bool>(pt, "q_dependent_output", false);

  if (q_dependent_output) write_to_hdf5 = true;

  auto mf = eri.MF();

  // set local polarizabilities if provided
  if (local_polarizabilities) {
    mb_state.set_local_polarizabilities(std::move(local_polarizabilities.value()));
    local_polarizabilities.reset();
  }
  if (io::get_value_with_default<bool>(pt, "thc_symmetry", false))
    if constexpr (requires { eri.check_V_symmetry(); }) eri.check_V_symmetry();
  embed_eri_t embed_eri(*mf, div_treatment, bare_div_treatment, "default",
                        use_fast_symmetry_path(eri, read_pivot_permutation(eri, pt), screen_type, /*dump_w_to_h5=*/false));
  return (output_in_tau)?
    embed_eri.compute_downfolded_coulomb_tensors<true>(
      eri, mb_state, screen_type, permut_symm, force_real, mb_state.ft, 
      greens_func_source, greens_func_iteration, write_to_hdf5, q_dependent_output) :
    embed_eri.compute_downfolded_coulomb_tensors<false>(
      eri, mb_state, screen_type, permut_symm, force_real, mb_state.ft, 
      greens_func_source, greens_func_iteration, write_to_hdf5, q_dependent_output);
}

template<typename eri_t>
std::tuple<nda::array<ComplexType, 4>, nda::array<ComplexType, 5> >
downfold_coulomb_with_projector_from_h5(eri_t &eri, ptree const& pt,
              std::optional<std::map<std::string, nda::array<ComplexType, 5> > > local_polarizabilities) {
  std::string err = std::string("downfold_coulomb - Incorrect input - ");
  auto outdir = io::get_value_with_default<std::string>(pt,"outdir","./");
  auto prefix = io::get_value<std::string>(pt,"prefix",err+"prefix");
  auto wannier_file = io::get_value<std::string>(pt,"wannier_file",err+"wannier_file");
  auto trans_home_cell = io::get_value_with_default<bool>(pt,"translate_home_cell",false);
  auto greens_func_source = io::tolower_copy(io::get_value<std::string>(pt, "greens_func_source",
      err+"greens_func_source. This parameter defines the source of input Green's function. Valid types are \"mf\", \"scf\", and \"embed\"."));

  auto mf = eri.MF();
  std::string output = outdir + "/" + prefix;
  
  ensure_checkpoint(mf, output, greens_func_source, pt);

  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(output+".mbpt.h5", false));
  return downfold_coulomb_impl(
    eri, MBState(ft, output, mf, wannier_file, trans_home_cell, false),
    pt, local_polarizabilities);
}

template<typename eri_t>
std::tuple<nda::array<ComplexType, 4>, nda::array<ComplexType, 5> >
downfold_coulomb(eri_t &eri, ptree const& pt,
              nda::array<ComplexType, 5> const& projector_ksIai,
              nda::array<long, 3> const& band_window,
              nda::array<RealType, 2> const& kpts_crys,
              std::optional<std::map<std::string, nda::array<ComplexType, 5> > > local_polarizabilities) {
  std::string err = std::string("downfold_coulomb - Incorrect input - ");
  auto outdir = io::get_value_with_default<std::string>(pt,"outdir","./");
  auto prefix = io::get_value<std::string>(pt,"prefix",err+"prefix");
  auto trans_home_cell = io::get_value_with_default<bool>(pt,"translate_home_cell",false);
  auto greens_func_source = io::tolower_copy(io::get_value<std::string>(pt,"greens_func_source",
      err+"greens_func_source. This parameter defines the source of input Green's function. Valid types are \"mf\", \"scf\", and \"embed\". "));

  auto mf = eri.MF();
  std::string output = outdir + "/" + prefix;
  
  ensure_checkpoint(mf, output, greens_func_source, pt);

  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(output+".mbpt.h5", false));
  return downfold_coulomb_impl(
    eri, MBState(ft, output, mf, projector_ksIai, band_window, kpts_crys, trans_home_cell, false),
    pt, local_polarizabilities);
}

/**
 * Downfolds the two-electron Hamiltonian with arguments in property tree.
 * Required arguments:
 *  - prefix: Prefix of the output and input files.
 *  - wannier_file: h5 file in which the Wannier transformation matrices are stored.
 *  - screen_type: Screening types for the partially screened interaction u(iw). {choices: "bare", "crpa", "edmft"}
 * Optional arguments (with default values):
 *  - outdir: "./" Directory where the source and output files are.
 *  - div_treatment: "gygi" Divergent treatment for Coulomb kernel. {choices: "ignore_g0", "gygi", "yukawa" (needs bare_div_treatment "gygi")}
 *  - bare_div_treatment: "gygi" Divergent treatment for the bare Coulomb kernel. {choices: "ignore_g0", "gygi"}
 * Optional arguments used only when outdir/prefix.mbpt.h5 does not exist:
 *  - beta: "1000" Inverse temperature (a.u.)
 *  - wmax: "12.0" Frequency cutoff for the IAFT grid (a.u.)
 *  - iaft_prec: "high" Precision of IAFT grids. {choices: "high", "medium", "low"}
 */
template<typename eri_t>
void downfolding_2e(eri_t &eri, ptree const& pt,
               std::optional<std::map<std::string, nda::array<ComplexType, 5> > > local_polarizabilities) {
  auto outdir = io::get_value_with_default<std::string>(pt, "outdir", "./");
  auto prefix = io::get_value<std::string>(pt, "prefix", "downfolding_2e - Incorrect input - prefix");
  auto wannier_file = io::get_value<std::string>(pt, "wannier_file", "downfolding_2e - Incorrect input - wannier_file");
  auto trans_home_cell = io::get_value_with_default<bool>(pt, "translate_home_cell", false);
  auto screen_type = io::tolower_copy(io::get_value<std::string>(pt, "screen_type", "downfolding_2e - Incorrect input - screen_type"));
  auto greens_func_source = io::tolower_copy(io::get_value<std::string>(pt, "greens_func_source", "downfolding_2e - Incorrect input - greens_func_source"));
  auto div_treatment = io::tolower_copy(io::get_value_with_default<std::string>(pt, "div_treatment", "gygi"));
  auto bare_div_treatment = io::tolower_copy(io::get_value_with_default<std::string>(pt, "bare_div_treatment", "gygi"));
  check_bare_div_treatment(div_treatment, bare_div_treatment, "bare_div_treatment");

  auto mf = eri.MF();
  std::string output = outdir + "/" + prefix;
  
  ensure_checkpoint(mf, output, greens_func_source, pt);

  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(output+".mbpt.h5", false));
  MBState mb_state(ft, output, mf, wannier_file, trans_home_cell, false);

  if (local_polarizabilities) {
    mb_state.set_local_polarizabilities(std::move(local_polarizabilities.value()));
    local_polarizabilities.reset();
  }

  embed_eri_t embed_eri(*mf, div_treatment, bare_div_treatment, "default");

  if (screen_type.substr(0, 8) == "gw_edmft") {
    embed_eri.downfolding_edmft(eri, mb_state, pt, screen_type);
  } else {
    embed_eri.downfolding_crpa(eri, mb_state, pt, screen_type);
  }
}

/**
 * Generates a downfolded Hamiltonian at the Hartree-Fock (HF) level. Bare 2-electron integrals
 * are calculated in the local basis, as defined by the provided projection matrix. 
 * HF frozen core contributions are added to the bare 1-body Hamiltonian in the local basis. 
 * The results are consistent with screen_type=bare and dc_type=hf in downfold_2e/downfold_1e routines.
 * Output is written in a format suitable to be read back by the mbpt modules, e.g. can be used in the 
 * mean_field and interaction sections.
 * Required arguments:
 *  - prefix: Prefix of the generated output mbpt and model files.
 *  - wannier_file: h5 file in which the Wannier transformation matrices are stored.
 * Optional arguments (with default values):
 *  - outdir: "./" Directory where the resulting prefix.mbpt.h5 and prefix.model.h5 files will be placed.
 *  - hf_div_treatment: "gygi" Divergent treatment for the bare Coulomb kernel. {choices: "ignore_g0", "gygi"}
 *  - permut_symm: false. If true, applies 4-/8-fold permutation symmetry to 2-electron interaction. Only
 applies if factorization="none".
 *  - force_real: false. If true, forces the 2-electron interaction tensor to be real.
 *  - factorization_type: "cholesky", Type of factorization. {choices: "none", "cholesky", "cholesky_high_memory", "choleksy_from_4index", "thc"}
 *  - thresh: 1e-6. Threshold used if factorization is requested.
 * Optional arguments used only when outdir/prefix.mbpt.h5 does not exist:
 *  - beta: "1000" Inverse temperature (a.u.)
 *  - wmax: "12.0" Frequency cutoff for the IAFT grids (a.u.)
 *  - iaft_prec: "high" Precision of IAFT grids. {choices: "high", "medium", "low"}
 */
template<typename eri_t>
void hf_downfold(eri_t &eri, ptree const& pt) {
  std::string err = std::string("hf_downfold - Incorrect input - ");
  reject_fixed_mu(pt, "hf_downfold");
  auto prefix = io::get_value<std::string>(pt,"prefix",err+"prefix");
  auto outdir = io::get_value_with_default<std::string>(pt,"outdir","./");
  auto wannier_file = io::get_value<std::string>(pt,"wannier_file",err+"wannier_file");
  auto trans_home_cell = io::get_value_with_default<bool>(pt,"translate_home_cell",false);

  // two-body downfolding options
  auto hf_div_treatment = io::get_value_with_default<std::string>(pt, "hf_div_treatment", "gygi");
  auto factorization_type = io::get_value_with_default<std::string>(pt, "factorization_type", "cholesky");
  io::tolower(hf_div_treatment);
  io::tolower(factorization_type);

  utils::check( factorization_type=="none"                  or
                factorization_type=="cholesky"              or
                factorization_type=="cholesky_high_memory"  or
                factorization_type=="cholesky_from_4index"  or
                factorization_type=="thc",
                " downfold_2e: Invalid factorization_type: {}", factorization_type);

  auto mf = eri.MF();

  // mbpt and model outputs
  std::string output = outdir + "/" + prefix;

  // initialize
  imag_axes_ft::IAFT ft(pt, true, mf::wmax_from_mf(*mf));
  hamilt::pseudopot psp(*mf);
  write_mf_data(*mf, ft, psp, output);
  MBState mb_state(ft, output, mf, wannier_file, trans_home_cell, false);

  // Two-body Hamiltonian
  embed_eri_t embed_eri(*mf, "ignore_g0", hf_div_treatment, "model_static");
  embed_eri.downfolding_crpa(eri, mb_state, pt, "bare", factorization_type,
                             io::get_value_with_default<double>(pt, "thresh", 1e-6));

  // One-body Hamiltonian
  embed_t embed(*mf, wannier_file, trans_home_cell);
  embed.hf_downfolding(outdir, prefix, eri, ft,
                       io::get_value_with_default<bool>(pt, "force_real", true),
                       hf_div_treatment);

}

/**
 * Generates a downfolded Hamiltonian at the GW level. cRPA Screened 2-electron integrals
 * are calculated in the local basis, as defined by the provided projection matrix. 
 * A quasi-particle approximation to the GW self-energy is applied to generate a downfolded
 * 1-body Hamiltonian in the local basis. 
 * The results are consistent with screen_type=crpa and dc_type=gw in downfold_2e/downfold_1e routines.
 * Output is written in a format suitable to be read back by the mbpt modules,
 * e.g. model Hamiltonian type mean-field chkpt file and ERI-compatible h5 chkpt file,
 * which can be used in the mean_field and interaction sections.
 * Required arguments:
 *  - prefix: Prefix of the generated output mbpt and model files.
 *  - wannier_file: h5 file in which the Wannier transformation matrices are stored.
 * Optional arguments (with default values):
 *  - outdir: "./" Directory where the resulting prefix.model.h5 files will be placed.
 *  - div_treatment: "gygi" Divergent treatment for Coulomb kernel. {choices: "ignore_g0", "gygi", "yukawa" (needs
 *                   hf_div_treatment "gygi" and factorization_type "none" or "cholesky_from_4index": the Cholesky decomposition
 *                   of the cRPA interaction has no q = 0 term of the screened head)}
 *  - hf_div_treatment: "gygi" Divergent treatment for the bare Coulomb kernel. {choices: "ignore_g0", "gygi"}
 *  - permut_symm: false. If true, applies 4-/8-fold permutation symmetry to 2-electron interaction. Only applies if factorization="none".
 *  - force_real: false. If true, forces the 2-electron interaction tensor to be real. 
 *  - factorization_type: "cholesky", Type of factorization. {choices: "none", "cholesky", "cholesky_high_memory", "choleksy_from_4index", "thc"}
 *  - thresh: 1e-6. Threshold used if factorization is requested.
 *  Parameters used by quasiparticle algorithm:
 *  - ac_alg: Algorithm for analytic continuation, default:pade {choices: pade}
 *  - eta: Smearing parameter: default:1e-6
 *  - Nfit: Number of terms in AC fit, default: 30
 *  - off_diag_mode: Off diagonal treatment, default: qp_energy. {choices: fermi, qp_energy} 
 */
template<typename eri_t>
void gw_downfold(eri_t &eri, ptree &pt) {
  std::string err = std::string("gw_downfold - Incorrect input - ");
  reject_fixed_mu(pt, "gw_downfold");
  auto prefix = io::get_value<std::string>(pt,"prefix",err+"prefix");
  auto outdir = io::get_value_with_default<std::string>(pt,"outdir","./");
  auto wannier_file = io::get_value<std::string>(pt,"wannier_file",err+"wannier_file");
  auto trans_home_cell = io::get_value_with_default<bool>(pt,"translate_home_cell",false);

  // two-body downfolding options
  auto div_treatment = io::get_value_with_default<std::string>(pt, "div_treatment", "gygi");
  auto hf_div_treatment = io::get_value_with_default<std::string>(pt, "hf_div_treatment", "gygi");
  auto factorization_type = io::get_value_with_default<std::string>(pt, "factorization_type", "cholesky");
  io::tolower(div_treatment);
  io::tolower(hf_div_treatment);
  io::tolower(factorization_type);
  check_bare_div_treatment(div_treatment, hf_div_treatment, "hf_div_treatment");

  utils::check( factorization_type=="none"                  or
                factorization_type=="cholesky"              or
                factorization_type=="cholesky_high_memory"  or
                factorization_type=="cholesky_from_4index"  or
                factorization_type=="thc",
                " downfold_2e: Invalid factorization_type: {}", factorization_type);

  auto mf = eri.MF();

  // mbpt and model output
  std::string output = outdir + "/" + prefix;

  utils::check(std::filesystem::exists(output+".mbpt.h5"),
               "gw_downfolding: {}.mbpt.h5, does not exist!", output);

  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(output+".mbpt.h5", false));
  // create MBstate object to store the state of the downfolding
  MBState mb_state(ft, output, mf, wannier_file, trans_home_cell, false);

  // Two-body Hamiltonian
  embed_eri_t embed_eri(*mf, div_treatment, hf_div_treatment, "model_static");
  embed_eri.downfolding_crpa(eri, mb_state, pt, "crpa", factorization_type,
                             io::get_value_with_default<double>(pt, "thresh", 1e-6));

  // one body hamiltonian
  auto ac_alg  = io::get_value_with_default<std::string>(pt,"ac_alg","pade");
  auto off_diag_mode = io::get_value_with_default<std::string>(pt,"off_diag_mode","qp_energy");
  io::tolower(ac_alg);
  io::tolower(off_diag_mode);
  utils::check(off_diag_mode=="fermi" or off_diag_mode=="qp_energy",
               "unknown off_diag_mode: {}. Valid options are \"fermi\" and \"qp_energy\"");
  qp_params_t qp_params(
      "sc", ac_alg,
      io::get_value_with_default<int>(pt,"Nfit",30),
      io::get_value_with_default<double>(pt,"eta", M_PI/ft.beta()),
      1e-8, "qpscf", false, off_diag_mode);
  embed_t embed(*mf, wannier_file, trans_home_cell);
  pt.put("update_dc", true);
  pt.put("dc_type", "gw");
  embed.downfolding(mb_state, pt, &qp_params, "model_static");
}

void dmft_embed_with_projector_from_h5(std::shared_ptr<mf::MF> mf, ptree const& pt,
                std::optional<std::map<std::string, nda::array<ComplexType, 4> > > local_hf_potentials,
                std::optional<std::map<std::string, nda::array<ComplexType, 5> > > local_selfenergies) {
  std::string err = std::string("dmft_embed - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt,"prefix",err+"prefix");
  auto outdir = io::get_value_with_default<std::string>(pt,"outdir","./");

  std::unique_ptr<iter_scf::iter_scf_t> iter_solver;
  if (io::get_value_with_default<bool>(pt,"iter_alg.enable", true)) {
    iter_solver = std::make_unique<iter_scf::iter_scf_t>(iter_scf::make_iter_scf(pt, 1.0));
  } else {
    iter_solver = nullptr;
  }
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(outdir+"/"+prefix+".mbpt.h5", false));
  MBState mb_state(ft, outdir+"/"+prefix, mf,
                   io::get_value<std::string>(pt,"wannier_file",err+"wannier_file"),
                   io::get_value_with_default<bool>(pt,"translate_home_cell",false), false);
  if (local_hf_potentials and local_selfenergies) {
    mb_state.set_local_hf_potentials(std::move(local_hf_potentials.value()));
    mb_state.set_local_selfenergies(std::move(local_selfenergies.value()));
    local_hf_potentials.reset();
    local_selfenergies.reset();
  }

  auto dyson = simple_dyson(mf.get(), &ft, mb_state.coqui_prefix,
                            io::get_value_with_default<double>(pt,"mu_tolerance", 1e-9),
                            io::get_value_with_default<std::string>(pt, "mu_update_alg", "midpoint"));
  set_fixed_mu(dyson, pt);

  embed_t embed(*mf);
  embed.dmft_embed(mb_state, dyson, iter_solver.get(),
                   io::get_value_with_default<bool>(pt,"qp_approx_mbpt",false),
                   io::get_value_with_default<bool>(pt,"corr_only",false));
  // Mark an embedding step run at a fixed chemical potential (see chkpt::dump_fixed_mu)
  chkpt::dump_fixed_mu(mf->mpi()->comm, mb_state.coqui_prefix+".mbpt.h5", dyson.fixed_mu(), "embed");
}

void dmft_embed(std::shared_ptr<mf::MF> mf, ptree const& pt,
                nda::array<ComplexType, 5> const& projector_ksIai,
                nda::array<long, 3> const& band_window,
                nda::array<RealType, 2> const& kpts_crys,
                std::optional<std::map<std::string, nda::array<ComplexType, 4> > > local_hf_potentials,
                std::optional<std::map<std::string, nda::array<ComplexType, 5> > > local_selfenergies) {
  std::string err = std::string("dmft_embed - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt,"prefix",err+"prefix");
  auto outdir = io::get_value_with_default<std::string>(pt,"outdir","./");

  std::unique_ptr<iter_scf::iter_scf_t> iter_solver;
  if (io::get_value_with_default<bool>(pt,"iter_alg.enable", true)) {
    iter_solver = std::make_unique<iter_scf::iter_scf_t>(iter_scf::make_iter_scf(pt, 1.0));
  } else {
    iter_solver = nullptr;
  }
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(outdir+"/"+prefix+".mbpt.h5", false));
  MBState mb_state(ft, outdir+"/"+prefix, mf,
                   projector_ksIai, band_window, kpts_crys,
                   io::get_value_with_default<bool>(pt,"translate_home_cell",false), false);
  if (local_hf_potentials and local_selfenergies) {
    mb_state.set_local_hf_potentials(std::move(local_hf_potentials.value()));
    mb_state.set_local_selfenergies(std::move(local_selfenergies.value()));
    local_hf_potentials.reset();
    local_selfenergies.reset();
  }

  auto dyson = simple_dyson(mf.get(), &ft, mb_state.coqui_prefix,
                            io::get_value_with_default<double>(pt,"mu_tolerance", 1e-9),
                            io::get_value_with_default<std::string>(pt, "mu_update_alg", "midpoint"));
  set_fixed_mu(dyson, pt);

  embed_t embed(*mf);
  embed.dmft_embed(mb_state, dyson, iter_solver.get(),
                   io::get_value_with_default<bool>(pt,"qp_approx_mbpt",false),
                   io::get_value_with_default<bool>(pt,"corr_only",false));
  // Mark an embedding step run at a fixed chemical potential (see chkpt::dump_fixed_mu)
  chkpt::dump_fixed_mu(mf->mpi()->comm, mb_state.coqui_prefix+".mbpt.h5", dyson.fixed_mu(), "embed");
}


// instantiations
using mpi3::communicator;

template std::tuple<nda::array<ComplexType, 4>, nda::array<ComplexType, 5> >
downfold_coulomb_impl(thc_reader_t &, MBState&& mb_state, ptree const& pt,
                   std::optional<std::map<std::string, nda::array<ComplexType, 5> > > local_polarizabilities);

template std::tuple<nda::array<ComplexType, 4>, nda::array<ComplexType, 5> >
downfold_coulomb_with_projector_from_h5(
  thc_reader_t &, ptree const&, std::optional<std::map<std::string, nda::array<ComplexType, 5> > >);

template std::tuple<nda::array<ComplexType, 4>, nda::array<ComplexType, 5> >
downfold_coulomb(thc_reader_t &, ptree const&,
              nda::array<ComplexType, 5> const&,
              nda::array<long, 3> const&,
              nda::array<RealType, 2> const&,
              std::optional<std::map<std::string, nda::array<ComplexType, 5> > >);

template void downfolding_2e(
     thc_reader_t&, ptree const&, std::optional<std::map<std::string, nda::array<ComplexType, 5> > >);

template void hf_downfold(thc_reader_t&, ptree const&);
template void gw_downfold(thc_reader_t&, ptree&);

#define MBPT_INST(HF, HARTREE, EXCHANGE, CORR) \
template void mbpt(std::string, \
     mb_eri_t<HF, HARTREE, EXCHANGE, CORR>&,    \
     ptree const&);                             \
template void mbpt(std::string, \
     mb_eri_t<HF, HARTREE, EXCHANGE, CORR>&, \
     ptree const&,                             \
     nda::array<ComplexType, 5> const&,  \
     nda::array<long, 3> const&,   \
     nda::array<RealType, 2> const&,           \
     std::optional<std::map<std::string, nda::array<ComplexType, 5> > >);

// All combinations of thc/chol for 4 eri slots
  MBPT_INST(thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t)
  MBPT_INST(thc_reader_t, thc_reader_t, thc_reader_t, chol_reader_t)
  MBPT_INST(thc_reader_t, thc_reader_t, chol_reader_t, thc_reader_t)
  MBPT_INST(thc_reader_t, thc_reader_t, chol_reader_t, chol_reader_t)
  MBPT_INST(thc_reader_t, chol_reader_t, thc_reader_t, thc_reader_t)
  MBPT_INST(thc_reader_t, chol_reader_t, thc_reader_t, chol_reader_t)
  MBPT_INST(thc_reader_t, chol_reader_t, chol_reader_t, thc_reader_t)
  MBPT_INST(thc_reader_t, chol_reader_t, chol_reader_t, chol_reader_t)
  MBPT_INST(chol_reader_t, thc_reader_t, thc_reader_t, thc_reader_t)
  MBPT_INST(chol_reader_t, thc_reader_t, thc_reader_t, chol_reader_t)
  MBPT_INST(chol_reader_t, thc_reader_t, chol_reader_t, thc_reader_t)
  MBPT_INST(chol_reader_t, thc_reader_t, chol_reader_t, chol_reader_t)
  MBPT_INST(chol_reader_t, chol_reader_t, thc_reader_t, thc_reader_t)
  MBPT_INST(chol_reader_t, chol_reader_t, thc_reader_t, chol_reader_t)
  MBPT_INST(chol_reader_t, chol_reader_t, chol_reader_t, thc_reader_t)
  MBPT_INST(chol_reader_t, chol_reader_t, chol_reader_t, chol_reader_t)

#undef MBPT_INST

/**
 * Read the fixed chemical potential (a.u.) the ground state was run at, stashed on
 * the checkpoint group `input_grp` ("scf" or "embed") by chkpt::dump_fixed_mu; nullopt
 * for a ground state that searched for the number of electrons.
 */
template<typename mpi_context_t>
std::optional<double> read_fixed_mu(mpi_context_t& mpi,
                                        const std::string& input_file,
                                        const std::string& input_grp)
{
  double mu[2] = {0.0, 0.0};  // {found, value}
  if (mpi.comm.root()) {
    h5::file file(input_file, 'r');
    auto root_grp = h5::group(file);
    if (root_grp.has_subgroup(input_grp)) {
      auto grp = root_grp.open_group(input_grp);
      if (grp.has_dataset("fixed_mu")) {
        mu[0] = 1.0;
        h5::h5_read(grp, "fixed_mu", mu[1]);
      }
    }
  }
  mpi.comm.broadcast_n(mu, 2, 0);
  if (mu[0] == 0.0) return std::nullopt;
  return mu[1];
}

/**
 * Unified linear response calculation.
 *
 * Runs the LR SCF loop with configurable Hartree, Exchange, and GW self-energy components:
 *   ΔH0 → ΔG → ΔDm → [ΔF] → [ΔΣ] → ΔG → ... (iterate until convergence)
 *
 * Several perturbations at the same q are solved in one call: the unperturbed
 * state, the screened interaction, the G^R/G(iω) caches and the solvers are set
 * up once and reused, and each perturbation is written to its own
 * "linear_response/mode{m}" group. This is the whole reason the ΔH0 argument
 * carries a leading mode axis. q_vec is fixed for the call — the driver and all
 * its solvers latch it at construction.
 *
 * @param eri              - [INPUT] ERI handler (must be THC)
 * @param pt               - [INPUT] Parameters as property tree
 * @param q_vec            - [INPUT] Perturbation wavevector in crystal coords (3,)
 * @param DeltaH0_mskij    - [INPUT] Perturbations (nmodes, ns, nk, nb, nb), root only
 * @param DeltaH_mwskij_root - [INPUT] Optional dynamic source ΔH(iω) (nmodes, nw_f, ns, nk, nb, nb), root only
 *                           (see MBPT_drivers.h)
 *
 * Kernel and SCF keys read from `pt`:
 *   include_hartree        ΔJ in the SCF loop (default true)
 *   include_exchange       ΔK in the SCF loop (default true)
 *   gw_mode                GW self-energy: "none" (default), "fixed_W"
 *                          (ΔΣ = -ΔG⊙W) or "full" (ΔΣ = -ΔG⊙W - G⊙ΔW)
 *   method                 method-ladder alias ("none"/"Hartree"/"HF"/"GW0"/"GW")
 *                          that overrides the three keys above, or "HSEX".
 *   exclude_hartree_head   ΔJ uses V̄(q) = V(q) minus the G = 0 term of the THC's
 *                          q image (default false); requires the Hartree rung
 *   precond_method         static kernel ("none"/"Hartree"/"HF"/"HSEX", default
 *                          "none") used only as the preconditioner of GCR or
 *                          damping, and its solution of ΔH0 is the start of the
 *                          iteration (it excludes DeltaX/DeltaV_qPQ, which
 *                          max_iter = 0 rejects). Requires a Σ kernel; changes the
 *                          rate of a converged run, not its answer.
 *   precond_tol,           inner stop ‖r_in‖ ≤ precond_tol·‖K_pc χ r‖ (default
 *   precond_max_iter       0.01) and inner sweep cap (default 10)
 *   max_iter, tol          SCF iterations (1 = one-shot, default 50; 0 returns the
 *                          start: the preconditioner solution of ΔH0, or the
 *                          non-interacting response without one) and tolerance
 *                          (default 1e-8; 0 runs exactly max_iter iterations)
 *   lr_hessian             free-energy hessian: "none" (default), "plain"
 *                          (hessian only, no extra kernel evaluation) or "symmetric"
 *                          (plain + the stationary functional)
 *   fix_density            compute Δμ to enforce ΔN = 0 (default false)
 *   reuse_W                take the W operands (W_c(t,R), plus W_full(iω),
 *                          W_c(iν=0) and the GW+EDMFT W^loc(iω) when the run
 *                          needs them) and the ε⁻¹ heads from the process-wide
 *                          cache if a kept set holds what this call needs,
 *                          otherwise build them from the source and keep them
 *                          (default false; release_lr_W_cache() drops them).
 *                          The caller guarantees that the kept W belongs to
 *                          this call's ground state, THC and projector
 *   perturbation_symmetry  solve one partner per irrep of the sources on response stars (run_lr_partners). Unset:
 *                          thc_symmetry; a run that cannot take that path solves on the full BZ. true: abort then
 *   thc_symmetry           true: h_int is the full-BZ view of a THC with the symmetry among its points (default false)
 *   translate_home_cell    translate the local projector to the home cell (default false;
 *                          read only when the local projection is requested)
 *   response_div_treatment div_treatment of the head of the response Δε⁻¹ (ΔW rung, in the G·ΔW term of ΔΣ; used at q = 0
 *                          only). Default: that of the ground state, which gives the derivative of the ground-state map; with
 *                          thc_symmetry and "gygi", "gygi_closed" (select_response_div_treatment). The
 *                          equilibrium head (W_c) always has the ground-state treatment. Needs gw_mode = "full"; "_metal"
 *                          iff the ground state is, or "ignore_g0"
 *   iter_alg.{alg, mixing, max_subsp_size, diis_warmup}
 *                          "GCR" (default; "DIIS" with qp_static_sigma), "DIIS" or
 *                          "damping"; mixing 1.0; subspace 10 (GCR: 0 = chosen by
 *                          lr_setup); warmup 0
 *
 * @return Per-perturbation (number of iterations, final Δμ), each of length nmodes
 */
template<typename eri_t>
std::tuple<nda::array<long, 1>, nda::array<ComplexType, 1>>
                        run_lr_calc(eri_t &eri, ptree const& pt,
                                     nda::array<double, 1> const& q_vec,
                                     std::optional<nda::array<ComplexType, 5>> const& DeltaH0_mskij_root,
                                     std::optional<nda::array<ComplexType, 4>> const& DeltaX_left_root,
                                     std::optional<nda::array<ComplexType, 4>> const& DeltaX_right_root,
                                     std::optional<nda::array<ComplexType, 3>> const& DeltaV_qPQ_root,
                                     const lr_local_inputs* local,
                                     std::optional<nda::array<ComplexType, 6>> const& DeltaH_mwskij_root,
                                     bool replace_lr_results,
                                     const imag_axes_ft::IAFT* ft_in) {
  const double start = MPI_Wtime();
  auto mf = eri.corr_eri->get().MF();
  auto& mpi = eri.corr_eri->get().mpi();

  std::string err = std::string("run_lr_calc - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt, "prefix", err + "prefix");
  // NOTE: output must be an existing .mbpt.h5 checkpoint (dump_lr appends)
  auto output = io::get_value_with_default<std::string>(pt, "output", prefix);
  auto input_grp = io::get_value_with_default<std::string>(pt, "input_type", "scf");
  auto input_iter = io::get_value_with_default<long>(pt, "input_iter", -1);
  auto h0_source = io::get_value_with_default<std::string>(pt, "h0_source", "compute");
  // Explicit screened-interaction (W) file. Empty => auto-derive from the input
  // checkpoint's directory (thc_screened_interaction.h5).
  auto screened_interaction_file =
      io::get_value_with_default<std::string>(pt, "screened_interaction_file", "");
  // When true, recompute W from the checkpoint Green's function (RPA) instead
  // of reading it from disk.
  auto recompute_W = io::get_value_with_default<bool>(pt, "recompute_W", false);
  auto reuse_W = io::get_value_with_default<bool>(pt, "reuse_W", false);
  // Unperturbed reference: "checkpoint" (interacting G rebuilt from the
  // checkpoint F+Σ, default) or "mf_dft" (DFT/KS mean-field G0 built directly
  // from the mean-field eigenvalues/orbitals, for one-shot G0W0@DFT LR). In the
  // "mf_dft" case W0 is the RPA screened interaction from G0 (recompute_W is
  // forced on) and the checkpoint is used only for the IAFT grid + metadata.
  auto unperturbed = io::get_value_with_default<std::string>(pt, "unperturbed", "checkpoint");
  utils::check(unperturbed == "checkpoint" || unperturbed == "mf_dft",
               "run_lr_calc: unperturbed must be 'checkpoint' or 'mf_dft', got '{}'", unperturbed);
  // One-shot G0W0: store the two ΔΣ terms (dG0·W0, G0·dW0) separately.
  auto split_sigma_terms = io::get_value_with_default<bool>(pt, "split_sigma_terms", false);
  // true: h_int is the full-BZ view that Python made of a THC with the symmetry among its points
  const bool thc_symmetry = io::get_value_with_default<bool>(pt, "thc_symmetry", false);
  check_thc_symmetry(eri, pt);
  auto max_iter = io::get_value_with_default<int>(pt, "max_iter", 50);
  auto tol = io::get_value_with_default<double>(pt, "tol", 1e-8);
  utils::check(tol >= 0.0, "run_lr_calc: tol must be >= 0, got {}.", tol);
  auto fix_density = io::get_value_with_default<bool>(pt, "fix_density", false);

  // LR-qpGW: statify the dynamic ΔΣ(iω) into a static ΔV_QPGW each iteration
  // (frozen QP orbitals from the qpGW checkpoint). Uses W0=RPA[G_QP] (recompute_W
  // forced on).
  auto qp_static_sigma = io::get_value_with_default<bool>(pt, "qp_static_sigma", false);

  lr_iter_params iter_params = read_lr_iter_params(pt, qp_static_sigma);

  // Kernel-component ladder: none ⊂ Hartree ⊂ HF ⊂ GW0 ⊂ GW.
  //
  // "method" is an alias for a rung; when given it defines the kernel in place
  // of the include_hartree / include_exchange / gw_mode triple, so a caller never
  // has to keep the triple and the method name in sync.
  //
  // "precond_method" names a static kernel that only preconditions GCR: the
  // iteration always applies the full `method` kernel.
  auto method = io::get_value_with_default<std::string>(pt, "method", "");
  auto precond_method = io::get_value_with_default<std::string>(pt, "precond_method", "none");
  auto precond_tol = io::get_value_with_default<double>(pt, "precond_tol", lr_params{}.precond_tol);
  auto precond_max_iter = io::get_value_with_default<int>(pt, "precond_max_iter", lr_params{}.precond_max_iter);
  utils::check(precond_max_iter >= 1,
               "run_lr_calc: precond_max_iter must be >= 1, got {}.", precond_max_iter);

  auto gw_mode = io::get_value_with_default<std::string>(pt, "gw_mode", "none");
  utils::check(gw_mode == "none" || gw_mode == "fixed_W" || gw_mode == "full",
               "run_lr_calc: gw_mode must be 'none', 'fixed_W', or 'full', got '{}'",
               gw_mode);

  // "HSEX" expands to the HF mask plus lr_params::exchange_static_W (or
  // precond_hsex) rather than to a kernel_spec_from_method name; see that flag
  // for why it cannot be a mask component.
  const bool exchange_static_W = (method == "HSEX");
  const bool precond_hsex = (precond_method == "HSEX");
  if (method == "HSEX") method = "HF";
  const lr_kernel_spec total_kernel = !method.empty()
      ? kernel_spec_from_method(method)
      : lr_kernel_spec{io::get_value_with_default<bool>(pt, "include_hartree", true),
                       io::get_value_with_default<bool>(pt, "include_exchange", true),
                       gw_mode != "none", gw_mode == "full"};

  // LR-DFT: add the semilocal xc kernel to the direct channel, i.e. use
  // (V + Vxc)(q) in ΔJ. Deliberately an explicit opt-in rather than keyed off
  // the presence of a Vxc dataset in the THC: otherwise an --mbpt Hartree run
  // against a Vxc-carrying THC file would silently become LR-DFT.
  auto include_xc = io::get_value_with_default<bool>(pt, "include_xc", false);

  // Hartree rung with v̄ (no G = 0 term of v(q+G)): the self-consistency then yields
  // the macroscopically unscreened response χ̄. Exchange, W and the ladder keep the full v.
  auto exclude_hartree_head = io::get_value_with_default<bool>(pt, "exclude_hartree_head", false);
  utils::check(!exclude_hartree_head || total_kernel.hartree,
               "run_lr_calc: exclude_hartree_head = true requires the Hartree rung "
               "(include_hartree = true, or a method alias with Hartree).");

  // Head of the response Δε⁻¹ in the ΔW rung; empty: the div_treatment of the ground state
  auto response_div_treatment = io::tolower_copy(io::get_value_with_default<std::string>(pt, "response_div_treatment", ""));
  if (!response_div_treatment.empty()) {
    utils::check(total_kernel.sigma_G_dW,
                 "run_lr_calc: response_div_treatment '{}' applies to the ΔW rung and requires gw_mode='full'.", response_div_treatment);
    solvers::div_utils::check_response_div_treatment(response_div_treatment, "run_lr_calc");
  }

  // Aux-basis (THC) Fock matrices F_PQ / ΔF_PQ, consumed only by the DeltaX/IBC
  // ΔΔF curvature post-processors in Python. Opt-in, because they are
  // (nspin, nkpts_ibz, Np, Np): at production Np they dwarf every other LR
  // output (~13 GB per array at Np = 3.7k) in the checkpoint, and capturing
  // ΔF_PQ costs one extra lr_hf::evaluate on the converged ΔDm. Runs that do
  // not do IBC should never pay for them.
  auto output_aux_fock = io::get_value_with_default<bool>(pt, "output_aux_fock", false);
  // lr_hessian: none | plain (Tr ΔH0 ΔDm only, no extra cost) | symmetric (plain +
  // stationary functional: one extra Dyson solve per perturbation, two striped ω
  // stores). Anything but "none" adds the top-level linear_response/hessian*
  // datasets to the checkpoint; off by default, so the default output is unchanged.
  auto hessian_mode = io::get_value_with_default<std::string>(pt, "lr_hessian", "none");
  utils::check(hessian_mode == "none" || hessian_mode == "plain" || hessian_mode == "symmetric",
               "run_lr_calc: lr_hessian must be 'none', 'plain' or 'symmetric', got '{}'.",
               hessian_mode);
  const bool hessian = (hessian_mode != "none");
  const bool hessian_stationary = (hessian_mode == "symmetric");

  // LR output volume.
  //   save_response — false: the per-mode ΔDm, ΔF and ΔΣ are not written (default true).
  //   save_DeltaG — write DeltaG_tskij (default false). It is the biggest LR dataset; only the
  //     IBC/finite-difference post-processing reads it back.
  //   nbnd_save   — keep only the leading nbnd_save x nbnd_save band block of the
  //     imaginary-time arrays. The result is a protected-band block, not a
  //     full-basis object; each trimmed dataset says so via an "nbnd_save"
  //     attribute. Absent = no trim.
  auto save_DeltaG = io::get_value_with_default<bool>(pt, "save_DeltaG", false);
  const bool save_response = io::get_value_with_default<bool>(pt, "save_response", true);
  std::optional<long> nbnd_save;
  if (io::check_exists<long>(pt, "nbnd_save")) {
    nbnd_save = io::get_value<long>(pt, "nbnd_save");
  }
  if (include_xc) {
    utils::check(total_kernel.hartree,
                 "run_lr_calc: include_xc = true requires include_hartree = true.");
    utils::check(!total_kernel.exchange,
                 "run_lr_calc: include_xc = true is incompatible with "
                 "include_exchange = true. The semilocal xc kernel contracts with "
                 "the diagonal density response only; LR-DFT is include_hartree = "
                 "true, include_exchange = false.");
    utils::check(!total_kernel.has_sigma(),
                 "run_lr_calc: include_xc = true is incompatible with a GW self-energy "
                 "(gw_mode != none): f_xc and ΔΣ_GW both carry the correlation "
                 "response, so the two together double-count it. include_xc works only "
                 "in the Hartree mode.");
    utils::check(not mf->is_parent_unfold_view(),
                 "run_lr_calc: include_xc = true is not supported on a full_bz_view (the view carries no xc kernel); "
                 "use an unfolded full-BZ mean field and its THC.");
    utils::check(eri.corr_eri->get().has_Vxc(),
                 "run_lr_calc: include_xc = true but the THC integrals carry no "
                 "xc-kernel matrix. Rebuild the THC with 'Vxc_file' set (deleting "
                 "any stale THC checkpoint first), or set include_xc = false.");
  }

  if (qp_static_sigma) {
    utils::check(unperturbed == "checkpoint",
                 "run_lr_calc: qp_static_sigma requires unperturbed='checkpoint' (a qpGW checkpoint).");
    utils::check(total_kernel.has_sigma(),
                 "run_lr_calc: qp_static_sigma requires a GW self-energy (gw_mode != none).");
    utils::check(!split_sigma_terms,
                 "run_lr_calc: qp_static_sigma is incompatible with split_sigma_terms.");
    recompute_W = true;  // W0 = RPA[G_QP]
  }

  int has_pert_arrays = 0;
  if (mpi->comm.root())
    has_pert_arrays = (DeltaX_left_root.has_value() || DeltaX_right_root.has_value() ||
                       DeltaV_qPQ_root.has_value()) ? 1 : 0;
  mpi->comm.broadcast_n(&has_pert_arrays, 1, 0);

  // Dynamic source ΔH(iω): present on the root only, so the flag is broadcast. It enters the Dyson
  // pass and the hessian's left operand only, so every other source of the one-body term is rejected.
  int has_dynamic_source_int = (mpi->comm.root() && DeltaH_mwskij_root.has_value()) ? 1 : 0;
  mpi->comm.broadcast_n(&has_dynamic_source_int, 1, 0);
  const bool has_dynamic_source = (has_dynamic_source_int == 1);
  if (has_dynamic_source) {
    utils::check(!has_pert_arrays,
                 "run_lr_calc: the dynamic source DeltaH_mwskij is incompatible with the DeltaX (IBC) and "
                 "DeltaV_qPQ perturbations.");
    utils::check(!qp_static_sigma,
                 "run_lr_calc: the dynamic source DeltaH_mwskij is incompatible with qp_static_sigma, which "
                 "replaces the dynamic ΔΣ(iω) of the Dyson right-hand side by a static ΔV_QPGW.");
    utils::check(local == nullptr,
                 "run_lr_calc: the dynamic source DeltaH_mwskij is incompatible with the local projection "
                 "(embedding).");
  }

  // Scope of the LR hessian ("plain" or "symmetric"): the bare-vertex path. Both
  // exclusions are places where its algebra stops holding rather than places it
  // merely has not been tested.
  if (hessian) {
    // IBC / δX / δV: the left vertex handed to the hessian contraction is then
    // not the ΔH0 that drives the equation, so the functional is no longer the
    // second derivative of one functional and would need the adjoint solve.
    utils::check(!has_pert_arrays,
                 "run_lr_calc: lr_hessian ('plain' or 'symmetric') is incompatible "
                 "with the DeltaX (IBC) and DeltaV_qPQ perturbations: the left "
                 "vertex is then not the ΔH0 that drives the equation, so the "
                 "hessian is not a second derivative of a single functional.");
    // qpGW static map: the mixed/tracked quantity is the static ΔV_QPGW rather
    // than ΔΣ(iω), and the effective kernel carries the lr_qp_approx
    // statification, so the raw-ΔΣ algebra does not carry over.
    utils::check(!qp_static_sigma,
                 "run_lr_calc: lr_hessian is incompatible with "
                 "qp_static_sigma. In qp mode the accelerator tracks the static "
                 "ΔV_QPGW instead of ΔΣ(iω) and the kernel includes the qp "
                 "statification, so the functional's raw-ΔΣ algebra does not hold.");
  }

  // DeltaX / DeltaV_qPQ enter only through the kernel, which max_iter = 0 never evaluates.
  utils::check(max_iter > 0 || !has_pert_arrays,
               "run_lr_calc: max_iter = 0 makes no kernel evaluation, so DeltaX (IBC) "
               "and DeltaV_qPQ would not enter the result.");

  // IBC (DeltaX) for spinors: lr_precompute_V_HF_PQ has no npol > 1 Hartree term.
  if (mf->npol() > 1) {
    int has_deltax_pol = 0;
    if (mpi->comm.root())
      has_deltax_pol = (DeltaX_left_root.has_value() && DeltaX_right_root.has_value()) ? 1 : 0;
    mpi->comm.broadcast_n(&has_deltax_pol, 1, 0);
    utils::check(!has_deltax_pol,
                 "run_lr_calc: the DeltaX (IBC) correction is not supported for "
                 "npol = {} (spinor) mean fields: the unperturbed aux-basis V_HF "
                 "it builds has no npol > 1 Hartree term.", mf->npol());
  }

  // GCR preconditioner: a static kernel, applied only to map the residual to the
  // next search direction. All its preconditions are checked here, before the
  // ERI and W are loaded.
  lr_kernel_spec precond_kernel;
  utils::check(precond_method == "none" || precond_method == "Hartree" ||
               precond_method == "HF" || precond_method == "HSEX",
               "run_lr_calc: unknown precond_method '{}'. Must be one of 'none', "
               "'Hartree', 'HF', 'HSEX'.", precond_method);
  if (precond_method != "none") {
    precond_kernel = kernel_spec_from_method(precond_hsex ? "HF" : precond_method);
    utils::check(total_kernel.has_sigma(),
                 "run_lr_calc: precond_method = '{}' requires a kernel with a "
                 "self-energy; method ({}) is already static, so run it directly.",
                 precond_method, total_kernel.to_string());
    utils::check(iter_params.alg == "GCR" || iter_params.alg == "damping",
                 "run_lr_calc: precond_method = '{}' requires iter_alg 'GCR' or "
                 "'damping', got '{}'.", precond_method, iter_params.alg);
    utils::check(!qp_static_sigma,
                 "run_lr_calc: precond_method = '{}' is incompatible with "
                 "qp_static_sigma, which iterates by DIIS only.", precond_method);
    // The split terms are those of one kernel evaluation at V = ΔH0, while a
    // preconditioned run evaluates the kernel at its start M⁻¹ ΔH0.
    utils::check(!split_sigma_terms,
                 "run_lr_calc: precond_method = '{}' is incompatible with "
                 "split_sigma_terms, whose terms are one step from V = ΔH0.", precond_method);
  }
  std::string input_file = prefix + ".mbpt.h5";
  utils::check(std::filesystem::exists(input_file),
               "run_lr_calc: Input checkpoint {} does not exist!", input_file);

  // A full_bz_view mean field reads the IBZ checkpoint and expands it in memory (load_lr_unperturbed_state); the
  // inputs below have no such expansion
  if (mf->is_parent_unfold_view()) {
    utils::check(!qp_static_sigma, "run_lr_calc: qp_static_sigma is not supported on a full_bz_view.");
    utils::check(local == nullptr,
                 "run_lr_calc: the local projection (embedding) is not supported on a full_bz_view.");
    utils::check(!has_pert_arrays, "run_lr_calc: DeltaX (IBC) and DeltaV_qPQ are not supported on a full_bz_view.");
    utils::check(recompute_W or not (total_kernel.has_sigma() or exchange_static_W or precond_hsex),
                 "run_lr_calc: a stored W has the IBZ q points of the ground state and cannot be read on a full_bz_view "
                 "mean field; pass recompute_W=True.");
  }

  utils::memlog("run_lr_calc: entry");

  // fix_density imposes dN = 0 on a ground state that searched for the number of electrons
  if (fix_density) {
    auto fixed_mu = read_fixed_mu(*mpi, input_file, input_grp);
    utils::check(!fixed_mu.has_value(),
                 "run_lr_calc: fix_density = true is not meaningful on a ground state converged at a fixed "
                 "chemical potential (mu = {} a.u. in {}/{}/fixed_mu); use fix_density = false.",
                 fixed_mu.value_or(0.0), input_file, input_grp);
  }

  // Validate checkpoint contains required data. The "mf_dft" reference rebuilds
  // G0 from the mean field and reads only IAFT + metadata from the checkpoint,
  // so it does not require the SCF F/Σ groups.
  if (unperturbed == "checkpoint") {
    h5::file file(input_file, 'r');
    auto root = h5::group(file);
    utils::check(root.has_subgroup(input_grp),
                 "run_lr_calc: Checkpoint {} does not contain '{}/' group. "
                 "Run HF or GW calculation first.", input_file, input_grp);
    auto grp = root.open_group(input_grp);
    if (input_iter == -1) {
      utils::check(grp.has_dataset("final_iter"),
                   "run_lr_calc: Checkpoint {}/{}/ missing 'final_iter'. "
                   "SCF calculation may not have completed.", input_file, input_grp);
    } else {
      utils::check(grp.has_subgroup("iter" + std::to_string(input_iter)),
                   "run_lr_calc: Checkpoint {}/{}/ does not contain 'iter{}'. "
                   "Check input_iter parameter.", input_file, input_grp, input_iter);
    }
  }

  // An LR run must reproduce the divergence treatment of the ground state it linearizes: the q→0 head of Σ_GW is the
  // exchange Madelung term screened by ε⁻¹, so the correlation and exchange corrections only cancel (exactly, in a metal)
  // when both are built the way the unperturbed run built them. Hence neither is a free parameter here: both come from the
  // checkpoint. The one exception is unperturbed='mf_dft', where W0 is built fresh from the DFT G0 and the mean-field
  // checkpoint carries no ground-state value to inherit.
  utils::check(unperturbed == "mf_dft" or !io::check_child_exists(pt, "div_treatment"),
               "run_lr_calc: 'div_treatment' is not accepted for unperturbed='{}'. "
               "The LR run always reuses the ground-state value read from "
               "'{}/div_treatment' in {}, so that ΔΣ matches how Σ was built. "
               "Remove the argument (it is only meaningful for unperturbed='mf_dft').",
               unperturbed, input_grp, input_file);

  // with unperturbed='mf_dft' the value comes from pt (else read_div_treatment checks the checkpoint's)
  if (unperturbed == "mf_dft") check_lr_div_treatment(io::get_value_with_default<std::string>(pt, "div_treatment", "gygi"));
  utils::check(!split_sigma_terms || total_kernel.sigma_G_dW, "run_lr_calc: split_sigma_terms requires gw_mode='full'.");

  // perturbation_symmetry: one irrep partner per solve on the stars of its subgroup, W from the IBZ (run_lr_partners).
  // Unset: thc_symmetry. A run that cannot take that path aborts if it was asked for, else every perturbation is solved on
  // the full BZ. The mean field, the THC and the options are checked here, before anything is written; the checks that need
  // the sources (run_lr_partners) come after record_lr_grid has written the grid to an output without one.
  std::optional<bool> perturbation_symmetry;
  if (io::check_child_exists(pt, "perturbation_symmetry"))
    perturbation_symmetry = io::get_value<bool>(pt, "perturbation_symmetry", "perturbation_symmetry");
  bool partner_path = perturbation_symmetry.value_or(thc_symmetry);
  auto leave_partner_path = [&](std::string const& reason) {
    utils::check(!perturbation_symmetry.value_or(false),
                 "run_lr_calc: perturbation_symmetry = true, but the run cannot take the irrep-partner path: {}.", reason);
    app_log(1, "run_lr_calc: the symmetry is not used for the perturbations ({}); they are solved on the full BZ.", reason);
    partner_path = false;
  };
  lr_partner_options partner_options;
  lr_params partner_settings;
  if (partner_path) {
    utils::check(!nbnd_save or (*nbnd_save >= 0 and *nbnd_save <= mf->nbnd()), "run_lr_calc: nbnd_save must be in [0, {}]",
                 mf->nbnd());
    partner_settings.kernel = total_kernel;
    partner_settings.precond_kernel = precond_kernel;
    partner_settings.precond_hsex = precond_hsex;
    partner_settings.precond_tol = precond_tol;
    partner_settings.precond_max_iter = precond_max_iter;
    partner_settings.iter_params = iter_params;
    partner_settings.max_iter = max_iter;
    partner_settings.tol = tol;
    partner_settings.fix_density = fix_density;
    partner_settings.hessian_stationary = hessian_stationary;
    partner_settings.save_DeltaG = save_DeltaG;
    partner_settings.exclude_hartree_head = exclude_hartree_head;
    partner_settings.split_sigma_terms = split_sigma_terms;
    partner_options = {
        .exchange_static_W = exchange_static_W, .unperturbed = unperturbed,
        .recompute_W = recompute_W, .dynamic_source = has_dynamic_source, .embedding = local != nullptr,
        .ibc_or_DeltaV = has_pert_arrays != 0, .qp_static_sigma = qp_static_sigma,
        .include_xc = include_xc, .output_aux_fock = output_aux_fock,
        .prefix = prefix, .input_grp = input_grp, .h0_source = h0_source, .input_iter = input_iter,
        .response_div_treatment = response_div_treatment, .thc_symmetry = thc_symmetry, .hessian = hessian,
        .w_irrep_blocks = io::get_value_with_default<bool>(pt, "w_irrep_blocks", false),
        .save_response = save_response,
        .output = output, .precond_method = precond_method != "none" ? precond_method : std::string(),
        .nbnd_save = nbnd_save, .replace_lr_results = replace_lr_results};
    if (unperturbed == "mf_dft") partner_options.div_treatment = io::get_value_with_default<std::string>(pt, "div_treatment", "gygi");
    const auto reason = partner_path_ineligible_reason(eri.corr_eri->get(), {q_vec(0), q_vec(1), q_vec(2)}, partner_settings,
                                                       partner_options);
    if (!reason.empty()) leave_partner_path(reason);
  }

  utils::TimerManager lr_init_timer;
  for (auto& v : {"LR_INIT", "LR_INIT_DYSON", "LR_INIT_READ_SCF",
                  "LR_INIT_UPDATE_G", "LR_INIT_LOAD_W", "LR_INIT_GS_LOCAL",
                  "LR_DUMP"}) {
    lr_init_timer.add(v);
  }
  lr_init_timer.start("LR_INIT");

  // IAFT of the checkpoint: the caller's, else read from it
  imag_axes_ft::IAFT ft(ft_in ? *ft_in : imag_axes_ft::read_iaft(input_file, false));

  record_lr_grid(*mpi, prefix, output, ft, /*replaces_results=*/replace_lr_results);

  if (partner_path) {
    app_log(2, "run_lr_calc timer: {:<52s} {:9.3f} s", "input checks, read_iaft, output grid", MPI_Wtime() - start);
    auto result = run_lr_partners(mpi, eri.corr_eri->get(), ft, {q_vec(0), q_vec(1), q_vec(2)},
                                  partner_settings, partner_options, DeltaH0_mskij_root);
    if (auto const* reason = std::get_if<std::string>(&result)) {
      leave_partner_path(*reason);
    } else {
      if (reuse_W) app_log(2, "run_lr_calc: reuse_W has no effect on the irrep partners (W is solved on the IBZ q points)");
      auto& [niter, Delta_mu] = std::get<0>(result);
      app_log(2, "run_lr_calc timer: {:<52s} {:9.3f} s", "total", MPI_Wtime() - start);
      utils::memlog("run_lr_calc: exit (irrep partners)");
      return std::make_tuple(std::move(niter), std::move(Delta_mu));
    }
  }

  utils::check(!mf->is_parent_unfold_view() || unperturbed == "checkpoint",
               "run_lr_calc: unperturbed = 'mf_dft' is not supported on a full_bz_view.");

  // Dyson solver and the unperturbed F, Σ, μ, G(τ), Dm, G(iω)
  auto state = load_lr_unperturbed_state(*mpi, *mf, ft, h0_source, prefix, input_grp, input_iter, unperturbed,
                                         lr_init_timer);
  auto& dyson = state.dyson;
  auto& sDm_skij = state.sDm_skij;
  auto& opt_sG_tskij = state.opt_sG_tskij;
  auto& sG_tskij = *opt_sG_tskij;
  auto& sG_wskij = state.sG_wskij;
  const double mu = state.mu;

  // LR-qpGW: read the frozen QP eigenbasis (C, ε) directly from the qpGW
  // checkpoint. The qpGW run stores its eigenbasis (MO_skia/E_ska), so we read
  // it rather than re-diagonalizing H0+F — re-diagonalization can introduce an
  // arbitrary gauge in the degenerate/near-degenerate subspaces.
  std::optional<math::shm::shared_array<Array_view_4D_t>> opt_sMO_qp;
  std::optional<math::shm::shared_array<nda::array_view<ComplexType, 3>>> opt_sE_qp;
  qp_params_t qp_params;
  if (qp_static_sigma) {
    opt_sMO_qp.emplace(math::shm::make_shared_array<Array_view_4D_t>(
        *mpi, {mf->nspin(), mf->nkpts_ibz(), mf->nbnd(), mf->nbnd()}));
    opt_sE_qp.emplace(math::shm::make_shared_array<nda::array_view<ComplexType, 3>>(
        *mpi, {mf->nspin(), mf->nkpts_ibz(), mf->nbnd()}));
    chkpt::check_nbnd_k(mpi->comm, *mf, prefix);
    chkpt::read_qp_MOs(mpi->node_comm, opt_sMO_qp.value(), opt_sE_qp.value(),
                       prefix, input_grp, input_iter);
    mpi->comm.barrier();

    // AC parameters: always read from the persisted qpGW values (dump_qp_params).
    std::string ac_alg, off_diag_mode;
    double eta = 0.0;
    int Nfit = 0;
    bool from_chkpt = chkpt::read_qp_params(mpi->comm, input_file,
                                            off_diag_mode, eta, ac_alg, Nfit);
    utils::check(from_chkpt,
                 "run_lr_calc: qp_static_sigma requires 'scf/qp_params' in {}. "
                 "Re-run qpGW so the AC parameters are persisted.", input_file);
    utils::check(off_diag_mode == "fermi" || off_diag_mode == "qp_energy",
                 "run_lr_calc: unknown off_diag_mode '{}'", off_diag_mode);
    qp_params = qp_params_t{"sc", ac_alg, Nfit, eta, 1e-8, "qpscf", false, off_diag_mode};
    app_log(2, "LR-qpGW static map: off_diag_mode={}, ac_alg={}, Nfit={}, eta={:.6e} (from checkpoint)",
            off_diag_mode, ac_alg, Nfit, eta);
  }

  // Validate DeltaH0 shape on root, then broadcast the mode count.
  long nmodes = 0;
  if (mpi->comm.root()) {
    utils::check(DeltaH0_mskij_root.has_value(),
                 "run_lr_calc: DeltaH0_mskij must be provided on the MPI global root");
    auto const& dh = *DeltaH0_mskij_root;
    utils::check(dh.shape(1) == mf->nspin() &&
                 dh.shape(2) == mf->nkpts_ibz() &&
                 dh.shape(3) == mf->nbnd() &&
                 dh.shape(4) == mf->nbnd(),
                 "run_lr_calc: DeltaH0_mskij shape mismatch: expected (nmodes,{},{},{},{}), "
                 "got ({},{},{},{},{})",
                 mf->nspin(), mf->nkpts_ibz(), mf->nbnd(), mf->nbnd(),
                 dh.shape(0), dh.shape(1), dh.shape(2), dh.shape(3), dh.shape(4));
    utils::check(dh.shape(0) > 0, "run_lr_calc: DeltaH0_mskij has no perturbations.");
    nmodes = dh.shape(0);

    if (has_dynamic_source) {
      auto const& dw = *DeltaH_mwskij_root;
      utils::check(dw.shape() == std::array<long, 6>{nmodes, ft.nw_f(), mf->nspin(), mf->nkpts_ibz(),
                                                    mf->nbnd(), mf->nbnd()},
                   "run_lr_calc: DeltaH_mwskij shape mismatch: expected (nmodes,nw_f,ns,nk,nb,nb) = "
                   "({},{},{},{},{},{}), got ({},{},{},{},{},{})",
                   nmodes, ft.nw_f(), mf->nspin(), mf->nkpts_ibz(), mf->nbnd(), mf->nbnd(),
                   dw.shape(0), dw.shape(1), dw.shape(2), dw.shape(3), dw.shape(4), dw.shape(5));
    }
  }
  mpi->comm.broadcast_n(&nmodes, 1, 0);

  // The δX/δV IBC path is per-perturbation in a way this loop does not yet
  // handle: build_lr_ibc mixes mode-independent V_HF/F_PQ with the ΔF_ibc/ΔΣ_ibc
  // built from *this* δX, and lr_driver moves F_PQ_skij out of the IBC object on
  // the first solve, so perturbations 2..n would silently get no F_PQ. Batching
  // it needs DeltaX/DeltaV to grow a mode axis of their own.
  if (nmodes > 1) {
    utils::check(!DeltaX_left_root.has_value() && !DeltaX_right_root.has_value() &&
                 !DeltaV_qPQ_root.has_value(),
                 "run_lr_calc: batching {} perturbations in one call is not supported "
                 "together with DeltaX / DeltaV (the IBC correction is itself "
                 "per-perturbation). Call run_lr once per mode.", nmodes);
  }

  // Response arrays. The ΔH0 stack and the dynamic source ΔH(iω) stack are each copied once from the root into a
  // node-shared array (one copy per node); the per-mode solve and the hessian read mode m as a view of its slice.
  auto sDeltaH0_mskij = math::shm::make_shared_from_root_input<ComplexType, 5>(*mpi, DeltaH0_mskij_root);
  std::optional<math::shm::shared_array<Array_view_6D_t>> opt_sDeltaH_mwskij;
  if (has_dynamic_source) {
    opt_sDeltaH_mwskij.emplace(math::shm::make_shared_from_root_input<ComplexType, 6>(*mpi, DeltaH_mwskij_root));
  }
  auto sDeltaG_tskij = math::shm::make_shared_array<Array_view_5D_t>(
      *mpi, {ft.nt_f(), mf->nspin(), mf->nkpts_ibz(), mf->nbnd(), mf->nbnd()});
  auto sDeltaDm_skij = math::shm::make_shared_array<Array_view_4D_t>(
      *mpi, {mf->nspin(), mf->nkpts_ibz(), mf->nbnd(), mf->nbnd()});
  auto sDeltaF_skij = math::shm::make_shared_array<Array_view_4D_t>(
      *mpi, {mf->nspin(), mf->nkpts_ibz(), mf->nbnd(), mf->nbnd()});
  utils::memlog("run_lr_calc: after sDeltaG/sDeltaDm/sDeltaF alloc");
  // Only allocate ΔΣ array when GW is active
  const bool include_gw_sigma = total_kernel.has_sigma();
  std::optional<math::shm::shared_array<Array_view_5D_t>> opt_sDeltaSigma;
  if (include_gw_sigma) {
    opt_sDeltaSigma.emplace(math::shm::make_shared_array<Array_view_5D_t>(
        *mpi, {ft.nt_f(), mf->nspin(), mf->nkpts_ibz(), mf->nbnd(), mf->nbnd()}));
  }
  // Split-term output (one-shot G0W0): array for the G0·dW0 piece; the total
  // ΔΣ (= dG0·W_c0 + G0·dW0) stays in sDeltaSigma_tskij.
  std::optional<math::shm::shared_array<Array_view_5D_t>> opt_sDeltaSigma2;
  if (include_gw_sigma && split_sigma_terms) {
    opt_sDeltaSigma2.emplace(math::shm::make_shared_array<Array_view_5D_t>(
        *mpi, {ft.nt_f(), mf->nspin(), mf->nkpts_ibz(), mf->nbnd(), mf->nbnd()}));
  }

  // Embedding data: C and B^q (built once). The bosonic projector is node-shared and outlives the solves.
  // With local_polarizabilities the ground state is GW+EDMFT: its Π_imp, Π_dc enter W (recompute_W) and the
  // kernel includes the linearized double counting.
  std::optional<MBState> opt_mb_local;
  std::optional<math::shm::shared_array<Array_view_5D_t>> opt_sB_qIPab;
  std::optional<embedding_info> opt_embedding;
  const bool gw_edmft = local && local->local_polarizabilities.has_value();
  if (local) {
    utils::check(mf->nkpts_ibz() == mf->nkpts() and mf->nqpts_ibz() == mf->nqpts(),
                 "run_lr_calc: the local projection requires the full BZ (no k/q symmetry reduction).");
    utils::check(gw_edmft or !local->dc_cells.has_value(),
                 "run_lr_calc: projector_info[\"dc_cells\"] is the cell map of the double counting of a GW+EDMFT "
                 "ground state and requires local_polarizabilities.");
    utils::check(gw_edmft or !local->impurity_response.has_value(),
                 "run_lr_calc: lr_impurity_response requires a GW+EDMFT ground state (local_polarizabilities).");
    // Σ_imp and Π_imp of the impurity response enter only through the kernel.
    utils::check(max_iter > 0 or !local->impurity_response.has_value(),
                 "run_lr_calc: max_iter = 0 makes no kernel evaluation, so lr_impurity_response "
                 "would not enter the result.");
    if (gw_edmft) {
      utils::check(!local->impurity_response or nmodes == 1,
                   "run_lr_calc: lr_impurity_response is for a single perturbation (nmodes = {}). Call run_lr once per mode.",
                   nmodes);
      utils::check(local->dc_cells.has_value(),
                   "run_lr_calc: local_polarizabilities require projector_info[\"dc_cells\"] (ImpurityBlockMap.cell_args).");
      utils::check(include_gw_sigma,
                   "run_lr_calc: the double counting of a GW+EDMFT ground state requires gw_mode = fixed_W or full "
                   "(gw_mode = none has no Σ).");
      // The local polarizabilities replace a W file, so W has to be rebuilt from them.
      utils::check(recompute_W and unperturbed == "checkpoint",
                   "run_lr_calc: local_polarizabilities build the GW+EDMFT W in place of a W file; "
                   "they require recompute_W = true and unperturbed = 'checkpoint' (the DFT G0 of 'mf_dft' is not "
                   "a GW+EDMFT ground state).");
    }
    auto trans_home_cell = io::get_value_with_default<bool>(pt, "translate_home_cell", false);
    opt_mb_local.emplace(ft, prefix, mf, local->projector_ksIai, local->band_window, local->kpts_crys,
                         trans_home_cell, false);
    auto const& proj_boson = opt_mb_local->proj_boson.value();
    utils::check(proj_boson.nImps() == 1, "run_lr_calc: only a single impurity is supported (nImps = {}).",
                 proj_boson.nImps());
    if (gw_edmft) opt_mb_local->set_local_polarizabilities(*local->local_polarizabilities);
    opt_sB_qIPab.emplace(proj_boson.calc_bosonic_projector(eri.corr_eri->get()));
    opt_embedding.emplace();
    opt_embedding->C_skIai = proj_boson.C_skIai();
    opt_embedding->W_rng = proj_boson.W_rng();
    opt_embedding->B_qIPab.rebind(opt_sB_qIPab->local());
  }

  // The W operands this run reads, from the kernel, the HSEX exchange or preconditioner, and GW+EDMFT
  const lr_W_needs W_needs{.W_tRPQ = include_gw_sigma, .W_full = total_kernel.sigma_G_dW,
                           .Wc0 = exchange_static_W || precond_hsex, .Wloc_gs = gw_edmft};
  auto W = load_lr_W(*mpi, eri.corr_eri->get(), ft, input_file, input_grp, pt,
                     W_needs, recompute_W, reuse_W, screened_interaction_file,
                     unperturbed, &sG_tskij, gw_edmft ? &(*opt_mb_local) : nullptr, lr_init_timer);
  auto& div_treatment = W.div_treatment;
  auto& hf_div_treatment = W.hf_div_treatment;
  if (total_kernel.sigma_G_dW) {
    // "ignore_g0" drops the response head; otherwise the derivative of the fitted head is kept
    W.response_div_treatment =
        resolve_response_div_treatment(response_div_treatment, div_treatment, thc_symmetry, "run_lr_calc");
  }

  // Ground-state local factors of the double counting, on run_lr's own G and W as the ground state's
  // downfold_local_gf / downfold_coulomb: G^loc hermitized in τ with the imaginary part dropped (force_real), W^loc and V^loc
  // with the divergence corrections and the 8-fold permutation symmetry. W^loc is W - V (screened part only); V^loc is the bare term.
  // H^loc = P (H0 + F) P^† - μ is the 1/(iω)² moment of G^loc: H0, F and μ are those of the Dyson equation of G.
  nda::array<ComplexType, 5> Gloc_gs_tsIab, Wloc_gs_tabcd;
  nda::array<ComplexType, 4> Hloc_gs_sIab;
  nda::array<ComplexType, 4> Vloc_gs_abcd;
  // G_loc^pw(iω) = P⟨G_k(iω)⟩P† of the pointwise Dyson G, the G^loc of the Weiss field; built from sG_wskij
  // after lr_setup. force_real, as in the ground state's downfold_local_gf_w with its default.
  nda::array<ComplexType, 5> Gloc_gs_wsIab;
  if (gw_edmft) {
    lr_init_timer.start("LR_INIT_GS_LOCAL");
    auto& thc_l = eri.corr_eri->get();
    auto const& proj_boson = opt_mb_local->proj_boson.value();
    const long n = proj_boson.nImpOrbs();
    const long nt_half = (ft.nt_b() + 1) / 2;
    app_log(2, "Ground-state local factors G^loc, W^loc, V^loc of the double counting...");

    auto const& proj_f = proj_boson.proj_fermi();
    Gloc_gs_tsIab = proj_f.downfold_loc<true>(sG_tskij, "Gloc");
    Hloc_gs_sIab = proj_f.downfold_loc<true>(dyson.sH0_skij(), "H0_loc");
    Hloc_gs_sIab += proj_f.downfold_loc<true>(state.sF_skij, "F_loc");
    for (long s = 0; s < Hloc_gs_sIab.shape(0); ++s)
      for (long I = 0; I < Hloc_gs_sIab.shape(1); ++I)
        for (long a = 0; a < Hloc_gs_sIab.shape(2); ++a)
          Hloc_gs_sIab(s, I, a, a) -= mu;

    embed_eri_t embed_eri(*mf, div_treatment, hf_div_treatment, "default");
    if (!W.ops->Wloc_gs_wabcd) {  // not in the reuse_W cache: downfold the raw W_c(iω)
      W.ops->Wloc_gs_wabcd.emplace(embed_eri.downfold_W(thc_l, *W.opt_dWc_wqPQ, opt_sB_qIPab->local(), W.ops->eps_inv_head_w));
    }
    Wloc_gs_tabcd = nda::array<ComplexType, 5>(nt_half, n, n, n, n);
    ft.w_to_tau_PHsym(*W.ops->Wloc_gs_wabcd, Wloc_gs_tabcd);
    apply_permut_symm(Wloc_gs_tabcd, "8-fold", "Wloc");
    Vloc_gs_abcd = embed_eri.downfold_V(thc_l, opt_sB_qIPab->local());
    apply_permut_symm(Vloc_gs_abcd, "8-fold", "Vloc");

    local->dc_cells->check(n);
    opt_embedding->dc.emplace(embedding_info::dc_t{Gloc_gs_tsIab, chemistry_to_product_basis(Wloc_gs_tabcd), *local->dc_cells});

    // Impurity response: transformed to τ once; the kernel upfolds it in every pass. Zero when not given.
    opt_embedding->Sigma_imp_tsIab = nda::zeros<ComplexType>(ft.nt_f(), mf->nspin(), 1, n, n);
    opt_embedding->Pi_imp_tabcd = nda::zeros<ComplexType>(nt_half, n, n, n, n);
    if (local->impurity_response) {
      auto const& resp = *local->impurity_response;
      if (auto it = resp.find("Sigma"); it != resp.end()) {
        auto const& Sigma_w = it->second;
        utils::check(Sigma_w.shape() == std::array<long, 5>{ft.nw_f(), mf->nspin(), 1, n, n},
                     "run_lr_calc: lr_impurity_response['Sigma'] must have shape (nw_f, ns, 1, n, n) = ({}, {}, 1, {}, {}), "
                     "got ({}, {}, {}, {}, {}).", ft.nw_f(), mf->nspin(), n, n, Sigma_w.shape(0), Sigma_w.shape(1),
                     Sigma_w.shape(2), Sigma_w.shape(3), Sigma_w.shape(4));
        ft.w_to_tau(Sigma_w, opt_embedding->Sigma_imp_tsIab, imag_axes_ft::fermion);
      }
      if (auto it = resp.find("Pi"); it != resp.end()) {
        auto const& Pi_w = it->second;
        const long nw_half = (ft.nw_b() + 1) / 2;
        utils::check(Pi_w.shape() == std::array<long, 5>{nw_half, n, n, n, n},
                     "run_lr_calc: lr_impurity_response['Pi'] must have shape (nw_half, n, n, n, n) = ({}, {}, {}, {}, {}), "
                     "got ({}, {}, {}, {}, {}).", nw_half, n, n, n, n, Pi_w.shape(0), Pi_w.shape(1), Pi_w.shape(2),
                     Pi_w.shape(3), Pi_w.shape(4));
        utils::check(total_kernel.sigma_G_dW, "run_lr_calc: a Π impurity response needs the ΔW solve (gw_mode = full).");
        ft.w_to_tau_PHsym(Pi_w, opt_embedding->Pi_imp_tabcd);
      }
    }
    lr_init_timer.stop("LR_INIT_GS_LOCAL");
  }

  // The ground-state G(τ) is read only by the W recompute and the GW+EDMFT G^loc above; release it before the W
  // operands are built, so it is not held through the W transforms
  opt_sG_tskij.reset();
  build_lr_W_operands(*mpi, eri.corr_eri->get(), ft, W_needs, W);

  // Bcast presence flag for optional inputs so non-root ranks know whether
  // to participate in make_shared_from_root_input.
  using sArray_4D_t = math::shm::shared_array<Array_view_4D_t>;
  std::optional<sArray_4D_t> opt_sDeltaX_left, opt_sDeltaX_right;
  bool has_deltax_root = false;
  if (mpi->comm.root()) {
    has_deltax_root = DeltaX_left_root.has_value() && DeltaX_right_root.has_value();
  }
  int has_deltax_int = has_deltax_root ? 1 : 0;
  mpi->comm.broadcast_n(&has_deltax_int, 1, 0);
  if (has_deltax_int) {
    opt_sDeltaX_left.emplace(
        math::shm::make_shared_from_root_input<ComplexType, 4>(*mpi, DeltaX_left_root));
    opt_sDeltaX_right.emplace(
        math::shm::make_shared_from_root_input<ComplexType, 4>(*mpi, DeltaX_right_root));
  }

  using Array_view_3D_t = nda::array_view<ComplexType, 3>;
  using sArray_3D_t = math::shm::shared_array<Array_view_3D_t>;
  std::optional<sArray_3D_t> opt_sDeltaV_qPQ;
  bool has_dv_root = false;
  if (mpi->comm.root()) {
    has_dv_root = DeltaV_qPQ_root.has_value();
  }
  int has_dv_int = has_dv_root ? 1 : 0;
  mpi->comm.broadcast_n(&has_dv_int, 1, 0);
  if (has_dv_int) {
    opt_sDeltaV_qPQ.emplace(
        math::shm::make_shared_from_root_input<ComplexType, 3>(*mpi, DeltaV_qPQ_root));
  }

  lr_init_timer.stop("LR_INIT");
  app_log(2, "\n  LR_INIT timers");
  app_log(2, "  --------------");
  app_log(2, "    LR Init:                    {0:8.3f} sec  {1:4d} calls",
          lr_init_timer.elapsed("LR_INIT"), lr_init_timer.number_of_calls("LR_INIT"));
  app_log(2, "      - simple_dyson ctor:      {0:8.3f} sec  {1:4d} calls",
          lr_init_timer.elapsed("LR_INIT_DYSON"), lr_init_timer.number_of_calls("LR_INIT_DYSON"));
  app_log(2, "      - read_scf (F + Σ):       {0:8.3f} sec  {1:4d} calls",
          lr_init_timer.elapsed("LR_INIT_READ_SCF"), lr_init_timer.number_of_calls("LR_INIT_READ_SCF"));
  app_log(2, "      - update_G (G unpert.):   {0:8.3f} sec  {1:4d} calls",
          lr_init_timer.elapsed("LR_INIT_UPDATE_G"), lr_init_timer.number_of_calls("LR_INIT_UPDATE_G"));
  app_log(2, "      - load W + eps_inv_head:  {0:8.3f} sec  {1:4d} calls\n",
          lr_init_timer.elapsed("LR_INIT_LOAD_W"), lr_init_timer.number_of_calls("LR_INIT_LOAD_W"));

  utils::memlog("run_lr_calc: before driver.lr_setup");

  // Create lr_driver and run unified SCF loop
  lr_driver driver(dyson, q_vec);
  auto& thc = eri.corr_eri->get();
  auto* pDeltaSigma = opt_sDeltaSigma ? &(*opt_sDeltaSigma) : nullptr;
  auto* pDeltaSigma2 = opt_sDeltaSigma2 ? &(*opt_sDeltaSigma2) : nullptr;
  auto* pDeltaX_left = opt_sDeltaX_left ? &(*opt_sDeltaX_left) : nullptr;
  auto* pDeltaX_right = opt_sDeltaX_right ? &(*opt_sDeltaX_right) : nullptr;
  // Bind a view to the DeltaV shared window (lifetime tied to opt_sDeltaV_qPQ).
  std::optional<Array_view_3D_t> dv_view;
  if (opt_sDeltaV_qPQ) dv_view.emplace(opt_sDeltaV_qPQ->local());
  const Array_view_3D_t* pDeltaV_qPQ = dv_view ? &(*dv_view) : nullptr;
  // Pass unperturbed Dm for the DeltaX/DeltaV corrections
  const nda::array<ComplexType, 4>* Dm_ab_ptr = nullptr;
  nda::array<ComplexType, 4> Dm_ab_local;
  if (pDeltaX_left || pDeltaV_qPQ) {
    Dm_ab_local = sDm_skij.local();
    Dm_ab_ptr = &Dm_ab_local;
  }

  // LR-qpGW static-map inputs + output ΔV_QPGW array.
  std::optional<lr_qp_static_params> opt_qp_static;
  std::optional<math::shm::shared_array<Array_view_4D_t>> opt_sDeltaVcorr;
  if (qp_static_sigma) {
    lr_qp_static_params qps;
    qps.qp_params = qp_params;
    qps.sMO_skia = &opt_sMO_qp.value();
    qps.sE_ska = &opt_sE_qp.value();
    qps.mu = mu;
    opt_qp_static.emplace(qps);
    opt_sDeltaVcorr.emplace(math::shm::make_shared_array<Array_view_4D_t>(
        *mpi, {mf->nspin(), mf->nkpts_ibz(), mf->nbnd(), mf->nbnd()}));
  }
  const lr_qp_static_params* pQpStatic = opt_qp_static ? &(*opt_qp_static) : nullptr;
  auto* pDeltaVcorr = opt_sDeltaVcorr ? &(*opt_sDeltaVcorr) : nullptr;

  // Under output_aux_fock, catches the precomputed IBC aux→primary correction
  //   DeltaF_ibc = δX†·F_PQ·X + X†·F_PQ·δX
  // when DeltaX is in play, plus F_PQ (unperturbed V_HF in aux basis) and ΔF_PQ
  // (LR Fock in aux basis at convergence). The Python phonon post-processors build
  // the ΔΔF_ibc T1/T3 curvature terms from these; there is no C++ path for them.
  // All three ride the same flag so the default checkpoint keeps exactly the
  // dataset set it had before. Each is left at size 0 when its branch does not
  // run, and only the populated ones are persisted.
  nda::array<ComplexType, 4> DeltaF_ibc_skij;
  nda::array<ComplexType, 4> F_PQ_skij;
  nda::array<ComplexType, 4> DeltaF_PQ_skij;

  // One source record per mode, used by the mode's solve below and by the hessian: ΔH0_m, and ΔH_m(iω) iff the run has
  // a dynamic source
  std::vector<lr_mode_source> modes;
  for (long m = 0; m < nmodes; ++m) {
    modes.push_back({.DeltaH0 = sDeltaH0_mskij.local()(m, nda::ellipsis{})});
    if (has_dynamic_source) modes.back().DeltaH.emplace<1>(opt_sDeltaH_mwskij->local()(m, nda::ellipsis{}));
  }

  lr_params p;
  fill_lr_kernel_params(p, total_kernel, W);
  p.iter_params      = iter_params;
  p.max_iter         = max_iter;
  p.tol              = tol;
  p.fix_density      = fix_density;
  p.save_DeltaG      = save_DeltaG;  // dump_lr writes sDeltaG_tskij only under save_DeltaG
  p.include_xc       = include_xc;
  p.exclude_hartree_head = exclude_hartree_head;
  p.exchange_static_W  = exchange_static_W;
  p.sDeltaX_left     = pDeltaX_left;
  p.sDeltaX_right    = pDeltaX_right;
  p.Dm_ab            = Dm_ab_ptr;
  p.DeltaV_qPQ       = pDeltaV_qPQ;
  p.qp_static        = pQpStatic;
  p.embedding        = opt_embedding ? &(*opt_embedding) : nullptr;
  p.split_sigma_terms = (pDeltaSigma2 != nullptr);
  if (state.ibz_G_map) p.ibz_G_map = &*state.ibz_G_map;  // on a full-BZ view G(iω) is that of the IBZ
  if (io::get_value_with_default<bool>(pt, "w_irrep_blocks", false)) {
    utils::check(p.kernel.sigma_G_dW, "LR W blocks require gw_mode=full");
    p.w_irrep_blocks = std::make_shared<solvers::lr_w_irrep_cache>();
  }
  p.keep_F_PQ        = output_aux_fock;
  p.hessian_nmodes = hessian ? nmodes : 0;
  p.nmodes_dynamic_source = count_dynamic_modes(modes);
  // Mode 0's ΔH(iω) for lr_setup, which reads only its presence; set to mode m's in the mode loop
  if (has_dynamic_source) p.DeltaH_wskij.emplace(std::get<1>(modes[0].DeltaH));
  p.precond_kernel   = precond_kernel;
  p.precond_hsex     = precond_hsex;
  p.precond_tol      = precond_tol;
  p.precond_max_iter = precond_max_iter;
  p.hessian_stationary = hessian_stationary;

  driver.lr_setup(sG_wskij, thc, W.ops.get(), p);

  if (gw_edmft) {
    lr_init_timer.start("LR_INIT_GS_LOCAL_W");
    Gloc_gs_wsIab = local_G_omega_from_G(mpi->comm, ft, sG_wskij, opt_embedding->C_skIai,
                                         opt_embedding->W_rng, true);
    lr_init_timer.stop("LR_INIT_GS_LOCAL_W");
    app_log(2, "  - G_loc^pw(iw) from sG_wskij: {:.3f} sec", lr_init_timer.elapsed("LR_INIT_GS_LOCAL_W"));
    utils::memlog("run_lr_calc: after G_loc^pw(iw)");
  }

  nda::array<long, 1> niter_m(nmodes);
  nda::array<ComplexType, 1> Delta_mu_m(nmodes);

  // Stationary hessian estimator. Built before the mode loop: it owns the striped
  // per-mode stores, so its lifetime spans both passes. The k-weight and the spin
  // factor follow lr_dyson::compute_lr_Nelec, which is what makes the C++ matrices
  // directly comparable with the Python reference implementation.
  std::optional<lr_hessian_t> opt_hessian;
  if (hessian) {
    nda::array<double, 1> k_weight(mf->k_weight());
    const double spin_factor = (mf->nspin() == 1 && mf->npol() == 1) ? 2.0 : 1.0;
    opt_hessian.emplace(mpi, ft, k_weight, spin_factor, nmodes, include_gw_sigma,
                     mf->nspin(), mf->nkpts_ibz(), mf->nbnd(), /*plain_only=*/!hessian_stationary,
                     /*has_dynamic_source=*/has_dynamic_source);
  }

  for (long m = 0; m < nmodes; ++m) {
    if (nmodes > 1)
      app_log(1, "\n===== perturbation mode {} of {} =====", m + 1, nmodes);

    // Mode m's slices of the node-shared stacks
    if (has_dynamic_source) p.DeltaH_wskij.emplace(std::get<1>(modes[m].DeltaH));
    auto [niter, Delta_mu] = driver.lr_solve_one(
        sDeltaG_tskij, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma,
        modes[m].DeltaH0, thc, p,
        pDeltaSigma2, pDeltaVcorr,
        output_aux_fock ? &DeltaF_ibc_skij : nullptr,
        output_aux_fock ? &F_PQ_skij : nullptr,
        output_aux_fock ? &DeltaF_PQ_skij : nullptr);
    niter_m(m) = niter;
    Delta_mu_m(m) = Delta_mu;
    mpi->comm.barrier();

    utils::memlog(fmt::format("run_lr_calc: after lr_solve_one (mode {}/{})", m + 1, nmodes));

    // Write results. A single-perturbation run keeps writing into
    // "linear_response/" so its checkpoint layout is unchanged.
    if (replace_lr_results and m == 0) {
      chkpt::drop_lr_result_groups(mpi->comm, output, ft);
    }
    lr_init_timer.start("LR_DUMP");
    // ε⁻¹(iν=0) for an HSEX run, absent otherwise. dump_lr keys the whole HSEX
    // provenance block off whether this is engaged.
    std::optional<double> hsex_head;
    if (exchange_static_W) hsex_head = W.ops->hsex_head_factor;
    chkpt::dump_lr(mpi->comm, output + ".mbpt.h5", q_vec,
                   sDeltaG_tskij, sDeltaDm_skij, sDeltaF_skij, pDeltaSigma,
                   Delta_mu, niter,
                   total_kernel.hartree, total_kernel.exchange,
                   pDeltaSigma2, pDeltaVcorr,
                   nmodes > 1 ? std::optional<long>(m + 1) : std::nullopt,
                   save_DeltaG, nbnd_save,
                   total_kernel.sigma_G_dW ? "full"
                       : total_kernel.sigma_dG_W ? "fixed_W" : "none",
                   precond_method != "none" ? precond_method : std::string(),
                   hsex_head, exclude_hartree_head,
                   save_response);
    mpi->comm.barrier();
    lr_init_timer.stop("LR_DUMP");

    // Local responses: δG^loc of the returned ΔG(τ) and δW^loc of the last kernel evaluation. With the embedding the
    // stationary hessian (lr_hessian="symmetric") makes a final kernel evaluation at the returned iterate (lr_driver), so both are at the
    // returned ΔG. With the default lr_hessian, δW^loc is that of the last kernel evaluation of the solve, off the returned ΔG by about the GCR residual.
    // The projection is collective; only the root writes.
    if (opt_embedding) {
      auto const& emb = *opt_embedding;
      nda::array<long, 1> kpq_map(driver.dyson().kpq_map());
      auto DeltaGloc_tsIab = methods::local_projection::sum_C_O_Cdag(
          sDeltaG_tskij.local(), emb.C_skIai, emb.W_rng, nullptr, nullptr, &kpq_map, mpi->comm);
      // δH^loc = P^Q (ΔH0 + ΔF [+ ΔV_QPGW]) P^† - Δμ: the static source of the LR Dyson equation (lr_dyson.cpp), projected as δG^loc
      auto as_rank5 = [](auto const& A) {
        return nda::reshape(A, std::array<long, 5>{1, A.shape(0), A.shape(1), A.shape(2), A.shape(3)});
      };
      auto DeltaHloc_tsIab = methods::local_projection::sum_C_O_Cdag(
          as_rank5(*modes[m].DeltaH0), emb.C_skIai, emb.W_rng, nullptr, nullptr, &kpq_map, mpi->comm);
      DeltaHloc_tsIab += methods::local_projection::sum_C_O_Cdag(
          as_rank5(sDeltaF_skij.local()), emb.C_skIai, emb.W_rng, nullptr, nullptr, &kpq_map, mpi->comm);
      if (pDeltaVcorr)
        DeltaHloc_tsIab += methods::local_projection::sum_C_O_Cdag(
            as_rank5(pDeltaVcorr->local()), emb.C_skIai, emb.W_rng, nullptr, nullptr, &kpq_map, mpi->comm);
      for (long s = 0; s < DeltaHloc_tsIab.shape(1); ++s)
        for (long I = 0; I < DeltaHloc_tsIab.shape(2); ++I)
          for (long a = 0; a < DeltaHloc_tsIab.shape(3); ++a)
            DeltaHloc_tsIab(0, s, I, a, a) -= Delta_mu;
      // δG_loc^pw(iω) of the converged source: collective, kept for δΔ below
      nda::array<ComplexType, 5> DeltaGloc_wsIab;
      if (emb.dc) {
        DeltaGloc_wsIab = lr_local_DeltaG_omega(mpi->comm, ft, sG_wskij, *modes[m].DeltaH0, sDeltaF_skij, pDeltaSigma,
                                                Delta_mu, dyson.sS_skij(), emb.C_skIai, emb.W_rng, kpq_map);
        nda::array<ComplexType, 5> DeltaGloc_t_check(DeltaGloc_tsIab.shape());
        ft.w_to_tau(DeltaGloc_wsIab, DeltaGloc_t_check, imag_axes_ft::fermion);
        if (mpi->comm.root()) {
          auto nrm = [](auto const& A) { double x = 0; for (auto const& v : A) x += std::norm(v); return std::sqrt(x); };
          app_log(2, "  - |T dGloc^pw(iw) - DeltaGloc_tsIab| / |DeltaGloc_tsIab| = {:.3e}",
                  nrm(nda::array<ComplexType, 5>(DeltaGloc_t_check - DeltaGloc_tsIab)) / std::max(nrm(DeltaGloc_tsIab), 1e-300));
        }
      }
      if (mpi->comm.root()) {
        h5::file file(output + ".mbpt.h5", 'a');
        auto lr_grp = chkpt::lr_group(file, nmodes > 1 ? std::optional<long>(m + 1) : std::nullopt);
        nda::h5_write(lr_grp, "DeltaGloc_tsIab", DeltaGloc_tsIab, false);
        nda::array<ComplexType, 4> DeltaHloc_sIab = DeltaHloc_tsIab(0, nda::ellipsis{});
        nda::h5_write(lr_grp, "DeltaHloc_sIab", DeltaHloc_sIab, false);
        app_log(2, "  - DeltaGloc_tsIab, DeltaHloc_sIab written to \"linear_response/\"");
        if (driver.DeltaWloc()) {
          nda::h5_write(lr_grp, "DeltaWloc_tabcd", *driver.DeltaWloc(), false);
          app_log(2, "  - DeltaWloc_tabcd written to \"linear_response/\"");
        }
        // The impurity and double-counting parts of the kernel's δΣ: ΔΣ_GW = ΔΣ - up(δΣ_imp - δΣ_dc) to the solver
        // tolerance (ΔΣ is the accelerator's iterate, δΣ_dc is evaluated at the final δG^loc).
        if (emb.dc) {
          std::optional<nda::array<ComplexType, 5>> dWloc_pb;
          if (driver.DeltaWloc()) dWloc_pb = chemistry_to_product_basis(*driver.DeltaWloc());
          auto DeltaSigma_dc_tsIab = lr_dc_sigma(emb.dc->Gloc_tsIab, DeltaGloc_tsIab, emb.dc->Wloc_pb,
                                                  dWloc_pb ? &(*dWloc_pb) : nullptr, emb.dc->cells);
          nda::h5_write(lr_grp, "DeltaSigma_dc_tsIab", DeltaSigma_dc_tsIab, false);
          nda::h5_write(lr_grp, "DeltaSigma_imp_tsIab", emb.Sigma_imp_tsIab, false);
          app_log(2, "  - DeltaSigma_dc_tsIab, DeltaSigma_imp_tsIab written to \"linear_response/\"");
          // δΔ of the Weiss field; δΣ_imp = 0 without lr_impurity_response["Sigma"]
          nda::array<ComplexType, 5> dSigma_imp_wsIab =
              nda::zeros<ComplexType>(ft.nw_f(), mf->nspin(), 1, DeltaGloc_tsIab.shape(3), DeltaGloc_tsIab.shape(3));
          if (local->impurity_response)
            if (auto it = local->impurity_response->find("Sigma"); it != local->impurity_response->end())
              dSigma_imp_wsIab = it->second;
          // The ground-state map applies force_real to G_loc and H^loc: P at Q = 0, Sym at Q != 0
          bool q_zero = driver.is_q_gamma();
          nda::array<ComplexType, 4> DeltaHloc_proj = DeltaHloc_sIab;
          auto asym = project_lr_local_response(DeltaGloc_wsIab, DeltaHloc_proj, q_zero);
          app_log(2, "  - |{}(dGloc^pw) - dGloc^pw| / |dGloc^pw| = {:.3e}, same for dHloc: {:.3e}",
                  q_zero ? "P" : "Sym", asym[0], asym[1]);
          auto DeltaDelta_wsIab = lr_hybridization_w(Gloc_gs_wsIab, DeltaGloc_wsIab, DeltaHloc_proj, dSigma_imp_wsIab,
                                                     emb.dc->cells);
          nda::h5_write(lr_grp, "DeltaDelta_wsIab", DeltaDelta_wsIab, false);
          app_log(2, "  - DeltaDelta_wsIab written to \"linear_response/\"");
        }
      }
      mpi->comm.barrier();
    }

    // Store this mode's operands for the stationary hessian estimator. A copy out
    // and nothing else: ΔF/ΔΣ and ΔDm/ΔG live in shm windows, so they have to be
    // taken here, before the next perturbation overwrites them. Every contraction
    // happens after this loop.
    if (opt_hessian) {
      opt_hessian->store_mode(m, sDeltaDm_skij, sDeltaF_skij,
                              pDeltaSigma,
                              (include_gw_sigma || has_dynamic_source) ? &sDeltaG_tskij : nullptr);
      mpi->comm.barrier();
    }

    // Persist the IBC aux→primary correction and the aux-basis Fock matrices
    // alongside the LR results. Hellmann-Feynman-style δX gradient consumers
    // read DeltaF_ibc as
    //   dE/dx = spin · Σ_{s,k} w_k · Tr(DeltaF_ibc[s,k] · Dm[s,k]),
    // and the phonon drivers contract F_PQ / ΔF_PQ against δX for the ΔΔF_ibc
    // curvature terms. All three are per-perturbation, so they go into the same
    // group as the rest of this perturbation's output. (DeltaF_ibc and F_PQ
    // require IBC, which a batched call rejects, so in practice only ΔF_PQ ever
    // repeats.)
    if (mpi->comm.root() && (DeltaF_ibc_skij.size() > 0 ||
                             F_PQ_skij.size() > 0 ||
                             DeltaF_PQ_skij.size() > 0)) {
      h5::file file(output + ".mbpt.h5", 'a');
      auto lr_grp = chkpt::lr_group(file, nmodes > 1 ? std::optional<long>(m + 1) : std::nullopt);
      std::string where = nmodes > 1 ? fmt::format("linear_response/mode{}/", m + 1)
                                     : std::string("linear_response/");
      if (DeltaF_ibc_skij.size() > 0) {
        nda::h5_write(lr_grp, "DeltaF_ibc_skij", DeltaF_ibc_skij, false);
        app_log(2, "  - DeltaF_ibc_skij written to \"{}\"", where);
      }
      if (F_PQ_skij.size() > 0) {
        nda::h5_write(lr_grp, "F_PQ_skij", F_PQ_skij, false);
        app_log(2, "  - F_PQ_skij written to \"{}\"", where);
      }
      if (DeltaF_PQ_skij.size() > 0) {
        nda::h5_write(lr_grp, "DeltaF_PQ_skij", DeltaF_PQ_skij, false);
        app_log(2, "  - DeltaF_PQ_skij written to \"{}\"", where);
      }
    }
    mpi->comm.barrier();
  }

  // Every mode is stored now, so the estimator can be evaluated. One call does all
  // of it: per mode it rebuilds the stored raw ΔF/ΔΣ, runs the extra Dyson on
  // ΔV = ΔH0 + ΔF + ΔΣ and contracts the result against every stored mode, then
  // reduces and combines. It works in the mode loop's own shm arrays — free scratch
  // after the last dump — so no array is allocated here and ΔDm' is never
  // persisted.
  if (opt_hessian) {
    auto c1 = opt_hessian->evaluate(
        driver.dyson(), sDeltaDm_skij, sDeltaF_skij, pDeltaSigma,
        (include_gw_sigma || has_dynamic_source) ? &sDeltaG_tskij : nullptr,
        modes, fix_density, /*n_stationary_columns=*/nmodes);
    opt_hessian->print_timers();

    if (mpi->comm.root()) write_lr_hessian(output + ".mbpt.h5", c1, nda::range(nmodes), hessian_stationary);
    mpi->comm.barrier();
  }

  // Ground-state local factors of the double counting: one set for the ground state, not per mode.
  if (gw_edmft and mpi->comm.root()) {
    h5::file file(output + ".mbpt.h5", 'a');
    auto lr_grp = chkpt::lr_group(file);
    nda::h5_write(lr_grp, "Gloc_tsIab", Gloc_gs_tsIab, false);
    nda::h5_write(lr_grp, "Gloc_wsIab", Gloc_gs_wsIab, false);
    nda::h5_write(lr_grp, "Hloc_sIab", Hloc_gs_sIab, false);
    nda::h5_write(lr_grp, "Wloc_tabcd", Wloc_gs_tabcd, false);
    nda::h5_write(lr_grp, "Vloc_abcd", Vloc_gs_abcd, false);
    app_log(2, "  - Gloc_tsIab, Gloc_wsIab, Hloc_sIab, Wloc_tabcd, Vloc_abcd written to \"linear_response/\"");
  }
  mpi->comm.barrier();

  // Reported here, not with the LR_INIT block, because it accumulates over the mode loop.
  app_log(2, "\n  LR checkpoint write: {0:8.3f} sec  {1:4d} calls\n",
          lr_init_timer.elapsed("LR_DUMP"), lr_init_timer.number_of_calls("LR_DUMP"));

  utils::memlog("run_lr_calc: exit (before RAII)");
  return std::make_tuple(std::move(niter_m), std::move(Delta_mu_m));
}


// run_lr_calc instantiations (THC only — lr_hf and lr_gw require THC).
// Cholesky LR Dyson (one-shot, no HF/GW) was never used externally,
// so Cholesky ERI combinations are intentionally not instantiated here.
template std::tuple<nda::array<long, 1>, nda::array<ComplexType, 1>> run_lr_calc(
    mb_eri_t<thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t>&,
    ptree const&,
    nda::array<double, 1> const&,
    std::optional<nda::array<ComplexType, 5>> const&,
    std::optional<nda::array<ComplexType, 4>> const&,
    std::optional<nda::array<ComplexType, 4>> const&,
    std::optional<nda::array<ComplexType, 3>> const&,
    const lr_local_inputs*,
    std::optional<nda::array<ComplexType, 6>> const&,
    bool,
    const imag_axes_ft::IAFT*);


/**
 * Phonon linear response at q: the bare phonon perturbations g_κα(q) of CoQuí's own bare vertex, solved as one batch.
 *
 * Called by Python `run_phonon`. It only dispatches, so that every solver and writer is the one run_lr or run_lr_efield
 * uses: without "efield" the stack g is handed to run_lr_calc (any q, output identical to run_lr with the same stack);
 * with it the stack g is the extra static modes of run_lr_efield_calc (q = 0), which writes the per-mode datasets; the
 * phonon block of the hessian, Z_ph and Z_sym are written here from its results. The key list and the output layout are on the
 * declaration in MBPT_drivers.h.
 */
template<typename eri_t>
std::tuple<nda::array<long, 1>, nda::array<ComplexType, 1>>
run_phonon_calc(eri_t &eri, ptree const& pt, nda::array<double, 1> const& q_vec) {
  const double start = MPI_Wtime();
  auto mf = eri.corr_eri->get().MF();
  auto& mpi = eri.corr_eri->get().mpi();
  const std::string err = "run_phonon_calc - Incorrect input - ";
  check_thc_symmetry(eri, pt);

  // 1. Checks, before any collective work and before the output is touched
  auto prefix = io::get_value<std::string>(pt, "prefix", err + "prefix");
  auto output = io::get_value_with_default<std::string>(pt, "output", prefix);
  auto method = io::get_value_with_default<std::string>(pt, "method", "");
  auto hessian = io::get_value_with_default<std::string>(pt, "lr_hessian", "none");
  // true: the phonon modes are solved in the run_lr_efield_calc phases
  const bool with_efield = io::get_value_with_default<bool>(pt, "efield", false);
  utils::check(q_vec.size() == 3, "run_phonon_calc: q_vec must have 3 components, got {}.", q_vec.size());
  utils::check(hessian == "none" || hessian == "plain" || hessian == "symmetric",
               "run_phonon_calc: hessian must be 'none', 'plain' or 'symmetric', got '{}'.", hessian);
  utils::check(mf->nspin() == 1 && mf->npol() == 1,
               "run_phonon_calc: needs nspin = 1 and npol = 1 (bare e-ph vertex), got nspin = {}, npol = {}.",
               mf->nspin(), mf->npol());
  utils::check(mf->nkpts() == mf->nkpts_ibz(),
               "run_phonon_calc: the mean field is symmetry-reduced (nkpts_ibz = {} < nkpts = {}). Unfold it to the "
               "full BZ first: in memory with mean_field.full_bz_view() and h_int.full_bz_view() (recompute_W = true), "
               "or on disk with mean_field.unfold_mf and post_proc.unfold_checkpoint.", mf->nkpts_ibz(), mf->nkpts());
  utils::check(std::filesystem::exists(output + ".mbpt.h5"),
               "run_phonon_calc: output {}.mbpt.h5 must exist (the per-mode results are appended to it).", output);
  utils::check(std::filesystem::exists(prefix + ".mbpt.h5"), "run_phonon_calc: checkpoint {}.mbpt.h5 does not exist.", prefix);
  if (with_efield) {
    utils::check(q_vec(0) == 0.0 && q_vec(1) == 0.0 && q_vec(2) == 0.0,
                 "run_phonon_calc: efield = true needs q = 0, got ({}, {}, {}).", q_vec(0), q_vec(1), q_vec(2));
    utils::check(!io::get_value_with_default<bool>(pt, "fix_density", false),
                 "run_phonon_calc: efield = true runs at fixed μ: fix_density must be false.");
    utils::check(io::get_value_with_default<std::string>(pt, "precond_method", "none") == "none" &&
                     !io::check_child_exists(pt, "precond_tol") && !io::check_child_exists(pt, "precond_max_iter"),
                 "run_phonon_calc: efield = true sets the HSEX preconditioner itself: precond_method must be "
                 "'none' and precond_tol, precond_max_iter unset.");
    utils::check(mf->has_v0(), "run_phonon_calc: efield = true, but the mean field has no velocity matrix "
                               "Orbitals/v0_skxij (pw2coqui add_velocity).");
  }
  app_log(1, "run_phonon_calc: method '{}' on checkpoint '{}', efield = {}. The phonon block is the exact derivative "
             "of the checkpoint's ground-state map only for none on a bare-G0 checkpoint, HF on HF and GW on scGW; "
             "GW0 on scGW or Hartree on HF run, but are not that derivative.", method, prefix, with_efield);

  // Reject an output on another imaginary-axis grid before the vertex is built
  const imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(prefix + ".mbpt.h5", false));
  record_lr_grid(*mpi, prefix, output, ft, /*replaces_results=*/true);

  // 2. g (ns, 3 n_atom, nk, nb, nb) on the root, as the stack (3 n_atom, ns, nk, nb, nb) of either branch (ns = 1)
  const double vertex_start = MPI_Wtime();
  app_log(2, "run_phonon_calc timer: {:<52s} {:9.3f} s", "input checks, read_iaft, output grid", vertex_start - start);
  auto g_skij = orbitals::bare_eph_vertex(*mf, q_vec);
  std::optional<nda::array<ComplexType, 5>> g_mskij;
  if (mpi->comm.root()) {
    const std::array<long, 5> shape_mskij{g_skij.extent(1), g_skij.extent(0), g_skij.extent(2), g_skij.extent(3),
                                          g_skij.extent(4)};
    g_mskij = nda::reshape(std::move(g_skij), shape_mskij);
  }

  // 3. efield = false: the stack is the ΔH0 of run_lr_calc. The output describes this run only, so both branches drop the
  //    result groups of earlier LR runs right before their first write
  if (!with_efield) {
    const double lr_start = MPI_Wtime();
    app_log(2, "run_phonon_calc timer: {:<52s} {:9.3f} s", "bare e-ph vertex", lr_start - vertex_start);
    auto result = run_lr_calc(eri, pt, q_vec, g_mskij, std::nullopt, std::nullopt, std::nullopt, nullptr, std::nullopt,
                              /*replace_lr_results=*/true, &ft);
    app_log(2, "run_phonon_calc timer: {:<52s} {:9.3f} s", "run_lr_calc", MPI_Wtime() - lr_start);
    app_log(2, "run_phonon_calc timer: {:<52s} {:9.3f} s", "total", MPI_Wtime() - start);
    return result;
  }

  // 4. efield = true: the stack is the extra static modes of the run_lr_efield_calc phases (the phonon modes 3 + 3κ + β)
  //    The efield run drives the kernel, the hessian, fix_density and the preconditioner itself, and rejects those keys
  ptree pt_efield(pt);
  for (auto key : {"fix_density", "lr_hessian", "precond_method", "efield"})
    if (io::check_child_exists(pt_efield, key)) pt_efield.erase(key);
  pt_efield.put("born_charges", true);  // Z_E and Z_ion (Z_ph, Z_sym need Z_κ; Z_E is checked against H_plain below)
  const bool save_DeltaG = io::get_value_with_default<bool>(pt, "save_DeltaG", false);
  const bool save_response = io::get_value_with_default<bool>(pt, "save_response", true);
  std::optional<long> nbnd_save;
  if (io::check_exists<long>(pt, "nbnd_save")) nbnd_save = io::get_value<long>(pt, "nbnd_save");
  auto sg_mskij = math::shm::make_shared_from_root_input<ComplexType, 5>(*mpi, g_mskij);
  g_mskij.reset();
  const bool phonon_block_stationary = hessian == "symmetric";  // true: the phonon columns of the hessian are stationary
  const long n_modes = sg_mskij.shape()[0];                     // 3 n_atom

  // 4.1 The driver writes each phonon solve to linear_response/mode{m+1}, as run_lr (Δμ = 0: no fix_density)
  lr_extra_static_modes extra;
  extra.DeltaH0_mskij = &sg_mskij;
  extra.stationary_hessian = phonon_block_stationary;
  extra.save_DeltaG = save_DeltaG;
  extra.output.output = output;
  extra.output.nbnd_save = nbnd_save;
  extra.output.save_response = save_response;
  extra.output.replace_lr_results = true;
  auto out = run_lr_efield_calc(eri.corr_eri->get(), pt_efield, extra);

  // 4.2 On the root (out.Z_el is filled there only): the phonon x phonon block of the hessian as run_lr writes it, and
  //     Z_ph^el(κ, a, β) = -Re H_plain[a, 3+3κ+β], Z_sym^el(κ, a, β) = -Re H_sym[3+3κ+β, a] (the hessian omits the 1/Ω
  //     of the pairing, as Z_el); Z_E = -Re H_plain[3+3κ+β, a] is checked against Z_el
  if (mpi->comm.root()) {
    auto const& hess = out.hess;
    if (hessian != "none")
      write_lr_hessian(output + ".mbpt.h5", hess, nda::range(n_dirs, n_dirs + n_modes), phonon_block_stationary);
    const long n_atom = out.Z_ion.size();
    double Z_E_identity_max = 0.0, Z_ph_imag_max = 0.0, Z_sym_imag_max = 0.0;
    nda::array<double, 3> Z_ph_el = nda::zeros<double>(n_atom, n_dirs, n_dirs);
    nda::array<double, 3> Z_sym_el = nda::zeros<double>(n_atom, n_dirs, n_dirs);
    for (long kappa = 0; kappa < n_atom; ++kappa)
      for (long a = 0; a < n_dirs; ++a)
        for (long b = 0; b < n_dirs; ++b) {
          const long mode = n_dirs + 3 * kappa + b;
          const ComplexType z_ph = -hess.hessian_plain(a, mode), z_sym = -hess.hessian_sym(mode, a);
          Z_ph_el(kappa, a, b) = z_ph.real();
          Z_sym_el(kappa, a, b) = z_sym.real();
          Z_E_identity_max =
              std::max(Z_E_identity_max, std::abs(out.Z_el(kappa, a, b) + hess.hessian_plain(mode, a).real()));
          Z_ph_imag_max = std::max(Z_ph_imag_max, std::abs(z_ph.imag()));
          Z_sym_imag_max = std::max(Z_sym_imag_max, std::abs(z_sym.imag()));
        }
    const auto Z_ph = make_born_charge_form(std::move(Z_ph_el), out.Z_ion);
    const auto Z_sym = make_born_charge_form(std::move(Z_sym_el), out.Z_ion);

    // 4.3 The two forms, next to Z_el, in linear_response_efield/ of run_lr_efield_calc, and their log lines
    {
      h5::file file(output + ".mbpt.h5", 'a');
      h5::group root_grp(file);
      auto grp = root_grp.open_group("linear_response_efield");
      write_born_charge_form(grp, "ph_", Z_ph);
      write_born_charge_form(grp, "sym_", Z_sym);
    }
    log_born_charge_stars("Z_ph*", Z_ph);
    log_born_charge_stars("Z_sym*", Z_sym);
    app_log(1, "  sum rule max|Σ_κ Z_ph*| = {:.2e}, max|Σ_κ Z_sym*| = {:.2e}; max|Im Z_ph^el| = {:.2e}, "
               "max|Im Z_sym^el| = {:.2e}; max|Z_el + Re H_plain[(κβ), a]| = {:.2e}", max_abs_sum_rule(Z_ph),
            max_abs_sum_rule(Z_sym), Z_ph_imag_max, Z_sym_imag_max, Z_E_identity_max);
  }
  mpi->comm.barrier();
  return std::make_tuple(std::move(out.niter_extra), nda::zeros<ComplexType>(n_modes));
}

// run_phonon_calc instantiation (THC only, as run_lr_calc)
template std::tuple<nda::array<long, 1>, nda::array<ComplexType, 1>> run_phonon_calc(
    mb_eri_t<thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t>&, ptree const&, nda::array<double, 1> const&);


/**
 * Rank-0-only copy of a node-shared array, the return convention of the
 * component drivers below: every other rank gets an empty array (None in
 * Python). Collective.
 */
template<typename mpi_context_t, typename sArray_t>
auto shm_to_root(mpi_context_t& mpi, sArray_t const& sA)
{
  nda::array<ComplexType, nda::get_rank<decltype(sA.local())>> out;
  if (mpi.comm.root()) out = sA.local();
  mpi.comm.barrier();
  return out;
}

/**
 * Gather a distributed array into a node-shared window and return it on rank 0
 * only (see shm_to_root). Collective.
 */
template<typename mpi_context_t, typename dArray_t>
auto gather_to_root(mpi_context_t& mpi, dArray_t const& dA)
{
  constexpr int rank = math::nda::get_rank<dArray_t>;
  auto sA = math::shm::make_shared_array<nda::array_view<ComplexType, rank>>(
      mpi, dA.global_shape());
  math::nda::gather_to_shm(dA, sA);
  return shm_to_root(mpi, sA);
}

/**
 * Fill this rank's block of a rank-4 distributed array from a full node-shared
 * copy. With swap01 the source is read with its first two axes exchanged, i.e.
 * a (q,t,P,Q) input lands in a (t,q,P,Q) array. Collective (ends in a barrier).
 */
template<bool swap01 = false, typename mpi_context_t, typename src_t, typename dArray_t>
void scatter_from_shm(mpi_context_t& mpi, src_t const& src, dArray_t& dA)
{
  auto loc = dA.local();
  auto [o0, o1, o2, o3] = dA.origin();
  auto [n0, n1, n2, n3] = dA.local_shape();
  for (long i0 = 0; i0 < n0; ++i0)
    for (long i1 = 0; i1 < n1; ++i1)
      for (long i2 = 0; i2 < n2; ++i2)
        for (long i3 = 0; i3 < n3; ++i3) {
          if constexpr (swap01)
            loc(i0, i1, i2, i3) = src(i1 + o1, i0 + o0, i2 + o2, i3 + o3);
          else
            loc(i0, i1, i2, i3) = src(i0 + o0, i1 + o1, i2 + o2, i3 + o3);
        }
  mpi.comm.barrier();
}


/**
 * Linear response GW self-energy with fixed W (term 1).
 *
 * Computes ΔΣ = -ΔG ⊙ W_c + div_corr (R-space).
 * Reads W from thc_screened_interaction.h5 and eps_inv_head from checkpoint.
 */
template<typename eri_t>
nda::array<ComplexType, 5> lr_gw_sigma_DeltaG_calc(
    eri_t &eri, ptree const& pt,
    nda::array<double, 1> const& q_pert,
    std::optional<nda::array<ComplexType, 5>> const& DeltaG_tskij_root) {

  auto& thc = eri.corr_eri->get();
  auto mf = thc.MF();
  auto& mpi = thc.mpi();

  std::string err = std::string("lr_gw_sigma_DeltaG_calc - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt, "prefix", err + "prefix");
  auto input_grp = io::get_value_with_default<std::string>(pt, "input_type", "scf");

  std::string input_file = prefix + ".mbpt.h5";
  utils::check(std::filesystem::exists(input_file),
               "lr_gw_sigma_DeltaG_calc: Input checkpoint {} does not exist!", input_file);

  // Read IAFT from checkpoint
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(input_file, false));

  long ns = mf->nspin();
  long nkpts_ibz = mf->nkpts_ibz();
  long nbnd = mf->nbnd();
  long nt = ft.nt_f();

  auto sDeltaG_tskij = math::shm::make_shared_from_root_input<ComplexType, 5>(
      *mpi, DeltaG_tskij_root);

  // Load W and eps_inv_head using helper, in the (t,q) layout lr_precompute_W_tRPQ wants
  auto [dW_tqPQ, eps_inv_head, div_treatment] = load_W_and_eps_inv_head(
      *mpi, thc, input_file, input_grp, nt);

  // Divergence correction flag (default true)
  auto div_corr = io::get_value_with_default<bool>(pt, "div_corr", true);

  // Read overlap matrix from checkpoint for divergence correction
  auto sS_skij = math::shm::make_shared_array<Array_view_4D_t>(
      *mpi, {ns, nkpts_ibz, nbnd, nbnd});
  if (div_corr) {
    chkpt::check_nbnd_k(mpi->comm, *mf, prefix);
    chkpt::read_ovlp(mpi->node_comm, prefix, sS_skij);
  }

  // Pre-transform W to R-space: transpose (q,t)→(t,R), with q→R FT
  auto dW_tRPQ = lr_precompute_W_tRPQ(dW_tqPQ, thc);

  // Create lr_gw solver and compute ΔΣ
  solvers::lr_gw lr(q_pert, div_treatment);

  auto sDeltaSigma_tskij = math::shm::make_shared_array<Array_view_5D_t>(
      *mpi, {nt, ns, nkpts_ibz, nbnd, nbnd});

  // Divergence correction term 1 (all q): ΔΣ^div += -madelung * eps_inv_head * S(k+q) · ΔG · S(k)
  // The evaluator applies it when handed the overlap and the head; withholding
  // them is how div_corr = false gets the bare convolution for FD tests.
  auto S_loc = sS_skij.local();
  lr.evaluate_sigma_DeltaG(sDeltaSigma_tskij, sDeltaG_tskij.local(), dW_tRPQ, thc,
                           nullptr,
                           div_corr ? &S_loc : nullptr,
                           div_corr ? &eps_inv_head : nullptr);
  mpi->comm.barrier();

  return shm_to_root(*mpi, sDeltaSigma_tskij);
}


/**
 * Evaluate GW self-energy Σ = -G ⊙ W_c [+ div_corr] using W from file.
 *
 * Uses the standard gw_t code path (thc_solver_comm, not lr_thc_comm).
 * Used for finite-difference testing of LR-GW.
 */
template<typename eri_t>
nda::array<ComplexType, 5> gw_evaluate_sigma_calc(
    eri_t &eri, ptree const& pt,
    std::optional<nda::array<ComplexType, 5>> const& G_tskij_root,
    bool div_corr) {

  auto& thc = eri.corr_eri->get();
  auto mf = thc.MF();
  auto& mpi = thc.mpi();

  std::string err = std::string("gw_evaluate_sigma_calc - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt, "prefix", err + "prefix");
  auto input_grp = io::get_value_with_default<std::string>(pt, "input_type", "scf");

  std::string input_file = prefix + ".mbpt.h5";
  utils::check(std::filesystem::exists(input_file),
               "gw_evaluate_sigma_calc: Input checkpoint {} does not exist!", input_file);

  // Read IAFT from checkpoint
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(input_file, false));

  long ns = mf->nspin();
  long nkpts_ibz = mf->nkpts_ibz();
  long nbnd = mf->nbnd();
  long nt = ft.nt_f();

  auto sG_tskij = math::shm::make_shared_from_root_input<ComplexType, 5>(
      *mpi, G_tskij_root);

  auto [dW_tqPQ, eps_inv_head, div_treatment] = load_W_and_eps_inv_head(*mpi, thc, input_file, input_grp, nt);

  // Read overlap matrix from checkpoint for divergence correction
  auto sS_skij = math::shm::make_shared_array<Array_view_4D_t>(
      *mpi, {ns, nkpts_ibz, nbnd, nbnd});
  chkpt::check_nbnd_k(mpi->comm, *mf, prefix);
  chkpt::read_ovlp(mpi->node_comm, prefix, sS_skij);

  solvers::gw_t gw(&ft, div_treatment);

  auto sSigma_tskij = math::shm::make_shared_array<Array_view_5D_t>(
      *mpi, {nt, ns, nkpts_ibz, nbnd, nbnd});

  gw.eval_Sigma_all(sG_tskij.local(), dW_tqPQ, sSigma_tskij, thc, "R");
  if (div_corr) {
    gw.Sigma_div_correction(sSigma_tskij, sG_tskij.local(), sS_skij.local(), thc, eps_inv_head);
  }
  mpi->comm.barrier();

  return shm_to_root(*mpi, sSigma_tskij);
}


/**
 * Band-basis perturbation from a local potential given in the THC aux basis.
 *
 * Runs the aux→primary map of the diagonal Hartree channel
 * (lr_thc_comm::aux_to_primary_diagonal) on a caller-supplied u_P instead of on
 * ΔJ_P, so an external scalar field projected onto the interpolating vectors
 * (u_P = ∫ dr ζ_P(r) u(r)) becomes a perturbation run_lr can consume.
 *
 * Per mode, and summed over the diagonal polarization blocks p, the result is
 *
 *   ΔH0_ij(k) = Σ_(p,P) X_p(k+q)†_iP · u_P · X_p(k)_Pj
 *             = Σ_(p,P) conj(X_p(k+q)_Pi) · u_P · X_p(k)_Pj
 *
 * i.e. a row-scaled X†X with no (P,Q) gemm, which is exactly what the diagonal
 * aux→primary routine already does; hence the reuse rather than an open-coded
 * pair of gemms here.
 *
 * Each (s, k_ibz) block is written by exactly one rank, as in
 * lr_hf::thc_lr_hartree_only, and reduced once per mode.
 */
template<typename eri_t>
nda::array<ComplexType, 5> lr_DeltaH0_from_thc_aux_calc(
    eri_t &eri,
    nda::array<double, 1> const& q_pert,
    std::optional<nda::array<ComplexType, 2>> const& u_mP_root) {

  auto& thc = eri.corr_eri->get();
  auto mf = thc.MF();
  auto& mpi = thc.mpi();

  long ns        = mf->nspin();
  long npol      = mf->npol();
  long nkpts     = mf->nkpts();
  long nkpts_ibz = mf->nkpts_ibz();
  long nbnd      = mf->nbnd();
  long NP        = thc.Np();

  // An arbitrary u_P at finite q is not symmetric under the little group of q, so the
  // (ns, nkpts_ibz, ...) perturbation this returns is only the full-BZ object when the
  // IBZ is the full BZ. run_lr_calc's shape check accepts nkpts_ibz either way, so the
  // requirement is enforced here, at the only entry point that manufactures such a
  // perturbation.
  utils::check(nkpts_ibz == nkpts,
               "lr_DeltaH0_from_thc_aux: needs a mean field without symmetry "
               "(nkpts_ibz = {} != nkpts = {}). An aux-basis potential at finite q "
               "breaks the crystal symmetry, so a symmetry-reduced k-set cannot carry "
               "the resulting perturbation.", nkpts_ibz, nkpts);

  auto su_mP = math::shm::make_shared_from_root_input<ComplexType, 2>(*mpi, u_mP_root);
  long nmodes = su_mP.shape()[0];
  utils::check(su_mP.shape()[1] == NP,
               "lr_DeltaH0_from_thc_aux: u_mP has {} aux components, expected Np = {}.",
               su_mP.shape()[1], NP);

  nda::array<int, 1> kpq_map(nkpts);
  utils::calculate_kpq_map(mf->kpts_crystal(), q_pert, kpq_map);

  using Array_view_4D_t = nda::array_view<ComplexType, 4>;
  auto sDeltaH0_skij = math::shm::make_shared_array<Array_view_4D_t>(
      *mpi, std::array<long, 4>{ns, nkpts_ibz, nbnd, nbnd});

  nda::array<ComplexType, 5> DeltaH0_mskij;
  if (mpi->comm.root())
    DeltaH0_mskij = nda::array<ComplexType, 5>({nmodes, ns, nkpts_ibz, nbnd, nbnd});

  auto kp_map = mf->ks_to_k(0);
  long nsk_ibz = ns * nkpts_ibz;
  nda::range sk_rng(std::min<long>(mpi->comm.rank(), nsk_ibz), nsk_ibz, mpi->comm.size());

  for (long m = 0; m < nmodes; ++m) {
    sDeltaH0_skij.set_zero();
    auto u_P = su_mP.local()(m, nda::range::all);
    auto DeltaH0_loc = sDeltaH0_skij.local();
    for (auto ip : nda::range(npol))
      solvers::lr_thc_comm::aux_to_primary_diagonal(ip, ip, ComplexType(1.0), u_P,
                                                    DeltaH0_loc, sk_rng, thc,
                                                    kp_map, kpq_map);
    sDeltaH0_skij.win().fence();
    sDeltaH0_skij.all_reduce_parallel();
    if (mpi->comm.root()) DeltaH0_mskij(m, nda::ellipsis{}) = sDeltaH0_skij.local();
  }

  return DeltaH0_mskij;
}


/**
 * Linear response polarization ΔP = -ΔG·G - G·ΔG (R-space).
 *
 * Creates lr_rpa_pi solver, calls evaluate_lr_Pi,
 * copies distributed result to regular array.
 *
 * When DeltaX_left (δ^q X) and DeltaX_right (δ^{-q} X) are both provided,
 * an lr_ibc_DeltaX struct is constructed on the fly and passed to
 * evaluate_lr_Pi so the primary→aux IBC correction is applied.
 */
template<typename eri_t>
nda::array<ComplexType, 4> lr_gw_Pi_calc(
    eri_t &eri,
    nda::array<double, 1> const& q_pert,
    std::optional<nda::array<ComplexType, 5>> const& G_tskij_root,
    std::optional<nda::array<ComplexType, 5>> const& DeltaG_tskij_root,
    std::optional<nda::array<ComplexType, 4>> const& DeltaX_left_root,
    std::optional<nda::array<ComplexType, 4>> const& DeltaX_right_root) {

  auto& thc = eri.corr_eri->get();
  auto mf = thc.MF();
  auto& mpi = thc.mpi();

  long nkpts = mf->nkpts();

  // Distribute G and DeltaG into node-local shared-memory windows.
  using Array_view_4D_t = nda::array_view<ComplexType, 4>;
  auto sG_tskij = math::shm::make_shared_from_root_input<ComplexType, 5>(
      *mpi, G_tskij_root);
  auto sDeltaG_tskij = math::shm::make_shared_from_root_input<ComplexType, 5>(
      *mpi, DeltaG_tskij_root);

  // Create lr_rpa_pi solver and compute ΔP
  solvers::lr_rpa_pi lr(q_pert);

  // Decide whether IBC correction is requested (rank-0 input → bcast presence flag).
  bool has_deltax_root = false;
  if (mpi->comm.root()) {
    has_deltax_root = DeltaX_left_root.has_value() && DeltaX_right_root.has_value();
  }
  int has_deltax_int = has_deltax_root ? 1 : 0;
  mpi->comm.broadcast_n(&has_deltax_int, 1, 0);

  // Build IBC struct on demand. The IBC path for Pi only uses the
  // primary→aux correction, which needs DeltaX / DeltaX_minusq, q_vec,
  // kpq_map, and sG_tskij. The aux→primary pieces (DeltaF_ibc_skij,
  // sDeltaSigma_ibc_tskij) are only consumed by HF/GW self-energy paths
  // and remain default-initialised here.
  std::optional<math::shm::shared_array<Array_view_4D_t>> opt_sDeltaX_left, opt_sDeltaX_right;
  std::optional<lr_ibc_DeltaX> opt_ibc;
  if (has_deltax_int) {
    opt_sDeltaX_left.emplace(
        math::shm::make_shared_from_root_input<ComplexType, 4>(*mpi, DeltaX_left_root));
    opt_sDeltaX_right.emplace(
        math::shm::make_shared_from_root_input<ComplexType, 4>(*mpi, DeltaX_right_root));

    // Compute kpq_map (full BZ) — the k -> k+q map of lr_rpa_pi.
    nda::array<int, 1> kpq_map(nkpts);
    utils::calculate_kpq_map(mf->kpts_crystal(), q_pert, kpq_map);

    opt_ibc.emplace(lr_ibc_DeltaX{
        opt_sDeltaX_left->local(), opt_sDeltaX_right->local(),
        std::move(kpq_map),
        nullptr, &sG_tskij,
        nda::array<ComplexType, 4>{}, std::nullopt
    });
  }

  // Precompute G^R(τ) and G^R(β−τ) used in evaluate_lr_Pi.
  auto [dG_tsRPQ, dG_mtau_tsRPQ] = lr_precompute_G_R_pair(sG_tskij.local(), thc);

  auto dDeltaPi = lr.evaluate_lr_Pi(sDeltaG_tskij.local(),
                                     thc,
                                     dG_tsRPQ, dG_mtau_tsRPQ,
                                     opt_ibc ? &(*opt_ibc) : nullptr);
  mpi->comm.barrier();

  return gather_to_root(*mpi, dDeltaPi);
}


/**
 * LR of the local screened interaction: ΔW_loc = (1/N_q) Σ_q B^{q+Q†} ΔW^q B^q (no head correction).
 */
template<typename eri_t>
nda::array<ComplexType, 5> lr_downfold_coulomb(
    eri_t &eri, ptree const& pt,
    nda::array<ComplexType, 5> const& projector_ksIai,
    nda::array<long, 3> const& band_window,
    nda::array<RealType, 2> const& kpts_crys,
    std::optional<nda::array<ComplexType, 4>> const& DeltaW_xqPQ_root,
    nda::array<double, 1> const& q_vec) {
  auto trans_home_cell = io::get_value_with_default<bool>(pt, "translate_home_cell", false);
  auto mf = eri.MF();
  auto mpi = mf->mpi();

  projector_boson_t proj_boson(*mf, projector_ksIai, band_window, kpts_crys, trans_home_cell);
  auto sB_qIPab = proj_boson.calc_bosonic_projector(eri);

  auto sDeltaW_xqPQ = math::shm::make_shared_from_root_input<ComplexType, 4>(*mpi, DeltaW_xqPQ_root);
  nda::array<long, 1> kpq_map(mf->nkpts());
  utils::calculate_kpq_map(mf->kpts_crystal(), q_vec, kpq_map);

  embed_eri_t embed_eri(*mf, "ignore_g0", "ignore_g0", "default");
  return embed_eri.lr_downfold_DeltaW_q(sDeltaW_xqPQ.local(), sB_qIPab.local(), kpq_map);
}

/**
 * Evaluate standard RPA polarization P[G] (FD helper).
 *
 * Reads IAFT from checkpoint, constructs scr_coulomb_t, calls eval_Pi_qdep,
 * copies distributed result to regular array.
 */
template<typename eri_t>
nda::array<ComplexType, 4> gw_evaluate_Pi_calc(
    eri_t &eri, ptree const& pt,
    std::optional<nda::array<ComplexType, 5>> const& G_tskij_root) {

  auto& thc = eri.corr_eri->get();
  auto mf = thc.MF();
  auto& mpi = thc.mpi();

  std::string err = std::string("gw_evaluate_Pi_calc - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt, "prefix", err + "prefix");

  std::string input_file = prefix + ".mbpt.h5";
  utils::check(std::filesystem::exists(input_file),
               "gw_evaluate_Pi_calc: Input checkpoint {} does not exist!", input_file);

  // Read IAFT from checkpoint
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(input_file, false));

  long nkpts = mf->nkpts();

  // Require no symmetry (same constraint as lr_rpa_pi)
  utils::check(mf->nqpts() == mf->nqpts_ibz() and mf->nqpts() == nkpts,
               "gw_evaluate_Pi_calc: No symmetry required. nqpts={}, nqpts_ibz={}, nkpts={}",
               mf->nqpts(), mf->nqpts_ibz(), nkpts);

  auto sG_tskij = math::shm::make_shared_from_root_input<ComplexType, 5>(
      *mpi, G_tskij_root);

  long nt = ft.nt_f();
  utils::check(sG_tskij.shape()[0] == nt,
               "gw_evaluate_Pi_calc: G tau dimension {} != IAFT nt_f {}",
               sG_tskij.shape()[0], nt);

  // Use standard scr_coulomb_t to compute P
  solvers::scr_coulomb_t scr_eri(&ft, "rpa");

  auto dPi_tqPQ = scr_eri.eval_Pi_qdep(sG_tskij.local(), thc);
  mpi->comm.barrier();

  return gather_to_root(*mpi, dPi_tqPQ);
}


/**
 * Linear response screened interaction ΔW = (Z+W_c) · ΔΠ · (Z+W_c).
 *
 * Reads W_c(τ) from thc_screened_interaction.h5 and IAFT from checkpoint,
 * then calls lr_scr_coulomb_t::solve_lr_dyson_W to compute ΔW_c(τ).
 */
template<typename eri_t>
nda::array<ComplexType, 4> lr_gw_W_calc(
    eri_t &eri, ptree const& pt,
    nda::array<double, 1> const& q_pert,
    std::optional<nda::array<ComplexType, 4>> const& DeltaPi_tqPQ_root) {

  using local_Array_4D_t = nda::array<ComplexType, 4>;
  using math::nda::make_distributed_array;

  auto& thc = eri.corr_eri->get();
  auto mf = thc.MF();
  auto& mpi = thc.mpi();

  std::string err = std::string("lr_gw_W_calc - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt, "prefix", err + "prefix");
  auto input_grp = io::get_value_with_default<std::string>(pt, "input_type", "scf");

  std::string input_file = prefix + ".mbpt.h5";
  utils::check(std::filesystem::exists(input_file),
               "lr_gw_W_calc: Input checkpoint {} does not exist!", input_file);

  // Read IAFT from checkpoint
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(input_file, false));

  long nkpts = mf->nkpts();
  long NP = thc.Np();
  long nt = ft.nt_f();
  long nt_half = (nt % 2 == 0) ? nt / 2 : nt / 2 + 1;

  // Require no symmetry (same as gw_evaluate_W_from_Pi_calc)
  utils::check(mf->nqpts() == mf->nqpts_ibz() and mf->nqpts() == nkpts,
               "lr_gw_W_calc: No symmetry required. nqpts={}, nqpts_ibz={}, nkpts={}",
               mf->nqpts(), mf->nqpts_ibz(), nkpts);

  auto sDeltaPi_tqPQ_in = math::shm::make_shared_from_root_input<ComplexType, 4>(
      *mpi, std::array<long, 4>{nt_half, nkpts, NP, NP},
      DeltaPi_tqPQ_root);

  // Load W_c from thc_screened_interaction.h5 and take it in ω, the axis the LR
  // W Dyson works on.
  // eps_inv_head: not yet used here, will be needed for div_corr (TODO)
  auto [dW_wqPQ, eps_inv_head, eps_inv_head_w, div_treatment] = lr_load_W_omega(
      *mpi, thc, ft, input_file, input_grp);
  (void)div_treatment;

  // Convert ΔΠ shared-memory window → distributed array (τ-dist)
  auto [pi_pgrid, pi_bsize] = utils::lr_W_q_local_dist(mpi->comm.size(), nt_half, NP, mpi->ranks_per_node);
  auto dDeltaPi_tqPQ = math::nda::make_distributed_array<local_Array_4D_t>(
      mpi->comm, pi_pgrid, {nt_half, nkpts, NP, NP}, pi_bsize);
  scatter_from_shm(*mpi, sDeltaPi_tqPQ_in.local(), dDeltaPi_tqPQ);

  // LR Dyson: ΔΠ(τ) → ΔW_c(τ) via ΔW_c(iω) = W_full(q+p) · ΔΠ · W_full(q)
  solvers::lr_scr_coulomb_t lr_scr(&ft, q_pert);
  // W_c has no correlation-only consumer here, so += Z right away, in place.
  lr_precompute_W_full(dW_wqPQ, thc);
  lr_scr.build_W_full_operands(dW_wqPQ, thc, {}, mpi->ranks_per_node);
  lr_scr.solve_lr_dyson_W(dDeltaPi_tqPQ, dW_wqPQ, thc);
  // dDeltaPi_tqPQ now contains ΔW_c(τ)
  mpi->comm.barrier();

  return gather_to_root(*mpi, dDeltaPi_tqPQ);
}


/**
 * Evaluate screened interaction W_c from polarization Π (FD helper).
 *
 * Reads IAFT from checkpoint, converts input to distributed array,
 * calls scr_coulomb_t::dyson_W_from_Pi_tau<false>, copies result to regular array.
 */
template<typename eri_t>
nda::array<ComplexType, 4> gw_evaluate_W_from_Pi_calc(
    eri_t &eri, ptree const& pt,
    std::optional<nda::array<ComplexType, 4>> const& Pi_tqPQ_root) {

  using local_Array_4D_t = nda::array<ComplexType, 4>;
  using math::nda::make_distributed_array;

  auto& thc = eri.corr_eri->get();
  auto mf = thc.MF();
  auto& mpi = thc.mpi();

  std::string err = std::string("gw_evaluate_W_from_Pi_calc - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt, "prefix", err + "prefix");

  std::string input_file = prefix + ".mbpt.h5";
  utils::check(std::filesystem::exists(input_file),
               "gw_evaluate_W_from_Pi_calc: Input checkpoint {} does not exist!", input_file);

  // Read IAFT from checkpoint
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(input_file, false));

  long nkpts = mf->nkpts();
  long NP = thc.Np();
  long nt = ft.nt_f();
  long nt_half = (nt % 2 == 0) ? nt / 2 : nt / 2 + 1;

  // Require no symmetry
  utils::check(mf->nqpts() == mf->nqpts_ibz() and mf->nqpts() == nkpts,
               "gw_evaluate_W_from_Pi_calc: No symmetry required. nqpts={}, nqpts_ibz={}, nkpts={}",
               mf->nqpts(), mf->nqpts_ibz(), nkpts);

  auto sPi_tqPQ_in = math::shm::make_shared_from_root_input<ComplexType, 4>(
      *mpi, std::array<long, 4>{nt_half, nkpts, NP, NP}, Pi_tqPQ_root);

  // Scatter shared-memory input into a distributed array (each rank owns
  // a slab). The shared window is already synchronised across nodes by
  // make_shared_from_root_input, so no broadcast is needed.
  auto pgrid = compute_proc_grid_4D(mpi->comm.size(), {nt_half, nkpts, NP, NP},
                                     {false, false, false, false});
  auto dPi_tqPQ = make_distributed_array<local_Array_4D_t>(
      mpi->comm, pgrid, {nt_half, nkpts, NP, NP});
  scatter_from_shm(*mpi, sPi_tqPQ_in.local(), dPi_tqPQ);

  // Use scr_coulomb_t to solve W Dyson equation: Π → W_c(τ)
  solvers::scr_coulomb_t scr(&ft, "rpa");
  auto dW_tqPQ = scr.dyson_W_from_Pi_tau<false>(dPi_tqPQ, thc, true);
  mpi->comm.barrier();

  return gather_to_root(*mpi, dW_tqPQ);
}


/**
 * Linear response GW self-energy term 2: -G ⊙ ΔW + div_corr.
 *
 * Computes ΔΣ = -G ⊙ ΔW from a pre-computed DeltaW.
 * Uses lr_gw::evaluate_sigma_DeltaW for the G⊙ΔW convolution.
 * At q_pert=0, also applies term 2 divergence correction using Δeps_inv_head from ΔW.
 */
template<typename eri_t>
nda::array<ComplexType, 5> lr_gw_sigma_DeltaW_calc(
    eri_t &eri, ptree const& pt,
    nda::array<double, 1> const& q_pert,
    std::optional<nda::array<ComplexType, 5>> const& G_tskij_root,
    std::optional<nda::array<ComplexType, 4>> const& DeltaW_qtPQ_root) {

  auto& thc = eri.corr_eri->get();
  auto mf = thc.MF();
  auto& mpi = thc.mpi();

  std::string err = std::string("lr_gw_sigma_DeltaW_calc - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt, "prefix", err + "prefix");

  std::string input_file = prefix + ".mbpt.h5";
  utils::check(std::filesystem::exists(input_file),
               "lr_gw_sigma_DeltaW_calc: Input checkpoint {} does not exist!", input_file);

  // Same div_treatment as the scGW run, so the Δε⁻¹ head stays consistent
  // with how W and Σ were computed
  auto input_grp = io::get_value_with_default<std::string>(pt, "input_type", "scf");
  auto div_treatment = read_div_treatment(*mpi, input_file, input_grp);

  // Read IAFT from checkpoint
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(input_file, false));

  long ns = mf->nspin();
  long nkpts = mf->nkpts();
  long nkpts_ibz = mf->nkpts_ibz();
  long nbnd = mf->nbnd();
  long NP = thc.Np();
  long nt = ft.nt_f();
  long nt_half_dw = (nt % 2 == 0) ? nt / 2 : nt / 2 + 1;

  auto sG_tskij = math::shm::make_shared_from_root_input<ComplexType, 5>(
      *mpi, G_tskij_root);

  auto sDeltaW_qtPQ_in = math::shm::make_shared_from_root_input<ComplexType, 4>(
      *mpi, std::array<long, 4>{nkpts, nt_half_dw, NP, NP},
      DeltaW_qtPQ_root);

  // Scatter into a distributed array in the τ-dist (t,q,P,Q) layout the Σ
  // evaluator consumes, transposing the (q,t) input on the fly.
  auto [tq_pgrid_dw, tq_bsize_dw] = utils::lr_W_q_local_dist(mpi->comm.size(), nt_half_dw, NP, mpi->ranks_per_node);
  using local_Array_4D_t = nda::array<ComplexType, 4>;
  auto dDeltaW_tqPQ = math::nda::make_distributed_array<local_Array_4D_t>(
      mpi->comm, tq_pgrid_dw,
      {nt_half_dw, nkpts, NP, NP}, tq_bsize_dw);
  scatter_from_shm<true>(*mpi, sDeltaW_qtPQ_in.local(), dDeltaW_tqPQ);

  // Divergence correction flag (default true)
  auto div_corr = io::get_value_with_default<bool>(pt, "div_corr", true);

  // Read overlap matrix from checkpoint for divergence correction
  auto sS_skij = math::shm::make_shared_array<Array_view_4D_t>(
      *mpi, {ns, nkpts_ibz, nbnd, nbnd});
  if (div_corr) {
    chkpt::check_nbnd_k(mpi->comm, *mf, prefix);
    chkpt::read_ovlp(mpi->node_comm, prefix, sS_skij);
  }

  // Compute ΔΣ = -G ⊙ ΔW using lr_gw::evaluate_sigma_DeltaW
  app_log(1, "\n  lr_gw_sigma_DeltaW_calc: Computing -G ⊙ ΔW...");
  solvers::lr_gw lr(q_pert, div_treatment);

  auto sDeltaSigma_tskij = math::shm::make_shared_array<Array_view_5D_t>(
      *mpi, {nt, ns, nkpts_ibz, nbnd, nbnd});

  // Precompute G^R(τ) and G^R(β−τ) used in evaluate_sigma_DeltaW.
  auto [dG_tsRPQ, dG_mtau_tsRPQ] = lr_precompute_G_R_pair(sG_tskij.local(), thc);

  // Divergence correction term 2 (q_pert=0 only): Δeps_inv_head from ΔW, applied to G.
  // The evaluator applies it when handed the overlap and the head (and skips it
  // off Γ itself); withholding them is how div_corr = false gets the bare
  // convolution for FD tests.
  auto S_loc = sS_skij.local();
  nda::array<ComplexType, 1> delta_eps_inv_head;
  if (div_corr && utils::is_q_gamma(q_pert)) {
    auto [delta_eps_inv_q, delta_head] =
        solvers::div_utils::eps_inv_head_t(dDeltaW_tqPQ, thc, *mf, &ft, div_treatment,
                                           /*is_lr=*/true);
    delta_eps_inv_head = std::move(delta_head);
  }
  bool apply_div = div_corr && utils::is_q_gamma(q_pert);
  lr.evaluate_sigma_DeltaW(sDeltaSigma_tskij, sG_tskij.local(), dDeltaW_tqPQ, thc,
                           dG_tsRPQ, dG_mtau_tsRPQ,
                           apply_div ? &S_loc : nullptr,
                           apply_div ? &delta_eps_inv_head : nullptr);
  mpi->comm.barrier();

  return shm_to_root(*mpi, sDeltaSigma_tskij);
}


/**
 * Compute eps_inv_head from screened interaction W_c(t,q,P,Q).
 *
 * Extracts the G=0,G'=0 component of (ε⁻¹ - 1) from W_c in the THC product
 * basis, and extrapolates to q→0. This matches the convention used by the
 * SCF loop and Sigma_div_correction (which stores/uses ε⁻¹-1, not ε⁻¹).
 *
 * @param W_c_tqPQ - [INPUT] W_c in (nt_half, nkpts, NP, NP) layout
 * @return eps_inv_head at q=0, shape (nt_half,)
 */
template<typename eri_t>
nda::array<ComplexType, 1> compute_eps_inv_head_calc(
    eri_t &eri, ptree const& pt,
    std::optional<nda::array<ComplexType, 4>> const& W_c_tqPQ_root) {

  auto& thc = eri.corr_eri->get();
  auto mf = thc.MF();
  auto& mpi = thc.mpi();

  std::string err = std::string("compute_eps_inv_head_calc - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt, "prefix", err + "prefix");

  std::string input_file = prefix + ".mbpt.h5";
  utils::check(std::filesystem::exists(input_file),
               "compute_eps_inv_head_calc: Input checkpoint {} does not exist!", input_file);

  // Same div_treatment as the scGW run (consistent head extrapolation)
  auto input_grp = io::get_value_with_default<std::string>(pt, "input_type", "scf");
  auto div_treatment = read_div_treatment(*mpi, input_file, input_grp);

  // Read IAFT from checkpoint
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(input_file, false));

  long nkpts_ibz = mf->nkpts_ibz();
  long NP = thc.Np();
  long nt = ft.nt_f();
  long nt_half_w = (nt % 2 == 0) ? nt / 2 : nt / 2 + 1;

  auto sW_c_tqPQ_in = math::shm::make_shared_from_root_input<ComplexType, 4>(
      *mpi, std::array<long, 4>{nt_half_w, nkpts_ibz, NP, NP}, W_c_tqPQ_root);

  using local_Array_4D_t = nda::array<ComplexType, 4>;
  auto pgrid = compute_proc_grid_4D(mpi->comm.size(),
      {nt_half_w, nkpts_ibz, NP, NP}, {false, false, false, false});
  auto dW_tqPQ = math::nda::make_distributed_array<local_Array_4D_t>(
      mpi->comm, pgrid, {nt_half_w, nkpts_ibz, NP, NP});
  scatter_from_shm(*mpi, sW_c_tqPQ_in.local(), dW_tqPQ);

  auto [eps_inv_head_q, eps_inv_head] =
      solvers::div_utils::eps_inv_head_t(dW_tqPQ, thc, *mf, &ft, div_treatment);
  mpi->comm.barrier();

  return eps_inv_head;
}


/**
 * Evaluate GW self-energy with provided W and G (FD helper).
 *
 * Computes Σ = -G ⊙ W_c [+ div_corr] using provided G and W_c arrays.
 * Used for finite-difference testing of full LR-GW.
 */
template<typename eri_t>
nda::array<ComplexType, 5> gw_evaluate_sigma_with_W_calc(
    eri_t &eri, ptree const& pt,
    std::optional<nda::array<ComplexType, 5>> const& G_tskij_root,
    std::optional<nda::array<ComplexType, 4>> const& W_c_qtPQ_root,
    nda::array<ComplexType, 1> const& eps_inv_head,
    bool div_corr) {

  using local_Array_4D_t = nda::array<ComplexType, 4>;
  using math::nda::make_distributed_array;

  auto& thc = eri.corr_eri->get();
  auto mf = thc.MF();
  auto& mpi = thc.mpi();

  std::string err = std::string("gw_evaluate_sigma_with_W_calc - Incorrect input - ");
  auto prefix = io::get_value<std::string>(pt, "prefix", err + "prefix");

  std::string input_file = prefix + ".mbpt.h5";
  utils::check(std::filesystem::exists(input_file),
               "gw_evaluate_sigma_with_W_calc: Input checkpoint {} does not exist!", input_file);

  // Same div_treatment as the scGW run (consistent divergence handling)
  auto input_grp = io::get_value_with_default<std::string>(pt, "input_type", "scf");
  auto div_treatment = read_div_treatment(*mpi, input_file, input_grp);

  // Read IAFT from checkpoint
  imag_axes_ft::IAFT ft(imag_axes_ft::read_iaft(input_file, false));

  long ns = mf->nspin();
  long nkpts = mf->nkpts();
  long nkpts_ibz = mf->nkpts_ibz();
  long nbnd = mf->nbnd();
  long NP = thc.Np();
  long nt = ft.nt_f();
  long nt_half_w = (nt % 2 == 0) ? nt / 2 : nt / 2 + 1;

  auto sG_tskij = math::shm::make_shared_from_root_input<ComplexType, 5>(
      *mpi, G_tskij_root);

  using local_Array_4D_t = nda::array<ComplexType, 4>;
  auto sW_c_qtPQ_in = math::shm::make_shared_from_root_input<ComplexType, 4>(
      *mpi, std::array<long, 4>{nkpts, nt_half_w, NP, NP}, W_c_qtPQ_root);

  // Scatter into a distributed (t,q,P,Q) array (q-axis undivided), transposing
  // out of the (q,t,P,Q) input as it goes -- eval_Sigma_all takes (t,q,P,Q).
  auto pgrid_w = compute_proc_grid_4D(mpi->comm.size(),
      {nt_half_w, nkpts, NP, NP}, {false, true, false, false});
  auto dW_tqPQ = math::nda::make_distributed_array<local_Array_4D_t>(
      mpi->comm, pgrid_w, {nt_half_w, nkpts, NP, NP});
  scatter_from_shm<true>(*mpi, sW_c_qtPQ_in.local(), dW_tqPQ);

  // Read overlap matrix from checkpoint for divergence correction
  auto sS_skij = math::shm::make_shared_array<Array_view_4D_t>(
      *mpi, {ns, nkpts_ibz, nbnd, nbnd});
  chkpt::check_nbnd_k(mpi->comm, *mf, prefix);
  chkpt::read_ovlp(mpi->node_comm, prefix, sS_skij);

  // Use standard gw_t code path
  solvers::gw_t gw(&ft, div_treatment);

  auto sSigma_tskij = math::shm::make_shared_array<Array_view_5D_t>(
      *mpi, {nt, ns, nkpts_ibz, nbnd, nbnd});

  gw.eval_Sigma_all(sG_tskij.local(), dW_tqPQ, sSigma_tskij, thc, "R");
  if (div_corr) {
    gw.Sigma_div_correction(sSigma_tskij, sG_tskij.local(), sS_skij.local(), thc, eps_inv_head);
  }
  mpi->comm.barrier();

  return shm_to_root(*mpi, sSigma_tskij);
}


// lr_gw_sigma_DeltaG_calc instantiations (THC only — lr_gw requires THC)
template nda::array<ComplexType, 5> lr_gw_sigma_DeltaG_calc(
    mb_eri_t<thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t>&,
    ptree const&,
    nda::array<double, 1> const&,
    std::optional<nda::array<ComplexType, 5>> const&);

// gw_evaluate_sigma_calc instantiations (THC only)
template nda::array<ComplexType, 5> gw_evaluate_sigma_calc(
    mb_eri_t<thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t>&,
    ptree const&,
    std::optional<nda::array<ComplexType, 5>> const&,
    bool);

// lr_DeltaH0_from_thc_aux_calc instantiations (THC only — the aux basis is THC's)
template nda::array<ComplexType, 5> lr_DeltaH0_from_thc_aux_calc(
    mb_eri_t<thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t>&,
    nda::array<double, 1> const&,
    std::optional<nda::array<ComplexType, 2>> const&);

// lr_gw_Pi_calc instantiations (THC only — lr_gw requires THC)
template nda::array<ComplexType, 4> lr_gw_Pi_calc(
    mb_eri_t<thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t>&,
    nda::array<double, 1> const&,
    std::optional<nda::array<ComplexType, 5>> const&,
    std::optional<nda::array<ComplexType, 5>> const&,
    std::optional<nda::array<ComplexType, 4>> const&,
    std::optional<nda::array<ComplexType, 4>> const&);

// lr_downfold_coulomb instantiations (THC only)
template nda::array<ComplexType, 5> lr_downfold_coulomb(
    thc_reader_t&, ptree const&,
    nda::array<ComplexType, 5> const&,
    nda::array<long, 3> const&,
    nda::array<RealType, 2> const&,
    std::optional<nda::array<ComplexType, 4>> const&,
    nda::array<double, 1> const&);
// gw_evaluate_Pi_calc instantiations (THC only)
template nda::array<ComplexType, 4> gw_evaluate_Pi_calc(
    mb_eri_t<thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t>&,
    ptree const&,
    std::optional<nda::array<ComplexType, 5>> const&);

// lr_gw_W_calc instantiations (THC only)
template nda::array<ComplexType, 4> lr_gw_W_calc(
    mb_eri_t<thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t>&,
    ptree const&,
    nda::array<double, 1> const&,
    std::optional<nda::array<ComplexType, 4>> const&);

// gw_evaluate_W_from_Pi_calc instantiations (THC only)
template nda::array<ComplexType, 4> gw_evaluate_W_from_Pi_calc(
    mb_eri_t<thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t>&,
    ptree const&,
    std::optional<nda::array<ComplexType, 4>> const&);

// lr_gw_sigma_DeltaW_calc instantiations (THC only)
template nda::array<ComplexType, 5> lr_gw_sigma_DeltaW_calc(
    mb_eri_t<thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t>&,
    ptree const&,
    nda::array<double, 1> const&,
    std::optional<nda::array<ComplexType, 5>> const&,
    std::optional<nda::array<ComplexType, 4>> const&);

// compute_eps_inv_head_calc instantiations (THC only)
template nda::array<ComplexType, 1> compute_eps_inv_head_calc(
    mb_eri_t<thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t>&,
    ptree const&,
    std::optional<nda::array<ComplexType, 4>> const&);

// gw_evaluate_sigma_with_W_calc instantiations (THC only)
template nda::array<ComplexType, 5> gw_evaluate_sigma_with_W_calc(
    mb_eri_t<thc_reader_t, thc_reader_t, thc_reader_t, thc_reader_t>&,
    ptree const&,
    std::optional<nda::array<ComplexType, 5>> const&,
    std::optional<nda::array<ComplexType, 4>> const&,
    nda::array<ComplexType, 1> const&,
    bool);



}
