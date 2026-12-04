#include <cmath>
#include <complex>
#include <limits>
#include <filesystem>
#include <string>
#include <iomanip>
#include <iostream>
#include <optional>
#include <vector>

#include "MF-Solver/ground_state.hpp"
#include "MF-Solver/bands.hpp"
#include "MF-Solver/hamiltonian.hpp"
#include "MF-Solver/initial_density.hpp"
#include "MF-Solver/observable.hpp"
#include "MF-Solver/occupations.hpp"
#include "MF-Solver/output.hpp"
#include "MF-Solver/params.hpp"
#include "MF-Solver/scf.hpp"

int compute_ground_state(const hopping_model& model, const kfree_params& kfp,
                         const simulation_params& sim, const ground_state_params& gs_param,
                         const std::string& out_dir, const std::string& name,
                         const std::string& state_csv) {
    // --- Ground-state search parameters -----------------------------------
    const int    first_seed = gs_param.first_seed;
    const int    max_seeds  = gs_param.max_seeds;    // cap on the number of SCF runs
    const int    n_match    = gs_param.n_match;     // seeds that must agree on the lowest energy
    const double e_tol      = gs_param.e_tol;  // energies within e_tol count as the same state

    const double alpha    = 0.4;    // density damping
    const int    max_iter = 1500;
    const bool   comp_dft = false;

    // --- Seed loop ---------------------------------------------------------
    std::optional<KanamoriResult> best;
    std::vector<int> best_seeds;     // seeds that reached the current lowest energy

    for (int seed = first_seed; seed < first_seed + max_seeds; ++seed) {
        scf_state state(model.dims);
        rho_init_params rp;
        rp.kind     = rho_init_kind::random_seed;
        rp.seed     = seed;
        rp.N_target = sim.N_target;
        initialize_rho(state.rho, rp);

        const KanamoriResult result = runKanamoriSCF(
            model, state, kfp, alpha, sim.grid_size, sim.T, sim.N_target,
            MixerType::DIIS, max_iter, comp_dft);

        std::cout << std::fixed << std::setprecision(8) << "Seed " << seed << ": ";
        if (!result.converged) {
            std::cout << "not converged\n\n";
            continue;
        }

        if (!best || result.energy < best->energy - e_tol) {
            best = result;
            best_seeds = {seed};
        } else if (std::abs(result.energy - best->energy) <= e_tol) {
            best_seeds.push_back(seed);
        }

        std::cout << "E = " << result.energy
                  << "   lowest = " << best->energy
                  << "   (" << best_seeds.size() << "/" << n_match << " seeds)\n\n";

        if (static_cast<int>(best_seeds.size()) >= n_match) break;
    }

    // --- Report ------------------------------------------------------------
    const std::string csv_path = state_csv.empty()
        ? (std::filesystem::path(out_dir) / "states.csv").string() : state_csv;

    if (!best) {
        std::cerr << "No seed converged.\n";
        // Placeholder row so every sweep point appears in the CSV: seed = -1, all values NaN
        const double nan = std::numeric_limits<double>::quiet_NaN();
        scf_state failed(model.dims);
        failed.rho.dat.setConstant(std::complex<double>(nan, nan));
        failed.mu        = nan;
        failed.iteration = max_iter;
        append_state_csv(csv_path, model, kfp, sim, {failed, nan, false}, -1, false);
        return 1;
    }

    const bool confirmed = static_cast<int>(best_seeds.size()) >= n_match;
    if (!confirmed)
        std::cerr << "Warning: seed cap reached; lowest energy found by only "
                  << best_seeds.size() << "/" << n_match << " seeds.\n";

    std::cout << (confirmed ? "Ground state" : "Lowest state found")
              << " (seeds:";
    for (int s : best_seeds) std::cout << " " << s;
    std::cout << ")\n"
              << "E_total = " << best->energy << "\n"
              << "mu      = " << best->state.mu << "\n\n";

    print_occupations(compute_occupations(best->state));
    std::cout << "\n";
    print_moments(compute_SMoments(model, best->state), "Spin moments");
    std::cout << "\n";
    print_moments(compute_LMoments(model, best->state), "Orbital moments");
    std::cout << "\n";

    std::filesystem::create_directories(out_dir);
    const std::filesystem::path base = std::filesystem::path(out_dir) / name;

    std::cout << "Saving Bands...\n";
    save_bands(model, best->state, kfp, 100, base.string() + "_bands.csv");
    std::cout << "Saving DOS...\n";
    save_dos(model, best->state, kfp, 100, 1000, 0.05, base.string() + "_dos.csv");

    // Seed column = first seed that reached the lowest energy
    std::cout << "Appending state to " << csv_path << "\n";
    append_state_csv(csv_path, model, kfp, sim, *best, best_seeds.front(), confirmed);

    return confirmed ? 0 : 1;
}