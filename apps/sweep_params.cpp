#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "MF-Solver/ground_state.hpp"
#include "MF-Solver/hamiltonian.hpp"
#include "MF-Solver/models/kagome.hpp"
#include "MF-Solver/params.hpp"

// Tag identifying one sweep point, used as the file prefix for its bands/DOS,
// e.g. gs_lam0.100_U2.000_J0.500_N3.000_th1.571_ph0.000
static std::string point_name(const kfree_params& kfp, const simulation_params& sim) {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(3)
       << "gs_lam" << kfp.lambda
       << "_U"     << kfp.U
       << "_J"     << kfp.J
       << "_N"     << sim.N_target
       << "_th"    << kfp.theta
       << "_ph"    << kfp.phi;
    return ss.str();
}

// runs/sweep_YYYYmmdd_HHMMSS, so separate sweeps never share a folder
static std::string sweep_dir_name() {
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::ostringstream ss;
    ss << "runs/sweep_" << std::put_time(std::localtime(&now), "%Y%m%d_%H%M%S");
    return ss.str();
}

// Sweep over model parameters
int main() {

    std::vector<double> lambda_values = {0.0};
    std::vector<double> U_values = {7.0};
    std::vector<double> J_values = {0.467};
    std::vector<double> N_values = {2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0};
    //std::vector<std::pair<double, double>> mag_angle = {{0.0, 0.0}, {M_PI/2.0, 0.0}};  // (theta, phi)
    std::vector<std::pair<double, double>> mag_angle = {{0.0, 0.0}};  // (theta, phi)

    ground_state_params gs_param;
    gs_param.first_seed = 1;
    gs_param.max_seeds  = 3000;    // cap on the number of SCF runs
    gs_param.n_match    = 5;     // seeds that must agree on the lowest energy
    gs_param.e_tol      = 1e-5;  // energies within e_tol count as the same state

    // Define the simulation parameters here
    simulation_params sim;
    sim.N_target  = 2.0;
    sim.grid_size = 20;
    sim.T         = 0.05;

    // --- Model -------------------------------------------------------------
    hopping_model model = make_kagome({1.0});  // t = 1.0

    // --- Output: one folder per sweep, one shared states.csv -----------------
    const std::string out_dir   = sweep_dir_name();
    const std::string state_csv = (std::filesystem::path(out_dir) / "states.csv").string();
    std::filesystem::create_directories(out_dir);

    const std::size_t n_points = lambda_values.size() * U_values.size() * J_values.size()
                               * N_values.size() * mag_angle.size();
    std::cout << "Sweep: " << n_points << " points -> " << out_dir << "\n\n";

    std::size_t point = 0, n_confirmed = 0;
    for (double lambda : lambda_values)
    for (double U : U_values)
    for (double J : J_values)
    for (double N : N_values)
    for (const auto& [theta, phi] : mag_angle) {
        ++point;

        kfree_params kfp;
        kfp.lambda  = lambda;
        kfp.U       = U;
        kfp.J       = J;
        kfp.U_prime = U - 2.0 * J;
        kfp.theta   = theta;
        kfp.phi     = phi;

        simulation_params sim_pt = sim;
        sim_pt.N_target = N;

        const std::string name = point_name(kfp, sim_pt);
        std::cout << "==== [" << point << "/" << n_points << "] " << name << " ====\n";

        const int status = compute_ground_state(model, kfp, sim_pt, gs_param,
                                                out_dir, name, state_csv);
        if (status == 0) ++n_confirmed;
        std::cout << "\n";
    }

    std::cout << "Sweep done: " << n_confirmed << "/" << n_points
              << " ground states confirmed. Results in " << out_dir << "\n";
    return n_confirmed == n_points ? 0 : 1;
}
