#include "MF-Solver/ground_state.hpp"
#include "MF-Solver/hamiltonian.hpp"
#include "MF-Solver/models/kagome.hpp"
#include "MF-Solver/params.hpp"

// Ground-state search for the Kanamori mean-field kagome model.
// Runs the SCF from successive random seeds until n_match seeds converge to the
// same lowest energy (within e_tol), guarding against landing in a metastable state.
int main() {
    // --- Model -------------------------------------------------------------
    hopping_model model = make_kagome({1.0});  // t = 1.0

    // --- Interaction / SOC parameters -------------------------------------
    kfree_params kfp;  // theta = phi = 0
    kfp.lambda  = 0.1;
    kfp.U       = 10.0; //10
    kfp.J       = 0.2;
    kfp.U_prime = kfp.U - 2.0 * kfp.J;
    //kfp.U_prime = kfp.J;

    kfp.theta = 0.0;
    kfp.phi   = 0.0;

    // --- Ground-state search ---------------------------------------------
    ground_state_params gs_param;
    gs_param.first_seed = 1;
    gs_param.max_seeds  = 300;    // cap on the number of SCF runs
    gs_param.n_match    = 5;     // seeds that must agree on the lowest energy
    gs_param.e_tol      = 1e-5;  // energies within e_tol count as the same state

    // Define the simulation parameters here
    simulation_params sim;
    sim.N_target  = 8.0;
    sim.grid_size = 150;
    sim.T         = 0.05;

    int status = compute_ground_state(model, kfp, sim, gs_param, "runs", "gs");
    return status;
}
