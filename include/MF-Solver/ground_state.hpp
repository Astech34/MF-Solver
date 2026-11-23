#pragma once

#include "MF-Solver/hamiltonian.hpp"
#include "MF-Solver/model.hpp"
#include "MF-Solver/params.hpp"

struct ground_state_params {
    int    first_seed = 1;
    int    max_seeds  = 3000;  // cap on the number of SCF runs
    int    n_match    = 5;     // seeds that must agree on the lowest energy
    double e_tol      = 1e-5;  // energies within e_tol count as the same state
};

// Runs the SCF from successive random seeds until n_match seeds converge to the
// same lowest energy (within e_tol). Prints results and saves bands/DOS.
// Returns 0 if the ground state was confirmed, 1 otherwise.
int compute_ground_state(const hopping_model& model, const kfree_params& kfp,
                         const simulation_params& sim, const ground_state_params& gs_param);
