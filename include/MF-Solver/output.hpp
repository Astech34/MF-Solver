#pragma once

#include <iostream>
#include <string>

#include "MF-Solver/hamiltonian.hpp"
#include "MF-Solver/model.hpp"
#include "MF-Solver/observable.hpp"
#include "MF-Solver/occupations.hpp"
#include "MF-Solver/params.hpp"
#include "MF-Solver/scf.hpp"

// Print occupations per (layer, site) as a spin × orbital table with totals
void print_occupations(const Occupations& occ, std::ostream& os = std::cout);

// Print moments per (layer, site) as (x, y, z, |m|) with the total,
// e.g. print_moments(compute_SMoments(model, state), "Spin moments")
void print_moments(const Moments& m, const std::string& title, std::ostream& os = std::cout);

// Append one row describing an SCF result to a CSV (header written if the file is new/empty).
// Columns: seed, converged, confirmed, iterations, U, J, U_prime, lambda, theta, phi, T, N_target,
// grid_size, E_total, mu, occupations n_L*_S*_{up,dn}_m*, spin moments S_L*_S*_{x,y,z},
// orbital moments L_L*_S*_{x,y,z}, then the density matrix flattened row-major as
// rho_re_i_j, rho_im_i_j for all i, j. Directories are created if needed.
// All rows in one file must share the same model dims.
// `confirmed` = 1 if the state was reproduced by enough seeds in a ground-state search
// (pass true for a single standalone run).
void append_state_csv(const std::string& filename, const hopping_model& model,
                      const kfree_params& kfp, const simulation_params& sim,
                      const KanamoriResult& result, int seed, bool confirmed = true);
