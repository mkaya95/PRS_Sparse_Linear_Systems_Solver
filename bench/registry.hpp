// Every solver the benchmarks can run, addressed by name.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "ssolve/matrix.hpp"
#include "ssolve/solver.hpp"

namespace ssolve_bench {

std::string eigen_version();

using SolverFunction = std::function<ssolve::SolveResult(const ssolve::CsrMatrix& a, const double* b, double* x,
                                                         const ssolve::SolveOptions& options)>;

struct NamedSolver {
  std::string name;
  ssolve::Precond precond;
  SolverFunction run;
};

std::vector<NamedSolver> eigen_solvers();   // eigen-E0 to eigen-E4
std::vector<NamedSolver> ladder_solvers();   // our solvers, one rung per optimization
std::vector<NamedSolver> variant_solvers();  // our solver with other storage formats and preconditioners
std::vector<NamedSolver> our_solvers();      // ladder and variants: every solver of ours
std::vector<NamedSolver> all_solvers();

// The blocks of the ours-bj-* solvers (ssolve/block_jacobi.hpp); 0, the default, means the thread count.
void set_block_count(int blocks);
int block_count();

// Throws, listing the valid names, if `name` is unknown.
NamedSolver find_solver(const std::string& name);

}  // namespace ssolve_bench
