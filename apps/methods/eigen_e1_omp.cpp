// Method 8 with Eigen's own OpenMP: its SpMV runs on --threads threads, its vector operations stay
// sequential. Built without EIGEN_DONT_PARALLELIZE, the reference for our parallel Jacobi methods.
#include "eigen_cg.hpp"

int main(int argc, char** argv) {
  return ssolve_methods::method_main(argc, argv, "eigen_e1_omp", "Eigen CG + Jacobi, Eigen's OpenMP",
                                     ssolve_methods::eigen_cg<Eigen::DiagonalPreconditioner<double>>,
                                     ssolve_methods::Threading::Eigen);
}
