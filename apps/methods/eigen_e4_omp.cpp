// Method 9 with Eigen's own OpenMP: its SpMV runs on --threads threads, its triangular solves and vector
// operations stay sequential. Built without EIGEN_DONT_PARALLELIZE, the reference for our parallel IC methods.
#include "eigen_cg.hpp"

int main(int argc, char** argv) {
  return ssolve_methods::method_main(
      argc, argv, "eigen_e4_omp", "Eigen CG + incomplete Cholesky, natural order, Eigen's OpenMP",
      ssolve_methods::eigen_cg<Eigen::IncompleteCholesky<double, Eigen::Lower, Eigen::NaturalOrdering<int>>>,
      ssolve_methods::Threading::Eigen);
}
