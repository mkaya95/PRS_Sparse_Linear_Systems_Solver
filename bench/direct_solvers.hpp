// The solvers the comparison with Eigen runs (apps/bench_direct.cpp), behind one signature: the direct ones,
// and one conjugate gradient of each side for reference.
//
// All get the same matrix. A direct solver finds it in its own format: ours as LowerCsc, Eigen's as an
// Eigen::SparseMatrix, made before the time starts, because who uses Eigen already has one. Parallel solvers use
// max_threads() threads (ssolve/threads.hpp).
#pragma once

#include <cstdint>
#include <string>

#include "ssolve/cholesky.hpp"
#include "ssolve/lower_csc.hpp"

namespace ssolve_bench {

struct DirectRun {
  std::string status = "ok";  // ok, not_positive_definite, not_converged, skipped or failed
  std::string reason;         // why it is not ok
  double analyze_s = 0.0;     // fill-reducing ordering and symbolic factorization
  double factor_s = 0.0;
  double solve_s = 0.0;
  std::int64_t nnz_l = 0;     // entries of the factor, 0 if the solver does not say
  double flops = 0.0;         // real floating-point operations of the factorization, 0 if not known
  std::int64_t iterations = 0;  // iterative solvers only
};

// Eigen's own sparse Cholesky, SimplicialLLT and SimplicialLDLT, with Eigen's AMD ordering. One thread: they have
// no parallel version. L·D·Lᴴ also exists for indefinite matrices, so there D is checked to be positive.
template <class Scalar>
DirectRun eigen_simplicial(const ssolve::LowerCsc<Scalar>& a, const Scalar* b, Scalar* x);
template <class Scalar>
DirectRun eigen_ldlt(const ssolve::LowerCsc<Scalar>& a, const Scalar* b, Scalar* x);

// Eigen::PardisoLLT: Eigen's interface to PARDISO in Intel MKL. Needs a build with SSOLVE_MKL_DIR.
bool pardiso_available();
std::string mkl_version();  // empty without MKL
// Nested dissection (METIS) on one thread is what Eigen asks for. Minimum degree has a cheaper analysis, which makes
// PARDISO up to twice as fast on small matrices, and MKL's parallel nested dissection saves up to a quarter of the
// whole solve on large ones. So the comparison must not rest on Eigen's default alone.
enum class PardisoOrdering { NestedDissection, MinimumDegree, ParallelNestedDissection };
template <class Scalar>
DirectRun eigen_pardiso(const ssolve::LowerCsc<Scalar>& a, const Scalar* b, Scalar* x,
                        PardisoOrdering ordering = PardisoOrdering::NestedDissection);
// The most memory PARDISO says it will hold, from its analysis alone. 0 if it does not say.
template <class Scalar>
std::int64_t pardiso_peak_bytes(const ssolve::LowerCsc<Scalar>& a, PardisoOrdering ordering);

// Eigen::CholmodDecomposition: Eigen's interface to CHOLMOD of SuiteSparse. As our solver does, CHOLMOD chooses
// between a simple factorization and one on dense blocks, which is the faster one only if the factor fills in.
// Eigen::CholmodSupernodalLLT always takes the blocks, and takes twice as long on the smallest matrices. Its
// parallelism is that of its BLAS. Needs a build with SSOLVE_CHOLMOD_DIR.
bool cholmod_available();
std::string cholmod_version();  // empty without CHOLMOD
// By default CHOLMOD also tries METIS when minimum degree fills in a lot, which can cost more time than it saves.
enum class CholmodOrdering { Default, MinimumDegree };
template <class Scalar>
DirectRun eigen_cholmod(const ssolve::LowerCsc<Scalar>& a, const Scalar* b, Scalar* x,
                        CholmodOrdering ordering = CholmodOrdering::Default);
// The memory its analysis says the factorization needs. 0 without CHOLMOD.
template <class Scalar>
std::int64_t cholmod_peak_bytes(const ssolve::LowerCsc<Scalar>& a, CholmodOrdering ordering);

// Our Cholesky (ssolve/cholesky.hpp): parallel if more than one thread is set.
template <class Scalar>
DirectRun our_cholesky(const ssolve::LowerCsc<Scalar>& a, const Scalar* b, Scalar* x,
                       ssolve::FactorKind kind = ssolve::FactorKind::Auto);

// Conjugate gradient to a relative residual of 1e-10, in at most 2n iterations. Eigen's is its default one,
// with the Jacobi preconditioner, and our_cg is the same method in our code, so the two take about the same
// iterations and differ in how fast and how parallel each one is. The other two are ours with incomplete Cholesky
// without fill, IC(0), after reverse Cuthill-McKee, the preconditioner that needed the fewest iterations. They differ
// in how its triangular solves are shared: our_cg_ic0 keeps them whole, on one thread, while the threads share the
// rest of each iteration, and our_cg_bj gives each thread its own diagonal block of the matrix, which drops the
// entries between the blocks and so takes more iterations. Each runs our sequential code on one thread, where the
// two are the same, and the OpenMP code on more.
template <class Scalar>
DirectRun eigen_cg(const ssolve::LowerCsc<Scalar>& a, const Scalar* b, Scalar* x);
// Eigen's CG with its strongest preconditioner, IncompleteCholesky, to set against our IC(0).
template <class Scalar>
DirectRun eigen_cg_ic(const ssolve::LowerCsc<Scalar>& a, const Scalar* b, Scalar* x);
template <class Scalar>
DirectRun our_cg(const ssolve::LowerCsc<Scalar>& a, const Scalar* b, Scalar* x);
template <class Scalar>
DirectRun our_cg_ic0(const ssolve::LowerCsc<Scalar>& a, const Scalar* b, Scalar* x);
template <class Scalar>
DirectRun our_cg_bj(const ssolve::LowerCsc<Scalar>& a, const Scalar* b, Scalar* x);

}  // namespace ssolve_bench
