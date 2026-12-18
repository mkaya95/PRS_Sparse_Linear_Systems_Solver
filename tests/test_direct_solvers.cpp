// The solvers of the comparison with Eigen: they solve the same systems and report the same quantities.
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "direct_solvers.hpp"
#include "ssolve/generators.hpp"
#include "ssolve/threads.hpp"
#include "test_util.hpp"

using namespace ssolve;
using namespace ssolve_bench;

namespace {

template <class Scalar>
using Solvers = std::vector<
    std::pair<std::string, std::function<DirectRun(const LowerCsc<Scalar>&, const Scalar*, Scalar*)>>>;

template <class Scalar>
Solvers<Scalar> direct_solvers() {
  Solvers<Scalar> all = {{"eigen-simplicial", eigen_simplicial<Scalar>},
                         {"eigen-ldlt", eigen_ldlt<Scalar>},
                         {"ours-cholesky", [](const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
                            return our_cholesky(a, b, x);
                          }}};
  if (cholmod_available()) {
    for (const CholmodOrdering ordering : {CholmodOrdering::Default, CholmodOrdering::MinimumDegree}) {
      all.push_back({"eigen-cholmod", [ordering](const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
                       return eigen_cholmod(a, b, x, ordering);
                     }});
    }
  }
  if (pardiso_available()) {
    for (const PardisoOrdering ordering : {PardisoOrdering::NestedDissection, PardisoOrdering::MinimumDegree,
                                           PardisoOrdering::ParallelNestedDissection}) {
      all.push_back({"eigen-pardiso", [ordering](const LowerCsc<Scalar>& a, const Scalar* b, Scalar* x) {
                       return eigen_pardiso(a, b, x, ordering);
                     }});
    }
  }
  return all;
}

// A 2D grid whose links carry a phase: Hermitian positive definite, with complex entries.
LowerCsc<Complex> complex_grid(Index side) {
  const CsrMatrix grid = make_stencil(Stencil::Poisson2D, side);
  Triplets<Complex> a;
  a.n = grid.n_rows;
  for (Index i = 0; i < grid.n_rows; ++i) {
    for (std::int64_t k = grid.row_ptr[i]; k < grid.row_ptr[i + 1]; ++k) {
      const Index j = grid.col[k];
      a.add(i, j, grid.val[k] * (i == j ? Complex(1.0) : (i < j ? Complex(0.6, 0.8) : Complex(0.6, -0.8))));
    }
  }
  return lower_from_triplets(a);
}

template <class Scalar>
void check_agreement(const LowerCsc<Scalar>& a, const Solvers<Scalar>& solvers, double tolerance) {
  const std::vector<Scalar> expected = known_solution<Scalar>(a.n);
  std::vector<Scalar> b(expected.size()), x(expected.size());
  multiply(a, expected.data(), b.data());
  for (const int threads : {1, 3}) {
    set_threads(threads);
    for (const auto& solver : solvers) {
      const DirectRun run = solver.second(a, b.data(), x.data());
      CHECK_EQ(run.status, std::string("ok"));
      CHECK(relative_error(a.n, x.data(), expected.data()) < tolerance);
      CHECK(run.analyze_s > 0.0 && run.solve_s > 0.0);
    }
  }
  set_threads(1);
}

template <class Scalar>
void check_fill(const LowerCsc<Scalar>& a) {
  const std::vector<Scalar> b = known_solution<Scalar>(a.n);
  std::vector<Scalar> x(b.size());
  const DirectRun eigen = eigen_simplicial(a, b.data(), x.data());
  const DirectRun ours = our_cholesky(a, b.data(), x.data());
  CHECK(static_cast<double>(ours.nnz_l) <= 1.10 * static_cast<double>(eigen.nnz_l));
  CHECK(ours.flops <= 1.25 * eigen.flops);
}

}  // namespace

TEST(direct_solvers_agree) {
  check_agreement(lower_from_csr(make_stencil(Stencil::Poisson2D, 30)), direct_solvers<double>(), 1e-10);
  check_agreement(complex_grid(30), direct_solvers<Complex>(), 1e-10);
}

TEST(cg_solves_real_and_complex_systems) {
  check_agreement<double>(
      lower_from_csr(make_stencil(Stencil::Poisson2D, 30)),
      {{"eigen-cg", eigen_cg<double>}, {"eigen-cg-ic", eigen_cg_ic<double>}, {"ours-cg", our_cg<double>}, {"ours-cg-ic0", our_cg_ic0<double>},
       {"ours-cg-bj", our_cg_bj<double>}},
      1e-7);
  check_agreement<Complex>(
      complex_grid(30),
      {{"eigen-cg", eigen_cg<Complex>}, {"eigen-cg-ic", eigen_cg_ic<Complex>}, {"ours-cg", our_cg<Complex>}, {"ours-cg-ic0", our_cg_ic0<Complex>},
       {"ours-cg-bj", our_cg_bj<Complex>}},
      1e-7);
}

TEST(our_ordering_fills_in_about_as_little_as_eigens) {
  check_fill(lower_from_csr(make_stencil(Stencil::Poisson2D, 60)));
  check_fill(lower_from_csr(make_stencil(Stencil::Poisson3D, 14)));
  check_fill(complex_grid(50));
}

TEST(an_indefinite_matrix_is_reported_by_every_direct_solver) {
  LowerCsc<double> a = lower_from_csr(make_stencil(Stencil::Poisson2D, 12));
  a.val[a.col_ptr[70]] = 0.1;
  std::vector<double> x(static_cast<std::size_t>(a.n), 1.0);
  for (const auto& solver : direct_solvers<double>()) {
    const DirectRun run = solver.second(a, x.data(), x.data());
    CHECK_EQ(run.status, std::string("not_positive_definite"));
    CHECK(!run.reason.empty());
  }
}

TEST(cg_that_runs_out_of_iterations_says_so) {
  // The squared 1D Laplacian (a beam): its condition number grows as n⁴, about 4e9 here.
  Triplets<double> t;
  t.n = 400;
  const double stencil[] = {6.0, -4.0, 1.0};
  for (Index i = 0; i < t.n; ++i) {
    t.add(i, i, i == 0 || i == t.n - 1 ? 5.0 : stencil[0]);
    for (Index d = 1; d <= 2 && i + d < t.n; ++d) {
      t.add(i, i + d, stencil[d]);
      t.add(i + d, i, stencil[d]);
    }
  }
  const LowerCsc<double> a = lower_from_triplets(t);
  const std::vector<double> expected = known_solution<double>(a.n);
  std::vector<double> b(expected.size()), x(expected.size());
  multiply(a, expected.data(), b.data());
  const DirectRun run = eigen_cg(a, b.data(), x.data());
  CHECK_EQ(run.status, std::string("not_converged"));
  CHECK(run.iterations == 2 * a.n);
}

TEST(without_mkl_pardiso_says_how_to_get_it) {
  if (pardiso_available()) return;
  const LowerCsc<double> a = lower_from_csr(make_stencil(Stencil::Poisson2D, 4));
  std::vector<double> x(16, 1.0);
  const DirectRun run = eigen_pardiso(a, x.data(), x.data());
  CHECK_EQ(run.status, std::string("skipped"));
  CHECK(run.reason.find("SSOLVE_MKL_DIR") != std::string::npos);
}

TEST(without_cholmod_it_says_how_to_get_it) {
  if (cholmod_available()) return;
  const LowerCsc<double> a = lower_from_csr(make_stencil(Stencil::Poisson2D, 4));
  std::vector<double> x(16, 1.0);
  const DirectRun run = eigen_cholmod(a, x.data(), x.data());
  CHECK_EQ(run.status, std::string("skipped"));
  CHECK(run.reason.find("SSOLVE_CHOLMOD_DIR") != std::string::npos);
}

TEST_MAIN()
