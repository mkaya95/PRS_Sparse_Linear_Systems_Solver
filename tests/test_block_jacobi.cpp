// The block-Jacobi preconditioners: one block is the sequential preconditioner exactly, more blocks still
// converge, and the answer is bitwise the same for every thread count.
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "ssolve/backend.hpp"
#include "ssolve/block_jacobi.hpp"
#include "ssolve/cg.hpp"
#include "ssolve/generators.hpp"
#include "ssolve/omp_backend.hpp"
#include "ssolve/preconditioner.hpp"
#include "ssolve/threads.hpp"
#include "ssolve/verify.hpp"
#include "test_util.hpp"

using namespace ssolve;

namespace {

const Precond kKinds[] = {Precond::SymGaussSeidel, Precond::IncompleteCholesky, Precond::IncompleteCholeskyFixed,
                          Precond::IncompleteCholeskyZero};

CsrMatrix path_matrix(Index n) {
  Coo coo;
  coo.n_rows = coo.n_cols = n;
  for (Index i = 0; i < n; ++i) {
    if (i > 0) coo.add(i, i - 1, -1.0);
    coo.add(i, i, 2.5);
    if (i + 1 < n) coo.add(i, i + 1, -1.0);
  }
  return csr_from_coo(coo);
}

bool same_bits(const AlignedArray<double>& a, const AlignedArray<double>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

}  // namespace

TEST(block_starts_split_the_rows_evenly) {
  const CsrMatrix a = make_stencil(Stencil::Poisson2D, 40);  // 1,600 rows
  for (const int blocks : {1, 2, 3, 7, 16}) {
    const std::vector<Index> starts = block_starts(a, blocks);
    CHECK_EQ(static_cast<int>(starts.size()) - 1, blocks);
    CHECK_EQ(starts.front(), 0);
    CHECK_EQ(starts.back(), a.n_rows);
    for (std::size_t b = 1; b < starts.size(); ++b) {
      CHECK(starts[b] > starts[b - 1]);
      if (b + 1 < starts.size()) CHECK_EQ(starts[b] % 8, 0);
      const Index rows = starts[b] - starts[b - 1];
      CHECK(std::abs(rows - a.n_rows / blocks) <= 16);
    }
  }
  // More blocks than rows: one row each. No rows: no blocks.
  CHECK_EQ(block_starts(path_matrix(3), 10).size(), std::size_t{4});
  CHECK_EQ(block_starts(csr_from_coo(Coo{}), 4).size(), std::size_t{1});
  CHECK_THROWS_WITH(block_starts(path_matrix(3), 0), "at least one block");
}

TEST(dropped_share_counts_the_lower_entries_outside_the_blocks) {
  const CsrMatrix a = path_matrix(10);  // 9 lower entries, one of them (5, 4) across the cut at 5
  CHECK_NEAR(dropped_share(a, {0, 5, 10}), 1.0 / 9.0, 1e-15);
  CHECK_EQ(dropped_share(a, {0, 10}), 0.0);
  CHECK_NEAR(dropped_share(a, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}), 1.0, 1e-15);
}

TEST(diagonal_block_keeps_only_the_block_renumbered) {
  const CsrMatrix a = make_stencil(Stencil::Poisson2D, 4);  // 16 rows
  const CsrMatrix block = diagonal_block(a, 4, 12);
  CHECK_EQ(block.n_rows, 8);
  for (Index i = 0; i < block.n_rows; ++i) {
    std::int64_t expected = 0;
    for (std::int64_t k = a.row_ptr[4 + i]; k < a.row_ptr[5 + i]; ++k) expected += a.col[k] >= 4 && a.col[k] < 12;
    CHECK_EQ(block.row_ptr[i + 1] - block.row_ptr[i], expected);
    for (std::int64_t k = block.row_ptr[i]; k < block.row_ptr[i + 1]; ++k) {
      CHECK(block.col[k] >= 0 && block.col[k] < 8);
      if (k > block.row_ptr[i]) CHECK(block.col[k] > block.col[k - 1]);
    }
  }
  CHECK_THROWS_WITH(diagonal_block(a, 5, 20), "out of range");
}

TEST(one_block_is_the_sequential_preconditioner_exactly) {
  const CsrMatrix a = make_stencil(Stencil::Poisson2D, 30);
  const AlignedArray<double> b = rhs_for_random_solution(a);
  const std::size_t n = static_cast<std::size_t>(a.n_rows);
  const std::unique_ptr<Backend> backend = make_seq_backend(clone(a));
  for (const Precond kind : kKinds) {
    AlignedArray<double> x_exact(n), x_block(n);
    const SolveResult exact = cg(*backend, *make_preconditioner(kind, a), b.data(), x_exact.data(), {});
    const SolveResult block = cg(*backend, *make_block_jacobi_preconditioner(kind, a, 1), b.data(), x_block.data(), {});
    CHECK(exact.status == SolveStatus::Converged);
    CHECK_EQ(block.spmv_count, exact.spmv_count);
    CHECK(same_bits(x_block, x_exact));
  }
}

TEST(more_blocks_converge_with_a_few_more_iterations) {
  const CsrMatrix a = make_stencil(Stencil::Poisson3D, 16);  // 4,096 rows
  const AlignedArray<double> b = rhs_for_random_solution(a);
  const std::size_t n = static_cast<std::size_t>(a.n_rows);
  const std::unique_ptr<Backend> backend = make_omp_backend(clone(a), 1000);
  for (const Precond kind : kKinds) {
    AlignedArray<double> x_exact(n);
    const SolveResult exact = cg(*backend, *make_preconditioner(kind, a), b.data(), x_exact.data(), {});
    for (const int blocks : {2, 5, 16}) {
      AlignedArray<double> x(n);
      const SolveResult result =
          verified_cg(a, *backend, *make_block_jacobi_preconditioner(kind, a, blocks), b.data(), x.data(), {});
      CHECK(result.status == SolveStatus::Converged);
      CHECK(result.spmv_count >= exact.spmv_count - 2);
      CHECK(result.spmv_count <= 2 * exact.spmv_count);
    }
  }
}

TEST(block_jacobi_gives_the_same_bits_for_every_thread_count) {
  const CsrMatrix a = make_stencil(Stencil::Poisson2D, 50);
  const AlignedArray<double> b = rhs_for_random_solution(a);
  const std::size_t n = static_cast<std::size_t>(a.n_rows);
  for (const Precond kind : kKinds) {
    AlignedArray<double> reference(n);
    std::int64_t reference_count = -1;
    for (const int threads : {1, 2, 3, 8}) {
      set_threads(threads);
      const std::unique_ptr<Backend> backend = make_omp_backend(clone(a), 500);
      AlignedArray<double> x(n);
      const SolveResult result = cg(*backend, *make_block_jacobi_preconditioner(kind, a, 6), b.data(), x.data(), {});
      CHECK(result.status == SolveStatus::Converged);
      if (reference_count < 0) {
        reference_count = result.spmv_count;
        for (std::size_t i = 0; i < n; ++i) reference[i] = x[i];
      } else {
        CHECK_EQ(result.spmv_count, reference_count);
        CHECK(same_bits(x, reference));
      }
    }
  }
  set_threads(1);
}

TEST(block_jacobi_rejects_the_kinds_it_has_no_form_for) {
  const CsrMatrix a = path_matrix(10);
  CHECK_THROWS_WITH(make_block_jacobi_preconditioner(Precond::Jacobi, a, 2), "no form");
  CHECK_THROWS_WITH(make_block_jacobi_preconditioner(Precond::None, a, 2), "no form");
  Coo coo;
  coo.n_rows = 2;
  coo.n_cols = 3;
  CHECK_THROWS_WITH(make_block_jacobi_preconditioner(Precond::IncompleteCholeskyZero, csr_from_coo(coo), 1), "square");
}

TEST(a_failing_block_reports_its_error) {
  // Row 7 has a zero diagonal: SGS must refuse it from whichever thread builds that block.
  Coo coo;
  coo.n_rows = coo.n_cols = 16;
  for (Index i = 0; i < 16; ++i) coo.add(i, i, i == 7 ? 0.0 : 2.0);
  set_threads(4);
  CHECK_THROWS_WITH(make_block_jacobi_preconditioner(Precond::SymGaussSeidel, csr_from_coo(coo), 4), "diagonal");
  set_threads(1);
}

TEST_MAIN()
