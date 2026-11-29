// The OpenMP backends against the sequential ones, at several thread counts and partitions.
//
// Elementwise results (spmv, the vector updates) must equal the sequential backend's exactly, since each
// row and element is computed by the same code. Sums are added per chunk, so they may differ from the
// sequential ones in the last bits, but must be bitwise the same for every thread count.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "ssolve/backend.hpp"
#include "ssolve/cg.hpp"
#include "ssolve/generators.hpp"
#include "ssolve/jacobi_scaled.hpp"
#include "ssolve/omp_backend.hpp"
#include "ssolve/threads.hpp"
#include "test_util.hpp"

using namespace ssolve;

namespace {

const int kThreads[] = {1, 2, 3, 5, 12};
const std::int64_t kChunkCosts[] = {1, 16, 1000, kOmpChunkCost};

std::vector<double> ramp(std::size_t n, double start, double step) {
  std::vector<double> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = start + step * std::sin(static_cast<double>(i) * 0.7 + 0.3);
  return v;
}

CsrMatrix path_matrix(Index n, bool varying_diagonal = false) {
  Coo coo;
  coo.n_rows = coo.n_cols = n;
  for (Index i = 0; i < n; ++i) {
    if (i > 0) coo.add(i, i - 1, -1.0);
    coo.add(i, i, varying_diagonal ? 2.5 * (1 + i % 7) : 2.5);
    if (i + 1 < n) coo.add(i, i + 1, -1.0);
  }
  return csr_from_coo(coo);
}

// A path with one long row (row 0 couples to every 3rd unknown), so rows of 3 and of n / 3 entries share
// a matrix and the partition must balance non-zeros, not rows.
CsrMatrix arrow_matrix(Index n) {
  Coo coo;
  coo.n_rows = coo.n_cols = n;
  for (Index i = 0; i < n; ++i) {
    coo.add(i, i, 4.0 + n);
    if (i > 0) coo.add(i, i - 1, -1.0);
    if (i + 1 < n) coo.add(i, i + 1, -1.0);
    if (i > 1 && i % 3 == 0) {
      coo.add(0, i, -0.5);
      coo.add(i, 0, -0.5);
    }
  }
  return csr_from_coo(coo);
}

std::vector<CsrMatrix> matrices() {
  std::vector<CsrMatrix> all;
  for (const Index n : {1, 3, 7, 8, 9, 17, 33, 100}) all.push_back(path_matrix(n));
  all.push_back(arrow_matrix(301));
  all.push_back(make_stencil(Stencil::Poisson2D, 30));
  all.push_back(make_stencil(Stencil::Poisson3D, 9));
  all.push_back(make_stencil(Stencil::Point27, 7));
  return all;
}

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }

#define CHECK_SAME_BITS(a, b) CHECK(same_bits((a), (b)))

// Runs check(backend) for the OpenMP backend at every thread count and chunk cost, with the results of
// one thread and the default cost passed as the reference for bitwise equality.
template <class Make, class Run>
void across_threads(Make make, Run run) {
  for (const std::int64_t cost : kChunkCosts) {
    const std::unique_ptr<Backend> backend = make(cost);
    std::vector<double> reference;
    for (const int threads : kThreads) {
      set_threads(threads);
      const std::vector<double> got = run(*backend);
      if (reference.empty()) {
        reference = got;
        continue;
      }
      CHECK_EQ(got.size(), reference.size());
      for (std::size_t i = 0; i < got.size() && i < reference.size(); ++i) {
        if (!same_bits(got[i], reference[i])) {
          test_util::fail(__FILE__, __LINE__, "threads " + std::to_string(threads) + ", cost " +
                                                  std::to_string(cost) + ", value " + std::to_string(i));
          break;
        }
      }
    }
  }
  set_threads(1);
}

}  // namespace

TEST(set_threads_rejects_zero) { CHECK_THROWS_WITH(set_threads(0), "at least 1"); }

TEST(row_chunks_cover_the_rows_in_multiples_of_8) {
  for (const CsrMatrix& a : matrices()) {
    for (const std::int64_t cost : kChunkCosts) {
      const std::vector<std::int64_t> rows = omp_row_chunks(a, cost);
      CHECK_EQ(rows.front(), 0);
      CHECK_EQ(rows.back(), static_cast<std::int64_t>(a.n_rows));
      for (std::size_t c = 1; c < rows.size(); ++c) {
        CHECK(rows[c] > rows[c - 1]);
        if (c + 1 < rows.size()) CHECK_EQ(rows[c] % 8, 0);
      }
    }
  }
  CHECK_EQ(omp_row_chunks(csr_from_coo(Coo{}), 16).size(), std::size_t{1});
}

TEST(row_chunks_balance_non_zeros) {
  // Point27 at 30: 27,000 rows and 690,000 non-zeros, about 11 chunks of the default cost.
  const CsrMatrix a = make_stencil(Stencil::Point27, 30);
  const std::vector<std::int64_t> rows = omp_row_chunks(a);
  CHECK(rows.size() >= 10);
  const double cost = static_cast<double>(a.nnz() + a.n_rows) / static_cast<double>(rows.size() - 1);
  for (std::size_t c = 1; c < rows.size(); ++c) {
    const double piece = static_cast<double>(a.row_ptr[rows[c]] - a.row_ptr[rows[c - 1]] + rows[c] - rows[c - 1]);
    CHECK(piece < 1.1 * cost && piece > 0.9 * cost);
  }
  // The arrow's first row holds a third of its entries, so the first chunk is short in rows.
  const CsrMatrix arrow = arrow_matrix(3001);
  const std::vector<std::int64_t> arrow_rows = omp_row_chunks(arrow, 200);
  CHECK(arrow_rows[1] < arrow_rows[2] - arrow_rows[1]);
}

TEST(omp_spmv_equals_the_sequential_spmv_exactly) {
  for (const CsrMatrix& a : matrices()) {
    const std::size_t n = static_cast<std::size_t>(a.n_rows);
    const std::vector<double> x = ramp(n, 1.0, 0.75);
    std::vector<double> expected(n);
    make_seq_backend(clone(a))->spmv(x.data(), expected.data());
    for (const std::int64_t cost : kChunkCosts) {
      const std::unique_ptr<Backend> backend = make_omp_backend(clone(a), cost);
      for (const int threads : kThreads) {
        set_threads(threads);
        std::vector<double> y(n, -7.0);
        backend->spmv(x.data(), y.data());
        CHECK(y == expected);
        std::vector<double> y_dot(n, -7.0);
        const double dot = backend->spmv_dot(x.data(), y_dot.data());
        CHECK(y_dot == expected);
        double reference = 0.0;
        for (std::size_t i = 0; i < n; ++i) reference += x[i] * expected[i];
        CHECK_NEAR(dot, reference, 1e-12 * (1.0 + std::fabs(reference)));
      }
    }
  }
  set_threads(1);
}

// With more than one thread the CSR backend writes an aligned y with streaming stores, and an unaligned
// one with normal stores; both must give the sequential values, also when n is not a multiple of 4.
TEST(omp_spmv_with_streaming_stores_equals_the_sequential_spmv) {
  for (const CsrMatrix& a : {make_stencil(Stencil::Poisson2D, 41), arrow_matrix(1003), path_matrix(9)}) {
    const std::size_t n = static_cast<std::size_t>(a.n_rows);
    const std::vector<double> x = ramp(n, 1.0, 0.75);
    std::vector<double> expected(n);
    make_seq_backend(clone(a))->spmv(x.data(), expected.data());
    for (const int threads : {2, 5}) {
      set_threads(threads);
      const std::unique_ptr<Backend> backend = make_omp_backend(clone(a), 64);
      AlignedArray<double> aligned(n + 1);
      backend->spmv(x.data(), aligned.data());
      for (std::size_t i = 0; i < n; ++i) CHECK_EQ(aligned[i], expected[i]);
      aligned.fill(-1.0);
      backend->spmv_dot(x.data(), aligned.data());
      for (std::size_t i = 0; i < n; ++i) CHECK_EQ(aligned[i], expected[i]);
      backend->spmv(x.data(), aligned.data() + 1);  // 8 bytes past alignment: normal stores
      for (std::size_t i = 0; i < n; ++i) CHECK_EQ(aligned[i + 1], expected[i]);
    }
  }
  set_threads(1);
}

// The arrow at 40,000 rows couples row 0 to columns beyond 2^15, so its backend keeps 32-bit columns;
// every other test matrix fits 16-bit offsets. Both storage kinds must give the sequential product.
TEST(omp_spmv_keeps_32_bit_columns_when_offsets_do_not_fit) {
  const CsrMatrix a = arrow_matrix(40000);
  const std::size_t n = static_cast<std::size_t>(a.n_rows);
  const std::vector<double> x = ramp(n, 1.0, 0.75);
  std::vector<double> expected(n), y(n);
  make_seq_backend(clone(a))->spmv(x.data(), expected.data());
  for (const int threads : {1, 3}) {
    set_threads(threads);
    make_omp_backend(clone(a), 1000)->spmv(x.data(), y.data());
    CHECK(y == expected);
  }
  set_threads(1);
}

TEST(omp_reductions_are_bitwise_the_same_for_every_thread_count) {
  for (const CsrMatrix& a : matrices()) {
    const std::size_t n = static_cast<std::size_t>(a.n_rows);
    const std::vector<double> x = ramp(n, 1.0, 0.75), y = ramp(n, -0.5, 2.0), d = ramp(n, 3.0, 1.0);
    across_threads([&](std::int64_t cost) { return make_omp_backend(clone(a), cost); },
                   [&](const Backend& backend) {
                     std::vector<double> out(n), x2 = x, r = y;
                     std::vector<double> sums = {backend.dot(x.data(), y.data()),
                                                 backend.spmv_dot(x.data(), out.data()),
                                                 backend.weighted_dot(d.data(), x.data()),
                                                 backend.cg_update(0.375, x.data(), y.data(), x2.data(), r.data())};
                     x2 = x;
                     r = y;
                     const RrRz pair = backend.jacobi_update(-0.625, x.data(), y.data(), x2.data(), r.data(), d.data());
                     sums.push_back(pair.rr);
                     sums.push_back(pair.rz);
                     return sums;
                   });
  }
}

TEST(omp_vector_kernels_equal_the_sequential_ones) {
  for (const CsrMatrix& a : matrices()) {
    const std::size_t n = static_cast<std::size_t>(a.n_rows);
    const std::unique_ptr<Backend> seq = make_seq_backend(clone(a));
    const std::vector<double> p = ramp(n, 1.0, 1.0), q = ramp(n, -2.0, 0.5), d = ramp(n, 2.0, 0.25);
    for (const std::int64_t cost : kChunkCosts) {
      const std::unique_ptr<Backend> omp = make_omp_backend(clone(a), cost);
      for (const int threads : kThreads) {
        set_threads(threads);
        std::vector<double> x1 = ramp(n, 3.0, -1.0), r1 = ramp(n, 5.0, 0.25), x2 = x1, r2 = r1;
        const double rr1 = seq->cg_update(0.375, p.data(), q.data(), x1.data(), r1.data());
        const double rr2 = omp->cg_update(0.375, p.data(), q.data(), x2.data(), r2.data());
        CHECK(x1 == x2);
        CHECK(r1 == r2);
        CHECK_NEAR(rr1, rr2, 1e-12 * rr1);
        const RrRz s1 = seq->jacobi_update(-0.5, p.data(), q.data(), x1.data(), r1.data(), d.data());
        const RrRz s2 = omp->jacobi_update(-0.5, p.data(), q.data(), x2.data(), r2.data(), d.data());
        CHECK(x1 == x2);
        CHECK(r1 == r2);
        CHECK_NEAR(s1.rr, s2.rr, 1e-12 * s1.rr);
        CHECK_NEAR(s1.rz, s2.rz, 1e-12 * std::fabs(s1.rz));
        CHECK_NEAR(seq->dot(p.data(), q.data()), omp->dot(p.data(), q.data()), 1e-12 * (1.0 + n));
        CHECK_NEAR(seq->weighted_dot(d.data(), p.data()), omp->weighted_dot(d.data(), p.data()), 1e-12 * (1.0 + n));

        std::vector<double> y1 = q, y2 = q;
        seq->xpby(p.data(), 0.5, y1.data());
        omp->xpby(p.data(), 0.5, y2.data());
        CHECK(y1 == y2);
        seq->jacobi_direction(d.data(), p.data(), -1.5, y1.data());
        omp->jacobi_direction(d.data(), p.data(), -1.5, y2.data());
        CHECK(y1 == y2);
        seq->multiply(d.data(), p.data(), y1.data());
        omp->multiply(d.data(), p.data(), y2.data());
        CHECK(y1 == y2);
        omp->copy(p.data(), y2.data());
        CHECK(y2 == p);
        omp->set_zero(y2.data());
        for (const double v : y2) CHECK_EQ(v, 0.0);
      }
    }
  }
  set_threads(1);
}

TEST(omp_unit_diagonal_backends_equal_the_sequential_ones) {
  for (const CsrMatrix& a : {make_stencil(Stencil::Poisson2D, 25), arrow_matrix(301), path_matrix(17, true)}) {
    const JacobiScaling scaling = jacobi_scaling(a);
    const std::size_t n = static_cast<std::size_t>(a.n_rows);
    const std::vector<double> x = ramp(n, 1.0, -0.25);
    std::vector<double> expected(n), expected_sell(n);
    make_seq_backend_unit_diagonal(clone(scaling.off_diagonal))->spmv(x.data(), expected.data());
    make_sell_backend_unit_diagonal(scaling.off_diagonal)->spmv(x.data(), expected_sell.data());
    for (const int threads : kThreads) {
      set_threads(threads);
      std::vector<double> y(n), y_sell(n);
      make_omp_backend_unit_diagonal(clone(scaling.off_diagonal), 16)->spmv(x.data(), y.data());
      make_omp_sell_backend_unit_diagonal(scaling.off_diagonal, 8, 16, 16)->spmv(x.data(), y_sell.data());
      CHECK(y == expected);
      for (std::size_t i = 0; i < n; ++i) CHECK_NEAR(y_sell[i], expected_sell[i], 0.0);
    }
  }
  set_threads(1);
  CHECK_THROWS_WITH(make_omp_backend_unit_diagonal(path_matrix(4)), "without its diagonal");
}

TEST(omp_sell_equals_the_sequential_sell_for_every_chunk_and_sigma) {
  for (const CsrMatrix& a : matrices()) {
    const std::size_t n = static_cast<std::size_t>(a.n_rows);
    const std::vector<double> x = ramp(n, 1.0, -0.375);
    for (const int chunk : {4, 8, 16, 32}) {
      for (const Index sigma : {Index{1}, Index{chunk}, Index{256}}) {
        std::vector<double> expected(n);
        const double expected_dot = make_sell_backend(a, chunk, sigma)->spmv_dot(x.data(), expected.data());
        across_threads([&](std::int64_t cost) { return make_omp_sell_backend(a, chunk, sigma, cost); },
                       [&](const Backend& backend) {
                         std::vector<double> y(n, -9.0);
                         const double dot = backend.spmv_dot(x.data(), y.data());
                         if (y != expected) {
                           test_util::fail(__FILE__, __LINE__, "SELL n=" + std::to_string(n) + " C=" +
                                                                   std::to_string(chunk) + " sigma=" +
                                                                   std::to_string(sigma));
                         }
                         CHECK_NEAR(dot, expected_dot, 1e-12 * (1.0 + std::fabs(expected_dot)));
                         backend.spmv(x.data(), y.data());
                         CHECK(y == expected);
                         return std::vector<double>{dot};
                       });
      }
    }
  }
}

TEST(omp_backends_reject_what_the_sequential_ones_reject) {
  Coo coo;
  coo.n_rows = 2;
  coo.n_cols = 3;
  CHECK_THROWS_WITH(make_omp_backend(csr_from_coo(coo)), "square");
  CHECK_THROWS_WITH(make_omp_sell_backend(csr_from_coo(coo)), "square");
  CHECK_THROWS_WITH(make_omp_backend(path_matrix(4), 0), "chunk cost");
  CHECK_THROWS_WITH(make_omp_sell_backend(path_matrix(4), 6), "SELL chunk");
}

TEST(empty_omp_backend_does_nothing) {
  const std::unique_ptr<Backend> backend = make_omp_backend(csr_from_coo(Coo{}));
  CHECK_EQ(backend->n(), 0);
  CHECK_EQ(backend->dot(nullptr, nullptr), 0.0);
  CHECK_EQ(backend->spmv_dot(nullptr, nullptr), 0.0);
}

TEST(cg_on_the_omp_backend_gives_the_same_bits_for_every_thread_count) {
  for (const CsrMatrix& a : {make_stencil(Stencil::Poisson3D, 14), arrow_matrix(2000)}) {
    const AlignedArray<double> b = rhs_for_random_solution(a);
    const std::size_t n = static_cast<std::size_t>(a.n_rows);
    const AlignedArray<double> inv_diag = jacobi_inverse_diagonal(a);
    AlignedArray<double> x_seq(n);
    const SolveResult seq = cg(*make_seq_backend(clone(a)), inv_diag.data(), b.data(), x_seq.data(), {});
    across_threads([&](std::int64_t cost) { return make_omp_backend(clone(a), cost); },
                   [&](const Backend& backend) {
                     AlignedArray<double> x(n);
                     const SolveResult result = cg(backend, inv_diag.data(), b.data(), x.data(), {});
                     CHECK(result.status == SolveStatus::Converged);
                     CHECK(std::llabs(result.spmv_count - seq.spmv_count) <= 1);
                     for (std::size_t i = 0; i < n; ++i) CHECK_NEAR(x[i], x_seq[i], 1e-6);
                     std::vector<double> out(x.begin(), x.end());
                     out.push_back(static_cast<double>(result.spmv_count));
                     return out;
                   });
  }
}

TEST(scaled_jacobi_on_omp_backends_matches_the_sequential_solve) {
  const CsrMatrix a = make_stencil(Stencil::Poisson2D, 40);
  const JacobiScaling scaling = jacobi_scaling(a);
  const AlignedArray<double> b = rhs_for_random_solution(a);
  const std::size_t n = static_cast<std::size_t>(a.n_rows);
  AlignedArray<double> x_seq(n);
  const SolveResult seq =
      cg_scaled_jacobi(*make_seq_backend_unit_diagonal(clone(scaling.off_diagonal)), scaling, b.data(), x_seq.data(), {});
  for (const bool sell : {false, true}) {
    across_threads(
        [&](std::int64_t cost) {
          return sell ? make_omp_sell_backend_unit_diagonal(scaling.off_diagonal, 8, 256, cost)
                      : make_omp_backend_unit_diagonal(clone(scaling.off_diagonal), cost);
        },
        [&](const Backend& backend) {
          AlignedArray<double> x(n);
          const SolveResult result = cg_scaled_jacobi(backend, scaling, b.data(), x.data(), {});
          CHECK(result.status == SolveStatus::Converged);
          CHECK(std::llabs(result.spmv_count - seq.spmv_count) <= 1);
          for (std::size_t i = 0; i < n; ++i) CHECK_NEAR(x[i], x_seq[i], 1e-6);
          return std::vector<double>(x.begin(), x.end());
        });
  }
}

TEST_MAIN()
