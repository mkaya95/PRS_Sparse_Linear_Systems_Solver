// A direct solver for A x = b: sparse Cholesky factorization P A Pᵀ = L·Lᴴ, for symmetric (real) and
// Hermitian (complex) positive definite matrices.
//
//   Cholesky<double> solver;
//   solver.analyze(a);      // ordering and structure: once per sparsity pattern
//   solver.factorize(a);    // values: again whenever only they change
//   solver.solve(b, x);     // any number of right-hand sides
//
// Two factorizations are available. Simple computes L row by row and suits matrices whose factor stays very
// sparse. Multifrontal works on dense blocks (supernodes), which pays off as soon as the factor fills in,
// and is the one that runs in parallel. Auto picks by the arithmetic per entry of L.
//
// With `parallel` the work is shared by max_threads() OpenMP threads (ssolve/threads.hpp). The factor and the
// solution are bitwise the same for every thread count.
#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>

#include "ssolve/lower_csc.hpp"

namespace ssolve {

enum class FactorKind { Auto, Simple, Multifrontal };
const char* to_string(FactorKind kind);

// How the rows are ordered to keep L sparse. Auto starts with MinimumDegree, which is fast. If the factorization
// would then still take much longer than the ordering, it also tries NestedDissection and keeps the better one.
enum class OrderingKind { Auto, MinimumDegree, NestedDissection };
const char* to_string(OrderingKind kind);

struct CholeskyOptions {
  FactorKind kind = FactorKind::Auto;
  bool parallel = false;
  OrderingKind ordering = OrderingKind::Auto;
};

struct CholeskyStats {
  FactorKind kind = FactorKind::Auto;  // the one used
  OrderingKind ordering = OrderingKind::Auto;  // the one used
  std::int64_t nnz_l = 0;              // entries of L, without the zeros that blocks store
  double flops = 0.0;                  // real operations of the factorization: Σ (column count)², 4 times that if complex
  Index supernodes = 0;                // 0 for Simple
  std::int64_t factor_bytes = 0;       // what L takes
  std::int64_t peak_bytes = 0;         // the estimated most the solver holds, known after analyze()
  double order_s = 0.0;                // parts of analyze()
  double symbolic_s = 0.0;
};

// Thrown by factorize(). `row` is the row of A, from 0, whose pivot was not positive. Which row that is
// depends on the elimination order, but any such row proves that A is not positive definite.
class NotPositiveDefinite : public std::runtime_error {
 public:
  explicit NotPositiveDefinite(Index row);
  Index row;
};

template <class Scalar>
class Cholesky {
 public:
  Cholesky();
  ~Cholesky();
  Cholesky(Cholesky&&) noexcept;
  Cholesky& operator=(Cholesky&&) noexcept;

  void analyze(const LowerCsc<Scalar>& a, const CholeskyOptions& options = {});
  // The matrix must have the pattern given to analyze().
  void factorize(const LowerCsc<Scalar>& a);
  // b and x have n entries and may be the same array.
  void solve(const Scalar* b, Scalar* x) const;
  const CholeskyStats& stats() const;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace ssolve
