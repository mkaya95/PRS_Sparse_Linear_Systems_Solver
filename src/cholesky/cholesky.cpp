#include "ssolve/cholesky.hpp"

#include <string>
#include <utility>

#include "amd_order.hpp"
#include "graph.hpp"
#include "multifrontal.hpp"
#include "nested_dissection.hpp"
#include "simple_factor.hpp"
#include "ssolve/timer.hpp"
#include "symbolic.hpp"

namespace ssolve {

namespace {

// Arithmetic per entry of L from which dense blocks beat the simple factorization, as in CHOLMOD
// (Y. Chen et al., ACM TOMS 35(3), 2008).
constexpr double kBlocksPayOff = 40.0;

// Nested dissection takes as long as this many multiply-adds per entry of the graph. Measured: both grow with the
// clock rate, so the ratio changes little from one processor to another. It is tried if the factorization takes
// at least twice that. On a small graph it saves a smaller share of the work, so there the factorization must take
// five times as long.
constexpr double kDissectionCost = 2e4;
constexpr Index kSmallGraph = 50000;

// Entries from which on the analysis uses threads. Below, all the steps that could be shared take about a
// millisecond together, and waking the threads up costs as much.
constexpr std::int64_t kWorthThreads = 500000;

// The part of Elimination::squares that no order avoids: the rows of one vertex are a dense block on the diagonal.
// In a matrix with few entries outside of these blocks it would outweigh all the rest.
double unavoidable_squares(const cholesky::Graph& graph) {
  double sum = 0.0;
  for (const double rows : graph.weight) sum += rows * (rows + 1) * (2 * rows + 1) / 6;
  return sum;
}

cholesky::Elimination best_elimination(const cholesky::Graph& graph, bool is_complex, int threads,
                                       OrderingKind& ordering) {
  using namespace cholesky;
  Elimination best;
  if (ordering != OrderingKind::NestedDissection) {
    best = eliminate(graph, amd_order(graph));
    const double avoidable = best.squares - unavoidable_squares(graph);
    const double work = is_complex ? 4.0 * avoidable : avoidable;
    const double times = graph.size() < kSmallGraph ? 5.0 : 2.0;
    if (ordering == OrderingKind::MinimumDegree ||
        work <= times * kDissectionCost * static_cast<double>(graph.entries())) {
      ordering = OrderingKind::MinimumDegree;
      return best;
    }
  }
  const bool choose = ordering == OrderingKind::Auto;
  const std::vector<Index> order = choose ? nested_dissection_order(graph, threads, best.squares)
                                          : nested_dissection_order(graph, threads);
  if (order.empty()) {
    ordering = OrderingKind::MinimumDegree;
    return best;
  }
  Elimination dissected = eliminate(graph, order);
  if (ordering == OrderingKind::Auto && best.squares <= dissected.squares) {
    ordering = OrderingKind::MinimumDegree;
    return best;
  }
  ordering = OrderingKind::NestedDissection;
  return dissected;
}

}  // namespace

const char* to_string(FactorKind kind) {
  switch (kind) {
    case FactorKind::Auto:
      return "auto";
    case FactorKind::Simple:
      return "simple";
    case FactorKind::Multifrontal:
      return "multifrontal";
  }
  return "unknown";
}

const char* to_string(OrderingKind kind) {
  switch (kind) {
    case OrderingKind::Auto:
      return "auto";
    case OrderingKind::MinimumDegree:
      return "minimum-degree";
    case OrderingKind::NestedDissection:
      return "nested-dissection";
  }
  return "unknown";
}

NotPositiveDefinite::NotPositiveDefinite(Index failed_row)
    : std::runtime_error("the matrix is not positive definite: the pivot of row " + std::to_string(failed_row + 1) +
                         " is not positive"),
      row(failed_row) {}

template <class Scalar>
struct Cholesky<Scalar>::State {
  Index n = 0;
  std::int64_t nnz = 0;
  bool factorized = false;
  std::vector<Index> order;  // order[k] is the row of A that is row k of L
  CholeskyStats stats;
  cholesky::SimpleFactor<Scalar> simple;
  cholesky::MultifrontalFactor<Scalar> multifrontal;
};

template <class Scalar>
Cholesky<Scalar>::Cholesky() : state_(std::make_unique<State>()) {}
template <class Scalar>
Cholesky<Scalar>::~Cholesky() = default;
template <class Scalar>
Cholesky<Scalar>::Cholesky(Cholesky&&) noexcept = default;
template <class Scalar>
Cholesky<Scalar>& Cholesky<Scalar>::operator=(Cholesky&&) noexcept = default;

template <class Scalar>
void Cholesky<Scalar>::analyze(const LowerCsc<Scalar>& a, const CholeskyOptions& options) {
  using namespace cholesky;
  if (a.n <= 0) throw std::runtime_error("the matrix is empty");
  state_ = std::make_unique<State>();
  State& s = *state_;
  s.n = a.n;
  s.nnz = a.nnz();
  const int all = options.parallel ? max_threads() : 1;
  const int threads = s.nnz < kWorthThreads ? 1 : all;

  const double start = wall_seconds();
  const CompressedGraph compressed = compress(graph_of(a.n, a.col_ptr.data(), a.row.data(), threads), threads);
  CholeskyStats& stats = s.stats;
  stats.ordering = options.ordering;
  const Elimination steps =
      best_elimination(compressed.graph, sizeof(Scalar) == sizeof(Complex), threads, stats.ordering);
  const double ordered = wall_seconds();

  RowElimination rows = by_rows(compressed, steps);
  s.order = std::move(rows.order);
  const std::vector<Index> new_index = inverse(s.order);

  stats.nnz_l = static_cast<std::int64_t>(steps.entries);
  stats.flops = sizeof(Scalar) == sizeof(Complex) ? 4.0 * steps.squares : steps.squares;
  stats.kind = options.kind;
  if (stats.kind == FactorKind::Auto) {
    stats.kind = steps.squares >= kBlocksPayOff * steps.entries ? FactorKind::Multifrontal : FactorKind::Simple;
  }
  if (stats.kind == FactorKind::Simple) {
    s.simple.analyze(permute_triangle(a.n, a.col_ptr.data(), a.row.data(), new_index, Triangle::Upper, threads),
                     std::move(rows.parent), rows.count);
    stats.factor_bytes = s.simple.bytes();
    stats.peak_bytes = stats.factor_bytes + s.nnz * 12;
  } else {
    s.multifrontal.analyze(
        find_supernodes(compressed.graph, steps),
        permute_triangle(a.n, a.col_ptr.data(), a.row.data(), new_index, Triangle::Lower, threads), all);
    stats.supernodes = s.multifrontal.supernodes();
    stats.factor_bytes = s.multifrontal.factor_bytes();
    stats.peak_bytes = s.multifrontal.peak_bytes();
  }
  stats.order_s = ordered - start;
  stats.symbolic_s = wall_seconds() - ordered;
}

template <class Scalar>
void Cholesky<Scalar>::factorize(const LowerCsc<Scalar>& a) {
  State& s = *state_;
  if (s.n == 0) throw std::runtime_error("call analyze() before factorize()");
  if (a.n != s.n || a.nnz() != s.nnz) throw std::runtime_error("the matrix does not have the analyzed pattern");
  s.factorized = false;
  const Index failed = s.stats.kind == FactorKind::Simple ? s.simple.factorize(a.val.data())
                                                         : s.multifrontal.factorize(a.val.data());
  if (failed >= 0) throw NotPositiveDefinite(s.order[failed]);
  s.factorized = true;
}

template <class Scalar>
void Cholesky<Scalar>::solve(const Scalar* b, Scalar* x) const {
  const State& s = *state_;
  if (!s.factorized) throw std::runtime_error("call factorize() before solve()");
  AlignedArray<Scalar> y(static_cast<std::size_t>(s.n));
  for (Index k = 0; k < s.n; ++k) y[k] = b[s.order[k]];
  if (s.stats.kind == FactorKind::Simple) {
    s.simple.solve(y.data());
  } else {
    s.multifrontal.solve(y.data());
  }
  for (Index k = 0; k < s.n; ++k) x[s.order[k]] = y[k];
}

template <class Scalar>
const CholeskyStats& Cholesky<Scalar>::stats() const {
  return state_->stats;
}

template class Cholesky<double>;
template class Cholesky<Complex>;

}  // namespace ssolve
