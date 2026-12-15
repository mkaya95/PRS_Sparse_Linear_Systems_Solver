#include "ssolve/cholesky.hpp"

#include <string>
#include <utility>

#include "multifrontal.hpp"
#include "simple_factor.hpp"
#include "ssolve/amd_order.hpp"
#include "ssolve/timer.hpp"
#include "symbolic.hpp"

namespace ssolve {

namespace {

// Arithmetic per entry of L from which dense blocks beat the simple factorization, as in CHOLMOD
// (Y. Chen et al., ACM TOMS 35(3), 2008).
constexpr double kBlocksPayOff = 40.0;

std::vector<Index> inverse(const std::vector<Index>& order) {
  std::vector<Index> to(order.size());
  for (std::size_t k = 0; k < order.size(); ++k) to[order[k]] = static_cast<Index>(k);
  return to;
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
  const int threads = options.parallel ? max_threads() : 1;

  const double start = wall_seconds();
  s.order = amd_order(a.n, a.col_ptr.data(), a.row.data());
  const double ordered = wall_seconds();

  // Renumber in a postorder of the elimination tree. The fill stays the same and subtrees become contiguous.
  std::vector<Index> parent;
  {
    const std::vector<Index> tree = elimination_tree(
        permute_triangle(a.n, a.col_ptr.data(), a.row.data(), inverse(s.order), Triangle::Upper));
    const std::vector<Index> post = postorder(tree);
    const std::vector<Index> position = inverse(post);
    std::vector<Index> order(post.size());
    parent.resize(post.size());
    for (std::size_t k = 0; k < post.size(); ++k) {
      order[k] = s.order[post[k]];
      parent[k] = tree[post[k]] < 0 ? -1 : position[tree[post[k]]];
    }
    s.order = std::move(order);
  }
  const std::vector<Index> new_index = inverse(s.order);
  PermutedTriangle upper = permute_triangle(a.n, a.col_ptr.data(), a.row.data(), new_index, Triangle::Upper);
  const std::vector<Index> count = column_counts(upper, parent);

  CholeskyStats& stats = s.stats;
  double squares = 0.0;
  for (const Index c : count) {
    stats.nnz_l += c;
    squares += static_cast<double>(c) * c;
  }
  stats.flops = sizeof(Scalar) == sizeof(Complex) ? 4.0 * squares : squares;
  stats.kind = options.kind;
  if (stats.kind == FactorKind::Auto) {
    stats.kind = squares >= kBlocksPayOff * static_cast<double>(stats.nnz_l) ? FactorKind::Multifrontal
                                                                           : FactorKind::Simple;
  }
  if (stats.kind == FactorKind::Simple) {
    s.simple.analyze(std::move(upper), std::move(parent), count);
    stats.factor_bytes = s.simple.bytes();
    stats.peak_bytes = stats.factor_bytes + s.nnz * 12;
  } else {
    upper = {};
    s.multifrontal.analyze(permute_triangle(a.n, a.col_ptr.data(), a.row.data(), new_index, Triangle::Lower), parent,
                           count, threads);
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
