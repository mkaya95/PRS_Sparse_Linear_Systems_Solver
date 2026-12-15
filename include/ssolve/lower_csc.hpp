// The lower triangle of a symmetric or Hermitian matrix, by columns: what the Cholesky solver works on.
#pragma once

#include <complex>
#include <cstdint>
#include <vector>

#include "ssolve/aligned_array.hpp"
#include "ssolve/matrix.hpp"

namespace ssolve {

using Complex = std::complex<double>;

// Row indices are sorted inside each column, so the first entry of column j is the diagonal A(j, j).
// Scalar is double or Complex. The diagonal of a Hermitian matrix is real and is stored with a zero
// imaginary part.
template <class Scalar>
struct LowerCsc {
  Index n = 0;
  AlignedArray<std::int64_t> col_ptr;  // n + 1 entries
  AlignedArray<Index> row;
  AlignedArray<Scalar> val;

  std::int64_t nnz() const { return n == 0 ? 0 : col_ptr[static_cast<std::size_t>(n)]; }
  // Entries of the whole matrix: every off-diagonal one counts twice.
  std::int64_t nnz_full() const { return 2 * nnz() - n; }
};

// Entries of a whole matrix in any order, numbered from 0. Duplicates are summed.
template <class Scalar>
struct Triplets {
  Index n = 0;
  std::vector<Index> row;
  std::vector<Index> col;
  std::vector<Scalar> val;

  void add(Index r, Index c, Scalar v) {
    row.push_back(r);
    col.push_back(c);
    val.push_back(v);
  }
};

// Both take the whole matrix and check what Cholesky needs and can be checked before factorizing: the
// matrix is not empty, A(i, j) = conj(A(j, i)) to 1e-12 of the largest entry, every value is finite, and
// every diagonal entry is present, real and positive. Otherwise they throw std::runtime_error naming the
// first offending entry, numbered from 1 as in matrix files.
template <class Scalar>
LowerCsc<Scalar> lower_from_triplets(const Triplets<Scalar>& a);
LowerCsc<double> lower_from_csr(const CsrMatrix& a);

// y = A x for the whole matrix. A plain loop that shares no code with the solver.
template <class Scalar>
void multiply(const LowerCsc<Scalar>& a, const Scalar* x, Scalar* y);

// ‖b − A x‖₂ / ‖b‖₂, or ‖A x‖₂ for b = 0. NaN if any value is not finite.
template <class Scalar>
double relative_residual(const LowerCsc<Scalar>& a, const Scalar* b, const Scalar* x);

// ‖x − reference‖₂ / ‖reference‖₂
template <class Scalar>
double relative_error(Index n, const Scalar* x, const Scalar* reference);

// A fixed pseudo-random solution, the same on every machine. For double it is random_solution(n).
template <class Scalar>
std::vector<Scalar> known_solution(Index n);

}  // namespace ssolve
