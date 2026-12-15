// Copies a LowerCsc matrix into Eigen's format, lower triangle only, as its Cholesky solvers read it.
#pragma once

#include <Eigen/SparseCore>
#include <limits>
#include <stdexcept>
#include <vector>

#include "ssolve/lower_csc.hpp"

namespace ssolve_bench {

template <class Scalar>
using EigenSparse = Eigen::SparseMatrix<Scalar, Eigen::ColMajor, int>;

template <class Scalar>
EigenSparse<Scalar> to_eigen(const ssolve::LowerCsc<Scalar>& a) {
  if (a.nnz() > std::numeric_limits<int>::max()) throw std::runtime_error("the matrix is too large for Eigen's int");
  const std::vector<int> col_ptr(a.col_ptr.begin(), a.col_ptr.end());
  return Eigen::Map<const EigenSparse<Scalar>>(a.n, a.n, a.nnz(), col_ptr.data(), a.row.data(), a.val.data());
}

}  // namespace ssolve_bench
