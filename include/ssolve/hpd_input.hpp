// Loads a symmetric or Hermitian positive definite matrix, real or complex, for the direct solvers.
#pragma once

#include <string>
#include <string_view>

#include "ssolve/lower_csc.hpp"

namespace ssolve {

enum class ScalarChoice {
  Auto,    // a complex file whose imaginary parts are all zero is solved as a real matrix
  Complex  // every matrix is solved in complex arithmetic
};

// Exactly one of the two matrices is filled, as is_complex says.
struct HpdInput {
  bool is_complex = false;
  LowerCsc<double> real;
  LowerCsc<Complex> complex;

  Index n() const { return is_complex ? complex.n : real.n; }
  std::int64_t nnz_full() const { return is_complex ? complex.nnz_full() : real.nnz_full(); }
};

// The format is recognized by content, not by the file name:
//   a generated spec such as poisson2d:100 (ssolve/matrix_spec.hpp)
//   a Matrix Market file, real or complex
//   a headerless file of "row col re" or "row col re im" lines, numbered from 1, holding both triangles
// Throws std::runtime_error, with the line number for a malformed file.
HpdInput load_hpd_input(const std::string& spec, ScalarChoice choice = ScalarChoice::Auto);
HpdInput parse_hpd_input(std::string_view text, const std::string& name_for_errors,
                         ScalarChoice choice = ScalarChoice::Auto);

// The matrix's name in results: "pegase_8" for data/pegase_8_complex.txt.
std::string hpd_display_name(const std::string& spec);

}  // namespace ssolve
