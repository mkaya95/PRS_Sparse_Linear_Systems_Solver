#include "ssolve/hpd_input.hpp"

#include <limits>
#include <stdexcept>
#include <vector>

#include "ssolve/matrix_spec.hpp"
#include "ssolve/mtx_reader.hpp"
#include "text_scan.hpp"

namespace ssolve {

namespace {

using text::LineReader;
using text::Tokens;

LowerCsc<Complex> to_complex(const LowerCsc<double>& a) {
  LowerCsc<Complex> out;
  out.n = a.n;
  out.col_ptr = AlignedArray<std::int64_t>(a.col_ptr.size());
  out.row = AlignedArray<Index>(a.row.size());
  out.val = AlignedArray<Complex>(a.val.size());
  for (std::size_t i = 0; i < a.col_ptr.size(); ++i) out.col_ptr[i] = a.col_ptr[i];
  for (std::size_t k = 0; k < a.row.size(); ++k) {
    out.row[k] = a.row[k];
    out.val[k] = a.val[k];
  }
  return out;
}

HpdInput from_real(LowerCsc<double> a, ScalarChoice choice) {
  HpdInput input;
  input.is_complex = choice == ScalarChoice::Complex;
  if (input.is_complex) {
    input.complex = to_complex(a);
  } else {
    input.real = std::move(a);
  }
  return input;
}

HpdInput from_complex(const Triplets<Complex>& a, ScalarChoice choice) {
  bool has_imaginary = false;
  for (const Complex& v : a.val) has_imaginary = has_imaginary || v.imag() != 0.0;
  if (!has_imaginary && choice == ScalarChoice::Auto) {
    Triplets<double> real;
    real.n = a.n;
    real.row = a.row;
    real.col = a.col;
    real.val.reserve(a.val.size());
    for (const Complex& v : a.val) real.val.push_back(v.real());
    return from_real(lower_from_triplets(real), choice);
  }
  HpdInput input;
  input.is_complex = true;
  input.complex = lower_from_triplets(a);
  return input;
}

std::int64_t read_index(Tokens& tokens, const LineReader& lines, const char* what) {
  std::string_view word;
  std::int64_t value = 0;
  if (!tokens.next(word) || !text::parse_integer(word, value)) {
    lines.fail(std::string("expected an integer ") + what + " index");
  }
  if (value < 1 || value > std::numeric_limits<Index>::max()) {
    lines.fail(std::string(what) + " index " + std::to_string(value) + " is out of range; numbering starts at 1");
  }
  return value;
}

double read_value(Tokens& tokens, const LineReader& lines) {
  std::string_view word;
  double value = 0.0;
  if (!tokens.next(word) || !text::parse_real(word, value)) lines.fail("expected a numeric value");
  return value;
}

// "row col re" or "row col re im" on every line. The first line decides which. Some files start with a line of sizes,
// "rows columns entries". Read as an entry it would silently change the matrix, so it is recognised: either the lines
// after it are longer, or it names the last row and column and exactly as many entries as follow.
HpdInput parse_headerless(std::string_view content, const std::string& name, ScalarChoice choice) {
  LineReader lines(content, name);
  Triplets<Complex> a;
  a.row.reserve(content.size() / 16);
  a.col.reserve(content.size() / 16);
  a.val.reserve(content.size() / 16);
  const auto count_words = [](std::string_view text) {
    Tokens counting(text);
    std::string_view word;
    int words = 0;
    while (counting.next(word)) ++words;
    return words;
  };
  const auto drop_sizes = [&a] {
    a.row.erase(a.row.begin());
    a.col.erase(a.col.begin());
    a.val.erase(a.val.begin());
  };
  int columns = 0;
  bool sizes_dropped = false;
  std::string_view line;
  while (lines.next_data(line)) {
    if (columns == 0) {
      columns = count_words(line);
      if (columns != 3 && columns != 4) {
        lines.fail("expected a %%MatrixMarket banner or lines of 'row col re [im]'");
      }
    } else if (columns == 3 && a.val.size() == 1 && !sizes_dropped && count_words(line) == 4) {
      columns = 4;
      drop_sizes();
      sizes_dropped = true;
    }
    Tokens tokens(line);
    const std::int64_t row = read_index(tokens, lines, "row");
    const std::int64_t col = read_index(tokens, lines, "column");
    const double re = read_value(tokens, lines);
    const double im = columns == 4 ? read_value(tokens, lines) : 0.0;
    std::string_view rest;
    if (tokens.next(rest)) lines.fail("unexpected text after the entry");
    a.add(static_cast<Index>(row - 1), static_cast<Index>(col - 1), {re, im});
    a.n = std::max(a.n, static_cast<Index>(std::max(row, col)));
  }
  if (columns == 0) throw std::runtime_error(name + ": the file has no entries");
  if (!sizes_dropped && columns == 3 && a.val.size() > 1 && a.row[0] == a.n - 1 && a.col[0] == a.n - 1 &&
      a.val[0].real() == static_cast<double>(a.val.size() - 1)) {
    drop_sizes();
  }
  return from_complex(a, choice);
}

// %%MatrixMarket matrix coordinate complex general|hermitian|symmetric
HpdInput parse_complex_market(std::string_view content, const std::string& name, const std::string& structure,
                              ScalarChoice choice) {
  if (structure != "general" && structure != "hermitian" && structure != "symmetric") {
    throw std::runtime_error(name + ":1: unsupported structure '" + structure + "' for a complex matrix");
  }
  LineReader lines(content, name);
  std::string_view line;
  lines.next(line);
  if (!lines.next_data(line)) lines.fail("missing size line");
  Tokens sizes(line);
  const std::int64_t rows = read_index(sizes, lines, "row");
  const std::int64_t cols = read_index(sizes, lines, "column");
  std::string_view word;
  std::int64_t declared = 0;
  if (!sizes.next(word) || !text::parse_integer(word, declared) || declared < 0) lines.fail("malformed size line");
  if (rows != cols) lines.fail("the matrix is not square");

  Triplets<Complex> a;
  a.n = static_cast<Index>(rows);
  std::int64_t found = 0;
  while (lines.next_data(line)) {
    Tokens tokens(line);
    const std::int64_t row = read_index(tokens, lines, "row");
    const std::int64_t col = read_index(tokens, lines, "column");
    if (row > rows || col > rows) lines.fail("the entry is outside the matrix");
    const double re = read_value(tokens, lines);
    const double im = read_value(tokens, lines);
    if (tokens.next(word)) lines.fail("unexpected text after the entry");
    a.add(static_cast<Index>(row - 1), static_cast<Index>(col - 1), {re, im});
    if (structure != "general" && row != col) {
      a.add(static_cast<Index>(col - 1), static_cast<Index>(row - 1), {re, structure == "hermitian" ? -im : im});
    }
    ++found;
  }
  if (found != declared) {
    lines.fail("expected " + std::to_string(declared) + " entries, found " + std::to_string(found));
  }
  return from_complex(a, choice);
}

}  // namespace

HpdInput parse_hpd_input(std::string_view content, const std::string& name, ScalarChoice choice) {
  LineReader lines(content, name);
  std::string_view line, word;
  if (!lines.next(line)) throw std::runtime_error(name + ": the file is empty");
  Tokens tokens(line);
  if (!tokens.next(word) || text::lowercase(word) != "%%matrixmarket") {
    return parse_headerless(content, name, choice);
  }
  std::string_view object, format, field, structure;
  if (tokens.next(object) && tokens.next(format) && tokens.next(field) && tokens.next(structure) &&
      text::lowercase(object) == "matrix" && text::lowercase(format) == "coordinate" &&
      text::lowercase(field) == "complex") {
    return parse_complex_market(content, name, text::lowercase(structure), choice);
  }
  return from_real(lower_from_csr(parse_matrix_market(content, name)), choice);
}

HpdInput load_hpd_input(const std::string& spec, ScalarChoice choice) {
  if (is_generated_spec(spec)) return from_real(lower_from_csr(load_matrix_spec(spec)), choice);
  return parse_hpd_input(text::read_file(spec), spec, choice);
}

std::string hpd_display_name(const std::string& spec) {
  std::string name = matrix_display_name(spec);
  for (const std::string suffix : {".txt", "_complex"}) {
    if (name.size() > suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
      name.resize(name.size() - suffix.size());
    }
  }
  return name;
}

}  // namespace ssolve
