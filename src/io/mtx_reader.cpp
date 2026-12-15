#include "ssolve/mtx_reader.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

#include "text_scan.hpp"

namespace ssolve {

namespace {

using text::LineReader;
using text::lowercase;
using text::parse_integer;
using text::parse_real;
using text::Tokens;

enum class Field { Real, Pattern };
enum class Structure { General, Symmetric, SkewSymmetric };

void parse_banner(LineReader& lines, Field& field, Structure& structure) {
  std::string_view line;
  if (!lines.next(line)) lines.fail("missing %%MatrixMarket banner");
  Tokens tokens(line);
  std::string_view word;
  if (!tokens.next(word) || lowercase(word) != "%%matrixmarket") lines.fail("missing %%MatrixMarket banner");

  std::string_view object_word, format_word, field_word, structure_word;
  if (!tokens.next(object_word) || !tokens.next(format_word) || !tokens.next(field_word) ||
      !tokens.next(structure_word)) {
    lines.fail("incomplete %%MatrixMarket banner");
  }
  if (lowercase(object_word) != "matrix") lines.fail("only matrix objects are supported");
  if (lowercase(format_word) != "coordinate") lines.fail("only coordinate format is supported");

  const std::string field_name = lowercase(field_word);
  if (field_name == "real" || field_name == "double" || field_name == "integer") {
    field = Field::Real;
  } else if (field_name == "pattern") {
    field = Field::Pattern;
  } else {
    lines.fail("unsupported field '" + field_name + "': complex matrices are not supported");
  }

  const std::string structure_name = lowercase(structure_word);
  if (structure_name == "general") {
    structure = Structure::General;
  } else if (structure_name == "symmetric") {
    structure = Structure::Symmetric;
  } else if (structure_name == "skew-symmetric") {
    structure = Structure::SkewSymmetric;
  } else {
    lines.fail("unsupported structure '" + structure_name + "'");
  }
}

void read_entry(LineReader& lines, std::string_view line, Field field, const Coo& shape, std::int64_t& row,
                std::int64_t& col, double& value) {
  Tokens tokens(line);
  std::string_view word;
  if (!tokens.next(word) || !parse_integer(word, row)) lines.fail("expected an integer row index");
  if (!tokens.next(word) || !parse_integer(word, col)) lines.fail("expected an integer column index");
  if (row < 1 || row > shape.n_rows) {
    lines.fail("row " + std::to_string(row) + " is out of range 1.." + std::to_string(shape.n_rows));
  }
  if (col < 1 || col > shape.n_cols) {
    lines.fail("column " + std::to_string(col) + " is out of range 1.." + std::to_string(shape.n_cols));
  }
  value = 1.0;
  if (field == Field::Real) {
    if (!tokens.next(word) || !parse_real(word, value)) lines.fail("expected a numeric value");
  }
  if (tokens.next(word)) lines.fail("unexpected text after the entry");
}

}  // namespace

CsrMatrix parse_matrix_market(std::string_view text, const std::string& name_for_errors) {
  LineReader lines(text, name_for_errors);
  Field field = Field::Real;
  Structure structure = Structure::General;
  parse_banner(lines, field, structure);

  std::string_view line;
  if (!lines.next_data(line)) lines.fail("missing size line");
  std::int64_t rows = 0, cols = 0, declared = 0;
  {
    Tokens tokens(line);
    std::string_view word;
    if (!tokens.next(word) || !parse_integer(word, rows) || !tokens.next(word) || !parse_integer(word, cols) ||
        !tokens.next(word) || !parse_integer(word, declared)) {
      lines.fail("malformed size line");
    }
  }
  if (rows < 0 || cols < 0 || declared < 0) lines.fail("negative value on the size line");
  const std::int64_t index_limit = std::numeric_limits<Index>::max();
  if (rows > index_limit || cols > index_limit) lines.fail("matrix is too large for 32-bit indices");
  if (structure != Structure::General && rows != cols) lines.fail("symmetric matrix must be square");

  Coo coo;
  coo.n_rows = static_cast<Index>(rows);
  coo.n_cols = static_cast<Index>(cols);
  // A bogus header must not cause a huge allocation: an entry takes at least 4 bytes of text.
  const std::size_t room = std::min<std::size_t>(static_cast<std::size_t>(declared), text.size() / 4 + 1);
  const std::size_t reserve = structure == Structure::General ? room : 2 * room;
  coo.row.reserve(reserve);
  coo.col.reserve(reserve);
  coo.val.reserve(reserve);

  std::int64_t found = 0;
  while (lines.next_data(line)) {
    if (found == declared) {
      lines.fail("too many entries: expected " + std::to_string(declared));
    }
    std::int64_t row = 0, col = 0;
    double value = 0.0;
    read_entry(lines, line, field, coo, row, col, value);
    coo.add(static_cast<Index>(row - 1), static_cast<Index>(col - 1), value);
    if (structure != Structure::General && row != col) {
      coo.add(static_cast<Index>(col - 1), static_cast<Index>(row - 1),
              structure == Structure::SkewSymmetric ? -value : value);
    }
    ++found;
  }
  if (found != declared) {
    lines.fail("too few entries: expected " + std::to_string(declared) + ", found " + std::to_string(found));
  }
  return csr_from_coo(coo);
}

CsrMatrix read_matrix_market(const std::string& path) {
  return parse_matrix_market(text::read_file(path), path);
}

}  // namespace ssolve
