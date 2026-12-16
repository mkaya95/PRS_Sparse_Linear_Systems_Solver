#include <string>
#include <vector>

#include "ssolve/generators.hpp"
#include "ssolve/hpd_input.hpp"
#include "ssolve/verify.hpp"
#include "test_util.hpp"

using namespace ssolve;

namespace {

HpdInput parse(const std::string& text, ScalarChoice choice = ScalarChoice::Auto) {
  return parse_hpd_input(text, "test.txt", choice);
}

}  // namespace

TEST(headerless_complex_file_gives_the_lower_triangle) {
  const HpdInput a = parse("1 1 2 0\n2 1 1 -1\n1 2 1 1\n2 2 3 0\n");
  CHECK(a.is_complex);
  CHECK_EQ(a.n(), 2);
  CHECK_EQ(a.nnz_full(), 4);
  CHECK_EQ(a.complex.nnz(), 3);
  CHECK(a.complex.val[0] == Complex(2, 0));
  CHECK_EQ(a.complex.row[1], 1);
  CHECK(a.complex.val[1] == Complex(1, -1));
  CHECK(a.complex.val[2] == Complex(3, 0));
}

TEST(windows_line_ends_blank_lines_and_unsorted_entries_are_accepted) {
  const HpdInput a = parse("2 2 3 0\r\n\r\n1 2 1 1\r\n  2 1 1 -1 \r\n1 1 2 0\r\n\r\n");
  CHECK(a.is_complex);
  CHECK_EQ(a.complex.nnz(), 3);
  CHECK(a.complex.val[1] == Complex(1, -1));
}

TEST(zero_imaginary_parts_give_a_real_matrix_unless_complex_is_asked_for) {
  const std::string text = "1 1 2 0\n2 1 -1 0\n1 2 -1 0\n2 2 3 0\n";
  const HpdInput real = parse(text);
  CHECK(!real.is_complex);
  CHECK_EQ(real.real.val[1], -1.0);
  const HpdInput complex = parse(text, ScalarChoice::Complex);
  CHECK(complex.is_complex);
  CHECK(complex.complex.val[1] == Complex(-1, 0));
}

TEST(three_columns_are_a_real_matrix) {
  const HpdInput a = parse("1 1 2\n2 1 -1\n1 2 -1\n2 2 3\n");
  CHECK(!a.is_complex);
  CHECK_EQ(a.real.nnz(), 3);
}

TEST(a_first_line_with_the_sizes_is_not_an_entry) {
  const HpdInput real = parse("2 2 4\n1 1 2\n2 1 -1\n1 2 -1\n2 2 3\n");
  CHECK_EQ(real.real.nnz(), 3);
  CHECK_EQ(real.real.val[2], 3.0);
  const HpdInput complex = parse("2 2 4\n1 1 2 0\n2 1 1 -1\n1 2 1 1\n2 2 3 0\n");
  CHECK(complex.is_complex);
  CHECK(complex.complex.val[2] == Complex(3, 0));
  // The same shape of line inside the file, or one that counts something else, is an entry.
  CHECK_EQ(parse("1 1 2\n2 2 4\n2 1 -1\n1 2 -1\n").real.val[2], 4.0);
  CHECK_EQ(parse("2 2 5\n1 1 2\n2 1 -1\n1 2 -1\n").real.val[2], 5.0);
  CHECK_THROWS_WITH(parse("1 1 2\n2 1 -1\n1 2 -1 0\n2 2 3\n"), "unexpected text after the entry");
}

TEST(duplicates_are_summed) {
  const HpdInput a = parse("1 1 2 0\n1 1 2 0\n");
  CHECK_EQ(a.real.nnz(), 1);
  CHECK_EQ(a.real.val[0], 4.0);
}

TEST(a_missing_triangle_is_named) {
  CHECK_THROWS_WITH(parse("1 1 2 0\n2 1 1 -1\n2 2 3 0\n"), "A(2, 1) is present but A(1, 2) is not");
  CHECK_THROWS_WITH(parse("1 1 2 0\n1 2 1 1\n2 2 3 0\n"), "A(1, 2) is present but A(2, 1) is not");
  // Column 2's first mirror image is missing and a later one is there.
  CHECK_THROWS_WITH(parse("1 1 9 0\n2 2 9 0\n3 3 9 0\n1 2 1 0\n1 3 1 0\n3 1 1 0\n"),
                    "A(1, 2) is present but A(2, 1) is not");
}

TEST(values_that_are_not_conjugates_are_rejected) {
  CHECK_THROWS_WITH(parse("1 1 2 0\n2 1 1 1\n1 2 1 1\n2 2 3 0\n"), "not symmetric (Hermitian)");
}

TEST(the_diagonal_must_be_present_real_and_positive) {
  CHECK_THROWS_WITH(parse("1 1 2 0\n2 1 1 1\n1 2 1 -1\n"), "A(2, 2) is missing");
  CHECK_THROWS_WITH(parse("1 1 2 1\n"), "not real and positive");
  CHECK_THROWS_WITH(parse("1 1 -2 0\n"), "not real and positive");
  CHECK_THROWS_WITH(parse("1 1 0 0\n"), "not real and positive");
}

TEST(malformed_lines_are_reported_with_their_number) {
  CHECK_THROWS_WITH(parse("1 1 2 0\n0 1 1 0\n"), "test.txt:2: row index 0 is out of range");
  CHECK_THROWS_WITH(parse("1 1 2 0\n1 2 x 0\n"), "test.txt:2: expected a numeric value");
  CHECK_THROWS_WITH(parse("1 1 2 0\n1 2 3\n"), "test.txt:2: expected a numeric value");
  CHECK_THROWS_WITH(parse("1 1 2 0 7\n"), "test.txt:1: expected a %%MatrixMarket banner");
  CHECK_THROWS_WITH(parse(""), "empty");
  CHECK_THROWS_WITH(parse("\n\n"), "no entries");
}

TEST(matrix_market_complex_hermitian_is_mirrored) {
  const HpdInput a = parse(
      "%%MatrixMarket matrix coordinate complex hermitian\n% comment\n2 2 3\n1 1 2 0\n2 1 1 -1\n2 2 3 0\n");
  CHECK(a.is_complex);
  CHECK_EQ(a.nnz_full(), 4);
  CHECK(a.complex.val[1] == Complex(1, -1));
  CHECK_THROWS_WITH(
      parse("%%MatrixMarket matrix coordinate complex symmetric\n2 2 3\n1 1 2 0\n2 1 1 -1\n2 2 3 0\n"),
      "not symmetric (Hermitian)");
  CHECK_THROWS_WITH(parse("%%MatrixMarket matrix coordinate complex hermitian\n2 2 4\n1 1 2 0\n"),
                    "expected 4 entries, found 1");
}

TEST(matrix_market_real_files_and_generated_specs_still_load) {
  const HpdInput a = parse("%%MatrixMarket matrix coordinate real symmetric\n2 2 3\n1 1 2\n2 1 -1\n2 2 3\n");
  CHECK(!a.is_complex);
  CHECK_EQ(a.real.val[1], -1.0);
  const HpdInput grid = load_hpd_input("poisson2d:7");
  CHECK_EQ(grid.n(), 49);
  CHECK_EQ(grid.nnz_full(), stencil_nnz(Stencil::Poisson2D, 7));
  CHECK_THROWS_WITH(load_hpd_input("no-such-file.txt"), "cannot open matrix file");
}

TEST(multiply_uses_both_triangles) {
  const HpdInput a = parse("1 1 2 0\n2 1 1 -1\n1 2 1 1\n2 2 3 0\n");
  const std::vector<Complex> x = {{1, 2}, {-1, 1}};
  std::vector<Complex> y(2);
  multiply(a.complex, x.data(), y.data());
  CHECK(y[0] == Complex(2, 0) * x[0] + Complex(1, 1) * x[1]);
  CHECK(y[1] == Complex(1, -1) * x[0] + Complex(3, 0) * x[1]);
  CHECK_EQ(relative_residual(a.complex, y.data(), x.data()), 0.0);

  const CsrMatrix grid = make_stencil(Stencil::Poisson3D, 5);
  const LowerCsc<double> lower = lower_from_csr(grid);
  const std::vector<double> v = known_solution<double>(lower.n);
  std::vector<double> expected(v.size()), found(v.size());
  spmv_reference(grid, v.data(), expected.data());
  multiply(lower, v.data(), found.data());
  for (std::size_t i = 0; i < v.size(); ++i) CHECK_NEAR(found[i], expected[i], 1e-13);
}

TEST(display_names_drop_the_suffixes) {
  CHECK_EQ(hpd_display_name("/data/pegase_8_complex.txt"), std::string("pegase_8"));
  CHECK_EQ(hpd_display_name("C:\\data\\hood.mtx"), std::string("hood"));
  CHECK_EQ(hpd_display_name("poisson2d:30"), std::string("poisson2d:30"));
}

TEST_MAIN()
