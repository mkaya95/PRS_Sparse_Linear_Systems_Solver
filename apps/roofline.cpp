// How close each CG kernel runs to what the memory can deliver, on the OpenMP backends.
//
// Usage: roofline --matrix SPEC [--threads 1] [--repeat 30]
//
// For each kernel of a Jacobi-scaled CG iteration (cg_jacobi, cg_sell_jacobi) it prints the bytes the
// kernel must move between memory and the processor, its time, and the rate. Bytes count each array read
// once and each array written once, plus one more read of every line that is written without being read
// first: the processor fetches a line before it writes into it (write-allocate). The references are
// simple streams over arrays of the same size and placement, timed the same way:
//
//   read          Σ x[i]                         the read roof
//   copy          y[i] = x[i]                    read plus write, with the write-allocate read
//   copy-stream   y[i] = x[i], streaming stores  read plus write, without it
//
// A kernel near the read roof cannot go faster without moving fewer bytes. A gap to copy-stream means
// the write-allocate reads are worth removing.
//
// The byte counts follow what the OpenMP backends do (omp_backend.cpp): the CSR product writes q with
// streaming stores on more than one thread, so without the write-allocate read, and stores its columns as
// 16-bit offsets when they fit. The vector kernels repeat on the same vectors here, which then partly stay
// in cache, so their rates can exceed the memory's; inside CG an iteration takes somewhat longer.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#if defined(__AVX__)
#include <immintrin.h>
#endif

#include "cli.hpp"
#include "ssolve/aligned_array.hpp"
#include "ssolve/backend.hpp"
#include "ssolve/jacobi_scaled.hpp"
#include "ssolve/matrix_spec.hpp"
#include "ssolve/omp_backend.hpp"
#include "ssolve/threads.hpp"
#include "ssolve/timer.hpp"

using namespace ssolve;

namespace {

double median_seconds(int repeats, const std::function<void()>& body) {
  body();  // warm-up
  std::vector<double> times;
  for (int k = 0; k < repeats; ++k) {
    const double start = wall_seconds();
    body();
    times.push_back(wall_seconds() - start);
  }
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

void report(const char* name, double bytes, double seconds) {
  std::printf("%-30s %9.1f MB %9.3f ms %8.1f GB/s\n", name, bytes / 1e6, seconds * 1e3, bytes / seconds / 1e9);
}

AlignedArray<double> filled(std::size_t n, double value) {
  AlignedArray<double> v(n);
#pragma omp parallel for schedule(static)
  for (std::size_t i = 0; i < n; ++i) v[i] = value + 1e-9 * static_cast<double>(i % 1000);
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const ssolve_cli::Args args(argc, argv, {"matrix", "threads", "repeat"});
    set_threads(args.get_count("threads", 1, 1));
    const int repeats = args.get_count("repeat", 30, 1);
    const CsrMatrix a = load_matrix_spec(args.required("matrix"));
    const JacobiScaling scaling = jacobi_scaling(a);
    const std::size_t n = static_cast<std::size_t>(a.n_rows);
    const double vec = 8.0 * static_cast<double>(n);  // one vector, bytes
    const double nnz = static_cast<double>(scaling.off_diagonal.nnz());

    std::printf("matrix n = %zu, off-diagonal nnz = %.0f, threads %d, one vector = %.1f MB\n\n", n, nnz,
                max_threads(), vec / 1e6);
    AlignedArray<double> p = filled(n, 1.0), q = filled(n, 0.5), x = filled(n, 0.25), r = filled(n, 2.0),
                         d = filled(n, 1.5);

    // References over arrays as big as the matrix values, so the same caches see the same sizes.
    const std::size_t big = static_cast<std::size_t>(nnz);
    AlignedArray<double> s1 = filled(big, 1.0), s2 = filled(big, 2.0);
    double sink = 0.0;
    const double read_s = median_seconds(repeats, [&] {
      double sum = 0.0;
#pragma omp parallel for simd schedule(static) reduction(+ : sum)
      for (std::size_t i = 0; i < big; ++i) sum += s1[i];
      sink += sum;
    });
    const double copy_s = median_seconds(repeats, [&] {
#pragma omp parallel for simd schedule(static)
      for (std::size_t i = 0; i < big; ++i) s2[i] = s1[i];
    });
#if defined(__AVX__)
    const double stream_s = median_seconds(repeats, [&] {
      double* const out = s2.data();
      const double* const in = s1.data();
#pragma omp parallel for schedule(static)
      for (std::size_t i = 0; i < big; i += 4) _mm256_stream_pd(out + i, _mm256_load_pd(in + i));
      _mm_sfence();
    });
#endif
    const double big_bytes = 8.0 * static_cast<double>(big);
    std::printf("%-30s %9s    %9s    %8s\n", "references", "moved", "time", "rate");
    report("read", big_bytes, read_s);
    report("copy (with write-allocate)", 3 * big_bytes, copy_s);
#if defined(__AVX__)
    report("copy-stream (no allocate)", 2 * big_bytes, stream_s);
#endif

    for (const bool sell : {false, true}) {
      const std::unique_ptr<Backend> backend = sell ? make_omp_sell_backend_unit_diagonal(scaling.off_diagonal)
                                                    : make_omp_backend_unit_diagonal(clone(scaling.off_diagonal));
      // Matrix bytes: CSR stores values, 32-bit columns and 32-bit row pointers; SELL its padded values and
      // columns, chunk starts and widths, and the row of each slot.
      double matrix_bytes = 0.0;
      bool streamed = false;
      if (sell) {
        const SellMatrix s = sell_from_csr(scaling.off_diagonal);
        matrix_bytes = 12.0 * static_cast<double>(s.stored()) + 12.0 * static_cast<double>(s.chunk_width.size()) +
                       4.0 * static_cast<double>(s.row_of.size());
      } else {
        bool short_columns = true;
        const CsrMatrix& off = scaling.off_diagonal;
        for (Index i = 0; i < off.n_rows && short_columns; ++i) {
          for (std::int64_t k = off.row_ptr[i]; k < off.row_ptr[i + 1]; ++k) {
            if (std::abs(static_cast<std::int64_t>(off.col[k]) - i) > 32767) short_columns = false;
          }
        }
        matrix_bytes = (short_columns ? 10.0 : 12.0) * nnz + 4.0 * static_cast<double>(n + 1);
        streamed = max_threads() > 1;
      }
      std::printf("\n%s kernels of one iteration%37s\n", sell ? "SELL-8-256" : "CSR", "");
      // spmv_dot: the matrix, p gathered (each element once, if neighbours stay in cache), q written.
      const double spmv_s = median_seconds(repeats, [&] { sink += backend->spmv_dot(p.data(), q.data()); });
      const double spmv_bytes = matrix_bytes + vec + (streamed ? 1 : 2) * vec;
      report("spmv_dot  q = A p, p·q", spmv_bytes, spmv_s);
      // jacobi_update: reads p, q, x, r, d; writes x and r, which it has read, so no allocate reads.
      const double update_s =
          median_seconds(repeats, [&] { sink += backend->jacobi_update(1e-12, p.data(), q.data(), x.data(), r.data(), d.data()).rr; });
      const double update_bytes = 5 * vec + 2 * vec;
      report("jacobi_update  x, r, sums", update_bytes, update_s);
      // xpby: reads r and p, writes p.
      const double xpby_s = median_seconds(repeats, [&] { backend->xpby(r.data(), 1.0, p.data()); });
      const double xpby_bytes = 2 * vec + vec;
      report("xpby  p = r + beta p", xpby_bytes, xpby_s);
      const double total_bytes = spmv_bytes + update_bytes + xpby_bytes;
      const double total_s = spmv_s + update_s + xpby_s;
      report("iteration (sum of the three)", total_bytes, total_s);
      std::printf("%-30s %9s    %9.3f ms   (at the read rate)\n", "  time if all moved at read", "",
                  total_bytes / (big_bytes / read_s) * 1e3);
    }
    if (sink == 42.0) std::printf(" ");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "roofline: %s\n", e.what());
    return 1;
  }
}
