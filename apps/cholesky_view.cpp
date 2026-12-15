// Shows what the Cholesky solver does with a matrix, as JSON for the browser page (ui/):
//   - the non-zeros of A, of P A Pᵀ and of L, counted in grid x grid blocks. L is drawn as it is stored, in
//     dense blocks that also hold a few zeros; nnz_l below does not count those
//   - the size of L and the arithmetic without an ordering and with each of ours
//   - the tree of the tasks, and a recording of which thread did which one when
//   - for poisson2d:N, where on the mesh each ordering puts its separators
//
// Usage: cholesky_view --matrix SPEC --out FILE [--threads 4] [--repeat 5] [--grid 160] [--trace 1]
//
// SPEC is as for bench_direct. The recording is the fastest of --repeat factorizations. --trace 0 leaves it out,
// for a matrix whose factor does not fit in memory. The file appears whole, also if the program is stopped.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "amd_order.hpp"
#include "cli.hpp"
#include "graph.hpp"
#include "multifrontal.hpp"
#include "nested_dissection.hpp"
#include "ssolve/cholesky.hpp"
#include "ssolve/compare.hpp"
#include "ssolve/hpd_input.hpp"
#include "ssolve/manifest.hpp"
#include "ssolve/threads.hpp"
#include "symbolic.hpp"
#include "trace.hpp"

using namespace ssolve;
using namespace ssolve::cholesky;

namespace {

struct Options {
  std::string spec, out;
  int threads, repeats, grid;
  bool trace;
};

std::string number(double value) { return json_number(value, 6); }
std::string number(std::int64_t value) { return std::to_string(value); }

template <class Values, class Text>
std::string json_list(const Values& values, const Text& text) {
  std::string out = "[";
  for (const auto& value : values) {
    if (out.size() > 1) out += ',';
    out += text(value);
  }
  return out + "]";
}

// The lower triangle of an n x n pattern, counted in blocks.
class Picture {
 public:
  Picture(Index n, int grid) : n_(n), grid_(std::min<std::int64_t>(n, grid)), cells_(grid_ * (grid_ + 1) / 2) {}

  std::int64_t grid() const { return grid_; }
  std::int64_t block(std::int64_t index) const { return index * grid_ / n_; }
  // The first index past the block.
  std::int64_t end(std::int64_t block) const { return ((block + 1) * n_ + grid_ - 1) / grid_; }
  void add(std::int64_t row_block, std::int64_t col_block, std::int64_t entries) {
    cells_[row_block * (row_block + 1) / 2 + col_block] += entries;
  }

  // One character per block, row by row: 0 if empty, else 1 to 9 on a logarithmic scale from a single entry
  // to a full block.
  std::string text() const {
    const double side = static_cast<double>(n_) / static_cast<double>(grid_);
    const double full = std::log(std::max(side * side, 2.0));
    std::string out;
    for (std::int64_t r = 0, k = 0; r < grid_; ++r) {
      for (std::int64_t c = 0; c <= r; ++c, ++k) {
        // A block on the diagonal has only its lower half in the triangle.
        const double entries = static_cast<double>(cells_[k]) * (r == c ? 2.0 : 1.0);
        const int level = entries == 0.0 ? 0 : side <= 1.0 ? 9 : 1 + static_cast<int>(8.0 * std::log(entries) / full);
        out += static_cast<char>('0' + std::min(level, 9));
      }
    }
    return out;
  }

 private:
  std::int64_t n_, grid_;
  std::vector<std::int64_t> cells_;
};

template <class Scalar>
std::string picture_of(const LowerCsc<Scalar>& a, const std::vector<Index>& new_index, int grid) {
  Picture picture(a.n, grid);
  for (Index j = 0; j < a.n; ++j) {
    for (std::int64_t p = a.col_ptr[j]; p < a.col_ptr[j + 1]; ++p) {
      const Index row = new_index[a.row[p]], col = new_index[j];
      picture.add(picture.block(std::max(row, col)), picture.block(std::min(row, col)), 1);
    }
  }
  return picture.text();
}

std::string picture_of(const Supernodes& nodes, int grid) {
  Picture picture(nodes.start.back(), grid);
  for (Index s = 0; s < nodes.size(); ++s) {
    const std::int64_t first = nodes.start[s], last = nodes.start[s + 1];
    for (std::int64_t j = first; j < last; ++j) {  // the triangle of its own columns
      for (std::int64_t i = j; i < last;) {
        const std::int64_t until = std::min(last, picture.end(picture.block(i)));
        picture.add(picture.block(i), picture.block(j), until - i);
        i = until;
      }
    }
    for (std::int64_t j = first; j < last;) {  // the rows below them
      const std::int64_t until = std::min(last, picture.end(picture.block(j)));
      for (std::int64_t k = nodes.row_ptr[s]; k < nodes.row_ptr[s + 1]; ++k) {
        picture.add(picture.block(nodes.rows[k]), picture.block(j), until - j);
      }
      j = until;
    }
  }
  return picture.text();
}

// For every row of A the binary logarithm of the number of columns in the subtree of its supernode, as a
// character from '0'. On a mesh the large ones draw the separators.
std::string separators_of(const Supernodes& nodes, const std::vector<Index>& order) {
  std::string out(order.size(), '0');
  std::vector<Index> columns(static_cast<std::size_t>(nodes.size()));
  for (Index s = 0; s < nodes.size(); ++s) {
    columns[s] += nodes.columns(s);
    if (nodes.parent[s] >= 0) columns[nodes.parent[s]] += columns[s];
    for (Index j = nodes.start[s]; j < nodes.start[s + 1]; ++j) {
      out[order[j]] = static_cast<char>('0' + static_cast<int>(std::log2(columns[s])));
    }
  }
  return out;
}

// What the threads take one by one: a small subtree, or a single supernode above those.
struct Units {
  std::vector<Index> of;    // the unit of every supernode
  std::vector<Index> root;  // the supernode, or the root of the subtree, of every unit
};

Units units_of(const Supernodes& nodes, const TreeTasks& tasks) {
  Units units;
  units.of.resize(static_cast<std::size_t>(nodes.size()));
  for (Index s = nodes.size() - 1; s >= 0; --s) {
    const Index up = nodes.parent[s];
    if (tasks.in_subtree(s) && up >= 0 && tasks.in_subtree(up)) {
      units.of[s] = units.of[up];
    } else {
      units.of[s] = static_cast<Index>(units.root.size());
      units.root.push_back(s);
    }
  }
  return units;
}

// [first column of the subtree, first own column, end, parent unit or -1, multiply-adds] of every unit.
std::string units_json(const Supernodes& nodes, const TreeTasks& tasks, const Units& units) {
  return json_list(units.root, [&](Index s) {
    const Index first = nodes.start[tasks.first(s)], up = nodes.parent[s];
    double work = 0.0;
    for (Index k = tasks.in_subtree(s) ? tasks.first(s) : s; k <= s; ++k) work += supernode_work(nodes, k);
    return "[" + number(std::int64_t{first}) + "," +
           number(std::int64_t{tasks.in_subtree(s) ? first : nodes.start[s]}) + "," +
           number(std::int64_t{nodes.start[s + 1]}) + "," + number(std::int64_t{up < 0 ? -1 : units.of[up]}) + "," +
           number(work) + "]";
  });
}

// The recording, with the thousands of short tasks joined into what can be seen: work of one kind on one unit
// without a visible pause. `busy` is the time each thread worked, before that.
std::string trace_json(const Trace& trace, const Units& units, double seconds, int threads) {
  struct Span {
    int thread;
    Index unit;
    TaskKind kind;
    double start, end;
  };
  std::vector<Span> spans;
  std::vector<double> busy;
  for (int t = 0; t < threads; ++t) {
    std::vector<TraceEvent> events = trace.events()[t];
    std::sort(events.begin(), events.end(), [](const auto& a, const auto& b) { return a.start < b.start; });
    busy.push_back(0.0);
    const std::size_t own = spans.size();
    for (const TraceEvent& event : events) {
      busy.back() += event.end - event.start;
      const Index unit = units.of[event.node];
      if (spans.size() > own) {
        Span& last = spans.back();
        if (last.unit == unit && last.kind == event.kind && event.start - last.end < seconds / 1000) {
          last.end = event.end;
          continue;
        }
        if (last.end - last.start < seconds / 4000) spans.pop_back();
      }
      spans.push_back({t, unit, event.kind, event.start, event.end});
    }
  }
  return "{\"cpu\":" + json_string(collect_manifest().cpu_model) + ",\"threads\":" + std::to_string(threads) +
         ",\"seconds\":" + number(seconds) + ",\"busy\":" + json_list(busy, [](double b) { return number(b); }) +
         ",\"spans\":" + json_list(spans, [&](const Span& span) {
           return "[" + std::to_string(span.thread) + "," + std::to_string(span.unit) + "," +
                  std::to_string(static_cast<int>(span.kind)) + "," + number(span.start) + "," +
                  number(span.end - span.start) + "]";
         }) + "}";
}

template <class Scalar>
std::string view(const LowerCsc<Scalar>& a, const Options& options) {
  const bool is_complex = sizeof(Scalar) == sizeof(Complex);
  Cholesky<Scalar> solver;
  solver.analyze(a, {FactorKind::Auto, options.threads > 1});
  const CholeskyStats stats = solver.stats();

  const CompressedGraph compressed = compress(graph_of(a.n, a.col_ptr.data(), a.row.data()));
  std::vector<Index> natural(static_cast<std::size_t>(compressed.graph.size()));
  std::iota(natural.begin(), natural.end(), 0);
  const Elimination unordered = eliminate(compressed.graph, natural);
  const Elimination by_degree = eliminate(compressed.graph, amd_order(compressed.graph));
  const Elimination dissected =
      eliminate(compressed.graph, nested_dissection_order(compressed.graph, options.threads));
  const auto size_json = [&](const char* name, const Elimination& steps) {
    return std::string("{\"name\":\"") + name + "\",\"nnz_l\":" + number(static_cast<std::int64_t>(steps.entries)) +
           ",\"flops\":" + number(is_complex ? 4.0 * steps.squares : steps.squares) + "}";
  };

  const Elimination& used = stats.ordering == OrderingKind::NestedDissection ? dissected : by_degree;
  const RowElimination rows = by_rows(compressed, used);
  const std::vector<Index> new_index = inverse(rows.order);
  std::vector<Index> same(static_cast<std::size_t>(a.n));
  std::iota(same.begin(), same.end(), 0);
  const Supernodes nodes = find_supernodes(compressed.graph, used);
  const TreeTasks tasks(nodes, options.threads);
  const Units units = units_of(nodes, tasks);

  Index shortest = a.n, longest = 0;
  std::vector<Index> length(static_cast<std::size_t>(a.n));
  for (Index j = 0; j < a.n; ++j) {
    for (std::int64_t p = a.col_ptr[j]; p < a.col_ptr[j + 1]; ++p) {
      ++length[j];
      if (a.row[p] != j) ++length[a.row[p]];
    }
  }
  for (const Index entries : length) {
    shortest = std::min(shortest, entries);
    longest = std::max(longest, entries);
  }

  std::string json = "{\"matrix\":" + json_string(hpd_display_name(options.spec)) +
                     ",\"n\":" + std::to_string(a.n) + ",\"nnz\":" + number(a.nnz_full()) +
                     ",\"complex\":" + (is_complex ? "true" : "false") + ",\"row_nnz\":[" +
                     std::to_string(shortest) + "," + std::to_string(longest) + "]" +
                     ",\"vertices\":" + std::to_string(compressed.graph.size()) + ",\"kind\":\"" +
                     to_string(stats.kind) + "\",\"ordering\":\"" + to_string(stats.ordering) +
                     "\",\"supernodes\":" + std::to_string(nodes.size()) + ",\"factor_bytes\":" +
                     number(stats.factor_bytes) + ",\"orderings\":[" + size_json("natural", unordered) + "," +
                     size_json("minimum-degree", by_degree) + "," + size_json("nested-dissection", dissected) +
                     "],\"grid\":" + std::to_string(std::min<Index>(a.n, options.grid)) +
                     ",\"a\":\"" + picture_of(a, same, options.grid) + "\",\"ordered\":\"" +
                     picture_of(a, new_index, options.grid) + "\",\"factor\":\"" + picture_of(nodes, options.grid) +
                     "\",\"units\":" + units_json(nodes, tasks, units);

  const std::string mesh = "poisson2d:";
  if (options.spec.rfind(mesh, 0) == 0) {
    json += ",\"mesh\":{\"side\":" + std::to_string(static_cast<int>(std::lround(std::sqrt(a.n)))) +
            ",\"minimum-degree\":\"" +
            separators_of(find_supernodes(compressed.graph, by_degree), by_rows(compressed, by_degree).order) +
            "\",\"nested-dissection\":\"" +
            separators_of(find_supernodes(compressed.graph, dissected), by_rows(compressed, dissected).order) + "\"}";
  }

  if (options.trace) {
    MultifrontalFactor<Scalar> factor;
    factor.analyze(nodes, permute_triangle(a.n, a.col_ptr.data(), a.row.data(), new_index, Triangle::Lower),
                   options.threads);
    std::string best;
    double fastest = 0.0;
    for (int repeat = 0; repeat <= options.repeats; ++repeat) {
      Trace trace(options.threads);
      const Index failed = factor.factorize(a.val.data(), &trace);
      const double seconds = trace.now();
      if (failed >= 0) throw NotPositiveDefinite(rows.order[failed]);
      if (repeat == 0) continue;  // the first one also gets its memory from the system
      if (best.empty() || seconds < fastest) {
        fastest = seconds;
        best = trace_json(trace, units, seconds, options.threads);
      }
    }
    json += ",\"trace\":" + best;
  }
  return json + "}\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const ssolve_cli::Args args(argc, argv, {"matrix", "out", "threads", "repeat", "grid", "trace"});
    const Options options{args.required("matrix"),         args.required("out"),
                          args.get_count("threads", 4, 1), args.get_count("repeat", 5, 1),
                          args.get_count("grid", 160, 1),  args.get_count("trace", 1) != 0};
    if (options.grid > 1024) throw std::runtime_error("--grid is at most 1024");
    set_threads(options.threads);
    const HpdInput input = load_hpd_input(options.spec);
    write_file_atomically(options.out, input.is_complex ? view(input.complex, options) : view(input.real, options));
    std::printf("%s: %s\n", hpd_display_name(options.spec).c_str(), options.out.c_str());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "cholesky_view: %s\n", e.what());
    return 1;
  }
}
