// The multifrontal factorization (I. Duff, J. Reid, ACM TOMS 9(3), 1983), over supernodes and in parallel.
//
// Every supernode s has a front, a dense symmetric matrix over its columns and the rows below them:
//
//        columns   rows
//      [   F11          ]     1. add the entries of A in these columns and the updates of the children
//      [   F21     F22  ]     2. F11 = L11·L11ᴴ,  L21 = F21·L11⁻ᴴ
//                             3. F22 - L21·L21ᴴ is the update s passes to its parent
//
// L11 and L21 are stored in place as the block of s in L. F22 lives from step 1 of s to step 1 of its parent.
//
// Parallelism (OpenMP tasks):
//   - Over the tree. Small subtrees are one task each. Above them a node starts when its last child
//     finishes, counted by an atomic. A node only writes its own front, so there are no locks.
//   - Inside a large front, whose steps are split into tiles. Near the root few nodes are left, and they
//     hold most of the arithmetic.
// Neither the order of the additions nor the tiles depend on the threads, so the factor does not either.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <new>
#include <utility>
#include <vector>

#include "dense_kernels.hpp"
#include "huge_pages.hpp"
#include "ssolve/aligned_array.hpp"
#include "ssolve/threads.hpp"
#include "symbolic.hpp"
#include "trace.hpp"
#include "update_pool.hpp"

namespace ssolve::cholesky {

// Runs body(begin, end) over chunks of [0, count), as tasks if asked to. Returns when all are done.
template <class Body>
void for_chunks(Index count, Index chunk, bool tasks, const Body& body) {
  if (!tasks || count <= chunk) {
    for (Index begin = 0; begin < count; begin += chunk) body(begin, std::min(count, begin + chunk));
    return;
  }
  for (Index begin = 0; begin < count; begin += chunk) {
#pragma omp task default(shared) firstprivate(begin)
    body(begin, std::min(count, begin + chunk));
  }
#pragma omp taskwait
}

// Runs every node of the supernode tree as tasks, children first (up) or parents first (down). Subtrees with
// little work are one task: their nodes are consecutive, because supernodes are in postorder.
class TreeTasks {
 public:
  TreeTasks() = default;
  TreeTasks(const Supernodes& nodes, int threads) {
    const Index count = nodes.size();
    std::vector<double> subtree(static_cast<std::size_t>(count));
    first_.resize(static_cast<std::size_t>(count));
    double total = 0.0;
    for (Index s = 0; s < count; ++s) {
      subtree[s] += supernode_work(nodes, s);
      const std::int64_t c = nodes.child_ptr[s];
      first_[s] = c == nodes.child_ptr[s + 1] ? s : first_[nodes.child[c]];
      if (nodes.parent[s] < 0) {
        total += subtree[s];
      } else {
        subtree[nodes.parent[s]] += subtree[s];
      }
    }
    // Small enough to balance the threads and large enough to pay for a task.
    const double limit = std::max(total / (16.0 * threads), 2e5);
    in_subtree_.resize(static_cast<std::size_t>(count));
    for (Index s = 0; s < count; ++s) in_subtree_[s] = subtree[s] <= limit;
    for (Index s = 0; s < count; ++s) {
      const Index up = nodes.parent[s];
      const bool is_unit = !in_subtree_[s] || up < 0 || !in_subtree_[up];
      if (!is_unit) continue;
      if (in_subtree_[s] || nodes.child_ptr[s] == nodes.child_ptr[s + 1]) leaves_.push_back(s);
      if (up < 0) roots_.push_back(s);
    }
  }

  // Whether s is part of a subtree that one task does, and the first node of the subtree of s.
  bool in_subtree(Index s) const { return in_subtree_[s] != 0; }
  Index first(Index s) const { return first_[s]; }

  // visit(s, alone): alone means other threads may help with the node.
  template <class Visit>
  void up(const Supernodes& nodes, const Visit& visit) const {
    std::vector<std::atomic<Index>> waiting(static_cast<std::size_t>(nodes.size()));
    for (Index s = 0; s < nodes.size(); ++s) {
      waiting[s].store(static_cast<Index>(nodes.child_ptr[s + 1] - nodes.child_ptr[s]), std::memory_order_relaxed);
    }
    const Walk<Visit> walk{this, &nodes, &visit, waiting.data()};
#pragma omp parallel
#pragma omp single
    for (const Index s : leaves_) spawn_up(walk, s);
  }
  template <class Visit>
  void down(const Supernodes& nodes, const Visit& visit) const {
    const Walk<Visit> walk{this, &nodes, &visit, nullptr};
#pragma omp parallel
#pragma omp single
    for (const Index s : roots_) spawn_down(walk, s);
  }

 private:
  // What a task needs. Each task has its own copy: a task can outlive the one that created it, so it must
  // not refer to that one's variables.
  template <class Visit>
  struct Walk {
    const TreeTasks* tasks;
    const Supernodes* nodes;
    const Visit* visit;
    std::atomic<Index>* waiting;  // unfinished children of every node
  };

  // Runs the unit of s: its whole subtree, or s alone.
  template <class Visit>
  static void visit_up(const Walk<Visit>& walk, Index s) {
    if (!walk.tasks->in_subtree_[s]) return (*walk.visit)(s, true);
    for (Index k = walk.tasks->first_[s]; k <= s; ++k) (*walk.visit)(k, false);
  }
  template <class Visit>
  static void visit_down(const Walk<Visit>& walk, Index s) {
    if (!walk.tasks->in_subtree_[s]) return (*walk.visit)(s, true);
    for (Index k = s; k >= walk.tasks->first_[s]; --k) (*walk.visit)(k, false);
  }

  // The task that finishes the last child of a node goes on with the node itself.
  template <class Visit>
  static void spawn_up(Walk<Visit> walk, Index s) {
#pragma omp task default(none) firstprivate(walk, s)
    {
      const std::vector<Index>& parent = walk.nodes->parent;
      visit_up(walk, s);
      while (parent[s] >= 0 && walk.waiting[parent[s]].fetch_sub(1, std::memory_order_acq_rel) == 1) {
        s = parent[s];
        visit_up(walk, s);
      }
    }
  }
  // The task of a node goes on with its largest child and leaves the others to new tasks. OpenMP may run a
  // new task at once, inside this one. As those are never the largest child, that nests at most log₂(nodes)
  // deep, also in a tree that is one long chain.
  template <class Visit>
  static void spawn_down(Walk<Visit> walk, Index s) {
#pragma omp task default(none) firstprivate(walk, s)
    {
      const Supernodes& nodes = *walk.nodes;
      const std::vector<Index>& first = walk.tasks->first_;
      while (true) {
        visit_down(walk, s);
        if (walk.tasks->in_subtree_[s] || nodes.child_ptr[s] == nodes.child_ptr[s + 1]) break;
        Index largest = nodes.child[nodes.child_ptr[s]];
        for (std::int64_t c = nodes.child_ptr[s] + 1; c < nodes.child_ptr[s + 1]; ++c) {
          Index other = nodes.child[c];
          if (other - first[other] > largest - first[largest]) std::swap(largest, other);
          spawn_down(walk, other);
        }
        s = largest;
      }
    }
  }

  std::vector<Index> first_;       // the first node of the subtree of s
  std::vector<char> in_subtree_;   // whether s runs inside a subtree task
  std::vector<Index> leaves_;      // units without children: where up() starts
  std::vector<Index> roots_;       // units without parents: where down() starts
};

template <class Scalar>
class MultifrontalFactor {
 public:
  // lower is the lower triangle of P A Pᵀ in the numbering of the supernodes.
  void analyze(Supernodes nodes, PermutedTriangle lower, int threads) {
    nodes_ = std::move(nodes);
    threads_ = threads;
    if (threads > 1) tasks_ = TreeTasks(nodes_, threads);
    values_ = {};

    // Where every entry of A goes in L: A's column j is column j of its supernode's block.
    entry_ptr_ = std::move(lower.ptr);
    entry_source_ = std::move(lower.source);
    entry_place_ = std::move(lower.index);
    std::vector<AlignedArray<Index>> positions;  // in the current front, of every row. One array per thread
    for (int t = 0; t < threads; ++t) positions.emplace_back(static_cast<std::size_t>(nodes_.start.back()));
#pragma omp parallel num_threads(threads) if (threads > 1)
    {
      Index* const position = positions[thread_id()].data();
#pragma omp for schedule(dynamic, 64)
      for (Index s = 0; s < nodes_.size(); ++s) {
        const Index first = nodes_.start[s], columns = nodes_.columns(s);
        for (Index j = 0; j < columns; ++j) position[first + j] = j;
        for (Index k = 0; k < nodes_.below(s); ++k) position[nodes_.rows[nodes_.row_ptr[s] + k]] = columns + k;
        for (std::int64_t p = entry_ptr_[first]; p < entry_ptr_[first + columns]; ++p) {
          entry_place_[p] = position[entry_place_[p]];
        }
      }
    }
  }

  Index supernodes() const { return nodes_.size(); }
  std::int64_t factor_bytes() const {
    return nodes_.factor_ptr.back() * static_cast<std::int64_t>(sizeof(Scalar)) +
           static_cast<std::int64_t>(nodes_.rows.size() * 2 * sizeof(Index));
  }
  std::int64_t peak_bytes() const {
    return factor_bytes() + peak_update_entries(nodes_) * static_cast<std::int64_t>(sizeof(Scalar)) +
           static_cast<std::int64_t>(entry_place_.size() * (sizeof(Index) + sizeof(std::int64_t)));
  }

  // Returns -1 or the first column whose pivot is not positive. trace, if any, records the threads' work.
  Index factorize(const Scalar* values, Trace* trace = nullptr) {
    trace_ = trace;
    if (values_.size() != static_cast<std::size_t>(nodes_.factor_ptr.back())) {
      values_ = AlignedArray<Scalar>(static_cast<std::size_t>(nodes_.factor_ptr.back()));
      use_huge_pages(values_.data(), values_.size() * sizeof(Scalar));
    }
    const Index n = nodes_.start.back();
    UpdatePool pool(threads_ > 1 ? std::max(threads_, max_threads()) : 1);
    Updates updates(static_cast<std::size_t>(nodes_.size()));
    std::atomic<Index> failed(n);          // the smallest column without a positive pivot so far
    std::atomic<bool> out_of_memory(false);
    // A failure only stops the nodes after it. The earlier ones still run, so that the smallest failing
    // column is found whatever the order the threads work in.
    const auto visit = [&](Index s, bool alone) {
      if (failed.load(std::memory_order_relaxed) < nodes_.start[s] || out_of_memory.load()) return;
      try {
        const Index column = factor_node(s, values, updates, pool, alone);
        if (column < 0) return;
        Index before = failed.load();
        while (column < before && !failed.compare_exchange_weak(before, column)) {
        }
      } catch (const std::bad_alloc&) {  // an exception must not leave a task
        out_of_memory.store(true);
      }
    };
    if (threads_ > 1) {
      tasks_.up(nodes_, visit);
    } else {
      for (Index s = 0; s < nodes_.size(); ++s) visit(s, false);
    }
    if (out_of_memory) throw std::bad_alloc();
    return failed.load() < n ? failed.load() : -1;
  }

  void solve(Scalar* x) const {
    // carry holds, for every supernode, what its columns and its subtree subtract from the rows below it.
    AlignedArray<Scalar> carry(nodes_.rows.size());
    const auto forward = [&](Index s, bool) { forward_node(s, x, carry.data()); };
    const auto backward = [&](Index s, bool) { backward_node(s, x, carry.data()); };
    if (threads_ > 1) {
      tasks_.up(nodes_, forward);
      tasks_.down(nodes_, backward);
    } else {
      for (Index s = 0; s < nodes_.size(); ++s) forward(s, false);
      for (Index s = nodes_.size() - 1; s >= 0; --s) backward(s, false);
    }
  }

 private:
  // The update matrix of every supernode, null before it is computed and after its parent has used it.
  struct Updates : std::vector<Scalar*> {
    explicit Updates(std::size_t count) : std::vector<Scalar*>(count, nullptr) {}
    ~Updates() {
      for (Scalar* update : *this) {
        if (update != nullptr) UpdatePool::release(update);
      }
    }
  };
  std::size_t update_bytes(Index s) const {
    return static_cast<std::size_t>(nodes_.below(s)) * nodes_.below(s) * sizeof(Scalar);
  }

  static constexpr Index kPanel = 64;   // columns factorized before the rows below are updated
  static constexpr Index kTile = 192;   // rows and columns of a tile
  static constexpr double kWorthTasks = 4e6;  // multiply-adds in a front that pay for tile tasks

  // Steps 1 to 3 above. Returns -1 or the column whose pivot was not positive.
  Index factor_node(Index s, const Scalar* values, Updates& updates, UpdatePool& pool, bool alone) {
    const Index first = nodes_.start[s], columns = nodes_.columns(s), below = nodes_.below(s);
    const std::int64_t height = static_cast<std::int64_t>(columns) + below;
    Scalar* block = values_.data() + nodes_.factor_ptr[s];
    const bool tasks = alone && supernode_work(nodes_, s) > kWorthTasks;
    const TraceScope whole(tasks ? nullptr : trace_, s, TaskKind::Node);
    Trace* const parts = tasks ? trace_ : nullptr;

    Scalar* update = nullptr;
    if (below > 0) {
      update = static_cast<Scalar*>(pool.take(update_bytes(s)));
      updates[s] = update;
      for_chunks(below, 64, tasks, [&](Index begin, Index end) {
        const TraceScope scope(parts, s, TaskKind::Assemble);
        for (Index j = begin; j < end; ++j) {
          Scalar* column = update + static_cast<std::int64_t>(j) * below;
          std::fill(column + j, column + below, Scalar(0));  // only the lower triangle is ever read
        }
      });
    }
    for_chunks(columns, 32, tasks, [&](Index begin, Index end) {
      const TraceScope scope(parts, s, TaskKind::Assemble);
      std::fill(block + begin * height, block + end * height, Scalar(0));
      for (Index j = begin; j < end; ++j) {
        for (std::int64_t p = entry_ptr_[first + j]; p < entry_ptr_[first + j + 1]; ++p) {
          const std::int64_t source = entry_source_[p];
          block[entry_place_[p] + j * height] = source >= 0 ? values[source] : conjugate(values[-source - 1]);
        }
      }
    });
    for (std::int64_t c = nodes_.child_ptr[s]; c < nodes_.child_ptr[s + 1]; ++c) {
      const Index child = nodes_.child[c];
      add_update(s, child, updates[child], columns, below, block, update, tasks);
      pool.give(updates[child], update_bytes(child));
      updates[child] = nullptr;
    }

    for (Index j = 0; j < columns; j += kPanel) {
      const Index width = std::min(kPanel, columns - j);
      Scalar* diagonal = block + j + j * height;
      {
        const TraceScope scope(parts, s, TaskKind::Factor);
        subtract_product(width, width, j, block + j, height, block + j, height, diagonal, height, true);
        const Index bad = factor_block(width, diagonal, height);
        if (bad >= 0) return first + j + bad;
      }
      const Index top = j + width;
      for_chunks(static_cast<Index>(height) - top, kTile, tasks, [&](Index begin, Index end) {
        const TraceScope scope(parts, s, TaskKind::Factor);
        Scalar* rows = block + top + begin;
        subtract_product(end - begin, width, j, rows, height, block + j, height, rows + j * height, height);
        solve_from_right(end - begin, width, diagonal, height, rows + j * height, height);
      });
    }

    const Scalar* l21 = block + columns;
    const auto tile = [&](Index i, Index j) {
      const TraceScope scope(parts, s, TaskKind::Update);
      subtract_product(std::min(kTile, below - i), std::min(kTile, below - j), columns, l21 + i, height, l21 + j,
                       height, update + i + static_cast<std::int64_t>(j) * below, below, i == j);
    };
    for (Index j = 0; j < below; j += kTile) {
      for (Index i = j; i < below; i += kTile) {
        if (tasks) {
#pragma omp task default(shared) firstprivate(i, j)
          tile(i, j);
        } else {
          tile(i, j);
        }
      }
    }
    if (tasks) {
#pragma omp taskwait
    }
    return -1;
  }

  // Adds the update of a child to the front of its parent s.
  void add_update(Index s, Index child, const Scalar* from, Index columns, Index below, Scalar* block, Scalar* update,
                  bool tasks) const {
    const Index size = nodes_.below(child);
    const std::int64_t height = static_cast<std::int64_t>(columns) + below;
    const Index* place = nodes_.place.data() + nodes_.row_ptr[child];
    for_chunks(size, 64, tasks && size > 256, [&](Index begin, Index end) {
      const TraceScope scope(tasks ? trace_ : nullptr, s, TaskKind::Assemble);
      for (Index j = begin; j < end; ++j) {
        const Scalar* column = from + static_cast<std::int64_t>(j) * size;
        const Index to = place[j];
        if (to < columns) {
          Scalar* target = block + to * height;
          for (Index i = j; i < size; ++i) target[place[i]] += column[i];
        } else {
          Scalar* target = update + static_cast<std::int64_t>(to - columns) * below - columns;
          for (Index i = j; i < size; ++i) target[place[i]] += column[i];
        }
      }
    });
  }

  void forward_node(Index s, Scalar* x, Scalar* carry) const {
    const Index columns = nodes_.columns(s), below = nodes_.below(s);
    const std::int64_t height = static_cast<std::int64_t>(columns) + below;
    const Scalar* block = values_.data() + nodes_.factor_ptr[s];
    Scalar* own = x + nodes_.start[s];
    Scalar* rest = carry + nodes_.row_ptr[s];
    std::fill(rest, rest + below, Scalar(0));
    for (std::int64_t c = nodes_.child_ptr[s]; c < nodes_.child_ptr[s + 1]; ++c) {
      const Index child = nodes_.child[c];
      for (std::int64_t k = nodes_.row_ptr[child]; k < nodes_.row_ptr[child + 1]; ++k) {
        const Index to = nodes_.place[k];
        (to < columns ? own[to] : rest[to - columns]) += carry[k];
      }
    }
    for (Index j = 0; j < columns; ++j) {
      const Scalar* column = block + j * height;
      own[j] *= 1.0 / real_part(column[j]);
      subtract_scaled(columns - j - 1, column + j + 1, own[j], own + j + 1);
      subtract_scaled(below, column + columns, own[j], rest);
    }
  }

  void backward_node(Index s, Scalar* x, Scalar* carry) const {
    const Index columns = nodes_.columns(s), below = nodes_.below(s);
    const std::int64_t height = static_cast<std::int64_t>(columns) + below;
    const Scalar* block = values_.data() + nodes_.factor_ptr[s];
    Scalar* own = x + nodes_.start[s];
    Scalar* rest = carry + nodes_.row_ptr[s];  // now the solution in the rows below s
    for (Index k = 0; k < below; ++k) rest[k] = x[nodes_.rows[nodes_.row_ptr[s] + k]];
    for (Index j = columns - 1; j >= 0; --j) {
      const Scalar* column = block + j * height;
      const Scalar sum = dot(columns - j - 1, column + j + 1, own + j + 1) + dot(below, column + columns, rest);
      own[j] = (own[j] - sum) * (1.0 / real_part(column[j]));
    }
  }

  Supernodes nodes_;
  TreeTasks tasks_;
  int threads_ = 1;
  Trace* trace_ = nullptr;                  // of the factorization going on
  std::vector<std::int64_t> entry_ptr_;     // the lower triangle of P A Pᵀ by columns
  std::vector<std::int64_t> entry_source_;  // as PermutedTriangle::source
  std::vector<Index> entry_place_;          // the row of each entry inside its supernode's block
  AlignedArray<Scalar> values_;             // the blocks of L
};

}  // namespace ssolve::cholesky
