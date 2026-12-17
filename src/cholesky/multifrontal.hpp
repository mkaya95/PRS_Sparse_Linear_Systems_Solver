// The multifrontal factorization (I. Duff, J. Reid, ACM TOMS 9(3), 1983), over supernodes and in parallel.
//
// Every supernode s has a front, a dense symmetric matrix over its columns and the rows below them:
//
//        columns   rows
//      [   F11          ]     1. add the entries of A and the updates of the children in these columns
//      [   F21     F22  ]     2. F11 = L11·L11ᴴ,  L21 = F21·L11⁻ᴴ
//                             3. -L21·L21ᴴ and the rest of the updates of the children are the update F22 that s
//                                passes to its parent
//
// L11 and L21 are stored in place as the block of s in L. F22 lives from step 3 of s to step 3 of its parent. It is
// first written by the product of step 3, which saves a pass over the memory to set it to zero.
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

// Runs every node of the supernode tree as tasks, children first (up) or parents first (down). The unit of work is a
// subtree with little work, whose nodes are consecutive because supernodes are in postorder, or a single node above
// those. Neighbouring small units share a task: a matrix can have thousands of them, for example rows that are not
// connected to anything, and a task for each would cost more than its work.
class TreeTasks {
 public:
  TreeTasks() = default;
  TreeTasks(const Supernodes& nodes, int threads) {
    const Index count = nodes.size();
    work_.resize(static_cast<std::size_t>(count));
    first_.resize(static_cast<std::size_t>(count));
    double total = 0.0;
    for (Index s = 0; s < count; ++s) {
      work_[s] += supernode_work(nodes, s);
      const std::int64_t c = nodes.child_ptr[s];
      first_[s] = c == nodes.child_ptr[s + 1] ? s : first_[nodes.child[c]];
      if (nodes.parent[s] < 0) {
        total += work_[s];
      } else {
        work_[nodes.parent[s]] += work_[s];
      }
    }
    // Small enough to balance the threads and large enough to pay for a task.
    limit_ = std::max(total / (16.0 * threads), 2e5);
    for (Index s = 0; s < count; ++s) {
      const Index up = nodes.parent[s];
      const bool is_unit = !in_subtree(s) || up < 0 || !in_subtree(up);
      if (!is_unit) continue;
      if (in_subtree(s) || nodes.child_ptr[s] == nodes.child_ptr[s + 1]) leaves_.push_back(s);
      if (up < 0) roots_.push_back(s);
    }
  }

  // Whether s is part of a subtree that one task does, and the first node of the subtree of s.
  bool in_subtree(Index s) const { return work_[s] <= limit_; }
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
    for_batches(leaves_.data(), static_cast<std::int64_t>(leaves_.size()), kNoUnit,
                [&](const Index* units, std::int64_t count) { spawn_up(walk, units, count); });
  }
  template <class Visit>
  void down(const Supernodes& nodes, const Visit& visit) const {
    const Walk<Visit> walk{this, &nodes, &visit, nullptr};
#pragma omp parallel
#pragma omp single
    for_batches(roots_.data(), static_cast<std::int64_t>(roots_.size()), kNoUnit,
                [&](const Index* units, std::int64_t count) { spawn_down(walk, units, count, kNoUnit); });
  }

 private:
  static constexpr Index kNoUnit = -1;

  // What a task needs. Each task has its own copy: a task can outlive the one that created it, so it must
  // not refer to that one's variables.
  template <class Visit>
  struct Walk {
    const TreeTasks* tasks;
    const Supernodes* nodes;
    const Visit* visit;
    std::atomic<Index>* waiting;  // unfinished children of every node
  };

  // Splits units into runs of neighbours with at most limit_ work together, and calls run(units, count) for each.
  // A unit with more work gets a run of its own. skip is left out of the sums.
  template <class Run>
  void for_batches(const Index* units, std::int64_t count, Index skip, const Run& run) const {
    std::int64_t begin = 0;
    double sum = 0.0;
    for (std::int64_t i = 0; i < count; ++i) {
      const double work = units[i] == skip ? 0.0 : work_[units[i]];
      if (sum > 0.0 && work > 0.0 && sum + work > limit_) {
        run(units + begin, i - begin);
        begin = i;
        sum = 0.0;
      }
      sum += work;
    }
    if (sum > 0.0) run(units + begin, count - begin);
  }

  // Runs the unit of s: its whole subtree, or s alone.
  template <class Visit>
  static void visit_up(const Walk<Visit>& walk, Index s) {
    if (!walk.tasks->in_subtree(s)) return (*walk.visit)(s, true);
    for (Index k = walk.tasks->first_[s]; k <= s; ++k) (*walk.visit)(k, false);
  }
  template <class Visit>
  static void visit_down(const Walk<Visit>& walk, Index s) {
    if (!walk.tasks->in_subtree(s)) return (*walk.visit)(s, true);
    for (Index k = s; k >= walk.tasks->first_[s]; --k) (*walk.visit)(k, false);
  }

  // The unit that finishes the last child of a node makes the node ready. The task goes on with one of those, and
  // any others get tasks of their own.
  template <class Visit>
  static void spawn_up(Walk<Visit> walk, const Index* units, std::int64_t count) {
#pragma omp task default(none) firstprivate(walk, units, count)
    {
      Index ready = kNoUnit;
      for (std::int64_t i = 0; i < count; ++i) {
        visit_up(walk, units[i]);
        const Index up = finish(walk, units[i]);
        if (up == kNoUnit) continue;
        if (ready != kNoUnit) spawn_climb(walk, ready);
        ready = up;
      }
      climb(walk, ready);
    }
  }
  template <class Visit>
  static void spawn_climb(Walk<Visit> walk, Index s) {
#pragma omp task default(none) firstprivate(walk, s)
    climb(walk, s);
  }
  template <class Visit>
  static void climb(const Walk<Visit>& walk, Index s) {
    for (; s != kNoUnit; s = finish(walk, s)) visit_up(walk, s);
  }
  // The parent of s if s was the last child it waited for.
  template <class Visit>
  static Index finish(const Walk<Visit>& walk, Index s) {
    const Index up = walk.nodes->parent[s];
    if (up < 0 || walk.waiting[up].fetch_sub(1, std::memory_order_acq_rel) != 1) return kNoUnit;
    return up;
  }

  // The task of a node goes on with its largest child and leaves the others to new tasks. OpenMP may run a
  // new task at once, inside this one. As those are never the largest child, that nests at most log₂(nodes)
  // deep, also in a tree that is one long chain.
  template <class Visit>
  static void spawn_down(Walk<Visit> walk, const Index* units, std::int64_t count, Index skip) {
#pragma omp task default(none) firstprivate(walk, units, count, skip)
    for (std::int64_t i = 0; i < count; ++i) {
      if (units[i] != skip) descend(walk, units[i]);
    }
  }
  template <class Visit>
  static void descend(const Walk<Visit>& walk, Index s) {
    const Supernodes& nodes = *walk.nodes;
    const TreeTasks& tasks = *walk.tasks;
    while (true) {
      visit_down(walk, s);
      const Index* children = nodes.child.data() + nodes.child_ptr[s];
      const std::int64_t count = nodes.child_ptr[s + 1] - nodes.child_ptr[s];
      if (tasks.in_subtree(s) || count == 0) return;
      const Index largest = *std::max_element(children, children + count, [&](Index a, Index b) {
        return a - tasks.first_[a] < b - tasks.first_[b];
      });
      tasks.for_batches(children, count, largest, [&](const Index* units, std::int64_t length) {
        spawn_down(walk, units, length, largest);
      });
      s = largest;
    }
  }

  double limit_ = 0.0;
  std::vector<double> work_;    // of the subtree of s
  std::vector<Index> first_;    // the first node of the subtree of s
  std::vector<Index> leaves_;   // units without children: where up() starts
  std::vector<Index> roots_;    // units without parents: where down() starts
};

template <class Scalar>
class MultifrontalFactor {
 public:
  static constexpr Index kPanel = 64;         // columns factorized before the rows below are updated
  static constexpr Index kTile = 192;         // rows and columns of a tile
  static constexpr double kWorthTasks = 4e6;  // multiply-adds in a front that pay for tile tasks

  // lower is the lower triangle of P A Pᵀ in the numbering of the supernodes.
  void analyze(Supernodes nodes, PermutedTriangle lower, int threads) {
    nodes_ = std::move(nodes);
    threads_ = threads;
    if (threads > 1) tasks_ = TreeTasks(nodes_, threads);
    values_ = {};
    highest_ = stack_ = 0;
    std::size_t top = 0;
    for (Index s = 0; s < nodes_.size(); ++s) {
      highest_ = std::max(highest_, static_cast<std::size_t>(nodes_.columns(s)) + nodes_.below(s));
      for (std::int64_t c = nodes_.child_ptr[s]; c < nodes_.child_ptr[s + 1]; ++c) top -= nodes_.below(nodes_.child[c]);
      top += nodes_.below(s);
      stack_ = std::max(stack_, top);
    }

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
    // Each node passes to its parent what its columns and its subtree subtract from the rows below it. A thread
    // that goes through a subtree alone keeps these on a stack, which stays small enough for the caches. What
    // other threads may need goes to `shared`.
    AlignedArray<Scalar> shared(threads_ > 1 ? nodes_.rows.size() : 0);
    std::vector<SolveSpace> spaces;
    const int teams = threads_ > 1 ? std::max(threads_, max_threads()) : 1;
    for (int t = 0; t < teams; ++t) spaces.emplace_back(highest_, stack_);
    const auto forward = [&](Index s, bool alone) { forward_node(s, alone, x, shared.data(), spaces[thread_id()]); };
    const auto backward = [&](Index s, bool) { backward_node(s, x, spaces[thread_id()]); };
    if (threads_ > 1) {
      tasks_.up(nodes_, forward);
      tasks_.down(nodes_, backward);
    } else {
      for (Index s = 0; s < nodes_.size(); ++s) forward_node(s, false, x, nullptr, spaces[0]);
      for (Index s = nodes_.size() - 1; s >= 0; --s) backward_node(s, x, spaces[0]);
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

  static constexpr Index kWide = 768;   // columns that a product changes at once when there are no tiles
  // Wide fronts change group by group but their update at once, and both must add up in the same order.
  static_assert(kTile == kDepth);

  // C -= A·A1ᴴ, where A1 is the first `columns` rows of A, for the part of C on and below its diagonal. As tasks, one
  // for each tile, or in as few products as possible, because each one copies its factors.
  static void subtract_lower(Index rows, Index columns, Index depth, const Scalar* a, std::int64_t lda, Scalar* c,
                             std::int64_t ldc, bool fresh, bool tasks, Trace* trace, Index s) {
    const auto product = [=](Index i, Index j, Index high, Index wide) {
      const TraceScope scope(trace, s, TaskKind::Update);
      subtract_product(std::min(high, rows - i), std::min(wide, columns - j), depth, a + i, lda, a + j, lda,
                       c + i + static_cast<std::int64_t>(j) * ldc, ldc, i == j, fresh);
    };
    if (!tasks) {
      for (Index j = 0; j < columns; j += kWide) product(j, j, rows, kWide);
      return;
    }
    for (Index j = 0; j < columns; j += kTile) {
      for (Index i = j; i < rows; i += kTile) {
#pragma omp task default(shared) firstprivate(i, j)
        product(i, j, kTile, kTile);
      }
    }
#pragma omp taskwait
  }

  // Steps 1 to 3 above. Returns -1 or the column whose pivot was not positive.
  Index factor_node(Index s, const Scalar* values, Updates& updates, UpdatePool& pool, bool alone) {
    const Index first = nodes_.start[s], columns = nodes_.columns(s), below = nodes_.below(s);
    const std::int64_t height = static_cast<std::int64_t>(columns) + below;
    Scalar* block = values_.data() + nodes_.factor_ptr[s];
    const bool tasks = alone && supernode_work(nodes_, s) > kWorthTasks;
    const TraceScope whole(tasks ? nullptr : trace_, s, TaskKind::Node);
    Trace* const parts = tasks ? trace_ : nullptr;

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
      add_update(s, child, updates[child], 0, in_columns(child, columns), block, height, tasks);
    }

    for (Index left = 0; left < columns; left += kTile) {
      const Index right = std::min(left + kTile, columns);
      for (Index j = left; j < right; j += kPanel) {
        const Index width = std::min(kPanel, right - j), before = j - left;
        Scalar* diagonal = block + j + j * height;
        const Scalar* across = block + j + left * height;
        {
          const TraceScope scope(parts, s, TaskKind::Factor);
          subtract_product(width, width, before, across, height, across, height, diagonal, height, true);
          const Index bad = factor_block(width, diagonal, height);
          if (bad >= 0) return first + j + bad;
        }
        const Index top = j + width;
        for_chunks(static_cast<Index>(height) - top, kTile, tasks, [&](Index begin, Index end) {
          const TraceScope scope(parts, s, TaskKind::Factor);
          Scalar* rows = block + top + begin + j * height;
          const Scalar* finished = block + top + begin + left * height;
          subtract_product(end - begin, width, before, finished, height, across, height, rows, height);
          solve_from_right(end - begin, width, diagonal, height, rows, height);
        });
      }
      // What this group of columns changes in the ones to the right of it.
      const Scalar* from = block + right + left * height;
      subtract_lower(static_cast<Index>(height) - right, columns - right, right - left, from, height,
                     block + right + right * height, height, false, tasks, parts, s);
    }

    if (below > 0) updates[s] = static_cast<Scalar*>(pool.take(update_bytes(s)));
    Scalar* const update = updates[s];  // only the lower triangle is ever written and read
    subtract_lower(below, below, columns, block + columns, height, update, below, true, tasks, parts, s);
    for (std::int64_t c = nodes_.child_ptr[s]; c < nodes_.child_ptr[s + 1]; ++c) {
      const Index child = nodes_.child[c];
      if (below > 0) {  // row and column `columns` of the front are row and column 0 of the update
        add_update(s, child, updates[child], in_columns(child, columns), nodes_.below(child),
                   update - columns - static_cast<std::int64_t>(columns) * below, below, tasks);
      }
      pool.give(updates[child], update_bytes(child));
      updates[child] = nullptr;
    }
    return -1;
  }

  // How many of the rows below a child are columns of its parent. They are the first ones.
  Index in_columns(Index child, Index columns) const {
    const Index* const place = nodes_.place.data() + nodes_.row_ptr[child];
    return static_cast<Index>(std::lower_bound(place, place + nodes_.below(child), columns) - place);
  }

  // Adds columns first to last of the update of a child to the front of its parent s, whose entry (0, 0) would be at
  // `to`, with leading dimension ld.
  void add_update(Index s, Index child, const Scalar* from, Index first, Index last, Scalar* to, std::int64_t ld,
                  bool tasks) const {
    const Index size = nodes_.below(child);
    const Index* const place = nodes_.place.data() + nodes_.row_ptr[child];
    for_chunks(last - first, 64, tasks && size > 256, [&](Index begin, Index end) {
      const TraceScope scope(tasks ? trace_ : nullptr, s, TaskKind::Assemble);
      for (Index j = first + begin; j < first + end; ++j) {
        const Scalar* const column = from + static_cast<std::int64_t>(j) * size;
        Scalar* const target = to + place[j] * ld;
        for (Index i = j; i < size; ++i) target[place[i]] += column[i];
      }
    });
  }

  // What a thread needs to go through nodes in a solve.
  struct SolveSpace {
    SolveSpace(std::size_t highest, std::size_t stack_size) : front(highest), stack(stack_size) {}
    AlignedArray<Scalar> front;  // x in the rows of the current front
    AlignedArray<Scalar> stack;  // what the nodes whose parents are still to come pass on
    std::size_t top = 0;
  };

  // With threads, whether the parent of s is not in the same task as s.
  bool is_shared(Index s, bool alone) const {
    return threads_ > 1 && (alone || nodes_.parent[s] < 0 || !tasks_.in_subtree(nodes_.parent[s]));
  }

  void forward_node(Index s, bool alone, Scalar* x, Scalar* shared, SolveSpace& space) const {
    const Index columns = nodes_.columns(s), below = nodes_.below(s);
    const Index height = columns + below;
    Scalar* const front = space.front.data();
    Scalar* const own = x + nodes_.start[s];
    std::copy(own, own + columns, front);
    std::fill(front + columns, front + height, Scalar(0));
    const std::int64_t first_child = nodes_.child_ptr[s], last_child = nodes_.child_ptr[s + 1];
    // The children of s are the last ones on the stack, in their order.
    if (!alone) {
      for (std::int64_t c = first_child; c < last_child; ++c) space.top -= nodes_.below(nodes_.child[c]);
    }
    const Scalar* from = space.stack.data() + space.top;
    for (std::int64_t c = first_child; c < last_child; ++c) {
      const Index child = nodes_.child[c], size = nodes_.below(child);
      const Index* const place = nodes_.place.data() + nodes_.row_ptr[child];
      if (alone) from = shared + nodes_.row_ptr[child];
      for (Index k = 0; k < size; ++k) front[place[k]] += from[k];
      from += size;
    }
    solve_forward(height, columns, values_.data() + nodes_.factor_ptr[s], height, front);
    std::copy(front, front + columns, own);
    Scalar* to = space.stack.data() + space.top;
    if (is_shared(s, alone)) {
      to = shared + nodes_.row_ptr[s];
    } else {
      space.top += below;
    }
    std::copy(front + columns, front + height, to);
  }

  void backward_node(Index s, Scalar* x, SolveSpace& space) const {
    const Index columns = nodes_.columns(s), below = nodes_.below(s);
    const Index* const rows = nodes_.rows.data() + nodes_.row_ptr[s];
    Scalar* const front = space.front.data();
    Scalar* const own = x + nodes_.start[s];
    std::copy(own, own + columns, front);
    for (Index k = 0; k < below; ++k) front[columns + k] = x[rows[k]];
    solve_backward(columns + below, columns, values_.data() + nodes_.factor_ptr[s], columns + below, front);
    std::copy(front, front + columns, own);
  }

  Supernodes nodes_;
  TreeTasks tasks_;
  int threads_ = 1;
  std::size_t highest_ = 0;                 // front: its columns and the rows below
  std::size_t stack_ = 0;                   // the most rows on the stack of a solve
  Trace* trace_ = nullptr;                  // of the factorization going on
  std::vector<std::int64_t> entry_ptr_;     // the lower triangle of P A Pᵀ by columns
  LargeVector<std::int64_t> entry_source_;  // as PermutedTriangle::source
  LargeVector<Index> entry_place_;          // the row of each entry inside its supernode's block
  AlignedArray<Scalar> values_;             // the blocks of L
};

}  // namespace ssolve::cholesky
