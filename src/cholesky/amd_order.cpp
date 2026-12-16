// The quotient graph of the paper. Eliminating a variable p connects all its neighbours to each other. That
// clique is not stored edge by edge but as one "element" p with the list of its variables, L(p). So every
// live variable i has two short lists, kept one after the other in `lists`:
//
//   E(i)  the elements i belongs to      elements[i] entries from start[i]
//   A(i)  the variables it is still directly connected to      the rest of its length[i] entries
//
// and its neighbours are A(i) ∪ all L(e) for e in E(i). An element only has its variables L(e).
//
// Four ideas make it fast:
//   - element absorption: when p is eliminated, every element of E(p) becomes part of p and disappears;
//   - approximate degrees: the size of the union above is bounded by a sum, d(i) below, where |L(e) \ L(p)|
//     is found for all needed e in one pass;
//   - indistinguishable variables: two variables with equal lists stay equal, so they become one
//     "supervariable" with a weight. They are found by comparing variables with equal hashes;
//   - mass elimination: a variable left with no neighbours outside L(p) can be eliminated with p.
//
// Halo vertices are variables like the others, except that they are never in a degree list, are not eliminated with
// a pivot and only merge with each other.
#include "amd_order.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "symbolic.hpp"

namespace ssolve::cholesky {

namespace {

constexpr Index kNone = -1;

class MinimumDegree {
 public:
  MinimumDegree(const Graph& graph, Index halo)
      : MinimumDegree(graph, graph.size(), halo,
                      std::accumulate(graph.weight.begin(), graph.weight.end(), Index{0})) {}

  std::vector<Index> run() {
    set_dense_rows_aside();
    std::vector<Index> pivots;
    while (eliminated_ < active_) {
      const Index pivot = take_smallest_degree();
      eliminate(pivot);
      pivots.push_back(pivot);
    }
    // An element absorbed by a later pivot has all its remaining variables in that pivot's element. So it only
    // has to come before it, and any order that keeps children before parents in this tree has the same fill.
    std::vector<Index> step(static_cast<std::size_t>(n_), kNone), parent(pivots.size());
    for (std::size_t k = 0; k < pivots.size(); ++k) step[pivots[k]] = static_cast<Index>(k);
    for (std::size_t k = 0; k < pivots.size(); ++k) {
      const Index into = absorbed_by_[pivots[k]];
      parent[k] = into == kNone ? kNone : step[into];
    }
    std::vector<Index> order;
    order.reserve(static_cast<std::size_t>(n_));
    for (const Index k : postorder(parent)) {
      for (Index i = pivots[k]; i != kNone; i = member_next_[i]) order.push_back(i);
    }
    order.insert(order.end(), dense_.begin(), dense_.end());
    return order;
  }

 private:
  MinimumDegree(const Graph& graph, Index n, Index halo, Index rows)
      : n_(n), inner_(n - halo), rows_(rows), start_(graph.ptr.begin(), graph.ptr.end() - 1), length_(n, 0),
        elements_(n, 0), weight_(graph.weight), degree_(n, 0), seen_(n, 1),
        bucket_(static_cast<std::size_t>(rows) + 1, kNone),
        next_(n, kNone), previous_(n, kNone), hash_head_(n, kNone), member_next_(n, kNone), member_last_(n),
        is_list_owner_(n, 1), absorbed_by_(n, kNone) {
    // A new element needs up to n free entries, and the live lists never outgrow the original ones: each new
    // element replaces lists at least as long. So n spare entries always suffice after compacting, and some
    // more keep compactions rare.
    const std::int64_t total = graph.entries();
    lists_.reserve(static_cast<std::size_t>(total + total / 5 + n_ + 1));
    lists_ = graph.adj;
    lists_.resize(static_cast<std::size_t>(total + total / 5 + n_ + 1));
    free_ = total;
    for (Index i = 0; i < n_; ++i) {
      length_[i] = static_cast<Index>(graph.ptr[i + 1] - graph.ptr[i]);
      for (std::int64_t k = graph.ptr[i]; k < graph.ptr[i + 1]; ++k) degree_[i] += weight_[graph.adj[k]];
      member_last_[i] = i;
    }
  }

  // A row connected to a large part of the matrix slows every step down and changes little in the order, so
  // it goes last, as the paper suggests.
  void set_dense_rows_aside() {
    const double limit = std::max(16.0, 10.0 * std::sqrt(static_cast<double>(rows_)));
    halo_rows_ = std::accumulate(weight_.begin() + inner_, weight_.end(), Index{0});
    active_ = rows_ - halo_rows_;
    for (Index i = 0; i < inner_; ++i) {
      if (degree_[i] > limit) {
        active_ -= weight_[i];
        weight_[i] = 0;
        is_list_owner_[i] = 0;
        dense_.push_back(i);
      } else {
        link(i);
      }
    }
  }

  // Variables of equal degree form a doubly linked list. Those of the halo are in none.
  void link(Index i) {
    if (i >= inner_) return;
    const Index d = degree_[i];
    next_[i] = bucket_[d];
    previous_[i] = kNone;
    if (bucket_[d] != kNone) previous_[bucket_[d]] = i;
    bucket_[d] = i;
    smallest_ = std::min(smallest_, d);
  }
  void unlink(Index i) {
    if (i >= inner_) return;
    if (previous_[i] != kNone) {
      next_[previous_[i]] = next_[i];
    } else {
      bucket_[degree_[i]] = next_[i];
    }
    if (next_[i] != kNone) previous_[next_[i]] = previous_[i];
  }
  Index take_smallest_degree() {
    while (bucket_[smallest_] == kNone) ++smallest_;
    const Index pivot = bucket_[smallest_];
    unlink(pivot);
    return pivot;
  }

  // i's original rows join those represented by `into`.
  void merge(Index i, Index into) {
    member_next_[member_last_[into]] = i;
    member_last_[into] = member_last_[i];
    weight_[i] = 0;
    is_list_owner_[i] = 0;
  }

  void absorb_element(Index e, Index pivot) {
    is_list_owner_[e] = 0;
    seen_[e] = 0;
    absorbed_by_[e] = pivot;
  }

  // Moves the live lists to the front. The first entry of each is swapped with a negative marker naming its
  // owner, so one pass over the array finds the lists in memory order.
  void compact() {
    for (Index i = 0; i < n_; ++i) {
      if (is_list_owner_[i] == 0 || length_[i] == 0) continue;
      const std::int64_t first = start_[i];
      start_[i] = lists_[first];
      lists_[first] = -i - 1;
    }
    std::int64_t to = 0;
    for (std::int64_t from = 0; from < free_;) {
      const Index marker = lists_[from++];
      if (marker >= 0) continue;
      const Index owner = -marker - 1;
      lists_[to] = static_cast<Index>(start_[owner]);
      start_[owner] = to++;
      for (Index k = 1; k < length_[owner]; ++k) lists_[to++] = lists_[from++];
    }
    free_ = to;
  }

  // Adds the variable to L(pivot) unless it is there already or gone. A negative weight marks members.
  void collect(Index i, std::int64_t& to) {
    const Index w = weight_[i];
    if (w <= 0) return;
    unlink(i);
    weight_[i] = -w;
    element_weight_ += w;
    lists_[to++] = i;
  }

  // Turns the pivot into an element: L(pivot) = (A(pivot) ∪ all L(e)) \ {pivot}.
  void build_element(Index pivot) {
    element_weight_ = 0;
    weight_[pivot] = -weight_[pivot];
    if (elements_[pivot] == 0) {
      std::int64_t to = start_[pivot];
      const std::int64_t end = to + length_[pivot];
      for (std::int64_t k = to; k < end; ++k) collect(lists_[k], to);
      length_[pivot] = static_cast<Index>(to - start_[pivot]);
    } else {
      const Index longest = std::min(n_, active_ - eliminated_ + halo_rows_);  // that L(pivot) can be
      if (free_ + longest > static_cast<std::int64_t>(lists_.size())) compact();
      const std::int64_t first = free_;
      std::int64_t to = first;
      const std::int64_t own = start_[pivot];
      for (std::int64_t k = own; k < own + elements_[pivot]; ++k) {
        const Index e = lists_[k];
        for (std::int64_t m = start_[e]; m < start_[e] + length_[e]; ++m) collect(lists_[m], to);
        absorb_element(e, pivot);
      }
      for (std::int64_t k = own + elements_[pivot]; k < own + length_[pivot]; ++k) collect(lists_[k], to);
      start_[pivot] = first;
      length_[pivot] = static_cast<Index>(to - first);
      free_ = to;
      grew_ = true;
    }
    elements_[pivot] = 0;
  }

  // After this pass seen_[e] - stamp_ = |L(e) \ L(pivot)| for every element next to a member of L(pivot).
  void measure_neighbours(std::int64_t first, std::int64_t last) {
    for (std::int64_t k = first; k < last; ++k) {
      const Index i = lists_[k];
      const std::int64_t w = -weight_[i];
      for (std::int64_t m = start_[i]; m < start_[i] + elements_[i]; ++m) {
        const Index e = lists_[m];
        if (seen_[e] >= stamp_) {
          seen_[e] -= w;
        } else if (seen_[e] != 0) {
          seen_[e] = degree_[e] + stamp_ - w;
        }
      }
    }
  }

  // Removes what the pivot made redundant from i's lists, puts the pivot first in E(i), and computes the part
  // of the degree bound that lies outside L(pivot). Returns false if i was eliminated with the pivot.
  bool update_variable(Index i, Index pivot) {
    const std::int64_t first = start_[i];
    const std::int64_t end = first + length_[i];
    const std::int64_t elements_end = first + elements_[i];
    std::int64_t to = first;
    std::int64_t outside = 0;
    std::uint64_t hash = static_cast<std::uint64_t>(pivot);
    for (std::int64_t k = first; k < elements_end; ++k) {
      const Index e = lists_[k];
      if (seen_[e] == 0) continue;
      const std::int64_t beyond = seen_[e] - stamp_;
      if (beyond == 0) {
        absorb_element(e, pivot);  // L(e) lies inside L(pivot)
        continue;
      }
      outside += beyond;
      hash += static_cast<std::uint64_t>(e);
      lists_[to++] = e;
    }
    const std::int64_t variables = to;
    for (std::int64_t k = elements_end; k < end; ++k) {
      const Index j = lists_[k];
      if (weight_[j] <= 0) continue;  // gone, or in L(pivot)
      outside += weight_[j];
      hash += static_cast<std::uint64_t>(j);
      lists_[to++] = j;
    }
    if (outside == 0 && i < inner_) {
      const Index w = -weight_[i];
      element_weight_ -= w;
      eliminated_ += w;
      merge(i, pivot);
      return false;
    }
    // At least one entry went away, the pivot itself or an element it absorbed, so there is room for it.
    lists_[to] = lists_[variables];
    lists_[variables] = lists_[first];
    lists_[first] = pivot;
    elements_[i] = static_cast<Index>(variables - first) + 1;
    length_[i] = static_cast<Index>(to - first) + 1;
    degree_[i] = static_cast<Index>(std::min<std::int64_t>(degree_[i], outside));

    const Index slot = static_cast<Index>(hash % static_cast<std::uint64_t>(n_));
    previous_[i] = slot;
    next_[i] = hash_head_[slot];
    hash_head_[slot] = i;
    return true;
  }

  // Merges the variables of one hash slot that have exactly the same lists. All of them have the pivot first.
  void merge_equal_variables(Index slot) {
    Index i = hash_head_[slot];
    hash_head_[slot] = kNone;
    for (; i != kNone && next_[i] != kNone; i = next_[i]) {
      for (std::int64_t k = start_[i] + 1; k < start_[i] + length_[i]; ++k) seen_[lists_[k]] = stamp_;
      Index before = i;
      for (Index j = next_[i]; j != kNone; j = next_[j]) {
        bool equal = length_[j] == length_[i] && elements_[j] == elements_[i] && (j < inner_) == (i < inner_);
        for (std::int64_t k = start_[j] + 1; equal && k < start_[j] + length_[j]; ++k) {
          equal = seen_[lists_[k]] == stamp_;
        }
        if (equal) {
          weight_[i] += weight_[j];
          merge(j, i);
          next_[before] = next_[j];
        } else {
          before = j;
        }
      }
      ++stamp_;
    }
  }

  void eliminate(Index pivot) {
    const Index pivot_weight = weight_[pivot];
    eliminated_ += pivot_weight;
    grew_ = false;
    build_element(pivot);
    const std::int64_t first = start_[pivot];
    const std::int64_t last = first + length_[pivot];

    measure_neighbours(first, last);
    for (std::int64_t k = first; k < last; ++k) update_variable(lists_[k], pivot);
    stamp_ += static_cast<std::int64_t>(rows_) + 1;  // above every value measure_neighbours can have left
    for (std::int64_t k = first; k < last; ++k) {
      const Index i = lists_[k];
      if (weight_[i] < 0 && hash_head_[previous_[i]] != kNone) merge_equal_variables(previous_[i]);
    }

    const Index remaining = active_ - eliminated_ + halo_rows_;
    std::int64_t to = first;
    for (std::int64_t k = first; k < last; ++k) {
      const Index i = lists_[k];
      if (weight_[i] == 0) continue;
      const Index w = -weight_[i];
      weight_[i] = w;
      const std::int64_t bound = static_cast<std::int64_t>(degree_[i]) + element_weight_ - w;
      degree_[i] = static_cast<Index>(std::min<std::int64_t>(bound, remaining - w));
      link(i);
      lists_[to++] = i;
    }
    length_[pivot] = static_cast<Index>(to - first);
    degree_[pivot] = element_weight_;
    weight_[pivot] = 0;
    if (grew_) free_ = to;
    if (to == first) absorb_element(pivot, kNone);  // nothing is left next to it
  }

  Index n_;                          // vertices
  Index inner_;                      // of them, those before the halo
  Index rows_;                       // the sum of their weights
  LargeVector<Index> lists_;
  std::int64_t free_ = 0;            // first unused entry of lists_
  std::vector<std::int64_t> start_;
  std::vector<Index> length_, elements_;
  std::vector<Index> weight_;        // rows a variable stands for; 0 once eliminated or merged
  std::vector<Index> degree_;        // of a variable: the bound; of an element: the weight of L(e)
  std::vector<std::int64_t> seen_;   // of an element: 0 when absorbed; otherwise see measure_neighbours
  std::int64_t stamp_ = 2;
  std::vector<Index> bucket_;        // by degree, the first variable
  std::vector<Index> next_, previous_;  // neighbours in a degree list; during elimination, in a hash slot
  std::vector<Index> hash_head_;
  std::vector<Index> member_next_, member_last_;  // the rows each variable stands for
  std::vector<char> is_list_owner_;
  std::vector<Index> absorbed_by_;   // of an element: the pivot
  std::vector<Index> dense_;
  Index halo_rows_ = 0;
  Index active_ = 0;                 // rows to eliminate that are not dense
  Index eliminated_ = 0;
  Index smallest_ = 0;
  Index element_weight_ = 0;         // weight of L(pivot)
  bool grew_ = false;                // whether L(pivot) was built at the end of lists_
};

}  // namespace

std::vector<Index> amd_order(const Graph& graph, Index halo) {
  if (graph.size() == halo) return {};
  return MinimumDegree(graph, halo).run();
}

}  // namespace ssolve::cholesky
