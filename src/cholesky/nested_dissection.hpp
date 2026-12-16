// Nested dissection ordering (A. George, SIAM J. Numer. Anal. 10(2), 1973), for large matrices.
//
// A few vertices, the separator, split the graph into two halves without an edge between them. The halves are
// ordered first, each in the same way, and the separator last: then no fill appears between the halves. On
// meshes, above all three-dimensional ones, this fills in far less than minimum degree does once the matrix is
// large, and the two halves are independent work for the threads. Pieces that are small get minimum degree.
#pragma once

#include <limits>
#include <vector>

#include "graph.hpp"

namespace ssolve::cholesky {

// order[k] is the vertex to eliminate k-th. Does not depend on the number of threads. squares_to_beat are those of an
// elimination that is already known (see Elimination). The result is empty if the first separator is so large that
// nothing better can come of it, as in a random graph.
std::vector<Index> nested_dissection_order(const Graph& graph, int threads = 1,
                                           double squares_to_beat = std::numeric_limits<double>::infinity());

// The two halves and the separator of a graph, each vertex with its part. Empty if the separator is too large to beat
// squares_to_beat.
enum Part : signed char { kLeft = 0, kRight = 1, kSeparator = 2 };
std::vector<Part> find_separator(const Graph& graph,
                                 double squares_to_beat = std::numeric_limits<double>::infinity());

}  // namespace ssolve::cholesky
