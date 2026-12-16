// A recording of what every thread does during a factorization. Only the pictures of the browser page use it
// (apps/cholesky_view.cpp). Without one, the factorization pays a pointer check per task.
#pragma once

#include <vector>

#include "ssolve/matrix.hpp"
#include "ssolve/threads.hpp"
#include "ssolve/timer.hpp"

namespace ssolve::cholesky {

enum class TaskKind {
  Node,      // a whole front, by one thread
  Assemble,  // part of a large front: the entries of A and the updates of the children
  Factor,    // part of its columns of L
  Update     // a tile of what finished columns change: in the columns to the right, and in what the parent gets
};

struct TraceEvent {
  Index node;  // supernode
  TaskKind kind;
  double start, end;  // seconds since the recording began
};

class Trace {
 public:
  explicit Trace(int threads) : events_(static_cast<std::size_t>(threads)), origin_(wall_seconds()) {}

  double now() const { return wall_seconds() - origin_; }
  void add(const TraceEvent& event) { events_[static_cast<std::size_t>(thread_id())].push_back(event); }
  // The events of every thread, in the order they ended.
  const std::vector<std::vector<TraceEvent>>& events() const { return events_; }

 private:
  std::vector<std::vector<TraceEvent>> events_;
  double origin_;
};

// Records the time from its construction to its destruction, if there is a recording.
class TraceScope {
 public:
  TraceScope(Trace* trace, Index node, TaskKind kind)
      : trace_(trace), node_(node), kind_(kind), start_(trace != nullptr ? trace->now() : 0.0) {}
  ~TraceScope() {
    if (trace_ != nullptr) trace_->add({node_, kind_, start_, trace_->now()});
  }
  TraceScope(const TraceScope&) = delete;
  TraceScope& operator=(const TraceScope&) = delete;

 private:
  Trace* trace_;
  Index node_;
  TaskKind kind_;
  double start_;
};

}  // namespace ssolve::cholesky
