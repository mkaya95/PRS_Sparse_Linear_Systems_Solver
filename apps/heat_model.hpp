// The temperature in a flat in winter: a practical problem for the solver, shown live on the page (tab Grijanje).
//
// The plan of the flat is a grid of small square cells, each made of one material. Heat flows between neighbours:
//
//   C dT/dt = Σ g (T_neighbour − T) + q
//
// C is the heat a cell stores, g how well the two cells conduct, q what a heater gives. One step of implicit Euler
// turns this into a sparse symmetric positive definite system, (C/dt + K) T_new = C/dt T_old + q, one unknown per
// cell. Each phase of the solver has its part here:
//
//   analysis       once, because the pattern depends only on the size of the grid
//   factorization  when the plan changes: a window opens, somebody draws a wall
//   solve          in every step
//
// It is a model of one floor, not a flow simulation. Air moves heat mostly by mixing, which is a conductivity much
// higher than that of still air. Flats above and below are equally warm, so nothing passes through floor and ceiling.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "ssolve/cholesky.hpp"
#include "ssolve/lower_csc.hpp"
#include "ssolve/threads.hpp"
#include "ssolve/timer.hpp"

namespace heat {

using ssolve::Index;

constexpr double kHeight = 2.5;    // m, from floor to ceiling
constexpr double kStep = 20.0;     // s, one step of time
constexpr double kComfort = 1.5;   // °C around the target still count as comfortable
constexpr Index kLargest = 1 << 20;  // cells

// The letters of a plan.
constexpr char kOutside = '.', kAir = 'a', kOuterWall = 'w', kInnerWall = 'i', kWindow = 'g', kOpenWindow = 'G',
               kDoor = 'd';

struct Substance {
  double conductivity;  // W/(m·K)
  double capacity;      // J/(m³·K)
};

// A window and an outer wall are 30 cm deep, so 0.39 W/(m·K) is a window of 1.3 W/(m²·K). Through 1 m of open window
// go about 200 m³ of air per hour, which carries 67 W/K: 8 W/(m·K) over that depth.
inline Substance substance(char letter, double outer_wall) {
  switch (letter) {
    case kAir: return {60.0, 1200.0};
    case kOuterWall: return {outer_wall, 1.2e6};
    case kInnerWall: return {0.5, 1.2e6};
    case kWindow: return {0.39, 1.0e4};
    case kOpenWindow: return {8.0, 1200.0};
    case kDoor: return {0.15, 6.0e5};
    default: throw std::runtime_error(std::string("unknown material: ") + letter);
  }
}

// A rectangle in metres from the top left corner. Its power goes to the air cells whose centre it covers.
struct Heater {
  double x = 0.0, y = 0.0, width = 0.0, height = 0.0;
  double watts = 0.0;
};

struct Climate {
  double outside = 0.0;  // °C
  double target = 21.0;  // what the thermostat keeps, as the mean over the flat
};

struct Comfort {
  double mean = 0.0;         // °C
  double comfortable = 0.0;  // the share of the floor within kComfort of the target
  double spread = 0.0;       // °C, root mean square distance from the target
  double watts = 0.0;        // what the heaters give
};

class Flat {
 public:
  // Seconds spent in each phase by the last call that needed it.
  double analyze_s = 0.0, factor_s = 0.0, solve_s = 0.0;

  Index size() const { return a_.n; }
  std::int64_t factor_entries() const { return steps_.stats().nnz_l; }
  const std::vector<double>& temperature() const { return now_; }

  // plan holds nx·ny letters, row by row. The outermost cells must be outside, which also makes the matrix regular.
  // Returns true if the size is new, so that the analysis had to be done and the temperature starts again.
  bool set_plan(int nx, int ny, double cell, const std::string& plan, double outer_wall) {
    if (nx < 3 || ny < 3 || ny > kLargest / nx) throw std::runtime_error("unsupported size of the plan");
    if (!(cell > 0.0) || !(outer_wall > 0.0)) throw std::runtime_error("sizes and conductivities must be positive");
    if (plan.size() != static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny)) {
      throw std::runtime_error("the plan does not have one letter per cell");
    }
    for (int y = 0; y < ny; ++y) {
      for (int x = 0; x < nx; x += (y == 0 || y == ny - 1) ? 1 : nx - 1) {
        if (plan[at(x, y, nx)] != kOutside) throw std::runtime_error("the edge of the plan must be outside");
      }
    }
    std::vector<Substance> made(plan.size());
    for (std::size_t i = 0; i < plan.size(); ++i) {
      if (plan[i] != kOutside) made[i] = substance(plan[i], outer_wall);
    }
    const bool fresh = nx != nx_ || ny != ny_;
    nx_ = nx;
    ny_ = ny;
    cell_ = cell;
    plan_ = plan;
    if (fresh) {
      make_pattern();
      now_.assign(plan.size(), 0.0);
    }
    fill(made);
    steady_ready_ = false;
    if (fresh) {
      ssolve::CholeskyOptions options;
      options.parallel = ssolve::max_threads() > 1;
      const double start = ssolve::wall_seconds();
      steps_.analyze(a_, options);
      analyze_s = ssolve::wall_seconds() - start;
      still_.analyze(a_, options);
    }
    factorize(steps_, true);
    return fresh;
  }

  void reset(double celsius) { std::fill(now_.begin(), now_.end(), celsius); }

  // One step of kStep seconds. The thermostat lowers the power over the last degree below the target.
  Comfort step(const std::vector<Heater>& heaters, const Climate& climate) {
    const double mean = rate(now_, climate).mean;
    const double share = std::clamp(climate.target + 0.5 - mean, 0.0, 1.0);
    double watts = 0.0;
    gains(heaters, rhs_, &watts);
    for (std::size_t i = 0; i < rhs_.size(); ++i) {
      rhs_[i] = plan_[i] == kOutside ? climate.outside
                                     : share * rhs_[i] + stored_[i] * now_[i] + leak_[i] * climate.outside;
    }
    solve(steps_, rhs_, now_);
    Comfort result = rate(now_, climate);
    result.watts = share * watts;
    return result;
  }

  // How good the flat gets with these heaters once nothing changes any more. The temperature above outside is
  // proportional to the power, so one solve with full power also tells which part of it reaches the target.
  Comfort settled(const std::vector<Heater>& heaters, const Climate& climate, std::vector<double>* field = nullptr) {
    if (!steady_ready_) {
      factorize(still_, false);
      steady_ready_ = true;
    }
    double watts = 0.0;
    gains(heaters, rhs_, &watts);
    warmer_.resize(rhs_.size());
    solve(still_, rhs_, warmer_);
    const double above = rate(warmer_, {0.0, 0.0}).mean;
    const double share = above > 0.0 ? std::clamp((climate.target - climate.outside) / above, 0.0, 1.0) : 0.0;
    for (double& t : warmer_) t = climate.outside + share * t;
    Comfort result = rate(warmer_, climate);
    result.watts = share * watts;
    if (field) *field = warmer_;
    return result;
  }

  // True if the whole rectangle is air.
  bool is_free(const Heater& heater) const {
    bool free = true, any = false;
    for_cells(heater, [&](std::size_t i) {
      any = true;
      free = free && plan_[i] == kAir;
    });
    return any && free;
  }

 private:
  static std::size_t at(int x, int y, int nx) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(nx) + static_cast<std::size_t>(x);
  }

  // Column i holds the cell itself, its right neighbour and the one below.
  void make_pattern() {
    const std::size_t n = plan_.size();
    const std::size_t entries = 3 * n - static_cast<std::size_t>(nx_) - static_cast<std::size_t>(ny_);
    a_.n = static_cast<Index>(n);
    a_.col_ptr = ssolve::AlignedArray<std::int64_t>(n + 1);
    a_.row = ssolve::AlignedArray<Index>(entries);
    a_.val = ssolve::AlignedArray<double>(entries);
    std::size_t k = 0;
    for (int y = 0; y < ny_; ++y) {
      for (int x = 0; x < nx_; ++x) {
        const std::size_t i = at(x, y, nx_);
        a_.col_ptr[i] = static_cast<std::int64_t>(k);
        a_.row[k++] = static_cast<Index>(i);
        if (x + 1 < nx_) a_.row[k++] = static_cast<Index>(i + 1);
        if (y + 1 < ny_) a_.row[k++] = static_cast<Index>(i) + nx_;
      }
    }
    a_.col_ptr[n] = static_cast<std::int64_t>(k);
  }

  // The conduction between neighbours, per metre of height. A cell outside has a known temperature: its row only says
  // T = outside, and what it gives to its neighbours moves to their right-hand side (leak_).
  void fill(const std::vector<Substance>& made) {
    const std::size_t n = plan_.size();
    conducts_.assign(n, 0.0);
    leak_.assign(n, 0.0);
    stored_.assign(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      if (plan_[i] != kOutside) stored_[i] = made[i].capacity * cell_ * cell_ / kStep;
      for (std::int64_t k = a_.col_ptr[i] + 1; k < a_.col_ptr[i + 1]; ++k) {
        const std::size_t j = static_cast<std::size_t>(a_.row[k]);
        const bool here = plan_[i] != kOutside, there = plan_[j] != kOutside;
        a_.val[k] = 0.0;
        if (!here && !there) continue;
        // Half a cell of each material, one after the other. The air outside takes the heat away at once.
        const double resistance = (here ? 0.5 / made[i].conductivity : 0.0) + (there ? 0.5 / made[j].conductivity : 0.0);
        const double g = 1.0 / resistance;
        if (here && there) a_.val[k] = -g;
        else leak_[here ? i : j] += g;
        if (here) conducts_[i] += g;
        if (there) conducts_[j] += g;
      }
    }
  }

  void factorize(ssolve::Cholesky<double>& solver, bool with_time) {
    for (std::size_t i = 0; i < plan_.size(); ++i) {
      a_.val[a_.col_ptr[i]] = plan_[i] == kOutside ? 1.0 : conducts_[i] + (with_time ? stored_[i] : 0.0);
    }
    const double start = ssolve::wall_seconds();
    solver.factorize(a_);
    factor_s = ssolve::wall_seconds() - start;
  }

  void solve(const ssolve::Cholesky<double>& solver, const std::vector<double>& b, std::vector<double>& x) {
    const double start = ssolve::wall_seconds();
    solver.solve(b.data(), x.data());
    solve_s = ssolve::wall_seconds() - start;
  }

  template <class Visit>
  void for_cells(const Heater& heater, Visit visit) const {
    const auto first = [&](double from, int count) {
      return static_cast<int>(std::clamp(std::ceil(from / cell_ - 0.5), 0.0, static_cast<double>(count)));
    };
    const int x0 = first(heater.x, nx_), x1 = first(heater.x + heater.width, nx_);
    const int y0 = first(heater.y, ny_), y1 = first(heater.y + heater.height, ny_);
    for (int y = y0; y < y1; ++y) {
      for (int x = x0; x < x1; ++x) visit(at(x, y, nx_));
    }
  }

  // What the heaters give to every cell at full power, per metre of height. A heater without air around it gives none.
  void gains(const std::vector<Heater>& heaters, std::vector<double>& q, double* watts) const {
    q.assign(plan_.size(), 0.0);
    *watts = 0.0;
    for (const Heater& heater : heaters) {
      std::size_t cells = 0;
      for_cells(heater, [&](std::size_t i) { cells += plan_[i] == kAir; });
      if (cells == 0) continue;
      const double each = heater.watts / kHeight / static_cast<double>(cells);
      for_cells(heater, [&](std::size_t i) {
        if (plan_[i] == kAir) q[i] += each;
      });
      *watts += heater.watts;
    }
  }

  Comfort rate(const std::vector<double>& t, const Climate& climate) const {
    Comfort result;
    std::size_t cells = 0, good = 0;
    double sum = 0.0, squares = 0.0;
    for (std::size_t i = 0; i < t.size(); ++i) {
      if (plan_[i] != kAir) continue;
      const double off = t[i] - climate.target;
      ++cells;
      sum += t[i];
      squares += off * off;
      good += std::abs(off) <= kComfort;
    }
    if (cells == 0) return result;
    const double count = static_cast<double>(cells);
    result.mean = sum / count;
    result.comfortable = static_cast<double>(good) / count;
    result.spread = std::sqrt(squares / count);
    return result;
  }

  int nx_ = 0, ny_ = 0;
  double cell_ = 0.0;
  std::string plan_;
  ssolve::LowerCsc<double> a_;
  std::vector<double> conducts_;  // Σ g of every cell
  std::vector<double> leak_;      // the part of it towards cells outside
  std::vector<double> stored_;    // C / dt
  std::vector<double> now_, rhs_, warmer_;
  ssolve::Cholesky<double> steps_;  // C/dt + K
  ssolve::Cholesky<double> still_;  // K alone, for the settled temperature
  bool steady_ready_ = false;
};

}  // namespace heat
