// Heats a flat for the page (tab Grijanje): reads commands from standard input until it closes, answers each with one
// line of JSON. The model is in heat_model.hpp, the page talks to it through ui/heat.py.
//
//   heat [THREADS]
//
//   plan NX NY CELL OUTER_WALL    then NX·NY letters: sets the plan (metres, W/(m·K))
//   reset CELSIUS                 the same temperature everywhere
//   step COUNT OUTSIDE TARGET K   then K lines "X Y WIDTH HEIGHT WATTS": COUNT steps of time
//   settle OUTSIDE TARGET K       the same lines: the temperature once nothing changes any more
//   try OUTSIDE TARGET K M        K heaters that stay, then M places for one more: how good each one is
//
// step and settle follow their line with the temperature of every cell: 16-bit integers, hundredths of a degree.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "heat_model.hpp"

namespace {

constexpr int kMostHeaters = 100, kMostPlaces = 2000, kMostSteps = 1000;

std::string next_line() {
  std::string line;
  if (!std::getline(std::cin, line)) throw std::runtime_error("the input ended inside a command");
  return line;
}

double checked(double value, double low, double high, const char* what) {
  if (!(value >= low && value <= high)) throw std::runtime_error(std::string(what) + " is out of range");
  return value;
}

heat::Climate read_climate(std::istream& in) {
  heat::Climate climate;
  if (!(in >> climate.outside >> climate.target)) throw std::runtime_error("expected two temperatures");
  checked(climate.outside, -60.0, 60.0, "the temperature outside");
  checked(climate.target, -60.0, 60.0, "the target");
  return climate;
}

int read_count(std::istream& in, int most, const char* what) {
  int count = -1;
  if (!(in >> count) || count < 0 || count > most) throw std::runtime_error(std::string("bad number of ") + what);
  return count;
}

std::vector<heat::Heater> read_heaters(int count) {
  std::vector<std::string> lines;  // all of them are read even if one is bad, so that the next command starts right
  for (int i = 0; i < count; ++i) lines.push_back(next_line());
  std::vector<heat::Heater> heaters;
  for (const std::string& line : lines) {
    std::istringstream in(line);
    heat::Heater h;
    if (!(in >> h.x >> h.y >> h.width >> h.height >> h.watts)) throw std::runtime_error("expected a heater");
    for (const double v : {h.x, h.y, h.width, h.height}) checked(v, 0.0, 1000.0, "a heater");
    checked(h.watts, 0.0, 1e6, "the power of a heater");
    heaters.push_back(h);
  }
  return heaters;
}

std::string field_of(const std::vector<double>& temperature) {
  std::string bytes;
  bytes.reserve(2 * temperature.size());
  for (const double t : temperature) {
    const auto v = static_cast<std::uint16_t>(static_cast<std::int16_t>(std::lround(std::clamp(100.0 * t, -32000.0, 32000.0))));
    bytes.push_back(static_cast<char>(v & 0xff));
    bytes.push_back(static_cast<char>(v >> 8));
  }
  return bytes;
}

void answer(const std::string& json, const std::string& bytes = {}) {
  std::printf("{%s%s\"bytes\": %zu}\n", json.c_str(), json.empty() ? "" : ", ", bytes.size());
  std::fwrite(bytes.data(), 1, bytes.size(), stdout);
  std::fflush(stdout);
}

std::string json_of(const heat::Comfort& c) {
  char text[160];
  std::snprintf(text, sizeof text, "\"mean\": %.4f, \"comfortable\": %.5f, \"spread\": %.5f, \"watts\": %.2f", c.mean,
                c.comfortable, c.spread, c.watts);
  return text;
}

void run(heat::Flat& flat, const std::string& line) {
  std::istringstream in(line);
  std::string command;
  in >> command;
  char text[256];
  if (command == "plan") {
    int nx = 0, ny = 0;
    double cell = 0.0, outer = 0.0;
    if (!(in >> nx >> ny >> cell >> outer) || nx < 1 || ny < 1 || ny > heat::kLargest / nx) {
      throw std::runtime_error("expected: plan NX NY CELL OUTER_WALL");
    }
    std::string plan(static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny), '\0');
    if (!std::cin.read(&plan[0], static_cast<std::streamsize>(plan.size()))) throw std::runtime_error("the plan is cut off");
    const bool fresh = flat.set_plan(nx, ny, cell, plan, outer);
    std::snprintf(text, sizeof text,
                  "\"unknowns\": %lld, \"factor_entries\": %lld, \"threads\": %d, \"fresh\": %s, \"analyze_s\": %.6g, "
                  "\"factor_s\": %.6g",
                  static_cast<long long>(flat.size()), static_cast<long long>(flat.factor_entries()),
                  ssolve::max_threads(), fresh ? "true" : "false", flat.analyze_s, flat.factor_s);
    return answer(text);
  }
  if (flat.size() == 0) throw std::runtime_error("there is no plan yet");
  if (command == "reset") {
    double celsius = 0.0;
    if (!(in >> celsius)) throw std::runtime_error("expected: reset CELSIUS");
    flat.reset(checked(celsius, -60.0, 60.0, "the temperature"));
    return answer("");
  }
  if (command == "step" || command == "settle") {
    const int steps = command == "step" ? std::max(1, read_count(in, kMostSteps, "steps")) : 0;
    const heat::Climate climate = read_climate(in);
    const std::vector<heat::Heater> heaters = read_heaters(read_count(in, kMostHeaters, "heaters"));
    heat::Comfort comfort;
    std::vector<double> field;
    double seconds = 0.0;
    for (int i = 0; i < steps; ++i) {
      comfort = flat.step(heaters, climate);
      seconds += flat.solve_s;
    }
    if (steps == 0) {
      comfort = flat.settled(heaters, climate, &field);
      seconds = flat.solve_s;
    }
    std::snprintf(text, sizeof text, "%s, \"solve_s\": %.6g", json_of(comfort).c_str(), seconds / std::max(1, steps));
    return answer(text, field_of(steps ? flat.temperature() : field));
  }
  if (command == "try") {
    const heat::Climate climate = read_climate(in);
    const int staying = read_count(in, kMostHeaters, "heaters"), count = read_count(in, kMostPlaces, "places");
    std::vector<heat::Heater> heaters = read_heaters(staying);
    const std::vector<heat::Heater> places = read_heaters(count);
    std::string scores;
    double seconds = 0.0;
    int solved = 0;
    for (const heat::Heater& place : places) {
      if (!scores.empty()) scores += ", ";
      if (!flat.is_free(place)) {
        scores += "null";
        continue;
      }
      heaters.push_back(place);
      scores += "{" + json_of(flat.settled(heaters, climate)) + "}";
      heaters.pop_back();
      seconds += flat.solve_s;
      ++solved;
    }
    std::snprintf(text, sizeof text, "\"solve_s\": %.6g, \"scores\": [", seconds / std::max(1, solved));
    return answer(text + scores + "]");
  }
  throw std::runtime_error("unknown command");
}

}  // namespace

int main(int argc, char** argv) {
  std::ios::sync_with_stdio(false);
  try {
    ssolve::set_threads(argc > 1 ? std::atoi(argv[1]) : 1);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "heat: %s\n", error.what());
    return 1;
  }
  heat::Flat flat;
  std::string line;
  while (std::getline(std::cin, line)) {
    try {
      run(flat, line);
    } catch (const std::exception& error) {
      // The messages are our own and hold no quotes or backslashes, except for a bad letter of the plan.
      std::string said = error.what();
      std::replace_if(said.begin(), said.end(), [](char c) { return c == '"' || c == '\\' || c < ' '; }, '?');
      std::printf("{\"error\": \"%s\", \"bytes\": 0}\n", said.c_str());
      std::fflush(stdout);
    }
  }
  return 0;
}
