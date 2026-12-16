// The model behind the tab Grijanje: what physics says about it, checked on small plans.
#include <string>
#include <vector>

#include "heat_model.hpp"
#include "test_util.hpp"

using heat::Climate;
using heat::Comfort;
using heat::Flat;
using heat::Heater;

namespace {

constexpr int kNx = 60, kNy = 40;
constexpr double kCell = 0.1;

// A room with walls 30 cm thick, a wall in the middle, one cell of outside around.
std::string room() {
  std::string plan(kNx * kNy, '.');
  for (int y = 1; y < kNy - 1; ++y) {
    for (int x = 1; x < kNx - 1; ++x) {
      const bool outer = x < 4 || y < 4 || x >= kNx - 4 || y >= kNy - 4;
      plan[y * kNx + x] = outer ? 'w' : x == 30 ? 'i' : 'a';
    }
  }
  return plan;
}

Flat made(const std::string& plan, double outer_wall = 0.45) {
  Flat flat;
  flat.set_plan(kNx, kNy, kCell, plan, outer_wall);
  return flat;
}

const std::vector<Heater> kHeaters = {{0.6, 1.0, 0.2, 1.0, 1500.0}, {5.0, 2.0, 0.2, 1.0, 1500.0}};

}  // namespace

TEST(without_heating_everything_stays_at_the_temperature_outside) {
  Flat flat = made(room());
  flat.reset(-5.0);
  for (int i = 0; i < 20; ++i) flat.step({}, {-5.0, 21.0});
  for (const double t : flat.temperature()) CHECK_NEAR(t, -5.0, 1e-9);
}

TEST(time_steps_end_at_the_settled_temperature) {
  Flat flat = made(room(), 2.0);
  const Climate climate{0.0, 40.0};  // a target that is never reached, so the power stays full
  std::vector<double> settled;
  const std::vector<Heater> weak = {{0.6, 1.0, 0.2, 1.0, 400.0}};
  const Comfort end = flat.settled(weak, climate, &settled);
  CHECK_NEAR(end.watts, 400.0, 1e-9);
  flat.reset(0.0);
  for (int i = 0; i < 60000; ++i) flat.step(weak, climate);
  double worst = 0.0;
  for (std::size_t i = 0; i < settled.size(); ++i) worst = std::max(worst, std::abs(settled[i] - flat.temperature()[i]));
  CHECK(worst < 0.01);
}

TEST(the_thermostat_reaches_the_target_and_gives_less_than_full_power) {
  Flat flat = made(room());
  const Comfort end = flat.settled(kHeaters, {0.0, 21.0});
  CHECK_NEAR(end.mean, 21.0, 1e-9);
  CHECK(end.watts > 0.0 && end.watts < 3000.0);
}

// One half of the room, then the other: the sum of what they do alone is what they do together.
TEST(heaters_add_up) {
  Flat flat = made(room());
  const Climate climate{0.0, 1000.0};
  std::vector<double> first, second, both;
  flat.settled({kHeaters[0]}, climate, &first);
  flat.settled({kHeaters[1]}, climate, &second);
  flat.settled(kHeaters, climate, &both);
  for (std::size_t i = 0; i < both.size(); ++i) CHECK_NEAR(both[i], first[i] + second[i], 1e-8);
}

TEST(an_open_window_and_a_thin_wall_cost_heat) {
  const Climate climate{0.0, 21.0};
  std::string plan = room();
  const double closed = made(plan).settled(kHeaters, climate).watts;
  CHECK(made(plan, 0.1).settled(kHeaters, climate).watts < 0.5 * closed);
  for (int y = 1; y < 4; ++y) {
    for (int x = 10; x < 13; ++x) plan[y * kNx + x] = 'G';
  }
  CHECK(made(plan).settled(kHeaters, climate).watts > 1.1 * closed);
}

TEST(a_new_plan_of_the_same_size_keeps_the_temperature_and_the_analysis) {
  Flat flat = made(room());
  flat.reset(15.0);
  std::string plan = room();
  plan[20 * kNx + 30] = 'a';
  CHECK(!flat.set_plan(kNx, kNy, kCell, plan, 0.45));
  CHECK_EQ(flat.temperature()[5 * kNx + 5], 15.0);
  Flat other = made(plan);
  const Climate climate{0.0, 21.0};
  std::vector<double> a, b;
  flat.settled(kHeaters, climate, &a);
  other.settled(kHeaters, climate, &b);
  for (std::size_t i = 0; i < a.size(); ++i) CHECK_EQ(a[i], b[i]);
}

TEST(a_place_is_free_only_if_all_of_it_is_air) {
  Flat flat = made(room());
  CHECK(flat.is_free({0.5, 1.0, 0.2, 1.0, 1.0}));
  CHECK(!flat.is_free({2.9, 1.0, 0.2, 1.0, 1.0}));
  CHECK(!flat.is_free({0.0, 0.0, 0.2, 0.2, 1.0}));
  CHECK(!flat.is_free({100.0, 1.0, 0.2, 0.2, 1.0}));
}

TEST(bad_plans_are_refused) {
  Flat flat;
  CHECK_THROWS_WITH(flat.set_plan(kNx, kNy, kCell, "aaa", 0.4), "one letter per cell");
  CHECK_THROWS_WITH(flat.set_plan(3, 3, kCell, std::string(9, 'a'), 0.4), "must be outside");
  std::string plan = room();
  plan[10 * kNx + 10] = '?';
  CHECK_THROWS_WITH(flat.set_plan(kNx, kNy, kCell, plan, 0.4), "unknown material");
  CHECK_THROWS_WITH(flat.set_plan(kNx, kNy, 0.0, room(), 0.4), "must be positive");
}

TEST_MAIN()
