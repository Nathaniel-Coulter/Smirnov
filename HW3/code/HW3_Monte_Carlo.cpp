// MATH G5010, Homework 3, Questions 8 and 9. Standard C++17.
// g++ -O3 -march=native -std=c++17 HW3_Monte_Carlo.cpp -o mc
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

constexpr double spot = 50.0, rate = 0.04, vol = 0.20, years = 1.0;
constexpr int steps = 250;
constexpr double dt = years / steps;
constexpr double drift = (rate - 0.5 * vol * vol) * dt;
const double scale = vol * std::sqrt(dt), discount = std::exp(-rate * years);
constexpr std::array<double, 2> strikes{50.0, 51.0};
constexpr std::array<int, 4> counts{20000, 40000, 60000, 10000000};
constexpr unsigned seed = 2026;

double cdf(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

double black_scholes(double k) {
    double d1 = (std::log(spot / k) + (rate + vol * vol / 2) * years)
                / (vol * std::sqrt(years));
    double d2 = d1 - vol * std::sqrt(years);
    return spot * cdf(d1) - k * discount * cdf(d2);
}

// Keep only the current price, applying all 250 exact GBM updates.
template<class Draw>
double terminal(Draw& draw) {
    double s = spot;
    for (int j = 0; j < steps; ++j)
        s *= std::exp(drift + scale * draw());
    return s;
}

double payoff(double s, double k) {
    return discount * std::max(s - k, 0.0);
}

struct Result { int n; double k, price, se; };

std::vector<Result> simulate() {
    std::mt19937_64 engine(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    auto draw = [&]() { return normal(engine); };
    std::array<double, 2> sum{}, squares{};
    std::vector<Result> results;
    int done = 0;
    for (int n : counts) {
        for (; done < n; ++done) {
            double s = terminal(draw);
            for (int i = 0; i < 2; ++i) {
                double p = payoff(s, strikes[i]);
                sum[i] += p;
                squares[i] += p * p;
            }
        }
        for (int i = 0; i < 2; ++i) {
            double mean = sum[i] / n;
            double variance = (squares[i] - sum[i] * mean) / (n - 1);
            results.push_back({n, strikes[i], mean, std::sqrt(variance / n)});
        }
    }
    return results;
}

void tests() {
    auto check = [](double x, double expected) {
        if (!(std::abs(x - expected) < 1e-10))
            throw std::runtime_error("Numerical test failed");
    };
    check(black_scholes(50), 4.962526858637219);
    check(black_scholes(51), 4.462856677501851);
    check(payoff(49, 50), 0);
    check(payoff(55, 51), 4 * std::exp(-0.04));
    for (double z : {-0.1, 0.0, 0.1}) {
        int calls = 0;
        auto draw = [&](){ ++calls; return z; };
        check(terminal(draw), 50 * std::exp(0.02 + 0.20 * std::sqrt(250.0) * z));
        check(calls, 250);
    }
}

int main() {
    tests();
    std::cout << "C++ tests passed. Seed 2026, mt19937_64, 250 steps.\n" << std::flush;
    using Clock = std::chrono::steady_clock;
    auto cpu = std::clock();
    auto start = Clock::now();
    const auto results = simulate();
    double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    double cpu_time = double(std::clock() - cpu) / CLOCKS_PER_SEC;
    std::cout << "paths,strike,estimate,std_error,black_scholes,mc_minus_bs\n"
              << std::fixed << std::setprecision(10);
    for (const auto& row : results) {
        double bs = black_scholes(row.k);
        std::cout << row.n << ',' << int(row.k) << ',' << row.price << ','
                  << row.se << ',' << bs << ',' << row.price - bs << '\n';
    }
    std::cout << "wall_seconds=" << elapsed << "\ncpu_seconds=" << cpu_time << '\n';
}
