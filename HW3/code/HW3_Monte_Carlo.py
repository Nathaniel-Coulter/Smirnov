"""MATH G5010, Homework 3, Questions 8 and 9. Requires Python 3 and NumPy."""
from math import erfc, exp, log, sqrt
from time import perf_counter, process_time

import numpy as np

SPOT, RATE, VOL, YEARS = 50.0, 0.04, 0.20, 1.0
STEPS, BATCH, SEED = 250, 1000, 2026
STRIKES = (50.0, 51.0)
COUNTS = (20_000, 40_000, 60_000, 10_000_000)
DT = YEARS / STEPS
DRIFT = (RATE - VOL**2 / 2) * DT
SCALE = VOL * sqrt(DT)
DISCOUNT = exp(-RATE * YEARS)


def cdf(x):
    return 0.5 * erfc(-x / sqrt(2.0))


def black_scholes(k):
    d1 = (log(SPOT / k) + (RATE + VOL**2 / 2) * YEARS) / (VOL * sqrt(YEARS))
    d2 = d1 - VOL * sqrt(YEARS)
    return SPOT * cdf(d1) - k * DISCOUNT * cdf(d2)


def paths(z):
    """Transform a batch of independent normal shocks into 250 stock prices per row."""
    z *= SCALE
    z += DRIFT
    np.exp(z, out=z)
    np.cumprod(z, axis=1, out=z)
    z *= SPOT
    return z


def payoff(s, k):
    return DISCOUNT * np.maximum(s - k, 0.0)


def simulate(seed=SEED, counts=COUNTS):
    rng = np.random.Generator(np.random.PCG64(seed))
    sums = [0.0, 0.0]
    squares = [0.0, 0.0]
    results = []
    done = 0
    buffer = np.empty((BATCH, STEPS), dtype=np.float64)
    for n in counts:
        while done < n:
            size = min(BATCH, n - done)
            z = buffer[:size]
            rng.standard_normal(out=z)
            terminal = paths(z)[:, -1]
            for j, k in enumerate(STRIKES):
                p = payoff(terminal, k)
                sums[j] += p.sum()
                squares[j] += (p * p).sum()
            done += size
        for j, k in enumerate(STRIKES):
            price = sums[j] / n
            variance = (squares[j] - sums[j] * price) / (n - 1)
            results.append((n, k, price, sqrt(variance / n)))
    return results


def tests():
    np.testing.assert_allclose([black_scholes(k) for k in STRIKES],
                               [4.962526858637219, 4.462856677501851], atol=1e-12, rtol=0)
    np.testing.assert_allclose(payoff(np.array([49., 55.]), 51), [0, 4 * exp(-0.04)])
    z = np.repeat(np.array([[-0.1], [0.0], [0.1]]), STEPS, axis=1)
    expected = 50 * np.exp(0.02 + 0.20 * np.sqrt(250.0) * z[:, 0])
    np.testing.assert_allclose(paths(z)[:, -1], expected, atol=1e-10, rtol=0)
    # Reproduce the saved Excel run in Pricing!J8:J13, separate from timing.
    reference = [4.973125205122067, 4.939820289192170, 4.912720762817790,
                 4.475248111235010, 4.439827514625305, 4.415090109256856]
    replay = simulate(seed=5010, counts=COUNTS[:3])
    actual = [price for n, k, price, se in sorted(replay, key=lambda x: (x[1], x[0]))]
    np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-11)


if __name__ == "__main__":
    tests()
    print("Python tests passed, including all six saved Excel prices.", flush=True)
    print("Benchmark seed 2026, NumPy PCG64, 250 steps.", flush=True)
    cpu = process_time()
    start = perf_counter()
    rows = simulate()
    elapsed = perf_counter() - start
    cpu_time = process_time() - cpu
    print("paths,strike,estimate,std_error,black_scholes,mc_minus_bs")
    for n, k, price, se in rows:
        bs = black_scholes(k)
        print(f"{n},{k:.0f},{price:.10f},{se:.10f},{bs:.10f},{price-bs:.10f}")
    print(f"wall_seconds={elapsed:.10f}\ncpu_seconds={cpu_time:.10f}")
