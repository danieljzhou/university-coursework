"""
Lab Report 1 Question 3 - Daniel Zhou
Evaluate the definite integral of f(x) = 4/(1 + x^2) from x = 0 to 1.
The exact value is pi.

b) Apply the Trapezoidal rule and Simpson's rule for N = 4 and compare
with the exact value

c) Find the value of N required to approximate the integral to within
an error of O(10^-9). For that value, find how long it takes to compute
that integral.

d) For the Trapezoidal method, find the error estimate between N = 16
and N = 32.
"""

import numpy as np
from scipy import integrate
import matplotlib.pyplot as plt
import timeit


def f(x) -> float:
    return 4 / (1 + x ** 2)


if __name__ == "__main__":
    exact_integral = np.pi
    ################
    # Part b) output
    ################
    # Num needs to be N + 1
    x = np.linspace(0, 1, num=5)
    y = f(x)
    # Trapezoidal
    integral = integrate.trapezoid(y, x)
    print("Trapezoid N = 4 value: " + str(integral))
    print("Error: " + str(abs(exact_integral - integral)) + "\n")

    # Simpson's
    integral = integrate.simpson(y, x)
    print("Simpson's N = 4 value: " + str(integral))
    print("Error: " + str(abs(exact_integral - integral)) + "\n")

    ################
    # Part c) output
    ################
    # Runs for timing integral speed
    num_runs = 100
    # Iterate N values for trapezoid
    error = 100
    N = 2
    while error > 10 ** -9:
        x = np.linspace(0, 1, num=N+1)
        y = f(x)
        integral = integrate.trapezoid(y, x)
        error = abs(exact_integral - integral)
        N *= 2
    # Fix N value since we didn't use it after the last *= 2 operation
    N = int(N / 2)
    print("Part c) trapezoid N value: " + str(N))
    total_time = timeit.timeit(stmt="integral = integrate.trapezoid(y, x)",
                               setup="import numpy as np; from scipy import "
                                     "integrate; from __main__ import x, y",
                               number=num_runs)
    print("Time taken to integrate: " + str(total_time / num_runs) + "\n")

    # Iterate N values for Simpson's
    error = 100
    N = 2
    while error > 10 ** -9:
        x = np.linspace(0, 1, num=N+1)
        y = f(x)
        integral = integrate.simpson(y, x)
        error = abs(exact_integral - integral)
        N *= 2
    # Fix N value since we didn't use it after the last *= 2 operation
    N = int(N / 2)
    print("Part c) Simpson's N value: " + str(N))
    total_time = timeit.timeit(stmt="integral = integrate.simpson(y, x)",
                               setup="import numpy as np; from scipy import "
                                     "integrate; from __main__ import x, y",
                               number=num_runs)
    print("Time taken to integrate: " + str(total_time / num_runs) + "\n")

    ################
    # Part d) output
    ################
    x = np.linspace(0, 1, num=32+1)
    y = f(x)
    integral_1 = integrate.trapezoid(y, x)
    x = np.linspace(0, 1, num=16+1)
    y = f(x)
    integral_2 = integrate.trapezoid(y, x)
    error = (integral_1 - integral_2) / 3
    print("Part d) error estimate: " + str(error))
