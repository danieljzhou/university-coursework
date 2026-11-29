"""
Lab Report 2 Question 1 - Daniel Zhou
Calculating the period T of a particle on a spring, with an initial position
x_0, mass m = 1kg, and spring constant k = 12 N/m

a) Use Gaussian Quadrature to calculate T for N = 8 and N = 16 for x_0 = 1cm,
and estimate the fractional error

b) For each integration in a), plot the integrand values and weighted values
at each sampling point

c) For N = 16, plot T as a function of x_0, for 1m < x_0 < 10x_c. Calculate
x_c with the formula x_c = c * sqrt(m/k), where c is the speed of light
"""

import numpy as np
from scipy import constants
import matplotlib.pyplot as plt

# Constants
c = constants.c
k = 12
m = 1

# 1/g(x)
def integrand(x, x0):
    spring_force = k * (x0 ** 2 - x ** 2)
    denominator = spring_force * (2 * m * c ** 2 + 0.5 * spring_force)
    numerator = 2 * (m * c ** 2 + 0.5 * spring_force) ** 2
    return (1 / c) * np.sqrt(numerator / denominator)


def gaussxw(N, a, b):
    """
    Compute the nodes and weights for Gauss-Legendre quadrature
    on the interval [a, b].
    """
    # Initial approximation to roots of the Legendre polynomial
    z = np.linspace(3, 4 * N - 1, N) / (4 * N + 2)
    x = np.cos(np.pi * z + 1 / (8 * N * N * np.tan(z)))

    # Find roots using Newton's method
    epsilon = 1e-15
    delta = 1.0
    while delta > epsilon:
        p0 = np.ones(N, float)
        p1 = np.copy(x)
        for k in range(1, N):
            p0, p1 = p1, ((2*k+1)*x*p1 - k*p0) / (k+1)
        dp = (N+1)*(p0 - x*p1) / (1 - x*x)
        dx = p1 / dp
        x = x - dx   # note: textbook code had `x = dx` but that's a bug!
        delta = np.max(np.abs(dx))

    # Calculate the weights
    w = 2*(N+1)*(N+1) / (N*N*(1 - x*x)*dp*dp)
    return 0.5*(b-a)*x + 0.5*(b+a), 0.5*(b-a)*w


def gauss_integrate(func, N, a, b):
    """
    Integrates `func` from `a` to `b` using N-point Gaussian quadrature.
    """
    # Get the nodes (x) and weights (w) for the interval [a, b]
    x, w = gaussxw(N, a, b)

    # Evaluate the function at all nodes at once (assuming func works with numpy arrays)
    f_values = func(x)

    # Calculate the weighted sum
    integral = np.sum(w * f_values)

    return integral


if __name__ == "__main__":
    # Global graphs font size
    plt.rcParams.update({'font.size': 14})
    ################
    # Part a) output
    ################
    x0 = 0.01
    T8 = 4 * gauss_integrate(lambda x : integrand(x, x0), 8, 0, x0)
    T16 = 4 * gauss_integrate(lambda x : integrand(x, x0), 16, 0, x0)
    print("N = 8:", T8)
    print("N = 16:", T16)
    print("Fractional error:", abs(T8 - T16) / T16)

    ################
    # Part b) output
    ################
    x8, w8 = gaussxw(8, 0, x0)
    integrand_values8 = 4 * integrand(x8, x0)
    x16, w16 = gaussxw(16, 0, x0)
    integrand_values16 = 4 * integrand(x16, x0)

    fig1, ax1 = plt.subplots()
    ax1.scatter(x8, integrand_values8, label="N = 8: Integrand Values")
    ax1.scatter(x8, w8 * integrand_values8, label="N = 8: Weighted Values")
    ax1.scatter(x16, integrand_values16, label="N = 16: Integrand Values")
    ax1.scatter(x16, w16 * integrand_values16, label="N = 16: Weighted Values")
    ax1.set_title("Integrand and Weighted Values (s/m) vs. Sample Points (m)")
    ax1.set_xlabel("Sample Points (m)")
    ax1.set_ylabel(r"Integrand Values (s/m)")
    ax1.set_yscale("log")
    ax1.legend(loc="upper left")

    ################
    # Part c) output
    ################
    xc = c * np.sqrt(m / k)
    x0_vals = np.linspace(1, 10 * xc, 100)
    fig2, ax2 = plt.subplots()
    T_vals = []
    for x0 in x0_vals:
        integral = 4 * gauss_integrate(lambda x : integrand(x, x0), 16, 0, x0)
        T_vals.append(integral)

    ax2.scatter(x0_vals, T_vals, label="Computed Periods")
    ax2.axline((0, 2 * np.pi * np.sqrt(m / k)), slope=0, color="r", label="Classical Limit")
    ax2.axline((0, 0), slope=(4/c), color="g", label="Relativistic Limit")
    ax2.legend(loc="upper left")
    ax2.set_title("Period T (s) vs. Initial Displacement $x_0$ (m)")
    ax2.set_xlabel("Initial Displacement $x_0$ (m)")
    ax2.set_ylabel("Period T (s)")
    plt.show()

    ################
    # Part c) output
    ################
    # xc = c * np.sqrt(m / k)
    #
    # x0_vals = np.logspace(np.log10(1), np.log10(10 * xc), 100)
    #
    # T_vals = []
    # for x0 in x0_vals:
    #     integral = 4 * gauss_integrate(lambda x : integrand(x, x0), 16, 0, x0)
    #     T_vals.append(integral)
    #
    # fig2, ax2 = plt.subplots()
    # ax2.scatter(x0_vals, T_vals, label="Computed Periods", zorder=3)
    # ax2.axhline(y=2 * np.pi * np.sqrt(m / k), color="r", label="Classical Limit")
    # ax2.plot(x0_vals, 4 * x0_vals / c, color="g", label="Relativistic Limit")
    # ax2.set_xscale('log')
    # ax2.set_title("Period (s) vs. Initial Displacement (m)")
    # ax2.set_xlabel("Initial Displacement (m)")
    # ax2.set_ylabel("Period (s)")
    # ax2.legend(loc="upper left")
    #
    # plt.show()
