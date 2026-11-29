"""
Lab Report 2 Question 4 - Daniel Zhou
Consider x = 1 - exp(-cx)

a) Solve for x when c = 2 using the relaxation method, and output the
iterations required for an absolute error of < 10^-6

b) Repeat a) for values of c from 0 to 3 in steps of 0.01, plotting
x as a function of c

c) Repeat a) using overrelaxation, and find through trial and error a good
value of ω (should need half as many iterations as ω = 0)
"""

import numpy as np
import matplotlib.pyplot as plt


def relaxation(c):
    accuracy = 1e-6

    x1 = 1
    error = 1

    i = 0
    while error > accuracy:
        x1, x2 = 1 - np.exp(-c * x1), x1
        error = abs((x1 - x2) / (c * np.exp(-c * x2)))
        i += 1

    return x1, i


def overrelaxation(c, omega):
    accuracy = 1e-6

    x1 = 1
    error = 1

    i = 0
    while error > accuracy:
        x1, x2 = (1 + omega) * (1 - np.exp(-c * x1)) - omega * x1, x1
        error = abs((x1 - x2) / (1 - 1/((1 + omega) * c * np.exp(-c * x2) - omega)))
        i += 1

    return x1, i


if __name__ == "__main__":
    # Global graphs font size
    plt.rcParams.update({'font.size': 14})
    ################
    # Part a) output
    ################
    solution, iterations = relaxation(2)
    print("Solution: x =", solution)
    print("Iterations Needed:", iterations)

    ################
    # Part b) output
    ################
    c_vals = np.arange(0.01, 3, 0.01)
    x_vals = []
    for c in c_vals:
        x_vals.append(relaxation(c)[0])

    plt.scatter(c_vals, x_vals)
    plt.title("x solution vs. c value")
    plt.xlabel("c")
    plt.ylabel("x")
    plt.show()

    ################
    # Part c) output
    ################
    print("Solution and iterations needed for various ω values:")
    omega_vals = np.arange(0, 1, 0.01)
    for omega in omega_vals:
        output = overrelaxation(2, omega)
        print("ω = ", round(omega, 2), ": x = ", round(output[0], 7), ", i = ", output[1], sep="")
