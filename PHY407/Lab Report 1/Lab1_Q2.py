"""
Lab Report 1 Question 2 - Daniel Zhou
a) Plot the functions p(u) = (1 - u)^8 and
q(u) = 1 - 8u + 28u^2 - 56u^3 + 70u^4 - 56u^5 + 28u^6 - 8u^7 + u^8
for 500 points in the range 0.98 < u < 1.02.

b) Find the standard deviation of f(u) = u^8/(u^4 * u^4) for the same values
of u as in part a). Then plot f(u)-1 vs. u.
"""

import numpy as np
import matplotlib.pyplot as plt


def p(u) -> float:
    return (1 - u) ** 8


def q(u) -> float:
    return (1 - 8 * u + 28 * u ** 2 - 56 * u ** 3 + 70 * u ** 4 -
            56 * u ** 5 + 28 * u ** 6 - 8 * u ** 7 + u ** 8)

def f(u) -> float:
    return u ** 8 / ((u ** 4) * (u ** 4))


if __name__ == "__main__":
    # Global graphs font size
    plt.rcParams.update({'font.size': 14})
    ################
    # Part a) output
    ################
    x_vals = np.linspace(0.98, 1.02, 500)
    p_vals = p(x_vals)
    q_vals = q(x_vals)

    fig1, ax1 = plt.subplots()
    dot_size = 20
    ax1.scatter(x_vals, p_vals, s=dot_size, label="p(u)")
    ax1.scatter(x_vals, q_vals, s=dot_size, label="q(u)")
    ax1.set_title("Comparison of p(u) = (1 - u)^8 and its expansion q(u)")
    ax1.set_xlabel("u")
    ax1.set_ylabel(r"Polynomial Value ($\times 10^{-14}$)")
    ax1.legend(loc="lower left")

    ################
    # Part b) output
    ################
    f_vals = f(x_vals)
    std = np.std(f_vals)
    print("f(u) std: " + str(std))

    fig2, ax2 = plt.subplots()
    ax2.scatter(x_vals, f_vals - 1, label="f(u)")
    ax2.set_title("Difference between f(u) and the expected value of 1")
    ax2.set_xlabel("u")
    ax2.set_ylabel(r"f(u) - 1 ($\times 10^{-16}$)")
    ax2.legend(loc="lower left")

    plt.show()
