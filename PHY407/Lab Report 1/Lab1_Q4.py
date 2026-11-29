"""
Lab Report 1 Question 4 - Daniel Zhou
Consider the function f(x) = exp(-x^2).

a) The exact derivative of f(x) at x = 1/2 is -e^(-1/4). Find the derivative
numerically using the forward difference approximation, using h values
from 10^-16 to 10^0. Find the difference with the exact value, and find the
value of h that minimizes this difference.

b) Repeat part a) but with central difference approximation.

c) Plot the relative error of the numerical derivative as a function of
h for both the part a) and b) methods.
"""

import numpy as np
from scipy import integrate
import matplotlib.pyplot as plt
import time
import timeit


def f(x) -> float:
    return np.e ** (-x ** 2)


def forward_difference(h: float, x: float, function) -> float:
    return (function(x + h) - function(x)) / h


def central_difference(h: float, x: float, function) -> float:
    return (function(x + h/2) - function(x - h/2)) / h


# Iterate through values of h and return computed derivative and errors
def iterate_derivatives(derivative, function):
    # Start and end refers to the exponent
    vals = {}
    errors = {}
    expected = -1 * np.e ** (-1/4)
    for i in range(-16, 0 + 1):
        h = 10 ** i
        val = derivative(h, 1/2, function)
        vals[h] = val
        errors[h] = abs((val - expected)/expected)

    return vals, errors


if __name__ == "__main__":
    # Global graphs font size
    plt.rcParams.update({'font.size': 14})
    ################
    # Part a) output
    ################
    forward_vals, forward_errors = iterate_derivatives(forward_difference, f)
    print("Forward Difference Values +- Relative Errors: ")
    for val in forward_vals:
        print(str(val) + ": " + str(forward_vals[val]) + " +- " + str(forward_errors[val]))
    print("Minimum Error h: " + str(min(forward_errors, key=forward_errors.get)) + "\n")

    ################
    # Part b) output
    ################
    central_vals, central_errors = iterate_derivatives(central_difference, f)
    print("Central Difference Values +- Relative Errors: ")
    for val in central_vals:
        print(str(val) + ": " + str(central_vals[val]) + " +- " + str(central_errors[val]))
    print("Minimum Error h: " + str(min(central_errors, key=central_errors.get)))

    ################
    # Part c) output
    ################
    fig, ax = plt.subplots()
    ax.plot(list(forward_errors.keys()), list(forward_errors.values()), label="Forward Difference")
    ax.plot(list(central_errors.keys()), list(central_errors.values()), label="Central Difference")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Relative Error of Numerical Derivatives for Different h Values")
    ax.set_xlabel("h")
    ax.set_ylabel("Relative Error")
    ax.legend(loc="lower left")

    plt.show()
