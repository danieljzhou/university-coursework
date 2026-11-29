"""
Lab Report 1 Question 1 - Daniel Zhou
a) Calculate the standard deviation of the set of numbers in cdata.txt
using formulas 2 and 3 from the lab manual, then calculate the relative
error compared to numpy.std()

b) Repeat part a) for two generated sets with mean, sigma, n = (0, 1, 2000)
and mean, sigma, n = (1e7, 1, 2000)

c) By assuming that entries are the same order of magnitude, and far from
zero, implement a new standard deviation calculation with less error
than formula 3
"""

import numpy as np


# Formula 2 from the manual
def formula_2(data: np.ndarray) -> float:
    n = len(data)
    # Calculate mean
    total = 0
    for i in range(n):
        total += data[i]
    mean = total / n

    # Calculate standard deviation
    sigma = 0
    for i in range(n):
        sigma += (data[i] - mean) ** 2
    sigma = np.sqrt((1 / (n - 1)) * sigma)
    return sigma


# Formula 3 from the manual
def formula_3(data: np.ndarray) -> float:
    n = len(data)
    total = 0
    sigma = 0
    # Calculate sum
    for i in range(n):
        sigma += data[i] ** 2
        total += data[i]

    # Simplifying this step since mean = total / n
    sigma -= (total ** 2) / n

    # Handle the case where you take the sqrt of a negative
    try:
        sigma = np.sqrt((1 / (n - 1)) * sigma)
    except RuntimeWarning:
        print("\n!!!!!!!!!!\nTook the square root of a negative "
              "number\n!!!!!!!!!!\n")

    return sigma


# New formula for part c)
def new_formula(data: np.ndarray) -> float:
    n = len(data)
    total = 0
    sigma = 0
    # Offset all values by data[0] so that they are close to 0
    offset = data[0]
    offset_data = data - offset

    # Calculate sum
    for i in range(n):
        sigma += offset_data[i] ** 2
        total += offset_data[i]

    # Simplifying this step since mean = total / n
    sigma -= (total ** 2) / n
    sigma = np.sqrt((1 / (n - 1)) * sigma)
    return sigma


# Find std error given data set and the function you are testing
def find_error(data: np.ndarray, function) -> None:
    real_std = np.std(data, ddof=1)
    sigma = function(data)
    # Calculate relative error
    error = (sigma - real_std) / real_std
    print("Std: " + str(sigma))
    print("Relative Error: " + str(error) + "\n")


if __name__ == "__main__":
    ################
    # Part a) output
    ################
    cdata = np.loadtxt("cdata.txt")
    print("cdata.txt, formula 2 results:")
    find_error(cdata, formula_2)
    print("cdata.txt, formula 3 results:")
    find_error(cdata, formula_3)

    ################
    # Part b) output
    ################
    # Generated set 1
    generated_data_1 = np.random.normal(0., 1., 2000)
    print("(mean, sigma, n) = (0, 1, 2000), formula 2 results:")
    find_error(generated_data_1, formula_2)
    print("(mean, sigma, n) = (0, 1, 2000), formula 3 results:")
    find_error(generated_data_1, formula_3)

    # Generated set 2
    generated_data_2 = np.random.normal(1.e7, 1., 2000)
    print("(mean, sigma, n) = (1e7, 1, 2000), formula 2 results:")
    find_error(generated_data_2, formula_2)
    print("(mean, sigma, n) = (1e7, 1, 2000), formula 3 results:")
    find_error(generated_data_2, formula_3)

    ################
    # Part c) output
    ################
    # cdata
    print("cdata.txt, better formula results:")
    find_error(cdata, new_formula)

    # Generated set 2
    print("(mean, sigma, n) = (1e7, 1, 2000), better formula results:")
    find_error(generated_data_2, new_formula)
