import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from datetime import datetime, date, time
from matplotlib.ticker import MaxNLocator
from uncertainties import ufloat
from uncertainties.umath import *
import os


plt.rcParams.update({'font.size': 20})

def model_function(r, D):
    t = 0.5  # seconds between frames
    return (r / (2*D*t)) * np.exp(-r**2 / (4*D*t))


def main():
    step_sizes = []

    for i in range(10):
        data = np.loadtxt("Trial" + str(i+1) + "_results.csv", delimiter=',', skiprows=1, max_rows=120, usecols=(1, 4, 5), comments=None)

        t_vals = data[:, 0]
        x_vals = data[:, 1] * 0.1204e-6
        y_vals = data[:, 2] * 0.1204e-6

        for j in range(len(x_vals) - 1):
            distance = np.sqrt((x_vals[j + 1] - x_vals[j]) ** 2 + (y_vals[j + 1] - y_vals[j]) ** 2)
            step_sizes.append(distance)

    step_sizes = np.array(step_sizes)

    hist_values, bin_edges = np.histogram(step_sizes, bins=30, density=True)
    bin_widths  = np.diff(bin_edges)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    plt.hist(step_sizes, bins=20, align='mid')

    initial_guesses = [1e-13]
    params, covariance = curve_fit(model_function, bin_centers, hist_values, p0=initial_guesses)

    error = np.sqrt(np.diag(covariance))

    D_fit = params[0]

    N = len(step_sizes)
    t = 0.5  # seconds between frames
    D_mle = np.sum(step_sizes**2) / (4 * N * t)
    r_line = np.linspace(0, max(step_sizes), 500)

    plt.bar(bin_centers, hist_values, width=np.diff(bin_edges), edgecolor='black', alpha=0.6, label='Data')
    plt.title("Step sizes after 0.5 seconds")
    plt.xlabel("Step size (m)")
    plt.ylabel("Probability Density (m$^{-1}$)")
    plt.plot(r_line, model_function(r_line, D_fit), label='Curve fit PDF', color='b')
    plt.plot(r_line, model_function(r_line, D_mle), label='MLE PDF', color='r')
    plt.legend()

    D_fit = ufloat(D_fit, error[0])
    D_mle = ufloat(D_mle, D_mle / np.sqrt(N))

    T = ufloat(296.5, 0.5)
    eta = ufloat(1.00e-3, 0.05e-3) * (0.98 ** (T - 293.15))
    radius = ufloat(0.95e-6, 0.1e-6)
    gamma = 6 * np.pi * eta * radius

    k_fit = D_fit * gamma / T
    k_mle = D_mle * gamma / T
    k_accepted = 1.38e-23

    print("D_fit: " + str(D_fit))
    print("k_fit: " + str(k_fit))
    percent_diff = abs(k_fit.nominal_value - k_accepted) / k_accepted * 100
    print("Difference from accepted value: " + str(percent_diff) + "%")
    print()
    print("D_mle: " + str(D_mle))
    print("k_mle: " + str(k_mle))
    percent_diff = abs(k_mle.nominal_value - k_accepted) / k_accepted * 100
    print("Difference from accepted value: " + str(percent_diff) + "%")

    # Get raw counts (not density) for chi-squared
    counts, _ = np.histogram(step_sizes, bins=30)
    expected = model_function(bin_centers, D_fit.nominal_value) * bin_widths * N

    chi_squared = np.sum((counts - expected)**2 / expected)
    dof = len(counts) - 1  # degrees of freedom (subtract 1 for each fitted parameter)
    reduced_chi_squared = chi_squared / dof

    print()
    print(f"Reduced chi-squared: {reduced_chi_squared:.2f}")


    residuals = counts - expected
    plt.figure()
    plt.bar(bin_centers, residuals, width=bin_widths, edgecolor='black')
    plt.axhline(0, color='r', linewidth=1)
    plt.xlabel("Step Size (m)")
    plt.ylabel("Difference From Expected Counts")
    plt.title("Residuals")

    plt.show()


if __name__ == '__main__':
    main()
