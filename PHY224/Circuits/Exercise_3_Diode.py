# PHY224 Circuit Exercise 3, Diode
# February 13, 2025
# Daniel Zhou and Yuman Yin

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt


# Loading Data
data = np.loadtxt('PHY224 - Circuits Raw Data - Diode.csv',
                  usecols=(0, 1, 2, 3), delimiter=',', skiprows=1)

# Creating a list from each column of data
voltage = data[:, 0]
voltage_unc = data[:, 1]
current = data[:, 2]
current_unc = data[:, 3]


# Model Function
def model_function(x: float, a: float, b: float) -> float:
    return a * (np.e ** (b * x) - 1)


# Fitting Models
params, covariance = (
    curve_fit(model_function, voltage, current, sigma=current_unc))
a = params[0]
b = params[1]

# Plotting Dataset
ax1, ax2, ax3 = plt.subplot(221), plt.subplot(222), plt.subplot(212)


# Using a function to "copy" all data from the linear plot to the log plot
def plotting_dataset(ax, log):
    if log:
        ax.errorbar(voltage, current, xerr=voltage_unc, yerr=current_unc,
                    fmt='bo', ms=4)
        ax.set_title('Voltage (V) vs. Current (μA) Through a Diode '
                     '(Log Plot, Positive Voltages Only)')
        ax.set_xlabel('log(Voltage)')
        ax.set_ylabel('log(Current)')
    else:
        ax.errorbar(voltage, current, xerr=voltage_unc, yerr=current_unc,
                    fmt='bo')
        ax.set_title('Voltage (V) vs. Current (μA) Through a Light Bulb '
                     '(Linear Plot)')
        ax.set_xlabel('Voltage (V)')
        ax.set_ylabel('Current (μA)')

    # Plotting and Labelling Offset Model Line
    model_x = np.linspace(-1, 1, 1000)
    model_y = model_function(model_x, a, b)
    ax.plot(model_x, model_y, color='r')
    ax.legend(['Exponential Model', 'Data'], loc='upper left')
    equation_text = ('y = ' + str(round(a, 3)) + '(e$^{' +
                     str(round(b, 3)) + 'x}$ - 1)')
    if not log:
        ax.text(-0.4, 2000, equation_text, color='r')


# Plotting the linear and log plots
plotting_dataset(ax1, False)
ax1.set_xlim(-0.75, 0.75)
ax1.set_ylim(-200, 3200)

plotting_dataset(ax2, True)
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_xlim(10 ** -1, 0.9)
ax2.set_ylim(10 ** -3, 10 ** 5)

# Plotting Residuals
y_residuals = current - model_function(voltage, a, b)
ax3.plot([-20, 20], [0, 0], color='r')
ax3.errorbar(voltage, y_residuals, xerr=voltage_unc, yerr=current_unc, fmt='bo')
ax3.set_title('Residuals')
ax3.set_xlabel('Voltage (V)')
ax3.set_ylabel('Difference With Model (μTheA)')
ax3.set_xlim(-0.75, 0.75)
ax3.legend(['Exponential Model', 'Data'], loc='lower left')

# Printing the Parameters
print('The parameters for the exponential are a:', a, ' b:', b)

# Calculating Parameter Uncertainties
std = np.sqrt(np.diag(covariance))
print('The uncertainties for the exponential are a:', std[0], ' b:', std[1])

# Calculating Reduced Chi-Squared
deg_freedom = len(voltage) - 2
chi_squared = 0
for i in range(len(voltage)):
    chi_squared += (y_residuals[i] / current_unc[i]) ** 2

reduced_chi_squared = chi_squared / deg_freedom
print('The reduced chi-squared value of the exponential model is',
      reduced_chi_squared)


# Show Plot
plt.subplots_adjust(hspace=0.5)
plt.show()
