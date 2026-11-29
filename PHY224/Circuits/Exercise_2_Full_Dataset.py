# PHY224 Circuit Exercise 2, Light Bulb Power Law
# February 9, 2025
# Daniel Zhou and Yuman Yin

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# Loading Data
data = np.loadtxt('Raw Data - Light Bulb.csv',
                  usecols=(0, 1, 2, 3), delimiter=',', skiprows=1)

# Creating a list from each column of data
voltage = data[:, 0]
voltage_unc = data[:, 1]
current = data[:, 2]
current_unc = data[:, 3]


# Model Function
def power_model(x: float, a: float, b: float) -> float:
    return a * (x ** b)


def offset_model(x: float, a: float, b: float, c: float) -> float:
    return a * (x ** b) + c


def log_model(x: float, a: float, b: float) -> float:
    return 10 ** (b * np.log10(x) + np.log10(a))


def ideal_model(x: float, a: float) -> float:
    return a * (x ** 0.6)


# Fitting Models
p_params, p_covariance = curve_fit(power_model, voltage, current,
                                   sigma=current_unc)
p_a = p_params[0]
p_b = p_params[1]

o_params, o_covariance = (curve_fit(offset_model, voltage, current,
                                    sigma=current_unc))
o_a = o_params[0]
o_b = o_params[1]
o_c = o_params[2]

l_params, l_covariance = curve_fit(log_model, voltage, current,
                                   sigma=current_unc)
l_a = l_params[0]
l_b = l_params[1]

i_params, i_covariance = (curve_fit(ideal_model, voltage, current,
                                    sigma=current_unc))
i_a = i_params[0]

# Plotting Dataset
ax1, ax2, ax3 = plt.subplot(221), plt.subplot(212), plt.subplot(222)


# Using a function to "copy" all data from the linear plot to the log plot
def plotting_dataset(ax, log):
    if log:
        ax.errorbar(voltage, current, xerr=voltage_unc, yerr=current_unc,
                    fmt='bo', ms=4)
        ax.set_title('Voltage (V) vs. Current (mA) Through a Light Bulb '
                     '(Log Plot)')
        ax.set_xlabel('log(Voltage)')
        ax.set_ylabel('log(Current)')
    else:
        ax.errorbar(voltage, current, xerr=voltage_unc, yerr=current_unc,
                    fmt='bo')
        ax.set_title('Voltage (V) vs. Current (mA) Through a Light Bulb '
                     '(Linear Plot)')
        ax.set_xlabel('Voltage (V)')
        ax.set_ylabel('Current (mA)')

    # Plotting and Labelling Power Law Model Line
    model_x = np.linspace(0, 20, 100000)
    model_y = power_model(model_x, p_a, p_b)
    ax.plot(model_x, model_y, color='r', zorder=3, alpha=0.5)
    ax.legend(['Power Law Model', 'Data'], loc='upper left')
    equation_text = ('y = ' + str(round(p_a, 3)) + 'x$^{' +
                     str(round(p_b, 3)) + '}$')
    if not log:
        ax.text(6, 15, equation_text, color='r')

    # Plotting and Labelling Offset Model Line
    model_x = np.linspace(0, 20, 100000)
    model_y = offset_model(model_x, o_a, o_b, o_c)
    ax.plot(model_x, model_y, color='m', zorder=3, alpha=0.5)
    ax.legend(['Power Law Model', 'Data'], loc='upper left')
    equation_text = ('y = ' + str(round(o_a, 3)) + 'x$^{' +
                     str(round(o_b, 3)) + '}$ - ' + str(abs(round(o_c, 3))))
    if not log:
        ax.text(6, 10, equation_text, color='m')

    # Plotting and Labelling Log Model Line
    model_x = np.linspace(0, 20, 100000)
    model_y = log_model(model_x, l_a, l_b)
    ax.plot(model_x, model_y, color='b', zorder=3, alpha=0.5)
    ax.legend(['Power Law Model', 'Data'], loc='upper left')
    equation_text = ('log(y) = ' + str(round(l_a, 3)) + 'log(x) + log(' +
                     str(round(l_b, 3)) + ')')
    if not log:
        ax.text(6, 5, equation_text, color='b')

    # Plotting and Labelling Ideal Model Line
    model_x = np.linspace(0, 20, 100000)
    model_y = ideal_model(model_x, i_a)
    ax.plot(model_x, model_y, color='g', zorder=3, alpha=0.5)
    ax.legend(['Power Law Model', 'Offset Model', 'Log Model', 'Ideal Model',
               'Data'], loc='upper left')
    equation_text = ('y = ' + str(round(i_a, 3)) + 'x$^{0.6}$')
    if not log:
        ax.text(6, 0, equation_text, color='g')


# Plotting the linear and log plots
plotting_dataset(ax1, False)
ax1.set_xlim(0, 11)
ax1.set_ylim(-9, 40)

plotting_dataset(ax3, True)
ax3.set_xscale('log')
ax3.set_yscale('log')
ax3.set_xlim(0.01, 15)

# Plotting Residuals
y_residuals = current - offset_model(voltage, o_a, o_b, o_c)
ax2.plot([0, 20], [0, 0], color='m')
ax2.errorbar(voltage, y_residuals, xerr=voltage_unc, yerr=current_unc, fmt='bo')
ax2.set_title('Residuals')
ax2.set_xlabel('Voltage (V)')
ax2.set_ylabel('Difference With Model (mA)')
ax2.set_xlim(0, 11)
ax2.legend(['Offset Model', 'Data'], loc='lower left')

# Printing the Parameters
print('The parameters for the power law model are a:', p_a, ' b:', p_b)
print('The parameters for the offset model are a:', o_a, ' b:', o_b, ' c:', o_c)
print('The parameters for the log model are a:', l_a, ' b:', l_b)
print('The parameters for the ideal model is a:', i_a)

# Calculating Parameter Uncertainties
p_std = np.sqrt(np.diag(p_covariance))
o_std = np.sqrt(np.diag(o_covariance))
i_std = np.sqrt(np.diag(i_covariance))
l_std = np.sqrt(np.diag(l_covariance))
print('The uncertainties for the power law model is a:', p_std[0],
      ' b:', p_std[1])
print('The uncertainties for the offset model are a:', o_std[0],
      ' b:', o_std[1], ' c:', o_std[2])
print('The uncertainties for the log model is a:', l_std[0], ' b:', l_std[1])
print('The uncertainty for the ideal model is a:', i_std[0])

# Calculating Reduced Chi-Squared
# Power Law Model
y_residuals = current - power_model(voltage, p_a, p_b)
deg_freedom = len(voltage) - 2
chi_squared = 0
for i in range(len(voltage)):
    chi_squared += (y_residuals[i] / current_unc[i]) ** 2

reduced_chi_squared = chi_squared / deg_freedom
print('The reduced chi-squared value of the power law model is',
      reduced_chi_squared)

# Offset Model
y_residuals = current - offset_model(voltage, o_a, o_b, o_c)
deg_freedom = len(voltage) - 2
chi_squared = 0
for i in range(len(voltage)):
    chi_squared += (y_residuals[i] / current_unc[i]) ** 2

reduced_chi_squared = chi_squared / deg_freedom
print('The reduced chi-squared value of the offset model is',
      reduced_chi_squared)

# Log Model
y_residuals = current - log_model(voltage, l_a, l_b)
deg_freedom = len(voltage) - 2
chi_squared = 0
for i in range(len(voltage)):
    chi_squared += (y_residuals[i] / current_unc[i]) ** 2

reduced_chi_squared = chi_squared / deg_freedom
print('The reduced chi-squared value of the log model is',
      reduced_chi_squared)

# Ideal Model
y_residuals = current - ideal_model(voltage, i_a)
deg_freedom = len(voltage) - 1
chi_squared = 0
for i in range(len(voltage)):
    chi_squared += (y_residuals[i] / current_unc[i]) ** 2

reduced_chi_squared = chi_squared / deg_freedom
print('The reduced chi-squared value of the ideal model is',
      reduced_chi_squared)

# Show Plot
plt.subplots_adjust(hspace=0.3)
plt.show()
