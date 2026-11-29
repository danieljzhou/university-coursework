import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from datetime import datetime, date, time
from matplotlib.ticker import MaxNLocator
from uncertainties import ufloat
from uncertainties.umath import *

plt.rcParams.update({'font.size': 15})


# Model function (WIP):
def model_function(t: float, a, b):
    return a * (t + b)


C = 299792458

wavelengths_nm = np.array([395, 455, 505, 530, 590, 617, 660])
wavelengths = np.array([395, 455, 505, 530, 590, 617, 660]) * (10 ** -9)
wavelengths_uncertainties = np.array([11, 18, 29, 35, 15, 16, 20]) * (10 ** -9)
wavelengths_ufloat = (10 ** -9) * np.array([ufloat(395, 11), ufloat(455, 18), ufloat(505, 29), ufloat(530, 35), ufloat(590, 15), ufloat(617, 16), ufloat(660, 20)])

frequencies_ufloat = C / wavelengths_ufloat
frequencies = []
frequencies_uncertainties = []
for frequency in frequencies_ufloat:
    frequencies.append(frequency.n)
    frequencies_uncertainties.append(frequency.s)

frequencies = np.array(frequencies)
frequencies_uncertainties = np.array(frequencies_uncertainties)

photocurrent = []
stopping_voltage = []
stopping_voltage_uncertainties = []

for wavelength in wavelengths_nm:
    data = np.loadtxt(str(wavelength) + 'nm.txt', delimiter=',', skiprows=1)
    stopping_voltage.append(np.mean(data[:, 1]))
    stopping_voltage_uncertainties.append(np.std(data[:, 1]))

stopping_voltage = -1 * np.array(stopping_voltage)
stopping_voltage_uncertainties = np.array(stopping_voltage_uncertainties)


# Modelling Fit
initial_guesses = [-4.14e-15, -3.8e14]
params, covariance = curve_fit(model_function, frequencies, stopping_voltage, sigma=stopping_voltage_uncertainties, p0=initial_guesses)

(a, b) = params
error = np.sqrt(np.diag(covariance))

# Plotting Dataset
fig2, (ax2, ax3) = plt.subplots(2)
ax2.errorbar(frequencies, stopping_voltage, xerr=frequencies_uncertainties, yerr=stopping_voltage_uncertainties, fmt='bo')
ax2.set_title('Stopping Voltage (V) vs. Frequency (1/s)')
ax2.set_xlabel('Frequency (1/s)')
ax2.set_ylabel('Stopping Voltage (V)')

model_x = np.linspace(frequencies.min() * 0.9, frequencies.max() * 1.1, 100000)
model_y = model_function(model_x, a, b)
ax2.plot(model_x, model_y, color='r', zorder=3)
ax2.legend(['Model', 'Data'], loc='lower left')

# Plotting Residuals
y_residuals = []
cc_time = np.array(frequencies)
y_residuals = stopping_voltage - model_function(frequencies, a, b)
ax3.plot([frequencies.min() * 0.9, frequencies.max() * 1.1], [0, 0], color='r')
ax3.errorbar(cc_time, y_residuals, xerr=frequencies_uncertainties, yerr=stopping_voltage_uncertainties, fmt='bo')
ax3.set_title('Residuals')
ax3.set_xlabel('Frequency (1/s)')
ax3.set_ylabel('Difference With Model (V)')
ax3.legend(['Model', 'Data'], loc='lower left')

# Calculating Reduced Chi-Squared (vertical errors only)
deg_freedom = len(cc_time) - len(params)
chi_squared = 0
for i in range(len(stopping_voltage)):
    chi_squared += (y_residuals[i] / stopping_voltage_uncertainties[i]) ** 2

chi_squared = chi_squared / deg_freedom

# Calculating Reduced Chi-Squared (effective variance, accounts for horizontal errors)
chi_squared_eff = 0
for i in range(len(stopping_voltage)):
    sigma_eff_sq = stopping_voltage_uncertainties[i]**2 + (a * frequencies_uncertainties[i])**2
    chi_squared_eff += (y_residuals[i]**2) / sigma_eff_sq

chi_squared_eff = chi_squared_eff / deg_freedom

if __name__ == '__main__':
    print("a:", params[0], "+/-", error[0])
    print("b:", params[1], "+/-", error[1])
    print("Reduced chi-squared (vertical only):", chi_squared)
    print("Reduced chi-squared (effective variance):", chi_squared_eff)

    plt.subplots_adjust(hspace=0.4, top=0.93)
    plt.show()

