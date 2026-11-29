# PHY224 Free Choice Lab 3: Ultrasonic Waves in Water
# Daniel Zhou & Yuman Yin

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Constants
NA_LAMBDA = 0.0000005886016606


# Loading Data
data = np.loadtxt('water_data.csv', delimiter=',', skiprows=1)

# Creating a list from each column of data
m = data[:, 0]
m2 = np.array([1, 2, -1, -2])
f1 = data[:, 2]
f2 = data[:, 4]
f3 = data[:, 6]
f4 = data[:, 8]
f5 = data[:, 10]


# Model Function
def linear_model(t, a):
    return a * t


def calculate_wavelength(m_list, data):
    x = NA_LAMBDA * m_list
    y = np.sin(np.radians(data))
    uncertainty = np.ones(len(y)) * 0.02 * (np.pi / 180)
    uncertainty = np.cos(y) * uncertainty

    params, covariance = curve_fit(linear_model, x, y, sigma=uncertainty,
                                   absolute_sigma=True)
    return 1 / params[0], np.sqrt(np.diag(covariance))[0] / (params[0] ** 2)


def clean_data(data):
    new_list = np.array([])
    for item in data:
        if item != 0:
            new_list = np.append(new_list, item)

    return new_list


# Fitting Wavelengths
f3 = clean_data(f3)
f4 = clean_data(f4)
f5 = clean_data(f5)
w1 = calculate_wavelength(m, f1)
w2 = calculate_wavelength(m, f2)
w3 = calculate_wavelength(m2, f3)
w4 = calculate_wavelength(m2, f4)
w5 = calculate_wavelength(m2, f5)

# Fitting Model
x = np.array([1 / 1706600, 1 / 1804400, 1 / 1912000, 1 / 2012200, 1 / 2040000])
x = x * (10 ** 9)
y = np.array([w1[0], w2[0], w3[0], w4[0], w5[0]]) * (10 ** 3)
uncertainty = np.array([w1[1], w2[1], w3[1], w4[1], w5[1]]) * (10 ** 3)
params, covariance = curve_fit(linear_model, x, y, sigma=uncertainty,
                               absolute_sigma=True)
a = params[0]

# Plotting Dataset
fig, (ax1, ax2) = plt.subplots(2)
ax1.errorbar(x, y, yerr=uncertainty, fmt='bo')
ax1.set_title('1/f (nHz$^{-1}$) vs. Wavelength (mm)')
ax1.set_xlabel('1/f (nHz$^{-1}$) ')
ax1.set_ylabel('Wavelength (mm)')

# Plotting and Labelling Linear Fit Line
model_x = np.linspace(4.5 * 10 ** 2, 6.5 * 10 ** 2, 3)
model_y = linear_model(model_x, a)
ax1.plot(model_x, model_y, color='r')
ax1.set_xlim(4.6 * 10 ** 2, 6.2 * 10 ** 2)
ax1.legend(['Linear Model', 'Data'], loc='upper left')

# Plotting Residuals
y_residuals = y - linear_model(x, a)
ax2.plot([4.5 * 10 ** 2, 6.5 * 10 ** 2], [0, 0], color='r')
ax2.errorbar(x, y_residuals, yerr=uncertainty, fmt='bo')
ax2.set_title('Residuals')
ax2.set_xlabel('1/f (nHz$^{-1}$)')
ax2.set_ylabel('Difference With Model (mm)')
ax2.set_xlim(4.6 * 10 ** 2, 6.2 * 10 ** 2)
ax2.legend(['Linear Model', 'Data'], loc='upper left')

# Printing the Parameters
print('The speed of sound in water (m/s) is:', params[0] * (10 ** 6))

# Calculating Parameter Uncertainties
std = np.sqrt(np.diag(covariance))
print('The uncertainties for the speed of sound in water (m/s) is:',
      std[0] * (10 ** 6))

# Calculating Reduced Chi-Squared
deg_freedom = len(x) - len(params)
chi_squared = 0
for i in range(len(x)):
    chi_squared += (y_residuals[i] / uncertainty[i]) ** 2

reduced_chi_squared = chi_squared / deg_freedom
print('The reduced chi-squared value of the linear model is',
      reduced_chi_squared)

# Show Plot
plt.subplots_adjust(hspace=0.35)
plt.show()
