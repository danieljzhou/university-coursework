# PHY224 Free Choice Lab 3: Ultrasonic Waves in Water
# Daniel Zhou & Yuman Yin

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# CONSTANTS
LINE_SEPARATION = 10 ** -5


# Loading Data
data = np.loadtxt('lamp_data.csv', delimiter=',', skiprows=1)

# Creating a list from each column of data
m = data[:, 0]
set1 = data[:, 1]
set2 = data[:, 2]
set3 = data[:, 3]
set4 = data[:, 4]
set5 = data[:, 5]


# Model Function
def linear_model(t, a):
    return a * t


def calculate_wavelength(m_list, data):
    x = m_list
    y = LINE_SEPARATION * np.sin(np.radians(data))
    uncertainty = np.ones(len(y)) * 0.02 * (np.pi / 180)
    uncertainty = np.cos(y) * uncertainty * LINE_SEPARATION

    params, covariance = curve_fit(linear_model, x, y, sigma=uncertainty,
                                   absolute_sigma=True)

    y_residuals = y - linear_model(x, params[0])
    deg_freedom = len(x) - 1
    chi_squared = 0
    for i in range(len(x)):
        chi_squared += (y_residuals[i] / uncertainty[i]) ** 2

    reduced_chi_squared = chi_squared / deg_freedom

    return (params[0], np.sqrt(np.diag(covariance))[0], uncertainty,
            reduced_chi_squared)


# Fitting wavelengths for each set
w1 = calculate_wavelength(m, set1)
w2 = calculate_wavelength(m, set2)
w3 = calculate_wavelength(m, set3)
w4 = calculate_wavelength(m, set4)
w5 = calculate_wavelength(m, set5)


# Plotting Dataset
x = m
y = LINE_SEPARATION * np.sin(np.radians(set1)) * (10 ** 6)
uncertainty = w1[2] * (10 ** 6)
a = w1[0] * (10 ** 6)

fig, (ax1, ax2) = plt.subplots(2)
ax1.errorbar(x, y, yerr=uncertainty, fmt='bo')
ax1.set_title('m vs. dsin$\\theta$ ($\\mu$m) of Measurement Set 1')
ax1.set_xlabel('m')
ax1.set_ylabel('dsin$\\theta$ ($\\mu$m)')

# Plotting and Labelling Linear Fit Line
model_x = np.linspace(-5, 5, 3)
model_y = linear_model(model_x, a)
ax1.plot(model_x, model_y, color='r')
ax1.set_xlim(-4, 4)
ax1.legend(['Linear Model', 'Data'], loc='upper left')

# Plotting Residuals
y_residuals = y - linear_model(x, a)
ax2.plot([-5, 5], [0, 0], color='r')
ax2.errorbar(x, y_residuals, yerr=uncertainty, fmt='bo')
ax2.set_title('Residuals')
ax2.set_xlabel('m')
ax2.set_ylabel('Difference With Model ($\\mu$m)')
ax2.set_xlim(-4, 4)
ax2.legend(['Linear Model', 'Data'], loc='upper left')

# Calculating Reduced Chi-Squared
deg_freedom = len(x) - 1
chi_squared = 0
for i in range(len(x)):
    chi_squared += (y_residuals[i] / uncertainty[i]) ** 2

reduced_chi_squared = chi_squared / deg_freedom

print('The wavelength of measurement set 1 (m) is:', w1[0])
print('The uncertainty of measurement set 1 (m) is:', w1[1])
print('The reduced chi-squared value of measurement set 1 is:',
      reduced_chi_squared, '\n')

# Calculate and print the average wavelength of the 5 sets
wavelength = np.average([w1[0], w2[0], w3[0], w4[0], w5[0]])
uncertainty = np.average([w1[1], w2[1], w3[1], w4[1], w5[1]])
print('The wavelength of the sodium lamp (m) is:', wavelength)
print('The uncertainty for the wavelength (m) is:', uncertainty)

# Calculating the Average Reduced Chi-Squared
reduced_chi_squared = np.average([w1[3], w2[3], w3[3], w4[3], w5[3]])
print('The average reduced chi-squared value of the linear model is',
      reduced_chi_squared)

# Show Plot
plt.subplots_adjust(hspace=0.35)
plt.show()
