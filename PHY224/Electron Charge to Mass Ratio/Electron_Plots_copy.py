# PHY224 Labs - Millikan Oil Drop
# Daniel Zhou and Yuman Yin

import numpy as np
import scipy
from scipy.odr import Model
from scipy.odr import RealData
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# Model function
def sqrt_function(params, x):
    return params[0] * x + params[1]


# Loading Data
data = np.loadtxt('constant_current.csv', delimiter=',', skiprows=1, usecols=(0, 1, 2))

# Creating a list from each column of data
voltage = data[:, 0]
voltage_unc = data[:, 1]
radius = data[:, 2] / 2
radius_unc = np.ones(len(voltage)) * 2


# Plotting Dataset
fig, (ax1, ax2) = plt.subplots(2)
ax1.errorbar(voltage, radius, xerr=voltage_unc, yerr=radius_unc, fmt='bo')
ax1.set_title('Voltage (V) vs. Radius of Electron Beam Orbit (mm)')
ax1.set_xlabel('Voltage (V)')
ax1.set_ylabel('Diameter (mm)')
ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

model_x = np.linspace(50, 400, 5000)
model_y = sqrt_function(model_x, a, b)
ax1.plot(model_x, model_y, color='r', zorder=3)
ax1.set_xlim(100, 380)
ax1.legend(['Model', 'Data'], loc='upper left')
equation_text = ('y = ' + str(round(a, 3)) + '$\\sqrt{t}$ + ' + str(round(b, 3)))
ax1.text(300, 20, equation_text, color='r')

# Plotting Residuals
y_residuals = radius - sqrt_function(voltage, a, b)
ax2.plot([50, 400], [0, 0], color='r')
ax2.errorbar(voltage, y_residuals, xerr=voltage_unc, yerr=radius_unc, fmt='bo')
ax2.set_title('Residuals')
ax2.set_xlabel('Voltage (V)')
ax2.set_ylabel('Difference With Model (mm)')
ax2.set_xlim(100, 380)
ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
ax2.legend(['Model', 'Data'], loc='upper left')

# Printing the Parameters
print('The parameters for the model are a:', a, ' b:', b)

# Calculating Parameter Uncertainties
std = np.sqrt(np.diag(covariance))
print('The uncertainties for the model are a:', std[0], ' b:', std[1])

# Calculating Reduced Chi-Squared
deg_freedom = len(voltage) - len(params)
chi_squared = 0
for i in range(len(voltage)):
    chi_squared += (y_residuals[i] / radius_unc[i]) ** 2

chi_squared = chi_squared / deg_freedom

print('The reduced chi-squared value of the  model is', chi_squared)

plt.subplots_adjust(hspace=0.5)
plt.show()
