# PHY224 Fitting Exercise 3, Relationship between CO2 and Temperature
# Daniel Zhou
import math

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Loading data
data = np.loadtxt('co2_temp_1000.csv', delimiter=',', skiprows=1, max_rows=996)

# Creating a list from each relevant column of data
year = data[:, 0]
temp_mean = data[:, 1]
temp_std = data[:, 2]
co2_mean = data[:, 3]
co2_std = data[:, 4]

# Filtering only the pre-industrial period
INDUSTRIAL_CUTOFF = 1760
cutoff = np.where(year == INDUSTRIAL_CUTOFF)[0][0]
temp_mean = temp_mean[:cutoff]
temp_std = temp_std[:cutoff]
co2_mean = co2_mean[:cutoff]
co2_std = co2_std[:cutoff]


# Model Function
def log_model(x: float, a: float, b: float) -> float:
    return a * np.log10(x) + b


# Fitting Model
params, covariance = curve_fit(log_model, co2_mean, temp_mean)

# Saving the Parameters
a = params[0]
b = params[1]

# Plotting Dataset
fig, (ax1, ax2) = plt.subplots(2)
ax1.errorbar(co2_mean, temp_mean, yerr=temp_std, fmt='bo')
ax1.set_title('Atmospheric CO2 Concentration vs. Mean Surface Temperature')
ax1.set_xlabel('Atmospheric CO2 (ppm)')
ax1.set_ylabel('Surface Temperature (C°)')
ax1.set_xlim(275, 285)
ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

# Plotting and Labelling Fit Line
model_x = np.linspace(275, 285)
model_y = log_model(model_x, a, b)
ax1.plot(model_x, model_y, color='r')
ax1.legend(['Logarithmic Model', 'Data'], loc='upper left')
equation_text = ('y = ' + str(round(a, 3)) + '(x - 1950) + ' +
                 str(abs(round(b, 3))))
ax1.text(2016, 375, equation_text, color='r')

# Plotting Residuals
y_residuals = temp_mean - log_model(co2_mean, a, b)
ax2.plot([275, 285], [0, 0], color='r')
ax2.errorbar(co2_mean, y_residuals, yerr=temp_std, fmt='bo')
ax2.set_title('Residuals')
ax2.set_xlabel('Atmospheric CO2 (ppm)')
ax2.set_ylabel('Difference With Model (C°)')
ax2.set_xlim(275, 285)
ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
ax2.legend(['Logarithmic Model', 'Data'], loc='lower left')

# Printing the Parameters
print('The parameters are a:', params[0], ' b:', params[1])

# Calculating Parameter Uncertainties
std = np.sqrt(np.diag(covariance))
print('The uncertainties for the parameters are a:', std[0], ' b:', std[1])

# Calculating Reduced Chi-Squared
deg_freedom = len(co2_mean) - 2
chi_squared = 0
for i in range(len(co2_mean)):
    chi_squared += (y_residuals[i] / temp_std[i]) ** 2

reduced_chi_squared = chi_squared / deg_freedom
print('The reduced chi-squared value of the linear model is',
      reduced_chi_squared)

# Show Plots
plt.subplots_adjust(left=0.1, right=0.95, top=0.9, hspace=0.4)
plt.show()
