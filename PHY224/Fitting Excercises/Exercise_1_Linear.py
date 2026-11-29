# PHY224 Fitting Exercise 1, Linear Model
# Daniel Zhou

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# Loading Data since 2004
data = np.loadtxt('co2_annmean_mlo.csv', delimiter=',', skiprows=89)

# Creating a list from each column of data
x = data[:, 0]
y = data[:, 1]
uncertainty = data[:, 2]


# Model Function
def linear_model(t: float, a: float, b: float) -> float:
    # Offsetting t by 1950 to put the y-intercept at the year 1950
    return a * (t - 1950) + b


# Fitting Model
params, covariance = curve_fit(linear_model, x, y, sigma=uncertainty)
a = params[0]
b = params[1]

# Plotting Dataset
fig, (ax1, ax2) = plt.subplots(2)
ax1.errorbar(x, y, yerr=uncertainty, fmt='bo')
ax1.set_title('Mean Atmospheric CO2 Concertation at Mauna Loa')
ax1.set_xlabel('Year')
ax1.set_ylabel('Atmospheric CO2 (ppm)')
ax1.set_xlim(2003, 2024)
ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

# Plotting and Labelling  Linear Fit Line
model_x = np.linspace(2000, 2030, 3)
model_y = linear_model(model_x, a, b)
ax1.plot(model_x, model_y, color='r')
ax1.legend(['Linear Model', 'Data'], loc='upper left')
equation_text = ('y = ' + str(round(a, 3)) + '(x - 1950) + ' +
                 str(abs(round(b, 3))))
ax1.text(2016, 375, equation_text, color='r')

# Plotting Residuals
y_residuals = y - linear_model(x, a, b)
ax2.plot([2000, 2030], [0, 0], color='r')
ax2.errorbar(x, y_residuals, yerr=uncertainty, fmt='bo')
ax2.set_title('Residuals')
ax2.set_xlabel('Year')
ax2.set_ylabel('Difference With Model (ppm)')
ax2.set_xlim(2003, 2024)
ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
ax2.legend(['Linear Model', 'Data'], loc='lower left')

# Printing the Parameters
print('The linear model parameters are a:', params[0], ' b:', params[1])

# Calculating Parameter Uncertainties
std = np.sqrt(np.diag(covariance))
print('The uncertainties for the parameters are a:', std[0], ' b:', std[1])

# Calculating Reduced Chi-Squared
deg_freedom = len(x) - 2
chi_squared = 0
for i in range(len(x)):
    chi_squared += (y_residuals[i] / uncertainty[i]) ** 2

reduced_chi_squared = chi_squared / deg_freedom
print('The reduced chi-squared value of the linear model is',
      reduced_chi_squared)

# Making Predictions
print('A linear model predicts the CO2 concentration in 1960 was ' +
      str(linear_model(1960, a, b)) + ' ppm')
print('A linear model predicts the CO2 concentration in 2060 will be ' +
      str(linear_model(2060, a, b)) + ' ppm')

# Show Plot
plt.subplots_adjust(hspace=0.5)
plt.show()
