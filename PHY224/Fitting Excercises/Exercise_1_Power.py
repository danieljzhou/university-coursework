# PHY224 Fitting Exercise 1, Linear Model
# Daniel Zhou

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# Loading Data
data = np.loadtxt('co2_annmean_mlo.csv', delimiter=',', skiprows=44)

# Creating a list from each column of data
x = data[:, 0]
y = data[:, 1]
uncertainty = data[:, 2]


# Model Functions
def quadratic_model(t: float, a: float, b: float, c: float) -> float:
    # Offsetting t by 1950 to put the y-intercept at the year 1950
    return a * (t - 1950) ** 2 + b * (t - 1950) + c


def arbitrary_power_model(t: float, a: float, b: float, c: float,
                          d: float) -> float:
    # Offsetting t by 1950 to put the y-intercept at the year 1950
    return a * (t - 1950) ** b + c * (t - 1950) + d


# Fitting Model
q_params, q_covariance = curve_fit(quadratic_model, x, y)
e_params, e_covariance = curve_fit(arbitrary_power_model, x, y)

# Saving the Parameters
q_a = q_params[0]
q_b = q_params[1]
q_c = q_params[2]

e_a = e_params[0]
e_b = e_params[1]
e_c = e_params[2]
e_d = e_params[3]

# Plotting Dataset
fig, ((ax1, ax3), (ax2, ax4)) = plt.subplots(2, 2)
ax1.errorbar(x, y, yerr=uncertainty, fmt='bo')
ax1.set_title('Mean Atmospheric CO2 Concertation at Mauna Loa')
ax1.set_xlabel('Year')
ax1.set_ylabel('Atmospheric CO2 (ppm)')
ax1.set_xlim(1958, 2024)
ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

ax3.errorbar(x, y, yerr=uncertainty, fmt='bo')
ax3.set_title('Mean Atmospheric CO2 Concertation at Mauna Loa')
ax3.set_xlabel('Year')
ax3.set_ylabel('Atmospheric CO2 (ppm)')
ax3.set_xlim(1958, 2024)
ax3.xaxis.set_major_locator(MaxNLocator(integer=True))

# Plotting and Labelling Quadratic Fit Line
q_model_x = np.linspace(1950, 2030, 5000)
q_model_y = quadratic_model(q_model_x, q_a, q_b, q_c)
ax1.plot(q_model_x, q_model_y, color='r', zorder=3)
ax1.legend(['Quadratic Model', 'Data'], loc='upper left')
equation_text = ('y = ' + str(round(q_a, 3)) + '(x - 1950)$^2$ + ' +
                 str(round(q_b, 3)) + '(x - 1950) + ' + str(round(q_c, 3)))
ax1.text(1984, 320, equation_text, color='r')

# Plotting Quadratic Residuals
q_y_residuals = y - quadratic_model(x, q_a, q_b, q_c)
ax2.plot([1950, 2030], [0, 0], color='r')
ax2.errorbar(x, q_y_residuals, yerr=uncertainty, fmt='bo')
ax2.set_title('Residuals')
ax2.set_xlabel('Year')
ax2.set_ylabel('Difference With Model (ppm)')
ax2.set_xlim(1958, 2024)
ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
ax2.legend(['Quadratic Model', 'Data'], loc='upper left')


# Plotting and Labelling Arbitrary Power Fit Line
e_model_x = np.linspace(1950, 2030, 5000)
e_model_y = arbitrary_power_model(e_model_x, e_a, e_b, e_c, e_d)
ax3.plot(e_model_x, e_model_y, color='r', zorder=3)
ax3.legend(['Arbitrary Power Model', 'Data'], loc='upper left')
equation_text = ('y = ' + str(round(e_a, 3)) + '(x - 1950)$^{' +
                 str(round(e_b, 3)) + '}$ + ' + str(round(e_c, 3)) +
                 '(x - 1950) + ' + str(round(e_d, 3)))
ax3.text(1980, 315, equation_text, color='r')

# Plotting Arbitrary Power Residuals
e_y_residuals = y - arbitrary_power_model(x, e_a, e_b, e_c, e_d)
ax4.plot([1950, 2030], [0, 0], color='r')
ax4.errorbar(x, e_y_residuals, yerr=uncertainty, fmt='bo')
ax4.set_title('Residuals')
ax4.set_xlabel('Year')
ax4.set_ylabel('Difference With Model (ppm)')
ax4.set_xlim(1958, 2024)
ax4.xaxis.set_major_locator(MaxNLocator(integer=True))
ax4.legend(['Arbitrary Power Model', 'Data'], loc='upper left')

# Printing the Parameters
print('The quadratic model parameters are a:', q_params[0], ' b:', q_params[1],
      ' c:', q_params[2])
print('The arbitrary power model parameters are a:', e_params[0], ' b:',
      e_params[1], ' c:', e_params[2], ' d:', e_params[3])

# Calculating Parameter Uncertainties
q_std = np.sqrt(np.diag(q_covariance))
e_std = np.sqrt(np.diag(e_covariance))

print('The uncertainties for the quadratic model parameters are a:', q_std[0],
      ' b:', q_std[1], ' c:', q_std[2])
print('The uncertainties for the arbitrary power parameters are a:', e_std[0],
      ' b:', e_std[1], ' c:', e_std[2], ' d:', e_std[3])

# Calculating Reduced Chi-Squared for Quadratic Model
deg_freedom = len(x) - len(q_params)
chi_squared = 0
for i in range(len(x)):
    chi_squared += (q_y_residuals[i] / uncertainty[i]) ** 2

quadratic_reduced_chi_squared = chi_squared / deg_freedom
print('The reduced chi-squared value of the quadratic model is',
      quadratic_reduced_chi_squared)

# Calculating Reduced Chi-Squared for Arbitrary Power Model
deg_freedom = len(x) - len(e_params)
chi_squared = 0
for i in range(len(x)):
    chi_squared += (e_y_residuals[i] / uncertainty[i]) ** 2

non_integer_power_reduced_chi_squared = chi_squared / deg_freedom
print('The reduced chi-squared value of the arbitrary power model is',
      non_integer_power_reduced_chi_squared)

# Making Predictions
print('A quadratic model predicts the CO2 concentration in 1960 was ' +
      str(quadratic_model(1960, q_a, q_b, q_c)) + ' ppm')
print('A quadratic model predicts the CO2 concentration in 2060 will be ' +
      str(quadratic_model(2060, q_a, q_b, q_c)) + ' ppm')

print('An arbitrary power model predicts the CO2 concentration in 1960 was ' +
      str(arbitrary_power_model(1960, e_a, e_b, e_c, e_d)) + ' ppm')
print('An arbitrary power model predicts the CO2 concentration in 2060 will be '
      + str(arbitrary_power_model(2060, e_a, e_b, e_c, e_d)) + ' ppm')

# Show Plot
plt.subplots_adjust(left=0.1, right=0.95, top=0.9, hspace=0.4)
plt.show()
