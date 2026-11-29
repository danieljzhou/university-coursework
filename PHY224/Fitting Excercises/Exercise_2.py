# PHY224 Fitting Exercise 2, Periodic Growth Model
# Daniel Zhou

import numpy as np
import math
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# Utility functions
def year_min(year: int, a: float, b: float, c: float, d: float,
             e: float) -> float:
    year_levels = []
    time = year
    while time < year + 1:
        level = model_function(time, a, b, c, d, e)
        year_levels.append(level)
        time += 0.01

    return min(year_levels)


def year_max(year: int, a: float, b: float, c: float, d: float,
             e: float) -> float:
    year_levels = []
    time = year
    while time < year + 1:
        level = model_function(time, a, b, c, d, e)
        year_levels.append(level)
        time += 0.01

    return max(year_levels)


def key_with_max_value(d: dict) -> int:
    max_key = 0
    current_max = 0
    for k in month_levels:
        if d[k] > current_max:
            current_max = d[k]
            max_key = k

    return max_key


# Loading Data
data = np.loadtxt('co2_mm_mlo.csv', delimiter=',', skiprows=41)

# Creating a list from each relevant column of data
date_temp = data[:, 2]
mean_temp = data[:, 3]
uncertainty_temp = data[:, 7]
months_temp = data[:, 1]

# Changing non-positive uncertainties to the maximum of known uncertainties
date = np.empty(0)
mean = np.empty(0)
uncertainty = np.empty(0)
months = np.empty(0)
new_uncertainty = np.max(uncertainty_temp)
for i in range(len(uncertainty_temp)):
    date = np.append(date, date_temp[i])
    mean = np.append(mean, mean_temp[i])
    months = np.append(months, months_temp[i])
    if uncertainty_temp[i] > 0:
        uncertainty = np.append(uncertainty, uncertainty_temp[i])
    else:
        uncertainty = np.append(uncertainty, new_uncertainty)


# Model Function
def model_function(t: float, a: float, b: float, c: float, d: float,
                   e: float) -> float:
    # Offsetting t by 1950 to put the y-intercept at the year 1950
    return (a * np.sin(2 * np.pi * (t - 1950) - b) + c * (t - 1950) ** 2 +
            d * (t - 1950) + e)


# Fitting model
params, covariance = curve_fit(model_function, date, mean)

a = params[0]
b = params[1]
c = params[2]
d = params[3]
e = params[4]

# Plotting Dataset
fig, (ax1, ax2) = plt.subplots(2)
ax1.errorbar(date, mean, yerr=uncertainty, ls='None')
ax1.scatter(date, mean, color='b', s=10)
ax1.set_title('Monthly Mean Atmospheric CO2 Concentration at Mauna Loa')
ax1.set_xlabel('Year')
ax1.set_ylabel('Atmospheric CO2 (ppm)')
ax1.set_xlim(date[0] - 1, date[-1] + 1)
ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

# Plotting Periodic Growth Fit Line
model_x = np.linspace(1950, 2030, 5000)
model_y = model_function(model_x, a, b, c, d, e)
ax1.plot(model_x, model_y, color='r', zorder=3)
ax1.legend(['Periodic Growth Model', 'Data'], loc='upper left')
equation_text = ('y = ' + str(round(a)) + r'sin(2$\pi$(x - 1950) - ' +
                 str(round(b, 3)) + ') + ' + str(round(c, 3)) +
                 '(x - 1950)$^2$ + ' + str(round(d, 3)) + '(x - 1950) + ' +
                 str(round(e, 3)))
ax1.text(1990, 315, equation_text, color='r')

# Plotting Residuals
y_residuals = mean - model_function(date, a, b, c, d, e)
ax2.plot([1950, 2030], [0, 0], color='r')
ax2.errorbar(date, y_residuals, yerr=uncertainty, ls='None', color='b',
             elinewidth=1)
ax2.scatter(date, y_residuals, color='b', s=10)
ax2.set_title('Residuals')
ax2.set_xlabel('Year')
ax2.set_ylabel('Difference With Model (ppm)')
ax2.set_xlim(date[0] - 1, date[-1] + 1)
ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
ax2.legend(['Periodic Growth Model', 'Data'], loc='lower left')

# Printing the Parameters
print('The model parameters are a:', params[0], ' b:', params[1], ' c:',
      params[2], ' d:', params[3], ' e:', params[4])

# Calculating Parameter Uncertainties
std = np.sqrt(np.diag(covariance))
print('The uncertainties for the parameters are a:', std[0], ' b:', std[1],
      ' c:', std[2], ' d:', std[3], ' e:', std[4])

# Calculating Reduced Chi-Squared
deg_freedom = len(date) - len(params)
chi_squared = 0
for i in range(len(date)):
    chi_squared += (y_residuals[i] / uncertainty[i]) ** 2

reduced_chi_squared = chi_squared / deg_freedom
print('The reduced chi-squared value of the periodic growth model is',
      reduced_chi_squared)

# Making predictions
# Which month has the highest CO2 levels?
month_levels = {}
pre_1990 = {}
post_1990 = {}
for i in range(len(date)):
    month = months[i]
    if month in month_levels:
        month_levels[month] += mean[i]
    else:
        month_levels[month] = mean[i]

    if math.floor(date[i]) < 1990:
        if month in pre_1990:
            pre_1990[month] += mean[i]
        else:
            pre_1990[month] = mean[i]

    if math.floor(date[i]) >= 1990:
        if month in post_1990:
            post_1990[month] += mean[i]
        else:
            post_1990[month] = mean[i]

print('The month with the highest CO2 value:', key_with_max_value(month_levels))
print('The month with the highest CO2 value before 1990:',
      key_with_max_value(pre_1990))
print('The month with the highest CO2 value after 1990:',
      key_with_max_value(post_1990))

# When CO2 will double pre-industrial levels?
# When will the CO2 minimum pass the CO2 maximum in 2000?
doubled = False
max_passed = False
max_2000 = year_max(2000, a, b, c, d, e)
t_i = 2000
while not doubled or not max_passed:
    co2_level = model_function(t_i, a, b, c, d, e)
    if co2_level >= (285 * 2):
        doubled = True
        print('The CO2 levels will double the pre-industrial CO2 in', t_i)

    if year_min(math.floor(t_i), a, b, c, d, e) > max_2000 and not max_passed:
        max_passed = True
        print('The CO2 maximum in 2000 will be passed by the CO2 minimum in',
              math.floor(t_i))

    t_i += 0.08

# Show Plot
plt.subplots_adjust(hspace=0.4)
plt.show()
