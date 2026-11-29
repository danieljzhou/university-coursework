import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from datetime import datetime, date, time
from matplotlib.ticker import MaxNLocator
from uncertainties import ufloat
from uncertainties.umath import *


# Model function (WIP):
def model_function(t: float, a, b, c, d, e, f, g, h, i):
    return a * (np.e ** (-b * t)) * np.sin(c * t + d) + e * (np.e ** (-f * t)) * np.sin(g * t + h) + i


# Function to convert time format in files to float:
def convert_time(t: str) -> float:
    datetime_type = datetime.strptime(t, '%H:%M:%S.%f').time()
    deltatime_type = datetime.combine(date.min, datetime_type) - datetime.min
    return deltatime_type.total_seconds()


def find_g(period: float, no_balls_eq: float, with_balls_eq: float):
    # Constants
    R = (0.06376 + 0.06377) / 4
    M = (1.4754 + 1.4729) / 2
    W = 0.029
    D = 0.05
    L = 4.59

    theta = abs(with_balls_eq - no_balls_eq) / (2 * L)
    G = 4 * theta * (np.pi ** 2) * (D * (R + W/2 - (D * np.sin(theta))) ** 2) / ((period ** 2) * M * np.cos(theta))
    return G


no_balls_data = np.loadtxt('cavendish_jan_27.txt',
                           converters={0: lambda t: convert_time(t)},
                           delimiter='	', skiprows=2, max_rows=737)

cw_data = np.loadtxt('cavendish_jan_27.txt',
                     converters={0: lambda t: convert_time(t)},
                     delimiter='	', skiprows=779, max_rows=3408)

ccw_data = np.loadtxt('cavendish_jan_27.txt',
                      converters={0: lambda t: convert_time(t)},
                      delimiter='	', skiprows=4187, max_rows=2745)


# Creating a list from each column of data
no_balls_time = no_balls_data[:, 0]
no_balls_time = [x - no_balls_time[0] for x in no_balls_time]
no_balls_time_uncertainty = np.ones(len(no_balls_time)) * 0.5
no_balls_position = no_balls_data[:, 1]
no_balls_position_uncertainty = np.ones(len(no_balls_position)) * 0.001
no_balls_eq = np.mean(no_balls_position)

cw_time = cw_data[:, 0]
cw_time = [x - cw_time[0] for x in cw_time]
cw_position = cw_data[:, 1]
cw_position_uncertainty = np.ones(len(cw_position)) * 0.001
for i in range(len(cw_position)):
    if np.round(cw_position[i], 1) == 0:
        cw_position[i] = (cw_position[i + 1] + cw_position[i - 1]) / 2

ccw_time = ccw_data[:, 0]
ccw_time = [x - ccw_time[0] for x in ccw_time]
ccw_position = ccw_data[:, 1]
ccw_position_uncertainty = np.ones(len(ccw_position)) * 0.001
for i in range(len(ccw_position)):
    if np.round(ccw_position[i], 2) == 0:
        ccw_position[i] = (ccw_position[i + 1] + ccw_position[i - 1]) / 2

# Modelling Fit
initial_guesses = [1, 1, 1, 1, 1, 1, 1, 1, 0.2]
cw_params, cw_covariance = curve_fit(model_function, cw_time, cw_position,
                                     sigma=cw_position_uncertainty,
                                     p0=initial_guesses)

initial_guesses = [1, 1, 1, 1, 1, 1, 1, 1, 0.15]
ccw_params, ccw_covariance = curve_fit(model_function, ccw_time, ccw_position,
                                       sigma=ccw_position_uncertainty,
                                       p0=initial_guesses)

(a1, b1, c1, d1, e1, f1, g1, h1, i1) = cw_params
(a2, b2, c2, d2, e2, f2, g2, h2, i2) = ccw_params

# Plotting No Balls
plt.rcParams.update({'font.size': 20})
fig1, ax1 = plt.subplots()
ax1.errorbar(no_balls_time, no_balls_position, xerr=no_balls_time_uncertainty,
             yerr=no_balls_position_uncertainty, fmt='bo', elinewidth=1, markersize=5)
ax1.set_title('No Balls Plot: X-Position vs. Time')
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Position (m)')
ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

plt.rcParams.update({'font.size': 10})

# Plotting Clockwise
fig2, (ax2, ax3) = plt.subplots(2)
ax2.plot(cw_time, cw_position)
ax2.set_title('Clockwise Balls Plot: X-Position vs. Time')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('Position (m)')
ax2.xaxis.set_major_locator(MaxNLocator(integer=True))

model_x = np.linspace(0, 3500, 100000)
model_y = model_function(model_x, a1, b1, c1, d1, e1, f1, g1, h1, i1)
ax2.plot(model_x, model_y, color='r', zorder=3)
ax2.legend(['Data', 'Model'], loc='upper left')
equation_text = 'y = something'
ax2.text(120, 280, equation_text, color='r')

# Plotting Residuals
y_residuals = []
cw_time = np.array(cw_time)
y_residuals = cw_position - model_function(cw_time, a1, b1, c1, d1, e1, f1, g1, h1, i1)
ax3.plot([0, 3500], [0, 0], color='r')
ax3.errorbar(cw_time, y_residuals, yerr=cw_position_uncertainty, fmt='bo')
ax3.set_title('Clockwise Residuals')
ax3.set_xlabel('Time (s)')
ax3.set_ylabel('Difference With Model (m)')
ax3.xaxis.set_major_locator(MaxNLocator(integer=True))
ax3.legend(['Model', 'Data'], loc='upper left')
fig2.subplots_adjust(hspace=0.35)

# Calculating Reduced Chi-Squared
deg_freedom = len(cw_time) - len(cw_params)
cw_chi_squared = 0
for i in range(len(cw_time)):
    cw_chi_squared += (y_residuals[i] / cw_position_uncertainty[i]) ** 2

cw_chi_squared = cw_chi_squared / deg_freedom

# Plotting Counterclockwise
fig3, (ax4, ax5) = plt.subplots(2)
ax4.plot(ccw_time, ccw_position)
ax4.set_title('Counterclockwise Balls Plot: X-Position vs. Time')
ax4.set_xlabel('Time (s)')
ax4.set_ylabel('Position (m)')
ax4.xaxis.set_major_locator(MaxNLocator(integer=True))

model_x = np.linspace(0, 3000, 100000)
model_y = model_function(model_x, a2, b2, c2, d2, e2, f2, g2, h2, i2)
ax4.plot(model_x, model_y, color='r', zorder=3)
ax4.legend(['Data', 'Model'], loc='upper left')
equation_text = 'y = something'
ax4.text(120, 280, equation_text, color='r')

# Plotting Residuals
ccw_time = np.array(ccw_time)
y_residuals = ccw_position - model_function(ccw_time, a2, b2, c2, d2, e2, f2, g2, h2, i2)
ax5.plot([0, 3000], [0, 0], color='r')
ax5.errorbar(ccw_time, y_residuals, yerr=ccw_position_uncertainty, fmt='bo')
ax5.set_title('Counterclockwise Residuals')
ax5.set_xlabel('Time (s)')
ax5.set_ylabel('Difference With Model (m)')
ax5.xaxis.set_major_locator(MaxNLocator(integer=True))
ax5.legend(['Model', 'Data'], loc='upper left')
fig3.subplots_adjust(hspace=0.35)

# Calculating Reduced Chi-Squared
deg_freedom = len(ccw_time) - len(ccw_params)
ccw_chi_squared = 0
for i in range(len(ccw_time)):
    ccw_chi_squared += (y_residuals[i] / ccw_position_uncertainty[i]) ** 2

ccw_chi_squared = ccw_chi_squared / deg_freedom

cw_eq = i1
cw_period = 2 * np.pi / np.sqrt(g1 ** 2 - f1 ** 2)
ccw_eq = i2
ccw_period = 2 * np.pi / np.sqrt(c2 ** 2 - b2 ** 2)

cw_error = np.sqrt(np.diag(cw_covariance))
ccw_error = np.sqrt(np.diag(ccw_covariance))
cw_param_list = []
ccw_param_list = []
for i in range(len(cw_params)):
    cw_param_list.append(ufloat(cw_params[i], cw_error[i]))
    ccw_param_list.append(ufloat(ccw_params[i], ccw_error[i]))

print("Clockwise:", cw_param_list)
print("Counterclockwise:", ccw_param_list)

if __name__ == '__main__':
    print("No balls equilibrium:", no_balls_eq)
    print("Clockwise equilibrium:", cw_eq)
    print("Counterclockwise equilibrium:", ccw_eq)
    print("Clockwise reduced chi-squared:", cw_chi_squared)
    print("Counterclockwise reduced chi-squared:", ccw_chi_squared)
    print("Clockwise G value:", find_g(cw_period, no_balls_eq, cw_eq))
    print("Counterclockwise G value:", find_g(ccw_period, no_balls_eq, ccw_eq))
    plt.show()

