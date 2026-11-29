import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from datetime import datetime, date, time
from matplotlib.ticker import MaxNLocator
from uncertainties import ufloat
from uncertainties.umath import *


# Model function (WIP):
def model_function(t: float, a, b, c, d, e, f, g, h, i):
    return (a * (np.e ** (-b * t)) * np.sin(c * t + d) + e * (np.e ** (-f * t))
            * np.sin(g * t + h) + i)


# Function to convert time format in files to float:
def convert_time(t: str) -> float:
    datetime_type = datetime.strptime(t, '%H:%M:%S.%f').time()
    deltatime_type = datetime.combine(date.min, datetime_type) - datetime.min
    return deltatime_type.total_seconds()


def find_g(period: float, no_balls_eq: float, with_balls_eq: float):
    # Constants
    R = (ufloat(0.06376, 0.00007) + ufloat(0.06377, 0.00006)) / 4
    M = (ufloat(1.4754, 0.0001) + ufloat(1.4729, 0.0001)) / 2
    W = ufloat(0.029, 0.001)
    D = ufloat(0.1, 0.001) / 2
    L = ufloat(4.59, 0.01)

    theta = np.abs(with_balls_eq - no_balls_eq) / (2 * L)
    G = (4 * theta * (np.pi ** 2) * (D * (R + (W/2) - (D * sin(theta))) ** 2) /
         ((period ** 2) * M * cos(theta)))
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
no_balls_position = no_balls_data[:, 1]
no_balls_position_uncertainty = np.ones(len(no_balls_position)) * 0.001
no_balls_eq = ufloat(np.mean(no_balls_position), np.std(no_balls_position))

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

cw_error = np.sqrt(np.diag(cw_covariance))
ccw_error = np.sqrt(np.diag(ccw_covariance))

cw_param_list = []
ccw_param_list = []
for i in range(len(cw_params)):
    cw_param_list.append(ufloat(cw_params[i], cw_error[i]))
    ccw_param_list.append(ufloat(ccw_params[i], ccw_error[i]))

cw_eq = cw_param_list[-1]
cw_period = 2 * np.pi / sqrt(cw_param_list[6] ** 2 - cw_param_list[5] ** 2)
ccw_eq = ccw_param_list[-1]
ccw_period = 2 * np.pi / sqrt(ccw_param_list[2] ** 2 - ccw_param_list[1] ** 2)

if __name__ == '__main__':
    print("No balls equilibrium:", no_balls_eq)
    print("Clockwise equilibrium:", cw_eq)
    print("Clockwise period:", cw_period)
    print("Counterclockwise equilibrium:", ccw_eq)
    print("Counterclockwise period:", ccw_period)
    print("Clockwise G value:", find_g(cw_period, no_balls_eq, cw_eq))
    print("Counterclockwise G value:", find_g(ccw_period, no_balls_eq, ccw_eq))
    plt.show()
