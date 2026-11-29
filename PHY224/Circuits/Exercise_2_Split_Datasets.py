# PHY224 Circuit Exercise 2, Light Bulb Power Law
# February 9, 2025
# Daniel Zhou and Yuman Yin

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# Loading Data
data = np.loadtxt('Raw Data - Light Bulb.csv',
                  usecols=(0, 1, 2, 3), delimiter=',', skiprows=1)

# Creating a list from each column of data
voltage = data[:, 0]
voltage_unc = data[:, 1]
current = data[:, 2]
current_unc = data[:, 3]


# Model Function
def offset_model(x: float, a: float, b: float, c: float) -> float:
    return a * (x ** b) + c


# Fitting Models
s_params, s_covariance = (
    curve_fit(offset_model, voltage[:10], current[:10], sigma=current_unc[:10]))
s_a = s_params[0]
s_b = s_params[1]
s_c = s_params[2]

l_params, l_covariance = (
    curve_fit(offset_model, voltage[10:], current[10:], sigma=current_unc[10:]))
l_a = l_params[0]
l_b = l_params[1]
l_c = l_params[2]

# Plotting Dataset (Small Values)
fig1, (ax1, ax2) = plt.subplots(2)
fig2, (ax3, ax4) = plt.subplots(2)

ax1.errorbar(voltage[:10], current[:10], xerr=voltage_unc[:10],
             yerr=current_unc[:10], fmt='bo')
ax1.set_title('Voltage (V) vs. Current (mA) Through a Light Bulb '
              '(Smaller Voltages)')
ax1.set_xlabel('Voltage (V)')
ax1.set_ylabel('Current (mA)')

# Plotting and Labelling Offset Model Line
model_x = np.linspace(0, 20, 100000)
model_y = offset_model(model_x, s_a, s_b, s_c)
ax1.plot(model_x, model_y, color='m', zorder=3, alpha=0.5)
ax1.legend(['Offset Model', 'Data'], loc='upper left')
equation_text = ('y = ' + str(round(s_a, 3)) + 'x$^{' +
                 str(round(s_b, 3)) + '}$ - ' + str(abs(round(s_c, 3))))
ax1.text(0.4, 3, equation_text, color='m')
ax1.set_xlim(0, 0.6)
ax1.set_ylim(-1, 11)

# Plotting Residuals
y_residuals = current[:10] - offset_model(voltage[:10], s_a, s_b, s_c)
ax2.plot([0, 20], [0, 0], color='m')
ax2.errorbar(voltage[:10], y_residuals, xerr=voltage_unc[:10],
             yerr=current_unc[:10], fmt='bo')
ax2.set_title('Residuals')
ax2.set_xlabel('Voltage (V)')
ax2.set_ylabel('Difference With Model (mA)')
ax2.set_xlim(0, 0.6)
ax2.legend(['Offset Model', 'Data'], loc='lower left')

# Plotting Dataset (Large Values)
ax3.errorbar(voltage[10:], current[10:], xerr=voltage_unc[10:],
             yerr=current_unc[10:], fmt='bo')
ax3.set_title('Voltage (V) vs. Current (mA) Through a Light Bulb '
              '(Larger Voltages)')
ax3.set_xlabel('Voltage (V)')
ax3.set_ylabel('Current (mA)')

# Plotting and Labelling Offset Model Line
model_x = np.linspace(0, 20, 100000)
model_y = offset_model(model_x, l_a, l_b, l_c)
ax3.plot(model_x, model_y, color='m', zorder=3, alpha=0.5)
ax3.legend(['Offset Model', 'Data'], loc='upper left')
equation_text = ('y = ' + str(round(l_a, 3)) + 'x$^{' +
                 str(round(l_b, 3)) + '}$ - ' + str(abs(round(l_c, 3))))
ax3.text(8, 15, equation_text, color='m')
ax3.set_xlim(0, 11)

# Plotting Residuals
y_residuals = current[10:] - offset_model(voltage[10:], l_a, l_b, l_c)
ax4.plot([0, 20], [0, 0], color='m')
ax4.errorbar(voltage[10:], y_residuals, xerr=voltage_unc[10:],
             yerr=current_unc[10:], fmt='bo')
ax4.set_title('Residuals')
ax4.set_xlabel('Voltage (V)')
ax4.set_ylabel('Difference With Model (mA)')
ax4.set_xlim(0, 11)
ax4.legend(['Offset Model', 'Data'], loc='lower left')

# Printing the Parameters
print('The parameters for the small values model are a:', s_a,
      ' b:', s_b, ' c:', s_c)
print('The parameters for the large values model are a:', l_a,
      ' b:', l_b, ' c:', l_c)

# Calculating Parameter Uncertainties
s_std = np.sqrt(np.diag(s_covariance))
l_std = np.sqrt(np.diag(l_covariance))
print('The uncertainties for the small values model are a:', s_std[0],
      ' b:', s_std[1], ' c:', s_std[2])
print('The uncertainties for the large values model are a:', s_std[0],
      ' b:', s_std[1], ' c:', s_std[2])

# Calculating Reduced Chi-Squared
# Small Values Model
y_residuals = current[:10] - offset_model(voltage[:10], s_a, s_b, s_c)
deg_freedom = len(voltage[:10]) - 2
chi_squared = 0
for i in range(len(voltage[:10])):
    chi_squared += (y_residuals[i] / current_unc[i]) ** 2

reduced_chi_squared = chi_squared / deg_freedom
print('The reduced chi-squared value of the offset model is',
      reduced_chi_squared)

# Large Values
y_residuals = current[10:] - offset_model(voltage[10:], l_a, l_b, l_c)
deg_freedom = len(voltage[10:]) - 2
chi_squared = 0
for i in range(len(voltage[10:])):
    chi_squared += (y_residuals[i] / current_unc[i + 10]) ** 2

reduced_chi_squared = chi_squared / deg_freedom
print('The reduced chi-squared value of the offset model is',
      reduced_chi_squared)

# Show Plot
fig1.subplots_adjust(hspace=0.5)
fig2.subplots_adjust(hspace=0.5)
plt.show()
