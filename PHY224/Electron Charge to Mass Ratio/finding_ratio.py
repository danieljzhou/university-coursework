# PHY224 Labs - Millikan Oil Drop
# Daniel Zhou and Yuman Yin

import numpy as np
from scipy import odr
import matplotlib.pyplot as plt
import matplotlib as mpl


# Model Function
def model_function(params, x):
    return params[0] * x


# Loading Data
data = np.loadtxt('constant_current.csv', delimiter=',', skiprows=1,
                  usecols=(0, 1, 2))
data2 = np.loadtxt('constant_voltage.csv', delimiter=',', skiprows=1,
                   usecols=(0, 1, 2))

# Creating a list from each column of data
voltage = data[:, 0]
voltage_unc = data[:, 1]
radius = data[:, 2] / 2
radius = radius * 0.001
radius_unc = np.ones(len(voltage)) * 0.002

current = data2[:, 0]
current_unc = data2[:, 1]

# Calculating our independent and dependent variables and their uncertainties
y = 2 * voltage
y_unc = 2 * voltage_unc

mu_0 = 4 * np.pi * 10 ** -7
turns = 130
coil_radius = 0.15
coil_radius_unc = 0.001
correction = np.array([1, 1, 0.9969154628, 0.9958458437, 0.994809615,
                       0.9935933681, 0.9921782612, 0.9905447396, 0.9891641198,
                       0.9870993184, 0.9847589812, 0.9814127275, 0.9799343243])

B_c = ((4 / 5) ** (3 / 2) * mu_0 * turns * 1.5) / coil_radius
B_c = np.ones(13) * B_c
B_c = B_c * correction
B_c = B_c + 10 * 10 **-5
B_c_unc = B_c * np.sqrt((0.00405 / 1.5) ** 2 + (coil_radius_unc /
                                                      coil_radius) ** 2)
B_c_unc = (B_c ** 2) * 2 * (B_c_unc / B_c)
r_squared_unc = (radius ** 2) * 2 * (radius_unc / radius)
x = radius ** 2 * B_c ** 2
x_unc = x * np.sqrt((B_c_unc / (B_c ** 2)) ** 2 + ((r_squared_unc)/(radius **
                                                                    2)) ** 2)

# Modelling Fit
function = odr.Model(model_function)
model_data = odr.RealData(x, y, sx=x_unc, sy=y_unc)
myodr = odr.ODR(model_data, function, [1])
myoutput = myodr.run()

# Storing Parameters
a = myoutput.beta[0]

# Printing params
print('The parameters for the model are a:', a)
print('The uncertainties for the model are a:', myoutput.sd_beta[0])

# Plotting Dataset
fig, (ax1, ax2) = plt.subplots(2)
ax1.errorbar(x, y, xerr=x_unc, yerr=y_unc, fmt='bo')
ax1.set_title('(rB)$^2$ (m$^2$ $\\cdot$ T$^2$) vs. 2 * Voltage (V)')
ax1.set_xlabel('(rB)$^2$ (m$^2$ $\\cdot$ T$^2$)')
ax1.set_ylabel('2 * Voltage (V)')

model_x = np.linspace(0, 4 * 10**-9, 5000)
model_y = model_function([a], model_x)
ax1.plot(model_x, model_y, color='r', zorder=3)
ax1.legend(['Model', 'Data'], loc='upper left')
equation_text = ('y = ' + str(round(a, 3)) + 'x')
ax1.set_xlim(0, 4 * 10**-9)
ax1.text(2.5 * 10 ** -9, 200, equation_text, color='r')

# Plotting Residuals
y_residuals = y - model_function([a], x)
ax2.plot([0, 4 * 10**-9], [0, 0], color='r')
ax2.errorbar(x, y_residuals, xerr=x_unc, yerr=y_unc, fmt='bo')
ax2.set_title('Residuals')
ax2.set_xlabel('(rB)$^2$ (m$^2$ $\\cdot$ T$^2$)')
ax2.set_ylabel('Difference With Model (mm)')
ax2.legend(['Model', 'Data'], loc='upper left')
ax2.set_xlim(0, 4 * 10**-9)

# Calculating Reduced Chi-Squared
deg_freedom = len(y) - 2
chi_squared = 0
for i in range(len(y)):
    chi_squared += (y_residuals[i] / y_unc[i]) ** 2

chi_squared = chi_squared / deg_freedom

print('The reduced chi-squared value of the model is', chi_squared)

plt.subplots_adjust(hspace=0.5)
plt.show()
