# PHY224 Labs - Millikan Oil Drop
# Daniel Zhou and Yuman Yin

import numpy as np
from scipy import odr
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams["axes.formatter.limits"] = [-10, 6]


# Model Function
def model_function(params, x):
    return params[0] * x + params[1]


# Loading Data
data = np.loadtxt('constant_voltage.csv', delimiter=',', skiprows=1,
                  usecols=(0, 1, 2))

# Creating a list from each column of data
current = data[:, 0]
current_unc = data[:, 1]
radius = data[:, 2] / 2
radius = radius * 0.001
radius_unc = np.ones(len(current)) * 0.002

# Calculating our independent and dependent variables and their uncertainties
x = 1 / radius
x_unc = (radius_unc / radius) * x

mu_0 = 4 * np.pi * 10**-7
turns = 130
coil_radius = 0.15
coil_radius_unc = 0.001
correction = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0.9959445134, 0.9948177544,
                       0.9934766181, 0.9910111218, 0.9890292863, 0.9841407474,
                       0.9760298642, 0.9653154311])

y = ((4/5) ** (3/2) * mu_0 * turns * current) / coil_radius
y = y * correction
y_unc = y * np.sqrt((current_unc / current)**2 + (coil_radius_unc /
                                                  coil_radius)**2)

# Modelling Fit
function = odr.Model(model_function)
model_data = odr.RealData(x, y, sx=x_unc, sy=y_unc)
myodr = odr.ODR(model_data, function, [0.0000337213, 50 * 10**-6])
myoutput = myodr.run()

# Storing Parameters
a = myoutput.beta[0]
b = myoutput.beta[1]

# Printing params
print('The parameters for the model are a:', a, ' b:', b)
print('The uncertainties for the model are a:', myoutput.sd_beta[0], ' b:',
      myoutput.sd_beta[1])

# Plotting Dataset
fig, (ax1, ax2) = plt.subplots(2)
ax1.errorbar(x, y, xerr=x_unc, yerr=y_unc, fmt='bo')
ax1.set_title('1/radius (m$^{-1}$) vs. Magnetic Field of Helmholtz Coils (T)')
ax1.set_xlabel('1/radius (m$^{-1}$)')
ax1.set_ylabel('Magnetic Field of Helmholtz Coils (T)')

model_x = np.linspace(16, 55, 5000)
model_y = model_function([a, b], model_x)
ax1.plot(model_x, model_y, color='r', zorder=3)
ax1.set_xlim(16, 55)
ax1.legend(['Model', 'Data'], loc='upper left')
equation_text = ('y = ' + str(round(a, 10)) + 'x + ' + str(round(b, 10)))
ax1.text(40, .001, equation_text, color='r')

# Plotting Residuals
y_residuals = y - model_function([a, b], x)
ax2.plot([16, 55], [0, 0], color='r')
ax2.errorbar(x, y_residuals, xerr=x_unc, yerr=y_unc, fmt='bo')
ax2.set_title('Residuals')
ax2.set_xlabel('1/radius (m$^{-1}$)')
ax2.set_ylabel('Difference With Model (m)')
ax2.set_xlim(16, 55)
ax2.legend(['Model', 'Data'], loc='upper left')

# Calculating Reduced Chi-Squared
deg_freedom = len(x) - 2
chi_squared = 0
for i in range(len(x)):
    chi_squared += (y_residuals[i] / y_unc[i]) ** 2

reduced_chi_squared = chi_squared / deg_freedom

print('The reduced chi-squared value of the model is', reduced_chi_squared)

plt.subplots_adjust(hspace=0.5)
plt.show()
