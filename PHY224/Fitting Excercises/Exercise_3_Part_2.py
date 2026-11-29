# PHY224 Fitting Exercise 3, Pre- and Fully Industrial Histograms
# Daniel Zhou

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

# Splitting the data into pre-industrial and industrial periods
PRE_INDUSTRIAL_CUTOFF = 1760
FULLY_INDUSTRIAL_CUTOFF = 1850
cutoff_1 = np.where(year == PRE_INDUSTRIAL_CUTOFF)[0][0]
cutoff_2 = np.where(year == FULLY_INDUSTRIAL_CUTOFF)[0][0]
pre_year, post_year = year[:cutoff_1], year[cutoff_2:]
pre_temp_mean, post_temp_mean = temp_mean[:cutoff_1], temp_mean[cutoff_2:]
pre_temp_std, post_temp_std = temp_std[:cutoff_1], temp_std[cutoff_2:]
pre_co2_mean, post_co2_mean = co2_mean[:cutoff_1], co2_mean[cutoff_2:]
pre_co2_std, post_co2_std = co2_std[:cutoff_1], co2_std[cutoff_2:]

# Making sure bin sizes match up
temp_bin_size = 0.025
temp_bin = [np.min(pre_temp_mean)]
right_end = np.min(pre_temp_mean) + temp_bin_size
while right_end < np.max(post_temp_mean):
    temp_bin.append(right_end)
    right_end += temp_bin_size

co2_bin_size = 0.6
pre_co2_bin = [np.min(pre_co2_mean)]
right_end = np.min(pre_co2_mean) + co2_bin_size
while right_end < np.max(pre_co2_mean):
    pre_co2_bin.append(right_end)
    right_end += co2_bin_size

post_co2_bin = [np.min(post_co2_mean)]
right_end = np.min(post_co2_mean) + (8 * co2_bin_size)
while right_end < np.max(post_co2_mean):
    post_co2_bin.append(right_end)
    right_end += 8 * co2_bin_size

# Plotting histograms
fig, (ax1, ax2) = plt.subplots(1, 2)
ax1.hist(pre_temp_mean, label='Pre-' + str(PRE_INDUSTRIAL_CUTOFF),
         bins=temp_bin, density=True, alpha=0.5)
ax1.hist(post_temp_mean, label='Post-' + str(FULLY_INDUSTRIAL_CUTOFF),
         bins=temp_bin, density=True, alpha=0.5)
ax1.legend(loc='upper right')
ax1.set_title('Distribution of Mean Surface Temperature')
ax1.set_xlabel('Surface Temperature (C°)')
ax1.set_ylabel('Probability Density')

ax2.hist(pre_co2_mean, label='Pre-' + str(PRE_INDUSTRIAL_CUTOFF),
         bins=pre_co2_bin, density=True, alpha=0.5)
ax2.hist(post_co2_mean, label='Post-' + str(FULLY_INDUSTRIAL_CUTOFF),
         bins=post_co2_bin, density=True, alpha=0.5)
ax2.legend(loc='upper right')
ax2.set_title('Distribution of Mean Atmospheric CO2 Concentration')
ax2.set_xlabel('Atmospheric CO2 (ppm)')
ax2.set_ylabel('Probability Density')

# Calculate the mean and standard deviation of each period
pre_period_temp_mean = np.mean(pre_temp_mean)
pre_period_temp_std = np.std(pre_temp_mean)
post_period_temp_mean = np.mean(post_temp_mean)
post_period_temp_std = np.std(post_temp_mean)
pre_period_co2_mean = np.mean(pre_co2_mean)
pre_period_co2_std = np.std(pre_co2_mean)
post_period_co2_mean = np.mean(post_co2_mean)
post_period_co2_std = np.std(post_co2_mean)
print("Before " + str(PRE_INDUSTRIAL_CUTOFF) +
      ", the average temperature was " + str(pre_period_temp_mean) +
      " degrees celsius, with a standard deviation of " +
      str(pre_period_temp_std))
print("After " + str(FULLY_INDUSTRIAL_CUTOFF) +
      ", the average temperature was " + str(post_period_temp_mean) +
      " degrees celsius, with a standard deviation of " +
      str(post_period_temp_std))
print("Before " + str(PRE_INDUSTRIAL_CUTOFF) +
      ", the average atmospheric CO2 concentration was " +
      str(pre_period_co2_mean) + " ppm, with a standard deviation of " +
      str(pre_period_co2_std))
print("After " + str(FULLY_INDUSTRIAL_CUTOFF) +
      ", the average atmospheric CO2 concentration was " +
      str(post_period_co2_mean) + " ppm, with a standard deviation of " +
      str(post_period_co2_std))


# Show Plots
plt.show()
