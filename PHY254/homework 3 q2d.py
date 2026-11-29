import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.size'] = 16

m = 1
omega_0 = 1
f_0 = 1
omega = 1

fig, ax1 = plt.subplots()
x_vals = np.arange(0.000001, 4, 10 ** -5)
for i in range(6):
    b = (i + 1) / 4
    gamma = b / (2 * m)
    A_2 = (f_0 ** 2) / (m ** 2 * ((1 ** 2 - x_vals ** 2) ** 2 + 4 * gamma ** 2 * x_vals ** 2))
    y_vals = m * gamma * x_vals ** 2 * A_2

    ax1.plot(x_vals, y_vals, label="$\\gamma = $" + str(gamma))

ax1.legend(title="Value of damping constant")
ax1.set_xlabel("$\\omega$")
ax1.set_ylabel("$P_{av}(\\omega)$")
ax1.set_title("$P_{av}(\\omega)$ vs. $\\omega$ where $\\omega_0 = 1$")

fig, ax2 = plt.subplots()
x_vals = np.arange(0.000001, 3, 10 ** -5)
for i in range(6):
    b = (i + 1) / 4
    gamma = b / (2 * m)
    y_vals = (f_0 ** 2) / (m ** 2 * ((1 ** 2 - x_vals ** 2) ** 2 + 4 * gamma ** 2 * x_vals ** 2))

    ax2.plot(x_vals, y_vals, label="$\\gamma = $" + str(gamma))

ax2.legend(title="Value of damping constant")
ax2.set_xlabel("$\\omega$")
ax2.set_ylabel("$A^2$")
ax2.set_title("$A^2$ vs. $\\omega$ where $\\omega_0 = 1$")

plt.show()
