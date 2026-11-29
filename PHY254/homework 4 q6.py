import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt

plt.rcParams['font.size'] = 16

omega_d = 2 * np.pi
omega0 = 1.5 * omega_d
beta = omega0 / 4
gamma = 1.06
F = gamma * omega0 ** 2


theta0 = 0
dtheta0 = 0

T_d = 2 * np.pi / omega_d
t_total = 10 * T_d
t_points = 1000
t = np.linspace(0, t_total, t_points)

def model(y, t, omega0, beta, F, omega_d):
    theta, dtheta = y
    dydt = [dtheta,
            -2 * beta * dtheta - omega0**2 * np.sin(theta) + F * np.cos(omega_d * t)]
    return dydt

# Plotting
plt.figure(figsize=(10, 6))

sol = odeint(model, [0, dtheta0], t, args=(omega0, beta, F, omega_d))
theta, dtheta = sol[:, 0], sol[:, 1]
plt.plot(t, theta, '-', label=r'$\phi(0) = 0$ ')

sol = odeint(model, [np.pi / 2, dtheta0], t, args=(omega0, beta, F, omega_d))
theta, dtheta = sol[:, 0], sol[:, 1]
plt.plot(t, theta, '-', label=r'$\phi(0) = \pi / 2$ ')

sol = odeint(model, [np.pi / -2, dtheta0], t, args=(omega0, beta, F, omega_d))
theta, dtheta = sol[:, 0], sol[:, 1]
plt.plot(t, theta, '-', label=r'$\phi(0) = -\pi / 2$ ')

plt.xlabel('t')
plt.ylabel(r'$\phi(t)$')
plt.title(r'$\phi(t)$ vs. t for a Driven Damped Pendulum')
plt.grid(True)
plt.legend()
plt.show()
