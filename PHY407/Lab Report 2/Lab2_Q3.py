"""
Lab Report 2 Question 3 - Daniel Zhou
a) Fit the given dataset to an ellipse

b) Plot the ellipse with the measured points
"""

import numpy as np
import matplotlib.pyplot as plt


def model_function(x, y, p):
    return (p[0] * x ** 2 + p[1] * x * y + p[2] * y ** 2
            + p[3] * x + p[4] * y + p[5])


def solve_params(x, y):
    # Return the parameter vector a
    X = np.column_stack([
        x ** 2,
        x * y,
        y ** 2,
        x,
        y,
        np.ones(len(x)),
    ])
    # S = dot(transpose(X), X)
    S_inv = np.linalg.inv(np.dot(np.transpose(X), X))

    # transpose(a)Ya = 4AC - B^2
    Y = np.zeros((6, 6))
    Y[0, 2] = 2
    Y[2, 0] = 2
    Y[1, 1] = -0.25

    E, V = np.linalg.eig(np.dot(S_inv, Y))
    max_eig = np.argsort(E)[-1]
    return np.real(V[:, max_eig])

if __name__ == "__main__":
    # Global graphs font size
    plt.rcParams.update({'font.size': 14})
    ################
    # Part a) output
    ################
    datax = np.array([-38.04, -35.28, -25.58, -28.80, -30.06, -1.00, 1.00])
    datay = np.array([27.71, 17.27, 30.68, 31.50, 10.53, 10.83, 6.64])
    a = solve_params(datax, datay)

    ################
    # Part b) output
    ################
    x_vals = np.linspace(-45, 5, 100)
    y_vals = np.linspace(-10, 35, 100)
    x_vals, y_vals = np.meshgrid(x_vals, y_vals)
    z = model_function(x_vals, y_vals, a)

    # Use a contour plot to graph when the ellipse equation equals zero
    contour = plt.contour(x_vals, y_vals, z, levels=[0])
    contour_element, _ = contour.legend_elements()
    scatter = plt.scatter(datax, datay)
    sun = plt.scatter(0, 0, c="#ebe834", s=60)
    plt.annotate("Sun", (0, 0), xytext=(-0.5, 0.5), ha="right")
    plt.title("Orbit of a Comet Around the Sun")
    plt.xlabel("X Distance From Sun (AU)")
    plt.ylabel("Y Distance From Sun (AU)")
    plt.grid()
    plt.legend([contour_element[0], scatter], ["Fitted Model", "Original Data Points"])
    plt.show()
