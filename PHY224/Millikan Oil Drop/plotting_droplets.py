# PHY224 Labs - Millikan Oil Drop
# Daniel Zhou and Yuman Yin

import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from matplotlib.widgets import TextBox, Button
from numpy.typing import NDArray


# Model Function
def linear_model(t: float, a: float, b: float):
    return a * t + b


def load_droplet(droplet_num: int, version: str) -> NDArray:
    # Load the data for the specified droplet, from the specified section
    if version == 'full':
        data_y = np.loadtxt('droplet' + str(droplet_num) + '.csv', skiprows=1)
    elif version == 'rising':
        data_y = np.loadtxt('droplet' + str(droplet_num) + '_rising.csv',)
    elif version == 'falling':
        data_y = np.loadtxt('droplet' + str(droplet_num) + '_falling.csv',)
    else:
        raise AttributeError

    data_x = np.arange(len(data_y))
    unc = np.ones(len(data_y)) * 3
    return np.array([data_x, data_y, unc])


def plot_data(data: NDArray, fig, ax):
    ax.errorbar(data[0], data[1], color='b', fmt='o')

    return fig, ax


def get_velocity(data: NDArray) -> tuple[float, float]:
    # Return velocity with uncertainty and reduced chi-squared
    params, covariance = curve_fit(linear_model, data[0], data[1],
                                   sigma=data[2])
    deg_freedom = len(data[0]) - 2
    model_difference = data[1] - linear_model(data[0], params[0], params[1])
    chi_squared = 0
    for i in range(len(data[0])):
        chi_squared += (model_difference[i] / data[2][i]) ** 2

    reduced_chi_squared = chi_squared / deg_freedom

    # Unit conversion of 10 frames/s, (540 +- 1) px/mm, 1000 mm/μm
    # Converting to μm/s
    params[0] = params[0] * 10
    uncertainty = np.sqrt(np.diag(covariance))[0] * 10
    uncertainty = (params[0] / 540 * np.sqrt((1/540) ** 2 + (uncertainty / params[0]) ** 2)) * 1000
    params[0] = params[0] * 1000 / 540

    return params, uncertainty, reduced_chi_squared


def plot_residuals(data: NDArray):
    # Currently not working because of the unit conversions
    fig, ax = plt.subplots(1)
    ax.set_title('Residuals')
    ax.set_xlabel('Frame')
    ax.set_ylabel('Difference With Model (px)')
    params = get_velocity(data)[0]
    y_residuals = data[1] - linear_model(data[0], params[0], params[1])
    ax.plot([-1000, 10000], [0, 0], color='r', zorder=3)
    ax.errorbar(data[0], y_residuals, yerr=data[2], fmt='bo')
    ax.set_xlim(-10, data[0][-1] + 10)

    return fig, ax


def interactive_data_plots(fig, ax) -> None:
    """ This function allows the user to change the display to any droplet
    without restarting the program.
    """

    # Use the global keyword to pass variables inside button event functions
    global droplet_dict
    global droplet_num_box
    global current_droplet_type
    global change_button
    global full_button
    global rising_button
    global falling_button

    # 0 for full, 1 for rising, 2 for falling
    current_droplet_type = 0
    droplet_dict = {}


    # Load all the droplets into a dictionary at the beginning of the function
    # Also, find the average reduced chi-squared of the velocities
    rising_chi = 0
    falling_chi = 0
    for i in range(1, 55):
        rising = load_droplet(i, 'rising')
        rising_chi += get_velocity(rising)[2]
        falling = load_droplet(i, 'falling')
        falling_chi += get_velocity(falling)[2]

        droplet_dict[i] = (load_droplet(i, 'full'), rising, falling)

    rising_chi = rising_chi / 54
    falling_chi = falling_chi / 54

    print('Average reduced chi-squared for rising velocities:', rising_chi)
    print('Average reduced chi-squared for falling velocities:', falling_chi)

    # Variables to help align text (some are unused)
    row_separation = 0.06
    left_align = 0.84
    right_align = 0.93
    middle_align = 0.85
    first_row = 0.9

    # The program always launches with droplet 1 plotted
    droplet1_vals = get_velocity(droplet_dict[1][0])
    # Display text about the droplet's information
    ax.text(1.025, 0.95, 'Current Droplet Number: 1', transform=ax.transAxes)
    ax.text(1.025, 0.70, 'Velocity ($\\mu m$/s): ' + str(
        round(droplet1_vals[0][0], 5)) + ' $\\pm$ ' + str(
        round(droplet1_vals[1], 5)), transform=ax.transAxes)
    ax.text(1.025, 0.66,
            'Reduced Chi-Squared: ' + str(round(droplet1_vals[2], 5)),
            transform=ax.transAxes)

    # Buttons to change the droplet currently being displayed
    droplet_num = fig.add_axes(
        [right_align - 0.06, first_row - row_separation, 0.04, 0.03])
    droplet_num_box = TextBox(droplet_num, 'Droplet Number: ')
    change_button = fig.add_axes(
        [right_align, first_row - row_separation, 0.05, 0.03])
    change_button_box = Button(change_button, 'Plot', color='g')

    # Buttons to change the data section being shown
    plt.text(-2.46, -1.5, 'Data Section:')
    full_button = fig.add_axes([0.806, first_row - 0.15, 0.05, 0.03])
    full_button_box = Button(full_button, 'Full', color='tab:red')
    rising_button = fig.add_axes([0.868, first_row - 0.15, 0.05, 0.03])
    rising_button_box = Button(rising_button, 'Rising', color='tab:red')
    falling_button = fig.add_axes([0.93, first_row - 0.15, 0.05, 0.03])
    falling_button_box = Button(falling_button, 'Falling', color='tab:red')

    # Connecting buttons to a function that is called when pressed
    change_button_box.connect_event('button_press_event', change_droplet)
    full_button_box.connect_event('button_press_event', change_to_full)
    rising_button_box.connect_event('button_press_event', change_to_rising)
    falling_button_box.connect_event('button_press_event', change_to_falling)


def change_droplet(event) -> None:
    # The residual plots are buggy, so their lines are commented
    ax1._children = []
    # ax2._children = []
    try:
        int(droplet_num_box.text)
    except ValueError:
        current_droplet = 1
    else:
        current_droplet = int(droplet_num_box.text)
    droplet_vals = get_velocity(
        droplet_dict[current_droplet][current_droplet_type])

    plot_data(droplet_dict[current_droplet][current_droplet_type], fig1, ax1)
    # plot_residuals(droplet_dict[current_droplet][current_droplet_type], fig2, ax2)

    # Change text
    ax1.text(1.025, 0.95, 'Current Droplet Number: ' + str(current_droplet),
             transform=ax1.transAxes)
    ax1.text(1.025, 0.70, 'Velocity ($\\mu m$/s): ' + str(
        round(droplet_vals[0][0], 5)) + ' $\\pm$ ' + str(
        round(droplet_vals[1], 5)), transform=ax1.transAxes)
    ax1.text(1.025, 0.66,
             'Reduced Chi-Squared: ' + str(round(droplet_vals[2], 5)),
             transform=ax1.transAxes)
    ax1.relim()

    # ax2.text(1.025, 0.95, 'Current Droplet Number: ' + str(current_droplet), transform=ax2.transAxes)
    # ax2.text(1.025, 0.70, 'Velocity: ' + str(round(droplet_vals[0][0], 5)) + ' $\\pm$ ' + str(round(droplet_vals[1], 5)), transform=ax2.transAxes)
    # ax2.text(1.025, 0.66, 'Reduced Chi-Squared: ' + str(round(droplet_vals[2], 5)), transform=ax2.transAxes)
    # ax2.relim()

    plt.show()


def change_to_full(event) -> None:
    global current_droplet_type
    if event.inaxes == full_button:
        current_droplet_type = 0
        change_droplet(event)


def change_to_rising(event) -> None:
    global current_droplet_type
    if event.inaxes == rising_button:
        current_droplet_type = 1
        change_droplet(event)


def change_to_falling(event) -> None:
    global current_droplet_type
    if event.inaxes == falling_button:
        current_droplet_type = 2
        change_droplet(event)


def method_1_charge(droplet: NDArray, stopping_voltage: float) -> (float, float):
    # All values are in SI units
    g = 9.8
    p_oil = 875.3
    p_air = 1.204
    eta = 1.827 * (10 ** -5) / (1 + (7.877 * (10**-3) / (99992 * (10 ** -6))))
    d = 0.006

    terminal_velocity = get_velocity(droplet)[0][0] * (10 ** -6)
    terminal_velocity_unc = get_velocity(droplet)[1] * (10 ** -6)

    radius = 3 * np.sqrt((eta * terminal_velocity) / (2 * g * (p_oil - p_air)))
    radius_unc = terminal_velocity_unc * eta / (2 * g * (p_oil - p_air))
    radius_unc = 4.5 * radius_unc / radius

    charge = (g * (4 / 3) * np.pi * (radius ** 3) * (p_oil - p_air) * d) / stopping_voltage
    uncertainty = g * 4 * np.pi * (p_oil - p_air) * d * (radius ** 2) * radius_unc
    uncertainty = charge * np.sqrt((uncertainty / (charge * stopping_voltage)) ** 2 + (10 / stopping_voltage) ** 2)
    return charge, uncertainty


# The function to determine excess charge using method 2
# Method 1 was more accurate, so we did not use this one in the end
def method_2_charge(falling_droplet: NDArray, rising_droplet: NDArray):
    # All values are in SI units
    g = 9.8
    p_oil = 875.3
    p_air = 1.204
    eta = 1.827 * (10 ** -5) / (1 + (7.877 * (10**-3) / (99992 * (10 ** -6))))
    d = 0.006

    terminal_velocity = get_velocity(falling_droplet)[0][0] * (10 ** -6)
    terminal_velocity_unc = get_velocity(falling_droplet)[1] * (10 ** -6)
    rising_velocity = get_velocity(rising_droplet)[0][0] * (10 ** -6)
    rising_velocity_unc = get_velocity(rising_droplet)[1] * (10 ** -6)

    radius = 3 * np.sqrt((eta * terminal_velocity) / (2 * g * (p_oil - p_air)))
    radius_unc = terminal_velocity_unc * eta / (2 * g * (p_oil - p_air))
    radius_unc = 4.5 * radius_unc / radius

    # Extra variables are for use in uncertainty calculation
    # The value 600V has an uncertainty of +- 10
    charge1 = g * (4 / 3) * np.pi * (radius ** 3) * (p_oil - p_air)
    charge2 = charge1 * (terminal_velocity + abs(rising_velocity))
    charge = charge2 / (terminal_velocity * (600 / d))
    uncertainty = g * 4 * np.pi * (p_oil - p_air) * d * (radius ** 2) * radius_unc
    uncertainty = charge2 * np.sqrt((uncertainty / charge1) ** 2 + (np.sqrt(terminal_velocity_unc ** 2 + rising_velocity_unc ** 2) / (terminal_velocity + abs(rising_velocity))) ** 2)
    uncertainty = charge * np.sqrt((uncertainty / charge2) ** 2 + ((terminal_velocity_unc / terminal_velocity) ** 2 + (1 / 60) ** 2))

    return charge, uncertainty


def find_e(charge_list, charge_unc_list):
    min_difference = 10 ** 100
    good_value = 0
    good_deviation = 0
    x_list = np.arange(10 ** -19, 2 * 10 ** -19, 10 ** -23)
    for divisor in x_list:
        difference = 0
        deviation = 0
        for charge in charge_list:
            deviation += (round(charge / divisor) * divisor - charge) ** 2
            difference += (round(charge / divisor) - charge / divisor) ** 2
        if difference < min_difference:
            min_difference = difference
            good_value = divisor
            good_deviation = np.sqrt(deviation / len(charge_list))

    return good_value, good_deviation


if __name__ == '__main__':
    # The residual plots are buggy when combined with buttons, so their lines
    # are commented
    show_interactive_plots = True
    find_charge = True

    # Setting up the interactive data plots
    if show_interactive_plots:
        fig1, ax1 = plt.subplots(1)
        fig1.suptitle('Position of Droplet (px) vs. Frame', x=0.4, fontsize='xx-large')
        fig1.supxlabel('Frame', x=0.4, fontsize='xx-large')
        fig1.supylabel('Position (px)', x=0.04, fontsize='xx-large')
        # fig2, ax2 = plt.subplots(1)

        droplet = load_droplet(1, 'full')
        fig1, ax1 = plot_data(droplet, fig1, ax1)
        # fig2, ax2 = plot_residuals(droplet, fig2, ax2)
        interactive_data_plots(fig1, ax1)
        fig1.subplots_adjust(left=0.09, bottom=0.1, right=0.79, top=0.95)
        # fig2.subplots_adjust(left=0.09, bottom=0.08, right=0.79, top=0.95)

    # Finding the value of the elementary charge from the data, with uncertainty
    if find_charge:
        fig3, ax3 = plt.subplots(1)
        fig3.suptitle('Distribution of Excess Charges on Oil Droplets', y=0.95, fontsize='xx-large')
        fig3.supxlabel('Charge (C * $10^{-18}$)', fontsize='xx-large')
        fig3.supylabel('Frequency', x=0.08, fontsize='xx-large')
        stopping_voltages = np.loadtxt('stopping_voltages.csv', skiprows=1)
        charge_values1 = []
        charge_uncs1 = []
        charges2 = []
        charge_values2 = []
        for i in range(1, 55):
            down_droplet = load_droplet(i, 'falling')
            up_droplet = load_droplet(i, 'rising')
            charge = method_1_charge(down_droplet, stopping_voltages[i - 1])
            if charge[0] < 1 * 10 ** -18:
                charge_values1.append(charge[0])
                charge_uncs1.append(charge[1])

            charge = method_2_charge(down_droplet, up_droplet)
            charges2.append(charge)
            charge_values2.append(charge[0])

        e, e_unc = find_e(charge_values1, charge_uncs1)

        print('Value of e:', e)
        print('Standard deviation:', e_unc)
        print('Standard deviation as a percentage', e_unc / e)

        bins = np.arange(0, 2 * (10 ** -18), 5 * (10 ** -21))
        ax3.hist(charge_values1, bins)
        # ax3.hist(charge_values2, bins)
        for i in range(1, 7):
            ax3.scatter(i * e, 1, color='r', label=str(i) + '*n')
            ax3.annotate(str(i) + '$\\cdot$e', (i * e, 1+ 0.02), color='r')
        ax3.set_xlim(-1 * 10 ** -19, 1.2 * 10 ** -18)

    plt.show()
