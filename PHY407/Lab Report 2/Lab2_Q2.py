"""
Lab Report 2 Question 2 - Daniel Zhou
a) Implement partial pivoting

b) Write and run tests on PartialPivot to ensure it is correct

c) For 5 < N < 400, create a random N x N matrix A and a random array v
of length N. Solve Ax = v using PartialPivot and numpy.linalg.solve, then
compare the time and numerical error of each method. Plot the time for
both methods on the same plot as a function of N, and do the same for the error.

d) Run part c) for 1000 < N < 10000 on the SciNet Teach cluster.
"""
import numpy as np
import time
import matplotlib.pyplot as plt


def PartialPivot(A_in, v_in):
    """Implement Gaussian Elimination with partial pivoting. This code uses
    the code given in SolveLinear.py as a baseline.
    """
    # copy A and v to temporary variables using copy command
    A = np.copy(A_in) * 1.0
    v = np.copy(v_in) * 1.0
    N = len(v)

    for m in range(N):
        # Implement Pivoting
        maximum = 0
        maximum_index = m
        for row in range(m, N):
            distance = abs(A[row, m])
            if distance > maximum:
                maximum = distance
                maximum_index = row

        # Swap rows if another one has an mth element farther from zero
        if maximum_index != m:
            A[[m, maximum_index]] = A[[maximum_index, m]]
            v[[m, maximum_index]] = v[[maximum_index, m]]

        # Divide by the diagonal element
        div = A[m, m] * 1.0
        A[m, :] /= div
        v[m] /= div

        # Now subtract from the lower rows
        for i in range(m+1, N):
            mult = A[i, m]
            A[i, :] -= mult*A[m, :]
            v[i] -= mult*v[m]

    # Backsubstitution
    # create an array of the same type as the input array
    x = np.empty(N, dtype=v.dtype)
    for m in range(N-1, -1, -1):
        x[m] = v[m]
        for i in range(m+1, N):
            x[m] -= A[m, i]*x[i]
    return x


# Test for a 3x3 matrix that doesn't need partial pivoting
def normal_matrix_test():
    A = [[1, 2, 3], [-3, -4, -2], [1, -5, 9]]
    v = [10, 5, 3]
    computed_solution = PartialPivot(A, v)
    real_solution = np.array([-601/61, 259/61, 231/61])

    print("Normal Matrix:")
    print("Solution matches?:", np.allclose(computed_solution, real_solution))
    print("numpy.dot comparison:", np.allclose(np.dot(A, computed_solution), v))


# Test for a 3x3 matrix that needs partial pivoting
def pivot_matrix_test():
    A = [[0, 2, 3], [-3, 0, -2], [1, -5, 9]]
    v = [10, 5, 3]
    computed_solution = PartialPivot(A, v)
    real_solution = np.array([-277/95, 208/95, 178/95])

    print("\nPivot Matrix")
    print("Solution matches?:", np.allclose(computed_solution, real_solution))
    print("numpy.dot comparison:", np.allclose(np.dot(A, computed_solution), v))


# Test 10 random 10x10 matrices
def random_matrices_test():
    print("\nTesting Ten 10x10 Random Matrices:")
    for i in range(10):
        size = 10
        A = np.random.rand(size, size)
        A[1, 1] = 0
        v = np.random.rand(size)
        solution = PartialPivot(A, v)
        if not np.allclose(np.dot(A, solution), v):
            print("numpy.dot comparison failed for A =", A)

    print("All numpy.dot comparisons passed")


# Helper function to compare time and error of both methods
def compare_solvers(N):
    A = np.random.rand(N, N)
    v = np.random.rand(N)

    # Time for manual implementation
    start = time.time()
    xsolution_pivot = PartialPivot(A, v)
    time_pivot = time.time() - start
    # Error for manual implementation
    vsolution_pivot = np.dot(A, xsolution_pivot)
    error_pivot = np.mean(np.abs(v - vsolution_pivot))

    # Time for numpy implementation
    start = time.time()
    xsolution_np = np.linalg.solve(A, v)
    time_np = time.time() - start
    # Error for numpy implementation
    vsolution_np = np.dot(A, xsolution_np)
    error_np = np.mean(np.abs(v - vsolution_np))

    return (time_pivot, error_pivot), (time_np, error_np)

if __name__ == "__main__":
    # Global graphs font size
    plt.rcParams.update({'font.size': 14})
    ################
    # Part b) output
    ################
    normal_matrix_test()
    pivot_matrix_test()
    random_matrices_test()

    ################
    # Part c) output
    ################
    all_times_pivot = []
    all_times_np = []
    all_errors_pivot = []
    all_errors_np = []

    N_min = 5
    N_max = 400
    for i in range(N_min, N_max + 1):
        if i % 10 == 0:
            print(i)
        output = compare_solvers(i)
        all_times_pivot.append(output[0][0])
        all_errors_pivot.append(output[0][1])
        all_times_np.append(output[1][0])
        all_errors_np.append(output[1][1])

    x_vals = np.arange(N_min, N_max + 1)

    # Timing Plot
    fig1, ax1 = plt.subplots()
    ax1.scatter(x_vals, all_times_pivot, label="Using PartialPivot")
    ax1.scatter(x_vals, all_times_np, label="Using np.linalg.solve")
    ax1.legend()
    ax1.set_yscale("log")
    ax1.set_title("Computation Time (s) vs. Matrix Size")
    ax1.set_xlabel("Matrix size N")
    ax1.set_ylabel("Time (s)")

    # Error Plot
    fig2, ax2 = plt.subplots()
    ax2.scatter(x_vals, all_errors_pivot, label="Using PartialPivot")
    ax2.scatter(x_vals, all_errors_np, label="Using np.linalg.solve")
    ax2.legend()
    ax2.set_yscale("log")
    ax2.set_title("Numerical Error (s) vs. Matrix Size")
    ax2.set_xlabel("Matrix size N")
    ax2.set_ylabel("Numerical Error (s)")

    ################
    # Part d) output
    ################
    # Load data from SciNet outputted text files
    all_times_pivot = np.loadtxt("timing_pivot.txt")
    all_times_np = np.loadtxt("timing_np.txt")
    all_errors_pivot = np.loadtxt("error_pivot.txt")
    all_errors_np = np.loadtxt("error_np.txt")

    x_vals = np.arange(1000, 10001, 100)
    # Timing Plot
    fig3, ax3 = plt.subplots()
    ax3.scatter(x_vals, all_times_pivot, label="Using PartialPivot")
    ax3.scatter(x_vals, all_times_np, label="Using np.linalg.solve")
    ax3.legend()
    ax3.set_yscale("log")
    ax3.set_title("Computation Time (s) vs. Matrix Size")
    ax3.set_xlabel("Matrix size N")
    ax3.set_ylabel("Time (s)")

    # Error Plot
    fig4, ax4 = plt.subplots()
    ax4.scatter(x_vals, all_errors_pivot, label="Using PartialPivot")
    ax4.scatter(x_vals, all_errors_np, label="Using np.linalg.solve")
    ax4.legend(loc="lower right")
    ax4.set_yscale("log")
    ax4.set_title("Numerical Error (s) vs. Matrix Size")
    ax4.set_xlabel("Matrix size N")
    ax4.set_ylabel("Numerical Error (s)")

    plt.show()
