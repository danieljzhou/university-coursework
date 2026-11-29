"""
Lab Report 2 Question 2 - Daniel Zhou
d) For 1000 < N < 10000, create a random N x N matrix A and a random array v
of length N. Solve Ax = v using PartialPivot and numpy.linalg.solve, then
compare the time and numerical error of each method.
"""
import numpy as np
import time


def PartialPivot(A_in, v_in):
    """Implement Gaussian Elimination. This should be non-destructive for input
    arrays, so we will copy A and v to temporary variables
    IN:
    A_in, the matrix to pivot and triangularize
    v_in, the RHS vector
    OUT:
    x, the vector solution of A_in x = v_in """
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
    ################
    # Part d) output
    ################
    all_times_pivot = []
    all_times_np = []
    all_errors_pivot = []
    all_errors_np = []

    N_min = 1000
    N_max = 10000
    for i in range(N_min, N_max + 1, 100):
        print(i)
        output = compare_solvers(i)
        all_times_pivot.append(output[0][0])
        all_errors_pivot.append(output[0][1])
        all_times_np.append(output[1][0])
        all_errors_np.append(output[1][1])

    # Save outputs to text files to plot separately
    np.savetxt("timing_pivot.txt", all_times_pivot)
    np.savetxt("timing_np.txt", all_times_np)
    np.savetxt("error_pivot.txt", all_errors_pivot)
    np.savetxt("error_np.txt", all_errors_np)
