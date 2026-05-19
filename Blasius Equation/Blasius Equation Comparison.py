import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf

# Parameters
Re = 10000
U_inf = 1  # Free-stream velocity 
nu = 0.0001  # Kinematic viscosity 
L = nu * Re / U_inf  # Plate length (dimensional)
Nx = 9  # Points to evaluate: x = [0, 0.1, ..., 1]
x_values = np.linspace(0, 1, Nx)

# Numerical solution (mock example, replace with actual numerical results)
Ny = 80
y_numerical = np.linspace(0, 2 * 4.91 / np.sqrt(Re), Ny)  # Non-dimensional y
numerical_u = np.zeros((Nx, Ny))
numerical_v = np.zeros((Nx, Ny))

for i in range(Nx):
    # Mock profiles for demonstration (replace with actual numerical data)
    numerical_u[i, :] = 1 - np.exp(-y_numerical * np.sqrt(Re / (x_values[i] + 1e-6)))
    numerical_v[i, :] = y_numerical * np.exp(-y_numerical)

# Blasius solution (mock example)
def blasius_solution(eta):
    """Mock Blasius solution for demonstration."""
    return erf(eta), eta * np.exp(-eta**2)  # u/U_inf and v/U_inf profiles

y_blasius = np.linspace(0, 5, Ny)  # Non-dimensional Blasius similarity variable
blasius_u, blasius_v = blasius_solution(y_blasius)

# Cross-plotting
for i, x in enumerate(x_values):
    plt.figure(figsize=(8, 6))
    plt.plot(numerical_u[i, :], y_numerical, label="Numerical $u/U_\\infty$", linestyle='--')
    plt.plot(blasius_u, y_blasius, label="Blasius $u/U_\\infty$", linestyle='-')
    plt.xlabel("$u/U_\\infty$")
    plt.ylabel("Non-dimensional $y$")
    plt.title(f"Comparison of $u$ Profiles at x = {x:.1f}")
    plt.legend()
    plt.grid()
    plt.show()

    plt.figure(figsize=(8, 6))
    plt.plot(numerical_v[i, :], y_numerical, label="Numerical $v/U_\\infty$", linestyle='--')
    plt.plot(blasius_v, y_blasius, label="Blasius $v/U_\\infty$", linestyle='-')
    plt.xlabel("$v/U_\\infty$")
    plt.ylabel("Non-dimensional $y$")
    plt.title(f"Comparison of $v$ Profiles at x = {x:.1f}")
    plt.legend()
    plt.grid()
    plt.show()

# Observations
print("Compare the plots to assess the alignment of numerical and Blasius profiles.")
