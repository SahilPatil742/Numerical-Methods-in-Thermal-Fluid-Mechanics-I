import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import spsolve


# Parameters
Lx = Ly = 1.0           # Domain size
Nx = Ny = 41            # grid points
h = Lx / (Nx - 1)       
dt = 0.0001             # Time step
alpha = dt / (h**2)      

# Timestep iteration
t_max = 0.16
num_steps = int(t_max / dt)


x = np.linspace(0, Lx, Nx)
y = np.linspace(0, Ly, Ny)
T_i = np.zeros((Nx, Ny))  


def apply_boundary_conditions(T):
    T[:, 0] = 1                             # Bottom boundary
    T[:, -1] = 0                            # Top boundary
    T[0, :] = 1 - y**3                      # Left boundary
    T[-1, :] = 1 - np.sin(np.pi * y / 2)    # Right boundary
    return T


T_i = apply_boundary_conditions(T_i)


def explicit_euler(T, num_steps, alpha):
    T_explicit = T.copy()
    for step in range(num_steps):
        T_new = T_explicit.copy()
        for i in range(1, Nx - 1):
            for j in range(1, Ny - 1):
                T_new[i, j] = (T_explicit[i, j] + 
                               alpha * (T_explicit[i+1, j] + T_explicit[i-1, j] +
                                        T_explicit[i, j+1] + T_explicit[i, j-1] -
                                        4 * T_explicit[i, j]))
        T_explicit = apply_boundary_conditions(T_new)

    
    return T_explicit


def cranknicholson(T, num_steps, alpha):
    T_cn = T.copy()
    N = Nx * Ny  # Total number of grid points
    coeff_center = 1 + 2 * alpha
    coeff_neighbor = -alpha/2 
    
    # Forming of constatnt A matrix
    m_d = coeff_center * np.ones(N)
    s_d = coeff_neighbor * np.ones(N - 1)
    s_d[np.arange(1, N) % Nx == 0] = 0
    u_d = coeff_neighbor * np.ones(N - Nx)
    
    # LHS
    A = diags([m_d, s_d, s_d, u_d, u_d], [0, -1, 1, -Nx, Nx])

    # RHS
    B_md = (1 - 2 * alpha) * np.ones(N)
    B_sd = (alpha/2 ) * np.ones(N - 1)
    B_sd[np.arange(1, N) % Nx == 0] = 0
    B_ud = (alpha/2) * np.ones(N - Nx)
    
    B = diags([B_md, B_sd, B_sd, B_ud, B_ud], [0, -1, 1, -Nx, Nx])

    for step in range(num_steps):
        T_flat = T_cn.flatten()  
        b = B @ T_flat            # Right-hand side for the linear system
        T_new_flat = spsolve(A, b)  # Solve the linear system A * T_new = b
        T_cn = T_new_flat.reshape(Nx, Ny) 
        T_cn = apply_boundary_conditions(T_cn) 

    
    return T_cn

print("Running Explicit Euler method...")
T_explicit = explicit_euler(T_i, num_steps, alpha)

print("Running Crank-Nicholson method...")
T_cn = cranknicholson(T_i, num_steps, alpha)

# Comparing two with final timestep
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(T_explicit.T, extent=[0, Lx, 0, Ly], origin='lower', cmap='hot', interpolation='bicubic')
plt.colorbar()
plt.title('Lab 1.2 Explicit Euler Final Temperature')
plt.xlabel('x')
plt.ylabel('y')

plt.subplot(1, 2, 2)
plt.imshow(T_cn.T, extent=[0, Lx, 0, Ly], origin='lower', cmap='hot', interpolation='bicubic')
plt.colorbar()
plt.title('Lab 1.2 Crank-Nicholson Final Temperature')
plt.xlabel('x')
plt.ylabel('y')

plt.tight_layout()
plt.show()
print("Task 1.2 ends")

# Task 1.4 begins


Nx2=Ny2=41
Lx = Ly = 1.0  
x = np.linspace(0, Lx, Nx2)
y = np.linspace(0, Ly, Ny2)
T_i = np.zeros((Nx2, Ny2)) 
# Nx = Ny = 41            # grid points
h = Lx / (Nx2 - 1)       
dt = 0.0001             # Time step
alpha = dt / (h**2)      

# # Timestep iteration
t_max = 0.16
num_steps2 = int(t_max / dt)

 


def apply_boundary_conditions(T):
    T[:, 0] = 1                             # Bottom boundary
    T[:, -1] = 0                            # Top boundary
    T[0, :] = 1 - y**3                      # Left boundary
    T[-1, :] = 1 - np.sin(np.pi * y / 2)    # Right boundary
    return T



def cn3(T, num_steps2, alpha):
    T_cn = T.copy()
    N = Nx2 * Ny2  # Total number of grid points
    coeff_center = 1 + 2 * alpha
    coeff_neighbor = -alpha/2 
    
    # Forming of constatnt A matrix
    m_d = coeff_center * np.ones(N)
    s_d = coeff_neighbor * np.ones(N - 1)
    s_d[np.arange(1, N) % Nx2 == 0] = 0
    u_d = coeff_neighbor * np.ones(N - Nx2)
    
    # LHS
    A = diags([m_d, s_d, s_d, u_d, u_d], [0, -1, 1, -Nx2, Nx2])

    # RHS
    B_md = (1 - 2 * alpha) * np.ones(N)
    B_sd = (alpha/2 ) * np.ones(N - 1)
    B_sd[np.arange(1, N) % Nx2 == 0] = 0
    B_ud = (alpha/2) * np.ones(N - Nx2)
    
    B = diags([B_md, B_sd, B_sd, B_ud, B_ud], [0, -1, 1, -Nx2, Nx2])

    for step in range(num_steps2):
        T_flat = T_cn.flatten()  
        b = B @ T_flat            # Right-hand side for the linear system
        T_new_flat = spsolve(A, b)  # Solve the linear system A * T_new = b
        T_cn = T_new_flat.reshape(Nx2, Ny2) 
        T_cn = apply_boundary_conditions(T_cn) 
        
        if step in [100,200,400,800,1599]:
            plt.figure(figsize=(8, 6))
            plt.imshow(T_cn.T, extent=[0, Lx, 0, Ly], origin='lower', cmap='hot', interpolation='bicubic')
            plt.colorbar()
            plt.title(f'Lab 1.4 Crank-Nicholson: dt=0.0001 Time = {step * dt:.2f}')
            plt.xlabel('x')
            plt.ylabel('y')
            plt.show()
    
    return T_cn


T_cn = cn3(T_i, num_steps2, alpha)

Nx2=Ny2=101
T_i = np.zeros((Nx2, Ny2))
x = np.linspace(0, Lx, Nx2)
y = np.linspace(0, Ly, Ny2)

T_cn = cn3(T_i, num_steps2, alpha)




Nx2=Ny2=41
Lx = Ly = 1.0  
x = np.linspace(0, Lx, Nx2)
y = np.linspace(0, Ly, Ny2)
T_i = np.zeros((Nx2, Ny2)) 
h = Lx / (Nx2 - 1)       
dt = 0.001           
alpha = dt / (h**2)      

# # Timestep iteration
t_max = 0.16
num_steps2 = int(t_max / dt)


def crank_nicholson(T, num_steps2, alpha):
    T_cn = T.copy()
    N = Nx2 * Ny2  # Total number of grid points
    coeff_center = 1 + 2 * alpha
    coeff_neighbor = -alpha/2 
    
    # Forming of constatnt A matrix
    m_d = coeff_center * np.ones(N)
    s_d = coeff_neighbor * np.ones(N - 1)
    s_d[np.arange(1, N) % Nx2 == 0] = 0
    u_d = coeff_neighbor * np.ones(N - Nx2)
    
    # LHS
    A = diags([m_d, s_d, s_d, u_d, u_d], [0, -1, 1, -Nx2, Nx2])

    # RHS
    B_md = (1 - 2 * alpha) * np.ones(N)
    B_sd = (alpha/2 ) * np.ones(N - 1)
    B_sd[np.arange(1, N) % Nx2 == 0] = 0
    B_ud = (alpha/2) * np.ones(N - Nx2)
    
    B = diags([B_md, B_sd, B_sd, B_ud, B_ud], [0, -1, 1, -Nx2, Nx2])

    for step in range(num_steps2):
        T_flat = T_cn.flatten()  
        b = B @ T_flat            # Right-hand side for the linear system
        T_new_flat = spsolve(A, b) 
        T_cn = T_new_flat.reshape(Nx2, Ny2) 
        T_cn = apply_boundary_conditions(T_cn) 
        
        if step in [10,20,40,80,159]:
            plt.figure(figsize=(8, 6))
            plt.imshow(T_cn.T, extent=[0, Lx, 0, Ly], origin='lower', cmap='hot', interpolation='bicubic')
            plt.colorbar()
            plt.title(f'Lab 1.4 Crank-Nicholson: dt= 0.001 Time = {step * dt:.2f}')
            plt.xlabel('x')
            plt.ylabel('y')
            plt.show()
    
    return T_cn


T_cn = cn3(T_i, num_steps2, alpha)

Nx2=Ny2=101
T_i = np.zeros((Nx2, Ny2))
x = np.linspace(0, Lx, Nx2)
y = np.linspace(0, Ly, Ny2)

T_cn = cranknicholson(T_i, num_steps2, alpha)
print("Task 1.4 ends, now begins 1.3")


#task 1.3 begins

def task_c(T_initial, dt_values, h, final_time=0.16):
    """Task 1.3: Plot time evolution and vertical profile for Explicit Euler and Crank–Nicolson methods."""
    x_index = int(0.4 / h)
    y_index = int(0.4 / h)
    
    for dt in dt_values:
        num_steps = max(int(final_time / dt), 1) 
        alpha = dt / h**2  # Update alpha for each dt

        # Run both methods for the specified time step
        T_euler = explicit_euler(T_initial.copy(), num_steps, alpha)
        T_cn = crank_nicholson(T_initial.copy(), num_steps, alpha)
        
        # Plot temperature evolution at the point (x, y) = (0.4, 0.4)
        times = np.arange(0, final_time, dt)
        T_evolution_euler = []
        T_evolution_cn = []

        # Repeatedly update temperature at each step for time evolution plot
        T_temp = T_initial.copy()
        for t in times:
            steps = int(t / dt)  # Number of steps to reach time t
            T_euler_temp = explicit_euler(T_initial.copy(), steps, alpha)
            T_cn_temp = crank_nicholson(T_initial.copy(), steps, alpha)
            T_evolution_euler.append(T_euler_temp[y_index, x_index])
            T_evolution_cn.append(T_cn_temp[y_index, x_index])

        # Plot the time evolution for each method at (x, y) = (0.4, 0.4)
        plt.figure()
        plt.plot(times, T_evolution_euler, label="Explicit Euler")
        plt.plot(times, T_evolution_cn, label="Crank-Nicholson")
        plt.xlabel("Time")
        plt.ylabel("Temperature at (x, y) = (0.4, 0.4)")
        plt.title(f"Lab 1.3 Time Evolution of Temperature at (0.4, 0.4) for dt={dt}")
        plt.legend()
        plt.show()
        
        # Plot vertical temperature profile at x = 0.4 and t = 0.16
        y_profile = np.linspace(0, 1, T_euler.shape[0])
        plt.figure()
        plt.plot(y_profile, T_euler[:, x_index], label="Explicit Euler")
        plt.plot(y_profile, T_cn[:, x_index], label="Crank-Nicholson")
        plt.xlabel("y")
        plt.ylabel("Temperature")
        plt.title(f"Lab 1.3 Vertical Temperature Profile at x=0.4 and t=0.16 for dt={dt}")
        plt.legend()
        plt.show()

# Parameters for Task 1.3
dt_values = [0.01, 0.001, 0.0001]
final_time = 0.16

# Run Task 1.3
task_c(T_i, dt_values, h, final_time)




print("Simulation finished")