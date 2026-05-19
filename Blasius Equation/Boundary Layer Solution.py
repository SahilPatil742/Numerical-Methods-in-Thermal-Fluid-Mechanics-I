import numpy as np
import matplotlib.pyplot as plt

Re = 10000
k = 1/Re
Nx = 3000
Ny = 90
Lx = 1
Ly = 0.1
delta99 = 4.91/np.sqrt(Re)
ydomain = 2*delta99

dx = Lx/(Nx-1)
dy = ydomain/(Ny-1)

u = np.zeros((Nx, Ny))
v = np.zeros((Nx, Ny))

u[:, 0] = 0
u[0, :] = 1
u[:, -1] = 1
u[0, 0] = 0

v[:, 0] = 0 
v[:, -1] = 0
v[0, :] = 0
v[0, 0] = 0

a = np.linspace(0, Lx, Nx)
b = np.linspace(0, Ly, Ny)
x, y = np.meshgrid(a, b)

for i in range(0, Nx-1):      
    for j in range(1, Ny-1):   
        u[i+1, j] = (-v[i,j] * dx * ((u[i,j+1] - u[i,j-1]) / (2 * dy * u[i,j]))) + (dx * k * ((u[i,j+1] - 2 * u[i,j] + u[i,j-1]) / (dy**2) * u[i,j])) + u[i,j]
        v[i+1,j+1] = v[i+1,j] - dy * ((u[i+1,j] - u[i,j]) / dx)

# Now, generate plots for y vs u and y vs v for x = 0.1, 0.2, ..., 1
x_values = np.linspace(0.1, 1, 10)  # Choose x-values from 0.1 to 1
y_values_u = np.zeros((len(x_values), Ny))  # Store velocity profiles for u
y_values_v = np.zeros((len(x_values), Ny))  # Store velocity profiles for v

# Extract corresponding y and u, v values for each x
for idx, x in enumerate(x_values):
    x_index = int(x / dx)
    y_values_u[idx, :] = u[x_index, :]  # u-values for this x
    y_values_v[idx, :] = v[x_index, :]  # v-values for this x

# Plot y vs u
plt.figure(figsize=(8,6))
for i, x in enumerate(x_values):
    plt.plot(y_values_u[i, :],b , label=f'x = {x:.1f}')
plt.title('y vs u for different x values')
plt.xlabel('Horizontal Velocity (u)')
plt.ylabel('Vertical Distance (y)')
plt.legend(title='x values')
plt.grid(True)

# Plot y vs v
plt.figure(figsize=(8,6))
for i, x in enumerate(x_values):
    plt.plot(y_values_v[i, :], b, label=f'x = {x:.1f}')
plt.title('y vs v for different x values')
plt.xlabel('Vertical Velocity (v)')
plt.ylabel('Vertical distance (y)')
plt.legend(title='x values')
plt.grid(True)

plt.show()

print("Finished")
