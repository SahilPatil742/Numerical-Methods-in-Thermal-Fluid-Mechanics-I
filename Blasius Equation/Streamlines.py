import numpy as np
import matplotlib.pyplot as plt

Re=10000
k=1/Re
Nx=3000
Ny=90
Lx=1
Ly=0.1
delta99=4.91/np.sqrt(Re)
ydomain=2*delta99

dx=Lx/(Nx-1)
dy=ydomain/(Ny-1)

u=np.zeros((Nx,Ny))
v=np.zeros((Nx,Ny))

u[:, 0] = 0
u[0, :] = 1
u[:, -1] = 1
u[0, 0] = 0

v[:, 0] = 0 
v[:, -1] = 0
v[0, :] = 0
v[0, 0] = 0
 
a=np.linspace(0, Lx, Nx)
b=np.linspace(0, Ly, Ny)
x,y = np.meshgrid(a,b)


for i in range(0, Nx-1):      
    for j in range(1, Ny-1):   
        u[i+1, j] = (-v[i,j] * dx * ((u[i,j+1] - u[i,j-1]) / (2 * dy * u[i,j]))) + (dx * k * ((u[i,j+1] - 2 * u[i,j] + u[i,j-1]) / (dy**2) * u[i,j])) + u[i,j]
        v[i+1,j+1] = v[i+1,j] - dy * ((u[i+1,j] - u[i,j]) / dx)

# plt.figure(figsize=(10, 6))
# plt.imshow(u.T, cmap='viridis', origin='lower', aspect='auto')
# plt.colorbar(label='u values')
# plt.title("'U' velocity")
# plt.xlabel("Along Plate")
# plt.ylabel("Above Plate")
# plt.show()

# plt.figure(figsize=(10, 6))
# plt.imshow(v.T, cmap='viridis', origin='lower', aspect='auto', interpolation='nearest')
# plt.colorbar(label='v values')
# plt.title("'V' velocity")
# plt.xlabel("Along Plate")
# plt.ylabel("Above Plate")
# plt.show()

plt.figure(figsize=(10,6))
plt.contourf(a, b, u.T, 25, cmap = "hot")
plt.colorbar()
plt.title("Contour plot of horizontal component of velocity - u")
plt.xlabel("Distance along the plate")
plt.ylabel("Vertical distance above the plate")

plt.figure(figsize=(10,6))
plt.contourf(a, b, v.T, 25, cmap = "hot")
plt.colorbar()
plt.title("Contour plot of vertical component of velocity - v")
plt.xlabel("Distance along the plate")
plt.ylabel("Vertical distance above the plate")

X, Y = np.meshgrid(np.linspace(0, Lx, Nx), np.linspace(0, Ly, Ny))
magnitude = np.sqrt(u**2 + v**2)

plt.figure(figsize=(10, 6)) 
strm= plt.streamplot(X, Y, u.T, v.T, color=magnitude.T, linewidth=1, cmap='viridis')
plt.colorbar(strm.lines, label=r'Plot of $\sqrt{u^2 + v^2}$')
x_values = np.linspace(0, Lx, 10)
y_values = np.linspace(0, Ly, 10)


for i, x in enumerate(x_values):
    x_index = int(x / dx) 
    for j in range(Ny):
        if u[x_index, j] >= 0.99:
            y_values[i] = j * dy 
            break


plt.plot(x_values, y_values, color='r', linestyle='-', linewidth=2, label='u = 0.99')

# Labels and title
plt.title('Streamlines of Velocity Field with u = 0.99 Line')
plt.xlabel('Along Plate (x)')
plt.ylabel('Above Plate (y)')
plt.legend()
plt.show()

print("finished")
