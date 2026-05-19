import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

print("Simulation started.........")

def apply_boundary_conditions(u, v, p, u_t, u_b, v_l, v_r):
    # Pressure boundary condition
    p[0, :] = p[1, :]
    p[-1, :] = p[-2, :]
    p[:, 0] = p[:, 1]
    p[:, -1] = p[:, -2]
    
    # u boundary condition
    u[0, :] = 2 * u_b - u[1, :]
    u[-1, :] = 2 * u_t - u[-2, :]
    u[1:-1, 0] = 0
    u[1:-1, -1] = 0
    
    # v boundary conditions
    v[0, 1:-1] = 0
    v[-1, 1:-1] = 0
    v[:, 0] = 2 * v_l - v[:, 1]
    v[:, -1] = 2 * v_r - v[:, -2]
    
    return u, v, p

def u_boundry(u, u_t, u_b):
    u[0, :] = 2 * u_b - u[1, :]
    u[-1, :] = 2 * u_t - u[-2, :]
    u[1:-1, 0] = 0
    u[1:-1, -1] = 0
    
    return u

def v_boundry(v, v_l, v_r):
    v[0, 1:-1] = 0
    v[-1, 1:-1] = 0
    v[:, 0] = 2 * v_l - v[:, 1]
    v[:, -1] = 2 * v_r - v[:, -2]
    
    return v

def plot_contour(X, Y, data, vmin, vmax, title, filename):
    fig, ax = plt.subplots(figsize=(6, 6))
    contour = ax.contourf(X, Y, data, cmap='jet', vmin=vmin, vmax=vmax)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    fig.colorbar(contour, cax=cax, orientation='vertical')
    ax.set_title(title)
    plt.savefig(filename)
    plt.show()

def plot_streamlines(X, Y, u, v, title, filename):
    fig, ax = plt.subplots(figsize=(6, 6))

    # Adjust start points to fit within the grid_std boundaries
    x_min, x_max = X.min(), X.max()
    y_min, y_max = Y.min(), Y.max()
    start_points = [[i, j] for i in np.linspace(x_min, x_max, 50) for j in np.linspace(y_min, y_max, 50)]

    ax.streamplot(X, Y, u, v, start_points=start_points, integration_direction='forward', color="black")
    ax.set_title(title)
    plt.savefig(filename)
    plt.show()
def simp(Nx, Ny, d_t, Re, num_iters, convergence_criteria, alpha_p, alpha_v, time_stepping):
    
    d_x = 1 / Nx
    d_y = 1 / Ny
    dxdy = d_x / d_y
    dydx = d_y / d_x

    match time_stepping:
        case True:
            tc = d_x * d_y / d_t
        case False:
            tc=0

    u = np.zeros((Ny + 2, Nx + 1))
    v = np.zeros((Ny + 1, Nx + 2))
    p = np.zeros((Ny + 2, Nx + 2))

    # boundary conditions
    u_t = 1
    u_b = 0
    v_l = 0
    v_r = 0

    for iteration in range(num_iters):

        u_star = np.zeros((Ny + 2, Nx + 1))
        au = np.zeros((Ny + 2, Nx + 1))
        a_w = np.zeros((Ny + 2, Nx + 1))
        a_e = np.zeros((Ny + 2, Nx + 1))
        a_s = np.zeros((Ny + 2, Nx + 1))
        a_n = np.zeros((Ny + 2, Nx + 1))
        s = np.zeros((Ny + 1, Nx + 2))
        for j in range(1, Ny + 1):
            for i in range(1, Nx):
                au[j][i] = (0.25 * (u[j][i] + u[j][i + 1]) * d_y
                            - 0.25 * (u[j][i - 1] + u[j][i]) * d_y
                            + 0.25 * (v[j][i] + v[j][i + 1]) * d_x
                            - 0.25 * (v[j - 1][i] + v[j - 1][i + 1]) * d_x
                            + (2 / Re) * (dxdy + dydx))
                a_c = au[j][i] + tc
                a_e[j, i] = 0.25 * (u[j][i] + u[j][i + 1]) * d_y - (1 / Re) * dydx
                a_w[j, i] = -0.25 * (u[j][i - 1] + u[j][i]) * d_y - (1 / Re) * dydx
                a_n[j, i] = 0.25 * (v[j][i] + v[j][i + 1]) * d_x - (1 / Re) * dxdy
                a_s[j, i] = -0.25 * (v[j - 1][i] + v[j - 1][i + 1]) * d_x - (1 / Re) * dxdy

            for j in range(1, Ny + 1):
                for i in range(1, Nx):
                    s[j, i] = (p[j][i + 1] - p[j][i]) * d_y - tc * u[j][i]
            
            for itr in range(1000):
                for j in range(1, Ny + 1):
                    for i in range(1, Nx):
                        u_star[j, i] = -(a_e[j, i] * u[j, i + 1] + a_w[j, i] * u[j, i - 1] + a_n[j, i] * u[j + 1, i] + a_s[j, i] * u[j - 1, i] + s[j, i]) / a_c

            u = u_boundry(u,u_t,u_b)

        # v* calculation
        v_star = np.zeros((Ny + 1, Nx + 2))
        av = np.zeros((Ny + 1, Nx + 2))
        a_w = np.zeros((Ny + 1, Nx + 2))
        a_e = np.zeros((Ny + 1, Nx + 2))
        a_s = np.zeros((Ny + 1, Nx + 2))
        a_n = np.zeros((Ny + 1, Nx + 2))
        for j in range(1, Ny):
            for i in range(1, Nx + 1):
                av[j][i] = 0.25 * (v[j][i] + v[j + 1][i]) * d_x - 0.25 * (v[j - 1][i] + v[j][i]) * d_x\
                    + 0.25 * (u[j + 1][i] + u[j][i]) * d_y - 0.25 * (u[j + 1][i - 1] + u[j][i - 1]) * d_y\
                    + (2 / Re) * (dxdy + dydx) 

                a_c = av[j][i] + tc
                a_e[j,i] = 0.25 * (u[j + 1][i] + u[j][i]) * d_y - (1 / Re) * dydx
                a_w[j,i] = -0.25 * (u[j + 1][i - 1] + u[j][i - 1]) * d_y - (1 / Re) * dydx
                a_n[j,i] = 0.25 * (v[j][i] + v[j + 1][i]) * d_x - (1 / Re) * dxdy
                a_s[j,i] = -0.25 * (v[j - 1][i] + v[j][i]) * d_x - (1 / Re) * dxdy
                # s = np.zeros((Ny + 1, Nx + 2))
                for j in range(1, Ny + 1):
                    for i in range(1, Nx + 1):
                        s[j,i] = (p[j + 1][i] - p[j][i]) * d_x - tc * v[j][i]

                for itr in range(1000):
                    for j in range(1, Ny):
                        for i in range(1, Nx + 1):
                            v_star[j, i] = -(a_e[j, i] * v[j, i + 1] + a_w[j, i] * v[j, i - 1] +a_n[j, i] * v[j + 1, i] + a_s[j, i] * v[j - 1, i] + s[j, i]) / a_c
                v = v_boundry(v, v_l, v_r)

        # p' calculation

        p_prime = np.zeros((Ny + 2, Nx + 2))
        a_w = np.zeros((Ny + 2, Nx + 2))
        a_e = np.zeros((Ny + 2, Nx + 2))
        a_s = np.zeros((Ny + 2, Nx + 2))
        a_n = np.zeros((Ny + 2, Nx + 2))
        a_c = np.zeros((Ny + 2, Nx + 2))

        for j in range(1, Ny + 1):
            for i in range(1, Nx + 1):
                if i > 1:
                    a_w[j, i] = -((d_y) ** 2) / (au[j][i - 1] + tc)
                if i < Nx:
                    a_e[j, i] = -((d_y) ** 2) / (au[j][i] + tc)
                if j > 1:
                    a_s[j, i] = -((d_x) ** 2) / (av[j - 1][i] + tc)
                if j < Ny:
                    a_n[j, i] = -((d_x) ** 2) / (av[j][i] + tc)
                
                a_c[j, i] = -(a_w[j, i] + a_e[j, i] + a_s[j, i] + a_n[j, i])
        s = np.zeros((Ny + 2, Nx + 2))
        for j in range(1, Ny + 1):
            for i in range(1, Nx + 1):
                s[j, i] = (d_y * (u_star[j][i] - u_star[j][i - 1]) + d_x * (v_star[j][i] - v_star[j - 1][i]))
        for iter in range(1000):
            for j in range(1, Ny + 1):
                for i in range(1, Nx + 1):
                    p_prime[j, i] = -(a_e[j, i] * p_prime[j, i + 1] +
                                    a_w[j, i] * p_prime[j, i - 1] +
                                    a_n[j, i] * p_prime[j + 1, i] +
                                    a_s[j, i] * p_prime[j - 1, i] + s[j, i]) / a_c[j, i]

        # Apply boundary conditions
        p_prime[0, :] = p_prime[1, :]
        p_prime[-1, :] = p_prime[-2, :]
        p_prime[:, 0] = p_prime[:, 1]
        p_prime[:, -1] = p_prime[:, -2]
 
        # u_prime calculation
        u_prime = np.zeros((Ny + 2, Nx + 1))
        for j in range(1, Ny + 1):
            for i in range(1, Nx):
                u_prime[j][i] = d_y * (p_prime[j][i] - p_prime[j][i + 1]) / (au[j][i] + tc) 

        # v_prime calculation
        v_prime = np.zeros((Ny + 1, Nx + 2))
        for j in range(1, Ny):
            for i in range(1, Nx + 1):
                v_prime[j][i] = d_x * (p_prime[j][i] - p_prime[j + 1][i]) / (av[j][i] + tc)

        # correction
        p = p + alpha_p * p_prime
        u = u_star + alpha_v * u_prime
        v = v_star + alpha_v * v_prime

        u, v, p = apply_boundary_conditions(u, v, p, u_t, u_b, v_l, v_r)

        p_final = np.max(np.abs(p_prime))
        print(f"Iteration {iteration + 1}, p = {p_final}")
        print(f"Iteration {iteration + 1}, u = {np.max(np.abs(u_prime))}")
        print(f"Iteration {iteration + 1}, v = {np.max(np.abs(v_prime))}")
        
        if p_final < convergence_criteria and iteration > 10:
            print(f"Converged: {iteration + 1}")
            break

    return u, v, p


def grid_std(x_values, y1_values, y2_values, labels, title, xlabel, y1_label, y2_label, filename):
    fig, ax1 = plt.subplots(figsize=(6, 6))
    
    # First Y-axis (left)
    ax1.plot(x_values, y1_values, label=labels[0], color="blue")
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(y1_label, color="blue")
    ax1.tick_params(axis='y', labelcolor="blue")
    
    # Second Y-axis (right)
    ax2 = ax1.twinx()
    ax2.plot(x_values, y2_values, label=labels[1], color="red", linestyle="dashed")
    ax2.set_ylabel(y2_label, color="red")
    ax2.tick_params(axis='y', labelcolor="red")

    # Legends
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")

    plt.title(title)
    plt.grid_std()
    plt.savefig(filename)
    plt.show()


    
    d_x = 1 / Nx
    d_y = 1 / Ny
    dxdy = d_x / d_y
    dydx = d_y / d_x

    match time_stepping:
        case True:
            tc = d_x * d_y / d_t
        case False:
            tc=0

    u = np.zeros((Ny + 2, Nx + 1))
    v = np.zeros((Ny + 1, Nx + 2))
    p = np.zeros((Ny + 2, Nx + 2))

    # boundary conditions
    u_t = 1
    u_b = 0
    v_l = 0
    v_r = 0

    for iteration in range(num_iters):
        # u* calculation
        
        u_star = np.zeros((Ny + 2, Nx + 1))
        au = np.zeros((Ny + 2, Nx + 1))
        for j in range(1, Ny + 1):
            for i in range(1, Nx):
                au[j][i] = 0.25 * (u[j][i] + u[j][i + 1]) * d_y - 0.25 * (u[j][i - 1] + u[j][i]) * d_y\
                    + 0.25 * (v[j][i] + v[j][i + 1]) * d_x - 0.25 * (v[j - 1][i] + v[j - 1][i + 1]) * d_x\
                    + (2 / Re) * (dxdy + dydx)
                
                a_c = au[j][i] + tc                
                a_e = 0.25 * (u[j][i] + u[j][i + 1]) * d_y - (1 / Re) * dydx
                a_w = -0.25 * (u[j][i - 1] + u[j][i]) * d_y - (1 / Re) * dydx
                a_n = 0.25 * (v[j][i] + v[j][i + 1]) * d_x - (1 / Re) * dxdy
                a_s = -0.25 * (v[j - 1][i] + v[j - 1][i + 1]) * d_x - (1 / Re) * dxdy
                s = (p[j][i + 1] - p[j][i]) * d_y - tc * u[j][i]

                u_star[j][i] = -(a_e * u[j][i + 1] + a_w * u[j][i - 1] + a_n * u[j + 1][i] + a_s * u[j - 1][i] + s) / a_c
        

        # v* calculation
        v_star = np.zeros((Ny + 1, Nx + 2))
        av = np.zeros((Ny + 1, Nx + 2))
        for j in range(1, Ny):
            for i in range(1, Nx + 1):
                av[j][i] = 0.25 * (v[j][i] + v[j + 1][i]) * d_x - 0.25 * (v[j - 1][i] + v[j][i]) * d_x\
                    + 0.25 * (u[j + 1][i] + u[j][i]) * d_y - 0.25 * (u[j + 1][i - 1] + u[j][i - 1]) * d_y\
                    + (2 / Re) * (dxdy + dydx) 

                a_c = av[j][i] + tc                
                a_e = 0.25 * (u[j + 1][i] + u[j][i]) * d_y - (1 / Re) * dydx
                a_w = -0.25 * (u[j + 1][i - 1] + u[j][i - 1]) * d_y - (1 / Re) * dydx
                a_n = 0.25 * (v[j][i] + v[j + 1][i]) * d_x - (1 / Re) * dxdy
                a_s = -0.25 * (v[j - 1][i] + v[j][i]) * d_x - (1 / Re) * dxdy
                s = (p[j + 1][i] - p[j][i]) * d_x - tc * v[j][i]

                v_star[j][i] = -(a_e * v[j][i + 1] + a_w * v[j][i - 1] + a_n * v[j + 1][i] + a_s * v[j - 1][i] + s) / a_c

        # p' calculation

        p_prime = np.zeros((Ny + 2, Nx + 2))

        # Compute coefficients
        a_w = np.zeros((Ny + 2, Nx + 2))
        a_e = np.zeros((Ny + 2, Nx + 2))
        a_s = np.zeros((Ny + 2, Nx + 2))
        a_n = np.zeros((Ny + 2, Nx + 2))
        a_c = np.zeros((Ny + 2, Nx + 2))

        for j in range(1, Ny + 1):
            for i in range(1, Nx + 1):
                if i > 1:
                    a_w[j, i] = -((d_y) ** 2) / (au[j][i - 1] + tc)
                if i < Nx:
                    a_e[j, i] = -((d_y) ** 2) / (au[j][i] + tc)
                if j > 1:
                    a_s[j, i] = -((d_x) ** 2) / (av[j - 1][i] + tc)
                if j < Ny:
                    a_n[j, i] = -((d_x) ** 2) / (av[j][i] + tc)
                
                a_c[j, i] = -(a_w[j, i] + a_e[j, i] + a_s[j, i] + a_n[j, i])
        s = np.zeros((Ny + 2, Nx + 2))
        for j in range(1, Ny + 1):
            for i in range(1, Nx + 1):
                s[j, i] = (d_y * (u_star[j][i] - u_star[j][i - 1]) + d_x * (v_star[j][i] - v_star[j - 1][i]))
        for j in range(1, Ny + 1):
            for i in range(1, Nx + 1):
                p_prime[j, i] = -(a_e[j, i] * p_prime[j, i + 1] +
                                a_w[j, i] * p_prime[j, i - 1] +
                                a_n[j, i] * p_prime[j + 1, i] +
                                a_s[j, i] * p_prime[j - 1, i] + s[j, i]) / a_c[j, i]

        # Apply boundary conditions
        p_prime[0, :] = p_prime[1, :]
        p_prime[-1, :] = p_prime[-2, :]
        p_prime[:, 0] = p_prime[:, 1]
        p_prime[:, -1] = p_prime[:, -2]

        
        # u_prime calculation
        u_prime = np.zeros((Ny + 2, Nx + 1))
        for j in range(1, Ny + 1):
            for i in range(1, Nx):
                u_prime[j][i] = d_y * (p_prime[j][i] - p_prime[j][i + 1]) / (au[j][i] + tc) 

        # v_prime calculation
        v_prime = np.zeros((Ny + 1, Nx + 2))
        for j in range(1, Ny):
            for i in range(1, Nx + 1):
                v_prime[j][i] = d_x * (p_prime[j][i] - p_prime[j + 1][i]) / (av[j][i] + tc)

        # correction
        p = p + alpha_p * p_prime
        u = u_star + alpha_v * u_prime
        v = v_star + alpha_v * v_prime

        u, v, p = apply_boundary_conditions(u, v, p, u_t, u_b, v_l, v_r)

        p_final = np.max(np.abs(p_prime))
        print(f"Iteration {iteration + 1}, p = {p_final}")
        print(f"Iteration {iteration + 1}, u = {np.max(np.abs(u_prime))}")
        print(f"Iteration {iteration + 1}, v = {np.max(np.abs(v_prime))}")
        
        if p_final < convergence_criteria and iteration > 10:
            print(f"Converged: {iteration + 1}")
            break

    return u, v, p

# 3.4

Nx, Ny =  100, 100
convergence_criteria = 1e-5
max_iters = 100000
d_t = 1e-3
alpha_v = 0.8
alpha_p = 0.8
timestepping = True
d_x = 1 / Nx
d_y = 1 / Ny

x = np.linspace(0, 1, Nx + 1)
y = np.linspace(0, 1 + d_y, Ny + 1)
X, Y = np.meshgrid(x, y)

Re = 1
u_1, v_1, p_1 = simp(Nx, Ny, d_t, Re, max_iters, convergence_criteria, alpha_p, alpha_v, timestepping)

u_min, u_max = np.min(u_1), np.max(u_1)
v_min, v_max = np.min(v_1), np.max(v_1)
p_min, p_max = np.min(p_1), np.max(p_1)

# contour plot
plot_contour(X, Y, u_1[:-1, :], u_min, u_max, "Re = 1, u Contour", "u_contour.png")
plot_contour(X, Y, v_1[:, :-1], v_min, v_max, "Re = 1, v Contour", "v_contour.png")
plot_contour(X, Y, p_1[:-1, :-1], p_min, p_max, "Re = 1, p Contour", "p_contour.png")
# Compute and plot vorticity
dv_dx = np.gradient(v_1, axis=1)[:, :-1]  
du_dy = np.gradient(u_1, axis=0)[:-1, :]  
vorticity = dv_dx - du_dy
vorticity_min, vorticity_max = np.min(vorticity), np.max(vorticity)
plot_contour(X, Y, vorticity, vorticity_min, vorticity_max, "Re = 1, Vorticity", "vorticity_contour.png")
# streamline
X_stream, Y_stream = X[1:-1, 1:-1], Y[1:-1, 1:-1]
U_stream = u_1[1:-2, 1:-1]
V_stream = v_1[1:-1, 1:-2] 
plot_streamlines(X_stream, Y_stream, U_stream, V_stream, "Re = 1, Streamlines", "streamlines.png")

Re = 100
u_2, v_2, p_2 = simp(Nx, Ny, d_t, Re, max_iters, convergence_criteria, alpha_p, alpha_v, timestepping)

u_min2, u_max2 = np.min(u_2), np.max(u_2)
v_min2, v_max2 = np.min(v_2), np.max(v_2)
p_min2, p_max2 = np.min(p_1), np.max(p_2)

# contour plot
plot_contour(X, Y, u_2[:-1, :], u_min2, u_max2, "Re = 100, u Contour", "u_contour.png")
plot_contour(X, Y, v_2[:, :-1], v_min2, v_max2, "Re = 100, v Contour", "v_contour.png")
plot_contour(X, Y, p_2[:-1, :-1], p_min2, p_max2, "Re = 100, p Contour", "p_contour.png")
# Compute and plot vorticity
dv_dx2 = np.gradient(v_2, axis=1)[:, :-1]  
du_dy2 = np.gradient(u_2, axis=0)[:-1, :]  
vorticity2 = dv_dx2 - du_dy2
vorticity_min2, vorticity_max2 = np.min(vorticity2), np.max(vorticity2)
plot_contour(X, Y, vorticity2, vorticity_min2, vorticity_max2, "Re = 100, Vorticity", "vorticity_contour.png")
# streamline
X_stream2, Y_stream2 = X[1:-1, 1:-1], Y[1:-1, 1:-1]
U_stream2 = u_1[1:-2, 1:-1]
V_stream2 = v_1[1:-1, 1:-2] 
plot_streamlines(X_stream2, Y_stream2, U_stream2, V_stream2, "Re = 100, Streamlines", "streamlines.png")

Re = 1000
u_3, v_3, p_3 = simp(Nx, Ny, d_t, Re, max_iters, convergence_criteria, alpha_p, alpha_v, timestepping)

u_min3, u_max3 = np.min(u_3), np.max(u_3)
v_min3, v_max3 = np.min(v_3), np.max(v_3)
p_min3, p_max3 = np.min(p_3), np.max(p_3)

# contour plot
plot_contour(X, Y, u_3[:-1, :], u_min3, u_max3, "Re = 1000, u Contour", "u_contour.png")
plot_contour(X, Y, v_3[:, :-1], v_min3, v_max3, "Re = 1000, v Contour", "v_contour.png")
plot_contour(X, Y, p_3[:-1, :-1], p_min3, p_max3, "Re = 1000, p Contour", "p_contour.png")
# Compute and plot vorticity
dv_dx3 = np.gradient(v_3, axis=1)[:, :-1]  
du_dy3 = np.gradient(u_3, axis=0)[:-1, :]  
vorticity3 = dv_dx3 - du_dy3
vorticity_min3, vorticity_max3 = np.min(vorticity3), np.max(vorticity3)
plot_contour(X, Y, vorticity3, vorticity_min3, vorticity_max3, "Re = 1000, Vorticity", "vorticity_contour.png")
# streamline
X_stream, Y_stream = X[1:-1, 1:-1], Y[1:-1, 1:-1]
U_stream3 = u_3[1:-2, 1:-1]
V_stream3 = v_3[1:-1, 1:-2] 
plot_streamlines(X_stream, Y_stream, U_stream3, V_stream3, "Re = 1000, Streamlines", "streamlines.png")



# 3.5

u_1_cal = np.zeros((Ny + 1, Nx + 1))
v_1_cal = np.zeros((Ny + 1, Nx + 1))
p_1_cal = np.zeros((Ny + 1, Nx + 1))
for j in range(Ny + 1):
    for i in range(Nx + 1):
        u_1_cal[j][i] = 0.5 * (u_1[j + 1][i] + u_1[j][i])
        v_1_cal[j][i] = 0.5 * (v_1[j][i + 1] + v_1[j][i])
        p_1_cal[j][i] = 0.25 * (p_1[j][i] + p_1[j + 1][i] + p_1[j][i + 1] + p_1[j + 1][i + 1])

u_2_cal = np.zeros((Ny + 1, Nx + 1))
v_2_cal = np.zeros((Ny + 1, Nx + 1))
p_2_cal = np.zeros((Ny + 1, Nx + 1))
for j in range(Ny + 1):
    for i in range(Nx + 1):
        u_2_cal[j][i] = 0.5 * (u_2[j + 1][i] + u_2[j][i])
        v_2_cal[j][i] = 0.5 * (v_2[j][i + 1] + v_2[j][i])
        p_2_cal[j][i] = 0.25 * (p_2[j][i] + p_2[j + 1][i] + p_2[j][i + 1] + p_2[j + 1][i + 1])

u_3_cal = np.zeros((Ny + 1, Nx + 1))
v_3_cal = np.zeros((Ny + 1, Nx + 1))
p_3_cal = np.zeros((Ny + 1, Nx + 1))
for j in range(Ny + 1):
    for i in range(Nx + 1):
        u_3_cal[j][i] = 0.5 * (u_3[j + 1][i] + u_3[j][i])
        v_3_cal[j][i] = 0.5 * (v_3[j][i + 1] + v_3[j][i])
        p_3_cal[j][i] = 0.25 * (p_3[j][i] + p_3[j + 1][i] + p_3[j][i + 1] + p_3[j + 1][i + 1])

def lhs_x(u, v, d_x, d_y):
    du2_dx = np.gradient(np.dot(u, u), d_x, axis=1)
    duv_dy = np.gradient(np.dot(u, v), d_y, axis=0)
    return du2_dx + duv_dy

def rhs_x(u, p, d_x, d_y, Re):
    dp_dx = np.gradient(p, d_x, axis=1)
    du_dx = np.gradient(u, d_x, axis=1)
    d2u_dx2 = np.gradient(du_dx, d_x, axis=1)
    du_dy = np.gradient(u, d_y, axis=0)
    d2u_dy2 = np.gradient(du_dy, d_y, axis=0)

    return -dp_dx + (1 / Re) * (d2u_dx2 + d2u_dy2)

def lhs_y(u, v, d_x, d_y):
    duv_dx = np.gradient(np.dot(u, v), d_x, axis=1)
    dv2_dy = np.gradient(np.dot(v, v), d_y, axis=0)

    return duv_dx + dv2_dy

def rhs_y(v, p, d_x, d_y, Re):
    dp_dy = np.gradient(p, d_y, axis=0)
    dv_dx = np.gradient(v, d_x, axis=1)
    d2v_dx2 = np.gradient(dv_dx, d_x, axis=1)
    dv_dy = np.gradient(v, d_y, axis=0)
    d2v_dy2 = np.gradient(dv_dy, d_y, axis=0)

    return -dp_dy + (1 / Re) * (d2v_dx2 + d2v_dy2)

def continuity(u, v, d_x, d_y):
    du_dx = np.gradient(u, d_x, axis=1)
    dv_dy = np.gradient(v, d_y, axis=0)

    return du_dx + dv_dy


def plot_all_contours(X, Y, diff_x, diff_y, continuity, Re, title, Nx=Nx):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Titles and data
    titles = [
        f"X Momentum Difference at Re = 1",
        f"Y Momentum Difference at Re = 1",
        f"Continuity Residual at Re = 1"
    ]
    data_list = [diff_x, diff_y, continuity]

    for i, ax in enumerate(axes):
        contour = ax.contourf(X, Y, data_list[i], levels=Nx, cmap='hot')  # Match original contour levels
        
        ax.set_title(titles[i])  # Set correct title
        
        # Colorbar
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.05)
        fig.colorbar(contour, cax=cax, orientation='vertical')

    plt.tight_layout()
    plt.savefig(f"momentum_plots_Re_{Re}.png", dpi=300)
    plt.show()

# Re = 1
lhs_x_1 = lhs_x(u_1_cal, v_1_cal, d_x, d_y)
rhs_x_1 = rhs_x(u_1_cal, p_1_cal, d_x, d_y, 1)
lhs_y_1 = lhs_y(u_1_cal, v_1_cal, d_x, d_y)
rhs_y_1 = rhs_y(v_1_cal, p_1_cal, d_x, d_y, 1)
continuity_1 = continuity(u_1_cal, v_1_cal, d_x, d_y)

diff_x_1 = lhs_x_1 - rhs_x_1
diff_y_1 = lhs_y_1 - rhs_y_1

plot_all_contours(X, Y, diff_x_1, diff_y_1, continuity_1, 1, "Re = 1", Nx=100)

# Re = 100

lhs_x_2 = lhs_x(u_2_cal, v_2_cal, d_x, d_y)
rhs_x_2 = rhs_x(u_2_cal, p_2_cal, d_x, d_y, 1)
lhs_y_2 = lhs_y(u_2_cal, v_2_cal, d_x, d_y)
rhs_y_2 = rhs_y(v_2_cal, p_2_cal, d_x, d_y, 1)
continuity_2 = continuity(u_2_cal, v_2_cal, d_x, d_y)

diff_x_2 = lhs_x_2 - rhs_x_2
diff_y_2 = lhs_y_2 - rhs_y_2

plot_all_contours(X, Y, diff_x_2, diff_y_2, continuity_2, 1, "Re = 100", Nx=100)

# Re = 1000

lhs_x_3 = lhs_x(u_3_cal, v_3_cal, d_x, d_y)
rhs_x_3 = rhs_x(u_3_cal, p_3_cal, d_x, d_y, 1)
lhs_y_3 = lhs_y(u_3_cal, v_3_cal, d_x, d_y)
rhs_y_3 = rhs_y(v_3_cal, p_3_cal, d_x, d_y, 1)
continuity_3 = continuity(u_3_cal, v_3_cal, d_x, d_y)

diff_x_3 = lhs_x_3 - rhs_x_3
diff_y_3 = lhs_y_3 - rhs_y_3

plot_all_contours(X, Y, diff_x_3, diff_y_3, continuity_3, 1, "Re = 1000", Nx=100)



# 3.6



grid_sizes = {'coarser': 50, 'medium': 100, 'finer': 200}
Reynolds_numbers = [1, 100, 1000]
convergence_criteria = 1e-10
max_iters = 10000
delta_t = 1e-3
velocity_relaxation = 0.8
pressure_relaxation = 0.8
timestepping = False

for grid_name, grid_size in grid_sizes.items():
    Nx, Ny = grid_size, grid_size
    x_vals = np.linspace(0, 1, Nx + 1)
    y_vals = np.linspace(0, 1, Ny + 1)

    for Re in Reynolds_numbers:
        print(f"Running simulation for {grid_name} grid_std, Re = {Re}")

        u, v, p = simp(Nx, Ny, delta_t, Re, max_iters, convergence_criteria, pressure_relaxation, velocity_relaxation, timestepping)

        # Convert staggered grid_std to collocated grid_std
        u_cal = np.zeros((Ny + 1, Nx + 1))
        u_cal = np.zeros((Ny + 1, Nx + 1))
        p_cal = np.zeros((Ny + 1, Nx + 1))

        for j in range(Ny + 1):
            for i in range(Nx + 1):
                u_cal[j][i] = 0.5 * (u[j + 1][i] + u[j][i])
                u_cal[j][i] = 0.5 * (v[j][i + 1] + v[j][i])
                p_cal[j][i] = 0.25 * (p[j][i] + p[j + 1][i] + p[j][i + 1] + p[j + 1][i + 1])

        # Index for plotting
        x_index = np.abs(x_vals - 0.5).argmin()
        y_index = np.abs(y_vals - 0.5).argmin()

        # Plot and save separately
        # Plot for u
        grid_std(
            x_vals,
            u_cal[:, x_index],  # u along x
            u_cal[y_index, :],  # u along y
            [f"{grid_size}² grid_std, x = 0.5", f"{grid_size}² grid_std, y = 0.5"],
            f"$Re = {Re}$, $u$",
            "x or y",
            "u along x",
            "u along y",
            f"Re{Re}_u_{grid_name}.png"
        )

        # Plot for v
        grid_std(
            x_vals,
            u_cal[:, x_index],  # v along x
            u_cal[y_index, :],  # v along y
            [f"{grid_size}² grid_std, x = 0.5", f"{grid_size}² grid_std, y = 0.5"],
            f"$Re = {Re}$, $v$",
            "x or y",
            "v along x",
            "v along y",
            f"Re{Re}_v_{grid_name}.png"
        )

        # Plot for p
        grid_std(
            x_vals,
            p_cal[:, x_index],  # p along x
            p_cal[y_index, :],  # p along y
            [f"{grid_size}² grid_std, x = 0.5", f"{grid_size}² grid_std, y = 0.5"],
            f"$Re = {Re}$, $p$",
            "x or y",
            "p along x",
            "p along y",
            f"Re{Re}_p_{grid_name}.png"
        )
print("Simulation complete")
