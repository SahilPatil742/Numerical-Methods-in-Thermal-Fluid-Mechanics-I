# 2D Boundary Layer Over Flat Plate – Finite Difference 

## Overview
This project solves the 2D laminar boundary layer over a flat plate using finite difference methods in Python.

## Problem Setup
- Simulates incompressible flow over a flat plate.
- Uses dimensionless variables for velocity and length.
- Solves for streamwise ($u$) and wall-normal ($v$) velocity profiles.

## Method Summary
- Discretizes the governing equations using forward, central, and backward differences.
- Marches solution downstream (in $x$), solving for the velocity field at each location.
- Supports grid sensitivity analysis and comparison to the Blasius analytical solution.

## Boundary Conditions
- At $y = 0$: $u = v = 0$ (no-slip)
- At $y \to \infty$: $u = 1$ (free stream)
- At $x = 0$: $u = 1$ except at the wall, where $u = 0$


---

**For full details on formulation, numerical implementation, results, and validation, see the [Report.pdf](Report.pdf) report included in this folder.**