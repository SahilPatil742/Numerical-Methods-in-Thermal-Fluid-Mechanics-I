# 2D Lid-Driven Cavity Flow – Artificial Compressibility 

## Overview
This project numerically solves the 2D lid-driven cavity flow using the SIMPLE algorithm. The code simulates unsteady, incompressible Navier–Stokes equations on a unit square.

## Problem Setup
- **Domain:** Square cavity ($1 \times 1$)
- **Top Wall:** Moves right at ($u = 1$, $v = 0$)
- **Other Walls:** Stationary, no-slip (($u = v = 0$))
- **Flow Regime:** Low Reynolds number (default ($Re = 1$)), laminar, incompressible

## Method Summary
- **Numerical Scheme:** Explicit finite differences; SIMPLE algorithm
- **Algorithm:** Iterative time-marching, updating velocity and pressure fields until divergence residual meets a target tolerance
- **Visualization:** Python contour plots for velocity and pressure fields

## Boundary Conditions
- **Top (lid):** ($u = 1$, $v = 0$)
- **Bottom, Left, Right:** ($u = 0$, $v = 0$) (no-slip)

---

Full methodology, detailed results, validation, and discussion are provided in [Report.pdf](Report.pdf). Please see the report for all technical details.