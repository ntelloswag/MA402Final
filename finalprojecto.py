#!/usr/bin/env python3
"""
3D Laplacian Solver using Multigrid Methods.

Solves the boundary value problem:
    -∇²u = 1  on (0,1)³ with u = 1 on boundary

Uses finite differences with 7-point stencil and PETSc's KSP solver.

Usage:
    python tutorial_module.py
    python tutorial_module.py -da_grid_x 33 -da_grid_y 33 -da_grid_z 33
"""

import sys
from petsc4py import PETSc
from mpi4py import MPI
import numpy as np


def compute_rhs(ksp, b, ctx):
    r"""
    Assemble the right-hand side vector for the discretized Laplacian equation.

    This function constructs the forcing term of the discrete linear system
    resulting from finite difference discretization of -∇²u = 1.

    At boundary points (x, y, or z ∈ {0, 1}), the boundary condition u = 1 is
    enforced by setting the RHS to the value that makes the row equation consistent
    with the boundary condition after incorporating the stencil coefficients.

    At interior points, the RHS is simply the product hx·hy·hz (the grid cell volume),
    representing the integral of the source term 1 over the cell.

    Parameters
    ----------
    ksp : PETSc.KSP
        The Krylov subspace solver context. Used to retrieve the discretization
        manager (DM) via ksp.getDM().

    b : PETSc.Vec
        The output vector to be filled. Must be pre-allocated and compatible
        with the DM's vector space.

    ctx : object
        Optional context pointer (not used in this implementation).

    Returns
    -------
    None

    Notes
    -----
    Mathematical Details:
    
    For interior points (i, j, k) where 0 < i < mx-1, 0 < j < my-1, 0 < k < mz-1:
        b[i,j,k] = hx·hy·hz
        (the right-hand side of -∇²u = 1)

    For boundary points, the system enforces u = 1 by setting:
        b[i,j,k] = 2(hx·hy/hz + hx·hz/hy + hy·hz/hx)
        (accounts for the boundary value in the stencil)

    Complexity: O(mx·my·mz) (serial), O(local_size) (parallel)

    Examples
    --------
    This function is called automatically by KSP.solve():
    
    >>> ksp.setComputeRHS(compute_rhs, None)
    >>> ksp.solve()  # This internally calls compute_rhs
    
    To access the assembled RHS vector:
    
    >>> b = ksp.getRhs()
    >>> b_norm = b.norm()
    >>> print(f"RHS vector norm: {b_norm}")
    """
    dm = ksp.getDM()
    mx, my, mz = dm.sizes

    # Grid spacing (assuming unit domain [0,1]³)
    hx = 1.0 / (mx - 1)
    hy = 1.0 / (my - 1)
    hz = 1.0 / (mz - 1)

    # Pre-computed stencil coefficients for boundary treatment
    # These are the off-diagonal coefficients from the 7-point stencil
    hxhy_hz = hx * hy / hz
    hxhz_hy = hx * hz / hy
    hyHz_hx = hy * hz / hx

    # Get local portion of the computational domain
    xs, xe = dm.getRanges()[0]
    ys, ye = dm.getRanges()[1]
    zs, ze = dm.getRanges()[2]

    # Access local array (reshape for easier 3D indexing)
    b_array = b.getArray().reshape((ze - zs, ye - ys, xe - xs))

    for k in range(zs, ze):
        for j in range(ys, ye):
            for i in range(xs, xe):
                # Check if point is on boundary
                if (i == 0 or j == 0 or k == 0 or
                    i == mx - 1 or j == my - 1 or k == mz - 1):
                    # Boundary point: RHS incorporates boundary value
                    b_array[k - zs, j - ys, i - xs] = 2.0 * (hxhy_hz + hxhz_hy + hyHz_hx)
                else:
                    # Interior point: RHS is just the source term
                    b_array[k - zs, j - ys, i - xs] = hx * hy * hz

    b.restoreArray()


def compute_matrix(ksp, jac, B, ctx):
    r"""
    Assemble the discrete Laplacian matrix using a 7-point stencil.

    Constructs the finite difference discretization matrix for the 3D Laplacian
    operator on a structured grid. Uses second-order centered differences with
    a star-shaped stencil pattern (coupling each point to its 6 nearest neighbors
    and itself).

    Parameters
    ----------
    ksp : PETSc.KSP
        The Krylov subspace solver context. Used to retrieve the discretization
        manager (DM).

    jac : PETSc.Mat
        Unused Jacobian matrix parameter (for SNES compatibility). Ignored.

    B : PETSc.Mat
        The output matrix to be filled. Must be pre-allocated as a sparse matrix
        compatible with the DM's discretization. Matrix is assembled in-place
        (INSERT_VALUES mode).

    ctx : object
        Optional context pointer (not used in this implementation).

    Returns
    -------
    None

    Notes
    -----
    Stencil Pattern:
    
    For an interior point (i, j, k), the 7-point star stencil is:
    
        -∂²u/∂z²:  -hx·hy/hz · u[k-1,j,i]
        -∂²u/∂y²:  -hx·hz/hy · u[k,j-1,i]
        -∂²u/∂x²:  -hy·hz/hx · u[k,j,i-1]
        Diagonal:  2(hx·hy/hz + hx·hz/hy + hy·hz/hx) · u[k,j,i]
        -∂²u/∂x²:  -hy·hz/hx · u[k,j,i+1]
        -∂²u/∂y²:  -hx·hz/hy · u[k,j+1,i]
        -∂²u/∂z²:  -hx·hy/hz · u[k+1,j,i]
    
    For boundary points, only the diagonal entry is set to enforce u = 1.

    Matrix Properties:
    - Symmetric positive definite (for this problem)
    - Size: (mx·my·mz) × (mx·my·mz)
    - Sparsity: 7 non-zeros per row (interior), 1 per row (boundary)
    - Condition number: O(1/h²), where h is grid spacing

    Complexity: O(mx·my·mz) (serial), O(local_size) (parallel)

    Examples
    --------
    This function is called automatically by KSP.solve():
    
    >>> ksp.setComputeOperators(compute_matrix, None)
    >>> ksp.solve()  # This internally calls compute_matrix
    
    To inspect the assembled matrix:
    
    >>> A = ksp.getOperators()[0]
    >>> print(f"Matrix size: {A.size}")
    >>> print(f"Non-zeros: {A.getNNZ()}")
    """
    dm = ksp.getDM()
    mx, my, mz = dm.sizes

    # Grid spacing
    hx = 1.0 / (mx - 1)
    hy = 1.0 / (my - 1)
    hz = 1.0 / (mz - 1)

    # Pre-computed stencil coefficients
    hxhy_hz = hx * hy / hz
    hxhz_hy = hx * hz / hy
    hyHz_hx = hy * hz / hx

    # Get local portion
    xs, xe = dm.getRanges()[0]
    ys, ye = dm.getRanges()[1]
    zs, ze = dm.getRanges()[2]

    for k in range(zs, ze):
        for j in range(ys, ye):
            for i in range(xs, xe):
                row_idx = (k, j, i)

                if (i == 0 or j == 0 or k == 0 or
                    i == mx - 1 or j == my - 1 or k == mz - 1):
                    # Boundary point: diagonal entry for enforcing u = 1
                    col_indices = [(k, j, i)]
                    values = [2.0 * (hxhy_hz + hxhz_hy + hyHz_hx)]
                    B.setValuesStencil([row_idx], col_indices, values, PETSc.InsertMode.INSERT_VALUES)
                else:
                    # Interior point: 7-point stencil
                    col_indices = [
                        (k - 1, j, i),      # u[k-1,j,i]   (z - 1)
                        (k, j - 1, i),      # u[k,j-1,i]   (y - 1)
                        (k, j, i - 1),      # u[k,j,i-1]   (x - 1)
                        (k, j, i),          # u[k,j,i]     (center)
                        (k, j, i + 1),      # u[k,j,i+1]   (x + 1)
                        (k, j + 1, i),      # u[k,j+1,i]   (y + 1)
                        (k + 1, j, i),      # u[k+1,j,i]   (z + 1)
                    ]

                    values = [
                        -hxhy_hz,                                          # v[0]
                        -hxhz_hy,                                          # v[1]
                        -hyHz_hx,                                          # v[2]
                        2.0 * (hxhy_hz + hxhz_hy + hyHz_hx),              # v[3] (diagonal)
                        -hyHz_hx,                                          # v[4]
                        -hxhz_hy,                                          # v[5]
                        -hxhy_hz,                                          # v[6]
                    ]

                    B.setValuesStencil([row_idx], col_indices, values, PETSc.InsertMode.INSERT_VALUES)

    B.assemble()


def compute_initial_guess(ksp, x, ctx):
    """
    Set the initial guess for the iterative solver.

    Parameters
    ----------
    ksp : PETSc.KSP
        The Krylov subspace solver context.

    x : PETSc.Vec
        The solution vector to initialize.

    ctx : object
        Optional context pointer (not used in this implementation).

    Returns
    -------
    None

    Notes
    -----
    A zero initial guess is used, which is a common choice for Poisson-like
    problems with multigrid preconditioning.

    Examples
    --------
    >>> ksp.setComputeInitialGuess(compute_initial_guess, None)
    """
    x.set(0.0)


def main():
    """
    Main solver routine: set up and solve the 3D Laplacian problem.

    This function orchestrates the complete solution workflow:
    1. Create KSP solver and DMDA discretization
    2. Attach callbacks for RHS, matrix, and initial guess computation
    3. Configure solver from command-line options
    4. Solve the linear system
    5. Compute and report residual norm

    Examples
    --------
    >>> python laplacian_3d.py
    Solves 3D Laplacian using multigrid
    Residual norm 1.234567e-08

    With custom options:
    >>> python laplacian_3d.py -pc_type mg -da_grid_x 33 -da_grid_y 33 -da_grid_z 33 -ksp_monitor_short
    """
    # Initialize PETSc with command-line arguments
    PETSc.initialize(sys.argv)
    
    PETSc.Sys.Print("Solves 3D Laplacian using multigrid")

    # Create KSP solver (Krylov Subspace linear solver)
    ksp = PETSc.KSP().create()

    # Create 3D DMDA (Distributed Memory Data Array)
    # DMDA manages the structured grid and local/global indexing
    da = PETSc.DMDA().create(
        dim=3,
        sizes=(7, 7, 7),  # Default grid: 7×7×7 points
        stencil_type=PETSc.DMDA.StencilType.STAR,  # 7-point stencil pattern
        dof=1,            # 1 degree of freedom per point
        stencil_width=1   # Stencil extends 1 point in each direction
    )
    da.setUp()

    # Attach DM to KSP for automatic handling of parallelization
    ksp.setDM(da)

    # Register user-defined callbacks
    ksp.setComputeInitialGuess(compute_initial_guess, None)
    ksp.setComputeRHS(compute_rhs, None)
    ksp.setComputeOperators(compute_matrix, None)

    # Load command-line options (allows customization without recompilation)
    # Example: -pc_type mg, -da_grid_x 21, -ksp_monitor_short
    ksp.setFromOptions()

    # Solve the linear system Ax = b
    ksp.solve()

    # Extract solution and operators
    x = ksp.getSolution()
    b = ksp.getRhs()
    A = ksp.getOperators()[0]

    # Compute residual: r = Ax - b
    r = b.duplicate()
    A.mult(x, r)
    r.axpy(-1.0, b)  # r := r - b
    residual_norm = r.norm()

    # Report results
    PETSc.Sys.Print(f"Residual norm {residual_norm:.6e}")

    # Get solver statistics
    num_iterations = ksp.getIterationNumber()
    PETSc.Sys.Print(f"Solver converged in {num_iterations} iterations")

    # Cleanup
    r.destroy()
    ksp.destroy()
    da.destroy()

    PETSc.Finalize()


if __name__ == "__main__":
    main()
