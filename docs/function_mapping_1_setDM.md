# Function Mapping: KSP.setDM()

## Overview

**Python Method**: `ksp.setDM(dm)`  
**Underlying C Function**: `KSPSetDM()`  
**petsc4py Source**: [petsc4py/src/PETSc/KSP.pyx](https://gitlab.com/petsc/petsc4py/-/blob/main/src/PETSc/KSP.pyx)  
**PETSc C Source**: [PETSc/src/ksp/ksp/interface/itfunc.c](https://gitlab.com/petsc/petsc/-/blob/main/src/ksp/ksp/interface/itfunc.c)  
**C Header**: [PETSc/include/petscksp.h](https://gitlab.com/petsc/petsc/-/blob/main/include/petscksp.h)

---

## Mathematical Context

The KSP (Krylov Subspace solver) object in PETSc is designed to solve linear systems:

$$\mathbf{A}\mathbf{x} = \mathbf{b}$$

where $\mathbf{A}$ is a matrix, $\mathbf{x}$ is the unknown solution, and $\mathbf{b}$ is the right-hand side.

For structured grid problems (like our 3D Laplacian), the **DM (Discretization Manager)** encodes:
- Grid topology and geometry
- Local/global index mappings
- Boundary conditions
- Parallel data distribution

By attaching a DM to a KSP, we tell the solver:

1. **How to partition the domain** across processors
2. **How to manage vectors and matrices** compatible with the grid structure
3. **How to interpret stencil notation** in discretization functions

---

## C Function Signature

```c
PetscErrorCode KSPSetDM(KSP ksp, DM dm)
```

### Parameters (C)

| Name | Type | In/Out | Description |
|------|------|--------|-------------|
| `ksp` | `KSP` | Input | The Krylov subspace solver context |
| `dm` | `DM` | Input | The discretization manager object |

### Return Value

`PetscErrorCode` – Returns `PETSC_SUCCESS` on success, error code on failure.

---

## Python Signature

```python
ksp.setDM(dm: PETSc.DM) -> None
```

### Parameters (Python)

| Name | Type | Description |
|------|------|-------------|
| `dm` | `PETSc.DM` | The discretization manager (can be DMDA, DMPLEX, etc.) |

### Returns

`None` (modifies `ksp` in-place)

---

## petsc4py Implementation

From [KSP.pyx](https://gitlab.com/petsc/petsc4py/-/blob/main/src/PETSc/KSP.pyx):

```cython
def setDM(self, DM dm):
    """
    Set the discretization manager for the KSP solver.
    
    The DM encodes information about the discretization (grid structure,
    local/global indices, parallelization strategy).
    """
    cdef PetscDM cdm = dm.dm if dm is not None else NULL
    CHKERR(KSPSetDM(self.ksp, cdm))
```

**Type Mapping**:
- `DM` (petsc4py) → `PetscDM` (C, an opaque pointer)
- `ksp.setDM()` calls → `CHKERR(KSPSetDM(...))` (error checking macro)

---

## Detailed Description

### What setDM Does

When you call `ksp.setDM(dm)`, the KSP solver:

1. **Stores a reference** to the DM internally
2. **Validates** that the DM has been set up (`DMSetUp()` must be called first)
3. **Caches** this reference for use during solve operations

### Why This Matters

Without `setDM()`:
- You must manually create vectors and matrices matching your discretization
- You cannot use callback functions like `setComputeRHS()`, `setComputeOperators()`
- Index management becomes your responsibility (error-prone on parallel machines)

With `setDM()`:
- Vectors and matrices are **automatically sized and distributed**
- Callback functions receive the DM and can use **stencil-based indexing**
- **Automatic MPI communication** for ghost values
- **Multigrid hierarchies** can be constructed automatically

---

## Relationship to Other Functions

### Related Functions Called After setDM()

| Function | Purpose |
|----------|---------|
| `ksp.setComputeInitialGuess()` | Register callback; receives DM via `ksp.getDM()` |
| `ksp.setComputeRHS()` | Register callback; uses DM for vector assembly |
| `ksp.setComputeOperators()` | Register callback; uses DM for matrix assembly |
| `dm.setFromOptions()` | Configure DM from command-line before attach |
| `dm.setUp()` | Finalize DM setup before attaching to KSP |

### Typical Call Order

```python
# 1. Create objects
ksp = PETSc.KSP().create()
da = PETSc.DMDA().create(...)

# 2. Configure DM BEFORE attaching
da.setFromOptions()  # Read -da_grid_x, -da_grid_y, etc. from command line
da.setUp()           # Finalize DM setup

# 3. Attach DM to solver
ksp.setDM(da)  # <-- Key function call

# 4. Register callbacks (they need the DM)
ksp.setComputeRHS(compute_rhs, None)
ksp.setComputeOperators(compute_matrix, None)

# 5. Solve
ksp.solve()
```

---

## Minimal Working Example

```python
from petsc4py import PETSc

def my_rhs_func(ksp, b, ctx):
    dm = ksp.getDM()  # Get the DM we set earlier
    mx, my, mz = dm.sizes
    # Use DM to assemble RHS
    ...

def my_matrix_func(ksp, A, B, ctx):
    dm = ksp.getDM()  # Get the DM we set earlier
    # Use DM to assemble matrix
    ...

# Create solver
ksp = PETSc.KSP().create()

# Create and configure discretization
da = PETSc.DMDA().create(dim=3, sizes=(10, 10, 10))
da.setUp()

# ATTACH DM TO KSP
ksp.setDM(da)

# Now register callbacks
ksp.setComputeRHS(my_rhs_func, None)
ksp.setComputeOperators(my_matrix_func, None)

# Solve
ksp.setFromOptions()
ksp.solve()

# Check convergence
print(f"Converged in {ksp.getIterationNumber()} iterations")
```

---

## Implementation Detail: Internal State

In the C implementation (`src/ksp/ksp/interface/itfunc.c`), `KSPSetDM()`:

```c
PetscErrorCode KSPSetDM(KSP ksp, DM dm)
{
  PetscFunctionBegin;
  PetscValidHeaderSpecific(ksp, KSP_CLASSID, 1);
  if (dm) PetscValidHeaderSpecific(dm, DM_CLASSID, 2);
  PetscTryMethod(ksp, "KSPSetDM_C", (KSP, DM), (ksp, dm));
  PetscFunctionReturn(PETSC_SUCCESS);
}
```

It validates inputs and delegates to the DM object's virtual method table for customized behavior.

---

## Common Pitfalls

### ❌ Forgetting to call dm.setUp()

```python
da = PETSc.DMDA().create(dim=3, sizes=(10, 10, 10))
ksp.setDM(da)  # ❌ WRONG: DM not finalized
```

**Error**: Segmentation fault or assertion failure

**Fix**:
```python
da = PETSc.DMDA().create(dim=3, sizes=(10, 10, 10))
da.setUp()  # ✅ Finalize before attaching
ksp.setDM(da)
```

### ❌ Calling setDM() after ksp.solve()

The DM must be attached **before** registering callbacks.

```python
ksp = PETSc.KSP().create()
ksp.solve()
ksp.setDM(da)  # ❌ Too late!
```

### ✅ Correct Pattern

```python
ksp = PETSc.KSP().create()
da = PETSc.DMDA().create(...)
da.setUp()
ksp.setDM(da)           # Attach first
ksp.setComputeRHS(...)  # Then register callbacks
ksp.solve()             # Then solve
```

---

## Performance Implications

- **Time Complexity**: O(1) – Just stores a pointer
- **Space Complexity**: O(1) – Minimal overhead
- **Impact**: Enables automatic parallelization and multigrid

The actual parallel communication and memory allocation happen in downstream functions (`setComputeRHS`, `setComputeOperators`).

---

## References

1. **PETSc Manual - KSP**: https://petsc.org/release/docs/manual/ksp/
2. **PETSc Manual - DM**: https://petsc.org/release/docs/manual/dm/
3. **PETSc Source** - `src/ksp/ksp/interface/itfunc.c` (line ~200)
4. **petsc4py Documentation**: https://www.mcs.anl.gov/petsc/petsc4py-current/docs/
5. **C Header** - `include/petscksp.h` (search for `KSPSetDM`)

---

## Summary

| Aspect | Details |
|--------|---------|
| **What** | Attach a discretization manager to a KSP solver |
| **When** | Before registering callbacks or solving |
| **Why** | Enables automatic parallelization, stencil-based assembly, MPI communication |
| **Complexity** | O(1) time and space |
| **Error Handling** | Requires DM to be initialized via setUp() |
| **Typical Usage** | `ksp.setDM(da)` in a single line after `da.setUp()` |
