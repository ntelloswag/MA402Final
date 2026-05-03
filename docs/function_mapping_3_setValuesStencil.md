# Function Mapping: Mat.setValuesStencil()

## Overview

**Python Method**: `mat.setValuesStencil(rows, cols, values, mode)`  
**Underlying C Function**: `MatSetValuesStencil()`  
**petsc4py Source**: [petsc4py/src/PETSc/Mat.pyx](https://gitlab.com/petsc/petsc4py/-/blob/main/src/PETSc/Mat.pyx)  
**PETSc C Source**: [PETSc/src/mat/interface/matrix.c](https://gitlab.com/petsc/petsc/-/blob/main/src/mat/interface/matrix.c)  
**C Header**: [PETSc/include/petscmat.h](https://gitlab.com/petsc/petsc/-/blob/main/include/petscmat.h)

---

## Mathematical Context

In finite difference discretization, we assemble a sparse matrix $\mathbf{A}$ from stencil coefficients. For each grid point, a **stencil** defines which neighboring points are coupled and with what coefficients.

For the 3D Laplacian with 7-point stencil at interior point $(i, j, k)$:

$$\begin{pmatrix}
a_{-z} & a_{-y} & a_{-x} & a_0 & a_{+x} & a_{+y} & a_{+z}
\end{pmatrix}
\begin{pmatrix}
u_{k-1,j,i} \\
u_{k,j-1,i} \\
u_{k,j,i-1} \\
u_{k,j,i} \\
u_{k,j,i+1} \\
u_{k,j+1,i} \\
u_{k+1,j,i}
\end{pmatrix}$$

**Stencil-based assembly** means we specify:
- **Row index**: $(k, j, i)$ – the current grid point
- **Column indices**: Relative offsets from the current point
- **Values**: Stencil coefficients $a_0, a_{\pm x}, a_{\pm y}, a_{\pm z}$

`MatSetValuesStencil()` handles the **translation from local stencil notation to global matrix indices**.

---

## C Function Signature

```c
PetscErrorCode MatSetValuesStencil(Mat mat,
                                   PetscInt m,
                                   const MatStencil *rows,
                                   PetscInt n,
                                   const MatStencil *cols,
                                   const PetscScalar *values,
                                   InsertMode addv)
```

### Parameters (C)

| Name | Type | In/Out | Description |
|------|------|--------|-------------|
| `mat` | `Mat` | Input/Output | The sparse matrix to be filled |
| `m` | `PetscInt` | Input | Number of row entries (typically 1 for stencil assembly) |
| `rows` | `MatStencil *` | Input | Array of row indices in stencil notation (i, j, k, field) |
| `n` | `PetscInt` | Input | Number of column entries (7 for star stencil) |
| `cols` | `MatStencil *` | Input | Array of column indices in stencil notation |
| `values` | `PetscScalar *` | Input | Array of matrix values (floating-point numbers) |
| `addv` | `InsertMode` | Input | `INSERT_VALUES` (overwrite) or `ADD_VALUES` (accumulate) |

### Return Value

`PetscErrorCode` – Returns `PETSC_SUCCESS` on success.

---

## Python Signature

```python
mat.setValuesStencil(rows: List[Tuple[int, ...]], 
                     cols: List[Tuple[int, ...]], 
                     values: Array | List[float],
                     mode: PETSc.InsertMode) -> None
```

### Parameters (Python)

| Name | Type | Description |
|------|------|-------------|
| `rows` | `List[Tuple]` | Row indices as tuples `(i, j, k)` or `(i, j, k, field)` |
| `cols` | `List[Tuple]` | Column indices as tuples `(i, j, k)` or `(i, j, k, field)` |
| `values` | Array-like | Matrix values (typically a list or NumPy array) |
| `mode` | `PETSc.InsertMode` | Either `INSERT_VALUES` or `ADD_VALUES` |

### Returns

`None` (modifies matrix in-place)

---

## petsc4py Implementation

From [Mat.pyx](https://gitlab.com/petsc/petsc4py/-/blob/main/src/PETSc/Mat.pyx):

```cython
def setValuesStencil(self, rows, cols, values, mode):
    """
    Set matrix values using stencil indexing.
    
    Convert Python stencil notation (tuples) to C MatStencil structures
    and call the underlying C function.
    """
    cdef PetscInt m = len(rows), n = len(cols)
    cdef MatStencil *rows_stencil = NULL
    cdef MatStencil *cols_stencil = NULL
    cdef PetscScalar *values_array = NULL
    
    # Allocate and populate stencil structures
    CHKERR(PetscMalloc1(m, &rows_stencil))
    CHKERR(PetscMalloc1(n, &cols_stencil))
    
    # Convert Python tuples to C structs
    for i in range(m):
        row = rows[i]
        rows_stencil[i].i = row[0]
        rows_stencil[i].j = row[1] if len(row) > 1 else 0
        rows_stencil[i].k = row[2] if len(row) > 2 else 0
        rows_stencil[i].field = row[3] if len(row) > 3 else 0
    
    for i in range(n):
        col = cols[i]
        cols_stencil[i].i = col[0]
        cols_stencil[i].j = col[1] if len(col) > 1 else 0
        cols_stencil[i].k = col[2] if len(col) > 2 else 0
        cols_stencil[i].field = col[3] if len(col) > 3 else 0
    
    # Convert values to C array
    values_array = asScalarArray(values)
    
    # Call C function
    CHKERR(MatSetValuesStencil(self.mat, m, rows_stencil, n, cols_stencil,
                               values_array, mode))
    
    # Cleanup
    PetscFree(rows_stencil)
    PetscFree(cols_stencil)
```

**Key Type Mappings**:
- `tuple (i, j, k)` (Python) → `MatStencil {i, j, k, field}` (C)
- `list` or `ndarray` (Python) → `PetscScalar[]` (C)
- `INSERT_VALUES` / `ADD_VALUES` (Python enums) → C `InsertMode` enum

---

## Detailed Description

### What setValuesStencil Does

Unlike `setValues()` which requires **global matrix row/column indices**, `setValuesStencil()`:

1. **Accepts stencil notation**: Grid coordinates `(i, j, k)` instead of global indices
2. **Translates to global indices** using the DM's knowledge of the grid layout
3. **Handles domain decomposition**: Manages inter-processor communication for off-process entries
4. **Performs matrix assembly**: Inserts or adds values depending on mode

### Why Use Stencil Notation?

| Aspect | setValues() | setValuesStencil() |
|--------|-------------|-------------------|
| Index format | Global row/col numbers | Grid coordinates (i,j,k) |
| Domain decomposition | Manual handling | Automatic |
| Code readability | Error-prone | Natural for PDEs |
| Parallel MPI | Must manage yourself | Built-in support |
| Boundary handling | Your responsibility | Supported (with DM) |

### MatStencil Structure (C)

```c
typedef struct {
  PetscInt i, j, k, c;  // i,j,k = spatial indices; c = component/field
} MatStencil;
```

In Python, this is represented as a **tuple**:
- 2D: `(i, j)` or `(i, j, field)`
- 3D: `(i, j, k)` or `(i, j, k, field)`
- If field is omitted, it defaults to 0

---

## Minimal Working Example

### Example 1: 7-Point Stencil for 3D Laplacian

```python
from petsc4py import PETSc

# Create matrix via DMDA
da = PETSc.DMDA().create(dim=3, sizes=(10, 10, 10))
da.setUp()

# Create matrix
A = da.createMatrix()

# Set values at one interior point (i, j, k) = (5, 5, 5)
row_idx = [(5, 5, 5)]
col_indices = [
    (4, 5, 5),  # Left (i-1)
    (6, 5, 5),  # Right (i+1)
    (5, 4, 5),  # Front (j-1)
    (5, 6, 5),  # Back (j+1)
    (5, 5, 4),  # Down (k-1)
    (5, 5, 6),  # Up (k+1)
    (5, 5, 5),  # Center
]

values = [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 6.0]

# Insert values
A.setValuesStencil(row_idx, col_indices, values, PETSc.InsertMode.INSERT_VALUES)

# Assemble
A.assemble()
print(f"Matrix size: {A.size}")
print(f"Non-zeros: {A.getNNZ()}")
```

### Example 2: Looping Over All Interior Points

```python
from petsc4py import PETSc

da = PETSc.DMDA().create(dim=3, sizes=(20, 20, 20))
da.setUp()

B = da.createMatrix()
mx, my, mz = da.sizes

# Grid spacing
hx = 1.0 / (mx - 1)
hy = 1.0 / (my - 1)
hz = 1.0 / (mz - 1)

# Coefficients for 7-point stencil
cx = 1.0 / (hx * hx)
cy = 1.0 / (hy * hy)
cz = 1.0 / (hz * hz)

# Get local portion
xs, xe = da.getRanges()[0]
ys, ye = da.getRanges()[1]
zs, ze = da.getRanges()[2]

# Assemble for each local point
for k in range(zs, ze):
    for j in range(ys, ye):
        for i in range(xs, xe):
            row = [(i, j, k)]
            
            if (i == 0 or j == 0 or k == 0 or
                i == mx-1 or j == my-1 or k == mz-1):
                # Boundary: identity
                cols = [(i, j, k)]
                vals = [1.0]
            else:
                # Interior: 7-point stencil
                cols = [
                    (i-1, j, k), (i+1, j, k),
                    (i, j-1, k), (i, j+1, k),
                    (i, j, k-1), (i, j, k+1),
                    (i, j, k),
                ]
                vals = [-cx, -cx, -cy, -cy, -cz, -cz, 2*(cx+cy+cz)]
            
            B.setValuesStencil(row, cols, vals, PETSc.InsertMode.INSERT_VALUES)

B.assemble()
print(f"Assembled matrix: {B.size[0]}×{B.size[1]}, {B.getNNZ()} non-zeros")
```

---

## Insert Modes

### INSERT_VALUES

Overwrites existing entries at the specified locations.

```python
# First call
A.setValuesStencil([(i,j,k)], [(i,j,k)], [5.0], PETSc.InsertMode.INSERT_VALUES)

# Second call (overwrites)
A.setValuesStencil([(i,j,k)], [(i,j,k)], [3.0], PETSc.InsertMode.INSERT_VALUES)
# Result: A[i,j,k] = 3.0 (not 8.0)
```

### ADD_VALUES

Accumulates values at the specified locations.

```python
# First call
A.setValuesStencil([(i,j,k)], [(i,j,k)], [5.0], PETSc.InsertMode.ADD_VALUES)

# Second call (accumulates)
A.setValuesStencil([(i,j,k)], [(i,j,k)], [3.0], PETSc.InsertMode.ADD_VALUES)
# Result: A[i,j,k] = 8.0
```

**Typical pattern**:
- Use `INSERT_VALUES` when building matrix from scratch
- Use `ADD_VALUES` when adding contributions from multiple elements/stencils

---

## Relationship to Assembly

### Before assemble() – Partial Assembly

```python
B.setValuesStencil(...)  # Caches values
print(B.getNNZ())        # May not reflect cached values
```

### After assemble() – Full Assembly

```python
B.setValuesStencil(...)
B.assemble()            # Finalizes and communicates
print(B.getNNZ())       # Now reflects true structure
```

**Important**: Always call `B.assemble()` before using the matrix in computations!

---

## Boundary Handling

### Automatic Boundary Detection

PETSc DMDA handles boundaries automatically if you set the DMDA boundary type:

```python
# Periodic boundary conditions
da = PETSc.DMDA().create(
    dim=3, 
    sizes=(20, 20, 20),
    boundary_x=PETSc.DMDA.BoundaryType.PERIODIC,
    boundary_y=PETSc.DMDA.BoundaryType.PERIODIC,
    boundary_z=PETSc.DMDA.BoundaryType.PERIODIC
)
```

Then, referencing `(i=0-1, j, k)` on a periodic domain automatically wraps to `(i=mx-1, j, k)`.

### Manual Boundary Handling

For Dirichlet boundaries, you usually just set the diagonal:

```python
if i == 0:  # Boundary
    row = [(i, j, k)]
    cols = [(i, j, k)]
    vals = [1.0]  # Identity (enforces u = b[i,j,k])
    B.setValuesStencil(row, cols, vals, PETSc.InsertMode.INSERT_VALUES)
```

---

## Common Pitfalls

### ❌ Forgetting to call assemble()

```python
B.setValuesStencil(...)
print(B.getNNZ())  # ❌ May return 0!
```

**Fix**:
```python
B.setValuesStencil(...)
B.assemble()       # ✅ Finalize
print(B.getNNZ())
```

### ❌ Mixing INSERT_VALUES and ADD_VALUES in same assemble cycle

```python
B.setValuesStencil(..., PETSc.InsertMode.INSERT_VALUES)
B.setValuesStencil(..., PETSc.InsertMode.ADD_VALUES)  # ❌ Mixed!
B.assemble()
```

**Fix**: Use one mode per full assembly:

```python
# Option 1: INSERT only
B.setValuesStencil(..., PETSc.InsertMode.INSERT_VALUES)
B.setValuesStencil(..., PETSc.InsertMode.INSERT_VALUES)

# Option 2: ADD only
B.setValuesStencil(..., PETSc.InsertMode.ADD_VALUES)
B.setValuesStencil(..., PETSc.InsertMode.ADD_VALUES)
```

### ❌ Out-of-bounds stencil indices

```python
mx, my, mz = da.sizes  # e.g., (10, 10, 10)

for i in range(mx):
    for j in range(my):
        for k in range(mz):
            # ❌ This can access (10, 10, 10) which is out of bounds!
            cols = [(i+1, j, k)]  # WRONG on boundary
```

**Fix**: Check boundaries or rely on DMDA boundary handling:

```python
if i < mx - 1:
    cols = [(i+1, j, k)]  # ✅ Safe
else:
    cols = [(i, j, k)]    # Boundary handling
```

---

## Performance Implications

- **Local operations**: Setting values is O(1) per stencil
- **Assembly**: `assemble()` is O(#local_entries + #MPI_communication)
- **Typical workflow**:
  - Loop over local grid: O(mx_local × my_local × mz_local)
  - Assemble once: O(#entries) + MPI communication
  - Total: O(local_grid_size + communication)

---

## Implementation Detail: Stencil Translation

Internally, PETSc translates stencil indices to global indices:

```c
// Pseudocode in MatSetValuesStencil()
for (int i = 0; i < n_cols; i++) {
    global_col = DMLocalToGlobalStencil(dm, cols[i]);
    // Set matrix entry using global_col
}
```

The `DMLocalToGlobalStencil()` function knows the DMDA's layout and handles:
- Regular grid points
- Periodic wrapping
- Boundary points
- Processor ownership

---

## Debugging

### View the Assembled Matrix

```python
A.view()  # Print matrix in MATLAB format
```

### Check Non-Zero Count

```python
nnz = A.getNNZ()
print(f"Total non-zeros: {nnz}")

# For structured grid, expect ~7×local_interior + local_boundary
```

### Print Specific Values

```python
# Get a submatrix view
A_view = A.getSubMatrix(rIS, cIS)
```

---

## References

1. **PETSc Manual - MatSetValuesStencil**: https://petsc.org/release/docs/manual/mat/
2. **PETSc Source** - `src/mat/interface/matrix.c` (search for `MatSetValuesStencil`)
3. **PETSc Header** - `include/petscmat.h` (MatStencil definition)
4. **DMDA Stencil Documentation**: https://petsc.org/release/docs/manual/structured/
5. **petsc4py Mat Documentation**: https://www.mcs.anl.gov/petsc/petsc4py-current/docs/usrman/matrices.html

---

## Summary

| Aspect | Details |
|--------|---------|
| **What** | Set sparse matrix values using grid stencil notation |
| **When** | During matrix assembly in `compute_matrix()` callback |
| **Why** | Natural indexing for PDE discretization, auto MPI handling |
| **Input Types** | rows/cols as list of tuples, values as list/array |
| **Modes** | INSERT_VALUES (overwrite) or ADD_VALUES (accumulate) |
| **Requires** | Prior DMDA setup and DM attachment to KSP |
| **Must Follow With** | `matrix.assemble()` before matrix use |
| **Complexity** | O(1) per stencil + O(total_entries) for assembly |
| **Typical Usage** | Inside nested loop over local grid points |
