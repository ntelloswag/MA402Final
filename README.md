# MA402Final
3D Laplacian Solver using Multigrid Methods.
Solves the boundary value problem:
    -∇²u = 1  on (0,1)³ with u = 1 on boundary
Uses finite differences with 7-point stencil and PETSc's KSP solver
This code was translated using claude, as I had tried to use gemini but it required more correcting than I was wanting to do. Claude was able to get most of the way there, and I only had to round out some edges regarding importing all the libraries for this code. The problem I chose was solving a 3D laplacian, with the method mentioned above. I chose a 3D problem because it was far more different the example given and provided me a pretty decent challenge. Overall though, I hated using the AI to translate, I spent so much time trying to get gemini to work only for it to never give a translation worth correcting.
