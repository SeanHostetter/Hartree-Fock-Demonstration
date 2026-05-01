import scipy.linalg
import numpy as np
from pyscf import gto, tools
import pyvista as pv

#set whether to plot probability density or wave function
prob_density = True

# Zn2 pushed way too close together
#mol = gto.M(
#    atom='Zn 0 0 0; Zn 0 0 0.3', #3 Hydrogen atoms in isosceles
#    spin=0,
#    basis='6-31g',                         #Higher order basis set, can handle non-spherical orbitals
#    unit='Angstrom'
#)
orb_ind = 4

# Zn2 around its bulk BCC lattice parameter of 0.
#mol = gto.M(
#    atom='Zn 0 0 0; Zn 0 0 2.6', #3 Hydrogen atoms in isosceles
#    spin=0,
#    basis='6-31g',                         #Higher order basis set, can handle non-spherical orbitals
#    unit='Angstrom'
#)
#orb_ind = 4

# H2 equilibrium (0.74 Angstrom)
#mol = gto.M(
#    atom='H 0 0 0; H 0 0 0.74;', #3 Hydrogen atoms in isosceles
#    spin=0,
#    basis='6-31g',                         #Higher order basis set, can handle non-spherical orbitals
#    unit='Angstrom'
#)
orb_ind = 1

# Water molecule at equilibrium (0.89 Angstrom)
mol = gto.M(
    atom='O 0.00000  0.00000  0.00000; H 0.00000  0.75690  0.58580; H 0.00000 -0.75690  0.58580', #3 Hydrogen atoms in isosceles
    spin=0,
    basis='6-31g',                         #Simplest possible basis set, single basis function made up of 3 gaussians
    unit='Angstrom'
)
orb_ind = 3
#--------------------------------------------------------------------------------------------------------
## 1. Procedurally generate 21 coordinates within a tight sphere
#np.random.seed(42) # Set seed so the cluster is reproducible
#n_atoms = 21
#radius = 2.4 # Angstroms
#
## Math to uniformly distribute points inside a 3D sphere
#phi = np.random.uniform(0, 2 * np.pi, n_atoms)
#costheta = np.random.uniform(-1, 1, n_atoms)
#u = np.random.uniform(0, 1, n_atoms)
#
#theta = np.arccos(costheta)
#r = radius * np.cbrt(u)
#
#x = r * np.sin(theta) * np.cos(phi)
#y = r * np.sin(theta) * np.sin(phi)
#z = r * np.cos(theta)
#
## Build the PySCF coordinate string
#atom_coords = ""
#for i in range(n_atoms):
#    atom_coords += f"H {x[i]:.5f} {y[i]:.5f} {z[i]:.5f};\n"
#
## 2. Define the PySCF Molecule
#mol = gto.M(
#    atom=atom_coords,
#    spin=1,         # CRITICAL: 21 electrons is odd. spin = alpha - beta = 1
#    charge=0,
#    basis='6-31g(d)', # Using a polarized basis so it can attempt to form p and d orbitals
#    unit='Angstrom'
#)
#--------------------------------------------------------------------------------------------------------

#AI generated plotting function, kind of weird, no time to fix
def plot_orbital_3d(mol, C, orbital_index=0, grid_size=60, limit=5.0, isovalue=0.05, prob_density=False):
    print(f"Generating 3D grid for Orbital {orbital_index}...")

    # 1. Build the PyVista Data Structure FIRST
    grid = pv.ImageData()
    grid.dimensions = np.array([grid_size, grid_size, grid_size])
    grid.origin = (-limit, -limit, -limit)
    
    spacing = 2 * limit / (grid_size - 1)
    grid.spacing = (spacing, spacing, spacing)

    # 2. Extract the exact coordinates PyVista is using
    # This returns an (N_points, 3) array inherently sorted exactly how VTK wants it
    coords = grid.points

    if not prob_density:

        # 3. Evaluate the Wavefunction
        ao_values = mol.eval_gto('GTOval', coords)
        mo_values = ao_values @ C
        orbital_1d = mo_values[:, orbital_index]
        
        # 4. Assign the correctly sorted amplitude to the grid
        grid.point_data["Amplitude"] = orbital_1d
    else:
        # 3. Evaluate the Wavefunction
        ao_values = mol.eval_gto('GTOval', coords)
        mo_values = ao_values @ C
        
        # Initialize an array of zeros for the total density
        total_density = np.zeros(coords.shape[0])
        
        # Determine the number of occupied spatial orbitals
        # For H2O (10 electrons), n_occ will be 5.
        n_occ = mol.nelectron // 2
        
        # Sum the probability density of all occupied orbitals
        for i in range(n_occ):
            # Calculate probability density of orbital i: |psi|^2
            orbital_density = mo_values[:, i]**2
            
            # Add to total density, multiplied by 2 for the electron pair
            total_density += 2.0 * orbital_density
            
        # 4. Assign the total density to the grid
        grid.point_data["Amplitude"] = total_density

    # 5. Render the Scene
    plotter = pv.Plotter(title=f"Molecular Orbital {orbital_index}")

    try:
        iso_pos = grid.contour([isovalue])
        plotter.add_mesh(iso_pos, color='blue', opacity=0.6, 
                         smooth_shading=True, label='Positive Phase (+)')
    except ValueError:
        pass 

    try:
        iso_neg = grid.contour([-isovalue])
        plotter.add_mesh(iso_neg, color='red', opacity=0.6, 
                         smooth_shading=True, label='Negative Phase (-)')
    except ValueError:
        pass

    # Add atomic nuclei (PySCF internal coords are in Bohr, just like our grid limits)
    for i in range(mol.natm):
        coord = mol.atom_coord(i) 
        sphere = pv.Sphere(radius=0.2, center=coord)
        plotter.add_mesh(sphere, color='black')

    plotter.add_axes()
    plotter.add_legend()
    plotter.show()


def run_scf(H_core, S, eri, n_electrons, max_iter=50, tol=1e-8):
    n_basis = H_core.shape[0]
    n_occupied = n_electrons // 2

    #Orthogonalization Matrix: X = S^(-1/2)
    s_val, s_vec = np.linalg.eigh(S)
    X = s_vec @ np.diag(s_val**-0.5) @ s_vec.T

    # Initial Guess Density Matrix (zeros)
    D = np.zeros((n_basis, n_basis))

    e_elec = 0
    for i in range(max_iter):
        # 2. Build the Fock Matrix (F)
        J = np.einsum('ls,uvls->uv', D, eri)
        K = np.einsum('ls,uslv->uv', D, eri)
        F = H_core + 2*J - K

        #Transform to Orthogonal Basis: F' = X.T @ F @ X
        F_prime = X.T @ F @ X

        #Diagonalize: F'C' = eC'
        epsilon, C_prime = np.linalg.eigh(F_prime)

        #Transform Coefficients Back: C = X @ C_prime
        C = X @ C_prime

        #Update Density Matrix
        D_new = C[:, :n_occupied] @ C[:, :n_occupied].T

        #Calculate Electronic Energy
        e_elec = np.sum(D_new * (H_core + F))

        # Check Convergence
        diff = np.linalg.norm(D_new - D)
        if diff < tol:
            print(f"Converged in {i} iterations.")
            break
        D = D_new

    return e_elec, C, D

def main():
    # --- 1. PRE-PROCESSING (PySCF as Integral Engine) ---
    
    # Compute Core, Overlap, and 2-electron integrals
    #overlap matrix, represents measure of non-orthogonality between atomic basis functions
    #$S_{\mu\nu} = \int \phi_\mu \phi_\nu d\mathbf{r}$.
    S = mol.intor('int1e_ovlp')
    print(f"S Matrix: \n{S}")
    #Single electron kinetic energy Matrix
    T = mol.intor('int1e_kin')
    print(f"T Matrix: \n{T}")
    #Single electron coulomb repulsion potential matrix
    V = mol.intor('int1e_nuc')
    print(f"V Matrix: \n{V}")
    #Total core hamiltonian (Finally something familiar again!)
    #$$(H_{core})_{\mu\nu} = \int \phi_\mu^*(\mathbf{r}) \left( -\frac{1}{2} \left( \frac{\partial^2}{\partial x^2} + \frac{\partial^2}{\partial y^2} + \frac{\partial^2}{\partial z^2} \right) \right) \phi_\nu(\mathbf{r}) \, d\mathbf{r} - \sum_{A=1}^{M} \int \phi_\mu^*(\mathbf{r}) \left( \frac{Z_A}{\sqrt{(x-X_A)^2 + (y-Y_A)^2 + (z-Z_A)^2}} \right) \phi_\nu(\mathbf{r}) \, d\mathbf{r}$$
    H_core = T + V

    # ERI(electron repulsion integral): (uv|ls)
    eri = mol.intor('int2e')

    # Constant Nuclear-Nuclear Repulsion
    e_nuc = mol.energy_nuc()

    print(f"Nuclear Repulsion Energy: {e_nuc:.8f} Ha")

    #SCF Loop
    e_elec, C, D = run_scf(H_core, S, eri, mol.nelectron)

    plot_orbital_3d(mol, C, orbital_index=orb_ind, grid_size=60, isovalue=0.04, prob_density=prob_density)

    #(Total Energy) ---
    e_total = e_elec + e_nuc

    print("----------------------------------------------------------")
    print(f"Electronic Energy: {e_elec} Ha")
    print(f"Total HF Energy:   {e_total} Ha")
    print("----------------------------------------------------------")

if __name__ == "__main__":
    main()
