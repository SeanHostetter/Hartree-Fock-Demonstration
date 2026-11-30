import numpy as np


def compute_integrals(mol):
    # Overlap, kinetic, and nuclear attraction 1e integrals
    S = mol.intor("int1e_ovlp")
    T = mol.intor("int1e_kin")
    V = mol.intor("int1e_nuc")
    H_core = T + V

    # Two-electron repulsion integrals: (uv|ls)
    eri = mol.intor("int2e")
    e_nuc = mol.energy_nuc()

    return H_core, S, eri, e_nuc


def run_scf(H_core, S, eri, n_electrons, max_iter=50, tol=1e-8):
    n_basis = H_core.shape[0]
    n_occupied = n_electrons // 2

    # Symmetric orthogonalization matrix: X = S^(-1/2)
    s_val, s_vec = np.linalg.eigh(S)
    X = s_vec @ np.diag(s_val**-0.5) @ s_vec.T

    D = np.zeros((n_basis, n_basis))
    e_elec = 0.0
    C = np.zeros((n_basis, n_basis))

    for i in range(max_iter):
        J = np.einsum("ls,uvls->uv", D, eri)
        K = np.einsum("ls,uslv->uv", D, eri)
        F = H_core + 2 * J - K

        # Transform to orthogonal basis, diagonalize, transform back
        F_prime = X.T @ F @ X
        _, C_prime = np.linalg.eigh(F_prime)
        C = X @ C_prime

        D_new = C[:, :n_occupied] @ C[:, :n_occupied].T
        e_elec = np.sum(D_new * (H_core + F))

        if np.linalg.norm(D_new - D) < tol:
            print(f"Converged in {i} iterations.")
            return e_elec, C, D_new

        D = D_new

    print(f"Warning: SCF did not converge after {max_iter} iterations.")
    return e_elec, C, D
