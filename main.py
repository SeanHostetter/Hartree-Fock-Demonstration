import argparse
from pathlib import Path

from pyscf import gto

from parser import parse_input
from plotting import plot_orbital_3d
from scf import compute_integrals, run_scf


def main():
    default_input = Path(__file__).resolve().parent / "inputs" / "h2o.inp"

    ap = argparse.ArgumentParser(description="Restricted Hartree-Fock SCF solver")
    ap.add_argument("input_file", nargs="?", default=str(default_input), help="Path to .inp file")
    ap.add_argument("--no-plot", action="store_true", help="Skip 3D visualization")
    ap.add_argument("--save", default=None, help="Save screenshot to path instead of opening window")
    ap.add_argument("--print-integrals", action="store_true", help="Print S and H_core matrices")
    args = ap.parse_args()

    cfg = parse_input(args.input_file)

    mol = gto.M(
        atom=cfg["atom"],
        charge=cfg["charge"],
        spin=cfg["spin"],
        basis=cfg["basis"],
        unit=cfg["unit"],
    )

    H_core, S, eri, e_nuc = compute_integrals(mol)
    if args.print_integrals:
        print(f"S Matrix:\n{S}")
        print(f"H_core Matrix:\n{H_core}")

    print(f"Nuclear Repulsion Energy: {e_nuc:.8f} Ha")

    e_elec, C, _ = run_scf(
        H_core, S, eri, mol.nelectron, max_iter=cfg["max_iter"], tol=cfg["tol"]
    )
    e_total = e_elec + e_nuc

    print("----------------------------------------------------------")
    print(f"Electronic Energy: {e_elec:.8f} Ha")
    print(f"Total HF Energy:   {e_total:.8f} Ha")
    print("----------------------------------------------------------")

    if not args.no_plot:
        plot_orbital_3d(
            mol,
            C,
            orbital_index=cfg["orbital"],
            grid_size=cfg["grid_size"],
            limit=cfg["limit"],
            isovalue=cfg["isovalue"],
            prob_density=cfg["plot_density"],
            save_path=args.save,
        )


if __name__ == "__main__":
    main()
