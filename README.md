# Hartree-Fock Demonstration

A minimal Restricted Hartree-Fock (RHF) SCF solver in Python. It uses [PySCF](https://pyscf.org/) to evaluate molecular integrals (`S`, `T`, `V`, and two-electron repulsion integrals) and runs the Roothaan-Hall self-consistent field loop using symmetric orthogonalization ($S^{-1/2}$), with 3D orbital and electron density plotting via PyVista.

![H2O Orbital and Electron Density](assets/h2o_scf.png)

## Structure

- `main.py` — CLI entry point
- `scf.py` — integral setup and RHF SCF loop
- `parser.py` — `.inp` molecule/run configuration parser
- `plotting.py` — 3D PyVista isosurface rendering
- `inputs/` — test inputs (`h2o.inp`, `h2.inp`, `zn2.inp`, `zn2_compressed.inp`, `h21_cluster.inp`)

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Run with the default water input (`inputs/h2o.inp`) or pass a specific input file:

```bash
python main.py inputs/h2o.inp
python main.py inputs/h2.inp --no-plot
python main.py inputs/zn2.inp --save zn2.png
```

## Input Format

Input files use `key = value` options followed by a `geom:` block in Cartesian coordinates:

```text
basis = 6-31g
unit = Angstrom
charge = 0
spin = 0

orbital = 3
plot_density = true
isovalue = 0.04
grid_size = 60

geom:
O  0.00000  0.00000  0.00000
H  0.00000  0.75690  0.58580
H  0.00000 -0.75690  0.58580
```

See [docs/Hartree_Fock_Presentation.pdf](docs/Hartree_Fock_Presentation.pdf) for the more detailed derivation.
