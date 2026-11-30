import numpy as np
import pyvista as pv


def plot_orbital_3d(
    mol,
    C,
    orbital_index=0,
    grid_size=60,
    limit=5.0,
    isovalue=0.05,
    prob_density=False,
    save_path=None,
):
    if prob_density:
        print("Generating 3D grid for total electron density...")
        title = "Total Electron Density"
    else:
        print(f"Generating 3D grid for Orbital {orbital_index}...")
        title = f"Molecular Orbital {orbital_index}"

    grid = pv.ImageData()
    grid.dimensions = np.array([grid_size, grid_size, grid_size])
    grid.origin = (-limit, -limit, -limit)

    spacing = 2 * limit / (grid_size - 1)
    grid.spacing = (spacing, spacing, spacing)
    coords = grid.points

    ao_values = mol.eval_gto("GTOval", coords)
    mo_values = ao_values @ C

    if not prob_density:
        grid.point_data["Amplitude"] = mo_values[:, orbital_index]
    else:
        n_occ = mol.nelectron // 2
        total_density = 2.0 * np.sum(mo_values[:, :n_occ] ** 2, axis=1)
        grid.point_data["Amplitude"] = total_density

    plotter = pv.Plotter(title=title, off_screen=bool(save_path))

    if prob_density:
        try:
            iso = grid.contour([isovalue])
            plotter.add_mesh(
                iso, color="dodgerblue", opacity=0.6, smooth_shading=True, label="Electron Density"
            )
        except ValueError:
            pass
    else:
        try:
            iso_pos = grid.contour([isovalue])
            plotter.add_mesh(
                iso_pos, color="blue", opacity=0.6, smooth_shading=True, label="Positive Phase (+)"
            )
        except ValueError:
            pass

        try:
            iso_neg = grid.contour([-isovalue])
            plotter.add_mesh(
                iso_neg, color="red", opacity=0.6, smooth_shading=True, label="Negative Phase (-)"
            )
        except ValueError:
            pass

    for i in range(mol.natm):
        sphere = pv.Sphere(radius=0.2, center=mol.atom_coord(i))
        plotter.add_mesh(sphere, color="black")

    plotter.add_axes()
    plotter.add_legend()

    if save_path:
        plotter.screenshot(save_path)
        print(f"Saved plot to {save_path}")
    else:
        plotter.show()
