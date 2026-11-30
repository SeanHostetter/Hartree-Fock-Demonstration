from pathlib import Path


DEFAULTS = {
    "basis": "6-31g",
    "unit": "Angstrom",
    "charge": 0,
    "spin": 0,
    "orbital": 0,
    "plot_density": False,
    "isovalue": 0.04,
    "grid_size": 60,
    "limit": 5.0,
    "max_iter": 50,
    "tol": 1e-8,
}


def _parse_value(key, raw):
    val = raw.strip()
    if key in ("charge", "spin", "orbital", "grid_size", "max_iter"):
        return int(val)
    if key in ("isovalue", "limit", "tol"):
        return float(val)
    if key == "plot_density":
        return val.lower() in ("true", "1", "yes")
    return val


def parse_input(filepath):
    cfg = dict(DEFAULTS)
    atoms = []
    in_geom = False

    lines = Path(filepath).read_text().splitlines()
    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue

        if line.lower() == "geom:":
            in_geom = True
            continue

        if in_geom:
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(f"{filepath}:{line_no}: expected 'Element X Y Z', got '{line}'")
            atoms.append(f"{parts[0]} {parts[1]} {parts[2]} {parts[3]}")
            continue

        if "=" not in line:
            raise ValueError(f"{filepath}:{line_no}: expected 'key = value', got '{line}'")

        key, raw_val = line.split("=", 1)
        key = key.strip().lower()
        if key not in DEFAULTS:
            raise ValueError(f"{filepath}:{line_no}: unknown option '{key}'")
        cfg[key] = _parse_value(key, raw_val)

    if not atoms:
        raise ValueError(f"{filepath}: no atoms found under 'geom:'")

    cfg["atom"] = "; ".join(atoms)
    return cfg
