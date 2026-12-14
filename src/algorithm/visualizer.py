"""Display a spatial field sampled by the BEM command-line solver."""

import argparse
import json

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", help="BEM result .npz generated with --field")
    parser.add_argument("--percentile", type=float, default=95.0)
    parser.add_argument("--use-sq", action="store_true", help="Display squared amplitude")
    parser.add_argument("--hide-source-layers", type=int, default=1)
    parser.add_argument("--list-fields", action="store_true", help="List sampled spatial fields")
    args = parser.parse_args()
    if not 0 < args.percentile < 100 or args.hide_source_layers < 0:
        parser.error("Percentile must be between 0 and 100; hidden layers must be nonnegative")
    with np.load(args.result, allow_pickle=False) as data:
        if args.list_fields:
            print(", ".join(key for key in ("amplitude", "amp_sq", "u_complex") if key in data)
                  or "No sampled field; run src/main.py with --field")
            return
        if "amplitude" not in data:
            parser.error("Result has no sampled field; run src/main.py with --field")
        field = np.array(data["amplitude"], dtype=float)
        if field.ndim != 3 or args.hide_source_layers >= field.shape[2]:
            parser.error("Expected a 3D field with some visible z layers")
        if args.use_sq:
            field **= 2
        field[:, :, :args.hide_source_layers] = 0
        dx = float(data["dx"])
        origin = np.asarray(data.get("domain_origin_m", [0.0, 0.0, 0.0]), dtype=float)
        positions = np.array(data.get("source_positions", np.empty((0, 3))))
        targets = np.atleast_2d(data["target_points"])
        radius = float(data.get("transducer_radius", 0.0045))
        sdf = np.array(data["sdf"]) if "sdf" in data else None
        metadata = json.loads(str(data["run_metadata"])) if "run_metadata" in data else {}
    import pyvista as pv

    grid = pv.ImageData(dimensions=field.shape, spacing=(dx,) * 3, origin=origin)
    label = "Squared amplitude (1/m²)" if args.use_sq else "Amplitude (1/m)"
    grid[label] = field.ravel(order="F")
    finite = field[np.isfinite(field) & (field > 0)]
    if not finite.size:
        parser.error("No finite nonzero field to display")
    threshold = float(np.percentile(finite, args.percentile))
    plotter = pv.Plotter()
    plotter.add_mesh(grid.outline(), color="gray")
    contour = grid.contour([threshold], scalars=label)
    if contour.n_points:
        plotter.add_mesh(contour, scalars=label, cmap="plasma", opacity=0.75)
    if sdf is not None:
        grid["sdf"] = sdf.ravel(order="F")
        surface = grid.contour([0], scalars="sdf")
        if surface.n_points:
            plotter.add_mesh(surface, color="silver", opacity=0.5)
    for center in positions:
        plotter.add_mesh(pv.Cylinder(center=center, direction=(0, 0, 1),
                                    radius=radius, height=dx * 0.4), color="gold")
    for target in targets:
        plotter.add_mesh(pv.Sphere(radius=dx, center=target), color="red")
    plotter.add_text(metadata.get("propagation_model", "BEM"), font_size=12)
    plotter.show_axes()
    plotter.show()


if __name__ == "__main__":
    main()
