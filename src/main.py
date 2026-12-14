"""Compute BEM target responses and export continuous array phases."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from algorithm.config import SimulationConfig


def execute(cfg, *, full_field=False, output_file=None):
    from algorithm.bem.scene_solver import BemSceneSolver

    if cfg.solver.get("backend") != "bem":
        raise ValueError("The final solver requires solver.backend: bem")
    if cfg.mode not in {"phase_optimization", "same_phase"}:
        raise ValueError("Supported modes: phase_optimization and same_phase")
    points = np.asarray(cfg.targets, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("At least one finite target point is required")
    path = Path(output_file or cfg.io.output_file)
    if path.suffix != ".npz":
        raise ValueError("Output file must end in .npz")
    started = time.perf_counter()
    solver = BemSceneSolver(cfg)
    try:
        response = solver.target_response(points)
        combined = response.sum(axis=0)
        if not np.isfinite(response).all() or not np.any(np.abs(combined)):
            raise ValueError("Target responses must be finite and nonzero")
        phases = (np.full(solver.transducers.num_transducers, cfg.same_phase_rad)
                  if cfg.mode == "same_phase" else -np.angle(combined))
        phases = np.mod(phases, 2 * np.pi)
        field = response @ np.exp(1j * phases)
        solve_seconds = time.perf_counter() - started
        metadata = {
            "propagation_model": solver.MODEL_VERSION,
            "algorithm": "same_phase" if cfg.mode == "same_phase" else "response_alignment",
            "phase_unit": "rad",
            "phase_convention": "solver_source_boundary",
            "source_model": "sinc_neumann",
            "source_aperture_m": cfg.specs.diameter,
            "source_positions_m": solver.transducers.centers.tolist(),
            "field_unit": solver.field_unit,
            "solve_seconds": solve_seconds,
            "target_objective": "absolute coherent sum of target pressures",
        }
        output = {
            "phases": phases, "best_phases": phases,
            "target_points": points, "target_response": response, "target_field": field,
            "source_positions": solver.transducers.centers,
            "transducer_radius": cfg.specs.diameter / 2,
            "dx": cfg.domain.dx, "domain_origin_m": cfg.domain.origin_m,
            "frequency": cfg.frequency, "c0": cfg.physics.sound_speed,
            "boundary_conditions": json.dumps(cfg.boundary_conditions),
            "run_metadata": json.dumps(metadata),
        }
        if full_field:
            solver.set_phases(phases)
            sampled = solver.solve()
            output.update(u_complex=sampled, amplitude=np.abs(sampled), amp_sq=np.abs(sampled)**2)
            if solver.obstacle_sdf is not None:
                output["sdf"] = solver.obstacle_sdf
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **output)
        phase_path = path.with_name(f"{path.stem}_best_phases_rad.npy")
        np.save(phase_path, phases)
        manifest = {
            "schema_version": 1, "result_file": path.name,
            "recommended_phase_file": phase_path.name,
            "recommended_phase_kind": "response_alignment" if cfg.mode != "same_phase" else "same_phase",
            "num_transducers": len(phases), "array_shape": [cfg.specs.array_n] * 2,
            "frequency_hz": cfg.frequency, "propagation_backend": "bem",
            "source_geometry": cfg.specs.geometry, "target_points_m": points.tolist(),
            "channel_order": ("sonicsurface_logical" if cfg.specs.geometry == "sonicsurface_reference"
                              else "ideal_x_major_y_minor"),
            "hardware_ready": False,
            "hardware_note": "Apply device mapping, calibration and quantization before transmission.",
            **metadata,
        }
        path.with_name(f"{path.stem}_phase_export.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        print(f"[BEM] {len(phases)} phases; {len(points)} targets; solve {solve_seconds:.3f} s")
        print(f"[BEM] target amplitudes (1/m): {np.abs(field).tolist()}")
        print(f"[BEM] saved {path}; phases {phase_path}")
        return output, manifest
    finally:
        solver.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).parent / "examples/bem_free_16x16.yaml")
    parser.add_argument("--output", type=Path, help="Override the .npz output path")
    parser.add_argument("--field", action="store_true", help="Also sample the full spatial field")
    args = parser.parse_args()
    execute(SimulationConfig.from_yaml(args.config), full_field=args.field, output_file=args.output)


if __name__ == "__main__":
    main()
