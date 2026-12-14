"""Boundary face names shared by BEM scene configuration."""

FACES = ("-x", "+x", "-y", "+y", "-z", "+z")


def boundary_type(value):
    return value.get("type", "reflecting") if isinstance(value, dict) else value
