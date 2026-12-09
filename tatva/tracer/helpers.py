from jax.core import Atom


def _shape_of(var: Atom) -> tuple[int, ...]:
    return getattr(var.aval, "shape", ())
