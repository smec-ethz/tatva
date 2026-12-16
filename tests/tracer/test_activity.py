from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from tatva.tracer import jacobian_pattern, tangent_pattern
from tatva.tracer.api import analyze, analyze_captured
from tatva.tracer.capture import make_captured_jaxpr
from tatva.tracer.core.registry import SEMANTICS
from tatva.tracer.diagnostics import contribution_blocks, incidence
from tatva.tracer.program.forms import FormSpec

jax.config.update("jax_enable_x64", True)


def test_prune_coefficient_inside_active_call(monkeypatch):
    @jax.jit
    def residual(u, weights, indices):
        return u[indices] * jnp.exp(weights)

    def energy(u, weights, indices):
        r = residual(u, weights, indices)
        return jnp.sum(r * r)

    args = (jnp.arange(5.0), jnp.arange(3.0), jnp.array([2, 0, 4]))
    expected = np.eye(5)[[2, 0, 4]]
    semantics = SEMANTICS.get_ordinary(jax.lax.exp_p)

    def forbidden(ctx):
        raise AssertionError("traced an inactive coefficient")

    monkeypatch.setitem(
        SEMANTICS._rules,
        jax.lax.exp_p,
        replace(
            semantics,
            tagged_demand=forbidden,
            derivatives=replace(semantics.derivatives, prepare=forbidden),
        ),
    )
    traced = analyze(energy, *args)
    blocks = contribution_blocks(traced, blocks_per_root=3)
    np.testing.assert_array_equal(incidence(traced, blocks).csr.toarray(), expected)
    np.testing.assert_array_equal(
        jacobian_pattern(residual, args, {}).toarray(), expected
    )
    np.testing.assert_array_equal(
        tangent_pattern(energy, args, {}).toarray(), expected.T @ expected
    )
    total = 0.0
    for local in traced.distribute(parts=2).all_ranks():
        values, kwargs = local.example_inputs()
        total += local(*values, **kwargs)
    np.testing.assert_allclose(total, energy(*args))


def test_coordinate_after_inactive_routing_inputs():
    def energy(indices, u):
        x = u[indices + 1]
        return jnp.sum(x * x)

    args = (jnp.array([1, 0, 2]), jnp.arange(5.0))
    form = FormSpec.energy(input_index=1)
    traced = analyze_captured(make_captured_jaxpr(energy, *args), form=form)
    blocks = contribution_blocks(traced, blocks_per_root=3)
    expected = np.eye(5)[[2, 1, 3]]
    np.testing.assert_array_equal(incidence(traced, blocks).csr.toarray(), expected)
    np.testing.assert_array_equal(
        tangent_pattern(energy, args, {}, form=form).toarray(), expected.T @ expected
    )
