import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree
from scipy.sparse import isspmatrix_csr

from tatva.tracer import State, Test, Trial, jacobian_pattern
from tatva.utils import virtual_work_to_residual

jax.config.update("jax_enable_x64", True)


def test_jacobian_pattern_orders_pytree_rows_and_inferred_columns():
    def residual(state: State[dict], *, pressure: Trial[jax.Array], indices, scale=2.0):
        u = state["u"].ravel()
        return {
            "balance": scale * u[indices] + pressure[0],
            "constraint": (jnp.sum(u) * pressure[1],),
        }

    state = {"u": jnp.arange(1.0, 5.0).reshape(2, 2), "unused": jnp.ones(1)}
    pressure = jnp.array([3.0, 4.0])
    indices = jnp.array([3, 0])
    flat, unravel = ravel_pytree((state, pressure))

    def flattened(values):
        x, p = unravel(values)
        return ravel_pytree(residual(x, pressure=p, indices=indices))[0]

    pattern = jacobian_pattern(
        residual, (state,), {"indices": indices, "pressure": pressure}
    )
    assert isspmatrix_csr(pattern)
    assert pattern.dtype == np.dtype(bool)
    assert pattern.shape == (3, 7)
    np.testing.assert_array_equal(pattern.toarray(), jax.jacfwd(flattened)(flat) != 0)


def test_jacobian_pattern_follows_custom_jvp_dependencies():
    @jax.custom_jvp
    def custom(values):
        return values[0] ** 2

    @custom.defjvp
    def custom_jvp(primals, tangents):
        (values,), (dots,) = primals, tangents
        return values[0] ** 2, dots[1]

    @jax.jit
    def residual(values):
        return jnp.stack((custom(values), jax.lax.stop_gradient(values[1])))

    values = jnp.ones(3)
    pattern = jacobian_pattern(residual, (values,), {})
    expected = jax.jacfwd(residual)(values) != 0
    np.testing.assert_array_equal(pattern.toarray(), expected)


def test_jacobian_pattern_preserves_empty_dimensions():
    assert jacobian_pattern(lambda x: x, (jnp.zeros(0),), {}).shape == (0, 0)
    assert jacobian_pattern(lambda x: (), (jnp.ones(2),), {}).shape == (0, 2)
    pattern = jacobian_pattern(lambda _: jnp.ones(2), ((),), {})
    assert pattern.shape == (2, 0)


def test_jacobian_pattern_selects_trial_columns():
    def residual(test: Test[jax.Array], trial: Trial[jax.Array]):
        return test + trial[::-1]

    values = jnp.ones(2)
    pattern = jacobian_pattern(residual, (values, values), {})
    np.testing.assert_array_equal(pattern.toarray(), [[False, True], [True, False]])


def test_jacobian_pattern_infers_trial_without_a_test_parameter():
    def residual(coefficient, trial: Trial[jax.Array]):
        return coefficient + trial

    pattern = jacobian_pattern(residual, (1.0, jnp.ones(2)), {})
    np.testing.assert_array_equal(pattern.toarray(), np.eye(2, dtype=bool))


def test_jacobian_pattern_infers_trial_from_virtual_work_residual():
    def work(test: Test[jax.Array], coefficient, trial: Trial[jax.Array]):
        return jnp.sum(test * (coefficient + trial[::-1]))

    residual = virtual_work_to_residual(work, test_size=2, jit=True)
    pattern = jacobian_pattern(residual, (1.0, jnp.ones(2)), {})
    np.testing.assert_array_equal(pattern.toarray(), [[False, True], [True, False]])


def test_jacobian_pattern_defaults_to_the_first_flattened_input():
    def residual(state, other):
        x, y = state
        return x + y + other

    values = jnp.ones(2)
    pattern = jacobian_pattern(residual, ((values, values),), {"other": values})
    np.testing.assert_array_equal(pattern.toarray(), np.eye(2, dtype=bool))


def test_jacobian_pattern_defaults_to_the_first_variadic_argument():
    def residual(*values):
        first, second = values
        return first + second

    values = jnp.ones(2)
    pattern = jacobian_pattern(residual, (values, values), {})
    np.testing.assert_array_equal(pattern.toarray(), np.eye(2, dtype=bool))


def test_jacobian_pattern_requires_inexact_leaves():
    with pytest.raises(TypeError, match="selected input leaves"):
        jacobian_pattern(lambda x: x.astype(float), (jnp.ones(2, dtype=int),), {})
    with pytest.raises(TypeError, match="output leaves"):
        jacobian_pattern(lambda x: x.astype(int), (jnp.ones(2),), {})
