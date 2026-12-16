# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Tests that per-tensor amax is reduced over the declared FSDP axes that shard the tensor."""
import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.shard_map import shard_map
from jax.sharding import Mesh, PartitionSpec as P

from transformer_engine.jax.cpp_extensions.amax import AmaxScope
from transformer_engine.jax.sharding import MeshResource, global_shard_guard

BOTH = frozenset({"fsdp", "expert"})


@pytest.fixture(name="mesh")
def fixture_mesh():
    return Mesh(np.array(jax.devices()[:8]).reshape(2, 4), ("fsdp", "expert"))


def _run(scope, mesh, resource, spec):
    # Rank (i, j) holds amax 4 * i + j + 1, so the global amax is 8.
    local = jnp.arange(1, 9, dtype=jnp.float32).reshape(2, 4)

    def body(a):
        return scope.all_reduce_amax_along_TPSP_and_FSDP(a, spec, False, mesh)

    with global_shard_guard(resource):
        return np.asarray(
            shard_map(body, mesh=mesh, in_specs=P("fsdp", "expert"), out_specs=P("fsdp", "expert"))(
                local
            )
        )


LOCAL_VALUES = np.arange(1, 9, dtype=np.float32).reshape(2, 4)


@pytest.mark.parametrize("scope", [AmaxScope.TPSP, AmaxScope.FSDP])
def test_reduces_over_all_declared_axes_that_shard_the_tensor(scope, mesh):
    out = _run(scope, mesh, MeshResource(fsdp_resource=BOTH), P(("fsdp", "expert"), None, None))
    np.testing.assert_array_equal(out, np.full((2, 4), 8.0, np.float32))


@pytest.mark.parametrize("scope", [AmaxScope.TPSP, AmaxScope.FSDP])
def test_uses_only_the_subset_the_tensor_is_sharded_on(scope, mesh):
    # Declared {fsdp, expert}, but the tensor is sharded on "expert" only: reduce over "expert".
    out = _run(scope, mesh, MeshResource(fsdp_resource=BOTH), P("expert", None, None))
    np.testing.assert_array_equal(out, np.tile(np.array([[4], [8]], np.float32), (1, 4)))
    # Sharded on "fsdp" only: reduce over "fsdp".
    out = _run(scope, mesh, MeshResource(fsdp_resource=BOTH), P("fsdp", None, None))
    np.testing.assert_array_equal(out, np.tile(np.array([[5, 6, 7, 8]], np.float32), (2, 1)))


def test_tensor_not_sharded_on_declared_axes_is_untouched(mesh):
    out = _run(AmaxScope.FSDP, mesh, MeshResource(fsdp_resource=BOTH), P(None, None, None))
    np.testing.assert_array_equal(out, LOCAL_VALUES)


def test_undeclared_axis_not_reduced(mesh):
    # Only "fsdp" is declared: "expert" is not reduced even though the tensor is sharded on it.
    out = _run(
        AmaxScope.TPSP,
        mesh,
        MeshResource(fsdp_resource="fsdp"),
        P(("fsdp", "expert"), None, None),
    )
    np.testing.assert_array_equal(out, np.tile(np.array([[5, 6, 7, 8]], np.float32), (2, 1)))


def test_local_scope_unchanged(mesh):
    out = _run(
        AmaxScope.LOCAL, mesh, MeshResource(fsdp_resource=BOTH), P(("fsdp", "expert"), None, None)
    )
    np.testing.assert_array_equal(out, LOCAL_VALUES)


# Context parallelism: frameworks may also shard dense weights over the CP axis (like FSDP).
# Declaring it in fsdp_resource lets the amax be reduced over it; cp_resource stays for attention.
@pytest.fixture(name="mesh3")
def fixture_mesh3():
    return Mesh(np.array(jax.devices()[:8]).reshape(2, 2, 2), ("fsdp", "expert", "context"))


def _run3(scope, mesh, resource, spec):
    local = jnp.arange(1, 9, dtype=jnp.float32).reshape(2, 2, 2)  # rank (i, j, k): 4i + 2j + k + 1

    def body(a):
        return scope.all_reduce_amax_along_TPSP_and_FSDP(a, spec, False, mesh)

    axes = P("fsdp", "expert", "context")
    with global_shard_guard(resource):
        out = shard_map(body, mesh=mesh, in_specs=axes, out_specs=axes)(local)
    return np.asarray(local), np.asarray(out)


@pytest.mark.parametrize("scope", [AmaxScope.TPSP, AmaxScope.FSDP])
def test_context_axis_declared_as_fsdp(scope, mesh3):
    resource = MeshResource(
        fsdp_resource=frozenset({"fsdp", "expert", "context"}), cp_resource="context"
    )
    local, out = _run3(scope, mesh3, resource, P(("fsdp", "expert", "context"), None))
    np.testing.assert_array_equal(out, np.full((2, 2, 2), 8.0, np.float32))
    # A tensor sharded on the CP axis only is reduced over it only.
    local, out = _run3(scope, mesh3, resource, P("context", None))
    np.testing.assert_array_equal(out, np.broadcast_to(local.max(axis=2, keepdims=True), (2, 2, 2)))


def test_context_axis_not_declared_is_not_reduced(mesh3):
    # cp_resource alone does not make "context" an FSDP axis: only "fsdp" is reduced.
    resource = MeshResource(fsdp_resource=frozenset({"fsdp", "expert"}), cp_resource="context")
    local, out = _run3(AmaxScope.FSDP, mesh3, resource, P(("fsdp", "context"), None))
    np.testing.assert_array_equal(out, np.broadcast_to(local.max(axis=0, keepdims=True), (2, 2, 2)))
