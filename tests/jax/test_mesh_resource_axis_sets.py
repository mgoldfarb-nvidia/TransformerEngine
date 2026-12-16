# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Tests for MeshResource roles that name a set of mesh axes."""

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.experimental.shard_map import shard_map
from jax.sharding import Mesh, PartitionSpec as P

from transformer_engine.jax.sharding import (
    MeshResource,
    get_mesh_axis_size,
    global_shard_guard,
    lax_paral_op,
    resource_axes,
    resource_names,
)


@pytest.fixture(name="mesh")
def fixture_mesh():
    devices = np.array(jax.devices()[:8]).reshape(2, 4)
    return Mesh(devices, ("fsdp", "expert"))


def test_normalization():
    assert MeshResource().fsdp_resource is None
    assert MeshResource(fsdp_resource="fsdp").fsdp_resource == "fsdp"
    assert MeshResource(fsdp_resource=frozenset()).fsdp_resource is None
    assert MeshResource(fsdp_resource={"fsdp"}).fsdp_resource == "fsdp"
    assert MeshResource(fsdp_resource=["fsdp", "expert"]).fsdp_resource == frozenset(
        {"fsdp", "expert"}
    )
    assert MeshResource(dp_resource=("a", "b")).dp_resource == frozenset({"a", "b"})


@pytest.mark.parametrize(
    "field", ["tp_resource", "tpsp_resource", "pp_resource", "cp_resource", "ep_resource"]
)
def test_single_axis_roles_reject_sets(field):
    with pytest.raises(TypeError):
        MeshResource(**{field: frozenset({"a", "b"})})


def test_non_str_names_rejected():
    with pytest.raises(TypeError):
        MeshResource(fsdp_resource=frozenset({1, 2}))


def test_resource_helpers(mesh):
    assert resource_names(None) == frozenset()
    assert resource_names("fsdp") == frozenset({"fsdp"})
    # Ordered like the mesh, regardless of the set's iteration order.
    assert resource_axes(frozenset({"expert", "fsdp"}), mesh) == ("fsdp", "expert")
    with pytest.raises(AssertionError):
        resource_axes(frozenset({"fsdp", "nope"}), mesh)


def test_axis_size_is_product(mesh):
    assert get_mesh_axis_size(None, mesh) == 1
    assert get_mesh_axis_size("expert", mesh) == 4
    assert get_mesh_axis_size(frozenset({"fsdp", "expert"}), mesh) == 8


def test_lax_paral_op_reduces_over_all_names(mesh):
    local = jnp.arange(1, 9, dtype=jnp.float32).reshape(2, 4)

    def body(a):
        return lax_paral_op(a, jax.lax.pmax, frozenset({"fsdp", "expert"}), mesh)

    out = shard_map(body, mesh=mesh, in_specs=P("fsdp", "expert"), out_specs=P("fsdp", "expert"))(
        local
    )
    np.testing.assert_array_equal(np.asarray(out), np.full((2, 4), 8.0, np.float32))


def test_global_shard_guard_accepts_sets(mesh):
    with global_shard_guard(MeshResource(fsdp_resource=frozenset({"fsdp", "expert"}))):
        from transformer_engine.jax.sharding import global_mesh_resource

        assert global_mesh_resource().fsdp_resource == frozenset({"fsdp", "expert"})
