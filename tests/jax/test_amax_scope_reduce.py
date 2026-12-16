# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""Tests that per-tensor amax is reduced over every mesh axis that shards the tensor."""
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


@pytest.mark.parametrize("scope", [AmaxScope.TPSP, AmaxScope.FSDP])
def test_amax_reduced_over_expert_axis(scope):
    """Shards on an axis that is neither tpsp nor fsdp must still share one amax."""
    devices = np.array(jax.devices()[:8])
    mesh = Mesh(devices, ("expert",))
    # Rank i holds amax (i + 1); the global amax is 8.
    local = jnp.arange(1, 9, dtype=jnp.float32).reshape(8, 1)

    def body(a):
        return scope.all_reduce_amax_along_TPSP_and_FSDP(
            a, P("expert", None, None), False, mesh
        )

    with global_shard_guard(MeshResource(tpsp_resource=None, fsdp_resource=None)):
        out = shard_map(body, mesh=mesh, in_specs=P("expert", None), out_specs=P("expert", None))(
            local
        )
    np.testing.assert_array_equal(np.asarray(out), np.full((8, 1), 8.0, np.float32))


def test_local_scope_unchanged():
    devices = np.array(jax.devices()[:8])
    mesh = Mesh(devices, ("expert",))
    local = jnp.arange(1, 9, dtype=jnp.float32).reshape(8, 1)

    def body(a):
        return AmaxScope.LOCAL.all_reduce_amax_along_TPSP_and_FSDP(
            a, P("expert", None, None), False, mesh
        )

    with global_shard_guard(MeshResource()):
        out = shard_map(body, mesh=mesh, in_specs=P("expert", None), out_specs=P("expert", None))(
            local
        )
    np.testing.assert_array_equal(np.asarray(out), np.asarray(local))
