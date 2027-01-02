"""The gated delta net mixer kind, from the reference's own field names."""

from __future__ import annotations

import dataclasses
import functools

import jax.numpy as jnp

from dew.nn.mixer_base import MixerBase, MixerContext
from dew.nn.residuals import DELTA_RULE_RESIDUALS, Residual


@dataclasses.dataclass(frozen=True)
class GatedDeltaNetMixer(MixerBase):
    """The Qwen3.5 family's linear-attention layer, by the config's field names.

    One key head serves `num_v // num_k` value heads (`repeat_interleave`).
    `output_gate_type` is the gated norm's activation: silu in qwen3_5
    (modeling_qwen3_5.py:173), `output_gate_type or hidden_act` in qwen4_exp
    (modeling_qwen4_exp.py:438). `fused_in_proj` is Qwen3-Next's two fused
    input leaves (modeling_qwen3_next.py:540-586). `num_householder` above one
    is fla's gated DeltaProduct (fla/layers/gated_deltaproduct.py), each
    token's that many updates (`GatedDeltaNet.householders`). The chunk size,
    64, belongs to the implementation. The context's attention geometry is not read: the
    layer has no keys to cache, no rope and no window.
    """

    residuals = (
        *DELTA_RULE_RESIDUALS, Residual.DELTA_IN_PROJ, Residual.DELTA_OUT_PROJ, Residual.MIXER_NORMED)
    # Each document from the state and conv history its parent leaves (`dew.nn.linear.forked_scan`).
    reads_forks = True
    # Its cached prefill resets its state at each packed document's start (`dew.nn.linear`).
    packed_cache = True
    # A server's mixed call: its rows' recurrences apart (`dew.nn.kv_cache.AdmittedRows`), its projections
    # on the call's one row.
    mixed_step = True

    def fork_refusal(self) -> str | None:
        """None (`reads_forks`), but a DeltaProduct's (`num_householder` past one), whose chunked op takes a
        call's rows whole."""
        if self.num_householder > 1:
            return (f"a DeltaProduct's {self.num_householder} updates a token read no forks: its chunked op "
                    "takes a call's rows whole")
        return super().fork_refusal()

    def lane_states(self, ctx: MixerContext, dtype: jnp.dtype) -> frozenset[str] | None:
        """Its conv's history and its memory, where its rule walks lanes (`lanes_walked`); none of a
        DeltaProduct's, whose chunked op takes no documents that enter memories of their own."""
        from dew.nn.kernels.recurrence_chunk import lanes_walked

        walked = self.num_householder == 1 and lanes_walked(
            dtype, (self.linear_num_key_heads, self.linear_key_head_dim),
            (self.linear_num_value_heads, self.linear_value_head_dim), per_key=False)
        return frozenset({"conv_state", "recurrent_state"}) if walked else None

    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    output_gate_type: str = 'silu'
    fused_in_proj: bool = False
    num_householder: int = 1

    def build(self, ctx: MixerContext):
        if not ctx.causal:
            raise ValueError("gated_delta_net requires causal=True; its recurrence has no bidirectional mode")
        from dew.nn.kernels.recurrence import CHUNK_SIZE
        from dew.nn.linear import GatedDeltaNet

        return functools.partial(
            GatedDeltaNet,
            emb_features=ctx.emb_features,
            num_k_heads=self.linear_num_key_heads,
            num_v_heads=self.linear_num_value_heads,
            head_k_dim=self.linear_key_head_dim,
            head_v_dim=self.linear_value_head_dim,
            conv_kernel=self.linear_conv_kernel_dim,
            chunk_size=CHUNK_SIZE,
            norm_eps=ctx.norm_eps,
            gate_activation=self.output_gate_type,
            fused_in_proj=self.fused_in_proj,
            householders=self.num_householder,
            dtype=ctx.dtype,
            precision=ctx.precision)
