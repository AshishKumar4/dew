"""Megatron-Core worker for the paired causal language model benchmark, in its own CUDA environment."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference_releases import MEGATRON_WHEEL, RELEASES, require

COHORT = "megatron"
ENGINE = "2.22.0"
# Core 0.19.2 imports fla.modules.convolution and fla.modules.l2norm, both moved in 0.6.
FLA = RELEASES["fla"]["fla-core"]


def requirements() -> list[str]:
    """Base for the CUDA 13 build of Transformer Engine's PyTorch extension."""
    return [
        f"torch @ https://download-r2.pytorch.org/whl/cu132/torch-{RELEASES[COHORT]['torch']}%2Bcu132-"
        "cp312-cp312-manylinux_2_28_x86_64.whl"
        "#sha256=0b059371a41b7c868589b00ff60a9f72118bc9b3c0bf12e820c06eb2a3aab55b",
        f"megatron-core @ {MEGATRON_WHEEL}",
        f"transformer-engine[core-cu13]=={ENGINE}",
        f"flash-linear-attention=={FLA}", f"fla-core=={FLA}",
        f"transformers=={RELEASES['fla']['transformers']}", "einops==0.8.2", "numpy==2.5.4",
        "setuptools==84.2.1", "wheel==0.48.0", "pybind11==3.1.0", "ninja==1.13.2", "packaging==26.4",
        "nvidia-cuda-runtime==13.2.75", "nvidia-cuda-nvcc==13.2.86", "nvidia-nvvm==13.2.86",
        "nvidia-cuda-crt==13.2.86", "nvidia-cuda-cccl==13.2.86", "nvidia-cublas==13.4.0.1",
        "nvidia-cudnn-cu13==9.24.0.43", "nvidia-cudnn-frontend==1.35.1", "nvidia-nccl-cu13==2.30.7",
    ]


def build(weights, length, graph=False):
    import torch
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.models.gpt.experimental_attention_variant_module_specs import (
        get_transformer_block_with_experimental_attention_variant_spec,
    )
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
    from megatron.core.optimizer.optimizer import ChainedOptimizer
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_block import TransformerBlock
    from megatron.core.transformer.transformer_config import TransformerConfig
    from reference_runs.causal_lm import ADAM

    m = weights.model
    config = TransformerConfig(
        **m.core(), normalization="RMSNorm", gated_linear_unit=True, activation_func=torch.nn.functional.silu,
        add_bias_linear=False, attention_dropout=0., hidden_dropout=0., bf16=True,
        params_dtype=torch.bfloat16, perform_initialization=False, apply_rope_fusion=True,
        cuda_graph_impl="full_iteration" if graph else "none", cuda_graph_modules=[],
        transformer_impl="transformer_engine", bias_activation_fusion=True, bias_dropout_fusion=True,
        cross_entropy_loss_fusion=True, cross_entropy_fusion_impl="native")
    block = (get_transformer_block_with_experimental_attention_variant_spec(config)
             if m.hybrid else get_gpt_decoder_block_spec(config, use_transformer_engine=True))
    spec = ModuleSpec(module=TransformerBlock, submodules=block)
    model = GPTModel(config, spec, m.vocab, max_sequence_length=length, position_embedding_type="rope",
                     rotary_percent=m.rotary, rotary_base=m.theta, share_embeddings_and_output_weights=m.hybrid)
    model.cuda().train()
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in weights.megatron():
            dst = params.pop(name)
            if tuple(dst.shape) != value.shape:
                raise ValueError(f"{name} needs {dst.shape}, shared draw supplies {value.shape}")
            dst.copy_(torch.from_numpy(value))
    if params:
        raise ValueError(f"parameters missing from the shared draw: {list(params)}")
    wrapped = DistributedDataParallel(config, DistributedDataParallelConfig(grad_reduce_in_fp32=True), model)
    options = OptimizerConfig(
        optimizer="adam", lr=ADAM["lr"], weight_decay=ADAM["weight_decay"], clip_grad=0.,
        adam_beta1=ADAM["b1"], adam_beta2=ADAM["b2"], adam_eps=ADAM["eps"],
        params_dtype=torch.bfloat16, bf16=True, decoupled_weight_decay=True, optimizer_cuda_graph=graph)
    optimizer = get_megatron_optimizer(options, [wrapped])
    if not isinstance(optimizer, ChainedOptimizer):
        raise TypeError("the training reference requires Megatron's global gradient-norm step")
    # The Megatron scheduler normally applies wd_mult. The paired run uses constant LR and decay.
    for group in optimizer.param_groups:
        group["weight_decay"] = ADAM["weight_decay"] * group["wd_mult"]
    return wrapped, optimizer, config


def train(root: Path, run, pack, packages):
    import numpy as np
    import torch
    from megatron.core.packed_seq_params import PackedSeqParams

    from reference_runs import common
    from reference_runs.causal_lm import MODELS, Weights

    weights = Weights(MODELS[run.model], run.seed)
    network, optimizer, config = build(weights, pack.shape[1], run.megatron_cuda_graph)
    cu, offsets = pack.thd()
    device = torch.device("cuda", 0)
    thd = None
    batch, _ = pack.shape
    if not run.megatron_cuda_graph:
        batch, length = 1, int(np.diff(cu).max())
        cu = torch.as_tensor(cu, device=device)
        thd = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=length,
                              max_seqlen_kv=length, total_tokens=offsets.size, pad_between_seqs=False)

    def rows(x):
        return torch.as_tensor(np.ascontiguousarray(x), device=device, dtype=torch.long).view(batch, -1)

    tokens, labels, positions = rows(pack.text[:, :-1]), rows(pack.text[:, 1:]), rows(offsets)
    mask = rows(pack.targets).float()
    scored = int(pack.targets.sum())
    losses, norms = [], []
    trace = root / "megatron" / "trace.json"
    def forward_backward(*, model, **kwargs):
        # The fixed pack is resident for every iteration. No input iterator or staging copies.
        model.zero_grad_buffer()
        optimizer.zero_grad()
        terms = model(tokens, positions, None, labels=labels, packed_seq_params=thd)
        loss = (terms.float() * mask).sum() / scored
        loss.backward()
        model.finish_grad_sync()
        return loss.detach()

    iteration, update = forward_backward, optimizer.step
    if run.megatron_cuda_graph:
        from megatron.core.full_cuda_graph import FullCudaGraphWrapper
        from megatron.core.optimizer.optimizer_cuda_graph import OptimizerCudaGraphWrapper

        warm = run.warmup - 1
        iteration = FullCudaGraphWrapper(iteration, cuda_graph_warmup_steps=warm, use_single_mempool=True)
        update = OptimizerCudaGraphWrapper(update, cuda_graph_warmup_steps=warm, use_single_mempool=True)
    window = common.TorchTracedWindow(device, run.total, run.warmup, run.profile)
    for step in range(run.total):
        window.before(step)
        loss = iteration(model=network, data_iterator=None, num_microbatches=1,
                         seq_length=tokens.shape[1], forward_only=False)
        # Both graphs use one memory pool. Retain the loss before the optimizer reuses it.
        if not isinstance(loss, torch.Tensor):
            raise ValueError("Megatron did not return the captured loss")
        losses.append(loss.clone() if run.megatron_cuda_graph else loss)
        result = update()
        if not isinstance(result, tuple) or not result[0] or not isinstance(result[1], torch.Tensor):
            raise ValueError(f"Megatron skipped update {step}")
        norm = result[1]
        # Replays overwrite the captured scalar outputs.
        norms.append(norm.clone() if run.megatron_cuda_graph else norm)
    window.close(trace)
    main = [p for group in optimizer.param_groups for p in group["params"]]
    if sum(p.numel() for p in main) != weights.elements or any(p.dtype != torch.float32 for p in main):
        raise ValueError("Megatron did not place the specified fp32 masters")
    def dtypes(arrays):
        return sorted({str(x.dtype).removeprefix("torch.") for x in arrays})

    moments = (tensor for inner in optimizer.chained_optimizers for state in inner.optimizer.state.values()
               for name, tensor in state.items() if name in ("exp_avg", "exp_avg_sq"))
    compute = str(config.params_dtype).removeprefix("torch.")
    # TE's fused packed rotary computes sincos and products in fp32 before the output cast.
    precision = {"compute": compute, "rotary": "float32" if config.apply_rope_fusion else compute,
                 "masters": dtypes(main), "moments": dtypes(moments)}
    storage = {"copy_elements": sum(p.numel() for p in network.parameters()),
               "copy_dtypes": dtypes(network.parameters()),
               "gradient_buffer_dtypes": dtypes(p.grad for p in main if p.grad is not None)}
    record = run.record("megatron", pack, weights, torch.cuda.get_device_name(device),
                        window.whole_peak_allocated, window.seconds, torch.stack(losses).cpu().numpy(),
                        torch.stack(norms).reshape(-1).cpu().numpy(),
                        common.WorkloadWork.read(root / "work.json"), packages,
                        precision, storage)
    kernels = common.chrome_trace_kernels(trace)
    record["profile"] = common.kernel_summary(kernels, run.profile)
    record["profile"]["kernels"] = str(common.trim_trace(kernels, trace.with_name("kernels.json.gz")))
    trace.unlink()
    common.write_record(root / "megatron.json", record)


def main(root: Path):
    from importlib.metadata import version

    os.environ.setdefault("CUDNN_FRONTEND_CUDART_LIB_NAME", "libcudart.so.13")
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state, tensor_parallel

    from reference_runs.causal_lm import MODELS, Run

    packages = require(COHORT)
    packages["torch"] = version("torch")
    packages["cudnn_frontend_runtime"] = os.environ["CUDNN_FRONTEND_CUDART_LIB_NAME"]
    for name, expected in (("transformer-engine", ENGINE), ("transformer-engine-torch", ENGINE),
                           ("fla-core", FLA), ("flash-linear-attention", FLA)):
        packages[name] = version(name)
        if packages[name] != expected:
            raise ValueError(f"expected {name} {expected}, installed {packages[name]}")
    run = Run(**json.loads((root / "run.json").read_text()))
    pack = run.pack(MODELS[run.model])
    if torch.cuda.device_count() != 1:
        raise ValueError("the pair runs with one visible GPU")
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", init_method=(root / "rendezvous").as_uri(), world_size=1, rank=0)
    try:
        parallel_state.initialize_model_parallel()
        try:
            tensor_parallel.model_parallel_cuda_manual_seed(run.seed)
            train(root, run, pack, packages)
        finally:
            parallel_state.destroy_model_parallel()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if sys.argv[1:] == ["--requirements"]:
        print(*requirements(), sep="\n")
    elif sys.argv[1:] == ["--builds"]:
        print(f"transformer-engine-torch=={ENGINE}")
    else:
        main(Path(sys.argv[1]).resolve())
