# Asynchronous RL

In an ordinary GRPO run, the trainer samples completions, scores them and then updates, one after the other. Asynchronous RL keeps an inference server sampling while the trainer updates, so neither waits for the other. It suits rewards that take time to check, such as running a program against test cases, and agents that make many model calls.

Three parts work together:

- A rollout server samples completions under a numbered version of the policy: Dew's own `Server`, vLLM, SGLang or an agent harness.
- `RolloutScheduler` submits prompts ahead of the trainer, drops samples from a policy that is too old, packs the rest into batches and sends new weights to the server.
- `SandboxFleet` runs the programs that check an answer.

[`examples/train_rlvr.py`](https://github.com/AshishKumar4/dew/blob/main/examples/train_rlvr.py) puts them together for a coding task, and [`examples/train_harbor.py`](https://github.com/AshishKumar4/dew/blob/main/examples/train_harbor.py) trains on an agent harness. [Post-training](../concepts/post_training.md) covers GRPO itself, tool episodes and the packed batch.

## How the parts connect

This sketch trains `source`, a decoder loaded with `PretrainedDecoder.load(..., on_host=True)`, on math problems whose answers `MathReward` checks. It serves the policy with Dew's own server on the same machine. `objective` is the `GRPOObjective`, `sampling` the policy's `Sampling`, `words` the tokenizer, and `data` a stream from `presets.prompts` with 8 prompts a batch.

```python
import jax
import jax.numpy as jnp

from dew.inference import NativeRolloutServer, PagedKV, Server, TextGeneration
from dew.objectives.rl import Asynchronous, PromptSource, RolloutScheduler, prompt_tasks
from dew.rl.sandbox import MathReward
from dew.training import Trainer

# The server draws from a bfloat16 copy of its own, which the first weight push replaces.
served = jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.bfloat16) if jnp.issubdtype(leaf.dtype, jnp.floating)
                      else jnp.asarray(leaf), source.variables)
policy = TextGeneration(source.model, served, source.processor, sampling=sampling)
server = NativeRolloutServer(Server.from_task(policy, slots=32, capacity=1024, cache=PagedKV(shared=True)))
sessions = PromptSource(server, MathReward(), decode=words.decode, max_new_tokens=512)
rollout = RolloutScheduler(
    Asynchronous(sessions, server, objective, width=1024, rows=32, max_lag=1),
    tasks=prompt_tasks, groups=4, truncation="score")
trainer = Trainer(objective, optimizer, key=key, rollout=rollout)
try:
    state = trainer.fit(rollout.tasks(data), steps=1000)
finally:
    rollout.close()
    sessions.close()
    server.close()
```

`width` is the longest prompt plus its answer in tokens, and `rows` holds the 8 prompts times 4 samples each. The scheduler samples one update ahead, so give the objective an importance cap (`behavior_importance=2.0`) to correct for the older policy. To train on vLLM or SGLang, replace `server` with one of the clients below.

## Rollout servers

A rollout server samples completions of token prompts and tracks which version of the policy it serves. All of them share one interface, `dew.inference.RolloutServer`:

- `submit(prompt_ids, max_new_tokens, key=...)` returns a future `Draw`: the sampled IDs, their log-probabilities under the sampling policy, the raw model's log-probabilities where the server has them, a `finish_reason` (`stop` or `length`) and the policy `version`. Cancelling the future stops the draw on Dew's own server, on vLLM's token route and, at its next chunk, on SGLang. On vLLM's completions endpoint a draw already running finishes and is dropped.
- `load(variables, version)` sends new weights. Sampling continues meanwhile, so a draw's version is that of the oldest weights that may have produced one of its tokens. A draw that had not begun when the new weights arrived is sampled from them and reports their version. vLLM finishes the draws it is running before it takes new weights, so `load` waits for them. If a push fails, no draw is sent until one succeeds: each fails with `InfrastructureError`, which a scheduler retries.

- `submit(..., session_id=...)` and `close_session(session_id)` on `NativeRolloutServer` and `VLLMGenerateServer` (`dew.inference.SessionServer`) draw a conversation's calls on one session. The native server keeps the session's prefix pages until you close it, and a vLLM fleet sends all its calls to one replica. `EnvironmentSource` opens one session per episode and closes it when the episode ends.

| Server | Runs on | Sampling it accepts | Raw log-probabilities |
|---|---|---|---|
| `NativeRolloutServer` | Dew's `Server`, in the training process | Any `Sampling` | Yes |
| `OpenAIRolloutServer` with vLLM | The completions endpoint | Temperature 1 without filters. With `processed_logprobs=True`, any temperature without filters | No |
| `OpenAIRolloutServer` with SGLang | The completions endpoint | Any temperature without filters | No |
| `VLLMGenerateServer` | vLLM's token route | A top-k, with any temperature, top-p or min-p. No penalties or stop strings | No |

"Filters" are top-k, top-p and min-p. A server refuses a `Sampling` whose likelihoods it could not report correctly. The engine servers also refuse a temperature of zero, which would give every sample in a group the same answer.

### Dew's own server

`NativeRolloutServer(Server.from_task(task, slots=..., capacity=...))` runs Dew's server on a background thread. New weights are copied into the served ones between two steps and cast to their precision, so you can train in float32 and serve in bfloat16.

A model that changes over the run, through `dew.nn.progress`, needs to know how far the run is. Build its task with `objective.policy(params, sampling, Progress(version))` and pass `version=version`. A task built for the end of the run is refused.

### vLLM and SGLang

`OpenAIRolloutServer(OpenAICompletion(name, client, provider="vllm"), sampling, weights)` sends token IDs to a completions endpoint and reads back the IDs the engine sampled, so no text is tokenized twice. `provider="sglang"` does the same for SGLang.

- **vLLM** reports raw log-probabilities by default. To sample at another temperature, start it with `--logprobs-mode processed_logprobs` and pass `processed_logprobs=True`.
- **SGLang** reports log-probabilities after the temperature. Leave `SGLANG_RETURN_ORIGINAL_LOGPROB` unset, because it switches them to raw ones. It honors the seed only with `--enable-deterministic-inference`.
- **Stop strings.** A `Sampling` with stop strings needs the policy's tokenizer, as `decode=`. The server uses it to cut each draw at the ID that completes the string.
- **Mixture-of-experts models.** `routing=True` records the experts each token took, so training can replay them. Start vLLM with `--enable-return-routed-experts`.

`VLLMGenerateServer(base_url, sampling, weights, routing=False)` uses vLLM's token route, `/inference/v1/generate`, which also returns the tokens that passed the filters. A top-k or top-p policy then trains on the set it sampled from. Start vLLM with `--enable-scale-out` (or `--tokens-only`), `--return-sampling-mask` and `--logprobs-mode processed_logprobs`, and without speculative decoding.

### Sending weights to an engine

| Publisher | Engines | How the weights travel |
|---|---|---|
| `SafetensorsReload(pretrained, directory, engines, engine)` | vLLM, SGLang | As files in a directory every replica reads |
| `NCCLPush(pretrained, engines, library)` | vLLM | From one trainer GPU to the replicas' GPUs, over NCCL |

`engines` lists the replicas' root URLs. A push updates every replica or fails, and a failed push leaves the server's `version` unchanged. On a trainer with several processes, every process calls the push, the weights are gathered in host memory, one process sends them, and a failure raises on all.

Pushing Qwen3-0.6B in bfloat16 (1.1 GiB) from three RTX 3090s to a fourth took about 7 s with `NCCLPush` and about 9 s with `SafetensorsReload`.

**`SafetensorsReload`.** Write the directory once with `SafetensorsReload.write`, then start every replica on it.

- For vLLM, set `VLLM_SERVER_DEV_MODE=1`. It turns on development endpoints that can change the server, so expose them only on a trusted network. A push waits for running requests, reloads the weights, clears the prefix cache and resumes. If a push fails partway, vLLM stays paused until the next one succeeds, so nothing samples from half-loaded weights.
- For SGLang, a push is one call to `/update_weights_from_disk`. SGLang finishes the running requests first and holds new ones, so the push takes as long as the longest of them.

**`NCCLPush`.** Start vLLM with `--weight-transfer-config '{"backend": "nccl"}'` and `VLLM_SERVER_DEV_MODE=1`. `library` is the engine's own `libnccl.so.2`, because NCCL refuses a peer of another version. For a vLLM installed with pip it is `<venv>/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2`. The trainer does not need torch.

Both were checked with vLLM 0.35.0, on one GPU and split over two.

### Agent harnesses

`HarnessSource(harness, Gateway(url, sandbox_url=...))` in `dew.interop.harness` runs each sample as one trial of an agent harness. The agent calls the model through [rllm-model-gateway](https://github.com/rllm-org/rllm), which records the calls, and Dew trains on the recorded tokens.

- `Harbor(harbor=..., model=..., trials=...)` in `dew.interop.harbor` runs a Harbor trial.
- `Command(argv, verify, workspace)` runs any agent program that reads `OPENAI_BASE_URL`, in a fresh directory, and scores what it leaves there with `verify`.

Set `trial_timeout=S` to bound a whole trial, since Harbor bounds only its parts. A trial that runs out of time is stopped with its processes and retried. A model call already running in the engine continues to its token budget.

> **Keep sandboxes away from the gateway.** The gateway has no authentication, and one port serves the model, every session's traces and its admin routes. Bind `url` to an interface only the trainer can reach. Give the sandboxes a `sandbox_url`: a reverse proxy that forwards only `POST /sessions/<session>/v1/chat/completions`. Then restrict the agent to that proxy with Harbor's `network_mode = "allowlist"`. The allowlist filters hosts and not paths, so the proxy is what hides the other routes.

Dew does not start the gateway or the engines. Two steps keep a slow first request from failing trials:

1. Before the gateway takes traffic, send each engine one short chat request of every kind you will serve, with and without tools. The first request can compile for a long time: SGLang took 108 s on an L4, and did not answer health checks meanwhile.
2. Raise the gateway's `health_check_interval`. It drops a worker after three failed checks and then answers every call with an error, so make three intervals longer than the longest stall you expect.

`HarnessSource` waits up to `ready_timeout` seconds for a healthy worker before its first trial. A gateway configuration for one engine on the trainer's host:

```yaml
host: 127.0.0.1            # only Dew reaches it; sandboxes go through the proxy
port: 9090
store_worker: memory
sync_traces: true          # traces are stored before the reply, so a finished trial has all of them
health_check_interval: 60  # three failed checks take three minutes
workers:
  - url: http://127.0.0.1:8011/v1
    model_name: Qwen/Qwen3-0.6B
```

Each model call must carry the policy version it used. `Publication(push, version=v0, stamp=gateway.stamp)` wraps a push so the gateway's version moves only after every replica serves the new weights.

## Rollout scheduler

`RolloutScheduler(acquisition, tasks=..., groups=G)` turns rollouts into training batches. `Asynchronous(source, weights, objective, width=W, rows=N, ...)` keeps rollouts running ahead of the trainer. `RolloutScheduler.sampled` and `RolloutScheduler.episodes` build the synchronous kind instead, which samples from the weights each step trains.

Train on `scheduler.tasks(dataset)`, which lets the scheduler see each batch before the trainer reaches it. `tasks=prompt_tasks` reads prompt rows and `tasks=task_ids` reads rows of integer `task_id`.

| `Asynchronous` argument | Default | Meaning |
|---|---|---|
| `width`, `rows` | required | The batch's shape, `rows` rows of `width` tokens. |
| `ahead` | `1` | Batches submitted before the trainer needs them. |
| `max_lag` | `1` | The most updates a rollout's oldest call may be behind. |
| `sync_every` | `1` | Updates between weight pushes. |
| `max_attempts` | `3` | Failed attempts before a sample's group is given up. |

A first submission can be `ahead + sync_every - 1` updates old, so `max_lag` must be at least that.

Long rows can need more memory than one forward over the whole batch leaves. `Trainer(split=S)` trains the `N` packed rows in `S` microbatches with the same update, and `RolloutScheduler(..., rescore_chunk=C)` scores them `C` rows at a time wherever a call scores its rows: the proximal rescoring and the reward's reference penalty. `C` counts one process's rows. One compiled program scores every chunk, the last filled to `C` rows with copies of a row that trains no token.

### Which rollouts train

Each task becomes a group of `G` rollouts. What happens to a rollout depends on how it ended:

| Status | What the scheduler does |
|---|---|
| `COMPLETED`, `AGENT_ERROR` | Trains on it with its reward. |
| `TRUNCATED` | Follows `truncation`: `"mask"`, the default, leaves it out of the loss and the group's average ([Sessions and packed rows](../concepts/post_training.md#sessions-and-packed-rows)). With `"score"`, one without a reward is tried again. |
| `INFRA_ERROR`, `CANCELLED` | Tries it again with the current weights, up to `max_attempts` times. |
| Older than `max_lag` updates | Drops it and tries again. |

Two options avoid waiting for the slowest rollouts. `oversample=K` runs `G + K` samples and keeps the first `G` to finish, and `admit=M` keeps the first `M` groups of a batch. Both favor short rollouts.

Set `rows` for the most rows your groups can need. When an agent rewrites its history between calls, each call takes space for its whole context. A group that does not fit beside the others is left out and counted in the log, and one that could never fit raises.

### Correcting for older policies

Rollouts come from weights that are an update or more old. The scheduler scores their tokens again under the current weights and stores the result as `old_log_probs`, as [AReaL](https://arxiv.org/abs/2505.24298) does, and `behavior_log_probs` keeps what the engine reported. Set `GRPOObjective(behavior_importance=...)`, a cap or a band, to weight each token by the ratio of the two.

### Timeouts, logs and several processes

The scheduler has no timeout of its own. Set one where the work runs: the engine servers bound each request, `SubprocessEnvironment` has `wall_seconds`, and `HarnessSource` has `trial_timeout`. A rollout that times out there is tried again. A checked program that runs too long is a failed answer, which the reward scores.

`log` receives a `SchedulerRecord` at each step, with the lag, the groups kept and dropped, the retries by cause, the seconds the trainer waited and the rollouts' own metrics.

After a restart, the data position is the trainer's, and rollouts that were running are submitted again.

A trainer with several processes runs one scheduler in each, over that process's share of the tasks. They meet at the weight push and the rescoring, and a failure in one raises in all.

On four RTX 3090s, three training Qwen3-0.6B and one running vLLM with `max_lag=1`, the trainer never waited more than 0.03 s for rollouts after its first update. Eight updates took 161 s with `NCCLPush` and 229 s with `SafetensorsReload`.

### Single completions and environments

`PromptSource(server, reward, decode=..., max_new_tokens=R)` samples one completion for each sample and scores its text on a thread pool. A completion that uses up its budget is `TRUNCATED`.

`EnvironmentSource(server, environment, verifier, max_prompt_tokens=P, max_new_tokens=R, max_turns=T, workers=N)` runs the environments of [tool episodes](../concepts/post_training.md#tool-episodes), one session a sample on a thread of its own, so a slow tool does not hold up the others. `environment(task, identity)` opens a session's environment and `verifier(task, episode)` returns its reward. A context, token or turn limit makes the session `TRUNCATED`.

Both sources tell infrastructure failures from bugs:

- An unreachable engine, a lost connection, a container that does not start or an environment that reports `ERROR` is an `INFRA_ERROR`, and the sample is tried again.
- Anything else, such as a reward that is not finite or an exception in your code, stops the run.

Your reward, verifier or environment signals the first kind by raising an `OSError`, as `requests` and `urllib` do, or `dew.inference.InfrastructureError`. The errors of `httpx` and many SDKs are not `OSError`s, so catch them and raise `InfrastructureError`.

## Sandbox fleet and verifiable rewards

`SandboxFleet(runner, limits=SandboxLimits(...), workers=N)` in `dew.rl.sandbox` runs programs on `N` threads, each in a process of its own. A `Program` is a set of files, a command and its stdin. Each run returns an `Outcome` with the exit code, the output, the seconds it took and a `Verdict`: `COMPLETED`, `FAILED`, `TIMEOUT`, `CRASHED` or `OUTPUT_LIMIT`.

| Runner | Isolation | Use it for |
|---|---|---|
| `ProcessRunner` | Limits on CPU time, memory, wall time and output. The program keeps your user, files and network. | Code you trust |
| `ContainerRunner(image, runtime="docker")` | A new container with no network, a read-only root, no capabilities, an unprivileged user, and limits on memory, CPU and processes. | Code a model wrote |

A reward is a `Reward` callable, `(completion, record) -> float`, that the recipe supplies, and it works with both `RolloutScheduler.sampled` and `PromptSource`. `examples/train_rlvr.py` defines `CodeReward(fleet)`, which extracts the last fenced `python` block from a completion and runs it once per test case. The record's ground truth is a JSON list of `{"stdin", "stdout"}` cases, and the reward is the fraction of cases whose stdout matches line by line (`outputs_match`), or all-or-nothing with `all_or_nothing=True`.

`MathReward()` in `dew.rl.sandbox` reads the last `\boxed{}` answer and compares it with the record's reference as an exact rational, so `0.5`, `1/2` and `\frac{1}{2}` agree. `PromptSource` scores each completion on a thread pool as its draw finishes, so verification overlaps generation and the update.
