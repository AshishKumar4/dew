"""Serve a decision model over HTTP, in TypeSafe Jev's wire format.

Dew has no HTTP server of its own. `Decide.systemone` takes a Jev request
body and returns a Jev response body, so serving it is a few lines of any
web framework; this uses Starlette, which the `serve` extra installs with
uvicorn:

    uv pip install "dewml[serve] @ git+https://github.com/AshishKumar4/dew" \
        --extra-index-url https://pypi.dewml.dev/simple
    python examples/serve_decisions.py --model convaiinnovations/laya --port 8000
    python examples/serve_decisions.py --run runs/tickets

`--model` loads a released Laya checkpoint (with `--subfolder multilingual`
for the multilingual one) or a joint-head release, and `--run` a
`DecisionObjective` run with the calibration saved into it. `--dtype`
chooses the compute dtype (bfloat16 on a GPU), and `--max-len`,
`--head-max-len` and `--option-tokens` widen the layout's budgets.
`POST /v1/systemone` takes what Jev's endpoint takes and answers as it
answers, so a client written for Jev only changes its base URL:

    curl -s localhost:8000/v1/systemone -H 'content-type: application/json' -d '{
      "state": "I was charged twice for March, fix it today.",
      "questions": {"urgent": {"type": "noul", "instructions": "Is this urgent?"}}}'

A request Jev would refuse gets a 422 with the reason, as Jev's does. With
`--api-key` (or `DEW_API_KEY`) set, a request must carry `Authorization:
Bearer <key>`, and gets a 401 without it. `--details` adds Laya's extra
answer fields (a noul's confidence, abstention, how much of the state was
read); `--strict` answers exactly as Jev's endpoint does, dropping the
request fields Jev does not know, such as `images`. `--whole`
refuses, with a 422 naming the maximum context length, a request the
layout could answer only by cutting its state, instructions or options, as
Decision Index requires of an engine:

    python examples/serve_decisions.py --run runs/encoder --whole --dtype bfloat16 \\
        --max-len 8192 --head-max-len 6144 --option-tokens 512
    python -m decision_index pipeline --edition 0.2.1 --engine http \\
        --option base_url=http://127.0.0.1:8000 --out runs/di-encoder

The task is served by Dew's serving engine (`dew.inference.engine.Engine`)
as a scoring server (`dew.inference.scoring.ScoringServer`): concurrent
requests are answered together, one forward pass a turn over the rows waiting,
up to `--batch-rows` rows and `--batch-tokens` of their padded tokens a pass
(the task's `Budget`), each as it would be alone; a request Jev would refuse
gets its own 422 and the others their answers. Requests over one state share
one copy of it in a pass, as a request's own questions do. `GET /health`
answers once the server is ready.

A server whose requests wait for their answers one at a time wants each pass
as small as its request, and compiled before it comes:

    python examples/serve_decisions.py --run runs/tickets --dtype bfloat16 \\
        --batch-rows 1 --batch-options 235 --batch-lengths 6 --batch-counts most \\
        --ahead --shared-state

`--batch-lengths` is how many window lengths a pass may take, the layout's and
its quarters, so a short request runs a short window; `--batch-counts` the
window counts each length compiles; and `--batch-options` the options every
question pads to, the widest a request asks (a run's own by default), past
which a request compiles its pass as it comes. `--ahead` compiles every pass
before the server listens; without it the first request waits on its own and
the rest compile behind it. `--shared-state` has a request's questions read
one copy of its state even where its run laid a row a question, and
`--kept-parts N` keeps the last N states on the device between requests, so
the next request over one runs its questions alone. A looped model answers at
`--passes` passes, or stops each row's passes where its answers are sure:
`--confidence-exit 0.9 --exit-after 1`. `--quantization mxfp8` packs a mixture
of experts' banks as MXFP8 once, before serving.
"""

import asyncio
import contextlib
import hmac
import json
import os
from dataclasses import dataclass, replace
from typing import Literal

import tyro
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from dew.decision import Decide
from dew.decision.layout import per_question
from dew.decision.task import Budget, ConfidenceExit, WireScoring
from dew.inference import Engine, ScoringServer
from dew.nn.protocols import Looping
from dew.quantization import mxfp8_experts


@dataclass(frozen=True)
class Options:
    model: str | None = "convaiinnovations/laya"
    """A released Laya checkpoint, a Hub repo or a directory."""
    subfolder: str | None = None
    revision: str | None = None
    run: str | None = None
    """A DecisionObjective run directory, in place of `model`."""
    host: str = "127.0.0.1"
    port: int = 8000
    api_key: str | None = os.environ.get("DEW_API_KEY")
    details: bool = False
    strict: bool = False
    whole: bool = False
    """Refuse a request rather than cut it to fit."""
    dtype: str = "float32"
    param_dtype: str | None = None
    """The weights' storage dtype; None stores them in `dtype`, the dtype they serve in, so a run's
    weights take the memory they are served in, not the float32 a run trains them in."""
    max_len: int | None = None
    head_max_len: int | None = None
    """For a layout of one row per question: the tokens its instructions and options share."""
    option_tokens: int | None = None
    """For a layout of one row per question: the most tokens one option keeps."""
    batch_tokens: int = 8192
    """The most padded tokens one pass holds."""
    batch_rows: int = 64
    """The most rows one pass holds."""
    batch_options: int | None = None
    """The options every question of a pass pads to; None the run's widest, a release's each pass's own."""
    batch_lengths: int = 2
    """How many window lengths a pass may take: the layout's window and its quarters."""
    batch_counts: tuple[int | Literal["powers", "eighth", "most"], ...] = ("eighth", "most")
    """The window counts a pass of each length compiles (`Budget.counts`)."""
    ahead: bool = False
    """Compile every pass before the server listens."""
    shared_state: bool = False
    """Ask a request's questions over one copy of its state whatever the task's layout states, refused where
    the model would not answer each as its own row does. Off, the task shares a state where its layout
    states none."""
    kept_parts: int | None = None
    """The states whose decode caches stay on the device between requests (`Decide.scoring`)."""
    passes: int | None = None
    """The passes a looped model runs its block, in place of its own count."""
    confidence_exit: float | None = None
    """Stop a looped model's passes for a row once each of its answers is this sure."""
    exit_after: int | None = None
    """The first pass a row may stop after under `confidence_exit`; None the first."""
    quantization: Literal["mxfp8"] | None = None
    """Store a mixture of experts' banks packed as MXFP8."""
    trust: tuple[str, ...] = ()
    """The packages outside Dew a run's record may import, and the sources whose own code the load may run
    (a backbone's media processor's), by name (`dew.registry.import_trusted`)."""


def configured(decide: Decide, options: Options) -> Decide:
    """`decide` as `options` serve it: its layout's budgets and sharing, its loop's passes, its experts'
    storage and its passes' shapes; an option the task cannot honour is refused."""
    budgets = {"max_len": options.max_len, "head_max_len": options.head_max_len,
               "option_tokens": options.option_tokens}
    if stated := {name: value for name, value in budgets.items() if value is not None}:
        decide = replace(decide, layout=replace(decide.layout, **stated))
    if options.shared_state:
        if per_question(decide.layout):
            decide = replace(decide, layout=replace(decide.layout, shared_state=decide.layout.max_len))
        if not (per_question(decide.layout) and decide.layout.shares):
            raise ValueError("--shared-state asks a request's questions over one copy of its state, which "
                             "this task's rows or model do not answer as each question's own row")
    if options.passes is not None:
        backbone = decide.model.backbone
        looped = (backbone.with_passes(options.passes)
                  if options.passes >= 1 and isinstance(backbone, Looping) else None)
        if looped is None:
            raise ValueError("--passes counts a looped model's passes, one or more; this model takes no "
                             f"{options.passes}")
        decide = replace(decide, model=replace(decide.model, backbone=looped))
    if options.quantization == "mxfp8":
        packed = mxfp8_experts(decide.variables)
        if packed is decide.variables:
            raise ValueError("--quantization mxfp8 packs a mixture of experts' banks; this model has none")
        decide = replace(decide, variables=packed)
    widest = decide.budget.options if options.batch_options is None else options.batch_options
    if options.ahead and widest is None:
        raise ValueError("--ahead compiles passes of a stated option count; give --batch-options, the most "
                         "options a request's question offers")
    return replace(decide, budget=Budget(options.batch_tokens, options.batch_rows, widest,
                                         options.batch_lengths, options.batch_counts))


def served(decide: Decide, options: Options) -> ScoringServer:
    """A scoring server over `decide`'s wire answers (`Decide.scoring`) as `options` ask (`configured`),
    concurrent requests' rows answered together."""
    if options.exit_after is not None and options.confidence_exit is None:
        raise ValueError("--exit-after is the first pass --confidence-exit may stop a row after")
    sure = (None if options.confidence_exit is None
            else ConfidenceExit(options.confidence_exit, options.exit_after or 1))
    scoring = configured(decide, options).scoring(
        details=options.details, strict=options.strict, whole=options.whole, confidence_exit=sure,
        kept_parts=options.kept_parts)
    return ScoringServer.from_task(*scoring, ahead=options.ahead)


def app(server: ScoringServer, *, api_key: str | None = None) -> Starlette:
    """A Starlette app answering `POST /v1/systemone` through `server` (`served`), which the serving
    engine runs within the app's lifespan."""
    engine = Engine(server)

    @contextlib.asynccontextmanager
    async def lifespan(_):
        engine.start()
        try:
            yield
        finally:
            engine.close()

    async def systemone(request: Request) -> JSONResponse:
        given = request.headers.get("authorization", "")
        if api_key is not None and not hmac.compare_digest(given, f"Bearer {api_key}"):
            return JSONResponse({"error": "missing or invalid API key"}, status_code=401)
        try:
            body = json.loads(await request.body())
            if not isinstance(body, dict):
                raise ValueError("the request body is a JSON object with state and questions")
            answered = await run_in_threadpool(server.submit, body)
            return JSONResponse(await asyncio.wrap_future(answered))
        except ValueError as refused:
            return JSONResponse({"error": str(refused)}, status_code=422)

    async def metrics(request: Request) -> JSONResponse:
        # What the served task reports of its passes and its requests (`ScoringServer.metrics`).
        return JSONResponse(server.metrics())

    async def health(request: Request) -> JSONResponse:
        # The task served now, whose name a reload's task replaces.
        served = server.task
        assert isinstance(served, WireScoring)
        return JSONResponse({"model": served.decide.name})

    return Starlette(routes=[Route("/v1/systemone", systemone, methods=["POST"]),
                             Route("/metrics", metrics, methods=["GET"]),
                             Route("/health", health, methods=["GET"])], lifespan=lifespan)


def loaded(options: Options) -> Decide:
    """The task `options` name, a run's (`run`) or a release's (`model`), its weights restored in
    `param_dtype`, else in the dtype they serve in."""
    param_dtype = options.param_dtype or options.dtype
    if options.run is not None:
        return Decide.from_run(options.run, dtype=options.dtype, param_dtype=param_dtype, trust=options.trust)
    return Decide.from_pretrained(options.model or "convaiinnovations/laya", subfolder=options.subfolder,
                                  revision=options.revision, dtype=options.dtype, param_dtype=param_dtype,
                                  trust=options.trust)


def main(options: Options) -> None:
    import uvicorn

    # The server holds the weights resident, and no name here the loaded task's.
    server = served(loaded(options), options)
    uvicorn.run(app(server, api_key=options.api_key), host=options.host, port=options.port)


if __name__ == "__main__":
    main(tyro.cli(Options))
