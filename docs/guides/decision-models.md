# Decision models

A decision model answers typed questions about a state in one forward pass. It generates no text: each question names its options, the model scores every option at once, and the answer is a probability distribution over exactly those options. `dew.decision` covers the three question types of TypeSafe's Jev API, and it loads [Laya](https://huggingface.co/convaiinnovations/laya), an open decision model built on ModernBERT-large, as a native Dew model.

| Question | Options | Answer |
|---|---|---|
| `Noul(instructions)` | false, true | `noul`, the probability of yes |
| `Choice(instructions, criteria)` | 1 to 255 named options, each with an optional description | `choice`, the most likely option |
| `Score(instructions, criteria)` | one or more ordered levels, lowest first (or an object keyed by numeric level) | `score`, the expected level, from 0 |

How many options a model can answer is its layout's: as many as its labels or readout letter (a release's codes), or as many as its rows' room holds where it letters none. Jev's own endpoint takes a choice of 1 to 255 options and a score of 1 to 10 levels as a list, and `systemone(..., strict=True)` holds those bounds.

## Answer questions

```python
from dew.decision import Choice, Decide, Noul, Score

decide = Decide.from_pretrained("convaiinnovations/laya")
answers = decide("Hi, we were billed twice for March and I want it reversed today.", {
    "department": Choice("Which department should handle this?",
                         criteria={"billing": "invoices, refunds", "technical": "bugs, outages"}),
    "urgency": Score("How urgent is this?", criteria=["not urgent", "soon", "blocking"]),
    "churn_risk": Noul("Does the user threaten to leave?"),
})
answers["department"].choice        # "billing"
answers["urgency"].score            # the expected level, between 0 and 2
answers["churn_risk"].noul          # P(yes)
answers["department"].probabilities # one probability per option, in the question's order
```

Each question and the state form one row. Laya's layout puts the question first, then a marker token before each option, then the state, and the model reads each option's score at its marker. To answer many requests together, call `decide([(state, questions), ...])`: their question rows are packed, shortest first, into passes under a token budget, the passes and compiled programs a scoring server runs, so a call and a server share one path. A choice with more options than one row holds comfortably, such as a 77-way intent question, can be decided in rounds with `decide.tournament(state, questions)`: the options are split into groups of 16, and each group's winner goes to a final.

`systemone` takes and returns Jev's wire format, so a client written for Jev talks to a `Decide` task unchanged:

```python
decide.systemone({
    "state": "I was charged twice for March, fix it today.",
    "questions": {
        "team": {"type": "choice", "instructions": "Which team handles this?",
                 "criteria": {"billing": "payments", "technical": "outages"}},
        "urgent": {"type": "noul", "instructions": "Is this urgent?"},
    },
})
# {"model": ..., "answers": {"team": {"type": "choice", "choice": "billing",
#   "probabilities": {"billing": 0.97, "technical": 0.03}, "confidence": 0.94},
#   "urgent": {"type": "noul", "noul": 0.91}}, "usage": {"input_tokens": ..., "output_tokens": 0}}
```

Under `strict=True` the response has exactly Jev's fields, with numbers rounded to four places, as every response's numbers are. A task whose labels are read at an answer cue over a looped backbone with an exit threshold (`with_passes(..., exit_threshold=t)`) adds each answer's `exit_pass`, the 1-based pass whose state that cue took, with or without `details`; `strict` drops it, and so does a slot head, whose answers read their options' lines too. `details=True` adds what Laya's server adds: a noul's confidence, whether a gated answer abstained, and how much of the state the rows kept. A request may also carry `context`, any JSON a task with context layers reads beside the state (a context past its `context_length` keeps its first tokens, the response stating its whole and kept tokens as `usage.context_tokens` and `usage.context_kept`; refused instead under `whole=True`, which names the context length, and dropped under `strict`), and `images`, PIL images or encoded images, bare or as `data:` URLs, which a task whose backbone reads images lays out with the state, as a joint-head release does (`decide(state, questions, images=[...])` takes them too); `strict=True` answers exactly as Jev's endpoint does, dropping such extension fields.

A looped backbone can also stop each row's passes on its own answers. `decide.scoring(confidence_exit=ConfidenceExit(threshold=0.9, after=1))` reads every row's answers after its first pass. A row whose answers are each at least 0.9 sure, by their top calibrated probability, answers there. The other rows run every pass. That answers as asking every request at one pass, then asking the unsure ones again at every pass, but each pass runs once. The one difference is at the boundary: the check runs in float32 on the device, while a response's probabilities are float64, so a row stops only where a stated rounding bound proves its served probabilities clear the threshold. A row within that bound of the threshold, a few parts in 10^4 or less, runs every pass. Each answer reports the pass it was read at (`exit_pass`). Rows packed into one window stop apart, and a window leaves the later passes' batch once all its rows have stopped. The server's metrics count the windows each later pass ran, under `served/passes/<shape>/loop_width/<windows>`. A loop that drives its own passes takes the same stop through `Loop.drive`.

`systemone` also takes a list of request bodies and returns their responses in order, each as it would answer the body alone, the bodies' rows scored together in one pass per budget's worth (the task's `Budget`). A pass packs whole rows into a few fixed-length windows, the way a training run packs them, each row attending only its own tokens, so a pass computes little padding and each row is scored as it is alone. The budget also names the pass shapes the task compiles, one program each: by default the layout's window and three halvings (`lengths=4`), each at one window, the powers of 8 and the most the budget's tokens and rows allow (`counts=("powers", "most")`). A server (`ScoringServer.from_task`) compiles every one before its first pass, minutes each for a large backbone; `Budget(lengths=1, counts=("most",))` compiles one, and `counts=(1, "most")` keeps a lone request's pass beside it. One long window often wastes less than several short ones, as first-fit packs many short rows into it, and where the backbone's attention skips the blocks between a window's rows (Dew's attention templates and FlashAttention's packed sequences do), a long window costs about its rows: on a GH200 a 2,048-wide, 8-layer decoder's forward over 10 rows of 29,659 tokens took 540 ms in one 32,768-token window and 540 ms in four of 8,192 (attention `auto`), where XLA's attention, which masks a window whole, ran out of memory at 32,768. A call over many requests compiles only the shapes its passes take, each as it first comes; a server of a known workload compiles exactly those first, all at once: build it directly (`ScoringServer(*decide.scoring())`), submit its bodies, call `server.compile_waiting()`, then `server.run()` (a pass of images still compiles on its first). Rows that hold images share a pass where they are as long as each other and their images alike, and a body Jev would refuse takes the `ValueError` it would raise alone in its place, the others answered all the same.

Dew ships no HTTP server of its own, but `systemone` is all one needs. `examples/serve_decisions.py` serves it with Starlette, at Jev's `POST /v1/systemone`, with Jev's 422 for a request it refuses and an optional bearer key. It answers concurrent requests together through Dew's serving engine (`dew.inference.Engine`), whose scoring kind (`dew.inference.ScoringServer`) runs one forward pass a turn over the rows waiting, at most `--batch-rows` rows and `--batch-tokens` padded tokens a pass; a request whose rows outrun one pass carries the rest to the next turn, so a long backlog never holds the engine's other kinds back:

```bash
uv pip install "dewml[serve] @ git+https://github.com/AshishKumar4/dew" \
    --extra-index-url https://pypi.dewml.dev/simple
python examples/serve_decisions.py --model convaiinnovations/laya --port 8000
```

llama.cpp (release b11445) serves decision models natively at the same `POST /v1/systemone`, with images as `data:` URLs: its converter reads Laya's checkpoint layout (ModernBERT with Laya's head) and the joint-head one (a Qwen 3.5 backbone with `joint_head.safetensors`). `decide.save_pretrained(directory)` writes a ModernBERT task in Laya's layout, temperatures included, which `Decide.from_pretrained` reads back and llama.cpp converts:

```bash
python convert_hf_to_gguf.py directory --outfile laya.gguf
llama-server -m laya.gguf -ub 4096
```

Laya's release written this way converts to the same GGUF tensors as the release itself. On the five requests Dew's tests ask, llama.cpp's server counts the same tokens and gives the same choices as Dew, with every probability within 0.0014 of Dew's. The temperatures are written as Laya's agent applies them, held within [0.5, 5], because llama.cpp applies what it reads: the release ships 0.1 for choices of eleven options or more, which Laya's agent and Dew raise to 0.5. A calibration's binning map or abstention thresholds have no place in that layout, so a task carrying them is refused.

vLLM (v0.31.0) cannot serve these: its pooling heads reduce a row to one vector and at most one linear layer, with no per-request positions or attention masks, so a decision head would have to be rewritten as a vLLM plugin.

## Confidence and calibration

A confidence is a statistic of the answer's distribution, and the task decides which one:

- `JevConfidence` (the default) is Jev's: for a choice of n options, how far the top probability sits above an even split, (p_max - 1/n) / (1 - 1/n); for a score, one minus the spread of probability around the most likely level, measured against an even spread.
- `EntropyConfidence` is Laya's, one minus the entropy over log n.
- `TopProbability` is the answer's own probability, the quantity calibration fits.

`replace(decide, confidence=EntropyConfidence())` switches it. A model's raw probabilities are rarely well calibrated. `decide.calibrated(held_out)` fits a temperature per question type and per option-count bucket on labelled examples, as Laya does. It can also add histogram binning, and abstention thresholds that keep the error of the accepted answers at a target. `decide.gated(0.8)` abstains below a fixed top probability. `decide.score(examples)` reports accuracy, expected calibration error, the area under the risk-coverage curve and the log loss.

## Fine-tune

`DecisionObjective` trains a decision head over any backbone that has hidden states. The backbone can be Laya's own checkpoint (head and layout included), a pretrained language model, adapted with LoRA or partly frozen, or a model built from scratch:

```python
from dew import Trainer
from dew.optim import OptimConfig
from dew.data import Hub
from dew.data.compile import held
from dew.decision import ECE, Accuracy, Brier, DecisionObjective, LogLoss, decisions
from dew.interop import Pretrained
from dew.lora import LoRA

qwen = Pretrained.load("Qwen/Qwen3-0.6B").adapt(LoRA(rank=16, modules=("q_proj", "v_proj")), key=0)
# A tenth of the rows, by the hash of each one's content, the same in every run.
train, val = Hub("mteb/banking77").holdout(0.1)

def asked(rows):
    return rows.pipe(decisions, label="label_text", question="intent",
                     instructions="Which banking request is this?").read("memory")

objective = DecisionObjective(qwen, loss=LogLoss() + 0.5 * Brier())
state = Trainer(objective, OptimConfig(lr=1e-4), key=0).fit(
    asked(train).shuffle(0).repeat().batch(32), steps=2_000, eval_every=500,
    validation={"val": asked(val).batch(32)}, metrics=[Accuracy(), ECE()])

decide = objective.pipeline(state).calibrated(held(asked(val).batch(32), objective=objective.data()))
```

Examples need not come from a table: `objective.dataset` takes any labelled examples, `Example`s or mappings with a `state`, `questions` (as `Question`s or in Jev's wire form) and `answers`, an answer naming its option by key or index.

<!-- BANKING77 results (Laya zero-shot, Laya fine-tuned, Qwen3-0.6B + LoRA; accuracy and ECE) go here when the Colab runs finish. -->

Any model that gives its final states is a backbone (`dew.nn.protocols.HiddenStates`): a `CausalTransformer`, causal or bidirectional as ModernBERT is, the text path of a multimodal model such as Qwen 3.5, or DiffusionGemma, whose encoder reads each clean row once whole. A bidirectional backbone reads Laya's layout. A causal one reads `SegmentLayout.state_first_row`, which puts the state first and each marker after its option, so every marker has read the state, the question and its option. Either layout writes its row in another order where `order=` says: `question_first`, `state_first`, or `re_read`, the state, the question and the state again, so a causal backbone reads the state after the question too; each order keeps the built-in row's begin token, separators, header, declared budgets and a conversation's kept end. A decision run names it by `--order`. Over a backbone that reads a row's blocks whole (a `block_bidirectional` `--source.attention`), `--split whole` keeps the row one block read both ways, and `--split part` splits a question-first row at its state. The backbone and the head are applied as separate modules over one variables tree, so a LoRA backbone trains its factors and the head while the base weights stay fixed.

The head is a value too. Laya's `DecisionHead` scores one question per row at its markers. The `JointSchemaHead`, with its `SegmentLayout.joint_row`, reads every question of a request in one row and decides them together: it pools each question's instructions and each option's tokens, adds a lexical prior from the backbone's vocabulary rows, and lets the questions attend to each other. A backbone gives those rows through `dew.nn.protocols.VocabularyRows`: `vocabulary_rows()` returns each token's `[vocab, features]` row as its head scores it, read from the bound variables, so past a nonlinear head or with an adapter on the head the rows are the ones the head applies. `CausalTransformer`, `MultimodalTransformer`, DiffusionGemma and the torchax fallback implement it, and a custom backbone under the joint head implements it too; the head refuses one that does not. `DecisionRunConfig(pretrained=backbone, head=JointShape())` draws one over a fresh backbone, which `backbone` names: a Hugging Face model, not a Laya checkpoint, since a Laya checkpoint trains under its own head. `Decide.from_pretrained` also reads a released joint-head checkpoint (through `Pretrained.load`), a Qwen 3.5 backbone with `joint_head_config.json` and `joint_head.safetensors` beside it, and the backbone's processor, and answers as the release's own model does, images included, which the processor lays out before the state (`tests/test_decision_joint_checkpoint.py` holds the layout, the head and the two together to the release's code, with and without images). Such a release reports an answer's top probability as its confidence, where `systemone` reports Jev's; `replace(decide, confidence=TopProbability())` answers with the top probability. A release fine-tunes like Laya's, its head and layout coming with it. Training pads every row to the layout's `max_len`, and a release's is the 16384 tokens it serves, so set one that fits the data:

A head may instead read the backbone's own answer. A question layout given `labels=Labels()` writes each option as a lettered line, `A. billing`, and ends its row with an answer cue, `Answer:`; `LabelReadout` scores each option as the backbone's own logit for its letter there, so before any training the decision is what the language model would answer. `untied=True` gives each letter a row of its own, drawn from the backbone's, to train. `SlotReadout` is the head of a published slot release, read by its own law. A decision run over a fresh backbone chooses its head by the `head` subcommand: `head:joint-shape` draws the joint schema head, `head:letters` the letter readout over rows a question to a row, lettered by its `labels` (`dew.decision.config.Letters`, up to `count` options, a none-of-the-above option among them), and none Laya's head. `--source.attention full_attention block_bidirectional` loads the backbone reading each of a row's blocks whole, and a fresh head's rows then lie in blocks, as a slot release's noncausal attention lays its own; a joint row lies in no blocks and is refused.

```python
objective = DecisionObjective(Decide.from_pretrained(release, param_dtype="float32"),
                              layout=SegmentLayout.joint_row(max_len=2048))
```

A task loads its weights in the dtype its release stores them, a bfloat16 release's in bfloat16, as it serves them; a run trains the weights it is given as they are, so a run from a release loads them as float32 masters (`param_dtype="float32"`).

Training and validation pack rows first-fit into windows of the layout's `max_len` tokens, each row a segment the backbone and the head read apart from the others, so a step pays for its rows' tokens rather than `max_len` per row and every batch has one shape: a run compiles one step. A window holds as many rows, questions and options as the layout's token costs let `max_len` tokens hold (`Layout.bounds`), and at most the objective's `segments` rows, 16 by default, which the backbone's attention kernel works on a window whether or not they come; the packer closes a window at whichever comes first. A mix of rows shorter than `max_len / 16` tokens fills its windows better with a larger `segments`. The loss is the mean over the batch's scored questions: every scored question in a batch weighs the same, however many tokens its row spends, where a token budget's loss once weighed a question by its batch's budget. `tests/test_decision_packing.py` holds each row of a window to what it decides alone, through Qwen 3.5's Gated DeltaNet and attention.

The loss is a proper scoring rule: its expected value is smallest when the forecast is the true distribution, so it rewards honest probabilities. The rules are `LogLoss`, `Brier`, `Spherical` and `RankedProbability` (for score questions, whose levels are ordered), and they can be added and scaled. `label_smoothing` spreads part of the target over every option. During training a choice's options are reshuffled every time a row is read, so the model cannot learn their positions, and `none_of_the_above=p` adds a "none of the above" option to a share of rows, half of which lose their right answer to it; `none_of_the_above_options=n` draws it only on choices of at least `n` options, three by default, so a yes-or-no choice, which it would change the meaning of, keeps its two. A row the added option would leave past its window, or its options alike under a declared budget, is read as it was admitted instead, and counted under that reason in the run's data counters (`data/declined/<label>/<reason>`) and its summary (`none_of_the_above_declined`). The same rules, with `Accuracy`, `ECE` and `AURC`, score the validation pass.

Other backbones are one line each:

```python
DecisionObjective(Decide.from_pretrained("convaiinnovations/laya", param_dtype="float32"))  # Laya, fully fine-tuned
DecisionObjective(CausalTransformer(vocab_size=50368, num_layers=12, causal=False),
                  tokenizer=HFTokenizer("answerdotai/ModernBERT-base"))       # from scratch
DecisionObjective(Pretrained.load("Qwen/Qwen3-8B").adapt(LoRA(rank=256, modules=("q_proj", "v_proj")), key=0))
```

A looped backbone trains every pass count at once. `pass_weights={"first": 0.1}` weighs the first pass's answers at 0.1 and the last pass's at 0.9, a vector weighs each pass by its own share, and a pass of weight zero runs no exit, so its coda costs the step nothing. A loop whose layers read a time-indexed field (`ResidualReads(..., TimeReads(5, shortcut=True))`) also learns a full jump beside each iterative step, and `refinement=RefinementLoss(0.5, target="endpoints")` regresses the field toward whichever of the first and the last pass's states scores the lower loss on each document, which holds when each microbatch draws its own pass count:

```python
from dew.nn.backbones.decoder_stack import Loop
from dew.nn.pass_rules import ResidualReads, TimeReads
from dew.objectives.refinement import RefinementLoss
from dew.optim import Muon
from dew.training import SampledPasses, TrainerAdvanced

base = Pretrained.load("Qwen/Qwen3.5-4B", text_only=True)
looped = base.with_model(base.model.with_loop(Loop(8, layers=(12, 24), step_norm=False, sampler="spread",
                                                   rule=ResidualReads(6, TimeReads(5, shortcut=True)))),
                         key=0)
objective = DecisionObjective(looped, pass_weights={"first": 0.1},
                              refinement=RefinementLoss(0.5, target="endpoints"))
trainer = Trainer(objective, Muon(), lr=2e-4, split=1, remat="selective",
                  advanced=TrainerAdvanced(sampled_passes=SampledPasses(4.0, 0.5, 8)))
```

The planner reads each step whole where it fits, and otherwise splits the batch before it recomputes anything; `split=1, remat="selective"` keeps the batch whole and recomputes the least short of whole layers that fits instead, which a looped 4B step on 8 GPUs fits at.

A run saves like any other: `Decide.from_run(run)` and `dew.pipeline(run)` rebuild the task from its record, and `decide.save(run)` writes the fitted calibration into it. Runs of one task trained apart from one start (the same held head, or a fresh head drawn from the same trainer key, over the same backbone and layout) average: `Decide.averaged([run_a, run_b], calibrate_on=held_out)` returns the task over the fp32 mean of their weights (`dew.checkpoints.averaged`, which averages any runs of one model), its temperatures refit on the held-out answers, since a calibration belongs to one set of weights. Its `weights` record every run it averaged, so no one run's directory holds it: `averaged.save("runs/averaged")` writes it to a directory of its own as a run, which `Decide.from_run` and `dew.pipeline` load and serve as any run, whatever its layout.

## From a table, on the command line

`recipes/decision/train.py` fine-tunes on BANKING77 by default:

```bash
python recipes/decision/train.py --trainer.epochs 3
```

It starts from Laya's checkpoint, or from `--pretrained Qwen/Qwen3-0.6B --lora.rank 16 --lora.modules q_proj v_proj`. A table of your own is a run file that names its chains, which `dew train` reads. `decisions` reads CSV, JSON, JSONL and parquet files and Hub datasets: each row's `text` is the state, and its `label` the answer to one choice question.

```python
# tickets.py
from dew.config import TrainerConfig
from dew.data import Files
from dew.decision import decisions
from dew.decision.config import DecisionRunConfig

train, held = Files("tickets.csv").holdout(0.1)
run = DecisionRunConfig(data=train.pipe(decisions,
                                        question="team").read("memory").shuffle().repeat().batch(32),
                        validation=held.pipe(decisions, question="team").read("memory").batch(32),
                        trainer=TrainerConfig(epochs=4))
```

```bash
dew train tickets.py
```

A tenth of the rows, by the hash of each, are held out. Validation scores them, and after training they are used to fit the temperatures saved into the run. A memory read takes the options from the whole table's labels; another read needs them given (`options=`) or a store's class names.

## How this relates to Laya

Laya's encoder loads through Dew's ModernBERT family and its head maps onto `DecisionHead`. For the same requests, Dew lays out the same tokens as Laya's own code, and its option logits are within the 2x reference-error rule of Laya's (`tests/test_decision_laya.py`, `tests/reference_error.py`). Laya's inference options are available here as values: per-bucket temperatures, binning, abstention, the parallel option layout and tournaments. Two parts are not. Laya's action head is left out, because its own model card reports that it carries no signal; gate on confidence instead. Laya's router, which picks its English or multilingual checkpoint per request, is shown in `examples/route_decisions.py` and is not built in.
