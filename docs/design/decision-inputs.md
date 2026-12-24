# Decision inputs: layouts as segments, conditioning as streams

Design record, 2026-10-23.

## 1. A layout is data: segments

A row is an ordered tuple of segments and a row budget (`max_len`), each segment a frozen dataclass that renders one part of a request: fixed text (`Text`), a special token (`Special`), the request's images (`Media`), the state (`State`: its rendering, which end a cut keeps, `keep`, and its own cap, `max_tokens`), every question (`Schema`, a joint row's), and one question's instructions, option lines and answer cue (`Instructions`, `OptionLines`, `AnswerCue`, a question row's). A packed joint row (`SegmentLayout.packed`) writes every question of the request with those question segments in place of a schema, each question read under labels at its own cue (`Laid.readout`), the parts before and after the questions written once, a summary of the request among them (`RequestSummary`); in blocks it splits at each question (`split="each"`). The segments and their fields are `dew.decision.layout`'s (`RowSegment`); each layout refuses the parts it has none of. A schema is never cut, and the state takes what the row's other parts leave of `max_len`. A row may hold the state more than once: each copy is a `State` of its own budget (`max_tokens`, or a joint layout's `max_state_tokens`) and cut rule (`keep`), a copy kept whole takes its tokens first, and the copies that cut share what remains max-min within one token, as any row's segments share its room (`dew.data.tokens.share_tokens`: each at most what it holds and its cap, a floor's remainder to the later in ascending order of want, none left over while a copy wants more), each cut from the whole state by its own rule. A question row's copies each render as their own `render` says, as a packed joint row's do; a joint row's render compact.

A layout is either joint (every question in one row) or per question (one row a question, the schema segment rendering that question alone). Its record is its segment tuple, each segment a frozen dataclass, recorded and rebuilt by its import path through `dew.registry`'s typed records (`to_record`, `from_record`), with no closed registry. A composition a user writes reloads as written.

Built: the three classes are three configurations of one segment layout, rendered by one path (`rows` groups a request's questions, `_written` writes each group by its segments). Its proof was each configuration laying out the rows its class laid out byte for byte, against the three classes before they went, over 55 configurations; what holds it now is behaviour over the same configurations, states and questions (a row fits or is refused, each question's span its instructions, each option's its marker or labelled line in slot order, the state's cut counted, a joint row's under its cap, declared budgets counted as the tokens they remove), and a position main saved under each class resuming exactly under the segment layout it is now.

## 2. A segment goes to a stream

Each segment names its stream (`Schema.stream`, `Instructions.stream`): `"row"`, the row the backbone reads; `"context"`, the row's context, which the backbone reads in a pass of its own and its cross-attention layers read beside the row; or a stream of the row of its own name, in the row's own pass under the layout's `Reads` (§2a). A conditioning stream is an ordinary `dew.inputs.Condition`: an encoder over a batch field. The decision's data writes that field from the segments routed to the stream. The backbone itself is one such encoder: it embeds the stream's tokens with its own table, as the context does today, or runs its own forward over them (a second pass). The model's cross-attention layers read the stream's encoded sequence as their context (`CONTEXT`, `CONTEXT_LENGTHS`).

Built: a decision's context is an ordinary `Condition` of its objective's `InputSpec` (`DecisionObjective.inputs`, `DecisionModel.context_condition`), its encoder the backbone's own (`context_encoder`: its token table, or its own pass, as a schema in context always is) or any `ConditionEncoder` a run configures (`--context.text`, as a diffusion run's text condition; its tokenization the context's, its states read at its width, its weights the model's `context` module, each packed row's context encoded alone), each encoded through the one dispatch (`encode_conditions`) and counted by its work (`conditioning_flops`). A row whose schema is its context reads its example's or request's own context after the schema, in the schema's stream: the schema whole, its spans where it laid them, and the context's first tokens in the room the schema leaves under `context_length`; a context cut there is reported, the rows cut and the tokens dropped, in the run's data report (`data/cut/<corpus>/context`, `data/cut_removed/<corpus>/context`) and a server's usage, as every other cut is.

So today's `Example.context` is one segment, `State`-like over the example's context, routed to a stream the token table encodes. "The schema on a separate path" is a `Schema` segment routed to a stream the backbone encodes. Neither needs code of its own. Packing places every stream of a row together: a window holds rows while both its tokens (`max_len`) and its contexts (the objective's `context_window`, `max_len` or one row's `context_length` where that is longer) hold them, each row's context end to end after the rows before it (`context_segments`), each question carrying the row the packer placed it in (`question_rows`), and each span moved by its row's start along the stream it indexes: its tokens, or its context where the schema is the context. A row's tokens attend to its own context alone, and the backbone's pass over the contexts reads each as a document of its own.

- **One backbone.** The backbone as a stream encoder is `dew.nn.cross_attention.encode_context`, which any model with cross-attention layers takes (`ContextEncoder`: its token table or its own pass), and holds no parameters of its own: it references the model's variables, its LoRA factors included where the model is adapted, and calls the model's public `hidden_states` with no conditioning, so a stream never reads itself. One optimizer update moves both passes; a save stores one backbone. A stream's own adapter waits for an experiment that needs it.
- **Gradients.** A stream whose encoder trains nothing (a frozen trunk with no adapter) runs under `stop_gradient`: its backward would be pure cost.
- **Work.** FLOPs count every pass: the main forward; each stream's encoder, a forward alone where it trains nothing and `frozen_training_flops` where gradients flow through it; and the cross-attention blocks over each stream's real tokens.
- **Budget.** A stream's token budget is at most its cross-attention's `context_length`; a layout whose stream budget exceeds it is refused when it is built.
- **Serving.** A task's `admit` runs a stream's encoder once per request and hands its embeddings to the existing context path (the request's digest salt, slot-resident keys and values), so the `Server` never calls the model outside its programs.

## 2a. A row's own streams, in one pass

A segment may name a stream of the row itself rather than a conditioning stream: `Schema(stream="schema")`,
`Instructions(stream="question")`, its option lines following their instructions. The row's tokens stand in
streams, `"row"` and each one its segments name, and the layout's `reads` (`Reads`) is a table of
`(reader, read, how)`: a token of `reader` attends to the tokens of `read` (`"self"`, its own stream), all of
them (`"whole"`) or those up to itself (`"causal"`); a pair the table omits reads none, and every stream
reads itself. Two streams in one pass, the state reading the schema though the schema follows it
and the schema reading itself alone, are
`Reads((("row", "self", "causal"), ("row", "schema", "whole"), ("schema", "self", "causal")))`. A row with
no stream segments stands in the row's one stream, which a one-entry table reads.

- **Lowering.** The layout lowers its table over its streams (`Layout.attention`: per stream, how it reads
  itself and each stream) and the most runs of one stream a row lays (`fragment_count`). Each token's
  stream rides the batch (`Encoded.streams`, `DecisionInputs.streams`), and the model turns them into each
  token's key runs over its own document (`stream_runs`), passed as the backbone's `attention_key_runs`:
  no `[B, L, L]` mask, and packing keeps each row's runs within its document.
- **Positions.** A row's positions run along it as it lays its tokens, whatever its streams.
- **Refusals.** A row's reads take the place of blocks and parallel options, which set what a token reads
  otherwise, and of images, whose tokens read each other whole; a layout naming a stream with no reads, or
  reads naming a stream its segments do not lay, is refused when it is built.
- **Runs.** A run states its reads on the command line (`--rows.reads`, a `Reads` record) beside its
  `--rows.segments` (`RowBudgets`), and its saved task records them with its layout, so the task loaded from the run reads
  its rows as it trained; a layout field added after runs were saved keeps their data identity until a run
  sets it (`dew._records.ADDED`).

## 2b. A request's questions over one state

A question's own row holds the request's state, so a request of `q` questions over a state of `S` tokens
laid out a row a question reads `q·S` of state. A question layout asks a request's questions over one
copy instead (`SegmentLayout.shared_state`: as many as a row holds where None, at most `n`, a row a
question at 1): what each question's own row writes before its question, the state there, once, and each
question's own part after it (`dew.decision.shared_state`).

- **Reading.** The row's forks (`dew.layout.Forks`, `Encoded.forked`): the shared part is a document, and
  each question's own part a document continuing it. Attention reads the shared part whole and the
  question's own part causally, and a recurrent layer starts each question from the state the shared part
  leaves, its conv after the shared part's last tokens (the backbone's forks, below the decision layer).
  Rows in blocks (`SegmentLayout.blocks`) share the blocks that end before the question's own, the header
  in front of a question being its block's; each question's own part is a block of its own, read whole.
- **Positions.** Each question's part keeps the positions its own row lays it at, from the shared part's
  end (`Encoded.positions`), so it decides as its own row does: the tests hold this to check 1 against each
  question's own row, scoring and training.
- **Splits.** Questions join the first row that holds the same shared part and has room for their part
  within `max_len`; a request that outgrows a row takes several, each repeating the state, and a question
  whose own row cuts the state keeps a row of its own.
- **When.** A row whose tokens read otherwise (parallel options, one block of the whole row, a row's own
  reads, a question written to its context or before its state) is a row a question; so is a row a head reads
  across its questions (`Head.reads_apart`, `Head.one_question`) or a backbone would not compute as its own
  rows (`ForkedCalls`: block routing, an expert capacity, a mixer that reads no forks, an exit gate pooling a
  row, dropout in a training step), as `shared_for` derives it for a run and a task. Rows in blocks that state
  no sharing train a question a row, and a task serves them over one state. A layout asking several questions
  a row explicitly where its rows read otherwise is refused.
- **Across requests.** The shared part reads nothing of a question, so a scoring pass lays the rows of any
  requests over one shared part as one row (`dew.decision.shared_state.joined`), where a window holds them
  and no confidence exit stops the pass's rows apart. A server given `kept_parts` keeps the backbone's decode
  cache after a shared part, each pass of a loop its own, and scores later requests' questions as documents
  continuing it (`dew.decision.kept_parts`), under the weights that computed it alone.

## 3. The head reads the main pass

The joint head separates what it pools from what it attends to (`JointSchemaHead.__call__`). Question and option spans give its queries (`span_means`). The row's normed states are the memory its routing and field layers read, and the row's last token is the readout.

With the schema in the main row nothing changes. With the schema on a stream, the spans index the stream's final-normed states, the same norm as the main pass's: the stream's encoder returns per-token states. The memory and the readout stay the main pass's states, which read the stream through cross-attention. Each prediction then depends on the main row's input, conditioned on the schema, and never on the schema alone. The head takes the spans' source as an input (`main` or a stream name) rather than assuming the row.

## 4. What a user writes

```python
from dew.decision import Schema, SegmentLayout, State, Text
from dew.decision.layout import Reads

layout = SegmentLayout.joint_row(max_len=4096, segments=(
    Text(SYSTEM), Schema(), State(keep="end"), Text(ASSISTANT)))  # schema before state

layout = SegmentLayout.joint_row(max_len=4096, segments=(
    Text(SYSTEM), State(keep="end"), Text(ASSISTANT),
    Schema(stream="context")))  # the schema read through cross-attention, its own pass

layout = SegmentLayout.joint_row(max_len=4096, segments=(
    Text(SYSTEM), State(keep="end"), Schema(stream="schema"), Text(ASSISTANT)),
    reads=Reads((("row", "self", "causal"), ("row", "schema", "whole"), ("schema", "self", "causal"))))
# the schema a stream of the row's own, read whole by the state in one pass (§2a)
```

On the command line it is the same record: a decision run's `--rows.segments ...` and `--rows.reads ...` (`DecisionRunConfig.rows`). The decision guide shows both variants on one table, trained and served with no Dew change.

## Seams, invariants, rejected alternatives

- **One owner of a row's tokens:** the segment pass. `Encoding`, `Decide._encoded` and `bounds` all read rows through it, so training and serving lay rows out alike, as they do today.
- **Spans are positions in their stream.** Each row records whether its spans index its context (`Encoded.spans_in_context`), and a packed window moves them by the row's start along that stream. Laya's head, which reads its spans in the row, refuses spans in the context (TypeError); the joint head refuses spans in a stream it is not handed (ValueError).
- **Rejected: a fourth layout class** (schema first, or a separate schema): each new arrangement would be another class and another registry entry.
- **Rejected: schema-specific conditioning code.** A stream is a `Condition`, so the schema, a context and an image tower's sequence compose the same way.
