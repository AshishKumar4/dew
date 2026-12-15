"""The SFT data path (`presets.sft`): conversations rendered through the chat template, each token's
speaker the span each prefix's render gives it, pack their ids beside those speakers, segments and
positions, aligned, numbered where asked."""

from pathlib import Path

import numpy as np
import pytest
from transformers import AutoTokenizer

from dew.batch import DOCUMENTS_FIELD
from dew.data import Files, Loading, presets
from dew.data.chat import ROLES_KEY, Conversation, Role, render_conversation
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.tokens import common_prefix

TOKENIZERS = Path(__file__).resolve().parent / "fixtures" / "tokenizers"
TOKENIZER = TOKENIZERS / "tiny-chat"

SYSTEM = "Be brief."
SHORT = [
    {"role": "user", "content": "What is two plus two?"},
    {"role": "assistant", "content": "Two plus two is four."},
]
MEDIUM = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": "Name a color."},
    {"role": "assistant", "content": "Blue."},
]
LONG = [
    {"role": "user", "content": "Count to three."},
    {"role": "assistant", "content": "One two three."},
    {"role": "user", "content": "Again."},
    {"role": "assistant", "content": "One two three."},
]
# Rendered lengths under the fixture tokenizer: 37, 53 and 72 tokens. The
# exact-bin test below packs them into windows of 96, so a length change
# re-derives its bins and this triple is asserted there, not here.


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(TOKENIZER)


def write_parquet(path, conversations):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"prompt": conversations}), path / "chat.parquet")
    return str(path / "chat.parquet")


def render(tokenizer, conversation):
    return render_conversation(tokenizer, Conversation.parse(conversation), "tiny-chat")


def packed(path, *, window, bins, batch, read="memory", records=None, **settings):
    """The conversations at `path` packed by the sft preset into `window`-token rows, `bins` open, by
    its other `settings`, as a run reads them in batches of `batch`, and validating on the first
    `records` rows they pack, rendered by the fixture tokenizer."""
    def rows(**options):
        return Files(path).pipe(presets.sft, str(TOKENIZER), seq_len=window - 1, bins=bins, **settings,
                                **options)

    order = rows(batch=None).shuffle(0, window=64 if read == "streamed" else None).repeat()
    return compile(order.batch(batch), validation=rows(batch=batch, records=records), read=read,
                   loading=Loading(workers=0))


@pytest.mark.parametrize("read", ["memory", "streamed"])
def test_a_packed_sft_batch_keeps_ids_roles_and_documents_aligned(tmp_path, tokenizer, read):
    """Ids, roles, segment ids and positions pack together, by the memory read's planner or
    Grain's packer as rows stream; the bins hold whole conversations first-fit, padding
    reads segment 0 and role 0; a numbered pack names each row's conversations."""
    window = 96
    path = write_parquet(tmp_path, [SHORT, MEDIUM, LONG])
    rendered = [render(tokenizer, conversation) for conversation in (SHORT, MEDIUM, LONG)]
    assert [len(ids) for ids, _ in rendered] == [37, 53, 72], (
        "the fixture tokenizer changed; re-derive the bins below")
    (a_ids, a_roles), (b_ids, b_roles), (c_ids, c_roles) = rendered

    data = packed(path, window=window, bins=2, batch=2, read=read, records=8, long="chunk")
    assert data.val is not None
    batches = list(data.val(DataPartition()))
    assert len(batches) == 1
    batch = batches[0]

    assert set(batch) == {"text", ROLES_KEY, "text_coordinates"}, (
        "one Coordinates value serves every aligned field")
    assert batch["text"].shape == (2, window)
    assert batch[ROLES_KEY].shape == (2, window)
    assert batch["text"].dtype == np.int32 and batch[ROLES_KEY].dtype == np.int8
    # First fit packs 37 + 53 into the first window and 72 into the second.
    np.testing.assert_array_equal(batch["text"][0], np.concatenate([a_ids, b_ids, np.zeros(6)]))
    np.testing.assert_array_equal(batch[ROLES_KEY][0],
                                  np.concatenate([a_roles, b_roles, np.zeros(6)]))
    np.testing.assert_array_equal(batch["text_coordinates"].segments[0],
                                  [1] * 37 + [2] * 53 + [0] * 6)
    np.testing.assert_array_equal(batch["text_coordinates"].positions[0],
                                  list(range(37)) + list(range(53)) + [0] * 6)
    np.testing.assert_array_equal(batch["text"][1], np.concatenate([c_ids, np.zeros(24)]))
    np.testing.assert_array_equal(batch[ROLES_KEY][1], np.concatenate([c_roles, np.zeros(24)]))
    np.testing.assert_array_equal(batch["text_coordinates"].segments[1], [1] * 72 + [0] * 24)
    np.testing.assert_array_equal(batch["text_coordinates"].positions[1], list(range(72)) + [0] * 24)

    # Numbered (a refinement term's packing), each row names its conversations by their place in the
    # source, a truncating read's as a chunking one's, its rows packed alike.
    named = packed(path, window=window, bins=2, batch=2, read=read, records=8, long="truncate", numbered=True)
    assert named.val is not None
    row_ids = next(iter(named.val(DataPartition())))
    np.testing.assert_array_equal(row_ids["text"], batch["text"])
    assert [[(int(high) << 32) | int(low) for high, low in row if high >= 0]
            for row in np.asarray(row_ids[DOCUMENTS_FIELD])] == [[0, 1], [2]]


ADD = {"type": "function", "function": {"name": "add", "description": "Add two integers.", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}}}}
AGENTIC = [
    {"role": "system", "content": "Use the tools."},
    {"role": "user", "content": "Add 1 and 2, then 3 and 4."},
    {"role": "assistant", "content": None, "reasoning_content": "Two sums, two calls.", "tool_calls": [
        {"id": "call_0", "type": "function", "function": {"name": "add", "arguments": {"a": 1, "b": 2}}},
        {"id": "call_1", "type": "function", "function": {"name": "add", "arguments": {"a": 3, "b": 4}}}]},
    {"role": "tool", "tool_call_id": "call_0", "name": "add", "content": "3"},
    {"role": "tool", "tool_call_id": "call_1", "name": "add", "content": "7"},
    {"role": "assistant", "content": "<think>\nBoth returned.\n</think>\n\nThe sums are 3 and 7."},
    {"role": "user", "content": "Thanks."},
    {"role": "assistant", "content": "You are welcome."},
]
"""A tool loop: an assistant turn of two calls with its reasoning, a run of two tool responses (which a
template may join into one block), a turn whose reasoning is in its content, and a plain exchange."""

TURN_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}<start_of_turn>"
    "{{ 'model' if message.role == 'assistant' else message.role }}\n{{ message.content or '' }}"
    "<end_of_turn>\n{% endfor %}{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}")
"""A turn-delimited template over a SentencePiece-style tokenizer (`turned`), whose first piece alone takes
its leading space marker."""


def turned(native: bool = False):
    """A tokenizer of Metaspace pieces, the first of a text marked (`prepend_scheme="first"`), over
    characters with a few merges and byte fallback, its turns between special tokens (`TURN_TEMPLATE`);
    where `native`, one whose own chat encoding is not its rendered text's (as Mistral's common backend
    encodes a chat natively): an unknown token before the text's ids."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    class Native(PreTrainedTokenizerFast):
        def apply_chat_template(self, conversation, *arguments, tokenize=True, **keywords):
            text = super().apply_chat_template(conversation, *arguments, tokenize=False, **keywords)
            if not tokenize:
                return text
            return [self.unk_token_id, *self(text, add_special_tokens=False)["input_ids"]]

    special = ["<unk>", "<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>"]
    spellings = [*special, *(f"<0x{byte:02X}>" for byte in range(256)), "\u2581",
                 *(chr(code) for code in range(33, 127))]
    merges = [("\u2581", "a"), ("e", "r"), ("\u2581", "t"), ("o", "n")]
    spellings += [first + second for first, second in merges]
    backend = Tokenizer(models.BPE({spelling: at for at, spelling in enumerate(spellings)}, merges,
                                   byte_fallback=True, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="first")
    tokenizer = (Native if native else PreTrainedTokenizerFast)(
        tokenizer_object=backend, bos_token="<bos>", eos_token="<eos>", unk_token="<unk>",
        additional_special_tokens=["<start_of_turn>", "<end_of_turn>"])
    tokenizer.chat_template = TURN_TEMPLATE
    return tokenizer


def prefix_rendered(tokenizer, conversation, tools, thinking):
    """Each token's speaker as each turn's span is stated (`render_conversation`), every prefix's render
    tokenized whole by the template call itself; None where a turn's spans refuse the conversation."""
    parsed = Conversation.parse(conversation, tools)
    rows = parsed.text_rows("reference")

    def ids(count, *, prompt):
        return tokenizer.apply_chat_template(
            rows[:count], tools=[dict(tool) for tool in parsed.tools] or None, tokenize=True,
            return_dict=False, add_generation_prompt=prompt,
            **({} if thinking is None else {"enable_thinking": thinking}))

    full = ids(len(rows), prompt=False)
    roles, agreed = np.zeros(len(full), np.int8), 0
    for index, message in enumerate(parsed.messages):
        following = ids(index + 1, prompt=False)
        if message.role is Role.ASSISTANT:
            prefix = ids(index, prompt=True)
            if full[:len(prefix)] != prefix or len(prefix) < agreed or full[:len(following)] != following:
                return None
            start, end = len(prefix), len(following)
        else:
            start, end = agreed, common_prefix(following, full)
            if end <= agreed:
                return None
        roles[start:end] = message.role.value
        agreed = end
    return full, roles


CASES = [*(pytest.param("tiny-chat", thinking, id=f"tiny-chat-{thinking}")
           for thinking in (None, True, False)),
         *(pytest.param(name, None, id=name) for name in ("tiny-tools", "turned", "native"))]


@pytest.mark.parametrize(("name", "thinking"), CASES)
def test_a_conversations_speakers_are_the_spans_each_prefixs_render_gives_them(name, thinking):
    """Rendered once (`render_conversation`), a conversation's ids and speakers are those each prefix's
    whole tokenization gives, bit for bit, or it is refused where that tokenization refuses it: over
    ChatML templates and a turn-delimited one over SentencePiece-style pieces, a reasoning template
    with thinking on, off or its default, a tool loop whose tool responses one template joins, and a
    tokenizer that encodes a chat its own way, not as its rendered text."""
    tokenizer = (turned(native=name == "native") if name in ("turned", "native")
                 else AutoTokenizer.from_pretrained(TOKENIZERS / name))
    for conversation, tools in ((SHORT, None), (MEDIUM, None), (LONG, None), (AGENTIC, [ADD])):
        expected = prefix_rendered(tokenizer, conversation, tools, thinking)
        parsed = Conversation.parse(conversation, tools)
        if expected is None:
            with pytest.raises(ValueError):
                render_conversation(tokenizer, parsed, name, thinking)
            continue
        ids, roles = render_conversation(tokenizer, parsed, name, thinking)
        assert ids.tolist() == expected[0] and roles.tolist() == expected[1].tolist(), conversation



def sorting_template(dropping: bool) -> str:
    """`TURN_TEMPLATE` rendering each run of consecutive tool responses sorted by `tool_call_id`, as Qwen
    4's does; where `dropping`, one response of each `tool_call_id` alone."""
    run = "run.items|sort(attribute='tool_call_id')" + (
        "|unique(attribute='tool_call_id')" if dropping else "")
    return (
        "{{ bos_token }}{% for message in messages %}{% if message.role != 'tool' %}<start_of_turn>"
        "{{ 'model' if message.role == 'assistant' else message.role }}\n{{ message.content or '' }}"
        "<end_of_turn>\n{% elif loop.first or loop.previtem.role != 'tool' %}"
        "{% set run = namespace(items=[], open=true) %}{% for later in messages[loop.index0:] %}"
        "{% if later.role != 'tool' %}{% set run.open = false %}{% endif %}"
        "{% if run.open %}{% set run.items = run.items + [later] %}{% endif %}{% endfor %}"
        "{% for tool in " + run + " %}<start_of_turn>tool\n{{ tool.content }}<end_of_turn>\n{% endfor %}"
        "{% endif %}{% endfor %}{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}")


def tool_run(*ids: str) -> list[dict]:
    """A tool loop whose responses, to calls named `ids` in that order, each answer their call's name."""
    calls = [{"id": name, "type": "function", "function": {"name": "add", "arguments": {"a": 1, "b": 2}}}
             for name in ids]
    return [{"role": "user", "content": "Add them all."},
            {"role": "assistant", "content": None, "tool_calls": calls},
            *({"role": "tool", "tool_call_id": name, "name": "add", "content": f"sum {at} of {name}"}
              for at, name in enumerate(ids)),
            {"role": "assistant", "content": "All summed."}, {"role": "user", "content": "Thanks."}]


@pytest.mark.parametrize("native", [False, True], ids=["templated", "native"])
def test_a_tool_run_its_template_reorders_speaks_as_the_run_in_its_rendered_order(native):
    """A run of tool responses whose template sorts it by `tool_call_id` (Qwen 4's; a member's own prefix
    then renders the run apart from the whole) is rendered (`render_conversation`) as the same run given in
    that order: ids and speakers bit for bit, each prefix's render the reference; one that drops a member
    of its run (renders one response of a `tool_call_id`) is refused, naming the member it drops."""
    tokenizer = turned(native=native)
    tokenizer.chat_template = sorting_template(dropping=False)
    given, ordered = tool_run("call_b", "call_c", "call_a"), tool_run("call_b", "call_c", "call_a")
    ordered[2:5] = sorted(ordered[2:5], key=lambda message: message["tool_call_id"])
    expected = prefix_rendered(tokenizer, ordered, [ADD], None)
    assert expected is not None
    ids, roles = render_conversation(tokenizer, Conversation.parse(given, [ADD]), "sorting", None)
    assert ids.tolist() == expected[0] and roles.tolist() == expected[1].tolist()

    tokenizer.chat_template = sorting_template(dropping=True)
    with pytest.raises(ValueError, match=r"renders message 4 \(tool\) to no tokens"):
        render_conversation(tokenizer, Conversation.parse(tool_run("call_b", "call_a", "call_b"), [ADD]),
                            "dropping", None)


@pytest.mark.parametrize("thinking", [None, True, False])
def test_a_rows_enable_thinking_is_its_reasoning_templates_thinking(thinking):
    """A row of conversations stating "enable_thinking" (`RenderChat`) renders as its template renders it
    with thinking so (`render_conversation`), refused where that render refuses it, and the column goes
    with the conversation it rendered; a row stating none renders at the template's default (the column
    was read by no render and kept beside its ids)."""
    from dew.data.chat import RenderChat

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    row = {"messages": SHORT, **({} if thinking is None else {"enable_thinking": thinking})}
    try:
        ids, roles = render_conversation(tokenizer, Conversation.parse(SHORT), str(TOKENIZER), thinking)
    except ValueError:
        with pytest.raises(ValueError):
            RenderChat(str(TOKENIZER)).map(row)
        return
    rendered = RenderChat(str(TOKENIZER)).map(row)
    assert sorted(rendered) == ["text", ROLES_KEY], sorted(rendered)
    assert rendered["text"].tolist() == ids.tolist() and rendered[ROLES_KEY].tolist() == roles.tolist()

@pytest.mark.parametrize("tools", [None, [ADD]], ids=["plain", "tools"])
def test_a_system_turn_before_any_user_query_spans_its_own_block(tools):
    """Under a template that refuses a conversation naming no user query yet (Qwen 3.8's), one opening on a
    system message renders: the system's tokens are its block (the template's instructions and the tools
    in it), and the user's are its turn from the token that opens it."""
    qwen = AutoTokenizer.from_pretrained(TOKENIZERS.parent / "hf" / "qwen38-dense-tiny")
    whole = qwen.apply_chat_template(MEDIUM, tools=tools, tokenize=False)
    ids, roles = render_conversation(qwen, Conversation.parse(MEDIUM, tools), "qwen38")
    opened, answered = whole.index("<|im_start|>user"), whole.index("<|im_start|>assistant")
    assert ids.tolist() == qwen(whole, add_special_tokens=False)["input_ids"]
    assert {role: qwen.decode(ids[roles == role.value]) for role in (Role.SYSTEM, Role.USER)} == {
        Role.SYSTEM: whole[:opened], Role.USER: whole[opened:answered]}


def test_a_long_conversation_tokenizes_about_its_own_text_once(tokenizer, monkeypatch):
    """A conversation of forty exchanges tokenizes less than twice its whole render's text, where
    tokenizing every prefix's render whole reads its text about sixty times over, in a call for the whole
    and one for the header every assistant turn opens on beside it: a prefix that ends where the whole's
    next special token begins is the whole's ids up to it."""
    conversation = [{"role": "system", "content": SYSTEM}, *(turn for at in range(40) for turn in (
        {"role": "user", "content": f"What is {at} plus {at}?"},
        {"role": "assistant", "content": f"{at} plus {at} is {2 * at}."}))]
    whole = tokenizer.apply_chat_template(conversation, tokenize=False)
    read, call = [], type(tokenizer).__call__

    def counted(self, text, *arguments, **keywords):
        read.append(len(text))
        return call(self, text, *arguments, **keywords)

    monkeypatch.setattr(type(tokenizer), "__call__", counted)
    render(tokenizer, conversation)
    assert sum(read) < 2 * len(whole) and len(read) <= 2, (sum(read), len(whole), len(read))
