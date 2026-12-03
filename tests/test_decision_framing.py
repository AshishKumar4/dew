"""A joint row's conversation markup is its backbone's own: the tokenizer's chat template renders the
system message, the user's turn around the state and the schema, and the assistant's opening
(`dew.decision.layout.Framing`), so every markup token is that tokenizer's own special token, with no
other family's markup spelled out as text. A tokenizer with no template frames the row as plain text.
Qwen3.5's template with thinking off writes the release's rows exactly
(tests/test_decision_joint_checkpoint.py::test_the_joint_layout_lays_out_what_the_release_does)."""

from pathlib import Path

import pytest

from dew._records import JSON
from dew.data.text import ByteTokenizer, HFTokenizer
from dew.decision import Choice, Noul
from dew.decision.layout import JOINT_PREFILL, JOINT_SYSTEM, Framing, SegmentLayout, Specials

FIXTURES = Path(__file__).parent / "fixtures"

QUESTIONS = {"pick": Choice("Which one?", ["a", "b", "c"]), "holds": Noul("Does it hold?")}

LOCAL = {"qwen3.5": FIXTURES / "hf" / "qwen38-dense-tiny", "llama4": FIXTURES / "hf" / "llama4-native-tiny"}
"""Tokenizers with a chat template of their own: Qwen3.5's ChatML with a thinking switch, and Llama 4's
headers, which hold no ChatML token."""


CHATML = ("<|im_start|>", "<|im_end|>")


def test_a_framing_reads_a_chat_template_of_its_own_and_its_variables_and_its_record_reloads_them():
    """A framing's own Jinja chat template frames a row in place of the tokenizer's (a base model's,
    which has none, or a templated one's, overridden), its variables reach the template, and the
    layout's record carries both, so a run that reloads its layout frames its rows alike."""
    from dew.data.chat import CONTENT
    from dew.registry import from_record, to_record

    template = ("{% for message in messages %}[{{ message.role }}{{ ' ' + mark if mark else '' }}]"
                "{{ message.content }}{% endfor %}{% if add_generation_prompt %}[reply]{% endif %}")
    templated = HFTokenizer(str(LOCAL["qwen3.5"]), local_files_only=True)
    framing = Framing(chat_template=template, options={"mark": "x"})
    before, after = framing.around(templated)
    direct = templated.tokenizer.apply_chat_template(
        [{"role": "system", "content": JOINT_SYSTEM}, {"role": "user", "content": CONTENT}],
        chat_template=template, mark="x", tokenize=False, add_generation_prompt=True)
    assert isinstance(direct, str) and before + CONTENT + after == direct + JOINT_PREFILL
    assert not any(markup in before + after for markup in CHATML)
    layout = SegmentLayout.joint_row(framing=framing)
    reloaded = from_record(SegmentLayout, to_record(layout, SegmentLayout))
    assert reloaded == layout
    specials = Specials.of(templated)
    rows = [laid.rows(templated, specials, "one two", QUESTIONS) for laid in (reloaded, layout)]
    assert rows[0] == rows[1]


def test_a_framing_refuses_what_it_would_otherwise_leave_unread():
    """A template variable that names one of the template call's own controls, a framing's own
    template over a tokenizer that renders none, and a framing's own template with templates off are
    each refused, rather than overridden or left unread; a template's variables keep their order. Dew's
    own control (thinking) is refused as the framing is made; the renderer's own (its template, its
    keyword arguments), as its tokenizer's renderer declares them, where the framing renders."""
    with pytest.raises(ValueError):
        Framing(options={"enable_thinking": True})
    with pytest.raises(ValueError):
        Framing(chat_template="{{ messages }}", template=False)
    with pytest.raises(ValueError):
        Framing(chat_template="{{ messages }}").around(ByteTokenizer())
    walked = ("{% for message in messages %}{{ message.content }}{% endfor %}"
              "{% for key, value in labels.items() %}<{{ key }}>{% endfor %}")
    from dew.data.chat import CONTENT, framed

    templated = HFTokenizer(str(LOCAL["qwen3.5"]), local_files_only=True)
    for owned in ({"chat_template": "{{ messages }}"}, {"tokenizer_kwargs": {}}):
        framing = Framing(options=owned)
        with pytest.raises(ValueError):
            framing.around(templated)
    with pytest.raises(ValueError):
        framed(templated.tokenizer, JOINT_SYSTEM, where="direct", options={"tokenizer_kwargs": {}})
    rendered = []
    orders: list[dict[str, JSON]] = [{"z": 1, "a": 2}, {"a": 2, "z": 1}]
    for labels in orders:
        before, after = Framing(chat_template=walked, options={"labels": labels}).around(templated)
        direct = templated.tokenizer.apply_chat_template(
            [{"role": "system", "content": JOINT_SYSTEM}, {"role": "user", "content": CONTENT}],
            chat_template=walked, labels=labels, tokenize=False, add_generation_prompt=True)
        assert isinstance(direct, str) and before + CONTENT + after == direct + JOINT_PREFILL
        rendered.append(after)
    assert rendered[0] != rendered[1]
