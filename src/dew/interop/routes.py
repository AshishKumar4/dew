"""How `Pretrained.load` reads a source, decided on its config alone before any weight downloads
(`source_route`): a registered decoder family's, a media wrapper's, DiffusionGemma's, an unregistered
decoder a registered family's convention computes (tier 2) or transformers' own forward (tier 3)."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from dew import _records
from dew.interop import decoder_parts, hf_decoders as decoders, mamba2, sources, unread, verify
from dew.interop.codecs import SourceQuantization, source_quantization

if TYPE_CHECKING:
    from dew.interop.torchax_fallback import TorchAdmission


@dataclasses.dataclass(frozen=True)
class DecoderRoute:
    """A registered decoder family's source, `record` its translated config."""

    record: decoder_parts.DecoderFields


@dataclasses.dataclass(frozen=True)
class WrapperRoute:
    """A media wrapper's source, `wrapper` its translated config."""

    wrapper: decoder_parts.WrapperFields


@dataclasses.dataclass(frozen=True)
class DiffusionGemmaRoute:
    """DiffusionGemma's source, read by `dew.interop.diffusion_gemma`."""


@dataclasses.dataclass(frozen=True)
class VerifiedRoute:
    """An unregistered decoder read through a registered family's convention, `verified` the mapping
    transformers' class checked (tier 2, `dew.interop.verify`)."""

    verified: verify.VerifiedMapping


@dataclasses.dataclass(frozen=True)
class TorchRoute:
    """An unregistered causal LM no registered convention computes, run as transformers' own forward
    by torchax (tier 3, `dew.interop.torchax_fallback`), `admitted` the decision that it runs."""

    admitted: TorchAdmission


type SourceRoute = DecoderRoute | WrapperRoute | DiffusionGemmaRoute | VerifiedRoute | TorchRoute
"""How `Pretrained.load` reads a source, decided on its config alone before any weight downloads
(`source_route`): each case carries what its reader reads."""


def decoder_binding(config: Mapping[str, object], route: SourceRoute, tensors: Mapping[str, unread.Stored],
                    codec: SourceQuantization | None, *, headers: bool = False
                    ) -> decoders.DecoderBinding | decoder_parts.WrapperFields | None:
    """Resolve decoder names once, before choosing stored planes or comparing aliases.
    A verified decoder assembles its family over the names seen after decoding.
    """
    match route:
        case DecoderRoute(record=record):
            family = decoders.family_entry(_records.text(config["model_type"], "model_type"))
            return decoders.DecoderBinding(family, record)
        case WrapperRoute(wrapper=wrapper):
            return wrapper
        case VerifiedRoute(verified=verified):
            names = tensors.keys() if codec is None else codec.tensor_names(tensors)
            family = verified.entry(config, names)
            fields = verified.record(config, family) if headers else verified.translate(config, names, family)
            return decoders.DecoderBinding(family, fields)
        case _:
            return None


def source_route(config: Mapping[str, object], *,
                 verified: Callable[..., verify.VerifiedMapping | verify.Unmapped] = verify.verify_mapping,
                 admitted: Callable[[verify.Unmapped], TorchAdmission] | None = None,
                 qualified: Callable[[Mapping[str, object], verify.ProbeUnavailable], TorchAdmission]
                 | None = None,
                 remote: Path | None = None, pinned: sources.SourceReference | None = None) -> SourceRoute:
    """The route `Pretrained.load` reads `config`'s source by, or the refusal it raises for it, on the
    config alone: a storage format the codecs cannot decode, a registered family's or wrapper's own
    refusal of the config, a speculative drafter of any model_type (`decoder_parts.DrafterRefused`),
    or an unregistered model_type no registered family's convention computes and tier 3 does not run
    (`torchax_fallback.admitted`; tier 3 reads float weights only), or whose shrunken probe cannot run
    and tier 3 does not qualify on its full config (`torchax_fallback.qualified`).
    `verified` checks an unregistered decoder against transformers (`verify.verify_mapping`), and
    `admitted` decides whether tier 3 runs one it leaves unmapped (`torchax_fallback.admitted` when
    None), and `qualified` whether it runs one whose probe cannot run (`torchax_fallback.qualified` when
    None); a census over many configs passes a memo of each. `remote` is the repository whose own
    modeling code the load opted into running (`trust_remote_code`), and `pinned` the repository, Hub
    commit and folder it was fetched at, which a verification of that code is recorded under."""
    source_quantization(config)
    decoder_parts.refuse_drafter(config)
    if (route := native_route(config)) is not None:
        return route
    try:
        verdict = verified(config) if remote is None else verified(config, remote=remote, pinned=pinned)
    except verify.ProbeUnavailable as unavailable:
        # No shrunken model runs: tier 3 qualifies the source on its full config, no weights read.
        from dew.interop import torchax_fallback

        torchax_fallback.refuse_quantized(config)
        qualify = torchax_fallback.qualified if qualified is None else qualified
        return TorchRoute(qualify(config, unavailable))
    match verdict:
        case verify.VerifiedMapping() as mapping:
            return VerifiedRoute(mapping)
        case verify.Unmapped() as unmapped:
            from dew.interop import torchax_fallback

            torchax_fallback.refuse_quantized(config)
            return TorchRoute((admitted or torchax_fallback.admitted)(unmapped))


def native_route(config: Mapping[str, object]) -> DecoderRoute | WrapperRoute | DiffusionGemmaRoute | None:
    """The route of a source Dew translates itself, on its config alone: DiffusionGemma, a media wrapper
    or a registered decoder family; None for an unregistered model_type (tiers 2 and 3)."""
    family = config.get("model_type")
    if family == "diffusion_gemma":
        return DiffusionGemmaRoute()
    if media_wrapper(config):
        return WrapperRoute(decoders.translate_wrapper_config(config))
    if isinstance(family, str) and family not in decoders.families():
        return None
    return DecoderRoute(decoders.translate_config(config))


def lazy_route(config: Mapping[str, object], route: SourceRoute | None = None) -> DecoderRoute | WrapperRoute:
    """The route of a source read one tensor at a time (`native_backbone`): an unquantized registered
    decoder or its media wrapper, of a family whose preparation leaves its tensors as they are stored, or
    splits a packed one into views of it (`Packed.viewed`); `route` the one a load resolved where it takes
    part of the source (a bundle's text decoder, `routed_source`'s text_only), else the source's own.
    Any other source is refused on its config, before any weight is read or any verification runs. A
    residual-read loop stated beside its decoder's fields routes the decoder it repeats (`loop_release`)."""
    from dew.interop import loop_release

    config = loop_release.without_section(config)
    if source_quantization(config) is not None:
        raise ValueError("a lazy read takes unquantized safetensors; a whole-model codec is not bounded")
    decoder_parts.refuse_drafter(config)
    match native_route(config) if route is None else route:
        case DecoderRoute() | WrapperRoute() as route:
            text = _records.text(route.wrapper["text_model_type"] if isinstance(route, WrapperRoute)
                                 else config["model_type"], "model_type")
            entry = decoders.family_entry(text)
            # A packed tensor split into views of itself stays unread until a row is placed; a preparation,
            # or parts interleaved in runs, copies it at translation.
            if (entry.prepare is not decoder_parts.DecoderFamily.prepare
                    or not all(packing.viewed for packing in entry.packed)):
                raise ValueError(f"a lazy read takes a family whose tensors translate as they are stored or "
                                 f"split into views of themselves; {text}'s preparation or interleaved "
                                 f"packing copies checkpoint weights")
            return route
        case _:
            raise ValueError(f"a lazy read takes a registered native decoder or its media wrapper, not "
                             f"{config.get('model_type')!r}")


def media_wrapper(config: Mapping[str, object]) -> bool:
    """Whether a source is a media wrapper: its decoder under text_config, or a bundle its decoder
    family reads whole (`DecoderFamily.wrapper`, `decoders.bundles`), its decoder at its root or nested.

    Where its model_type is a registered decoder family, the text half is
    the model unless the family reads its media bundle whole. DiffusionGemma
    nests its text config too.
    """
    family = config.get("model_type")
    return family != "diffusion_gemma" and (decoders.bundles(config) if family in decoders.families()
                                            else decoders.carries_text(config))


def with_overrides(config: Mapping[str, object],
                   overrides: Mapping[str, object] | None) -> Mapping[str, object]:
    """`config` with `overrides`, a `modeling_overrides` record, over the source's own: each attention
    kind it names takes its mode, the others keep the source's. The decoder translation reads and
    checks the result (`decoder_parts.modeling_overrides`), and a composite's description what it
    derives from it (`SourceKind.describe`)."""
    if overrides is None:
        return config
    own = _records.record(config.get("modeling_overrides", {}), "modeling_overrides")
    given = _records.record(overrides, "modeling_overrides")
    merged = {**own, **given}
    if "attention" in own and "attention" in given:
        merged["attention"] = {**_records.record(own["attention"], "modeling_overrides.attention"),
                               **_records.record(given["attention"], "modeling_overrides.attention")}
    return {**config, "modeling_overrides": merged}


def unread_overrides(overrides: Mapping[str, object] | None, route: str) -> None:
    """Refuse `overrides` on a route whose model no override reaches, rather than load without them."""
    if overrides is not None:
        raise ValueError(f"modeling_overrides reach a model Dew translates; {route} reads none")


class RoutedSource(NamedTuple):
    """A native source's config, its route and its wrapper fields where a wrapper's language model is
    taken alone (`routed_source`), and then the release's own config, whose lineage the load records
    (`decoders.ReleaseRecord.lineage`); `released` None where the config is the release's."""

    config: Mapping[str, object]
    route: SourceRoute
    language: decoder_parts.WrapperFields | None
    released: Mapping[str, object] | None
    loop: Mapping[str, object] | None = None
    """The residual-read loop its decoder's section states (`loop_release.section`), which the config
    routed holds none of: its family reads the decoder the loop repeats; None where it states none."""


def routed_source(config: Mapping[str, object], *, remote: Path | None,
                  pinned: sources.SourceReference | None, text_only: bool,
                  overrides: Mapping[str, object] | None, prediction_depths: int | None = None,
                  inventory: Callable[[], Collection[str] | None] = lambda: None,
                  folders: Callable[[Mapping[str, object]], Mapping[str, object]] = lambda config: config
                  ) -> RoutedSource:
    """Choose a route from the published config before downloading weights. `folders` supplies
    component configs and `inventory` the names needed to resolve quantized selection patterns.
    A text-only load derives its view after applying the requested depth and attention settings."""
    from dew.interop import loop_release

    # A residual-read loop stated beside its decoder's fields is the extension's (`loop_release`): the family
    # routes the decoder it repeats.
    loop = loop_release.decoder_section(config).get(loop_release.SECTION)
    config = loop_release.without_section(config)
    # Verify the publication before deriving any runtime view. Keep its identity for lineage;
    # a modified view is a checkpoint of the registered family, not another verified release.
    original = config
    if overrides or prediction_depths is not None:
        config = decoders.release_view(config)
    released = original if config is not original else None
    if mamba2.is_mamba_ssm(config):
        config = mamba2.config_from_mamba_ssm(config)
    config = folders(with_overrides(config, overrides or None))
    if prediction_depths is not None:
        config = _kept_depths(config, prediction_depths)
    route = source_route(config, remote=remote, pinned=pinned)
    language = route.wrapper if text_only and isinstance(route, WrapperRoute) else None
    if language is not None and decoders.bundles(config):
        # A bundle its own family reads whole: its family's decoder, as its text checkpoint states it
        # (`bundle_text_config`), over the source's own tensors, the towers' retained by name and written
        # back with the config that names them (Kimi K2.5's under `language_model.`, MiMo-V2.6's at the
        # root).
        route = DecoderRoute(decoders.translate_config(decoders.bundle_text_config(config)))
        language = None
    elif language is not None:
        # The language model's config as its decoder reads it (`decoders.decoder_config`), a quantized
        # wrapper's module selection renamed with its tensors; the release's own kept for its lineage
        # (row 15675: a verified lineage's release names one, its language model's view none).
        released = original
        config = decoders.decoder_config(config, inventory, language)
        route = source_route(config, remote=remote, pinned=pinned)
    elif isinstance(route, WrapperRoute):
        # Before any weight downloads, as the routing of the wrapper's names would (`_wrapper_sources`).
        decoders.refuse_unported(route.wrapper)
    elif text_only and isinstance(route, DiffusionGemmaRoute):
        raise ValueError(decoders.WHOLE_DECODER)
    if isinstance(route, TorchRoute | DiffusionGemmaRoute):
        unread_overrides(overrides, "the transformers forward" if isinstance(route, TorchRoute)
                         else "a diffusion Gemma's text tower")
    return RoutedSource(config, route, language, released,
                        None if loop is None else _records.record(loop, loop_release.SECTION))


def _scopes(config: dict) -> list[dict]:
    """The scopes a decoder's fields are stated in: `config`'s top, then its `text_config` if any."""
    text = config.get("text_config")
    return [config, *([text] if isinstance(text, dict) else [])]


def _kept_depths(config: Mapping[str, object], kept: int) -> dict:
    """`config` as the config of a checkpoint holding its first `kept` prediction depths alone: each of
    its scopes (its top, its `text_config`) as its family keeps them (`DecoderFamily.kept_depths`: its
    own count fields at most `kept`, a DSpark drafter whole or not at all), a wrapper's text by the type
    the wrapper declares for it (`typed_part`), else by the wrapper's family; a scope no
    decoder family reads holds no depths a load builds. A load reads, builds and saves the source this
    config states (`Pretrained.load(prediction_depths=)`)."""
    written = copy.deepcopy(dict(config))
    families = decoders.families()

    def family_of(scope: Mapping[str, object]):
        model_type = scope.get("model_type")
        return families.get(model_type) if isinstance(model_type, str) else None

    top = family_of(written)
    for scope in _scopes(written):
        # A wrapper's text config typed as the wrapper declares it where it names no type (`typed_part`).
        typed = scope if scope is written else decoders.typed_part(written, scope, "text")
        family = family_of(typed) or top
        if family is not None:
            scope.update(family.kept_depths(scope, kept))
    return written
