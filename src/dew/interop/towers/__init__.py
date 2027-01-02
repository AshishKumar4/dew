"""Where each media tower's and projector's tensors sit in a media checkpoint, both ways: a family's
module declares its kinds' layouts (`TowerLayout`, `ProjectorLayout`), on EX02's one bidirectional
form, beside the configuration it reads them by, and the tables here find a kind's by its class
(`dew.registry.towers`, `dew.registry.projectors`). The models in `dew.nn.vision`, `dew.nn.audio` and
`dew.nn.mimo_audio` compute; they read no release's names.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from dew.interop.towers.audio import GEMMA3N_AUDIO, GEMMA4_AUDIO
from dew.interop.towers.common import ProjectorLayout, TowerLayout
from dew.interop.towers.deepseek_v41 import DEEPSEEK_V41_PROJECTOR, DEEPSEEK_V41_VISION
from dew.interop.towers.gemma3n import GEMMA3N_PROJECTOR, GEMMA3N_VISION
from dew.interop.towers.gemma4 import GEMMA4_PROJECTOR, GEMMA4_VISION
from dew.interop.towers.gemma4_unified import GEMMA4_UNIFIED_VISION
from dew.interop.towers.inkling import INKLING_PROJECTOR, INKLING_VISION
from dew.interop.towers.lfm3 import LFM3_VL_PROJECTOR, LFM3_VL_VISION
from dew.interop.towers.llama4 import LLAMA4_PROJECTOR, LLAMA4_VISION
from dew.interop.towers.mimo import MIMO_PROJECTOR, MIMO_VISION
from dew.interop.towers.mimo_audio import MIMO_AUDIO
from dew.interop.towers.moonvit import MOONVIT, MOONVIT_PROJECTOR, MOONVIT_PROJECTOR_V2
from dew.interop.towers.muse_glimmer import MUSE_GLIMMER_PROJECTOR, MUSE_GLIMMER_VISION
from dew.interop.towers.qwen35 import QWEN35_PROJECTOR, QWEN35_VISION
from dew.interop.towers.siglip import GEMMA_PROJECTOR, SIGLIP_VISION
from dew.nn.audio import Gemma3nAudio, Gemma4Audio
from dew.nn.mimo_audio import MiMoAudio
from dew.nn.vision.common import ProjectorBase, TowerBase
from dew.nn.vision.deepseek_v41 import DeepseekV41Projector, DeepseekV41Vision
from dew.nn.vision.gemma3n import Gemma3nProjector, Gemma3nVision
from dew.nn.vision.gemma4 import Gemma4Projector, Gemma4Vision
from dew.nn.vision.gemma4_unified import Gemma4UnifiedVision
from dew.nn.vision.inkling import InklingProjector, InklingVision
from dew.nn.vision.lfm3 import Lfm3VlProjector, Lfm3VlVision
from dew.nn.vision.llama4 import Llama4Projector, Llama4Vision
from dew.nn.vision.mimo import MiMoProjector, MiMoVision
from dew.nn.vision.moonvit import MoonViT, MoonViTProjector, MoonViTProjectorV2
from dew.nn.vision.muse_glimmer import MuseGlimmerProjector, MuseGlimmerVision
from dew.nn.vision.qwen35 import Qwen35Projector, Qwen35Vision
from dew.nn.vision.siglip import GemmaProjector, SiglipVision
from dew.registry import projectors, towers

TOWER_LAYOUTS: Mapping[type[TowerBase], TowerLayout] = MappingProxyType({
    DeepseekV41Vision: DEEPSEEK_V41_VISION,
    Gemma3nAudio: GEMMA3N_AUDIO,
    Gemma3nVision: GEMMA3N_VISION,
    Gemma4Audio: GEMMA4_AUDIO,
    Gemma4Vision: GEMMA4_VISION,
    Gemma4UnifiedVision: GEMMA4_UNIFIED_VISION,
    InklingVision: INKLING_VISION,
    Lfm3VlVision: LFM3_VL_VISION,
    Llama4Vision: LLAMA4_VISION,
    MiMoVision: MIMO_VISION,
    MiMoAudio: MIMO_AUDIO,
    MoonViT: MOONVIT,
    MuseGlimmerVision: MUSE_GLIMMER_VISION,
    Qwen35Vision: QWEN35_VISION,
    SiglipVision: SIGLIP_VISION,
})
"""Each tower class's layout."""

PROJECTOR_LAYOUTS: Mapping[type[ProjectorBase], ProjectorLayout] = MappingProxyType({
    DeepseekV41Projector: DEEPSEEK_V41_PROJECTOR,
    Gemma3nProjector: GEMMA3N_PROJECTOR,
    Gemma4Projector: GEMMA4_PROJECTOR,
    InklingProjector: INKLING_PROJECTOR,
    Lfm3VlProjector: LFM3_VL_PROJECTOR,
    Llama4Projector: LLAMA4_PROJECTOR,
    MiMoProjector: MIMO_PROJECTOR,
    MoonViTProjector: MOONVIT_PROJECTOR,
    MoonViTProjectorV2: MOONVIT_PROJECTOR_V2,
    MuseGlimmerProjector: MUSE_GLIMMER_PROJECTOR,
    Qwen35Projector: QWEN35_PROJECTOR,
    GemmaProjector: GEMMA_PROJECTOR,
})
"""Each projector class's layout."""


def layout_of[Layout](table: Mapping[type, Layout], kind: type) -> Layout | None:
    """`kind`'s layout in `table`, or that of the nearest class it derives from that has one: a user's tower
    derived from a family's reads where its family's tensors sit, as a class attribute it inherited did
    (row 4856)."""
    return next((table[base] for base in kind.__mro__ if base in table), None)


def _held[Layout](layout: Layout | None, what: str, kind: str) -> Layout:
    if layout is None:
        raise ValueError(f"{what} kind {kind!r} has no weight map here")
    return layout


def tower_layout(kind: str) -> TowerLayout:
    """Where tower kind `kind`'s tensors sit: its class's layout (`TOWER_LAYOUTS`, `dew.registry.towers`)."""
    return _held(layout_of(TOWER_LAYOUTS, towers[kind]) if kind in towers else None, "tower", kind)


def projector_layout(kind: str) -> ProjectorLayout:
    """Where projector kind `kind`'s tensors sit: its class's layout (`PROJECTOR_LAYOUTS`,
    `dew.registry.projectors`)."""
    return _held(layout_of(PROJECTOR_LAYOUTS, projectors[kind]) if kind in projectors else None, "projector",
                 kind)
