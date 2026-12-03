"""Canonical nested decoder banks, shared ownership, and selected source reads."""
from dataclasses import dataclass

import jax
import pytest
from bank_support import SelectedReads, fixture, host_layout, identical, scores, unpack
from model_support import attending

from dew.inference.banks import HeldBanks, entry_tree, in_namespace, narrowed
from dew.nn.backbones.decoder_stack import DecoderBank, StackView
from dew.training import Layout

DEVICE = Layout(min_shard=1, tolerance=1.0)


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
@pytest.mark.parametrize("kind", ["root", "multimodal", "shared-diffusion"])
def test_declared_banks_preserve_canonical_values_layout_and_model_reads(kind):
    model, variables, tokens, indices, media = fixture(kind)
    sites = model.bank_sites(variables)
    source = SelectedReads(HeldBanks(variables), sites)
    resident = HeldBanks(variables).place(model, layout=DEVICE)
    hosted = source.place(model, layout=host_layout(sites[0]))
    identical(unpack(hosted, sites, source.shapes()), variables)
    identical(narrowed(hosted, entry_tree(source.shapes(), sites)),
              narrowed(resident, entry_tree(source.shapes(), sites)))
    for leaf in jax.tree.leaves(narrowed(hosted, entry_tree(source.shapes(), sites))):
        assert leaf.sharding.memory_kind == "device"
    for site in sites:
        host_local = in_namespace(hosted, site.namespace)
        device_local = in_namespace(resident, site.namespace)
        for name in site.view.bank_names():
            for value, device in zip(jax.tree.leaves(host_local["params"][name]),
                                     jax.tree.leaves(device_local["params"][name]), strict=True):
                assert value.sharding.memory_kind == "pinned_host"
                assert value.sharding.spec == device.sharding.spec
                assert value.shape[0] == 2
    identical(scores(model, hosted, tokens, indices, media),
              scores(model, resident, tokens, indices, media))
    assert source.reads == [(site.namespace, tuple(range(first, first + count)))
                            for site in sites for first, count in site.view.groups]


@dataclass(frozen=True)
class DeclaredOwners:
    sites: tuple[DecoderBank, ...]

    def bank_sites(self, store):
        return self.sites


@attending("reference")
@pytest.mark.usefixtures("scanned_stacks")
def test_shared_decoder_readers_allocate_one_canonical_owner_and_refuse_conflicts():
    model, variables, tokens, indices, media = fixture("shared-diffusion")
    (site,) = model.bank_sites(variables)
    repeated = DeclaredOwners((site, site))
    source = SelectedReads(HeldBanks(variables), model.bank_sites(variables))
    store = source.place(repeated, layout=host_layout(site))
    assert len(source.reads) == len(site.view.groups)
    identical(unpack(store, model.bank_sites(variables), source.shapes()), variables)
    reference = HeldBanks(variables).place(model, layout=DEVICE)
    identical(scores(model, store, tokens, indices, media),
              scores(model, reference, tokens, indices, media))
    conflicting = DecoderBank(site.namespace, StackView(((0, 1), (1, 3))))
    with pytest.raises(ValueError):
        HeldBanks(variables).place(DeclaredOwners((site, conflicting)), layout=DEVICE)
