# coding: utf-8

from __future__ import annotations

from columnflow.util import maybe_import
from columnflow.categorization import categorizer
from columnflow.columnar_util import has_ak_column
from hbw.util import call_once_on_config
import order as od

np = maybe_import("numpy")
ak = maybe_import("awkward")


# Categorizer for matched top, higgs and unmatched jets
# The Categorizer is required for the Matched/Unmatched lines in the the GATJA Score Plots
def has_score(events, i, padding_value=-10.0):
    return (events.bjetNumber >= 3) & (events[f"jetPT{i}"] != padding_value)


for i in range(1, 9):  # For each of the 8 jets, define a categorizer for matched top, higgs and unmatched jets
    @categorizer(cls_name=f"cat_matched_top_j{i}")
    def cat_top(self, events, i=i, **kwargs):
        # i = i saves the current value of i in the loop, so that it is not overwritten in the next iteration
        if not has_ak_column(events, f"jetTopMatched{i}"):
            events = self[self.inputs_prod](events, **kwargs)
        return events, has_score(events, i) & (events[f"jetTopMatched{i}"] == 1)

    @cat_top.init
    def cat_top_init(self):
        from hbw.ml.GATJA.ml_trih_inputs_gatja import (gatja_input_features)
        self.inputs_prod = gatja_input_features
        self.uses.add(gatja_input_features)

    @categorizer(cls_name=f"cat_matched_higgs_j{i}")
    def cat_higgs(self, events, i=i, **kwargs):
        if not has_ak_column(events, f"jetHiggsMatched{i}"):
            events = self[self.inputs_prod](events, **kwargs)
        return events, has_score(events, i) & (events[f"jetHiggsMatched{i}"] == 1)

    @cat_higgs.init
    def cat_higgs_init(self):
        from hbw.ml.GATJA.ml_trih_inputs_gatja import (gatja_input_features)
        self.inputs_prod = gatja_input_features
        self.uses.add(gatja_input_features)

    @categorizer(cls_name=f"cat_matched_z_j{i}")
    def cat_z(self, events, i=i, **kwargs):
        if not has_ak_column(events, f"jetZMatched{i}"):
            events = self[self.inputs_prod](events, **kwargs)
        return events, has_score(events, i) & (events[f"jetZMatched{i}"] == 1)

    @cat_z.init
    def cat_z_init(self):
        from hbw.ml.GATJA.ml_trih_inputs_gatja import (gatja_input_features)
        self.inputs_prod = gatja_input_features
        self.uses.add(gatja_input_features)

    @categorizer(cls_name=f"cat_other_3cls_j{i}")
    def cat_un(self, events, i=i, **kwargs):
        if not has_ak_column(events, f"jetTopMatched{i}"):
            events = self[self.inputs_prod](events, **kwargs)
        return events, (
            has_score(events, i) & (events[f"jetTopMatched{i}"] == 0) & (
                events[f"jetHiggsMatched{i}"] == 0)
        )

    @cat_un.init
    def cat_un_init(self):
        from hbw.ml.GATJA.ml_trih_inputs_gatja import (gatja_input_features)
        self.inputs_prod = gatja_input_features
        self.uses.add(gatja_input_features)

    @categorizer(cls_name=f"cat_other_4cls_j{i}")
    def cat_z_un(self, events, i=i, **kwargs):
        if not has_ak_column(events, f"jetTopMatched{i}"):
            events = self[self.inputs_prod](events, **kwargs)
        return events, (
            has_score(events, i) & (events[f"jetTopMatched{i}"] == 0) & (
                events[f"jetHiggsMatched{i}"] == 0) & (events[f"jetZMatched{i}"] == 0)
        )

    @cat_z_un.init
    def cat_z_un_init(self):
        from hbw.ml.GATJA.ml_trih_inputs_gatja import (gatja_input_features)
        self.inputs_prod = gatja_input_features
        self.uses.add(gatja_input_features)


@call_once_on_config()
def add_matching_categories(config: od.Config) -> None:
    """
    categories for GATJA matching (required to plot the Matched/Unmatched lines in the GATJA score plots)
    """
    for i in range(1, 9):
        config.add_category(
            name=f"matched_top_j{i}", id=8100 + i,
            selection=f"cat_matched_top_j{i}", label=f"Top matched (jet {i})",
        )
        config.add_category(
            name=f"matched_higgs_j{i}", id=8200 + i,
            selection=f"cat_matched_higgs_j{i}", label=f"Higgs matched (jet {i})",
        )
        config.add_category(
            name=f"other_3cls_j{i}", id=8300 + i,
            selection=f"cat_other_3cls_j{i}", label=f"Unmatched (jet {i})",
        )

        config.add_category(
            name=f"matched_z_j{i}", id=8400 + i,
            selection=f"cat_matched_z_j{i}", label=f"Z matched (jet {i})",
        )
        config.add_category(
            name=f"other_4cls_j{i}", id=8500 + i,
            selection=f"cat_other_4cls_j{i}", label=f"Unmatched (jet {i})",
        )
