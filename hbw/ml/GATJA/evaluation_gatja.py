
# coding: utf-8

"""
Column production methods related to higher-level features.
"""

from __future__ import annotations

import law

from columnflow.production import Producer, producer
from columnflow.util import maybe_import

from hbw.ml.GATJA.variables import add_gatja_scores_variables

ak = maybe_import("awkward")
np = maybe_import("numpy")

Models_Gatja_24_25 = {
    # "New_Baseline_discret_24_25":
    # "Corrected_Ext_Gatja_Training_Base_cw75_ds00_all100_wu05_pat100_ep500_lr1e5_weights_advanced_full_ttHH_discrete_score_changed_12_24_25",
    "New_GATJA_Baseline": "New_GATJA_Training_Baseline_Model_cw75_ds00_all100_wu05_pat100_ep500_lr3e5_discrete_24_25",
}


@producer(
    uses={"event", *{f"gatja_output_{i}" for i in range(24)}},
    produces={f"gatja_output_{i}" for i in range(24)},
    check_used_columns=False,
    check_produced_columns=False,
    gatja_model=None,
    mleval_version="prod3",
    mleval_producers=("gatja_input_features", "input_features_extension_pair_relations_discret"),
)
def gatja_scores_from_evaluation(self: Producer, events: ak.Array, **kwargs) -> ak.Array:
    return events


@gatja_scores_from_evaluation.requires
def gatja_scores_from_evaluation_requires(self: Producer, task: law.Task, reqs: dict) -> None:
    from columnflow.tasks.ml import MLEvaluation
    if isinstance(task, MLEvaluation):
        return
    reqs["mleval"] = MLEvaluation.req(
        task,
        ml_model=self.gatja_model,
        version=self.mleval_version,
        producers=self.mleval_producers,
        _exclude={"ml_model_inst", "producer_insts"},
    )


@gatja_scores_from_evaluation.setup
def gatja_scores_from_evaluation_setup(self, task, reqs, inputs, reader_targets) -> None:
    if "mleval" in inputs:
        reader_targets["mleval"] = inputs["mleval"]["mlcolumns"]


@gatja_scores_from_evaluation.init
def gatja_scores_from_evaluation_init(self: Producer) -> None:
    add_gatja_scores_variables(self.config_inst, 24)


def _init_prepml_gatja(self: Producer, prepml_name: str) -> None:
    self.prepml = Producer.get_cls(prepml_name)
    self.gatja = self.gatja_scores_producer
    self.uses.update({self.prepml, self.gatja})
    self.produces.update({self.prepml, self.gatja})


@producer(gatja_model=None, gatja_scores_producer=None)
def prepml_eq3b_gatja(self: Producer, events: ak.Array, **kwargs) -> ak.Array:
    events = self[self.gatja](events, **kwargs)
    events = self[self.prepml](events, **kwargs)
    return events


@prepml_eq3b_gatja.init
def prepml_eq3b_gatja_init(self: Producer) -> None:
    _init_prepml_gatja(self, "prepml_eq3b")


@producer(gatja_model=None, gatja_scores_producer=None)
def prepml_geq4b_gatja(self: Producer, events: ak.Array, **kwargs) -> ak.Array:
    events = self[self.gatja](events, **kwargs)
    events = self[self.prepml](events, **kwargs)
    return events


@prepml_geq4b_gatja.init
def prepml_geq4b_gatja_init(self: Producer) -> None:
    _init_prepml_gatja(self, "prepml_geq4b")


@producer(gatja_model=None, gatja_scores_producer=None)
def prepml_geq3b_gatja(self: Producer, events: ak.Array, **kwargs) -> ak.Array:
    events = self[self.gatja](events, **kwargs)
    events = self[self.prepml](events, **kwargs)

    return events


@prepml_geq3b_gatja.init
def prepml_geq3b_gatja_init(self: Producer) -> None:
    _init_prepml_gatja(self, "prepml_geq3b")


for alias, m in Models_Gatja_24_25.items():
    scores = gatja_scores_from_evaluation.derive(
        f"gatja_scores_from_evaluation_{alias}", cls_dict={"gatja_model": m},
    )
    gatja_cls_dict = {"gatja_model": m, "gatja_scores_producer": scores}
    prepml_eq3b_gatja.derive(f"prepml_eq3b_gatja_{alias}", cls_dict=gatja_cls_dict)
    prepml_geq4b_gatja.derive(f"prepml_geq4b_gatja_{alias}", cls_dict=gatja_cls_dict)
    prepml_geq3b_gatja.derive(f"prepml_geq3b_gatja_{alias}", cls_dict=gatja_cls_dict)
