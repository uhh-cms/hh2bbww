
# coding: utf-8

"""
Definition of gatja variables.
"""

import order as od

from columnflow.util import maybe_import

np = maybe_import("numpy")
ak = maybe_import("awkward")


NODE_NAMES = ["Higgs", "Top", "Other"]


def gatja_x_title(i: int) -> str:
    node = NODE_NAMES[i % len(NODE_NAMES)]
    jet = i // len(NODE_NAMES) + 1
    return f"Output score {i}, {node} node jet {jet}"


def add_gatja_scores_variables(config: od.Config, n_scores: int) -> None:
    for i in range(n_scores):
        x_title = gatja_x_title(i)

        if not config.has_variable(f"gatja_output_{i}"):
            config.add_variable(
                name=f"gatja_output_{i}",
                expression=f"gatja_output_{i}",
                binning=(40, 0, 1),
                aux={"overflow": True, "underflow": True},
                unit="score",
                x_title=x_title,
            )
        if not config.has_variable(f"gatja_output_without_padding_{i}"):
            config.add_variable(
                name=f"gatja_output_without_padding_{i}",
                expression=f"gatja_output_{i}",
                binning=(40, 0, 1),
                aux={"overflow": True, "underflow": False},
                x_title=x_title,
            )
