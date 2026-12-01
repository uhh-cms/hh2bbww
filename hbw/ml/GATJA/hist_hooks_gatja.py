# coding: utf-8

"""
Histogram hooks.
"""

from __future__ import annotations

import law
import re

from columnflow.util import maybe_import
from columnflow.types import TYPE_CHECKING

np = maybe_import("numpy")
if TYPE_CHECKING:
    hist = maybe_import("hist")

logger = law.logger.get_logger(__name__)


def gatja_classes(task, default=("higgs", "top", "other")):
    try:
        from columnflow.ml import MLModel
        for name in (getattr(task, "ml_models", None) or ()):
            cls = MLModel.get_cls(str(name))
            if hasattr(cls, "jet_classes"):
                return tuple(cls.jet_classes)
    except Exception:
        pass
    return default

# Hist Hooks for matched/unmatched lines in GATJA score plots


def add_matching_hist_hooks(config):
    from columnflow.plotting import plot_functions_1d as pf
    line_proc_defs = {
        "matched": (9911, "Matched", "#3CFAFA"),
        "unmatched": (9913, "Unmatched", "#000000"),
    }

    line_styles = {
        "Matched": {"linewidth": 3.0},
        "Unmatched": {"linewidth": 3.0},
    }

    orig_prepare = pf.prepare_stack_plot_config
    if not getattr(orig_prepare, "_matching_styled", False):
        def prepare_with_styles(*args, **kwargs):
            plot_config = orig_prepare(*args, **kwargs)
            for cfg in plot_config.values():
                plot_kwargs = cfg.get("kwargs", {})
                label = plot_kwargs.get("label")
                labels = label if isinstance(label, (list, tuple)) else [label]
                style = next((line_styles[lab] for lab in labels if isinstance(lab, str) and lab in line_styles), None)
                if style:
                    plot_kwargs.update(style)
            return plot_config
        prepare_with_styles._matching_styled = True
        pf.prepare_stack_plot_config = prepare_with_styles

    def hook(task, hists, category_name=None, variable_name=None, **kwargs):
        var_name = variable_name or getattr(task.branch_data, "variable", None)
        name = re.fullmatch(r"(?:[\w.]+\.)?gatja_output_\D*(\d+)", var_name or "")
        n = int(name.group(1))
        classes = gatja_classes(task)
        n_classes = len(classes)

        jet = (n // n_classes) + 1
        score_type = classes[n % n_classes]
        categories_names = {
            cls: (f"other_{n_classes}cls_j{jet}" if cls == "other" else f"matched_{cls}_j{jet}")
            for cls in classes
        }
        matched_cats = [categories_names[score_type]]
        unmatched_cats = [c for k, c in categories_names.items() if k != score_type]

        for config_inst, proc_hists in hists.items():
            mc_hists = [h for p, h in proc_hists.items() if p.is_mc]
            if not mc_hists:
                continue
            hist_sum = mc_hists[0].copy()
            for hist in mc_hists[1:]:
                hist_sum = hist_sum + hist

            plot_categories = config_inst.get_category(category_name or task.branch_data.category)
            leaf_categories = plot_categories.get_leaf_categories()
            if not leaf_categories:
                leaf_categories = [plot_categories]
            target_names = {c.name for c in leaf_categories}
            axis_names = set(hist_sum.axes["category"])
            common_names = target_names & axis_names
            destination = hist_sum.axes["category"].index(sorted(common_names)[0])

            def build_line(source_cat_names):
                hist_line = hist_sum.copy()
                hist_line.reset()
                for cn in source_cat_names:
                    if cn in axis_names:
                        source = hist_sum.axes["category"].index(cn)
                        hist_line.view(flow=True)[destination] += hist_sum.view(flow=True)[source]
                return hist_line

            for proc_name, sources in (("matched", matched_cats), ("unmatched", unmatched_cats)):
                if config_inst.has_process(proc_name):
                    proc = config_inst.get_process(proc_name)
                else:
                    pid, label, color = line_proc_defs[proc_name]
                    proc = config_inst.add_process(
                        name=proc_name, id=pid, label=label,
                        color=color, is_data=False,
                    )
                proc_hists[proc] = build_line(sources)
        return hists

    config.x.hist_hooks = getattr(config.x, "hist_hooks", {})
    config.x.hist_hooks["matching_lines"] = hook
