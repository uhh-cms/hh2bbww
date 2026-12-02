# coding: utf-8

"""
Configuration of the HH -> bbWW analysis.
"""

from __future__ import annotations
from hbw.tasks.campaigns import BuildCampaignSummary
from hbw.config.defaults_and_groups import (
    ml_inputs_producer,
)

import os

import law
import order as od

from hbw.util import timeit_multiple

thisdir = os.path.dirname(os.path.abspath(__file__))

logger = law.logger.get_logger(__name__)


@timeit_multiple
def create_hbw_analysis(
    name,
    id,
    **kwargs,
) -> od.Analysis:

    #
    # the main analysis object
    #

    analysis_inst = od.Analysis(
        name=name,
        id=id,
        **kwargs,
    )

    # analysis-global versions
    analysis_inst.set_aux("versions", {
    })

    # files of sandboxes that might be required by remote tasks
    # (used in cf.HTCondorWorkflow)
    analysis_inst.x.bash_sandboxes = [
        "$CF_BASE/sandboxes/cf.sh",
        "$CF_BASE/sandboxes/venv_columnar.sh",
        # "$CF_BASE/sandboxes/venv_ml_tf.sh",
        "$HBW_BASE/sandboxes/venv_ml_plotting.sh",
        "$HBW_BASE/sandboxes/venv_ml_gatja_gpu.sh",
        "$HBW_BASE/sandboxes/venv_onnx.sh",
    ]

    # cmssw sandboxes that should be bundled for remote jobs in case they are needed
    analysis_inst.set_aux("cmssw_sandboxes", [
        # "$CF_BASE/sandboxes/cmssw_default.sh",
    ])

    # clear the list when cmssw bundling is disabled
    if not law.util.flag_to_bool(os.getenv("HBW_BUNDLE_CMSSW", "1")):
        del analysis_inst.x.cmssw_sandboxes[:]

    # config groups for conveniently looping over certain configs
    # (used in wrapper_factory)
    analysis_inst.set_aux("config_groups", {  # NOTE: not resolved by ConfigTask
        "run3": ["c22prev14", "c22postv14", "c23prev14", "c23postv14", "c24v15"],
    })

    # used by our MLModel (also set in config_inst, so be careful)
    analysis_inst.x.ml_inputs_producer = ml_inputs_producer(analysis_inst)
    #
    # define configs
    #

    from hbw.config.config_run2 import add_config

    def add_lazy_config(
        config_name: str,
        config_id: int,
        **kwargs,
    ):
        """
        Helper to add configs to the analysis lazily.
        Calling *add_lazy_config* will add two configs to the analysis:
        - one with the given *config_name* and *config_id*,
        - one with the *config_id* +1 and *config_name* with the character "c" replaced by "l",
            which is used to limit the number of dataset files to 2 per dataset.
        """
        def create_factory(
            config_id: int,
            final_config_name: str,
            limit_dataset_files: int | None = None,
        ):
            @timeit_multiple
            def analysis_factory(configs: od.UniqueObjectIndex):
                cpn_task = BuildCampaignSummary(
                    config=config_name,
                )
                if cpn_task.complete():
                    logger.debug(
                        f"Using pickled campaign for config {config_name}; to re-initialize, run:\n"
                        f"law run {cpn_task.task_family} --config {config_name} --remove-output 0,a,y",
                    )
                else:
                    raise ValueError(
                        f"Campaign used for {config_name} is not yet initialized; to initialize, run: \n"
                        f"law run {cpn_task.task_family} --config {config_name} --remove-output 0,a,y",
                    )
                    # cpn_task.run()

                hbw_campaign_inst = cpn_task.output(
                )["hbw_campaign_inst"].load(formatter="pickle")
                # TODO: here would be the best place to modify the campaign processes
                return add_config(
                    analysis_inst,
                    hbw_campaign_inst,
                    config_name=final_config_name,
                    config_id=config_id,
                    limit_dataset_files=limit_dataset_files,
                    **kwargs,
                )
            return analysis_factory

        analysis_inst.configs.add_lazy_factory(
            config_name,
            create_factory(config_id, config_name),
        )
        limited_config_name = config_name.replace("c", "l")
        analysis_inst.configs.add_lazy_factory(
            limited_config_name,
            create_factory(config_id + 1, limited_config_name, 2),
        )

    # 2017
    add_lazy_config(
        "c17v9",
        1700,
    )

    # 2022 preEE
    # add_lazy_config(
    #     "c22prev12",
    #     2200,
    # )
    add_lazy_config(
        "c22prev14",
        2202,
    )

    # 2022 postEE
    # add_lazy_config(
    #     "c22postv12",
    #     2210,
    # )
    add_lazy_config(
        "c22postv14",
        2212,
    )

    # 2023 prePBix
    # add_lazy_config(
    #     "c23prev12",
    #     2300,
    # )
    add_lazy_config(
        "c23prev14",
        2301,
    )

    # 2023 postPBix
    # add_lazy_config(
    #     "c23postv12",
    #     2310,
    # )
    add_lazy_config(
        "c23postv14",
        2311,
    )
    # 2024
    add_lazy_config(
        "c24v15",
        2400,
    )
    # 2025
    add_lazy_config(
        "c25v15",
        2500,
    )
    # 2026
    add_lazy_config(
        "c26v15",
        2600,
    )

    # add_lazy_config(
    #     "c22prev12_das",
    #     2202,
    # )
    # add_lazy_config(
    #     "c22postv12_das",
    #     2212,
    # )

    #
    # modify store_parts
    #

    software_tasks = ("cf.BundleBashSandbox",
                      "cf.BundleCMSSWSandbox", "cf.BundleSoftware")
    shareable_analysis_tasks = (
        "cf.CalibrateEvents", "cf.GetDatasetLFNs", "cf.SelectEvents", "cf.ReduceEvents",
        "cf.MergeSelectionStats", "cf.MergeReducedEvents", "cf.MergeReductionStats", "cf.ProvideReducedEvents",
    )
    limited_config_shared_tasks = (
        "cf.CalibrateEvents", "cf.GetDatasetLFNs", "cf.SelectEvents", "cf.ReduceEvents")
    histogram_tasks = ("cf.CreateHistograms",
                       "cf.MergeHistograms", "cf.MergeShiftedHistograms")
    known_parts = (
        # from cf
        "analysis", "task_family", "config", "configs", "dataset", "shift", "version",
        "calibrator", "calibrators", "selector", "reducer",
        "ml_models",
        "producer", "producers",
        "ml_model", "ml_data",
        "hist_producer", "inf_model",
        "plot", "shift_sources", "shifts", "datasets",
        # from hbw
        "processes",
    )

    def software_tasks_parts(task, store_parts):
        if task.task_family not in software_tasks:
            logger.warning(f"task {task.task_family} is not a software task")
            return store_parts

        if "analysis" in store_parts:
            store_parts["analysis"] = "software_bundles"
        return store_parts

    def merged_analysis_parts(task, store_parts):
        if task.task_family not in shareable_analysis_tasks:
            logger.warning(
                f"task {task.task_family} is not shareable over multiple analyses")
            return store_parts

        if "analysis" in store_parts:
            # always use the same analysis
            store_parts["analysis"] = "hbw_merged"

        return store_parts

    def limited_config_shared_parts(task, store_parts):
        if task.task_family not in limited_config_shared_tasks:
            logger.warning(
                f"task {task.task_family} should not be shared between limited and non-limited config")
            return store_parts

        if "config" in store_parts:
            # share outputs between limited and non-limited config
            store_parts["config"] = store_parts["config"].replace("l", "c")

        return store_parts

    def reorganize_parts(task, store_parts):
        # NOTE: Custom move_to_end function sicne law updated
        def move_to_end(d, key):
            value = d.pop(key)
            if d:
                last_key = next(reversed(d))
                d.insert_after(last_key, key, value)
            else:
                d[key] = value
        # check for unknown parts
        unknown_parts = set(store_parts.keys()) - set(known_parts)
        if unknown_parts:
            logger.warning(
                f"task {task.task_family} has unknown parts: {unknown_parts}")

        # add placeholder part
        store_parts.insert_before("analysis", "PLACEHOLDER", "DUMMY")

        # define order of parts as we want them
        # TODO: move "producer" after "task_family" since it is used in ProduceColumn
        # to be decided for "ml_data", "ml_model", "inf_model" (used for multiple tasks)
        parts_order_start = [
            "analysis",
            "calibrator", "calibrators",
            "selector",
            "reducer",
            "config", "configs",
            "producers",
            "ml_data", "ml_model", "ml_models",
            "hist_producer", "inf_model",
            "task_family",
            "calibrator", "producer",
            "shift", "dataset",
        ]
        parts_order_end = ["version"]

        # move parts to the desired position
        for part in parts_order_start:
            if part in store_parts:
                store_parts.insert_before(
                    "PLACEHOLDER", part, store_parts.pop(part))
        store_parts.pop("PLACEHOLDER")
        for part in parts_order_end:
            if part in store_parts:
                # store_parts.move_to_end(part)  NOTE for some reason broken after cf update?
                value = store_parts.pop(part)
                store_parts[part] = value

        task_version_from_cspmw = (
            "cf.CalibrateEvents",
            "cf.SelectEvents", "cf.MergeSelectionStats", "cf.MergeSelectionMasks",
            "cf.ReduceEvents", "cf.MergeReducedEvents", "cf.MergeReductionStats",
            "cf.ProduceColumns",
            "cf.PrepareMLEvents", "cf.MergeMLEvents", "cf.MergeMLStats", "cf.MLTraining", "cf.MLEvaluation",
            "hbw.MLPreTraining", "hbw.MLEvaluationSingleFold", "hbw.PlotMLResultsSingleFold",
        )
        if task.task_family in task_version_from_cspmw:
            # skip version when it is already encoded from CSPMW TaskArrayFunction
            store_parts.pop("version")

        return store_parts

    def reuse_hist_producer(task, store_parts):
        from columnflow.histogramming import HistProducer
        from columnflow.tasks.framework.mixins import ArrayFunctionClassMixin
        hist_producer_cls = HistProducer.get_cls(task.hist_producer)
        if getattr(hist_producer_cls, "nondy_hist_producer", None) and not task.dataset.startswith("dy"):
            hist_producer_repr = ArrayFunctionClassMixin.array_function_cls_repr(
                task,
                task.hist_producer,
            )
            nondy_hist_producer_repr = ArrayFunctionClassMixin.array_function_cls_repr(
                task,
                hist_producer_cls.nondy_hist_producer,
            )
            store_parts["hist_producer"] = store_parts["hist_producer"].replace(
                hist_producer_repr,
                nondy_hist_producer_repr,
            )
        return store_parts

    def update_shift_name(task, shift_name):
        """
        Add the dataset version to the store_parts.
        This is used to distinguish between different versions of the same dataset.
        """
        if (
            (config_inst := getattr(task, "config_insts", None)[0]) and
            (shift_inst := config_inst.get_shift(shift_name)) and
            shift_inst.has_aux("version")
        ):
            if shift_name != shift_inst.name:
                raise ValueError(
                    f"shift {shift_name} does not match shift_inst {shift_inst.name}",
                )
            if (shift_version := shift_inst.get_aux("version")) is not None:
                # use the version from the shift_inst
                shift_name = f"{shift_name}V{shift_version}"
        return shift_name

    def shift_version(task, store_parts):
        """
        Add the shift version to the store_parts.
        This is used to distinguish between different versions of the same shift.

        NOTE: we might want to do the same for shift_source in the future.
        """
        store_parts["shift"] = update_shift_name(task, store_parts["shift"])
        return store_parts

    def gatja_production(task, store_parts):
        """
        Add the shift version to the store_parts.
        This is used to distinguish between different versions of the same shift.

        NOTE: we might want to do the same for shift_source in the future.
        """
        store_parts["task_family"] = "cf.ProduceColumns"
        return store_parts

    def dataset_version(task, store_parts):
        """
        Add the dataset version to the store_parts.
        This is used to distinguish between different versions of the same dataset.
        """
        dataset = store_parts["dataset"]
        if (dataset_inst := getattr(task, "dataset_inst", None)) and dataset_inst.has_aux("version"):
            if dataset != dataset_inst.name:
                raise ValueError(
                    f"dataset {dataset} does not match dataset_inst {dataset_inst.name}",
                )
            if dataset_version := dataset_inst.get_aux("version"):
                # use the version from the dataset_inst
                store_parts["dataset"] = f"{dataset}V{dataset_version}"
        return store_parts

    def hbw_parts(task, store_parts):
        name = task.task_family
        if "hbw.ProduceColumnsTF" in name:
            store_parts = gatja_production(task, store_parts)
        if name in software_tasks:
            return software_tasks_parts(task, store_parts)
        if name in shareable_analysis_tasks:
            store_parts = merged_analysis_parts(task, store_parts)
        if name in limited_config_shared_tasks:
            store_parts = limited_config_shared_parts(task, store_parts)
        if name in histogram_tasks and task.hist_producer:
            reuse_hist_producer(task, store_parts)
        if "dataset" in store_parts:
            store_parts = dataset_version(task, store_parts)
        if "shift" in store_parts:
            store_parts = shift_version(task, store_parts)
        if "ProduceColumnsTF" in name:
            store_parts
        return store_parts

    def pre_reducer_parts(task, store_parts):
        store_parts.pop("reducer")
        store_parts["weight_producer"] = store_parts["weight_producer"].replace(
            "weight", "hist")
        return store_parts

    analysis_inst.x.store_parts_modifiers = {
        "hbw_parts": hbw_parts,
        "pre_reducer": pre_reducer_parts,
    }

    from hbw.analysis.hist_hooks import add_hist_hooks
    from hbw.ml.GATJA.hist_hooks_gatja import add_matching_hist_hooks
    add_hist_hooks(analysis_inst)
    # Required for matched/unmatched histograms in GATJA score plots
    add_matching_hist_hooks(analysis_inst)

    return analysis_inst
