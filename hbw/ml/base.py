# coding: utf-8

"""
First implementation of DNN for HH analysis, generalized (TODO)
"""

from __future__ import annotations
import logging

from abc import abstractmethod
from typing import Any
import yaml

import law
import order as od

from columnflow.types import Sequence
from columnflow.ml import MLModel
from columnflow.util import maybe_import, dev_sandbox, DotDict, DerivableMeta
from columnflow.columnar_util import Route, set_ak_column
from columnflow.config_util import get_datasets_from_process

from hbw.util import log_memory
from hbw.ml.data_loader import MLDatasetLoader, MLProcessData, input_features_sanity_checks
from hbw.config.processes import prepare_ml_processes

from hbw.tasks.ml import MLPreTraining

np = maybe_import("numpy")
ak = maybe_import("awkward")
pickle = maybe_import("pickle")

logger = law.logger.get_logger(__name__)

logger = logging.getLogger("luigi-interface")

# patch, allowing user to fall back to old versions
use_old_version = law.config.get_expanded("analysis", "use_old_version", False)


class ClassPropertyDescriptor:
    def __init__(self, fget):
        self.fget = fget

    def __get__(self, instance, owner):
        return self.fget(owner)


def classproperty(func):
    return ClassPropertyDescriptor(func)


class MLClassifierBase(MLModel):
    """
    Provides a base structure to implement Multiclass Classifier in Columnflow
    """
    # flag denoting whether the preparation_producer is invoked before evaluate()
    preparation_producer_in_ml_evaluation: bool = False

    # set some defaults, can be overwritten by subclasses or via cls_dict
    # NOTE: the order of processes is crucial! Do not change after training
    _default__processes: tuple = ("tt", "st")
    train_nodes: dict = {
        "tt": {"ml_id": 0},
        "st": {"ml_id": 1},
    }

    input_features: set = {"mli_ht", "mli_n_jet"}

    # name of the PreparationProducer class that is used to prepare the input features
    # this is also used to determine the preml_store_name
    preparation_producer_name: str = "prepml"

    @classproperty
    def store_name(cls) -> str:
        return cls.preparation_producer_name

    # Class for data loading and it's dependencies.
    data_loader = MLDatasetLoader
    # NOTE: we might want to use the data_loader.hyperparameter_deps instead
    preml_params: set[str] = {"data_loader",
                              "input_features", "train_val_test_split"}

    # NOTE: we split each fold into train, val, test + do k-folding, so we have a 4-way split in total
    # TODO: test whether setting "test" to 0 is working
    train_val_test_split: tuple = (0.75, 0.15, 0.10)
    folds: int = 5
    # number of models to train per fold (for ensembling)
    _default__ensemble_size: int = 1
    _default__ensemble_seed: int = 125125

    # training-specific parameters. Only need to re-run training when changing these
    _default__class_factors: dict = {"st": 1, "tt": 1}
    _default__sub_process_class_factors: dict = {"st": 2, "tt": 1}
    _default__negative_weights: str = "handle"
    _default__epochs: int = 50
    _default__batchsize: int = 2 ** 10

    # parameters to add into the `parameters` attribute to determine the 'parameters_repr' and to store in a yaml file
    bookkeep_params: set[str] = {
        "data_loader", "input_features", "train_val_test_split",
        "processes", "train_nodes", "class_factors", "sub_process_class_factors",
        "negative_weights", "epochs", "batchsize", "folds", "ensemble_size", "ensemble_seed",
    }

    # parameters that can be overwritten via command line
    settings_parameters: set[str] = {
        "processes", "class_factors", "sub_process_class_factors",
        "negative_weights", "epochs", "batchsize", "ensemble_size",
    }

    @classmethod
    def derive(
        cls,
        cls_name: str,
        bases: tuple = (),
        cls_dict: dict[str, Any] | None = None,
        module: str | None = None,
    ):
        """
        derive but rename classattributes included in settings_parameters to "_default__{attr}"
        """
        if cls_dict:
            for attr, value in cls_dict.copy().items():
                if attr in cls.settings_parameters:
                    cls_dict[f"_default__{attr}"] = cls_dict.pop(attr)

        return DerivableMeta.derive(cls, cls_name, bases, cls_dict, module)

    def __init__(
            self,
            *args,
            folds: int | None = None,
            **kwargs,
    ):
        """
        Initialization function of the MLModel. We first set properties using values from the
        *self.parameters* dictionary that is obtained via the `--ml-model-settings` parameter. If
        the parameter is not set via command line,cthe "_default__{attr}" classattribute is used as
        fallback. Then we cast the parameters to the correct types and store them as individual
        class attributes. Finally, we store the parameters in the `self.parameters` attribute,
        which is used both to create a hash for the output path and to store the parameters in a yaml file.

        Only the parameters in the `settings_parameters` attribute can be overwritten via the command line.
        Only the parameters in the `bookkeep_params` attribute are stored in the `self.parameters` attribute.
        Parameters defined in the `settings_parameters` must be named "_default__{attr}" in the main class definition.
        When deriving, the "_default__" is automatically added.
        Similarly, a parameter starting with "_default__" must be part of the `settings_parameters`.
        """
        super().__init__(*args, **kwargs)
        # logger.warning("Running MLModel init")

        # checks
        if diff := self.settings_parameters.difference(self.bookkeep_params):
            raise Exception(
                f"settings_parameters {diff} not in bookkeep_params; all customizable settings should"
                "be bookkept in the parameters.yaml file and the self.parameters_repr to ensure reproducibility",
            )
        if diff := self.preml_params.difference(self.bookkeep_params):
            raise Exception(
                f"preml_params {diff} not in bookkeep_params; all parameters that change the preml_store_name"
                "should be bookkept via the 'self.bookkeep_params' attribute",
            )
        if unknown_params := set(self.parameters.keys()).difference(self.settings_parameters):
            raise Exception(
                f"unknown parameters {unknown_params} passed to the MLModel; only the following "
                f"parameters are allowed: {', '.join(self.settings_parameters)}",
            )

        for param in self.settings_parameters:
            # param is not allowed to exist on class level
            if hasattr(self, param):
                raise ValueError(
                    f"{self.cls_name} has classatribute {param} (value: {getattr(self, param)}) on class level "
                    "but also requests it as configurable via settings_parameters. Maybe you have to rename the",
                    "classattribute in some base class to '_default__{param}'?",
                )
            # set to requested value, fallback on "__default_{param}"
            setattr(self, param, self.parameters.get(
                param, getattr(self, f"_default__{param}")))

        # check that all _default__ attributes are taken care of
        for attr in dir(self):
            if not attr.startswith("_default__"):
                continue
            if not hasattr(self, attr.replace("_default__", "", 1)):
                raise ValueError(
                    f"{self.cls_name} has classatribute {attr} but never sets corresponding property",
                )

        # cast the ml parameters to the correct types if necessary
        self.cast_ml_param_values()

        # overwrite self.parameters with the typecasted values
        for param in self.bookkeep_params:
            self.parameters[param] = getattr(self, param)
            if isinstance(self.parameters[param], set):
                # sets are not hashable, so convert them to sorted tuple
                self.parameters[param] = tuple(sorted(self.parameters[param]))

        # sort the self.settings_parameters
        self.parameters = DotDict(sorted(self.parameters.items()))

        # sanity check: for each process in "train_nodes", we need to have 1 process with "ml_id" in config

    def cast_ml_param_values(self):
        """
        Resolve the values of the parameters that are used in the MLModel
        """
        self.processes = tuple(self.processes)
        self.input_features = set(self.input_features)
        self.train_val_test_split = tuple(self.train_val_test_split)
        if not isinstance(self.sub_process_class_factors, dict):
            # cast tuple to dict
            self.sub_process_class_factor = {
                proc: weight for proc, weight in [s.split(":") for s in self.sub_process_class_factor]
            }
        # cast weights to int and remove processes not used in training
        self.ml_model_weights = {
            proc: int(weight)
            for proc, weight in self.sub_process_class_factors.items()
            if proc in self.processes
        }
        self.negative_weights = str(self.negative_weights)
        self.epochs = int(self.epochs)
        self.batchsize = int(self.batchsize)
        self.folds = int(self.folds)
        self.ensemble_size = int(self.ensemble_size)
        self.ensemble_seed = int(self.ensemble_seed)

        # checks
        if self.negative_weights not in ("ignore", "abs", "handle", "nothing"):
            raise Exception(
                f"negative_weights {self.negative_weights} not in ('ignore', 'abs', 'handle', 'nothing')",
            )

    @property
    def preml_store_name(self):
        """
        Create a hash of the parameters that are used in the MLModel to determine the 'preml_store_name'.
        The preml_store_name is cached to ensure that it does not change during the lifetime of the object.
        """
        preml_params = {param: self.parameters[param]
                        for param in self.preml_params}
        preml_store_name = law.util.create_hash(sorted(preml_params.items()))
        if hasattr(self, "_preml_store_name") and self._preml_store_name != preml_store_name:
            raise Exception(
                f"preml_store_name changed from {self._preml_store_name} to {preml_store_name};"
                "this should not happen",
            )
        self._preml_store_name = preml_store_name
        return self._preml_store_name

    @property
    def parameters_repr(self):
        """
        Create a hash of the parameters to store as part of the output path.
        The repr is cached to ensure that it does not change during the lifetime of the object.
        """
        if use_old_version:
            return {
                "ggfv1": "a07e93e269",
                "vbfv1": "8031129333",
                "multiclassv1": "bd236d50b5",
            }[self.cls_name]
        if not self.parameters:
            return ""
        parameters_repr = law.util.create_hash(sorted(self.parameters.items()))
        if hasattr(self, "_parameters_repr") and self._parameters_repr != parameters_repr:
            raise Exception(
                f"parameters_repr changed from {self._parameters_repr} to {parameters_repr};"
                "this should not happen",
            )
        self._parameters_repr = parameters_repr
        return self._parameters_repr

    from hbw.util import timeit_multiple

    def valid_ml_id_sanity_check(self):
        """
        ml_ids must include 0 and each following integer up to the number of requested train_nodes
        """
        for p in self.process_insts:
            sub_process_class_factor = p.x("sub_process_class_factor", None)
            if sub_process_class_factor is None:
                logger.warning(
                    f"Process {p.name} has no 'sub_process_class_factor' aux; will be set to 1.")
                p.x.sub_process_class_factor = 1
            ml_id = p.x("ml_id", None)
            if ml_id is None:
                logger.warning(
                    f"Process {p.name} has no 'ml_id' aux; will be set to -1.")
                p.x.ml_id = -1

        ml_ids = sorted(set(p.x.ml_id for p in self.process_insts) - {-1})

        if len(ml_ids) != len(self.train_nodes.keys()):
            raise Exception(
                f"ml_ids {ml_ids} does not match number of requested train_nodes {self.train_nodes.keys()}")

        expected_id = 0
        while ml_ids:
            _id = ml_ids.pop(0)
            if _id == expected_id:
                # next id should be previous value + 1
                expected_id += 1
                continue
            else:
                raise ValueError(
                    f"Invalid combination of ml ids {set(p.x.ml_id for p in self.process_insts)}")

        logger.debug("ml_id_sanity_check passed")

    # @timeit_multiple
    def setup(self) -> None:
        """ function that is run as part of the setup phase. Most likely overwritten by subclasses """
        if self.config_inst.has_tag(f"{self.cls_name}_called"):
            # call this function only once per config
            return
        logger.debug(
            f"Setting up MLModel {self.cls_name} (parameter hash: {self.parameters_repr}), "
            f"parameters: \n{self.parameters}",
        )
        # dynamically add processes and variables for the quantities produced by this model
        # NOTE: this function might not be called for all configs when the requested configs
        # between MLTraining and the requested task are different

        # setup processes for training
        # NOTE: this function needs to be called per config, but there are still some issues here.
        prepare_ml_processes(self.config_inst, self.train_nodes,
                             self.sub_process_class_factors)
        self.valid_ml_id_sanity_check()

        # setup variables
        # for proc in self.processes:
        for proc, node_config in self.train_nodes.items():
            x_title = f"DNN output score ${node_config.get('label', proc)}$"
            if len(self.train_nodes) <= 2:
                # binary NN
                x_title = f"${node_config.get('label', proc)}$ binary NN score"
            for config_inst in self.config_insts:
                if f"mlscore.{proc}" not in config_inst.variables:
                    config_inst.add_variable(
                        name=f"mlscore.{proc}",
                        expression=f"mlscore.{proc}",
                        null_value=-1,
                        binning=(40, 0., 1.),
                        x_title=x_title,
                    )
                    config_inst.add_variable(
                        name=f"rebinlogit_mlscore.{proc}",
                        expression=lambda events, proc=proc: np.log(
                            events.mlscore[proc] / (1 - events.mlscore[proc])),
                        null_value=-1,
                        binning=(40, -10., 10.),
                        x_title=f"logit({x_title})",
                        aux={
                            "inputs": {f"mlscore.{proc}"},
                        },
                    )
                    config_inst.add_variable(
                        name=f"logit_mlscore.{proc}",
                        expression=lambda events, proc=proc: np.log(
                            events.mlscore[proc] / (1 - events.mlscore[proc])),
                        null_value=-1,
                        binning=(1000, -2., 10.),
                        x_title=f"logit({x_title})",
                        aux={
                            "inputs": {f"mlscore.{proc}"},
                            "rebin": 25,
                            "rebin_config": {
                                "processes": [proc],
                                "n_bins": 4,
                            },
                        },  # automatically rebin to 40 bins for plotting tasks
                    )
                    config_inst.add_variable(
                        name=f"rebinned_logitbkg.{proc}",  # used in histProducer specificially accessing this name to set weight=1  # noqa E501
                        expression=lambda events, proc=proc: np.log(
                            events.mlscore[proc] / (1 - events.mlscore[proc])),
                        binning=[-2.0, 10.0],  # noqa E501
                        x_title="logit score rebinned",
                        aux={
                            "inputs": {f"mlscore.{proc}"},
                        },
                    )
                    config_inst.add_variable(
                        name=f"rebinned_logit3b.{proc}",  # used in histProducer specificially accessing this name to set weight=1   # noqa E501
                        expression=lambda events, proc=proc: np.log(
                            events.mlscore[proc] / (1 - events.mlscore[proc])),
                        # binning=[-2.0, 0.496, 0.94, 1.3000000000000003, 1.6360000000000001, 1.996, 2.3920000000000003, 2.824, 3.3520000000000003, 5.0920000000000005, 10.0],  # noqa E501
                        # binning = [-2.0, 0.7120000000000002, 1.2280000000000002, 1.612, 2.0200000000000005,
                        # 2.3680000000000003, 2.752, 3.6639999999999997, 4.192, 4.9, 10.0], ## Gatja 9 3b
                        # binning = [-2.0, 0.4119999999999999, 0.7720000000000002, 1.072, 1.3359999999999999,
                        # 1.6, 1.8639999999999999, 2.176, 2.5, 2.896, 10.0], # Without Gatja 3b
                        binning=[-2.0, 0.7480000000000002, 1.3359999999999999, 1.8160000000000003, 2.26,
                            2.7279999999999998, 3.208, 3.7359999999999998, 4.264, 5.008, 10.0],  # Changed 9 2024 2025
                        x_title="logit score rebinned",
                        aux={
                            "inputs": {f"mlscore.{proc}"},
                        },
                    )
                    config_inst.add_variable(
                        name=f"rebinned_logit4b.{proc}",  # used in histProducer specificially accessing this name to set weight=1  # noqa E501
                        expression=lambda events, proc=proc: np.log(
                            events.mlscore[proc] / (1 - events.mlscore[proc])),
                        # binning=[-2.0, 1.8040000000000003, 2.284, 2.6559999999999997, 2.9800000000000004, 3.3280000000000003, 3.724, 4.144, 4.708, 5.524, 10.0],  # noqa E501
                        # binning = [-2.0, 2.404, 2.8, 3.1000000000000005, 3.412, 3.7, 3.976, 4.36, 4.984, 6.052, 10.0], ## Gatja 9 4b
                        # binning = [-2.0, 2.128, 2.5600000000000005, 2.824, 3.112, 3.34, 3.604, 3.88, 4.18, 4.648000000000001, 10.0], ##Without gatja 4b corrected
                        binning=[-2.0, 2.38, 2.8120000000000003, 3.16, 3.4480000000000004, 3.7720000000000002,
                            4.0360000000000005, 4.336, 4.636, 4.948, 10.0],  # Changed 9 2024 2025
                        x_title="logit score rebinned",
                        aux={
                            "inputs": {f"mlscore.{proc}"},
                        },
                    )

        # add tag to allow running this function just once
        self.config_inst.add_tag(f"{self.cls_name}_called")

    @property
    def process_insts(self):
        if hasattr(self, "_process_insts"):
            return self._process_insts
        return [self.config_inst.get_process(proc) for proc in self.processes]

    @property
    def train_node_process_insts(self):
        if hasattr(self, "_train_node_process_insts"):
            return self._train_node_process_insts
        return [self.config_inst.get_process(proc) for proc in self.train_nodes.keys()]

    def preparation_producer(self: MLModel, analysis_inst: od.Analysis):
        """ producer that is run as part of PrepareMLEvents and MLEvaluation (before `evaluate`) """
        return self.preparation_producer_name

    def training_calibrators(self, analysis_inst: od.Analysis, requested_calibrators: Sequence[str]) -> list[str]:
        # fix MLTraining Phase Space
        # NOTE: since automatic resolving is not working here, we do it ourselves
        return requested_calibrators or [analysis_inst.x.default_calibrator]

    def training_producers(self, analysis_inst: od.Analysis, requested_producers: Sequence[str]) -> list[str]:
        # fix MLTraining Phase Space
        # NOTE: might be nice to keep the "pre_ml_cats" for consistency, but running two
        # categorization Producers in the same workflow is messy, so we skip it for now
        # return requested_producers or ["event_weights", "pre_ml_cats", analysis_inst.x.ml_inputs_producer]
        # return requested_producers or ["event_weights", analysis_inst.x.ml_inputs_producer]
        return ["event_weights", analysis_inst.x.ml_inputs_producer]

    def evaluation_producers(self, analysis_inst: od.Analysis, requested_producers: Sequence[str]) -> list[str]:
        # NOTE: there is still an issue that this can only remove (not add) Producers, so the
        # ml_inputs_producer also needs to be added in all task calls that use the evaluation of this model
        if use_old_version:
            return ["event_weights", analysis_inst.x.ml_inputs_producer]
        return [analysis_inst.x.ml_inputs_producer]

    def requires(self, task: law.Task) -> dict[str, Any]:
        # Custom requirements (none currently)
        reqs = {}

        reqs["preml"] = MLPreTraining.req_different_branching(task, branch=-1)
        return reqs

    def sandbox(self, task: law.Task) -> str:
        # venv_ml_tf sandbox but with scikit-learn and restricted to tf 2.11.0
        return dev_sandbox("bash::$HBW_BASE/sandboxes/venv_ml_plotting.sh")

    def datasets(self, config_inst: od.Config) -> set[od.Dataset]:
        used_datasets = set()
        for i, proc in enumerate(self.processes):
            if not config_inst.has_process(proc):
                raise Exception(
                    f"Process {proc} not included in the config {config_inst.name}")

            proc_inst = config_inst.get_process(proc)
            # NOTE: this info is accessible during training but probably not afterwards in other tasks
            # --> move to setup? or store in some intermediate output file?
            # proc_inst.x.ml_id = i
            # proc_inst.x.sub_process_class_factor = self.sub_process_class_factors.get(proc, 1)

            # get datasets corresponding to this process
            dataset_insts = [
                dataset_inst for dataset_inst in
                get_datasets_from_process(
                    config_inst, proc, strategy="all", only_first=False)
            ]

            # store assignment of datasets and processes in the instances
            for dataset_inst in dataset_insts:
                dataset_inst.x.ml_process = proc
            proc_inst.x.ml_datasets = [
                dataset_inst.name for dataset_inst in dataset_insts]

            # check that no dataset is used multiple times
            if datasets_already_used := used_datasets.intersection(dataset_insts):
                raise Exception(
                    f"{datasets_already_used} datasets are used for multiple processes")
            used_datasets |= set(dataset_insts)
        return used_datasets

    def uses(self, config_inst: od.Config) -> set[Route | str]:
        # if not all(var.startswith("mli_") for var in self.input_features):
        #     raise Exception(
        #         "We currently expect all input_features to start with 'mli_', which is not the case"
        #         f"for one of the variables in the 'input_features' {self.input_features}",
        #     )
        # include all variables starting with 'mli_' to enable reusing MergeMLEvents outputs
        columns = {"mli_*"}
        columns |= {
            f for f in self.input_features if f.startswith("gatja_output_")}
        # TODO: switch to full event weight
        # TODO: this might not work with data, to be checked
        columns.add("process_id")
        columns.add("normalization_weight")
        columns.add("stitched_normalization_weight")
        columns.add("event_weight")
        return columns

    def produces(self, config_inst: od.Config) -> set[Route | str]:
        produced = set()
        for proc in self.train_nodes.keys():
            produced.add(f"mlscore.{proc}")
            produced.add(f"mlscore_members.{proc}")

        return produced

    def output(self, task: law.Task) -> dict[str, law.FileSystemTarget]:

        # declare the main target
        if self.ensemble_size == 1:
            target = task.target(
                f"mlmodel_f{task.branch}of{self.folds}", dir=True)
        else:
            target = task.target(
                f"mlmodel_f{task.fold}of{self.folds}_e{task.branch_data['ensemble_member']}of{self.ensemble_size}",
                dir=True,
            )

        outp = {
            "mlmodel": target,
            "mlmodel_file": target.child("mlmodel.keras", type="f", optional=True),
            "plots": target.child("plots", type="d", optional=True),
            # "checkpoint": target.child("checkpoint", type="d", optional=True),
            "checkpoint": target.child("checkpoint.model.keras", type="f", optional=True),
        }

        # # define all files that need to be present
        # outp["required_files"] = [
        #     target.child(fname, type="f") for fname in
        #     ("saved_model.pb", "keras_metadata.pb", "fingerprint.pb", "parameters.yaml", "input_features.pkl")
        # ]
        outp["required_files"] = [
            target.child(fname, type="f") for fname in
            ("mlmodel.keras", "parameters.yaml", "input_features.pkl")
        ]
        return outp

    def open_model(self, target: law.LocalDirectoryTarget) -> dict[str, Any]:
        import tensorflow as tf

        models = {}

        models["input_features"] = tuple(target["mlmodel"].child(
            "input_features.pkl", type="f",
        ).load(formatter="pickle"))

        # NOTE: we cannot use the .load method here, because it's unable to read tuples etc.
        #       should check that this also works when running remote
        with open(target["mlmodel"].child("parameters.yaml", type="f").fn) as f:
            f_in = f.read()
        models["parameters"] = yaml.load(f_in, Loader=yaml.Loader)

        # custom loss needed due to output layer changes for negative weights
        # from hbw.ml.tf_util import cumulated_crossentropy
        models["model"] = tf.keras.models.load_model(
            target["mlmodel_file"].abspath,
            # custom_objects={cumulated_crossentropy.__name__: cumulated_crossentropy},
        )
        models["best_model"] = tf.keras.models.load_model(
            target["checkpoint"].abspath,
            # custom_objects={cumulated_crossentropy.__name__: cumulated_crossentropy},
        )

        return models

    def load_data(
        self,
        task: law.Task,
        input: Any,
        output: law.LocalDirectoryTarget,
    ):
        # we need to call this function for some process config setup
        self.datasets(self.config_inst)

        input_files = input["model"]["preml"]["collection"]
        input_files = law.util.merge_dicts(
            *[input_files[key] for key in input_files.keys()], deep=True)
        fold_modus = "all" if self.folds == 1 else "all_except_evaluation_fold"
        train = DotDict(
            {proc_inst: MLProcessData(
                self, input_files, "train", [proc_inst.name], task.fold, fold_modus=fold_modus,
            ) for proc_inst in self.process_insts},
        )
        for proc_data in train.values():
            # load into memory
            proc_data.load_all()

        log_memory("loading train data")

        validation = DotDict(
            {proc_inst: MLProcessData(
                self, input_files, "val", [proc_inst.name], task.fold, fold_modus=fold_modus,
            ) for proc_inst in self.process_insts},
        )
        for proc_data in validation.values():
            # load into memory
            proc_data.load_all()

        log_memory("loading validation data")

        # store input features as an output
        output["mlmodel"].child("input_features.pkl", type="f").dump(
            self.input_features_ordered, formatter="pickle")

        return train, validation

    def train(
        self,
        task: law.Task,
        input: Any,
        output: law.LocalDirectoryTarget,
    ) -> ak.Array:
        """ Training function that is called during the MLTraining task """
        import tensorflow as tf
        log_memory("start")
        # np.random.seed(1337)  # for reproducibility
        if self.ensemble_size > 1:
            seed = (self.ensemble_seed + task.fold *
                    self.ensemble_size + task.branch_data["ensemble_member"])
            tf.keras.utils.set_random_seed(seed)

        physical_devices = tf.config.list_physical_devices("GPU")
        logger.warning(
            f"Found {len(physical_devices)} physical GPU devices: {physical_devices}")
        try:
            tf.config.experimental.set_memory_growth(physical_devices[0], True)
        except:
            # Invalid device or cannot modify virtual devices once initialized.
            pass

        # input preparation
        train, validation = self.load_data(task, input, output)

        # hyperparameter bookkeeping
        output["mlmodel"].child("parameters.yaml", type="f").dump(
            dict(self.parameters), formatter="yaml")
        logger.info(
            f"Training will be run with the following parameters: \n{self.parameters}")
        #
        # model preparation
        #

        model = self.prepare_ml_model(task)
        logger.info(model.summary())
        log_memory("prepare-model")

        #
        # training
        #
        self.fit_ml_model(task, model, train, validation, output)
        log_memory("training")
        # save the model and history; TODO: use formatter
        # output.dump(model, formatter="tf_keras_model")
        model.save(output["mlmodel_file"].abspath)

        return

    @abstractmethod
    def prepare_ml_model(
        self,
        task: law.Task,
    ):
        """ Function to define the ml model. Needs to be implemented in daughter class """
        return

    @abstractmethod
    def fit_ml_model(
        self,
        task: law.Task,
        model,
        train: DotDict[np.array],
        validation: DotDict[np.array],
        output: law.LocalDirectoryTarget,
    ) -> None:
        """ Function to run the ml training loop. Needs to be implemented in daughter class """
        return

    def patch_events(self, events):
        # TODO: this function is currently copy-pasted from MLPreTraining task
        # change padding value to -1 for btag scores
        # for col in (
        #     "mli_fj_particleNetWithMass_HbbvsQCD",
        #     "mli_fj_particleNet_XbbVsQCD",
        # ):
        #     events = fill_at(events, events[col] == -10, col, -1, value_type=np.float32)

        return events

    def evaluate(
        self,
        task: law.Task,
        events: ak.Array,
        models: list(Any),
        fold_indices: ak.Array,
        events_used_in_training: bool = True,
    ) -> None:
        """
        Evaluation function that is run as part of the MLEvaluation task
        """
        use_best_model = False  # TODO ML, hier auf True setzen?

        if len(events) == 0:
            logger.warning(
                f"Dataset {task.dataset} is empty. No columns are produced.")
            return events

        events = self.patch_events(events)

        # check that the input features are the same for all models
        for model in models:
            input_features_sanity_checks(self, model["input_features"])

        process = task.dataset_inst.x(
            "ml_process", task.dataset_inst.processes.get_first().name)
        process_inst = task.config_inst.get_process(process)
        node_processes = list(self.train_nodes.keys())

        ml_dataset = self.data_loader(
            self, process_inst, events, skip_mask=True)

        # # store the ml truth label in the events
        # events = set_ak_column(
        #     events, f"{self.cls_name}.ml_truth_label",
        #     ml_dataset.labels,
        # )

        # check that all MLTrainings were started with the same set of parameters
        parameters = [model["parameters"] for model in models]
        from hbw.util import dict_diff
        for i, params in enumerate(parameters[1:]):
            if params != parameters[0]:
                diff = dict_diff(params, parameters[0])
                raise Exception(
                    "The MLTraining parameters (see 'parameters.yaml') from "
                    f"fold {i} differ from fold 0; diff: {diff}",
                )

        if use_best_model:
            models = [model["best_model"] for model in models]
        else:
            models = [model["model"] for model in models]

        expected_models = self.folds * self.ensemble_size
        if len(models) != expected_models:
            raise Exception(
                f"Number of models {len(models)} does not match expected number of models {expected_models} "
                f"(folds: {self.folds}, ensemble_size: {self.ensemble_size})",
            )

        # do prediction for all models and all inputs
        predictions_by_member = [
            []
            for _ in range(self.ensemble_size)
        ]
        for fold in range(self.folds):
            for member in range(self.ensemble_size):
                model = models[fold * self.ensemble_size + member]
                # NOTE: the next line triggers some warning concering tf.function retracing
                pred = ak.from_numpy(
                    model.predict_on_batch(ml_dataset.features))
                if len(pred[0]) != len(node_processes):
                    raise Exception(
                        "Number of output nodes should be equal to number of processes")
                predictions_by_member[member].append(pred)
                # store predictions for each model
                for j, proc in enumerate(node_processes):
                    if member == 0:
                        events = set_ak_column(
                            events, f"fold{fold}_mlscore.{proc}", pred[:, j],
                        )
                    if self.ensemble_size > 1:
                        events = set_ak_column(
                            events, f"fold{fold}_member{member}_mlscore.{proc}", pred[:, j],
                        )

        selected_predictions = []
        for member in range(self.ensemble_size):
            fold_predictions_by_member = predictions_by_member[member]

            member_outputs = ak.where(ak.ones_like(
                fold_predictions_by_member[0]), -1, -1)

            for fold in range(self.folds):
                logger.info(
                    f"Evaluation fold {fold}, ensemble member {member}")
                # reshape mask from N*bool to N*k*bool (TODO: simpler way?)
                idx = ak.to_regular(ak.concatenate(
                    [ak.singletons(fold_indices == fold)] * len(node_processes), axis=1))
                member_outputs = ak.where(
                    idx, fold_predictions_by_member[fold], member_outputs)

            selected_predictions.append(member_outputs)

        for j, proc in enumerate(node_processes):
            member_predictions = ak.concatenate(
                [
                    ak.singletons(prediction[:, j])
                    for prediction in selected_predictions
                ],
                axis=1,
            )

            events = set_ak_column(
                events, f"mlscore_members.{proc}", member_predictions)

        # use the predictions from the first ensemble member for the final output
        outputs = selected_predictions[0]

        # sanity check of the number of output nodes
        if len(outputs[0]) != len(node_processes):
            raise Exception(
                f"The number of output nodes {len(outputs[0])} should be equal to "
                f"the number of processes {len(node_processes)}",
            )

        for proc, node_config in self.train_nodes.items():
            events = set_ak_column(
                events, f"mlscore.{proc}", outputs[:, node_config["ml_id"]],
            )

        return events


class ExampleDNN(MLClassifierBase):
    """ Example class how to implement a DNN from the MLClassifierBase """

    # optionally overwrite input parameters
    _default__epochs: int = 10

    def prepare_ml_model(
        self,
        task: law.Task,
    ):
        """
        Minimal implementation of a ML model
        """
        import tensorflow.keras as keras

        from keras.models import Sequential
        from keras.layers import Dense, BatchNormalization
        from hbw.ml.tf_util import cumulated_crossentropy

        n_inputs = len(set(self.input_features))
        n_outputs = len(self.processes)

        model = Sequential()

        # input layer
        model.add(BatchNormalization(input_shape=(n_inputs,)))

        # hidden layers
        model.add(Dense(units=64, activation="relu"))
        model.add(Dense(units=64, activation="relu"))
        model.add(Dense(units=64, activation="relu"))

        # output layer
        model.add(Dense(n_outputs, activation="softmax"))

        # compile the network
        # NOTE: the custom loss needed due to output layer changes for negative weights
        optimizer = keras.optimizers.Adam(learning_rate=0.00050)
        if self.negative_weights == "ignore":
            model.compile(
                loss="categorical_crossentropy",
                optimizer=optimizer,
                weighted_metrics=["categorical_accuracy"],
            )
        else:
            model.compile(
                loss=cumulated_crossentropy,
                optimizer=optimizer,
                weighted_metrics=["categorical_accuracy"],
            )

        return model

    def fit_ml_model(
        self,
        task: law.Task,
        model,
        train: DotDict[np.array],
        validation: DotDict[np.array],
        output: law.LocalDirectoryTarget,
    ) -> None:
        """
        Minimal implementation of training loop.
        """
        import tensorflow as tf
        from hbw.ml.tf_util import MultiDataset

        # with tf.device("CPU"):
        tf_train = MultiDataset(
            data=train, batch_size=self.batchsize, kind="train")
        tf_validation = tf.data.Dataset.from_tensor_slices(
            (validation.features, validation.target, validation.ml_weights),
        ).batch(self.batchsize)

        logger.info("Starting training...")
        model.fit(
            (x for x in tf_train),
            validation_data=tf_validation,
            # steps_per_epoch=tf_train.max_iter_valid,
            steps_per_epoch=tf_train.iter_smallest_process,
            epochs=self.epochs,
            verbose=2,
        )


# dervive another model from the ExampleDNN class with different class attributes
example_test = ExampleDNN.derive("example_test", cls_dict={"epochs": 5})


# load all ml modules here
if law.config.has_option("analysis", "ml_modules"):
    for m in law.config.get_expanded("analysis", "ml_modules", [], split_csv=True):
        logger.debug(f"loading ml module '{m}'")
        maybe_import(m.strip())
