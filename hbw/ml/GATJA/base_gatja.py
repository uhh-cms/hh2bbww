# coding: utf-8

from __future__ import annotations

import os
from typing import Any, TYPE_CHECKING
import logging

import yaml
import law

if TYPE_CHECKING:
    import pandas as pd

from columnflow.types import Sequence
from columnflow.util import maybe_import, dev_sandbox, DotDict
from columnflow.columnar_util import set_ak_column

from hbw.ml.base import MLClassifierBase
from hbw.ml.GATJA.plotting_gatja import GATJAPlotting
from hbw.ml.GATJA.variables import add_gatja_scores_variables
from hbw.config.processes import prepare_ml_processes


np = maybe_import("numpy")
ak = maybe_import("awkward")
tf = maybe_import("tensorflow")

logger = logging.getLogger("luigi-interface")


cosine_decay_class = None


def cosine_decay():
    global cosine_decay_class
    if cosine_decay_class is not None:
        return cosine_decay_class
    import tensorflow as tf

    class WarmupCosineDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
        def __init__(self, initial_lr, decay_steps, warmup_steps=5, warmup_lr=1e-9, name=None):
            super().__init__()
            self.initial_lr = float(initial_lr)
            self.decay_steps = int(decay_steps)
            self.warmup_steps = int(warmup_steps)
            self.warmup_lr = float(warmup_lr)
            self.name = name
            self.cosine = tf.keras.optimizers.schedules.CosineDecay(
                initial_learning_rate=self.initial_lr,
                decay_steps=self.decay_steps,
            )

        def __call__(self, step):
            step = tf.cast(step, tf.float32)
            warmup_steps = tf.cast(self.warmup_steps, tf.float32)

            def warmup():
                return self.warmup_lr + (self.initial_lr - self.warmup_lr) * (step / warmup_steps)

            def decay():
                return self.cosine(step - warmup_steps)
            return tf.cond(step < warmup_steps, warmup, decay)

        def get_config(self):
            return {
                "initial_lr": self.initial_lr,
                "decay_steps": self.decay_steps,
                "warmup_steps": self.warmup_steps,
                "warmup_lr": self.warmup_lr,
                "name": self.name,
            }
    cosine_decay_class = WarmupCosineDecay
    return WarmupCosineDecay


class New_GATJA_Training(GATJAPlotting, MLClassifierBase):
    ml_inputs_producer_name = "gatja_input_features"
    preparation_producer_name = "gatja_prepml_bjet_lepton"
    _default__seed: int = 1

    settings_parameters = MLClassifierBase.settings_parameters | {
        "seed", "ensemble_size", "ensemble_seed"}
    bookkeep_params = MLClassifierBase.bookkeep_params | {
        "seed", "ensemble_size", "ensemble_seed"}

    store_name = "Test"

    jet_classes = ("Higgs", "Top", "Other")
    n_jets = 8
    padding_value = -10.0

    _default__processes = ("hhh_4b2w_2l2nu_c30_d40",
                           "tthh", "ttbb_custom", "tt_custom", "tth")

    train_nodes = {
        "hhh_4b2w_2l2nu_c30_d40": {"ml_id": 0},
        "tthh": {"ml_id": 1},
        "ttbb_custom": {"ml_id": 2},
        "tt_custom": {"ml_id": 3},
        "tth": {"ml_id": 4},
    }

    class_weight_power = 0.0
    dataset_weight_power = 0.0
    weight_clip_percentile = None

    # Testanteil wird bisher nicht separat verwendet
    train_val_test_split = (0.75, 0.15, 0.1)
    folds = 5
    fraction_processes = {"tt_custom": 1.0}
    _default__negative_weights = "handle"

    # number of models to train per fold (for ensembling)
    _default__ensemble_size: int = 1
    _default__ensemble_seed: int = 125125

    _default__epochs = 500
    _default__batchsize = 360
    initial_lr = 3e-5
    warmup_fraction = 0.05
    warmup_lr = 1e-9

    monitor_metric = "val_loss"
    monitor_mode = "min"
    early_stopping_min_delta = 0.0
    early_stopping_patience = 50
    early_stopping_start_epoch = 0

    No_scalar_trafo = ("sin_phi", "cos_phi")

    def training_producers(self, analysis_inst, requested_producers):
        return ["gatja_event_weight", "gatja_input_features", "input_features_extension_pair_relations_discret"]

    def evaluation_producers(self, analysis_inst, requested_producers: Sequence[str]) -> list[str]:
        return ["gatja_input_features", "input_features_extension_pair_relations_discret"]

    def training_configs(self, requested_configs):
        return ["c24v15", "c25v15"]

    input_features = [
        "jetPT1", "jetPT2", "jetPT3", "jetPT4", "jetPT5", "jetPT6", "jetPT7", "jetPT8",
        "jetEta1", "jetEta2", "jetEta3", "jetEta4", "jetEta5", "jetEta6", "jetEta7", "jetEta8",
        "jetPhi1", "jetPhi2", "jetPhi3", "jetPhi4", "jetPhi5", "jetPhi6", "jetPhi7", "jetPhi8",
        "bjetAverageMass", "jetAverageMass", "bjetAverageMassSqr",
        "jetNumber", "bjetNumber",
        "btag_weight", "weights", "jetHT",
        "leptonPT1", "leptonEta1", "leptonPhi1",
        "leptonPT2", "leptonEta2", "leptonPhi2",
        "met", "metPhi", "lepmTmet1", "lepmTmet2", "lepdphimet1", "lepdphimet2",
        "m_ll", "pt_ll", "dR_ll",
        "jetBTagDisDisc1", "jetBTagDisDisc2", "jetBTagDisDisc3", "jetBTagDisDisc4",
        "jetBTagDisDisc5", "jetBTagDisDisc6", "jetBTagDisDisc7", "jetBTagDisDisc8",
        "jetTopMatched1", "jetTopMatched2", "jetTopMatched3", "jetTopMatched4",
        "jetTopMatched5", "jetTopMatched6", "jetTopMatched7", "jetTopMatched8",
        "jetHiggsMatched1", "jetHiggsMatched2", "jetHiggsMatched3", "jetHiggsMatched4",
        "jetHiggsMatched5", "jetHiggsMatched6", "jetHiggsMatched7", "jetHiggsMatched8",
        "jetMass1", "jetMass2", "jetMass3", "jetMass4", "jetMass5", "jetMass6", "jetMass7", "jetMass8",
        "jetdRmin1", "jetdRmin2", "jetdRmin3", "jetdRmin4", "jetdRmin5", "jetdRmin6", "jetdRmin7", "jetdRmin8",
        "jetdRminmass1", "jetdRminmass2", "jetdRminmass3", "jetdRminmass4",
        "jetdRminmass5", "jetdRminmass6", "jetdRminmass7", "jetdRminmass8",
        "jet125mindmjj1", "jet125mindmjj2", "jet125mindmjj3", "jet125mindmjj4",
        "jet125mindmjj5", "jet125mindmjj6", "jet125mindmjj7", "jet125mindmjj8",
        "jet125minmjjbtag1", "jet125minmjjbtag2", "jet125minmjjbtag3", "jet125minmjjbtag4",
        "jet125minmjjbtag5", "jet125minmjjbtag6", "jet125minmjjbtag7", "jet125minmjjbtag8",
        "jetlep1dR1", "jetlep1dR2", "jetlep1dR3", "jetlep1dR4",
        "jetlep1dR5", "jetlep1dR6", "jetlep1dR7", "jetlep1dR8",
        "jetlep2dR1", "jetlep2dR2", "jetlep2dR3", "jetlep2dR4",
        "jetlep2dR5", "jetlep2dR6", "jetlep2dR7", "jetlep2dR8",
        "jetlep1mass1", "jetlep1mass2", "jetlep1mass3", "jetlep1mass4",
        "jetlep1mass5", "jetlep1mass6", "jetlep1mass7", "jetlep1mass8",
        "jetlep2mass1", "jetlep2mass2", "jetlep2mass3", "jetlep2mass4",
        "jetlep2mass5", "jetlep2mass6", "jetlep2mass7", "jetlep2mass8",
        "jetbPartnermin125dm1", "jetbPartnermin125dm2", "jetbPartnermin125dm3", "jetbPartnermin125dm4",
        "jetbPartnermin125dm5", "jetbPartnermin125dm6", "jetbPartnermin125dm7", "jetbPartnermin125dm8",
        "jetbPartnermin125btag1", "jetbPartnermin125btag2", "jetbPartnermin125btag3", "jetbPartnermin125btag4",
        "jetbPartnermin125btag5", "jetbPartnermin125btag6", "jetbPartnermin125btag7", "jetbPartnermin125btag8",
        "jetbPartnermin125dR1", "jetbPartnermin125dR2", "jetbPartnermin125dR3", "jetbPartnermin125dR4",
        "jetbPartnermin125dR5", "jetbPartnermin125dR6", "jetbPartnermin125dR7", "jetbPartnermin125dR8",
        "jetbPartnermin125pt1", "jetbPartnermin125pt2", "jetbPartnermin125pt3", "jetbPartnermin125pt4",
        "jetbPartnermin125pt5", "jetbPartnermin125pt6", "jetbPartnermin125pt7", "jetbPartnermin125pt8",
        "jetdRminbtag1", "jetdRminbtag2", "jetdRminbtag3", "jetdRminbtag4",
        "jetdRminbtag5", "jetdRminbtag6", "jetdRminbtag7", "jetdRminbtag8",

    ]

    event_global_cols = (
        "met", "jetNumber", "bjetNumber", "jetHT",
        "m_ll", "pt_ll", "dR_ll",
        "lepmTmet1", "lepdphimet1", "lepmTmet2", "lepdphimet2",
        "leptonPT1", "leptonEta1", "sin_leptonPhi1", "cos_leptonPhi1",
        "leptonPT2", "leptonEta2", "sin_leptonPhi2", "cos_leptonPhi2")

    Base_features_jet = ("pt", "eta", "sin_phi", "cos_phi", "btag", "mass")
    Extra_features_jet = (
        "jetdRmin", "jetdRminmass", "jetdRminbtag",
        "jet125mindmjj", "jet125minmjjbtag",
        "jetbPartnermin125dm", "jetbPartnermin125btag",
        "jetbPartnermin125dR", "jetbPartnermin125pt",
        "jetlep1dR", "jetlep1mass", "jetlep2dR", "jetlep2mass",
    )

    def feature_names_jets(self):
        return [*self.Base_features_jet, *self.Extra_features_jet]

    @property
    def n_scores(self) -> int:
        # Gives the number of scores. For 8 jets and 3 classes we have 24 scores. However, when including the Z node, this channges
        return self.n_jets * len(self.jet_classes)

    def cast_ml_param_values(self):
        super().cast_ml_param_values()
        self.seed = int(self.seed)

    def sandbox(self, task: law.Task) -> str:
        return dev_sandbox("bash::$HBW_BASE/sandboxes/venv_ml_gatja_gpu.sh")

    def uses(self, config_inst) -> set:
        columns = set(self.input_features)
        columns |= {
            "process_id",
            "normalization_weight",
            # "stitched_normalization_weight",
            "event_weight",
        }
        return columns

    def produces(self, config_inst) -> set:
        return {f"gatja_output_{i}" for i in range(self.n_jets * len(self.jet_classes))}

    def setup(self) -> None:
        for config_inst in self.config_insts:
            if config_inst.has_tag(f"{self.cls_name}_called"):
                continue
            add_gatja_scores_variables(config_inst, self.n_scores)
            prepare_ml_processes(config_inst, self.train_nodes,
                                 self.sub_process_class_factors)
            for i in range(self.n_scores):
                name = f"gatja_output_{i}"
                if name in config_inst.variables:
                    continue
                jet_slot = i // len(self.jet_classes) + 1
                jet_class = self.jet_classes[i % len(self.jet_classes)]
                config_inst.add_variable(
                    name=name,
                    expression=name,
                    null_value=-10,
                    binning=(45, 0., 1.),
                    x_title=f"GATJA {jet_class} score (jet {jet_slot})",
                )

            config_inst.add_tag(f"{self.cls_name}_called")

        self.valid_ml_id_sanity_check()

    def process_to_dataframe(self, process_data, process_name: str) -> "pd.DataFrame":
        # Tranform data of the processes to dataframe
        import pandas as pd
        df = pd.DataFrame(
            np.asarray(process_data.features),
            columns=list(process_data.input_features),
        )

        frac = self.fraction_processes.get(process_name, 1.0)
        if frac < 1.0:  # Can be used to reduce specific datasets --> mostly used for test trainings where e.g. 1% of the data is used
            import zlib
            seed = self.seed + zlib.crc32(process_name.encode())
            rng = np.random.default_rng(seed % 2**32)
            df = df.loc[rng.random(len(df)) < frac].reset_index(drop=True)
        df["process"] = process_name  # Include the process name as own column
        return df

    def event_values_per_jet(self, arr_event: np.ndarray, mask: np.ndarray) -> np.ndarray:
        # Each event has 8 slots. The mask filters out the passed jets compared to the real ones. Only real jets get the event value
        # Required for the event values suches as event_weight, btag weight
        return np.broadcast_to(arr_event[:, None], mask.shape)[mask]

    def flat_to_event_structure(self, flat: np.ndarray, mask: np.ndarray, fill: float = 0.0) -> np.ndarray:
        # Consider only non-padded jets when scalars and weights are calculated
        # After considering flat arrays this function brings them back to the event structure
        out = np.full(mask.shape + flat.shape[1:], fill, dtype=flat.dtype)
        out[mask] = flat
        return out

    def build_inputs(self, df):
        Number = self.n_jets

        def stack(fmt):
            return np.stack(
                [df[fmt.format(i)].to_numpy(dtype=np.float64) for i in range(1, Number + 1)], axis=1,
            )

        pt, phi = stack("jetPT{}"), stack("jetPhi{}")
        jet_mask = np.isfinite(pt) & (pt != self.padding_value) & (pt > 0)

        jets = np.stack([
            pt,
            stack("jetEta{}"),
            np.sin(phi),
            np.cos(phi),
            stack("jetBTagDisDisc{}"),
            stack("jetMass{}"),
            *(stack(name + "{}") for name in self.Extra_features_jet),
        ], axis=-1)
        mask = np.expand_dims(jet_mask, axis=-1)
        jets = np.where(mask, jets, 0.0).astype(np.float32)

        def global_column(name):
            for prefix, fn in (("sin_", np.sin), ("cos_", np.cos)):
                if name.startswith(prefix):
                    return fn(df[name[len(prefix):]].to_numpy(dtype=np.float64))
            return df[name].to_numpy(dtype=np.float64)

        glob = np.stack([global_column(c)
                        for c in self.event_global_cols], axis=1).astype(np.float32)
        return {"jets": jets, "jet_mask": jet_mask, "globals": glob}

    def label(self, df, jet_mask):
        slots = range(1, self.n_jets + 1)
        higgs = np.stack([df[f"jetHiggsMatched{j}"].to_numpy(
            dtype=bool) for j in slots], axis=1)
        top = np.stack([df[f"jetTopMatched{j}"].to_numpy(
            dtype=bool) for j in slots], axis=1)
        other = ~(higgs | top)

        labels = np.stack([higgs, top, other], axis=-1).astype(np.float32)
        # Set all labels for padded jets to zero. Then they do not contribute to the histogramms -> They get label (0,0,0)
        labels[~jet_mask] = 0.0
        return labels

    def prepare_event_tensors(self, df):
        out = self.build_inputs(df)
        out["labels"] = self.label(df, out["jet_mask"])
        out["process"] = df["process"].to_numpy()
        out["event_weight"] = df["weights"].to_numpy(np.float32)
        out["btag_weight"] = df["btag_weight"].to_numpy(np.float32)
        return out

    def apply_scaler_transformation(self, input, scalers, fit=False):
        no_trafo = set(self.No_scalar_trafo or ())

        def scale(data, cols, chain):
            data = data.astype(np.float64)
            selected = data[:, cols]

            for scaler in chain:
                selected = (
                    scaler.fit_transform(selected)
                    if fit
                    else scaler.transform(selected)
                )
            data[:, cols] = selected
            return data.astype(np.float32)

        mask = input["jet_mask"]
        jet_columns = [i for i, n in enumerate(
            self.feature_names_jets()) if n not in no_trafo]
        flat = scale(input["jets"][mask].astype(
            np.float64), jet_columns, scalers["jets"])
        input["jets"] = self.flat_to_event_structure(
            flat.astype(np.float32), mask, fill=0.0)

        skip_trig = bool({"sin_phi", "cos_phi"} & no_trafo)
        global_columns = [i for i, name in enumerate(self.event_global_cols)
                          if not skip_trig or not name.startswith(("sin_", "cos_"))]
        input["globals"] = scale(
            input["globals"], global_columns, scalers["globals"])
        return input

    def build_weights(self, data, class_weight_vector=None, dataset_weights=None):
        # Jetwise weights (each jet gets an individual weight).
        # First the datasets are balanced afterwards then based on the balanced datasets the class weights are used
        mask = data["jet_mask"]
        process = self.event_values_per_jet(data["process"], mask)
        y = data["labels"][mask]

        # Similar to original gatja code. There only the btag weights are used. The here used class and dataset weights are used in addition
        weights_btag = self.event_values_per_jet(data["btag_weight"], mask)
        # Not required since btag weight is always positive. Just there if we decide to include at some point physics weights
        weights_btag_clip = np.clip(weights_btag, 0.0, None).astype(np.float64)
        for p in np.unique(process):
            selection = process == p
            weights_btag_clip[selection] *= selection.sum() / \
                weights_btag_clip[selection].sum()
        weights_btag_clip_ = weights_btag_clip.astype(np.float32)

        if dataset_weights is None:
            processes, counts = np.unique(process, return_counts=True)
            counts = counts.astype(np.float64)
            dataset_weights = counts ** (-self.dataset_weight_power)
            dataset_weights /= np.average(dataset_weights, weights=counts)
            dataset_weights = dict(zip(processes, dataset_weights))
        processes, inverse = np.unique(process, return_inverse=True)
        weights_btag_clip_dataset_weights = weights_btag_clip_ * \
            np.array([dataset_weights.get(p, 1.0)
                     for p in processes], dtype=np.float32)[inverse]

        if class_weight_vector is None:
            class_sums = (y.astype(np.float64) * np.asarray(weights_btag_clip_dataset_weights,
                          dtype=np.float64)[:, None]).sum(axis=0)
            class_weights = class_sums ** (-self.class_weight_power)
            class_weights /= np.average(class_weights, weights=class_sums)
            class_weight_vector = class_weights.astype(np.float32)
        weights_btag_clip_dataset_weights_class_weights = weights_btag_clip_dataset_weights * \
            class_weight_vector[y.argmax(axis=1)]

        weights_btag_clip_dataset_weights_class_weights_ = np.asarray(
            weights_btag_clip_dataset_weights_class_weights, dtype=np.float64)
        if self.weight_clip_percentile is not None and np.any(weights_btag_clip_dataset_weights_class_weights_ > 0):
            weights_btag_clip_dataset_weights_class_weights_ = np.minimum(
                weights_btag_clip_dataset_weights_class_weights_, np.percentile(weights_btag_clip_dataset_weights_class_weights_[
                                                                                weights_btag_clip_dataset_weights_class_weights_ > 0], self.weight_clip_percentile),
            )
        if np.any(weights_btag_clip_dataset_weights_class_weights > 0):
            weights_btag_clip_dataset_weights_class_weights_ /= weights_btag_clip_dataset_weights_class_weights_[
                weights_btag_clip_dataset_weights_class_weights_ > 0].mean()

        return self.flat_to_event_structure(weights_btag_clip_dataset_weights_class_weights_.astype(np.float32), mask, fill=0.0), class_weight_vector, dataset_weights

    def make_model_gnn(
        self,
        embedding_dim: int = 128,
        # We consider 4 heads in the attention layer. This comes from the original gatja strucutre
        number_of_heads: int = 4,
        ff_dim: int = 256,
        attn_dropout: float = 0.05,
        ff_dropout: float = 0.15,
        head_units: tuple = (2048, 2048, 2048, 2048, 1024, 512, 128, 32),
        head_dropout: float = 0.15,
    ):
        import keras
        from keras import layers, ops

        n_jets, n_classes = self.n_jets, len(self.jet_classes)

        @keras.saving.register_keras_serializable(package="gatja")
        class AttentionMask(layers.Layer):
            def call(self, inputs):
                m = ops.cast(inputs, "bool")
                m = ops.concatenate([m, ops.ones_like(m[:, :1])], axis=1)
                return ops.logical_and(m[:, :, None], m[:, None, :])

            def compute_output_shape(self, s):
                return (s[0], s[1] + 1, s[1] + 1)

        @keras.saving.register_keras_serializable(package="gatja")
        class NeighborMax(layers.Layer):
            def call(self, inputs):
                x, m = inputs
                not_self = ops.logical_not(
                    ops.eye(ops.shape(x)[1], dtype="bool"))
                valid = ops.logical_and(
                    ops.cast(m, "bool")[:, None, :], not_self[None])
                cand = ops.where(valid[..., None], x[:, None, :, :], -1e9)
                has = ops.any(valid, axis=-1)[..., None]
                return ops.where(has, ops.max(cand, axis=2), 0.0)

            def compute_output_shape(self, shapes):
                return shapes[0]

        def mlp(x, units, name):
            x = layers.Dense(units, name=f"{name}_dense")(x)
            x = layers.LayerNormalization(name=f"{name}_ln")(x)
            return layers.Activation("gelu", name=f"{name}_gelu")(x)

        # One encoder for all jets -> For each output vector entries at the same position have the same meaning
        def encoder_token(x, name):
            h = mlp(x, 256, f"{name}_proj1")
            h = layers.Concatenate(name=f"{name}_concat")([h, x])
            return mlp(h, embedding_dim, f"{name}_proj2")

        inputs = {
            "jets": keras.Input((n_jets, len(self.feature_names_jets())), name="jets"),
            "jet_mask": keras.Input((n_jets,), dtype="bool", name="jet_mask"),
            "globals": keras.Input((len(self.event_global_cols),), name="globals"),
        }

        # Jets and Global inputs are encoded seperatly -> They have different input features, therefore a seperat encoder is required
        jet_tokens = encoder_token(inputs["jets"], "jet")
        glob_token = layers.Reshape((1, embedding_dim), name="glob_token")(
            encoder_token(inputs["globals"], "glob"))
        x = layers.Concatenate(axis=1, name="tokens")([jet_tokens, glob_token])
        pair_mask = AttentionMask(name="pair_mask")(inputs["jet_mask"])

        h = layers.LayerNormalization(name="e0_layer_norm1")(x)
        h = layers.MultiHeadAttention(
            num_heads=number_of_heads, key_dim=embedding_dim // number_of_heads, dropout=attn_dropout, name="e0_mha",
        )(h, h, attention_mask=pair_mask)
        x = layers.Add(name="e0_res1")([x, h])
        h = layers.LayerNormalization(name="e0_layer_norm2")(x)
        h = layers.Dense(ff_dim, activation="gelu", name="e0_ff1")(h)
        h = layers.Dropout(ff_dropout, name="e0_ffdrop1")(h)
        h = layers.Dense(embedding_dim, name="e0_ff2")(h)
        h = layers.Dropout(ff_dropout, name="e0_ffdropout2")(h)
        x = layers.Add(name="e0_res2")([x, h])
        x = layers.LayerNormalization(name="e0_layer_norm3")(x)

        jets_out = layers.Cropping1D((0, 1), name="out_jets")(x)
        node = layers.Dropout(head_dropout, name="dropout_node")(jets_out)
        neigh = layers.Dropout(head_dropout, name="dropout_neigh")(
            NeighborMax(name="max_neighbors")([jets_out, inputs["jet_mask"]]))

        rest = mlp(inputs["globals"], 256, "rest")
        rest = layers.Concatenate(name="rest_concat")(
            [rest, inputs["globals"]])
        rest = layers.Dropout(head_dropout, name="rest_drop")(
            mlp(rest, 128, "rest_skip_connection"))
        rest = layers.RepeatVector(n_jets, name="rest_to_jets")(rest)

        fusion = layers.Concatenate(
            name="fusion_node_neigh_restInputs")([node, neigh, rest])

        h = fusion
        for i, units in enumerate(head_units, start=1):
            h = layers.Dense(units, name=f"head_dense_{i}")(h)
            h = layers.LayerNormalization(name=f"head_layer_norm_{i}")(h)
            h = layers.Activation("gelu", name=f"head_gelu_{i}")(h)
            h = layers.Dropout(head_dropout, name=f"head_drop_{i}")(h)
            h = layers.Concatenate(name=f"head_concat_{i}")([h, fusion])

        out = layers.Dense(n_classes, activation="softmax",
                           name="jet_class")(h)
        return keras.Model(inputs=inputs, outputs=out, name="Output_jetwise_classification")

    def compile_stage_one(self, model, n_train_events):
        import math
        import keras

        steps_per_epoch = math.ceil(n_train_events / self.batchsize)
        total_steps = self.epochs * steps_per_epoch
        warmup_steps = max(1, int(total_steps * self.warmup_fraction))

        learningrate_schedule = cosine_decay()(
            initial_lr=self.initial_lr,
            decay_steps=total_steps,
            warmup_steps=warmup_steps,
            warmup_lr=self.warmup_lr,
        )

        optimizer = keras.optimizers.Lamb(learning_rate=learningrate_schedule)

        model.compile(
            optimizer=optimizer,
            loss=keras.losses.CategoricalCrossentropy(from_logits=False),
            weighted_metrics=[
                keras.metrics.CategoricalAccuracy(name="accuracy")],
        )

        optimizer.build(model.trainable_variables)
        return model

    def prepare_ml_model(self, task: Any):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(self.seed + task.fold)
        return self.make_model_gnn()

    def fit_ml_model(self, task: Any, model, train: DotDict, validation: DotDict, output) -> None:
        import gc
        import pickle
        import pandas as pd
        import keras
        from sklearn.preprocessing import MinMaxScaler, QuantileTransformer, RobustScaler

        backup_dir = output["mlmodel"].child(
            "load_from_backup", type="d").abspath
        path_history = output["mlmodel"].child(
            f"history_fold{task.fold}.csv", type="f").abspath
        path_checkpoint = output["checkpoint"].abspath
        scaler_file = "event_scalers.pkl"

        if os.path.isdir(backup_dir) and os.listdir(backup_dir):
            mode = "load_from_backup"
        else:
            mode = "new_training"

        df_train, df_val = [
            pd.concat([self.process_to_dataframe(data, process.name)
                      for process, data in split.items()], ignore_index=True)
            for split in (train, validation)
        ]

        for process_data in [*train.values(), *validation.values()]:
            process_data.cleanup()
        train = self.prepare_event_tensors(df_train)
        validation = self.prepare_event_tensors(df_val)
        del df_train, df_val
        gc.collect()

        train_mask = train["jet_mask"]
        validation_mask = validation["jet_mask"]

        if mode == "new_training":
            def chain():
                return [RobustScaler(), QuantileTransformer(
                    random_state=self.seed + task.fold), MinMaxScaler()]
            scalers = {"jets": chain(), "globals": chain()}
        else:
            with open(os.path.join(output["mlmodel"].abspath, scaler_file), "rb") as f:
                scalers = pickle.load(f)
        self.apply_scaler_transformation(
            train, scalers, fit=(mode == "new_training"))
        self.apply_scaler_transformation(validation, scalers, fit=False)

        train_weights, class_weight_vector, dataset_weights = self.build_weights(
            train)
        validation_weights, _, _ = self.build_weights(
            validation, class_weight_vector, dataset_weights)

        x_train = {k: train[k] for k in ("jets", "jet_mask", "globals")}
        x_validation = {k: validation[k]
                        for k in ("jets", "jet_mask", "globals")}
        y_train, y_validation = train["labels"], validation["labels"]
        n_train_events = len(y_train)
        steps_per_epoch = int(np.ceil(n_train_events / self.batchsize))

        model = self.compile_stage_one(model, n_train_events)
        start_epoch = 0
        with open(os.path.join(output["mlmodel"].abspath, scaler_file), "wb") as f:
            pickle.dump(scalers, f)

        output["mlmodel"].child(f"gatja_config_fold{task.fold}.yaml", type="f").dump({
            "jet_classes": list(self.jet_classes),
            "n_jets": self.n_jets,
            "padding_value": self.padding_value,
            "input_format": "event",
            "jet_features": self.feature_names_jets(),
            "global_features": list(self.event_global_cols),
            "n_globals": int(train["globals"].shape[1]),
            "No_scalar_trafo": list(self.No_scalar_trafo),
            "processes": list(self._default__processes),
            "used fraction for the different processes": dict(self.fraction_processes),
            "train_val_test_split": list(self.train_val_test_split),
            "folds": self.folds,
            "fold": task.fold,
            "n_train_events": int(n_train_events),
            "n_val_events": int(len(y_validation)),
            "n_train_jets": int(train_mask.sum()),
            "n_val_jets": int(validation_mask.sum()),
            "class_weight_power": self.class_weight_power,
            "negative_weights": self._default__negative_weights,
            "class_weights": {cls: float(weights) for cls, weights in zip(self.jet_classes, class_weight_vector)},
            "dataset_weight_power": self.dataset_weight_power,
            "weight_clip_percentile": self.weight_clip_percentile,
            "dataset_weights": {str(process): float(weights) for process, weights in dataset_weights.items()},
            "initial_lr": self.initial_lr,
            "warmup_lr": self.warmup_lr,
            "warmup_fraction": self.warmup_fraction,
            "epochs": self.epochs,
            "batchsize": self.batchsize,
            "seed": self.seed,
            "monitor_metric": self.monitor_metric,
            "monitor_mode": self.monitor_mode,
            "early_stopping_min_delta": self.early_stopping_min_delta,
            "early_stopping_patience": self.early_stopping_patience,
            "early_stopping_start_epoch": self.early_stopping_start_epoch,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": steps_per_epoch * self.epochs,
            "resume_mode": mode,
        }, formatter="yaml")

        checkpoint_callback = keras.callbacks.ModelCheckpoint(
            filepath=path_checkpoint,
            monitor=self.monitor_metric, mode=self.monitor_mode, save_best_only=True,
        )
        early_stopping_callback = keras.callbacks.EarlyStopping(
            monitor=self.monitor_metric, mode=self.monitor_mode,
            min_delta=self.early_stopping_min_delta,
            patience=self.early_stopping_patience,
            start_from_epoch=self.early_stopping_start_epoch,
            restore_best_weights=True, verbose=1,
        )

        def history(epoch, logs):
            df = pd.DataFrame([{"epoch": epoch, **{k: float(v)
                              for k, v in logs.items()}}])
            if os.path.exists(path_history) and os.path.getsize(path_history) > 0:
                old = pd.read_csv(path_history)
                df = pd.concat([old[old["epoch"] != epoch], df],
                               ignore_index=True)
            df.sort_values("epoch").to_csv(path_history + ".tmp", index=False)
            os.replace(path_history + ".tmp", path_history)

        def restore_parameters(model, epoch):
            # Restores ealy stopping and checkpoint from history -> Required when there is an break during the training and it needs to be resotred
            history = pd.read_csv(path_history)
            history = history[history["epoch"] < epoch].drop_duplicates(
                "epoch", keep="last").sort_values("epoch")
            vals = history[self.monitor_metric].to_numpy()
            i = int(vals.argmin() if self.monitor_mode ==
                    "min" else vals.argmax())
            best, best_epoch = float(vals[i]), int(history["epoch"].iloc[i])

            checkpoint_callback.best = best
            early_stopping_callback.best = best
            early_stopping_callback.best_epoch = best_epoch
            early_stopping_callback.wait = epoch - 1 - best_epoch
            early_stopping_callback.best_weights = keras.models.load_model(
                path_checkpoint, compile=False).get_weights()

        class Monitor(keras.callbacks.Callback):
            resumed = False

            def on_epoch_begin(self, epoch, logs=None):
                if not self.resumed:
                    self.resumed = True
                    if epoch > 0:
                        restore_parameters(self.model, epoch)

            def on_epoch_end(self, epoch, logs=None):
                logs["learning_rate"] = float(
                    keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
                history(epoch, logs)

        model.fit(
            x=x_train,
            y=y_train,
            sample_weight=train_weights,
            validation_data=(x_validation, y_validation, validation_weights),
            epochs=self.epochs,
            initial_epoch=start_epoch,
            batch_size=self.batchsize,
            callbacks=[
                Monitor(),
                checkpoint_callback,
                early_stopping_callback,
                keras.callbacks.BackupAndRestore(
                    backup_dir=backup_dir, save_freq="epoch", delete_checkpoint=False),
            ],
            verbose=2,
        )

        hist = pd.read_csv(path_history).drop_duplicates(
            "epoch", keep="last").sort_values("epoch")
        hist.to_csv(path_history, index=False)
        hist_dict = {c: hist[c].tolist() for c in hist.columns if c != "epoch"}

        validation_prediction = model.predict(
            x_validation, batch_size=self.batchsize, verbose=0)[validation_mask]
        validation_label = y_validation[validation_mask]
        validation_process = self.event_values_per_jet(
            validation["process"], validation_mask)
        validation_weight = self.event_values_per_jet(
            validation["event_weight"], validation_mask).astype(np.float32)

        weight_modes = {"weights": validation_weight, "unweighted": np.ones(
            len(validation_label), dtype=np.float32)}
        plots = [("all", np.ones(len(validation_label), dtype=bool))]
        plots += [(str(process), validation_process == process)
                  for process in np.unique(validation_process)]

        for name, selection in plots:
            tag = f"val_fold{task.fold}_{name}"
            for wtag, weights in weight_modes.items():
                self.plot_confusion(
                    validation_label[selection], validation_prediction[selection], weights[selection], output, f"{tag}_{wtag}")
            self.plot_scores(validation_label[selection], validation_prediction[selection],
                             validation_weight[selection], output, tag)
            self.plot_roc(validation_label[selection], validation_prediction[selection],
                          validation_weight[selection], output, tag)

        output["mlmodel"].child("history.pkl", type="f").dump(
            hist_dict, formatter="pickle")
        self.plot_history(hist_dict, output,
                          tag=f"val_fold{task.fold}_history")

        del x_train, x_validation, train, validation
        gc.collect()

    def get_outputs(self, events, outputs):
        for i in range(outputs.shape[1]):
            events = set_ak_column(
                events, f"gatja_output_{i}", np.ascontiguousarray(outputs[:, i]))
        return events

    def evaluate(self, task, events, models, fold_indices, events_used_in_training=True):
        import pandas as pd

        use_best_model = True
        Number_jets, Number_classes = self.n_jets, len(self.jet_classes)
        Number_output_values = Number_jets * Number_classes
        nets = [m["best_model" if use_best_model else "model"] for m in models]

        df_all = pd.DataFrame(
            {c: np.asarray(ak.to_numpy(events[c])) for c in sorted(self.input_features)})
        fold_np = np.asarray(ak.to_numpy(fold_indices), dtype=np.int64)
        allowed = df_all["bjetNumber"].to_numpy() >= 3
        pos_f = np.flatnonzero(allowed)
        df_f = df_all.loc[allowed].reset_index(drop=True)
        folds_f = fold_np[allowed]

        outputs = np.full((len(events), Number_output_values),
                          self.padding_value, dtype=np.float32)
        inp = self.build_inputs(df_f)

        for fold in range(self.folds):
            sel = folds_f == fold
            d = self.apply_scaler_transformation(
                {k: v[sel] for k, v in inp.items()}, models[fold]["scalers"])
            prediction = nets[fold].predict(
                d, batch_size=self.batchsize, verbose=0)
            mask = d["jet_mask"].astype(bool)
            prediction[~mask] = self.padding_value
            outputs[pos_f[sel]] = prediction.reshape(-1, Number_output_values)

        return self.get_outputs(events, outputs)

    def open_model(self, target) -> dict[str, Any]:
        import os
        import pickle
        import tensorflow as tf

        self.make_model_gnn()
        models = {}
        models["input_features"] = tuple(
            target["mlmodel"].child(
                "input_features.pkl", type="f").load(formatter="pickle"),
        )
        with open(target["mlmodel"].child("parameters.yaml", type="f").fn) as f:
            models["parameters"] = yaml.load(f.read(), Loader=yaml.Loader)
        mldir = target["mlmodel"].abspath
        cfgs = sorted(f for f in os.listdir(mldir) if f.startswith(
            "gatja_config_fold") and f.endswith(".yaml"))
        with open(os.path.join(mldir, cfgs[0])) as f:
            models["fold"] = int(yaml.load(f, Loader=yaml.Loader)["fold"])
        models["model"] = tf.keras.models.load_model(
            target["mlmodel_file"].abspath, compile=False)
        models["best_model"] = tf.keras.models.load_model(
            target["checkpoint"].abspath, compile=False)
        with open(target["mlmodel"].child("event_scalers.pkl", type="f").abspath, "rb") as f:
            models["scalers"] = pickle.load(f)
        return models


Corrected_Ext_Gatja_Training_Base_cw75_ds00_all100_wu05_pat100_ep500_lr1e5_weights_advanced_full_ttHH_discrete_score_changed_12_24_25_ = New_GATJA_Training.derive(
    "TEST_New_GATJA_Training",
    cls_dict={
        "store_name": "TEST_New_GATJA_Training",
        "preparation_producer_name": "gatja_prepml_bjet_lepton",
        "class_weight_power": 0.75,
        "dataset_weight_power": 0.00,
        "monitor_metric": "val_loss",
        "monitor_mode": "min",
        "early_stopping_patience": 100,
        "early_stopping_start_epoch": 25,
        "warmup_fraction": 0.05,
        "fraction_processes": {"tt_custom": 0.01, "ttbb_custom": 0.01, "tth": 0.01, "tthh": 0.01, "hhh_4b2w_2l2nu_c30_d40": 0.01},
        "epochs": 1,

    },
)

New_GATJA_Training_Baseline_Model_cw75_ds00_all100_wu05_pat100_ep500_lr3e5_discrete_24_25 = New_GATJA_Training.derive(
    "New_GATJA_Training_Baseline_Model_cw75_ds00_all100_wu05_pat100_ep500_lr3e5_discrete_24_25",
    cls_dict={
        "store_name": "New_GATJA_Training_Baseline_Model_24_25_",
        "preparation_producer_name": "gatja_prepml_bjet_lepton",
        "class_weight_power": 0.75,
        "dataset_weight_power": 0.00,
        "monitor_metric": "val_loss",
        "monitor_mode": "min",
        "early_stopping_patience": 100,
        "early_stopping_start_epoch": 25,
        "warmup_fraction": 0.05,
        "fraction_processes": {"tt_custom": 1.0, "ttbb_custom": 1.0, "tth": 1.0, "tthh": 1.0, "hhh_4b2w_2l2nu_c30_d40": 1.0},
        "_default__epochs": 500,

    },
)
