# coding: utf-8

"""
Custom plotting tasks
"""
from __future__ import annotations

import law
import numpy as np

logger = law.logger.get_logger(__name__)


class GATJAPlotting:

    cms_llabel = "Private work (CMS Simulation)"
    cms_label_fontsize = 18

    @staticmethod
    def _pyplot():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt

    @classmethod
    def _style(cls):
        import mplhep as hep
        return cls._pyplot().style.context(hep.style.CMS)

    @staticmethod
    def get_confusion(fig, ax, cm, classes) -> None:
        from mpl_toolkits.axes_grid1 import make_axes_locatable

        n = len(classes)
        edges = np.arange(n + 1) - 0.5
        mesh = ax.pcolormesh(edges, edges, cm, vmin=0, vmax=1, cmap="Blues")
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_aspect("equal")

        cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.2)
        fig.colorbar(mesh, cax=cax).set_label("", loc="center")

        ax.set_xticks(range(n), classes)
        ax.set_yticks(range(n), classes)
        ax.tick_params(which="both", length=0)
        ax.minorticks_off()
        ax.set_xlabel("predicted class", loc="center")
        ax.set_ylabel("true class", loc="center")

        for i in range(n):
            for j in range(n):
                ax.text(
                    j, i, f"{cm[i, j]:.2f}",
                    ha="center", va="center", fontsize=22,
                    color="white" if cm[i, j] > 0.5 else "black",
                )

    def _config(self):
        cfg = getattr(self, "config_inst", None)
        if cfg is None:
            cfgs = getattr(self, "config_insts", None)
            cfg = cfgs[0] if cfgs else None
        return cfg

    def add_cms_label(self, ax):
        import mplhep
        cfg = self._config()
        lumi = cfg.x.luminosity
        mplhep.cms.label(
            ax=ax,
            llabel=self.cms_llabel,
            exp="",
            data=False,
            fontsize=self.cms_label_fontsize,
            lumi=float(getattr(lumi, "nominal", lumi)) / 1000.0,
            com=float(cfg.campaign.ecm),
        )

    @classmethod
    def save(cls, fig, target) -> None:
        target.parent.touch()
        fig.savefig(target.abspath, bbox_inches="tight")
        cls._pyplot().close(fig)

    def plot_history(self, history_dict, output, tag="history"):
        import pandas as pd

        df = pd.DataFrame(history_dict)
        plt = self._pyplot()

        with self._style():
            fig, ax = plt.subplots(figsize=(12, 9))
            for col, color, ls in (
                ("loss", "tab:blue", "-"),
                ("val_loss", "tab:blue", "--"),
                ("accuracy", "tab:orange", "-"),
                ("val_accuracy", "tab:orange", "--"),
            ):
                if col in df.columns:
                    ax.plot(df[col], label=col, color=color, linestyle=ls)
            ax.set_xlabel("epoch")
            ax.set_ylabel("loss / accuracy")
            ax.grid(True, linestyle=":", alpha=0.25)
            ax.legend(loc="best", fontsize=18)
            self.add_cms_label(ax)
            self.save(fig, output["mlmodel"].child(f"{tag}_loss.png", type="f"))

            fig, ax = plt.subplots(figsize=(12, 9))
            ax.plot(df["learning_rate"], color="tab:green")
            ax.set_xlabel("epoch")
            ax.set_ylabel("learning rate")
            ax.grid(True, linestyle=":", alpha=0.7)
            self.add_cms_label(ax)
            self.save(fig, output["mlmodel"].child(f"{tag}_learning_rate.png", type="f"))

    def plot_confusion(self, y_true, y_pred, sample_weight, output, tag: str) -> None:
        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(
            y_true.argmax(axis=1),
            y_pred.argmax(axis=1),
            labels=range(len(self.jet_classes)),
            sample_weight=sample_weight,
            normalize="true",
        )
        with self._style():
            fig, ax = self._pyplot().subplots(figsize=(10, 9))
            self.get_confusion(fig, ax, cm, self.jet_classes)
            self.add_cms_label(ax)
            self.save(fig, output["plots"].child(f"confusion_{tag}.pdf", type="f"))

    def compute_aucs(self, y_true, y_pred, sample_weight=None) -> dict:
        from sklearn.metrics import roc_auc_score
        aucs = {}
        for i, cls in enumerate(self.jet_classes):
            pos = y_true[:, i].astype(bool)
            if pos.any() and not pos.all():
                aucs[cls] = float(roc_auc_score(pos, y_pred[:, i], sample_weight=sample_weight))
        return aucs

    def plot_roc(self, y_true, y_pred, sample_weight, output, tag: str) -> dict:
        from sklearn.metrics import roc_curve

        plt = self._pyplot()
        variants = {"unweighted": None}
        if sample_weight is not None:
            variants["weighted"] = np.clip(sample_weight, 0.0, None)

        result = {}
        with self._style():
            for name, w in variants.items():
                aucs = self.compute_aucs(y_true, y_pred, w)

                fig, ax = plt.subplots(figsize=(10, 9))
                for i, cls in enumerate(self.jet_classes):
                    if cls not in aucs:
                        continue
                    fpr, tpr, _ = roc_curve(y_true[:, i], y_pred[:, i], sample_weight=w)
                    ax.plot(fpr, tpr, label=f"{cls} (AUC = {aucs[cls]:.3f})")

                ax.plot([0, 1], [0, 1], "k--", lw=1, label="random")
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_xlabel("false positive rate")
                ax.set_ylabel("true positive rate")
                ax.grid(alpha=0.25)
                ax.legend(frameon=False, loc="lower right", fontsize=20)

                self.add_cms_label(ax)
                self.save(fig, output["plots"].child(f"roc_{tag}_{name}.pdf", type="f"))
                result[name] = aucs
        return result

    def plot_scores(self, y_true, y_pred, sample_weight, output, tag: str, log: bool = True) -> None:
        n = len(self.jet_classes)
        with self._style():
            fig, axes = self._pyplot().subplots(1, n, figsize=(12 * n, 9), squeeze=False)
            for i, (ax, cls) in enumerate(zip(axes[0], self.jet_classes)):
                matched = y_true[:, i].astype(bool)
                for sel, label, color in (
                    (~matched, "Unmatched", "darkseagreen"),
                    (matched, "Matched", "darkred"),
                ):
                    if not sel.any():
                        continue
                    ax.hist(
                        y_pred[sel, i], bins=40, range=(0, 1),
                        weights=None if sample_weight is None else sample_weight[sel],
                        density=True, histtype="step", lw=2, color=color, label=label,
                    )
                if log:
                    ax.set_yscale("log")
                else:
                    ax.set_ylim(bottom=0)
                ax.set_xlim(0, 1)
                ax.set_xlabel(f"{cls} score")
                ax.set_ylabel("normalized")
                ax.grid(alpha=0.25)
                ax.legend(frameon=False, fontsize=20)
                self.add_cms_label(ax)

            fig.subplots_adjust(wspace=0.3)
            suffix = "log" if log else "lin"
            self.save(fig, output["plots"].child(f"scores_{tag}_{suffix}.pdf", type="f"))
