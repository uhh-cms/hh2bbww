# coding: utf-8

"""
Producer for generator-level VBF candidates in HH->bbWW decays.
"""

from __future__ import annotations

import law

import functools

from columnflow.production import Producer, producer
from columnflow.util import maybe_import
from columnflow.columnar_util import has_ak_column, set_ak_column, EMPTY_FLOAT
from columnflow.columnar_util import attach_behavior

from hbw.config.cutflow_variables import add_gen_variables

from hbw.util import call_once_on_config


np = maybe_import("numpy")
ak = maybe_import("awkward")

set_ak_column_f32 = functools.partial(set_ak_column, value_type=np.float32)


logger = law.logger.get_logger(__name__)


@producer(
    uses={"GenPart.{pt,eta,phi,mass,pdgId,statusFlags,genPartIdxMother}"},
    produces={
        "gen_hbw_decay.{h1,h2,b1,b2,v1,v2,v1d1,v1d2,v2d1,v2d2}.{pt,eta,phi,mass,pdgId}"},
)
def gen_hbv_decay(self: Producer, events: ak.Array, **kwargs) -> ak.Array:
    """
    Produce gen-level Z or W bosons from `GenParticle` collection.
    """
    def all_or_raise(arr, msg):
        if not ak.all(arr):
            raise Exception(f"{msg} in {100 * ak.mean(~arr):.3f}% of cases")

    # TODO: for now, this only works for the qq, but could maybe be generalized to all HH->bbWW decays

    # only consider hard process genparticles
    gp = events.GenPart
    gp["index"] = ak.local_index(gp, axis=1)
    gp = gp[events.GenPart.hasFlags("isHardProcess")]
    gp = gp[~ak.is_none(gp, axis=1)]
    abs_id = abs(gp.pdgId)

    # find initial-state particles
    isp_mask = (gp.distinctParentIdxG == -1) & (gp.pt == 0)
    isp = gp[isp_mask]

    # find all non-Higgs daughter particles from inital state
    sec = ak.flatten(isp.children, axis=2)
    sec = sec[abs(sec.pdgId) != 25]
    sec = ak.pad_none(sec, 2)
    gp_ghost = ak.zip({f: EMPTY_FLOAT for f in sec.fields},
                      with_name="GenParticle")  # TODO: avoid union type
    sec = ak.fill_none(sec, gp_ghost, axis=1)  # axis=1 necessary

    # find hard Higgs bosons
    h = gp[abs_id == 25]
    nh = ak.num(h, axis=1)
    all_or_raise(nh == 2, "number of Higgs != 2")

    # bottoms from H decay
    b = gp[abs_id == 5]
    b = b[(abs(b.distinctParent.pdgId) == 25)]
    b = b[~ak.is_none(b, axis=1)]
    nb = ak.num(b, axis=1)
    all_or_raise(nb == 2, "number of bottom quarks from Higgs decay != 2")

    # Ws or Zs from H decay
    v = gp[(abs_id == 24) | (abs_id == 23)]
    v = v[(abs(v.distinctParent.pdgId) == 25)]
    v = v[~ak.is_none(v, axis=1)]
    nv = ak.num(v, axis=1)
    all_or_raise(nv == 2, "number of Vector bosons from Higgs decay != 2")

    # leptons from W decays
    is_lepton = (abs_id >= 11) & (abs_id <= 16)
    is_quark = (abs_id >= 1) & (abs_id <= 5)
    vdecays = gp[(is_lepton | is_quark)]
    vdecays = vdecays[(abs(vdecays.distinctParent.pdgId) == 24) | (abs(vdecays.distinctParent.pdgId) == 23)]  # noqa: E501
    vdecays = vdecays[~ak.is_none(vdecays, axis=1)]
    nvdecays = ak.num(vdecays, axis=1)
    all_or_raise((nvdecays % 2) == 0,
                 "number of leptons or quarks from V decays is not dividable by 2")
    all_or_raise(
        nvdecays == 4, "number of leptons or quarks from V decays != 4")

    # check if decay product charges are valid
    def sign(part):
        return (part.pdgId > 0) * 2 - 1
    all_or_raise(ak.sum(sign(b), axis=1) == 0, "two ss bottoms")

    b1 = b[:, 0]
    b2 = b[:, 1]
    v1 = v[:, 0]
    v2 = v[:, 1]

    all_or_raise(sign(b1) == 1, "b1 should have positive charge")
    all_or_raise(sign(b2) == -1, "b2 should have negative charge")
    all_or_raise(sign(v1) == 1, "v1 should have positive charge")
    all_or_raise((sign(v2) == -1) | (v2.pdgId == 23),
                 "v2 should have negative charge or be Z boson")

    # assign decay products to v1 and v2, assuming that the first two decay products are from v1
    # and the last two from v2
    v1decays = vdecays[:, :2]
    v2decays = vdecays[:, 2:]

    v1_valid = ak.sum(sign(v1decays.distinctParent), axis=1) == 2
    all_or_raise(
        v1_valid, "Both parents of v1decays should have positive charge")
    v2_valid = (
        (ak.sum(sign(v2decays.distinctParent), axis=1) == -2) |
        (ak.sum(v2decays.distinctParent.pdgId == 23, axis=1))
    )
    all_or_raise(
        v2_valid, "Both parents of v2decays should have negative charge or be Z bosons")

    hhgen = {
        "h1": h[:, 0],
        "h2": h[:, 1],
        "b1": b1,
        "b2": b2,
        "v1": v1,
        "v2": v2,
        "v1d1": v1decays[:, 0],
        "v1d2": v1decays[:, 1],
        "v2d1": v2decays[:, 0],
        "v2d2": v2decays[:, 1],
        "sec1": sec[:, 0],
        "sec2": sec[:, 1],
    }

    gen_hbw_decay = ak.Array({
        gp: {f: np.float32(hhgen[gp][f]) for f in ["pt", "eta", "phi", "mass", "pdgId"]} for gp in hhgen.keys()
    })
    events = set_ak_column(events, "gen_hbw_decay", gen_hbw_decay)

    return events


@gen_hbv_decay.skip
def gen_hbv_decay_skip(self: Producer) -> ak.Array:
    # skip Producer if the dataset is not a HH->bbWW dataset
    return not self.dataset_inst.has_tag("is_hbv")


@gen_hbv_decay.init
def gen_hbv_decay_init(self: Producer) -> None:
    add_gen_variables(self.config_inst)


@producer(
    uses={
        "gen_hbw_decay.*.*",
    },
    produces={
        "vbfpair.{dr,deta,mass}",
        "gen_hbw.lep0.{pt,eta,phi,mass,pdgId}",
        "gen_hbw.lep1.{pt,eta,phi,mass,pdgId}",
        "gen_hbw.dilep.{pt,eta,phi,mass}",
        "gen_hbw.hh.{pt,eta,phi,mass}",
    },
)
def gen_hbw_decay_features(self: Producer, events: ak.Array, **kwargs) -> ak.Array:
    for field in events.gen_hbw_decay.fields:
        events = set_ak_column(events, f"gen_hbw_decay.{field}", attach_behavior(
            events.gen_hbw_decay[field], "PtEtaPhiMLorentzVector",
        ))

    gp = events.gen_hbw_decay

    def is_charged_lepton(abs_id):
        return (abs_id == 11) | (abs_id == 13) | (abs_id == 15)
    # is_neutrino = lambda abs_id: (abs_id == 12) | (abs_id == 14) | (abs_id == 16)

    l1 = ak.where(
        is_charged_lepton(abs(gp.v1d1.pdgId)), gp.v1d1, gp.v1d2,
    )
    l2 = ak.where(
        is_charged_lepton(abs(gp.v2d1.pdgId)), gp.v2d1, gp.v2d2,
    )

    leading_lep = ak.where(
        l1.pt > l2.pt, l1, l2,
    )
    subleading_lep = ak.where(
        l1.pt <= l2.pt, l1, l2,
    )

    events = set_ak_column(events, "gen_hbw.hh", gp.h1 + gp.h2)

    events = set_ak_column(events, "gen_hbw.lep0", leading_lep)
    events = set_ak_column(events, "gen_hbw.lep1", subleading_lep)

    events = set_ak_column(events, "gen_hbw.dilep",
                           leading_lep + subleading_lep)

    events = set_ak_column(events, "vbfpair.dr", gp.sec1.delta_r(gp.sec2))
    events = set_ak_column(events, "vbfpair.deta",
                           abs(gp.sec1.eta - gp.sec2.eta))
    events = set_ak_column(events, "vbfpair.mass", (gp.sec1 + gp.sec2).mass)

    # hotfix: pt is not automatically stored as additional field (only accessible via behavior),
    # but needs to be explicitely set as column to be stored on disc
    events = set_ak_column_f32(events, "gen_hbw.hh.pt", events.gen_hbw.hh.pt)
    events = set_ak_column_f32(
        events, "gen_hbw.dilep.pt", events.gen_hbw.dilep.pt)
    events = set_ak_column_f32(
        events, "gen_hbw.hh.mass", events.gen_hbw.hh.mass)
    events = set_ak_column_f32(
        events, "gen_hbw.dilep.mass", events.gen_hbw.dilep.mass)
    for route in self.produced_columns:
        if not has_ak_column(events, route):
            logger.warning(f"Produced column {route} is missing")
            continue
        events = set_ak_column_f32(events, route, ak.fill_none(
            ak.nan_to_none(route.apply(events)), -10))

    return events


@gen_hbw_decay_features.init
def gen_hbw_decay_features_init(self: Producer) -> None:
    @call_once_on_config
    def add_gen_hbw_decay_variables(config):
        config.add_variable(
            name="vbfpair.dr",
            binning=(40, 0, 10),
            unit="GeV",
            x_title=r"$\Delta \, R_{gen}$",
            aux={"overflow": True},
        )
        config.add_variable(
            name="vbfpair.deta",
            binning=(40, 0, 10),
            unit="GeV",
            x_title=r"$\Delta \, \eta_{gen}$",
            aux={"overflow": True},
        )
        config.add_variable(
            name="vbfpair.mass",
            binning=(80, 0, 400),
            unit="GeV",
            x_title=r"$m_{jj}^{gen}$",
            aux={"overflow": True, "rebin": 2},
        )

        config.add_variable(
            name="gen_hbw.lep0.pt",
            binning=(80, 0., 400.),
            unit="GeV",
            x_title=r"$p_{T, \, lep0}^{gen}$",
            aux={"overflow": True, "rebin": 1, "x_max": 200},
        )
        config.add_variable(
            name="gen_hbw.lep1.pt",
            binning=(80, 0., 400.),
            unit="GeV",
            x_title=r"$p_{T, \, lep1}^{gen}$",
            aux={"overflow": True, "rebin": 1, "x_max": 200},
        )
        config.add_variable(
            name="gen_hbw.dilep.pt",
            binning=(80, 0., 400.),
            unit="GeV",
            x_title=r"$p_{T, \, ll}^{gen}$",
            aux={"overflow": True, "rebin": 2},
        )
        config.add_variable(
            name="gen_hbw.dilep.mass",
            binning=(80, 0., 400.),
            unit="GeV",
            x_title=r"$m_{ll}^{gen}$",
            aux={"overflow": True, "rebin": 2},
        )
        config.add_variable(
            name="gen_hbw.hh.mass",
            binning=(80, 0., 800.),
            unit="GeV",
            x_title=r"$m_{hh}^{gen}$",
            aux={"overflow": True, "rebin": 2},
        )

    add_gen_hbw_decay_variables(self.config_inst)


# ---------------------------------------------------------------------------------------------
# HHH producers
# ---------------------------------------------------------------------------------------------
#
# Supported channels (always 2x H->bb plus one "third" Higgs):
#   6b          : H3 -> bb
#   4b2v_4j     : H3 -> WW/ZZ -> 4q
#   4b2v_2l2nu  : H3 -> WW/ZZ -> 2l2nu
#   4b2z_2l2j   : H3 -> ZZ -> 2l2q
#   4b2tau      : H3 -> tautau
#
# Higgs ordering: h1, h2 always decay to bb (pt-ordered), h3 is the "third" Higgs.
# In 6b all three decay to bb and are pt-ordered.
# Objects that do not exist in a channel (e.g. v1 in 4b2tau, b5 in 4b2v) are set to EMPTY_FLOAT.

HHH_OBJECTS = [
    "h1", "h2", "h3",
    "b1", "b2", "b3", "b4", "b5", "b6",
    "v1", "v2", "v1d1", "v1d2", "v2d1", "v2d2",
    "tau1", "tau2",
]
GEN_FIELDS = ["pt", "eta", "phi", "mass", "pdgId"]


def _to_f32_fields(obj, mask=None, fields=GEN_FIELDS) -> dict:
    """
    Turn a (possibly option-type) particle array into a dict of float32 arrays.
    Entries that are None or where *mask* is False are filled with EMPTY_FLOAT.
    """
    out = {}
    for f in fields:
        vals = obj[f]
        if mask is not None:
            vals = ak.mask(vals, mask)
        out[f] = ak.values_astype(ak.fill_none(vals, EMPTY_FLOAT), np.float32)
    return out


@producer(
    uses={"GenPart.{pt,eta,phi,mass,pdgId,statusFlags,genPartIdxMother}"},
    produces={
        f"gen_hhh_decay.{obj}.{{pt,eta,phi,mass,pdgId}}" for obj in HHH_OBJECTS},
)
def gen_hhh_decay(self: Producer, events: ak.Array, **kwargs) -> ak.Array:
    """
    Produce gen-level Higgs bosons and their decay products for HHH -> 4b + X samples,
    with X in {bb, VV, tautau}.
    """
    def all_or_raise(arr, msg):
        arr = ak.fill_none(arr, True)
        if not ak.all(arr):
            raise Exception(f"{msg} in {100 * ak.mean(~arr):.3f}% of cases")

    gp = events.GenPart

    #
    # Higgs bosons
    #

    # use the last copy of each Higgs: its kinematics include the ISR recoil (at LO the
    # hard-process copies have pT(HHH) = 0 by construction) and its children are the decay products
    h = gp[(abs(gp.pdgId) == 25) & gp.hasFlags("isLastCopy")]
    h_ch = h.children

    # drop intermediate (off-shell, s-channel) Higgs bosons in case the generator stored them
    h_is_intermediate = ak.fill_none(
        ak.any(abs(h_ch.pdgId) == 25, axis=2), False)
    h = h[~h_is_intermediate]
    h_ch = h_ch[~h_is_intermediate]
    all_or_raise(ak.num(h, axis=1) == 3, "number of final Higgs bosons != 3")

    # classify the Higgs decays
    ch_abs = abs(h_ch.pdgId)
    h_to_bb = ak.sum(ch_abs == 5, axis=2) == 2
    h_to_vv = (ak.sum(ch_abs == 24, axis=2) == 2) | (
        ak.sum(ch_abs == 23, axis=2) == 2)
    h_to_tautau = ak.sum(ch_abs == 15, axis=2) == 2
    all_or_raise(ak.num(h_ch, axis=2) == 2,
                 "Higgs boson without exactly 2 decay products")
    all_or_raise(h_to_bb | h_to_vv | h_to_tautau,
                 "Higgs decay is neither bb, VV nor tautau")
    all_or_raise(ak.sum(h_to_bb, axis=1) >= 2, "less than two H->bb decays")

    # order: H->bb first, then by pt (descending) -> h1, h2 are H->bb, h3 is the "third" Higgs
    order = ak.argsort(h_to_bb * 1e6 + h.pt, axis=1, ascending=False)
    h = h[order]
    h_ch = h_ch[order]
    h_to_bb = h_to_bb[order]
    h_to_vv = h_to_vv[order]
    h_to_tautau = h_to_tautau[order]

    # order decay products: particle (pdgId > 0) before antiparticle, i.e. b before bbar,
    # W+ before W-, tau- before tau+ (same convention as in gen_hbv_decay)
    h_ch = h_ch[ak.argsort(h_ch.pdgId, axis=2, ascending=False)]

    h3_is_bb = h_to_bb[:, 2]
    h3_is_vv = h_to_vv[:, 2]
    h3_is_tautau = h_to_tautau[:, 2]

    def sign(part):
        return (part.pdgId > 0) * 2 - 1
    for i in range(3):
        all_or_raise(
            ~h_to_bb[:, i] | (ak.sum(sign(h_ch[:, i]), axis=1) == 0),
            f"two same-sign bottoms from Higgs {i + 1}",
        )

    #
    # V decays (same logic as in gen_hbv_decay, only active for H->VV)
    #

    hp = gp[gp.hasFlags("isHardProcess")]
    hp = hp[~ak.is_none(hp, axis=1)]
    hp_abs = abs(hp.pdgId)
    is_lepton = (hp_abs >= 11) & (hp_abs <= 16)
    is_quark = (hp_abs >= 1) & (hp_abs <= 5)
    vdecays = hp[(is_lepton | is_quark)]
    vdecays = vdecays[(abs(vdecays.distinctParent.pdgId) == 24) | (abs(vdecays.distinctParent.pdgId) == 23)]  # noqa: E501
    vdecays = vdecays[~ak.is_none(vdecays, axis=1)]
    nvdecays = ak.num(vdecays, axis=1)
    all_or_raise(
        ak.where(h3_is_vv, nvdecays == 4, nvdecays == 0),
        "number of leptons or quarks from V decays != 4 (H->VV) or != 0 (otherwise)",
    )

    v1 = h_ch[:, 2, 0]
    v2 = h_ch[:, 2, 1]
    all_or_raise(~h3_is_vv | (sign(v1) == 1), "v1 should have positive charge")
    all_or_raise(~h3_is_vv | (sign(v2) == -1) | (v2.pdgId == 23),
                 "v2 should have negative charge or be Z boson")

    # assign decay products to v1 and v2, assuming that the first two decay products are from v1
    # and the last two from v2
    vdecays = ak.pad_none(vdecays, 4, axis=1)
    v1decays = vdecays[:, :2]
    v2decays = vdecays[:, 2:]

    v1_valid = (
        (ak.sum(sign(v1decays.distinctParent), axis=1) == 2) |
        (ak.sum(v1decays.distinctParent.pdgId == 23, axis=1) == 2)
    )
    all_or_raise(~h3_is_vv | v1_valid,
                 "Both parents of v1decays should have positive charge or be Z bosons")
    v2_valid = (
        (ak.sum(sign(v2decays.distinctParent), axis=1) == -2) |
        (ak.sum(v2decays.distinctParent.pdgId == 23, axis=1) == 2)
    )
    all_or_raise(~h3_is_vv | v2_valid,
                 "Both parents of v2decays should have negative charge or be Z bosons")

    #
    # build output
    #

    # name -> (particle, mask of events where it exists)
    hhhgen = {
        "h1": (h[:, 0], None),
        "h2": (h[:, 1], None),
        "h3": (h[:, 2], None),
        "b1": (h_ch[:, 0, 0], None),
        "b2": (h_ch[:, 0, 1], None),
        "b3": (h_ch[:, 1, 0], None),
        "b4": (h_ch[:, 1, 1], None),
        "b5": (h_ch[:, 2, 0], h3_is_bb),
        "b6": (h_ch[:, 2, 1], h3_is_bb),
        "v1": (v1, h3_is_vv),
        "v2": (v2, h3_is_vv),
        "v1d1": (v1decays[:, 0], h3_is_vv),
        "v1d2": (v1decays[:, 1], h3_is_vv),
        "v2d1": (v2decays[:, 0], h3_is_vv),
        "v2d2": (v2decays[:, 1], h3_is_vv),
        "tau1": (h_ch[:, 2, 0], h3_is_tautau),
        "tau2": (h_ch[:, 2, 1], h3_is_tautau),
    }

    gen_hhh_decay = ak.zip(
        {
            name: ak.zip(_to_f32_fields(obj, mask), depth_limit=1)
            for name, (obj, mask) in hhhgen.items()
        },
        depth_limit=1,
    )
    events = set_ak_column(events, "gen_hhh_decay", gen_hhh_decay)

    return events


@gen_hhh_decay.skip
def gen_hhh_decay_skip(self: Producer) -> bool:
    # skip Producer if the dataset is not a HHH dataset
    return not (self.dataset_inst.has_tag("is_hhh") or self.dataset_inst.name.startswith("hhh_"))


@producer(
    uses={"gen_hhh_decay.*.*"},
    produces={
        gen_hhh_decay,
        "gen_hhh.hhh.{pt,eta,phi,mass}",
        "gen_hhh.hh_bb.{pt,eta,phi,mass}",
        "gen_hhh.lep0.{pt,eta,phi,mass,pdgId}",
        "gen_hhh.lep1.{pt,eta,phi,mass,pdgId}",
        "gen_hhh.dilep.{pt,eta,phi,mass}",
    },
)
def gen_hhh_decay_features(self: Producer, events: ak.Array, **kwargs) -> ak.Array:
    events = self[gen_hhh_decay](events, **kwargs)

    gp = {
        field: attach_behavior(
            events.gen_hhh_decay[field], "PtEtaPhiMLorentzVector")
        for field in events.gen_hhh_decay.fields
    }

    def set_vector(events, route, vec, mask=None, fields=("pt", "eta", "phi", "mass")):
        for f in fields:
            vals = getattr(vec, f)
            if mask is not None:
                vals = ak.where(mask, vals, -10)
            events = set_ak_column_f32(events, f"{route}.{f}", vals)
        return events

    # "resonant" Higgs: by momentum conservation, the 4-vector of the s-channel H* -> HHH
    # equals the sum of the three final Higgs bosons, so m(H*) = m_HHH and pT(H*) = pT(HHH)
    events = set_vector(events, "gen_hhh.hhh", gp["h1"] + gp["h2"] + gp["h3"])

    # the two H->bb Higgs bosons
    events = set_vector(events, "gen_hhh.hh_bb", gp["h1"] + gp["h2"])

    # charged leptons from V decays, pt-ordered (for 2l2nu identical to gen_hbw_decay_features,
    # but also works for ZZ -> 2l2j where both leptons come from the same Z)
    vd_names = ["v1d1", "v1d2", "v2d1", "v2d2"]
    vd = ak.zip({
        f: ak.concatenate([gp[n][f][:, None] for n in vd_names], axis=1)
        for f in GEN_FIELDS
    })
    abs_id = abs(vd.pdgId)
    leps = vd[(abs_id == 11) | (abs_id == 13) | (abs_id == 15)]
    leps = leps[ak.argsort(leps.pt, axis=1, ascending=False)]
    n_lep = ak.num(leps, axis=1)
    leps = ak.pad_none(leps, 2, axis=1)

    def lep_vector(i):
        return attach_behavior(
            ak.zip({f: ak.fill_none(leps[:, i][f], 0.0) for f in GEN_FIELDS}),
            "PtEtaPhiMLorentzVector",
        )

    lep0 = lep_vector(0)
    lep1 = lep_vector(1)
    events = set_vector(events, "gen_hhh.lep0", lep0,
                        mask=n_lep >= 1, fields=GEN_FIELDS)
    events = set_vector(events, "gen_hhh.lep1", lep1,
                        mask=n_lep >= 2, fields=GEN_FIELDS)
    events = set_vector(events, "gen_hhh.dilep", lep0 + lep1, mask=n_lep >= 2)

    # replace nan/None by -10 for all newly produced gen_hhh columns
    for route in self.produced_columns:
        if not str(route).startswith("gen_hhh."):
            continue
        if not has_ak_column(events, route):
            logger.warning(f"Produced column {route} is missing")
            continue
        events = set_ak_column_f32(events, route, ak.fill_none(
            ak.nan_to_none(route.apply(events)), -10))

    return events


@gen_hhh_decay_features.skip
def gen_hhh_decay_features_skip(self: Producer) -> bool:
    return not (self.dataset_inst.has_tag("is_hhh") or self.dataset_inst.name.startswith("hhh_"))


@gen_hhh_decay_features.init
def gen_hhh_decay_features_init(self: Producer) -> None:
    @call_once_on_config
    def add_gen_hhh_decay_variables(config):
        # resonant Higgs (= HHH system)
        config.add_variable(
            name="gen_hhh.hhh.mass",
            binning=(60, 300., 1500.),
            unit="GeV",
            x_title=r"$m_{HHH}^{gen}$",
            aux={"overflow": True, "rebin": 2},
        )
        config.add_variable(
            name="gen_hhh.hhh.pt",
            binning=(50, 0., 500.),
            unit="GeV",
            x_title=r"$p_{T, \, HHH}^{gen}$",
            aux={"overflow": True, "rebin": 1},
        )
        config.add_variable(
            name="gen_hhh.hh_bb.mass",
            binning=(60, 200., 1400.),
            unit="GeV",
            x_title=r"$m_{HH \rightarrow 4b}^{gen}$",
            aux={"overflow": True, "rebin": 2},
        )
        # individual Higgs bosons
        for i, label in [(1, r"H_{1}(bb)"), (2, r"H_{2}(bb)"), (3, r"H_{3}")]:
            config.add_variable(
                name=f"gen_hhh_decay.h{i}.pt",
                binning=(60, 0., 600.),
                unit="GeV",
                x_title=rf"$p_{{T, \, {label}}}^{{gen}}$",
                aux={"overflow": True, "rebin": 2},
            )
        # leptons
        config.add_variable(
            name="gen_hhh.lep0.pt",
            binning=(80, 0., 400.),
            unit="GeV",
            x_title=r"$p_{T, \, lep0}^{gen}$",
            aux={"overflow": True, "rebin": 1, "x_max": 200},
        )
        config.add_variable(
            name="gen_hhh.lep1.pt",
            binning=(80, 0., 400.),
            unit="GeV",
            x_title=r"$p_{T, \, lep1}^{gen}$",
            aux={"overflow": True, "rebin": 1, "x_max": 200},
        )
        config.add_variable(
            name="gen_hhh.dilep.pt",
            binning=(80, 0., 400.),
            unit="GeV",
            x_title=r"$p_{T, \, ll}^{gen}$",
            aux={"overflow": True, "rebin": 2},
        )
        config.add_variable(
            name="gen_hhh.dilep.mass",
            binning=(80, 0., 400.),
            unit="GeV",
            x_title=r"$m_{ll}^{gen}$",
            aux={"overflow": True, "rebin": 2},
        )

    add_gen_hhh_decay_variables(self.config_inst)
