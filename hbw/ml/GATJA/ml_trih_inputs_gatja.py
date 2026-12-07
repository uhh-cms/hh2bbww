# coding: utf-8

from __future__ import annotations
from columnflow.production.normalization import normalization_weights

import law
import functools

from columnflow.production import Producer, producer
from columnflow.util import maybe_import
from columnflow.columnar_util import set_ak_column

from hbw.production.prepare_objects import prepare_objects, prepare_hhh_bjets

from hbw.production.ml_inputs import common_ml_inputs
from columnflow.production.cms.btag import btag_wp_weights
from hbw.production.weights import event_weights
from hbw.util import IF_GATJA, IF_NOT_GATJA
from columnflow.selection.stats import increment_stats

ak = maybe_import("awkward")
np = maybe_import("numpy")
set_ak_column_f32 = functools.partial(set_ak_column, value_type=np.float32)


@producer(
    # "genTtbarId", "GenJet.*"} --> can only be used for ttbar processes
    uses={"Jet.*", "GenPart.*", "GenJet.*"},
    produces={
        "GenJet.matchClass", "GenJet.matchDR", "GenJet.matchAmbiguous",
        "Jet.matchClass", "Jet.matchDR", "Jet.matchAmbiguous",
        # For the gatja we only need the matchClass. The other ones are just procuded for the case we need them laster to check some things
    },
)
def jet_gen_matching_gatja(self: Producer, events: ak.Array, **kwargs) -> ak.Array:
    # Gen Matching of jets to gen particles (Higgs, Top, Z) and GenJets. These are required for the GATJA training.
    # The matching is done by the minimum ∆R between the jet and the gen particle or genjet
    # The matching is only done for jets that have a genJetIdx >= 0 and < n_genjets.
    # The matching is done for all jets in the event, not just the b-tagged jets
    gp = events.GenPart
    absid_all = abs(gp.pdgId)

    is_b = (absid_all == 5)
    isParton = is_b & gp.hasFlags(
        "fromHardProcess") & gp.hasFlags("isLastCopy")
    partons = gp[isParton]

    def gather_int(vals, idx, fill):
        safe_idx = ak.where(idx < 0, 0, idx)
        return ak.where(idx < 0, fill, vals[safe_idx])

    anc = partons.genPartIdxMother
    origin = ak.values_astype(ak.full_like(anc, -1), np.int8)
    resolved = ak.zeros_like(anc, dtype=bool)

    max_depth = 50
    for _ in range(max_depth):
        if ak.all(ak.flatten(anc) < 0):
            break

        anc_absid = gather_int(absid_all, anc, -1)
        is_bcopy = (anc_absid == 5)

        at_H = (anc_absid == 25)
        at_T = (anc_absid == 6)
        at_Z = (anc_absid == 23)

        decide = (~resolved) & (anc >= 0) & (~is_bcopy)
        origin = ak.where(decide & at_H, 1, origin)
        origin = ak.where(decide & at_T, 2, origin)
        origin = ak.where(decide & at_Z, 3, origin)

        resolved = resolved | decide

        next_anc = gp.genPartIdxMother[ak.where(anc >= 0, anc, 0)]
        anc = ak.where(anc >= 0, next_anc, -1)

    part_origin = origin

    partH = partons[part_origin == 1]
    partT = partons[part_origin == 2]
    partZ = partons[part_origin == 3]

    genjets = events.GenJet

    def min_dr_between(jets, ref_particles):
        pairs = ak.cartesian({"obj": jets, "ref": ref_particles}, nested=True)
        dr = pairs["obj"].delta_r(pairs["ref"])
        return ak.fill_none(ak.min(dr, axis=-1), 999.0)

    dr_stack = ak.concatenate(
        [
            min_dr_between(genjets, partH)[:, :, np.newaxis],
            min_dr_between(genjets, partT)[:, :, np.newaxis],
            min_dr_between(genjets, partZ)[:, :, np.newaxis],
        ],
        axis=-1,
    )

    best_idx = ak.argmin(dr_stack, axis=-1) + 1
    dr_sorted = ak.sort(dr_stack, axis=-1)

    best_dr = dr_sorted[:, :, 0]
    second_dr = dr_sorted[:, :, 1]

    matched = best_dr < 0.4
    matchClass = ak.values_astype(ak.where(matched, best_idx, -1), np.int8)
    matchDR = ak.values_astype(ak.where(matched, best_dr, 999.0), np.float32)

    matchAmbiguous = matched & (second_dr < 0.4)

    genjets = ak.with_field(genjets, matchClass, "matchClass")
    genjets = ak.with_field(genjets, matchDR, "matchDR")
    genjets = ak.with_field(genjets, matchAmbiguous, "matchAmbiguous")
    events["GenJet"] = genjets

    jets = events.Jet
    n_genjets = ak.num(events.GenJet, axis=1)

    valid = (jets.genJetIdx >= 0) & (jets.genJetIdx < n_genjets)
    safe_idx = ak.where(valid, jets.genJetIdx, 0)
    matched_genjets = events.GenJet[safe_idx]

    jets = ak.with_field(
        jets,
        ak.values_astype(ak.where(valid, matched_genjets.matchClass, -1),
                         np.int8),
        "matchClass",
    )

    jets = ak.with_field(
        jets,
        ak.values_astype(
            ak.where(valid, matched_genjets.matchDR, 999.0), np.float32),
        "matchDR",
    )

    jets = ak.with_field(
        jets,
        ak.where(valid, matched_genjets.matchAmbiguous, False),
        "matchAmbiguous",
    )

    events["Jet"] = jets

    print("H:", ak.sum(events.Jet.matchClass == 1),
          "T:", ak.sum(events.Jet.matchClass == 2),
          "Z:", ak.sum(events.Jet.matchClass == 3),
          "Others:", ak.sum(events.Jet.matchClass == -1))

    return events


# Input features which are required for the GATJA traning.
# The producer includes all features which are also used in the first version of the tutorial of
# Oszguar and Gamze (not all are used for the training at the moment)
# Furhtermore some additonal features are added
@producer(
    uses={
        prepare_objects,
        btag_wp_weights,
        common_ml_inputs,
        prepare_hhh_bjets,
        event_weights,
        "Jet.*",
        IF_NOT_GATJA("Jet.matchClass"),
    },
    produces={
        "event_id", "jetPT1", "jetPT2", "jetPT3", "jetPT4", "jetPT5", "jetPT6", "jetPT7", "jetPT8",
        #  "bjetPT1", "bjetPT2", "bjetPT3", "bjetPT4", "bjetPT5", "bjetPT6", "bjetPT7", "bjetPT8",
        "jetEta1", "jetEta2", "jetEta3", "jetEta4", "jetEta5", "jetEta6", "jetEta7", "jetEta8",
        # "bjetEta1", "bjetEta2", "bjetEta3", "bjetEta4", "bjetEta5", "bjetEta6", "bjetEta7", "bjetEta8",
        "leptonPT1", "leptonEta1", "leptonPT2", "leptonEta2", "leptonPhi1", "leptonPhi2",
        "bjetAverageMass", "jetAverageMass", "jetAverageMassSqr",
        "bjetAverageMassSqr", "jetHT", "bjetHT", "lightjetHT", "jetNumber", "bjetNumber",
        "jetPhi1", "jetPhi2", "jetPhi3", "jetPhi4", "jetPhi5", "jetPhi6", "jetPhi7", "jetPhi8",
        # "bjetPhi1", "bjetPhi2", "bjetPhi3", "bjetPhi4", "bjetPhi5", "bjetPhi6", "bjetPhi7", "bjetPhi8",
        # "averageDeltaEtabb", "minDeltaRjj", "minDeltaRbb",
        # "maxDeltaEtabb", "maxDeltaEtajj", "maxDeltaEtabj",
        # "minDeltaRbj", "averageDeltaEtabj", "averageDeltaRbj", "minDeltaRMassjj",
        # "minDeltaRMassbb", "minDeltaRMassbj",
        # "minDeltaRpTjj", "minDeltaRpTbb", "minDeltaRpTbj", "maxPTmassjjj", "maxPTmassjbb",
        "met", "metPhi",
        # "jetMinChiHiggsIndex1", "jetSecMinChiHiggsIndex1", "jetMinChiHiggsIndex2", "jetSecMinChiHiggsIndex2",
        # "jetMinChiHiggsIndex3", "jetSecMinChiHiggsIndex3", "jetMinChiHiggsIndex4", "jetSecMinChiHiggsIndex4",
        # "jetMinChiHiggsIndex5", "jetSecMinChiHiggsIndex5", "jetMinChiHiggsIndex6", "jetSecMinChiHiggsIndex6",
        # "jetMinChiHiggsIndex7", "jetSecMinChiHiggsIndex7", "jetMinChiHiggsIndex8", "jetSecMinChiHiggsIndex8",
        # "bjetMinChiHiggsIndex1", "bjetSecMinChiHiggsIndex1", "bjetMinChiHiggsIndex2", "bjetSecMinChiHiggsIndex2",
        # "bjetMinChiHiggsIndex3", "bjetSecMinChiHiggsIndex3", "bjetMinChiHiggsIndex4", "bjetSecMinChiHiggsIndex4",
        # "bjetMinChiHiggsIndex5", "bjetSecMinChiHiggsIndex5", "bjetMinChiHiggsIndex6", "bjetSecMinChiHiggsIndex6",
        # "bjetMinChiHiggsIndex7", "bjetSecMinChiHiggsIndex7", "bjetMinChiHiggsIndex8", "bjetSecMinChiHiggsIndex8",
        "jetBTagDisc1", "jetBTagDisc2", "jetBTagDisc3", "jetBTagDisc4", "jetBTagDisc5",
        "jetBTagDisc6", "jetBTagDisc7", "jetBTagDisc8",
        "jetBTagDisDisc1", "jetBTagDisDisc2", "jetBTagDisDisc3", "jetBTagDisDisc4",
        "jetBTagDisDisc5", "jetBTagDisDisc6", "jetBTagDisDisc7", "jetBTagDisDisc8",
        # "bjetBTagDisc1", "bjetBTagDisc2", "bjetBTagDisc3", "bjetBTagDisc4",
        # "bjetBTagDisc5", "bjetBTagDisc6", "bjetBTagDisc7", "bjetBTagDisc8",
        # "bjetBTagDisDisc1", "bjetBTagDisDisc2", "bjetBTagDisDisc3", "bjetBTagDisDisc4",
        # "bjetBTagDisDisc5", "bjetBTagDisDisc6", "bjetBTagDisDisc7", "bjetBTagDisDisc8",
        "btag_weight", "weights",
        IF_GATJA(
            "jetTopMatched1", "jetTopMatched2", "jetTopMatched3", "jetTopMatched4",
            "jetTopMatched5", "jetTopMatched6", "jetTopMatched7", "jetTopMatched8",
            # "bjetTopMatched1", "bjetTopMatched2", "bjetTopMatched3", "bjetTopMatched4",
            # "bjetTopMatched5", "bjetTopMatched6", "bjetTopMatched7", "bjetTopMatched8",
            "jetHiggsMatched1", "jetHiggsMatched2", "jetHiggsMatched3", "jetHiggsMatched4",
            "jetHiggsMatched5", "jetHiggsMatched6", "jetHiggsMatched7", "jetHiggsMatched8",
            # "bjetHiggsMatched1", "bjetHiggsMatched2", "bjetHiggsMatched3", "bjetHiggsMatched4",
            # "bjetHiggsMatched5", "bjetHiggsMatched6", "bjetHiggsMatched7", "bjetHiggsMatched8",
            "jetZMatched1", "jetZMatched2", "jetZMatched3", "jetZMatched4",
            "jetZMatched5", "jetZMatched6", "jetZMatched7", "jetZMatched8",
            # "bjetZMatched1", "bjetZMatched2", "bjetZMatched3", "bjetZMatched4",
            # "bjetZMatched5", "bjetZMatched6", "bjetZMatched7", "bjetZMatched8"
        ),
        # "jetsMass12", "jetsMass13", "jetsMass14", "jetsMass15", "jetsMass16", "jetsMass17", "jetsMass18",
        # "jetsMass23", "jetsMass24", "jetsMass25", "jetsMass26", "jetsMass27", "jetsMass28",
        # "jetsMass34", "jetsMass35", "jetsMass36", "jetsMass37", "jetsMass38",
        # "jetsMass45", "jetsMass46", "jetsMass47", "jetsMass48", "jetsMass56", "jetsMass57", "jetsMass58",
        # "jetsMass67", "jetsMass68", "jetsMass78",
        # "bjetsMass12", "bjetsMass13", "bjetsMass14", "bjetsMass15", "bjetsMass16", "bjetsMass17", "bjetsMass18",
        # "bjetsMass23", "bjetsMass24", "bjetsMass25", "bjetsMass26", "bjetsMass27", "bjetsMass28",
        # "bjetsMass34", "bjetsMass35", "bjetsMass36", "bjetsMass37", "bjetsMass38",
        # "bjetsMass45", "bjetsMass46", "bjetsMass47", "bjetsMass48", "bjetsMass56", "bjetsMass57", "bjetsMass58",
        # "bjetsMass67", "bjetsMass68", "bjetsMass78",
        "jetMass1", "jetMass2", "jetMass3", "jetMass4", "jetMass5", "jetMass6", "jetMass7", "jetMass8",
        # "bjetMass1", "bjetMass2", "bjetMass3", "bjetMass4", "bjetMass5", "bjetMass6", "bjetMass7", "bjetMass8",
    },
)
# def basis_input_features_gatja(
def gatja_input_features(
    self: Producer, events: ak.Array, **kwargs,
) -> ak.Array:
    padding_value = -10.0
    # produce common input features
    events = self[common_ml_inputs](events, **kwargs)
    events = self[prepare_hhh_bjets](events, **kwargs)
    if self.dataset_inst.is_mc:
        events = self[event_weights](events, **kwargs)
    if self.dataset_inst.is_data:  # Gepadded da Data -> hat kein MC Gewicht
        events = set_ak_column_f32(
            events, "weights", ak.ones_like(events.mli_n_jet))
        events = set_ak_column_f32(
            events, "btag_weight", ak.ones_like(events.mli_n_jet))
    # add behavior and define new collections (e.g. Lepton)
    events = self[prepare_objects](events, **kwargs)
    jet_mask = (events.Jet["pt"] < 10_000) & (abs(events.Jet["eta"]) < 2.5)
    if self.dataset_inst.is_mc:
        events = self[btag_wp_weights](events, jet_mask=jet_mask, **kwargs)
    jets = events.Jet
    padded_jets = ak.pad_none(jets, 8)
    padded_lepton = ak.pad_none(events.Lepton, 2)
    btag_column = self.config_inst.x.btag_column
    btag_wp_score = self.config_inst.x.btag_wp_score
    is_bjet = events.Jet[btag_column] >= btag_wp_score
    bjets = events.Jet[is_bjet]
    # padded_bjets = ak.pad_none(bjets, 8)
    n_bjets = ak.num(bjets, axis=1)

    # j1, j2 = ak.unzip(ak.combinations(events.Jet, 2))
    # d_eta_jet_pairs = (j1.eta - j2.eta)
    # deltaR_jj = j1.delta_r(j2)

    # b1, b2 = ak.unzip(ak.combinations(bjets, 2))
    # d_eta_bjet_pairs = (b1.eta - b2.eta)
    # # d_phi_bjet_pairs = (b1.delta_phi(b2))
    # deltaR_bb = b1.delta_r(b2)

    # b_mix, j_mix = ak.unzip(ak.cartesian([bjets, events.Jet]))
    # deltaR_bj = b_mix.delta_r(j_mix)

    # j1_3, j2_3, j3_3 = ak.unzip(ak.combinations(events.Jet, 3))
    # j_cart, bb_cart = ak.unzip(ak.cartesian([events.Jet, ak.combinations(bjets, 2)]))
    # b1_cart, b2_cart = ak.unzip(bb_cart)

    events = set_ak_column_f32(events, "event_id", events.event)

    for i in range(8):
        events = set_ak_column_f32(
            events, f"jetPT{i+1}", ak.fill_none(padded_jets["pt"][:, i], padding_value))
        # events = set_ak_column_f32(events, f"bjetPT{i+1}", ak.fill_none(padded_bjets["pt"][:, i], -10.0))
        events = set_ak_column_f32(
            events, f"jetEta{i+1}", ak.fill_none(padded_jets["eta"][:, i], padding_value))
        # events = set_ak_column_f32(events, f"bjetEta{i+1}", ak.fill_none(padded_bjets["eta"][:, i], -6.0))
        events = set_ak_column_f32(
            events, f"jetPhi{i+1}", ak.fill_none(padded_jets["phi"][:, i], padding_value))
        # events = set_ak_column_f32(events, f"bjetPhi{i+1}", ak.fill_none(padded_bjets["phi"][:, i], -6.0))

    for i in range(2):
        events = set_ak_column_f32(
            events, f"leptonPT{i+1}", ak.fill_none(padded_lepton["pt"][:, i], padding_value))
        events = set_ak_column_f32(
            events, f"leptonEta{i+1}", ak.fill_none(padded_lepton["eta"][:, i], padding_value))
        events = set_ak_column_f32(
            events, f"leptonPhi{i+1}", ak.fill_none(padded_lepton["phi"][:, i], padding_value))

    bjetaveragemass = ak.mean(bjets.mass, axis=1)
    events = set_ak_column_f32(events, "bjetAverageMass", ak.fill_none(
        ak.nan_to_none(bjetaveragemass), padding_value))
    jetaveragemass = ak.mean(jets.mass, axis=1)

    events = set_ak_column_f32(
        events, "jetAverageMass", ak.where(
            ak.num(events.Jet) > 0, ak.sum(events.Jet.mass, axis=1) /
            ak.num(events.Jet), padding_value,
        ),
    )
    events = set_ak_column_f32(
        events, "bjetAverageMassSqr", ak.fill_none(
            ak.nan_to_none(bjetaveragemass * bjetaveragemass *
                           ak.num(bjets)), padding_value,
        ),
    )
    events = set_ak_column_f32(
        events, "jetAverageMassSqr", ak.fill_none(ak.nan_to_none(
            jetaveragemass * jetaveragemass * ak.num(jets)), padding_value),
    )
    events = set_ak_column_f32(events, "jetHT", ak.sum(jets.pt, axis=1))
    events = set_ak_column_f32(events, "bjetHT", ak.sum(bjets.pt, axis=1))
    events = set_ak_column_f32(
        events, "lightjetHT", ak.sum(events.Lightjet.pt, axis=1))
    events = ak.with_field(events, ak.num(events.Jet), "jetNumber")
    n_bjets = ak.num(bjets, axis=1)
    events = ak.with_field(events, n_bjets, "bjetNumber")
    # events = set_ak_column_f32(
    #     events, "averageDeltaEtabb", ak.fill_none(ak.nan_to_none(ak.mean(abs(d_eta_bjet_pairs), axis=1)), -6.0),
    # )
    # events = set_ak_column_f32(events, "minDeltaRjj", ak.fill_none(ak.nan_to_none(ak.min(deltaR_jj, axis=1)), -6.0))
    # events = set_ak_column_f32(events, "minDeltaRbb", ak.fill_none(ak.nan_to_none(ak.min(deltaR_bb, axis=1)), -6.0))
    # events = set_ak_column_f32(
    #     events, "maxDeltaEtabb", ak.fill_none(ak.nan_to_none(ak.max(abs(d_eta_bjet_pairs), axis=1)), -6.0),
    # )
    # events = set_ak_column_f32(
    #     events, "maxDeltaEtajj", ak.fill_none(ak.nan_to_none(ak.max(abs(d_eta_jet_pairs), axis=1)), -6.0),
    # )
    # events = set_ak_column_f32(
    #     events, "maxDeltaEtabj", ak.fill_none(ak.nan_to_none(ak.max(abs(b_mix.eta - j_mix.eta), axis=1)), -6.0),
    # )
    # events = set_ak_column_f32(events, "minDeltaRbj", ak.fill_none(ak.nan_to_none(ak.min(deltaR_bj, axis=1)), -6.0))
    # events = set_ak_column_f32(
    #     events, "averageDeltaEtabj", ak.fill_none(ak.nan_to_none(ak.mean(abs(b_mix.eta - j_mix.eta), axis=1)), -6.0),
    # )
    # events = set_ak_column_f32(
    #     events, "averageDeltaRbj", ak.fill_none(ak.nan_to_none(ak.mean(deltaR_bj, axis=1)), -6.0),
    # )

    # mask_min_dR_jj = deltaR_jj == ak.min(deltaR_jj, axis=1, keepdims=True)
    # # Invariant mass of jet pair with smallest ΔR
    # events = set_ak_column_f32(events, "minDeltaRMassjj", ak.fill_none(ak.firsts((j1 + j2).mass[mask_min_dR_jj]), -6.0))
    # mask_min_dR_bb = deltaR_bb == ak.min(deltaR_bb, axis=1, keepdims=True)
    # mask_min_dR_bj = deltaR_bj == ak.min(deltaR_bj, axis=1, keepdims=True)
    # # Invariant mass of b-jet pair with smallest ΔR
    # events = set_ak_column_f32(
    #     events, "minDeltaRMassbb", ak.fill_none(ak.firsts((b1 + b2).mass[mask_min_dR_bb]), -6.0),
    # )
    # # Invariant mass of jet+bjet-pair pair with
    # events = set_ak_column_f32(
    #     events, "minDeltaRMassbj", ak.fill_none(ak.firsts((b_mix + j_mix).mass[mask_min_dR_bj]), -6.0),
    # )
    # # Combined transverse momentum of jet pair with smallest ΔR
    # events = set_ak_column_f32(events, "minDeltaRpTjj", ak.fill_none(ak.firsts((j1.pt + j2.pt)[mask_min_dR_jj]), -6.0))
    # # Combined transverse momentum of b-jet pair with smallest ΔR
    # events = set_ak_column_f32(events, "minDeltaRpTbb", ak.fill_none(ak.firsts((b1.pt + b2.pt)[mask_min_dR_bb]), -6.0))
    # # Combined transverse momentum of jet+bjet-pair pair with smallest ΔR
    # events = set_ak_column_f32(
    #     events, "minDeltaRpTbj", ak.fill_none(ak.firsts((b_mix.pt + j_mix.pt)[mask_min_dR_bj]), -6.0),
    # )
    # pt_jjj = j1_3.pt + j2_3.pt + j3_3.pt
    # mask_max_pT_jjj = (pt_jjj) == ak.max(pt_jjj, axis=1, keepdims=True)
    # # Mass of 3-jet system with highest total pT (boosted object candidate)
    # events = set_ak_column_f32(
    #     events, "maxPTmassjjj", ak.fill_none(ak.firsts((j1_3 + j2_3 + j3_3).mass[mask_max_pT_jjj]), -6.0),
    # )
    # pt_jbb = j_cart.pt + b1_cart.pt + b2_cart.pt
    # mask_max_pT_jbb = (pt_jbb) == ak.max(pt_jbb, axis=1, keepdims=True)
    # # Mass of system (1 jet + 2 b-jets) with highest total pT
    # events = set_ak_column_f32(
    #     events, "maxPTmassjbb", ak.fill_none(ak.firsts((j_cart + b1_cart + b2_cart).mass[mask_max_pT_jbb]), -6.0),
    # )
    events = set_ak_column_f32(events, "met", events.mli_met_pt)
    events = set_ak_column_f32(events, "metPhi", events.mli_met_phi)
    events = set_ak_column_f32(events, "btag_weight", events.btag_weight)
    if self.dataset_inst.is_mc:
        events = set_ak_column_f32(
            events, "weights", events.stitched_normalization_weight)

    # def chi2_higgs_indices(events, objs, padded_objs, prefix, n_pad=8):
    #     n_objs = ak.num(objs, axis=1)

    #     objs_i = padded_objs[:, :, np.newaxis]
    #     objs_j = padded_objs[:, np.newaxis, :]

    #     dipair_mass = ak.without_parameters((objs_i + objs_j).mass)

    #     idx = ak.local_index(padded_objs, axis=1)
    #     idx_i = idx[:, :, np.newaxis]
    #     idx_j = idx[:, np.newaxis, :]

    #     valid = ~ak.is_none(padded_objs.pt, axis=1)
    #     valid_i = valid[:, :, np.newaxis]
    #     valid_j = valid[:, np.newaxis, :]

    #     pair_valid = valid_i & valid_j & (idx_i != idx_j)

    #     chi2_matrix = ((dipair_mass - mass_higgs) / sigma) ** 2
    #     chi2_matrix = ak.where(pair_valid, ak.fill_none(chi2_matrix, np.inf), np.inf)

    #     min_idx = ak.argmin(chi2_matrix, axis=2)
    #     min_idx_filled = ak.fill_none(min_idx, -6.0)

    #     mask_sec = idx_j != min_idx_filled[:, :, np.newaxis]
    #     chi2_matrix_sec = ak.where(mask_sec, chi2_matrix, np.inf)
    #     sec_min_idx_filled = ak.fill_none(ak.argmin(chi2_matrix_sec, axis=2), -6.0)

    #     min_chi = ak.min(chi2_matrix, axis=2)
    #     min_idx_final = ak.where(min_chi != np.inf, min_idx_filled, -6)

    #     sec_chi = ak.min(chi2_matrix_sec, axis=2)
    #     sec_min_idx_final = ak.where(sec_chi != np.inf, sec_min_idx_filled, -6.0)

    #     for i in range(n_pad):
    #         obj_exists = n_objs > i
    #         mi_out = ak.where(obj_exists, min_idx_final[:, i], -6.0)
    #         si_out = ak.where(obj_exists, sec_min_idx_final[:, i], -6.0)
    #         events = set_ak_column_f32(events, f"{prefix}MinChiHiggsIndex{i+1}", mi_out)
    #         events = set_ak_column_f32(events, f"{prefix}SecMinChiHiggsIndex{i+1}", si_out)
    #     return events

    # events = chi2_higgs_indices(events, jets, padded_jets, "jet")
    # events = chi2_higgs_indices(events, bjets, padded_bjets, "bjet")

    for i in range(8):
        mass_filled = ak.fill_none(padded_jets.mass[:, i], padding_value)
        events = set_ak_column_f32(events, f"jetMass{i+1}", mass_filled)
        # mass_filled = ak.fill_none(padded_bjets.mass[:, i], -6.0)
        # events = set_ak_column_f32(events, f"bjetMass{i+1}", mass_filled)

    for i in range(8):
        events = set_ak_column_f32(
            events, f"jetBTagDisc{i+1}", ak.fill_none(padded_jets.btagUParTAK4B[:, i], padding_value))
        # events = set_ak_column_f32(events, f"bjetBTagDisc{i+1}", ak.fill_none(padded_bjets.btagUParTAK4B[:, i], -6.0))
        events = set_ak_column_f32(
            events, f"jetBTagDisDisc{i+1}", ak.fill_none(
                padded_jets.discrete_b_score[:, i], padding_value),
        )
        # events = set_ak_column_f32(
        #     events, f"bjetBTagDisDisc{i+1}", ak.fill_none(padded_bjets.discrete_b_score[:, i], -6.0),
        # )
    if self.dataset_inst.is_mc:
        match_class = ak.fill_none(ak.pad_none(
            jets.matchClass, 8, clip=True), padding_value)

        top = ak.values_astype(match_class == 2, "float32")
        z = ak.values_astype(match_class == 3, "float32")
        higgs = ak.values_astype(match_class == 1, "float32")

        for i in range(8):
            events = set_ak_column_f32(
                events, f"jetTopMatched{i+1}", top[:, i])
            events = set_ak_column_f32(events, f"jetZMatched{i+1}", z[:, i])
            events = set_ak_column_f32(
                events, f"jetHiggsMatched{i+1}", higgs[:, i])

        # match_class_bjet = ak.fill_none(ak.pad_none(bjets.matchClass, 8, clip=True), -1)

        # top_bjet = ak.values_astype(match_class_bjet == 2, "float32")
        # z_bjet = ak.values_astype(match_class_bjet == 3, "float32")
        # higgs_bjet = ak.values_astype(match_class_bjet == 1, "float32")

        # for i in range(8):
        #     events = set_ak_column_f32(events, f"bjetTopMatched{i+1}", top_bjet[:, i])
        #     events = set_ak_column_f32(events, f"bjetZMatched{i+1}", z_bjet[:, i])
        #     events = set_ak_column_f32(events, f"bjetHiggsMatched{i+1}", higgs_bjet[:, i])

    # pair_mass_matrix = ak.without_parameters(
    #     (padded_jets[:, :, np.newaxis] + padded_jets[:, np.newaxis, :]).mass,
    # )
    # for i in range(8):
    #     for j in range(i + 1, 8):
    #         events = set_ak_column_f32(
    #             events, f"jetsMass{i+1}{j+1}",
    #             ak.fill_none(pair_mass_matrix[:, i, j], padding_value),
    #         )

    # pair_bmass_matrix = ak.without_parameters(
    #     (padded_bjets[:, :, np.newaxis] + padded_bjets[:, np.newaxis, :]).mass,
    # )
    # for i in range(8):
    #     for j in range(i + 1, 8):
    #         events = set_ak_column_f32(
    #             events, f"bjetsMass{i+1}{j+1}",
    #             ak.fill_none(pair_bmass_matrix[:, i, j], -6.0),
    #         )

    return events


# Extended input features for the gatja training (higher level input features)
@producer(
    uses={
        common_ml_inputs,
        prepare_hhh_bjets,
        "Jet.*",
    },
    produces={
        gatja_input_features,
        "jetdRmin1", "jetdRmin2", "jetdRmin3", "jetdRmin4", "jetdRmin5", "jetdRmin6", "jetdRmin7", "jetdRmin8",
        "jetdRminmass1", "jetdRminmass2", "jetdRminmass3", "jetdRminmass4",
        "jetdRminmass5", "jetdRminmass6", "jetdRminmass7", "jetdRminmass8",
        "jetdRminbtag1", "jetdRminbtag2", "jetdRminbtag3", "jetdRminbtag4",
        "jetdRminbtag5", "jetdRminbtag6", "jetdRminbtag7", "jetdRminbtag8",
        "jet125mindmjj1", "jet125mindmjj2", "jet125mindmjj3", "jet125mindmjj4",
        "jet125mindmjj5", "jet125mindmjj6", "jet125mindmjj7", "jet125mindmjj8",
        "jet125minmjjbtag1", "jet125minmjjbtag2", "jet125minmjjbtag3", "jet125minmjjbtag4",
        "jet125minmjjbtag5", "jet125minmjjbtag6", "jet125minmjjbtag7", "jet125minmjjbtag8",
        "jetbPartnermin125dm1", "jetbPartnermin125dm2", "jetbPartnermin125dm3", "jetbPartnermin125dm4",
        "jetbPartnermin125dm5", "jetbPartnermin125dm6", "jetbPartnermin125dm7", "jetbPartnermin125dm8",
        "jetbPartnermin125btag1", "jetbPartnermin125btag2", "jetbPartnermin125btag3", "jetbPartnermin125btag4",
        "jetbPartnermin125btag5", "jetbPartnermin125btag6", "jetbPartnermin125btag7", "jetbPartnermin125btag8",
        "jetbPartnermin125dR1", "jetbPartnermin125dR2", "jetbPartnermin125dR3", "jetbPartnermin125dR4",
        "jetbPartnermin125dR5", "jetbPartnermin125dR6", "jetbPartnermin125dR7", "jetbPartnermin125dR8",
        "jetbPartnermin125pt1", "jetbPartnermin125pt2", "jetbPartnermin125pt3", "jetbPartnermin125pt4",
        "jetbPartnermin125pt5", "jetbPartnermin125pt6", "jetbPartnermin125pt7", "jetbPartnermin125pt8",
        "jetlep1dR1", "jetlep1dR2", "jetlep1dR3", "jetlep1dR4", "jetlep1dR5", "jetlep1dR6", "jetlep1dR7", "jetlep1dR8",
        "jetlep2dR1", "jetlep2dR2", "jetlep2dR3", "jetlep2dR4", "jetlep2dR5", "jetlep2dR6", "jetlep2dR7", "jetlep2dR8",
        "jetlep1mass1", "jetlep1mass2", "jetlep1mass3", "jetlep1mass4", "jetlep1mass5", "jetlep1mass6", "jetlep1mass7", "jetlep1mass8",
        "jetlep2mass1", "jetlep2mass2", "jetlep2mass3", "jetlep2mass4", "jetlep2mass5", "jetlep2mass6", "jetlep2mass7", "jetlep2mass8",
        "m_ll", "pt_ll", "dR_ll",
        "lepmTmet1", "lepmTmet2", "lepdphimet1", "lepdphimet2",
    },
)
def input_features_extension_pair_relations_discret(self: Producer, events: ak.Array, **kwargs) -> ak.Array:
    mass_higgs = 125.0
    padding_value = -10.0
    padding_value_2 = -999.0

    events = self[common_ml_inputs](events, **kwargs)
    events = self[prepare_hhh_bjets](events, **kwargs)

    btag_column = self.config_inst.x.btag_column
    btag_wp_score = self.config_inst.x.btag_wp_score

    padded_jets = ak.pad_none(events.Jet, 8, clip=True)
    jet_exists = ~ak.is_none(padded_jets, axis=1)

    padded_lepton = ak.pad_none(events.Lepton, 2)
    lepton1, lepton2 = padded_lepton[:, 0], padded_lepton[:, 1]

    def per_jet(x, no_partner):
        return ak.where(jet_exists, ak.fill_none(x, no_partner), padding_value)

    def take_argmin(values, key):
        i = ak.argmin(key, axis=2, keepdims=True)
        return ak.firsts(values[i], axis=2)

    jets_a = padded_jets[:, :, np.newaxis]
    jets_b = padded_jets[:, np.newaxis, :]
    idx = ak.local_index(padded_jets, axis=1)
    off_diag = idx[:, :, np.newaxis] != idx[:, np.newaxis, :]

    def pair_matrix(values):
        values_without_parameters = ak.without_parameters(values)
        broadcasted_values, _ = ak.broadcast_arrays(
            values_without_parameters,
            off_diag,
        )
        pair_values = ak.mask(broadcasted_values, off_diag)
        return pair_values

    dijet = jets_a + jets_b
    m_jj = pair_matrix(dijet.mass)
    pt_jj = pair_matrix(dijet.pt)
    dr_jj = pair_matrix(jets_a.delta_r(jets_b))
    partner_score = pair_matrix(jets_b.discrete_b_score)
    partner_is_b = ak.fill_none(pair_matrix(
        jets_b[btag_column]) >= btag_wp_score, False)
    dm_jj_125 = abs(m_jj - mass_higgs)

    jet_features = {
        "dRmin": per_jet(ak.min(dr_jj, axis=2), padding_value),
        "dRminmass": per_jet(take_argmin(m_jj, dr_jj), padding_value),
        "dRminbtag": per_jet(take_argmin(partner_score, dr_jj), padding_value),
        "125mindmjj": per_jet(ak.min(dm_jj_125, axis=2), padding_value_2),
        "125minmjjbtag": per_jet(take_argmin(partner_score, dm_jj_125), padding_value),
    }

    # b-tagged partner with m_jj closest to m_h
    b_key = ak.mask(dm_jj_125, partner_is_b)
    jet_features["bPartnermin125dm"] = per_jet(
        take_argmin(m_jj - mass_higgs, b_key), padding_value)
    jet_features["bPartnermin125btag"] = per_jet(
        take_argmin(partner_score, b_key), padding_value)
    jet_features["bPartnermin125dR"] = per_jet(
        take_argmin(dr_jj, b_key), padding_value)
    jet_features["bPartnermin125pt"] = per_jet(
        take_argmin(pt_jj, b_key), padding_value)

    jets_vector = ak.with_name(padded_jets, "PtEtaPhiMLorentzVector")

    def jet_lepton_features(lepton):
        lepton = lepton[:, np.newaxis]
        delta_r = padded_jets.delta_r(lepton)
        delta_r = ak.fill_none(delta_r, padding_value)
        mass = (jets_vector + lepton).mass
        mass = ak.fill_none(mass, padding_value)
        return delta_r, mass

    lepton1_dR, lepton1_mass = jet_lepton_features(lepton1)
    lepton2_dR, lepton2_mass = jet_lepton_features(lepton2)

    lepton1_closer = ((lepton1_dR != padding_value) & (
        (lepton2_dR == padding_value) | (lepton1_dR <= lepton2_dR)))
    jet_features["lep1dR"] = per_jet(lepton1_dR, padding_value)
    jet_features["lep1mass"] = per_jet(lepton1_mass, padding_value)
    jet_features["lep2dR"] = per_jet(lepton2_dR, padding_value)
    jet_features["lep2mass"] = per_jet(lepton2_mass, padding_value)
    jet_features["lepmindR"] = per_jet(
        ak.where(lepton1_closer, lepton1_dR, lepton2_dR), padding_value)
    jet_features["lepmindRmass"] = per_jet(
        ak.where(lepton1_closer, lepton1_mass, lepton2_mass), padding_value)

    for i in range(8):
        for name, val in jet_features.items():
            events = set_ak_column_f32(events, f"jet{name}{i+1}", val[:, i])

    for k, lepton in ((1, lepton1), (2, lepton2)):
        dphi_met = (lepton.phi - events.mli_met_phi +
                    np.pi) % (2 * np.pi) - np.pi
        mt_met = np.sqrt(2 * lepton.pt * events.mli_met_pt *
                         (1 - np.cos(dphi_met)))
        lep_features = {
            "mTmet": ak.fill_none(mt_met, padding_value),
            "dphimet": ak.fill_none(abs(dphi_met), padding_value),
        }
        for name, val in lep_features.items():
            events = set_ak_column_f32(events, f"lep{name}{k}", val)

    dilepton = lepton1 + lepton2
    events = set_ak_column_f32(
        events, "m_ll", ak.fill_none(dilepton.mass, padding_value))
    events = set_ak_column_f32(
        events, "pt_ll", ak.fill_none(dilepton.pt, padding_value))
    events = set_ak_column_f32(events, "dR_ll", ak.fill_none(
        lepton1.delta_r(lepton2), padding_value))
    return events


@producer(
    uses={increment_stats, "process_id", "fold_indices",
          "event_weight", "bjetNumber", "leptonPT2"},
)
def gatja_prepml_bjet_lepton(
    self: Producer,
    events: ak.Array,
    task: law.Task,
    stats: dict = {},
    fold_indices: ak.Array | None = None,
    ml_model_inst=None,
    **kwargs,
) -> ak.Array:

    if task.task_family == "cf.PrepareMLEvents":
        # Select events with at least 3 jets for gatja training
        bjet_mask = events.bjetNumber >= 3
        lepton_mask = events.leptonPT2 > 15

        mask = bjet_mask & lepton_mask
        events = events[mask]

    weight_map = {
        "num_events": Ellipsis,
    }
    if task.dataset_inst.is_mc:
        weight = events.event_weight
        stats["sum_weights"] += float(ak.sum(weight, axis=0))
        weight_map["sum_weights"] = weight
        weight_map["sum_pos_weights"] = (weight, weight > 0)
        weight_map["sum_abs_weights"] = np.abs(weight)
        weight_map["num_events_pos_weights"] = weight > 0

    group_map = {
        "process": {
            "values": events.process_id,
            "mask_fn": (lambda v: events.process_id == v),
        },
        "fold": {
            "values": events.fold_indices,
            "mask_fn": (lambda v: events.fold_indices == v),
            "combinations_only": True,
        },
    }

    self[increment_stats](
        events,
        None,
        stats,
        weight_map=weight_map,
        group_map=group_map,
        group_combinations=[("process", "fold")],
        **kwargs,
    )

    for key in list(weight_map.keys()):
        stats.pop(key, None)

    return events


@producer(
    uses={normalization_weights},
    produces={normalization_weights, "event_weight"},
    mc_only=True,
)
def gatja_event_weight(self: Producer, events: ak.Array, **kwargs) -> ak.Array:
    # Not directly used in the Gatja Training -> Event weights are required for the usual ML Training
    # In Gatja this is just used as a placeholder
    events = self[normalization_weights](events, **kwargs)
    events = set_ak_column(events, "event_weight",
                           events.normalization_weight, value_type=np.float32)
    return events
