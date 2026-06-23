"""Structured OpenADMET endpoint metadata for the metadata-conditioned agent
(curated from notes/openadmet_metadata.md). Each entry: ADMET stage, unit, and a
short assay description, so the agent can reason over biological relatedness rather
than correlation alone. Mirrors the metadata view used by module/agent_tdc.py.
"""

from __future__ import annotations

META = {
    "LogD": {
        "stage": "physicochemical (lipophilicity)",
        "unit": "log10 distribution ratio (unitless)",
        "description": "Lipophilicity at a specific pH; balances aqueous solubility "
                       "with membrane permeability. Often linearly related to affinity.",
    },
    "KSOL": {
        "stage": "absorption (solubility)",
        "unit": "ug/mL",
        "description": "Kinetic solubility: how much compound dissolves under "
                       "non-equilibrium conditions. Flags poor absorption / low bioavailability.",
    },
    "HLM CLint": {
        "stage": "metabolism (hepatic clearance)",
        "unit": "mL/min/kg intrinsic clearance",
        "description": "Human liver microsomal stability; susceptibility to hepatic "
                       "metabolism, used to predict in-vivo clearance.",
    },
    "MLM CLint": {
        "stage": "metabolism (hepatic clearance)",
        "unit": "mL/min/kg intrinsic clearance",
        "description": "Mouse liver microsomal stability; in-vivo clearance prediction. "
                       "Shares mechanism with HLM (cross-species hepatic metabolism).",
    },
    "Caco-2 Permeability Papp A>B": {
        "stage": "absorption (passive permeability)",
        "unit": "1e-6 cm/s apparent permeability",
        "description": "Apical->basolateral flux across Caco-2 monolayers; mimics drug "
                       "absorption across the intestinal wall.",
    },
    "Caco-2 Permeability Efflux": {
        "stage": "absorption (active transport)",
        "unit": "efflux ratio (unitless)",
        "description": "Ratio of Papp in both directions across Caco-2 monolayers. >2 "
                       "indicates active efflux (e.g. p-glycoprotein); ~1 passive diffusion.",
    },
    "MPPB": {
        "stage": "distribution (plasma protein binding)",
        "unit": "% unbound",
        "description": "Mouse plasma protein binding; free (unbound) drug fraction in "
                       "plasma, which drives target engagement and distribution.",
    },
    "MBPB": {
        "stage": "distribution (tissue binding, brain)",
        "unit": "% unbound",
        "description": "Mouse brain protein binding; unbound fraction in brain tissue, "
                       "pharmacologically active for CNS targets. Reported as % unbound.",
    },
    "MGMB": {
        "stage": "distribution (tissue binding, muscle)",
        "unit": "% unbound",
        "description": "Mouse gastrocnemius muscle binding; free drug fraction in "
                       "skeletal muscle (relevant to DM1). Reported as % unbound.",
    },
}

# External candidate sources (ASAP antiviral-ADMET 2025 + Biogen Fang-2023 ADME).
# Disjoint molecules from OpenADMET, different labs/protocols -> same assay TYPE,
# different measurement. Mechanistically linked to an OpenADMET endpoint (noted in the
# description) but NOT the same label -- the reasoning hook for cross-dataset transfer.
EXTERNAL_META = {
    "asap:HLM": {
        "stage": "metabolism (hepatic clearance)",
        "unit": "uL/min/mg (intrinsic clearance)",
        "description": "Human liver microsomal stability from the ASAP antiviral set "
                       "(different lab/protocol). Same assay TYPE as OpenADMET 'HLM CLint'.",
    },
    "asap:MLM": {
        "stage": "metabolism (hepatic clearance)",
        "unit": "uL/min/mg (intrinsic clearance)",
        "description": "Mouse liver microsomal stability (ASAP). Same assay TYPE as "
                       "OpenADMET 'MLM CLint'; cross-species hepatic metabolism.",
    },
    "asap:KSOL": {
        "stage": "absorption (solubility)",
        "unit": "uM (kinetic solubility)",
        "description": "Kinetic solubility (ASAP). Same assay TYPE as OpenADMET 'KSOL', "
                       "different lab/units.",
    },
    "asap:LogD": {
        "stage": "physicochemical (lipophilicity)",
        "unit": "log10 distribution ratio (unitless)",
        "description": "LogD (ASAP). Same assay TYPE as OpenADMET 'LogD', different lab.",
    },
    "asap:MDR1": {
        "stage": "absorption / efflux (permeability)",
        "unit": "MDR1-MDCKII apparent permeability / efflux",
        "description": "MDR1-MDCKII permeability (ASAP). P-gp efflux transporter assay; "
                       "mechanistically related to OpenADMET Caco-2 permeability/efflux.",
    },
    "biogen:HLM": {
        "stage": "metabolism (hepatic clearance)",
        "unit": "log10 mL/min/kg (intrinsic clearance)",
        "description": "Human liver microsomal stability (Biogen Fang-2023). Same assay "
                       "TYPE as OpenADMET 'HLM CLint', different lab/protocol.",
    },
    "biogen:RLM": {
        "stage": "metabolism (hepatic clearance)",
        "unit": "log10 mL/min/kg (intrinsic clearance)",
        "description": "Rat liver microsomal stability (Biogen). Cross-species hepatic "
                       "metabolism; related to OpenADMET HLM/MLM CLint.",
    },
    "biogen:KSOL": {
        "stage": "absorption (solubility)",
        "unit": "log10 ug/mL (solubility at pH 6.8)",
        "description": "Aqueous solubility at pH 6.8 (Biogen). Same assay TYPE as "
                       "OpenADMET 'KSOL', different lab/units.",
    },
    "biogen:MDR1": {
        "stage": "absorption / efflux (permeability)",
        "unit": "log10 MDR1-MDCK efflux ratio (B-A/A-B)",
        "description": "MDR1-MDCK efflux ratio (Biogen). P-gp efflux; mechanistically "
                       "related to OpenADMET Caco-2 permeability/efflux.",
    },
    "biogen:PPB_human": {
        "stage": "distribution (plasma protein binding)",
        "unit": "log10 % unbound (human)",
        "description": "Human plasma protein binding (Biogen). Free fraction in plasma; "
                       "related to OpenADMET protein-binding endpoints (MPPB).",
    },
    "biogen:PPB_rat": {
        "stage": "distribution (plasma protein binding)",
        "unit": "log10 % unbound (rat)",
        "description": "Rat plasma protein binding (Biogen). Cross-species free fraction; "
                       "related to OpenADMET protein-binding endpoints (MPPB).",
    },
}

META = {**META, **EXTERNAL_META}
