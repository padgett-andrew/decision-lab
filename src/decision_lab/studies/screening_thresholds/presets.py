"""Rigorously cited empirical benchmark presets for Study 02 (Screening & Decision Thresholds)."""

from __future__ import annotations

from dataclasses import dataclass

from decision_lab.studies.screening_thresholds.citations import (
    ACR_WBMRI_2023,
    CASSCELLS_1978,
    DAL_POZZOLO_2018,
    ERSPC_2014,
    FENTON_2018,
    FRPS_2018_2023,
    GIBSON_BMJ_2018,
    GIGERENZER_HOFFRAGE_1995,
    GREENBLATT_AI_CONTROL_2024,
    KWEE_KWEE_2019,
    LEHMAN_BCSC_2017,
    METHODOLOGY_CITATIONS,
    NELSON_BCSC_2016,
    PROMIS_2017,
    USPSTF_BREAST_2016,
    USPSTF_PSA_2018,
    ZHENG_LLM_JUDGE_2023,
    ZUGNI_2020,
    Citation,
)
from decision_lab.studies.screening_thresholds.models import CostStructure, TestOperatingChars

__all__ = [
    "Citation",
    "METHODOLOGY_CITATIONS",
    "PRESETS",
    "PRESETS_BY_ID",
    "ScreeningPreset",
    "get_preset",
]


@dataclass(frozen=True)
class ScreeningPreset:
    """Complete empirical screening benchmark with 2-stage operating characteristics and citations."""

    id: str
    name: str
    short_name: str
    domain: str
    tagline: str
    summary: str
    cost_unit: str
    cost_unit_detail: str
    test1_label: str
    test2_label: str
    intervention_label: str
    prevalence: float
    test1: TestOperatingChars
    test2: TestOperatingChars
    costs: CostStructure
    default_rho: float
    citations: tuple[Citation, ...]


PRESETS: tuple[ScreeningPreset, ...] = (
    ScreeningPreset(
        id="psa_screening",
        name="PSA Prostate Cancer Screening (Men 55–69)",
        short_name="PSA (55–69)",
        domain="Clinical Screening",
        tagline=(
            "Single-stage PSA-to-biopsy carries net harm; mpMRI triage rescues positive value if "
            "independent, but even rho = 0.10 pushes it back to break-even."
        ),
        summary=(
            "In asymptomatic men aged 55–69, single-round PSA >= 4.0 ng/mL flags 135 per 1,000 "
            "men, yet 86.7% of flags do not represent clinically significant prostate cancer (and "
            "20–50% of diagnosed cases are indolent overdiagnoses). Adding multiparametric MRI "
            "triage (PROMIS trial: 93% sensitivity, 41% specificity) before biopsy cuts unnecessary "
            "biopsies by 41.0% under independence (net positive value) and 34.6% at rho = 0.10—"
            "where expected loss (0.2127) sits right on the knife-edge of not screening (0.2125, "
            "crossover at 2.50% prior risk)."
        ),
        cost_unit="harm units",
        cost_unit_detail="1.0 = unnecessary biopsy & overtreatment disutility",
        test1_label="Serum PSA >= 4.0 ng/mL",
        test2_label="Multiparametric MRI Triage",
        intervention_label="Prostate Biopsy & Treatment",
        prevalence=0.025,
        test1=TestOperatingChars(sensitivity=0.72, specificity=0.88, cost=0.04),
        test2=TestOperatingChars(sensitivity=0.93, specificity=0.41, cost=0.20),
        costs=CostStructure(fp_cost=1.0, fn_cost=8.5),
        default_rho=0.10,
        citations=(USPSTF_PSA_2018, FENTON_2018, ERSPC_2014, PROMIS_2017),
    ),
    ScreeningPreset(
        id="mammography_40s",
        name="Screening Mammography, Age 40–49 (BCSC)",
        short_name="Mammography 40–49",
        domain="Clinical Screening",
        tagline="Low base rate (4.0 per 1,000) means 97% of initial recalls are false alarms.",
        summary=(
            "BCSC registry benchmarks for women aged 40–49 show ~4.0 screen-detectable + interval "
            "cancers per 1,000 exams, ~73% sensitivity, and ~97.6 false-positive recalls per 1,000 "
            "(90.2% specificity) due to higher breast density. That puts initial recall PPV at ~2.9%, "
            "making diagnostic mammography + targeted ultrasound triage essential before biopsy."
        ),
        cost_unit="harm units",
        cost_unit_detail="1.0 = unnecessary biopsy & diagnostic workup disutility",
        test1_label="Screening Mammogram",
        test2_label="Diagnostic Views + Ultrasound",
        intervention_label="Core Needle Biopsy",
        prevalence=0.0040,
        test1=TestOperatingChars(sensitivity=0.73, specificity=0.902, cost=0.06),
        test2=TestOperatingChars(sensitivity=0.92, specificity=0.85, cost=0.25),
        costs=CostStructure(fp_cost=1.0, fn_cost=60.0),
        default_rho=0.15,
        citations=(NELSON_BCSC_2016, LEHMAN_BCSC_2017),
    ),
    ScreeningPreset(
        id="mammography_60s",
        name="Screening Mammography, Age 60–69 (BCSC)",
        short_name="Mammography 60–69",
        domain="Clinical Screening",
        tagline="Same screening test, 2.1x higher base rate: PPV nearly triples from 2.9% to 8.4%.",
        summary=(
            "Compared directly with age 40–49 on the same BCSC screening registry, women aged 60–69 "
            "have more than double the underlying single-round prevalence (8.5 vs. 4.0 per 1,000) "
            "and lower breast density (sensitivity rises to ~84%, specificity to ~92.1%, ~79 false "
            "positives per 1,000). Initial recall PPV jumps nearly 3x and net benefit vs. no "
            "screening expands more than 5x."
        ),
        cost_unit="harm units",
        cost_unit_detail="1.0 = unnecessary biopsy & diagnostic workup disutility",
        test1_label="Screening Mammogram",
        test2_label="Diagnostic Views + Ultrasound",
        intervention_label="Core Needle Biopsy",
        prevalence=0.0085,
        test1=TestOperatingChars(sensitivity=0.84, specificity=0.921, cost=0.06),
        test2=TestOperatingChars(sensitivity=0.94, specificity=0.87, cost=0.25),
        costs=CostStructure(fp_cost=1.0, fn_cost=60.0),
        default_rho=0.10,
        citations=(NELSON_BCSC_2016, USPSTF_BREAST_2016),
    ),
    ScreeningPreset(
        id="whole_body_mri",
        name="Elective Whole-Body MRI Screening (Asymptomatic Adults)",
        short_name="Whole-Body MRI",
        domain="Clinical Screening",
        tagline=(
            "~31% incidentaloma rate vs. 1.5% base rate: PPV collapses to 4.1% and scanning destroys net value."
        ),
        summary=(
            "Meta-analyses of elective whole-body MRI in asymptomatic adults find ~30–32% with "
            "indeterminate or critical incidental findings requiring follow-up, yet only ~1.1–1.8% "
            "with confirmed malignancy or serious actionable pathology (Kwee & Kwee 2019; Zugni "
            "et al. 2020; Gibson et al. 2018). At 1.5% base rate (85% Se, 70% Sp), 1,000 scans "
            "generate 295.5 false-positive incidentalomas for 12.8 true positives (PPV 4.1%). "
            "Because scan and cascade costs outweigh expected gain (ACR 2023), skipping the scan "
            "beats both single- and two-stage pathways until prior risk exceeds 2.7% (e.g., "
            "hereditary syndromes)."
        ),
        cost_unit="harm units",
        cost_unit_detail="1.0 = unnecessary biopsy & diagnostic cascade disutility",
        test1_label="Elective Whole-Body MRI",
        test2_label="Targeted Contrast MRI / CT Workup",
        intervention_label="Invasive Biopsy / Intervention",
        prevalence=0.015,
        test1=TestOperatingChars(sensitivity=0.85, specificity=0.70, cost=0.25),
        test2=TestOperatingChars(sensitivity=0.90, specificity=0.85, cost=0.35),
        costs=CostStructure(fp_cost=1.0, fn_cost=20.0),
        default_rho=0.25,
        citations=(KWEE_KWEE_2019, ZUGNI_2020, GIBSON_BMJ_2018, ACR_WBMRI_2023),
    ),
    ScreeningPreset(
        id="rare_disease",
        name="Rare Condition Population Screen (99% / 99%)",
        short_name="Rare Condition (0.1%)",
        domain="Bayesian Benchmark",
        tagline="The classic 99%/99% illusion: at 0.1% prevalence, PPV collapses to 9.0%.",
        summary=(
            "At 1-in-1,000 prevalence, even a '99% accurate' test (99% sensitivity, 99% specificity) "
            "yields 0.99 true positives and 9.99 false positives per 1,000 screened—a PPV of just "
            "9.02% (99 / 1,098). Acting directly on a single positive test incurs 51% higher expected "
            "loss than not testing at all; an orthogonal confirmatory assay rescues net benefit only "
            "if its error correlation rho stays low."
        ),
        cost_unit="cost units",
        cost_unit_detail="Normalized 10:1 FN-to-FP harm ratio (p* = 9.09%)",
        test1_label="99%/99% Population Screen",
        test2_label="Orthogonal Confirmatory Assay",
        intervention_label="Invasive / High-Risk Treatment",
        prevalence=0.001,
        test1=TestOperatingChars(sensitivity=0.99, specificity=0.99, cost=0.05),
        test2=TestOperatingChars(sensitivity=0.98, specificity=0.995, cost=2.0),
        costs=CostStructure(fp_cost=10.0, fn_cost=100.0),
        default_rho=0.20,
        citations=(CASSCELLS_1978, GIGERENZER_HOFFRAGE_1995),
    ),
    ScreeningPreset(
        id="payment_fraud",
        name="Payment Fraud Alert Triage (0.15% Base Rate)",
        short_name="Payment Fraud (15 bps)",
        domain="FinTech Risk",
        tagline="Hard-declining 98.5%-specific ML alerts insults 11 legitimate buyers per fraudster.",
        summary=(
            "U.S. general-purpose card fraud sits near ~14–15 basis points (0.15% base rate; Federal "
            "Reserve Payments Study). A strong real-time ML scorer (88% sensitivity, 98.5% "
            "specificity) still yields just 8.1% PPV—meaning hard-declining every alert burns $0.27 "
            "per transaction in false-decline churn. Routing only the 1.6% flagged transactions "
            "through 3DS step-up or analyst review slashes total expected loss by more than half."
        ),
        cost_unit="USD",
        cost_unit_detail="USD per payment transaction ($18 false-decline churn vs. $250 fraud)",
        test1_label="Real-Time ML Fraud Scorer",
        test2_label="Step-Up 3DS / Analyst Review",
        intervention_label="Hard Decline & Card Block",
        prevalence=0.0015,
        test1=TestOperatingChars(sensitivity=0.88, specificity=0.985, cost=0.01),
        test2=TestOperatingChars(sensitivity=0.92, specificity=0.94, cost=1.50),
        costs=CostStructure(fp_cost=18.0, fn_cost=250.0),
        default_rho=0.25,
        citations=(FRPS_2018_2023, DAL_POZZOLO_2018),
    ),
    ScreeningPreset(
        id="ai_escalation",
        name="High-Stakes AI Escalation Detector (2.0% Error Rate)",
        short_name="AI Escalation (2.0%)",
        domain="AI Evals & Safety",
        tagline="Correlated LLM judges (rho = 0.35) blunt two-stage auditing unless monitors are orthogonal.",
        summary=(
            "At a 2.0% critical failure rate in high-stakes agent trajectories, a fast automated "
            "monitor (90% sensitivity, 88% specificity) flags 13.6% of all traffic—generating 6.5 "
            "false human escalations per real error (PPV 13.3%). Adding a stronger second-stage "
            "critic slashes escalation cost when monitors are independent, but shared training-data "
            "blind spots (rho = 0.35) more than double joint false escalations (2.3x, from 11.8 to "
            "27.1 per 1,000, dropping PPV from 58.5% to 38.2%)."
        ),
        cost_unit="USD",
        cost_unit_detail="USD per trajectory ($12 human specialist review vs. $150 uncaught error)",
        test1_label="Fast Automated LLM Monitor",
        test2_label="Independent Critic Verifier",
        intervention_label="Human Specialist Escalation",
        prevalence=0.020,
        test1=TestOperatingChars(sensitivity=0.90, specificity=0.88, cost=0.05),
        test2=TestOperatingChars(sensitivity=0.92, specificity=0.90, cost=0.60),
        costs=CostStructure(fp_cost=12.0, fn_cost=150.0),
        default_rho=0.35,
        citations=(GREENBLATT_AI_CONTROL_2024, ZHENG_LLM_JUDGE_2023),
    ),
)

PRESETS_BY_ID: dict[str, ScreeningPreset] = {preset.id: preset for preset in PRESETS}


def get_preset(preset_id: str) -> ScreeningPreset:
    """Return a published benchmark preset by ID."""
    if preset_id not in PRESETS_BY_ID:
        available = ", ".join(PRESETS_BY_ID.keys())
        raise KeyError(f"Unknown preset {preset_id!r}. Available: {available}")
    return PRESETS_BY_ID[preset_id]
