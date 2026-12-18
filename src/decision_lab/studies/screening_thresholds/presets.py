"""Rigorously cited empirical benchmark presets for Study 02 (Screening & Decision Thresholds)."""

from __future__ import annotations

from dataclasses import dataclass

from decision_lab.studies.screening_thresholds.models import CostStructure, TestOperatingChars


@dataclass(frozen=True)
class Citation:
    """Published source backing a benchmark preset or methodological reference."""

    id: str
    short: str
    full: str
    url: str | None = None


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


METHODOLOGY_CITATIONS: tuple[Citation, ...] = (
    Citation(
        id="pauker_kassirer_1980",
        short="Pauker & Kassirer (1980), NEJM",
        full=(
            "Pauker, S. G., & Kassirer, J. P. (1980). The Threshold Approach to Clinical "
            "Decision Making. New England Journal of Medicine, 302(20), 1109–1117."
        ),
        url="https://pubmed.ncbi.nlm.nih.gov/7366635/",
    ),
    Citation(
        id="plackett_1954",
        short="Plackett (1954), Biometrika",
        full=(
            "Plackett, R. L. (1954). A Reduction Formula for Normal Multivariate Integrals. "
            "Biometrika, 41(3/4), 351–360."
        ),
    ),
    Citation(
        id="pepe_2003",
        short="Pepe (2003), Oxford Univ. Press",
        full=(
            "Pepe, M. S. (2003). The Statistical Evaluation of Medical Tests for Classification "
            "and Prediction. Oxford University Press."
        ),
    ),
    Citation(
        id="gigerenzer_hoffrage_1995",
        short="Gigerenzer & Hoffrage (1995), Psychol. Rev.",
        full=(
            "Gigerenzer, G., & Hoffrage, U. (1995). How to Improve Bayesian Reasoning Without "
            "Instruction: Frequency Formats. Psychological Review, 102(4), 684–704."
        ),
    ),
)


PRESETS: tuple[ScreeningPreset, ...] = (
    ScreeningPreset(
        id="psa_screening",
        name="PSA Prostate Cancer Screening (Men 55–69)",
        short_name="PSA (55–69)",
        domain="Clinical Screening",
        tagline="Single-stage PSA-to-biopsy carries net harm; mpMRI triage rescues positive value.",
        summary=(
            "In asymptomatic men aged 55–69, single-round PSA >= 4.0 ng/mL flags ~135 per 1,000 "
            "men, yet ~87% of flags do not represent clinically significant prostate cancer (and "
            "20–50% of diagnosed cases are indolent overdiagnoses). Adding multiparametric MRI "
            "triage (PROMIS trial: 93% sensitivity, 41% specificity) before biopsy cuts unnecessary "
            "biopsies by ~41% when benign PSA elevations and MRI lesions are weakly correlated."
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
        citations=(
            Citation(
                id="uspstf_psa_2018",
                short="USPSTF (2018), JAMA",
                full=(
                    "US Preventive Services Task Force (2018). Screening for Prostate Cancer: "
                    "USPSTF Recommendation Statement. JAMA, 319(18), 1901–1913."
                ),
                url="https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/prostate-cancer-screening",
            ),
            Citation(
                id="fenton_2018",
                short="Fenton et al. (2018), JAMA",
                full=(
                    "Fenton, J. J., Weyrich, M. S., Durbin, S., Liu, Y., Bang, H., & Melnikow, J. "
                    "(2018). Prostate-Specific Antigen-Based Screening for Prostate Cancer: "
                    "Evidence Report for the USPSTF. JAMA, 319(18), 1914–1931."
                ),
            ),
            Citation(
                id="erspc_2014",
                short="Schröder et al. / ERSPC (2014), Lancet",
                full=(
                    "Schröder, F. H., et al. (2014). Screening and prostate cancer mortality: "
                    "results of the ERSPC at 13 years of follow-up. The Lancet, 384(9959), 2027–2035."
                ),
            ),
            Citation(
                id="promis_2017",
                short="Ahmed et al. / PROMIS (2017), Lancet",
                full=(
                    "Ahmed, H. U., et al. (2017). Diagnostic accuracy of multi-parametric MRI and "
                    "TRUS biopsy in prostate cancer (PROMIS). The Lancet, 389(10071), 815–822."
                ),
                url="https://pubmed.ncbi.nlm.nih.gov/28110982/",
            ),
        ),
    ),
    ScreeningPreset(
        id="mammography_40s",
        name="Screening Mammography, Age 40–49 (BCSC)",
        short_name="Mammography 40–49",
        domain="Clinical Screening",
        tagline="Low base rate (4.0 per 1,000) means 97% of initial recalls are false alarms.",
        summary=(
            "BCSC registry benchmarks for women aged 40–49 show ~4.0 screen-detectable + interval "
            "cancers per 1,000 exams, ~73% sensitivity, and ~97.8 false-positive recalls per 1,000 "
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
        citations=(
            Citation(
                id="nelson_bcsc_2016",
                short="Nelson et al. / BCSC (2016), Ann Intern Med",
                full=(
                    "Nelson, H. D., O'Meara, E. S., Kerlikowske, K., Balch, S., & Miglioretti, D. "
                    "(2016). Factors Associated With Rates of False-Positive and False-Negative "
                    "Results From Digital Mammography Screening: BCSC Analysis. Annals of Internal "
                    "Medicine, 164(4), 226–235."
                ),
                url="https://www.acpjournals.org/doi/10.7326/M15-0971",
            ),
            Citation(
                id="lehman_bcsc_2017",
                short="Lehman et al. / BCSC (2017), Radiology",
                full=(
                    "Lehman, C. D., et al. (2017). National Performance Benchmarks for Modern "
                    "Screening Digital Mammography: Update from the BCSC. Radiology, 283(1), 49–58."
                ),
            ),
        ),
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
        citations=(
            Citation(
                id="nelson_bcsc_2016",
                short="Nelson et al. / BCSC (2016), Ann Intern Med",
                full=(
                    "Nelson, H. D., O'Meara, E. S., Kerlikowske, K., Balch, S., & Miglioretti, D. "
                    "(2016). Factors Associated With Rates of False-Positive and False-Negative "
                    "Results From Digital Mammography Screening: BCSC Analysis. Annals of Internal "
                    "Medicine, 164(4), 226–235."
                ),
                url="https://www.acpjournals.org/doi/10.7326/M15-0971",
            ),
            Citation(
                id="uspstf_breast_2016",
                short="USPSTF (2016), Ann Intern Med",
                full=(
                    "Siu, A. L. / USPSTF (2016). Screening for Breast Cancer: U.S. Preventive "
                    "Services Task Force Recommendation Statement. Annals of Internal Medicine, "
                    "164(4), 279–296."
                ),
            ),
        ),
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
        citations=(
            Citation(
                id="casscells_1978",
                short="Casscells et al. (1978), NEJM",
                full=(
                    "Casscells, W., Schoenberger, A., & Graboys, T. B. (1978). Interpretation by "
                    "Physicians of Clinical Laboratory Results. New England Journal of Medicine, "
                    "299(18), 999–1001."
                ),
                url="https://pubmed.ncbi.nlm.nih.gov/692627/",
            ),
            Citation(
                id="gigerenzer_hoffrage_1995",
                short="Gigerenzer & Hoffrage (1995), Psychol. Rev.",
                full=(
                    "Gigerenzer, G., & Hoffrage, U. (1995). How to Improve Bayesian Reasoning Without "
                    "Instruction: Frequency Formats. Psychological Review, 102(4), 684–704."
                ),
            ),
        ),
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
        citations=(
            Citation(
                id="frps_2018_2023",
                short="Federal Reserve Payments Study (2018, 2023)",
                full=(
                    "Board of Governors of the Federal Reserve System (2018, 2023). Changes in U.S. "
                    "Payments Fraud & The Federal Reserve Payments Study (FRPS): U.S. card fraud "
                    "rates ~13.9–15 bps by volume."
                ),
                url="https://www.federalreserve.gov/publications/2018-payment-systems-fraud.htm",
            ),
            Citation(
                id="dal_pozzolo_2018",
                short="Dal Pozzolo et al. (2018), IEEE TNNLS",
                full=(
                    "Dal Pozzolo, A., Boracchi, G., Caelen, O., Alippi, C., & Bontempi, G. (2018). "
                    "Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy. "
                    "IEEE Transactions on Neural Networks and Learning Systems, 29(8), 3784–3797."
                ),
            ),
        ),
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
            "blind spots (rho = 0.35) nearly triple joint false escalations."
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
        citations=(
            Citation(
                id="greenblatt_ai_control_2024",
                short="Greenblatt et al. (2024), AI Control",
                full=(
                    "Greenblatt, R., Shlegeris, B., Sachan, K., & Roger, F. (2024). AI Control: "
                    "Improving Safety Despite Intentional Subversion. Redwood Research / arXiv:2312.06942."
                ),
                url="https://arxiv.org/abs/2312.06942",
            ),
            Citation(
                id="zheng_llm_judge_2023",
                short="Zheng et al. (2023), NeurIPS",
                full=(
                    "Zheng, L., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot "
                    "Arena. Advances in Neural Information Processing Systems (NeurIPS 2023)."
                ),
                url="https://arxiv.org/abs/2306.05685",
            ),
        ),
    ),
)

PRESETS_BY_ID: dict[str, ScreeningPreset] = {preset.id: preset for preset in PRESETS}


def get_preset(preset_id: str) -> ScreeningPreset:
    """Return a published benchmark preset by ID."""
    if preset_id not in PRESETS_BY_ID:
        available = ", ".join(PRESETS_BY_ID.keys())
        raise KeyError(f"Unknown preset {preset_id!r}. Available: {available}")
    return PRESETS_BY_ID[preset_id]
