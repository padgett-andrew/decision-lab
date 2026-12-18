"""Published empirical and methodological citations for Study 02 (Screening & Decision Thresholds)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Citation:
    """Published source backing a benchmark preset or methodological reference."""

    id: str
    short: str
    full: str
    url: str | None = None


PAUKER_KASSIRER_1980 = Citation(
    id="pauker_kassirer_1980",
    short="Pauker & Kassirer (1980), NEJM",
    full=(
        "Pauker, S. G., & Kassirer, J. P. (1980). The Threshold Approach to Clinical "
        "Decision Making. New England Journal of Medicine, 302(20), 1109–1117."
    ),
    url="https://pubmed.ncbi.nlm.nih.gov/7366635/",
)

PLACKETT_1954 = Citation(
    id="plackett_1954",
    short="Plackett (1954), Biometrika",
    full=(
        "Plackett, R. L. (1954). A Reduction Formula for Normal Multivariate Integrals. "
        "Biometrika, 41(3/4), 351–360."
    ),
)

PEPE_2003 = Citation(
    id="pepe_2003",
    short="Pepe (2003), Oxford Univ. Press",
    full=(
        "Pepe, M. S. (2003). The Statistical Evaluation of Medical Tests for Classification "
        "and Prediction. Oxford University Press."
    ),
)

GIGERENZER_HOFFRAGE_1995 = Citation(
    id="gigerenzer_hoffrage_1995",
    short="Gigerenzer & Hoffrage (1995), Psychol. Rev.",
    full=(
        "Gigerenzer, G., & Hoffrage, U. (1995). How to Improve Bayesian Reasoning Without "
        "Instruction: Frequency Formats. Psychological Review, 102(4), 684–704."
    ),
)

USPSTF_PSA_2018 = Citation(
    id="uspstf_psa_2018",
    short="USPSTF (2018), JAMA",
    full=(
        "US Preventive Services Task Force (2018). Screening for Prostate Cancer: "
        "USPSTF Recommendation Statement. JAMA, 319(18), 1901–1913."
    ),
    url="https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/prostate-cancer-screening",
)

FENTON_2018 = Citation(
    id="fenton_2018",
    short="Fenton et al. (2018), JAMA",
    full=(
        "Fenton, J. J., Weyrich, M. S., Durbin, S., Liu, Y., Bang, H., & Melnikow, J. "
        "(2018). Prostate-Specific Antigen-Based Screening for Prostate Cancer: "
        "Evidence Report for the USPSTF. JAMA, 319(18), 1914–1931."
    ),
)

ERSPC_2014 = Citation(
    id="erspc_2014",
    short="Schröder et al. / ERSPC (2014), Lancet",
    full=(
        "Schröder, F. H., et al. (2014). Screening and prostate cancer mortality: "
        "results of the ERSPC at 13 years of follow-up. The Lancet, 384(9959), 2027–2035."
    ),
)

PROMIS_2017 = Citation(
    id="promis_2017",
    short="Ahmed et al. / PROMIS (2017), Lancet",
    full=(
        "Ahmed, H. U., et al. (2017). Diagnostic accuracy of multi-parametric MRI and "
        "TRUS biopsy in prostate cancer (PROMIS). The Lancet, 389(10071), 815–822."
    ),
    url="https://pubmed.ncbi.nlm.nih.gov/28110982/",
)

NELSON_BCSC_2016 = Citation(
    id="nelson_bcsc_2016",
    short="Nelson et al. / BCSC (2016), Ann Intern Med",
    full=(
        "Nelson, H. D., O'Meara, E. S., Kerlikowske, K., Balch, S., & Miglioretti, D. "
        "(2016). Factors Associated With Rates of False-Positive and False-Negative "
        "Results From Digital Mammography Screening: BCSC Analysis. Annals of Internal "
        "Medicine, 164(4), 226–235."
    ),
    url="https://www.acpjournals.org/doi/10.7326/M15-0971",
)

LEHMAN_BCSC_2017 = Citation(
    id="lehman_bcsc_2017",
    short="Lehman et al. / BCSC (2017), Radiology",
    full=(
        "Lehman, C. D., et al. (2017). National Performance Benchmarks for Modern "
        "Screening Digital Mammography: Update from the BCSC. Radiology, 283(1), 49–58."
    ),
)

USPSTF_BREAST_2016 = Citation(
    id="uspstf_breast_2016",
    short="USPSTF (2016), Ann Intern Med",
    full=(
        "Siu, A. L. / USPSTF (2016). Screening for Breast Cancer: U.S. Preventive "
        "Services Task Force Recommendation Statement. Annals of Internal Medicine, "
        "164(4), 279–296."
    ),
)

KWEE_KWEE_2019 = Citation(
    id="kwee_kwee_2019",
    short="Kwee & Kwee (2019), J. Magn. Reson. Imaging",
    full=(
        "Kwee, R. M., & Kwee, T. C. (2019). Whole-body MRI for preventive health screening: "
        "A systematic review of the literature. Journal of Magnetic Resonance Imaging, "
        "50(5), 1489–1503."
    ),
    url="https://pubmed.ncbi.nlm.nih.gov/30932247/",
)

ZUGNI_2020 = Citation(
    id="zugni_2020",
    short="Zugni et al. (2020), Cancer Imaging",
    full=(
        "Zugni, F., Padhani, A. R., Koh, D.-M., Summers, P. E., Bellomi, M., & Petralia, G. "
        "(2020). Whole-body magnetic resonance imaging (WB-MRI) for cancer screening in "
        "asymptomatic subjects of the general population: review and recommendations. "
        "Cancer Imaging, 20(1), 34."
    ),
    url="https://pubmed.ncbi.nlm.nih.gov/32393345/",
)

GIBSON_BMJ_2018 = Citation(
    id="gibson_bmj_2018",
    short="Gibson et al. (2018), BMJ",
    full=(
        "Gibson, L. M., Paul, L., Chappell, F. M., Macleod, M., Whiteley, W. N., "
        "Al-Shahi Salman, R., Wardlaw, J. M., & Sudlow, C. L. M. (2018). Potentially "
        "serious incidental findings on brain and body magnetic resonance imaging of "
        "apparently asymptomatic adults: systematic review and meta-analysis. BMJ, 363, k4577."
    ),
    url="https://pubmed.ncbi.nlm.nih.gov/30467245/",
)

ACR_WBMRI_2023 = Citation(
    id="acr_wbmri_2023",
    short="ACR (2023), Position Statement",
    full=(
        "American College of Radiology (2023). ACR Statement on Screening Total Body MRI "
        "(April 17, 2023)."
    ),
    url="https://www.acr.org/News-and-Publications/Media-Center/2023/ACR-Statement-on-Screening-Total-Body-MRI",
)

CASSCELLS_1978 = Citation(
    id="casscells_1978",
    short="Casscells et al. (1978), NEJM",
    full=(
        "Casscells, W., Schoenberger, A., & Graboys, T. B. (1978). Interpretation by "
        "Physicians of Clinical Laboratory Results. New England Journal of Medicine, "
        "299(18), 999–1001."
    ),
    url="https://pubmed.ncbi.nlm.nih.gov/692627/",
)

FRPS_2018_2023 = Citation(
    id="frps_2018_2023",
    short="Federal Reserve Payments Study (2018, 2023)",
    full=(
        "Board of Governors of the Federal Reserve System (2018, 2023). Changes in U.S. "
        "Payments Fraud & The Federal Reserve Payments Study (FRPS): U.S. card fraud "
        "rates ~13.9–15 bps by volume."
    ),
    url="https://www.federalreserve.gov/publications/2018-payment-systems-fraud.htm",
)

DAL_POZZOLO_2018 = Citation(
    id="dal_pozzolo_2018",
    short="Dal Pozzolo et al. (2018), IEEE TNNLS",
    full=(
        "Dal Pozzolo, A., Boracchi, G., Caelen, O., Alippi, C., & Bontempi, G. (2018). "
        "Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy. "
        "IEEE Transactions on Neural Networks and Learning Systems, 29(8), 3784–3797."
    ),
)

GREENBLATT_AI_CONTROL_2024 = Citation(
    id="greenblatt_ai_control_2024",
    short="Greenblatt et al. (2024), AI Control",
    full=(
        "Greenblatt, R., Shlegeris, B., Sachan, K., & Roger, F. (2024). AI Control: "
        "Improving Safety Despite Intentional Subversion. Redwood Research / arXiv:2312.06942."
    ),
    url="https://arxiv.org/abs/2312.06942",
)

ZHENG_LLM_JUDGE_2023 = Citation(
    id="zheng_llm_judge_2023",
    short="Zheng et al. (2023), NeurIPS",
    full=(
        "Zheng, L., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot "
        "Arena. Advances in Neural Information Processing Systems (NeurIPS 2023)."
    ),
    url="https://arxiv.org/abs/2306.05685",
)

METHODOLOGY_CITATIONS: tuple[Citation, ...] = (
    PAUKER_KASSIRER_1980,
    PLACKETT_1954,
    PEPE_2003,
    GIGERENZER_HOFFRAGE_1995,
)
