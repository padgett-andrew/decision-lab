"""Verified primary-source citations for Study 03 (SPIAs & The Annuity Puzzle)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Citation:
    """Published actuarial, public-finance, or official government source backing Study 03."""

    id: str
    short: str
    full: str
    url: str | None = None


YAARI_1965 = Citation(
    id="yaari_1965",
    short="Yaari (1965), Rev. Econ. Stud.",
    full=(
        "Yaari, M. E. (1965). Uncertain Lifetime, Life Insurance, and the Theory of the Consumer. "
        "The Review of Economic Studies, 32(2), 137–150."
    ),
    url="https://academic.oup.com/restud/article-abstract/32/2/137/1555438",
)

MITCHELL_ET_AL_1999 = Citation(
    id="mitchell_et_al_1999",
    short="Mitchell et al. (1999), AER",
    full=(
        "Mitchell, O. S., Poterba, J. M., Warshawsky, M. J., & Brown, J. R. (1999). "
        "New Evidence on the Money's Worth of Individual Annuities. "
        "American Economic Review, 89(5), 1299–1318."
    ),
    url="https://www.aeaweb.org/articles?id=10.1257/aer.89.5.1299",
)

FINKELSTEIN_POTERBA_2002 = Citation(
    id="finkelstein_poterba_2002",
    short="Finkelstein & Poterba (2002), Econ. J.",
    full=(
        "Finkelstein, A., & Poterba, J. (2002). Selection Effects in the United Kingdom "
        "Individual Annuities Market. The Economic Journal, 112(476), 28–50."
    ),
    url="https://www.nber.org/papers/w7168",
)

FINKELSTEIN_POTERBA_2004 = Citation(
    id="finkelstein_poterba_2004",
    short="Finkelstein & Poterba (2004), JPE",
    full=(
        "Finkelstein, A., & Poterba, J. (2004). Adverse Selection in Insurance Markets: "
        "Policyholder Evidence from the U.K. Annuity Market. "
        "Journal of Political Economy, 112(1), 183–208."
    ),
    url="https://economics.mit.edu/sites/default/files/publications/379936.pdf",
)

DAVIDOFF_BROWN_DIAMOND_2005 = Citation(
    id="davidoff_brown_diamond_2005",
    short="Davidoff, Brown & Diamond (2005), AER",
    full=(
        "Davidoff, T., Brown, J. R., & Diamond, P. A. (2005). Annuities and Individual Welfare. "
        "American Economic Review, 95(5), 1573–1590."
    ),
    url="https://www.aeaweb.org/articles?id=10.1257/000282805775014281",
)

BROWN_2007 = Citation(
    id="brown_2007",
    short="Brown (2007), NBER w13537",
    full=(
        "Brown, J. R. (2007). Rational and Behavioral Perspectives on the Role of Annuities "
        "in Retirement Planning. NBER Working Paper No. 13537 (in Lusardi, ed., Overcoming the "
        "Saving Slump, University of Chicago Press, 2009)."
    ),
    url="https://www.nber.org/papers/w13537",
)

POTERBA_SOLOMON_2025 = Citation(
    id="poterba_solomon_2025",
    short="Poterba & Solomon (2025), NBER w28557",
    full=(
        "Poterba, J. M., & Solomon, A. (2021, rev. Oct. 2025). New Evidence on the Money's Worth "
        "of Immediate and Deferred Individual Annuities. NBER Working Paper No. 28557."
    ),
    url="https://www.nber.org/papers/w28557",
)

SSA_LIFE_TABLE_2023 = Citation(
    id="ssa_life_table_2023",
    short="SSA Period Life Table (2023 / 2026 Trustees Report)",
    full=(
        "Social Security Administration, Office of the Chief Actuary (2026). Actuarial Life Table: "
        "Period Life Table, 2023 (2026 Trustees Report)."
    ),
    url="https://www.ssa.gov/oact/STATS/table4c6.html",
)

SSA_DRC_RULES = Citation(
    id="ssa_drc_rules",
    short="SSA Delayed Retirement Credits",
    full=(
        "Social Security Administration. Delayed Retirement Credits & Early or Delayed Retirement "
        "Benefit Adjustments (Full Retirement Age 67 for 1960+ birth cohorts)."
    ),
    url="https://www.ssa.gov/benefits/retirement/planner/delayret.html",
)

SOA_2012_IAM = Citation(
    id="soa_2012_iam",
    short="Society of Actuaries (2011), 2012 Annuity Mortality",
    full=(
        "Society of Actuaries & American Academy of Actuaries Payout Annuity Table Team (2011). "
        "2012 Individual Annuity Reserving Report & Table (2012 IAM Basic Tables 2581/2582)."
    ),
    url="https://www.soa.org/resources/experience-studies/2011/2012-ind-annuity-reserving-rpt/",
)

GRUBER_MIT_14_41 = Citation(
    id="gruber_mit_14_41",
    short="Gruber (2024), Public Finance / MIT 14.41",
    full=(
        "Gruber, J. (2024). Public Finance and Public Policy (7th ed., Ch. 12–13) & MIT "
        "OpenCourseWare 14.41: Social Insurance Theory and Social Security."
    ),
    url="https://ocw.mit.edu/courses/14-41-public-finance-and-public-policy-fall-2024/",
)

LIMRA_2025_ANNUITY_SALES = Citation(
    id="limra_2025_annuity_sales",
    short="LIMRA (2026), Final 2025 U.S. Annuity Sales",
    full=(
        "LIMRA (Mar. 23, 2026). Final U.S. Retail Annuity Sales Set New Sales High, "
        "Totaling $464.1 Billion in 2025 ($14.4B SPIA, 3.1% market share)."
    ),
    url=(
        "https://www.limra.com/en/newsroom/news-releases/2026/"
        "limra-final-u.s.-retail-annuity-sales-set-new-sales-high-totaling-$464.1-billion-in-2025/"
    ),
)

SEC_ANNUITIES_GUIDE = Citation(
    id="sec_annuities_guide",
    short="SEC Investor.gov, Annuities Guide",
    full=(
        "U.S. Securities and Exchange Commission, Office of Investor Education and Advocacy. "
        "Annuities: Fixed, Indexed, RILA, and Variable Annuity Structures and Fees."
    ),
    url="https://www.investor.gov/introduction-investing/investing-basics/investment-products/annuities",
)

SEC_INDEXED_ANNUITIES_BULLETIN = Citation(
    id="sec_indexed_annuities_bulletin",
    short="SEC Investor.gov, Indexed Annuities Bulletin",
    full=(
        "U.S. Securities and Exchange Commission. Updated Investor Bulletin: Indexed Annuities "
        "(Dividend Exclusion, Caps, Spreads, Buffers, Floors, and Surrender Charges)."
    ),
    url=(
        "https://www.investor.gov/introduction-investing/general-resources/news-alerts/"
        "alerts-bulletins/investor-bulletins/updated-investor-bulletin-indexed-annuities"
    ),
)

SEC_VARIABLE_ANNUITIES_GUIDE = Citation(
    id="sec_variable_annuities_guide",
    short="SEC Investor.gov, Variable Annuities",
    full=(
        "U.S. Securities and Exchange Commission. Variable Annuities: Mortality & Expense Charges, "
        "Subaccount Fees, Riders, Surrender Schedules, and Tax Treatment."
    ),
    url=(
        "https://www.investor.gov/introduction-investing/investing-basics/"
        "investment-products/annuities/variable-annuities"
    ),
)

SEC_RILA_RULE_2024 = Citation(
    id="sec_rila_rule_2024",
    short="SEC Release 2024-81, Form N-4 RILA Rule",
    full=(
        "U.S. Securities and Exchange Commission (July 1, 2024). Press Release 2024-81: "
        "SEC Adopts Tailored Registration Form N-4 Disclosures for Registered Index-Linked Annuities."
    ),
    url="https://www.sec.gov/newsroom/press-releases/2024-81",
)

FINRA_INDEXED_ANNUITIES = Citation(
    id="finra_indexed_annuities",
    short="FINRA, Complicated Risks of Indexed Annuities",
    full=(
        "FINRA Investor Insights. The Complicated Risks and Rewards of Indexed Annuities "
        "(Fixed Indexed Annuities vs. RILAs, Caps, Buffers, and Surrender Charges)."
    ),
    url="https://www.finra.org/investors/insights/complicated-risks-and-rewards-indexed-annuities",
)

FINRA_2025_OVERSIGHT_ANNUITIES = Citation(
    id="finra_2025_oversight_annuities",
    short="FINRA (2025), Regulatory Oversight: Annuities",
    full=(
        "FINRA (2025). Annual Regulatory Oversight Report: Annuities Securities Products "
        "(Reg BI, Rule 2330, Price-Return Dividend Omission, and Interim Value Adjustment Risks)."
    ),
    url=(
        "https://www.finra.org/rules-guidance/guidance/reports/"
        "2025-finra-annual-regulatory-oversight-report/annuities"
    ),
)

NAIC_LIFE_INSURANCE = Citation(
    id="naic_life_insurance",
    short="NAIC (2025), Life Insurance Consumer Topic",
    full=(
        "National Association of Insurance Commissioners (Nov. 2025). Insurance Topics: "
        "Life Insurance (Term Life vs. Whole Life and Universal Life Policies)."
    ),
    url="https://content.naic.org/insurance-topics/life-insurance",
)

GOTTLIEB_SMETTERS_2021 = Citation(
    id="gottlieb_smetters_2021",
    short="Gottlieb & Smetters (2021), AER",
    full=(
        "Gottlieb, D., & Smetters, K. (2021). Lapse-Based Insurance. American Economic Review, 111(8), 2377–2416."
    ),
    url="https://www.aeaweb.org/articles?id=10.1257/aer.20160868",
)

EGAN_GE_TANG_2022 = Citation(
    id="egan_ge_tang_2022",
    short="Egan, Ge & Tang (2022), RFS",
    full=(
        "Egan, M., Ge, S., & Tang, J. (2022). Conflicting Interests and the Effect of Fiduciary "
        "Duty: Evidence from Variable Annuities. Review of Financial Studies, 35(12), 5334–5386."
    ),
    url="https://www.hbs.edu/faculty/Pages/item.aspx?num=63300",
)

DAMODARAN_HISTRET_2026 = Citation(
    id="damodaran_histret_2026",
    short="Damodaran (NYU Stern, 2026), Returns 1928–2025",
    full=(
        "Damodaran, A. (Jan. 5, 2026). Historical Returns on Stocks, Bonds and Bills: 1928–2025. "
        "NYU Stern School of Business."
    ),
    url="https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histretSP.html",
)

HHS_ASPE_LTSS_2022 = Citation(
    id="hhs_aspe_ltss_2022",
    short="U.S. HHS / Urban Inst. (2022), Long-Term Care Risks",
    full=(
        "Johnson, R. W., & Dey, J. (Aug. 2022). Long-Term Services and Supports for Older Americans: "
        "Risks and Financing, 2022 Research Brief. U.S. Department of Health and Human Services, ASPE "
        "(56.4% severe LTSS risk after 65; 45.3% paid LTSS; 34.9% out-of-pocket; $245.4k conditional paid mean)."
    ),
    url="https://aspe.hhs.gov/reports/ltss-older-americans-risks-financing-2022",
)

CARESCOUT_COST_OF_CARE_2025 = Citation(
    id="carescout_cost_of_care_2025",
    short="CareScout / Genworth (2026), 2025 Cost of Care",
    full=(
        "CareScout / Genworth (Mar. 2, 2026). 2025 Cost of Care Survey (National Annual Medians: "
        "$80,080 in-home caregiver, $74,400 assisted living, $114,975–$129,575 nursing home)."
    ),
    url="https://www.carescout.com/cost-of-care",
)

BLANCHETT_FINKE_2024 = Citation(
    id="blanchett_finke_2024",
    short="Blanchett & Finke (2024), License to Spend",
    full=(
        "Blanchett, D., & Finke, M. (May 2024). Guaranteed Income: A License to Spend. "
        "Retirement Income Institute Original Research #028-2024 (RAND HRS/CAMS: retirees spend ~2x "
        "as much per dollar of guaranteed lifetime income vs. equivalent non-annuitized savings)."
    ),
    url=(
        "https://www.annuities.pacificlife.com/content/dam/paclife/rsd/annuities/public/pdfs/"
        "whitepaper/guaranteed-income-license-to-spend-whitepaper.pdf"
    ),
)

AGARWAL_ET_AL_2009 = Citation(
    id="agarwal_et_al_2009",
    short="Agarwal et al. (2009), Brookings",
    full=(
        "Agarwal, S., Driscoll, J. C., Gabaix, X., & Laibson, D. (2009). The Age of Reason: "
        "Financial Decisions over the Life Cycle and Implications for Regulation. "
        "Brookings Papers on Economic Activity, Fall 2009(2), 51–117 (peak decision age ~53.3; "
        "~53% cognitive impairment prevalence in adults aged 80–89)."
    ),
    url=(
        "https://www.brookings.edu/articles/"
        "the-age-of-reason-financial-decisions-over-the-life-cycle-and-implications-for-regulation/"
    ),
)

SSA_MAX_BENEFIT_2026 = Citation(
    id="ssa_max_benefit_2026",
    short="SSA (2026), Max Retirement Benefit FAQ",
    full=(
        "Social Security Administration (Jan. 2, 2026). What is the maximum Social Security "
        "retirement benefit payable? FAQ KA-01897 (2026 max: $2,969/mo at 62, $4,152/mo at FRA, "
        "$5,181/mo = $62,172/yr at age 70)."
    ),
    url="https://www.ssa.gov/faqs/en/questions/KA-01897.html",
)

IRS_PUB_939 = Citation(
    id="irs_pub_939",
    short="IRS Pub. 939 (2025), General Rule for Annuities",
    full=(
        "Internal Revenue Service (Rev. Dec. 2025). Publication 939: General Rule for Pensions and "
        "Annuities (IRC §72(b) exclusion ratio for period-certain and temporary life annuities; "
        "IRC §72(q)(2)(I) immediate-annuity exception to the 10% pre-59.5 early-distribution penalty)."
    ),
    url="https://www.irs.gov/publications/p939",
)

METHODOLOGY_CITATIONS: tuple[Citation, ...] = (
    YAARI_1965,
    MITCHELL_ET_AL_1999,
    FINKELSTEIN_POTERBA_2004,
    DAVIDOFF_BROWN_DIAMOND_2005,
    BROWN_2007,
    POTERBA_SOLOMON_2025,
    SSA_LIFE_TABLE_2023,
    SOA_2012_IAM,
    SSA_DRC_RULES,
    SSA_MAX_BENEFIT_2026,
    GRUBER_MIT_14_41,
    HHS_ASPE_LTSS_2022,
    CARESCOUT_COST_OF_CARE_2025,
    BLANCHETT_FINKE_2024,
    AGARWAL_ET_AL_2009,
    IRS_PUB_939,
)

PRODUCT_LANDSCAPE_CITATIONS: tuple[Citation, ...] = (
    LIMRA_2025_ANNUITY_SALES,
    SEC_ANNUITIES_GUIDE,
    SEC_INDEXED_ANNUITIES_BULLETIN,
    SEC_VARIABLE_ANNUITIES_GUIDE,
    SEC_RILA_RULE_2024,
    FINRA_INDEXED_ANNUITIES,
    FINRA_2025_OVERSIGHT_ANNUITIES,
    NAIC_LIFE_INSURANCE,
    GOTTLIEB_SMETTERS_2021,
    EGAN_GE_TANG_2022,
    DAMODARAN_HISTRET_2026,
)

ALL_CITATIONS: tuple[Citation, ...] = (
    *METHODOLOGY_CITATIONS,
    FINKELSTEIN_POTERBA_2002,
    *PRODUCT_LANDSCAPE_CITATIONS,
)
