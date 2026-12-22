"""Verified primary-source citations for Study 03 (SPIAs, Equity Blend, & Tax Asset Location)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Citation:
    """Published actuarial, public-finance, or official government source backing Study 03."""

    id: str
    short: str
    full: str
    url: str | None = None


def _c(cid: str, short: str, full: str, url: str) -> Citation:
    return Citation(id=cid, short=short, full=full, url=url)


YAARI_1965 = _c(
    "yaari_1965",
    "Yaari (1965), Rev. Econ. Stud.",
    "Yaari, M. E. (1965). Uncertain Lifetime, Life Insurance, and the Theory of the Consumer. "
    "Rev. Econ. Stud., 32(2), 137–150.",
    "https://academic.oup.com/restud/article-abstract/32/2/137/1555438",
)
MITCHELL_ET_AL_1999 = _c(
    "mitchell_et_al_1999",
    "Mitchell et al. (1999), AER",
    "Mitchell, O., Poterba, J., Warshawsky, M., & Brown, J. (1999). New Evidence on the Money's "
    "Worth of Individual Annuities. AER, 89(5), 1299–1318.",
    "https://www.aeaweb.org/articles?id=10.1257/aer.89.5.1299",
)
FINKELSTEIN_POTERBA_2002 = _c(
    "finkelstein_poterba_2002",
    "Finkelstein & Poterba (2002), Econ. J.",
    "Finkelstein, A., & Poterba, J. (2002). Selection Effects in the U.K. Individual Annuities "
    "Market. Econ. J., 112(476), 28–50.",
    "https://www.nber.org/papers/w7168",
)
FINKELSTEIN_POTERBA_2004 = _c(
    "finkelstein_poterba_2004",
    "Finkelstein & Poterba (2004), JPE",
    "Finkelstein, A., & Poterba, J. (2004). Adverse Selection in Insurance Markets: U.K. Annuity "
    "Policyholder Evidence. JPE, 112(1), 183–208.",
    "https://economics.mit.edu/sites/default/files/publications/379936.pdf",
)
DAVIDOFF_BROWN_DIAMOND_2005 = _c(
    "davidoff_brown_diamond_2005",
    "Davidoff, Brown & Diamond (2005), AER",
    "Davidoff, T., Brown, J. R., & Diamond, P. A. (2005). Annuities and Individual Welfare. "
    "AER, 95(5), 1573–1590.",
    "https://www.aeaweb.org/articles?id=10.1257/000282805775014281",
)
BROWN_2007 = _c(
    "brown_2007",
    "Brown (2007), NBER w13537",
    "Brown, J. R. (2007). Rational and Behavioral Perspectives on Annuities in Retirement "
    "Planning. NBER WP No. 13537.",
    "https://www.nber.org/papers/w13537",
)
HORNEFF_MAURER_MITCHELL_DUS_2008 = _c(
    "horneff_maurer_mitchell_dus_2008",
    "Horneff, Maurer, Mitchell & Dus (2008), IME",
    "Horneff, W., Maurer, R., Mitchell, O., & Dus, I. (2008). Integrating asset allocation and "
    "annuitization in retirement portfolios. IME, 42(1), 396–408.",
    "https://www.nber.org/papers/w12392",
)
HORNEFF_MAURER_STAMOS_2008 = _c(
    "horneff_maurer_stamos_2008",
    "Horneff, Maurer & Stamos (2008), JEDC",
    "Horneff, W., Maurer, R., & Stamos, M. (2008). Life-cycle asset allocation with annuity "
    "markets. JEDC, 32(11), 3590–3612.",
    "https://ideas.repec.org/a/eee/dyncon/v32y2008i11p3590-3612.html",
)
INKMANN_LOPES_MICHAELIDES_2011 = _c(
    "inkmann_lopes_michaelides_2011",
    "Inkmann, Lopes & Michaelides (2011), RFS",
    "Inkmann, J., Lopes, P., & Michaelides, A. (2011). How Deep Is the Annuity Market "
    "Participation Puzzle? RFS, 24(1), 279–319.",
    "https://academic.oup.com/rfs/article-abstract/24/1/279/1576585",
)
POTERBA_SOLOMON_2025 = _c(
    "poterba_solomon_2025",
    "Poterba & Solomon (2025), NBER w28557",
    "Poterba, J., & Solomon, A. (rev. Oct. 2025). New Evidence on the Money's Worth of Immediate "
    "and Deferred Individual Annuities. NBER WP No. 28557.",
    "https://www.nber.org/papers/w28557",
)
SSA_LIFE_TABLE_2023 = _c(
    "ssa_life_table_2023",
    "SSA Period Life Table (2023 / 2026 Trustees Report)",
    "SSA Office of the Chief Actuary (2026). Period Life Table, 2023 (2026 Trustees Report).",
    "https://www.ssa.gov/oact/STATS/table4c6.html",
)
SSA_DRC_RULES = _c(
    "ssa_drc_rules",
    "SSA Delayed Retirement Credits",
    "Social Security Administration. Delayed Retirement Credits (FRA 67 for 1960+ cohorts).",
    "https://www.ssa.gov/benefits/retirement/planner/delayret.html",
)
SSA_MAX_BENEFIT_2026 = _c(
    "ssa_max_benefit_2026",
    "SSA (2026), Max Retirement Benefit FAQ",
    "SSA (Jan. 2026). Max retirement benefit FAQ KA-01897 ($2,969 at 62, $4,152 FRA, $5,181 at 70).",
    "https://www.ssa.gov/faqs/en/questions/KA-01897.html",
)
SOA_2012_IAM = _c(
    "soa_2012_iam",
    "SOA (2011), 2012 IAM Annuity Mortality",
    "SOA & AAA (2011). 2012 Individual Annuity Reserving Report (2012 IAM Basic Tables 2581/2582).",
    "https://www.soa.org/resources/experience-studies/2011/2012-ind-annuity-reserving-rpt/",
)
GRUBER_MIT_14_41 = _c(
    "gruber_mit_14_41",
    "Gruber (2024), Public Finance / MIT 14.41",
    "Gruber, J. (2024). Public Finance and Public Policy (7th ed.) & MIT OCW 14.41.",
    "https://ocw.mit.edu/courses/14-41-public-finance-and-public-policy-fall-2024/",
)
HHS_ASPE_LTSS_2022 = _c(
    "hhs_aspe_ltss_2022",
    "U.S. HHS ASPE (2022), Long-Term Care Risks",
    "Johnson, R., & Dey, J. (2022). Long-Term Services and Supports for Older Americans. HHS ASPE.",
    "https://aspe.hhs.gov/reports/ltss-older-americans-risks-financing-2022",
)
CARESCOUT_COST_OF_CARE_2025 = _c(
    "carescout_cost_of_care_2025",
    "CareScout / Genworth (2026), 2025 Cost of Care",
    "CareScout / Genworth (2026). 2025 Cost of Care Survey ($74k–$130k/yr national medians).",
    "https://www.carescout.com/cost-of-care",
)
BLANCHETT_FINKE_2024 = _c(
    "blanchett_finke_2024",
    "Blanchett & Finke (2024), License to Spend",
    "Blanchett, D., & Finke, M. (2024). Guaranteed Income: A License to Spend. RII #028-2024.",
    "https://www.annuities.pacificlife.com/content/dam/paclife/rsd/annuities/public/pdfs/"
    "whitepaper/guaranteed-income-license-to-spend-whitepaper.pdf",
)
AGARWAL_ET_AL_2009 = _c(
    "agarwal_et_al_2009",
    "Agarwal et al. (2009), Brookings",
    "Agarwal, S., Driscoll, J., Gabaix, X., & Laibson, D. (2009). The Age of Reason. BPEA, 51–117.",
    "https://www.brookings.edu/articles/"
    "the-age-of-reason-financial-decisions-over-the-life-cycle-and-implications-for-regulation/",
)
IRS_PUB_939 = _c(
    "irs_pub_939",
    "IRS Pub. 939 (2025), General Rule for Annuities",
    "IRS (Rev. Dec. 2025). Pub. 939: General Rule for Pensions and Annuities (IRC §72(b) & §72(q)).",
    "https://www.irs.gov/publications/p939",
)
IRS_PUB_590B = _c(
    "irs_pub_590b",
    "IRS Pub. 590-B, Distributions from IRAs",
    "IRS. Pub. 590-B: Distributions from IRAs (Traditional ordinary tax & Roth qualified rules).",
    "https://www.irs.gov/publications/p590b",
)
IRS_NOTICE_2025_67 = _c(
    "irs_notice_2025_67",
    "IRS Notice 2025-67 (2026 QLAC Limit: $210k)",
    "IRS Notice 2025-67: 2026 Retirement Plan Limits ($210,000 QLAC lifetime limit).",
    "https://www.irs.gov/pub/irs-drop/n-25-67.pdf",
)
IRS_NOTICE_2026_66 = _c(
    "irs_notice_2026_66",
    "IRS Notice 2026-66 (2027 QLAC Limit: $220k)",
    "IRS Notice 2026-66: 2027 Retirement Plan Limits ($220,000 QLAC lifetime limit).",
    "https://www.irs.gov/pub/irs-drop/n-26-66.pdf",
)
ECFR_RMD_ANNUITIES = _c(
    "ecfr_rmd_annuities",
    "26 CFR §1.401(a)(9)-6, Annuity RMDs & QLACs",
    "26 CFR §1.401(a)(9)-6: Required Minimum Distributions for Annuity Contracts & QLACs.",
    "https://www.ecfr.gov/current/title-26/chapter-I/subchapter-A/part-1/"
    "subject-group-ECFR6f8c3724b50e44d/section-1.401(a)(9)-6",
)
IRS_TOPIC_409 = _c(
    "irs_topic_409",
    "IRS Topic No. 409, Capital Gains & Losses",
    "IRS Tax Topic No. 409: Capital Gains and Losses (0% / 15% / 20% LTCG brackets).",
    "https://www.irs.gov/taxtopics/tc409",
)
IRC_SECTION_1014 = _c(
    "irc_section_1014",
    "IRC §1014, Basis Step-Up & Annuity Exclusion",
    "26 U.S.C. §1014: Basis step-up at death (§1014(a)); §72 annuities excluded (§1014(b)(9)(A)).",
    "https://www.law.cornell.edu/uscode/text/26/1014",
)
IRC_SECTION_408A = _c(
    "irc_section_408a",
    "IRC §408A, Roth IRAs (Zero Lifetime RMDs)",
    "26 U.S.C. §408A: Roth IRA tax-free distributions (§408A(d)) and no lifetime RMDs (§408A(c)(4)).",
    "https://www.law.cornell.edu/uscode/text/26/408A",
)
LIMRA_2025_ANNUITY_SALES = _c(
    "limra_2025_annuity_sales",
    "LIMRA (2026), Final 2025 U.S. Annuity Sales",
    "LIMRA (Mar. 2026). 2025 U.S. Retail Annuity Sales: $464.1B total ($14.4B SPIA, 3.1% share).",
    "https://www.limra.com/en/newsroom/news-releases/2026/"
    "limra-final-u.s.-retail-annuity-sales-set-new-sales-high-totaling-$464.1-billion-in-2025/",
)
SEC_ANNUITIES_GUIDE = _c(
    "sec_annuities_guide",
    "SEC Investor.gov, Annuities Guide",
    "U.S. SEC. Annuities: Fixed, Indexed, RILA, and Variable Annuity Structures and Fees.",
    "https://www.investor.gov/introduction-investing/investing-basics/investment-products/annuities",
)
SEC_INDEXED_ANNUITIES_BULLETIN = _c(
    "sec_indexed_annuities_bulletin",
    "SEC Investor.gov, Indexed Annuities Bulletin",
    "U.S. SEC. Updated Investor Bulletin: Indexed Annuities (Caps, Buffers, Floors, Surrenders).",
    "https://www.investor.gov/introduction-investing/general-resources/news-alerts/"
    "alerts-bulletins/investor-bulletins/updated-investor-bulletin-indexed-annuities",
)
SEC_VARIABLE_ANNUITIES_GUIDE = _c(
    "sec_variable_annuities_guide",
    "SEC Investor.gov, Variable Annuities",
    "U.S. SEC. Variable Annuities: M&E Charges, Subaccount Fees, Riders, and Surrender Schedules.",
    "https://www.investor.gov/introduction-investing/investing-basics/"
    "investment-products/annuities/variable-annuities",
)
SEC_RILA_RULE_2024 = _c(
    "sec_rila_rule_2024",
    "SEC Release 2024-81, Form N-4 RILA Rule",
    "U.S. SEC (July 2024). Press Release 2024-81: Tailored Form N-4 Disclosures for RILAs.",
    "https://www.sec.gov/newsroom/press-releases/2024-81",
)
FINRA_INDEXED_ANNUITIES = _c(
    "finra_indexed_annuities",
    "FINRA, Indexed Annuities Risks",
    "FINRA. The Complicated Risks and Rewards of Indexed Annuities (FIAs vs. RILAs).",
    "https://www.finra.org/investors/insights/complicated-risks-and-rewards-indexed-annuities",
)
FINRA_2025_OVERSIGHT_ANNUITIES = _c(
    "finra_2025_oversight_annuities",
    "FINRA (2025), Oversight: Annuities",
    "FINRA (2025). Regulatory Oversight Report: Annuities (Reg BI, Rule 2330, Dividend Omission).",
    "https://www.finra.org/rules-guidance/guidance/reports/"
    "2025-finra-annual-regulatory-oversight-report/annuities",
)
NAIC_LIFE_INSURANCE = _c(
    "naic_life_insurance",
    "NAIC (2025), Life Insurance Topic",
    "NAIC (Nov. 2025). Insurance Topics: Life Insurance (Term vs. Whole and Universal Life).",
    "https://content.naic.org/insurance-topics/life-insurance",
)
GOTTLIEB_SMETTERS_2021 = _c(
    "gottlieb_smetters_2021",
    "Gottlieb & Smetters (2021), AER",
    "Gottlieb, D., & Smetters, K. (2021). Lapse-Based Insurance. AER, 111(8), 2377–2416.",
    "https://www.aeaweb.org/articles?id=10.1257/aer.20160868",
)
EGAN_GE_TANG_2022 = _c(
    "egan_ge_tang_2022",
    "Egan, Ge & Tang (2022), RFS",
    "Egan, M., Ge, S., & Tang, J. (2022). Conflicting Interests in Variable Annuities. RFS, 35(12).",
    "https://www.hbs.edu/faculty/Pages/item.aspx?num=63300",
)
DAMODARAN_HISTRET_2026 = _c(
    "damodaran_histret_2026",
    "Damodaran (NYU Stern, 2026), Returns 1928–2025",
    "Damodaran, A. (Jan. 2026). Historical Returns on Stocks, Bonds and Bills: 1928–2025. NYU Stern.",
    "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histretSP.html",
)

ASSET_LOCATION_CITATIONS: tuple[Citation, ...] = (
    IRS_PUB_590B,
    IRS_PUB_939,
    ECFR_RMD_ANNUITIES,
    IRS_NOTICE_2025_67,
    IRS_NOTICE_2026_66,
    IRS_TOPIC_409,
    IRC_SECTION_1014,
    IRC_SECTION_408A,
)
METHODOLOGY_CITATIONS: tuple[Citation, ...] = (
    YAARI_1965,
    MITCHELL_ET_AL_1999,
    FINKELSTEIN_POTERBA_2004,
    DAVIDOFF_BROWN_DIAMOND_2005,
    BROWN_2007,
    HORNEFF_MAURER_MITCHELL_DUS_2008,
    HORNEFF_MAURER_STAMOS_2008,
    INKMANN_LOPES_MICHAELIDES_2011,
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
    *ASSET_LOCATION_CITATIONS,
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
