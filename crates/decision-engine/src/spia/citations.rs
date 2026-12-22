//! Verified primary-source citations for Study 03 (SPIAs, Equity Blend, & Tax Asset Location).
//! Mirrors Python `src/decision_lab/studies/spia_annuities/citations.py` verbatim.

/// Published actuarial, public-finance, or official government source backing Study 03.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CitationDef {
    pub id: &'static str,
    pub short: &'static str,
    pub full: &'static str,
    pub url: &'static str,
}

pub const YAARI_1965: CitationDef = CitationDef {
    id: "yaari_1965",
    short: "Yaari (1965), Rev. Econ. Stud.",
    full: "Yaari, M. E. (1965). Uncertain Lifetime, Life Insurance, and the Theory of the Consumer. Rev. Econ. Stud., 32(2), 137–150.",
    url: "https://academic.oup.com/restud/article-abstract/32/2/137/1555438",
};
pub const MITCHELL_ET_AL_1999: CitationDef = CitationDef {
    id: "mitchell_et_al_1999",
    short: "Mitchell et al. (1999), AER",
    full: "Mitchell, O., Poterba, J., Warshawsky, M., & Brown, J. (1999). New Evidence on the Money's Worth of Individual Annuities. AER, 89(5), 1299–1318.",
    url: "https://www.aeaweb.org/articles?id=10.1257/aer.89.5.1299",
};
pub const FINKELSTEIN_POTERBA_2002: CitationDef = CitationDef {
    id: "finkelstein_poterba_2002",
    short: "Finkelstein & Poterba (2002), Econ. J.",
    full: "Finkelstein, A., & Poterba, J. (2002). Selection Effects in the U.K. Individual Annuities Market. Econ. J., 112(476), 28–50.",
    url: "https://www.nber.org/papers/w7168",
};
pub const FINKELSTEIN_POTERBA_2004: CitationDef = CitationDef {
    id: "finkelstein_poterba_2004",
    short: "Finkelstein & Poterba (2004), JPE",
    full: "Finkelstein, A., & Poterba, J. (2004). Adverse Selection in Insurance Markets: U.K. Annuity Policyholder Evidence. JPE, 112(1), 183–208.",
    url: "https://economics.mit.edu/sites/default/files/publications/379936.pdf",
};
pub const DAVIDOFF_BROWN_DIAMOND_2005: CitationDef = CitationDef {
    id: "davidoff_brown_diamond_2005",
    short: "Davidoff, Brown & Diamond (2005), AER",
    full: "Davidoff, T., Brown, J. R., & Diamond, P. A. (2005). Annuities and Individual Welfare. AER, 95(5), 1573–1590.",
    url: "https://www.aeaweb.org/articles?id=10.1257/000282805775014281",
};
pub const BROWN_2007: CitationDef = CitationDef {
    id: "brown_2007",
    short: "Brown (2007), NBER w13537",
    full: "Brown, J. R. (2007). Rational and Behavioral Perspectives on Annuities in Retirement Planning. NBER WP No. 13537.",
    url: "https://www.nber.org/papers/w13537",
};
pub const HORNEFF_MAURER_MITCHELL_DUS_2008: CitationDef = CitationDef {
    id: "horneff_maurer_mitchell_dus_2008",
    short: "Horneff, Maurer, Mitchell & Dus (2008), IME",
    full: "Horneff, W., Maurer, R., Mitchell, O., & Dus, I. (2008). Integrating asset allocation and annuitization in retirement portfolios. IME, 42(1), 396–408.",
    url: "https://www.nber.org/papers/w12392",
};
pub const HORNEFF_MAURER_STAMOS_2008: CitationDef = CitationDef {
    id: "horneff_maurer_stamos_2008",
    short: "Horneff, Maurer & Stamos (2008), JEDC",
    full: "Horneff, W., Maurer, R., & Stamos, M. (2008). Life-cycle asset allocation with annuity markets. JEDC, 32(11), 3590–3612.",
    url: "https://ideas.repec.org/a/eee/dyncon/v32y2008i11p3590-3612.html",
};
pub const INKMANN_LOPES_MICHAELIDES_2011: CitationDef = CitationDef {
    id: "inkmann_lopes_michaelides_2011",
    short: "Inkmann, Lopes & Michaelides (2011), RFS",
    full: "Inkmann, J., Lopes, P., & Michaelides, A. (2011). How Deep Is the Annuity Market Participation Puzzle? RFS, 24(1), 279–319.",
    url: "https://academic.oup.com/rfs/article-abstract/24/1/279/1576585",
};
pub const POTERBA_SOLOMON_2025: CitationDef = CitationDef {
    id: "poterba_solomon_2025",
    short: "Poterba & Solomon (2025), NBER w28557",
    full: "Poterba, J., & Solomon, A. (rev. Oct. 2025). New Evidence on the Money's Worth of Immediate and Deferred Individual Annuities. NBER WP No. 28557.",
    url: "https://www.nber.org/papers/w28557",
};
pub const SSA_LIFE_TABLE_2023: CitationDef = CitationDef {
    id: "ssa_life_table_2023",
    short: "SSA Period Life Table (2023 / 2026 Trustees Report)",
    full: "SSA Office of the Chief Actuary (2026). Period Life Table, 2023 (2026 Trustees Report).",
    url: "https://www.ssa.gov/oact/STATS/table4c6.html",
};
pub const SSA_DRC_RULES: CitationDef = CitationDef {
    id: "ssa_drc_rules",
    short: "SSA Delayed Retirement Credits",
    full: "Social Security Administration. Delayed Retirement Credits (FRA 67 for 1960+ cohorts).",
    url: "https://www.ssa.gov/benefits/retirement/planner/delayret.html",
};
pub const SSA_MAX_BENEFIT_2026: CitationDef = CitationDef {
    id: "ssa_max_benefit_2026",
    short: "SSA (2026), Max Retirement Benefit FAQ",
    full: "SSA (Jan. 2026). Max retirement benefit FAQ KA-01897 ($2,969 at 62, $4,152 FRA, $5,181 at 70).",
    url: "https://www.ssa.gov/faqs/en/questions/KA-01897.html",
};
pub const SOA_2012_IAM: CitationDef = CitationDef {
    id: "soa_2012_iam",
    short: "SOA (2011), 2012 IAM Annuity Mortality",
    full: "SOA & AAA (2011). 2012 Individual Annuity Reserving Report (2012 IAM Basic Tables 2581/2582).",
    url: "https://www.soa.org/resources/experience-studies/2011/2012-ind-annuity-reserving-rpt/",
};
pub const GRUBER_MIT_14_41: CitationDef = CitationDef {
    id: "gruber_mit_14_41",
    short: "Gruber (2024), Public Finance / MIT 14.41",
    full: "Gruber, J. (2024). Public Finance and Public Policy (7th ed.) & MIT OCW 14.41.",
    url: "https://ocw.mit.edu/courses/14-41-public-finance-and-public-policy-fall-2024/",
};
pub const HHS_ASPE_LTSS_2022: CitationDef = CitationDef {
    id: "hhs_aspe_ltss_2022",
    short: "U.S. HHS ASPE (2022), Long-Term Care Risks",
    full: "Johnson, R., & Dey, J. (2022). Long-Term Services and Supports for Older Americans. HHS ASPE.",
    url: "https://aspe.hhs.gov/reports/ltss-older-americans-risks-financing-2022",
};
pub const CARESCOUT_COST_OF_CARE_2025: CitationDef = CitationDef {
    id: "carescout_cost_of_care_2025",
    short: "CareScout / Genworth (2026), 2025 Cost of Care",
    full: "CareScout / Genworth (2026). 2025 Cost of Care Survey ($74k–$130k/yr national medians).",
    url: "https://www.carescout.com/cost-of-care",
};
pub const BLANCHETT_FINKE_2024: CitationDef = CitationDef {
    id: "blanchett_finke_2024",
    short: "Blanchett & Finke (2024), License to Spend",
    full: "Blanchett, D., & Finke, M. (2024). Guaranteed Income: A License to Spend. RII #028-2024.",
    url: "https://www.annuities.pacificlife.com/content/dam/paclife/rsd/annuities/public/pdfs/whitepaper/guaranteed-income-license-to-spend-whitepaper.pdf",
};
pub const AGARWAL_ET_AL_2009: CitationDef = CitationDef {
    id: "agarwal_et_al_2009",
    short: "Agarwal et al. (2009), Brookings",
    full: "Agarwal, S., Driscoll, J., Gabaix, X., & Laibson, D. (2009). The Age of Reason. BPEA, 51–117.",
    url: "https://www.brookings.edu/articles/the-age-of-reason-financial-decisions-over-the-life-cycle-and-implications-for-regulation/",
};
pub const IRS_PUB_939: CitationDef = CitationDef {
    id: "irs_pub_939",
    short: "IRS Pub. 939 (2025), General Rule for Annuities",
    full: "IRS (Rev. Dec. 2025). Pub. 939: General Rule for Pensions and Annuities (IRC §72(b) & §72(q)).",
    url: "https://www.irs.gov/publications/p939",
};
pub const IRS_PUB_590B: CitationDef = CitationDef {
    id: "irs_pub_590b",
    short: "IRS Pub. 590-B, Distributions from IRAs",
    full: "IRS. Pub. 590-B: Distributions from IRAs (Traditional ordinary tax & Roth qualified rules).",
    url: "https://www.irs.gov/publications/p590b",
};
pub const IRS_NOTICE_2025_67: CitationDef = CitationDef {
    id: "irs_notice_2025_67",
    short: "IRS Notice 2025-67 (2026 QLAC Limit: $210k)",
    full: "IRS Notice 2025-67: 2026 Retirement Plan Limits ($210,000 QLAC lifetime limit).",
    url: "https://www.irs.gov/pub/irs-drop/n-25-67.pdf",
};
pub const IRS_NOTICE_2026_66: CitationDef = CitationDef {
    id: "irs_notice_2026_66",
    short: "IRS Notice 2026-66 (2027 QLAC Limit: $220k)",
    full: "IRS Notice 2026-66: 2027 Retirement Plan Limits ($220,000 QLAC lifetime limit).",
    url: "https://www.irs.gov/pub/irs-drop/n-26-66.pdf",
};
pub const ECFR_RMD_ANNUITIES: CitationDef = CitationDef {
    id: "ecfr_rmd_annuities",
    short: "26 CFR §1.401(a)(9)-6, Annuity RMDs & QLACs",
    full: "26 CFR §1.401(a)(9)-6: Required Minimum Distributions for Annuity Contracts & QLACs.",
    url: "https://www.ecfr.gov/current/title-26/chapter-I/subchapter-A/part-1/subject-group-ECFR6f8c3724b50e44d/section-1.401(a)(9)-6",
};
pub const IRS_TOPIC_409: CitationDef = CitationDef {
    id: "irs_topic_409",
    short: "IRS Topic No. 409, Capital Gains & Losses",
    full: "IRS Tax Topic No. 409: Capital Gains and Losses (0% / 15% / 20% LTCG brackets).",
    url: "https://www.irs.gov/taxtopics/tc409",
};
pub const IRC_SECTION_1014: CitationDef = CitationDef {
    id: "irc_section_1014",
    short: "IRC §1014, Basis Step-Up & Annuity Exclusion",
    full: "26 U.S.C. §1014: Basis step-up at death (§1014(a)); §72 annuities excluded (§1014(b)(9)(A)).",
    url: "https://www.law.cornell.edu/uscode/text/26/1014",
};
pub const IRC_SECTION_408A: CitationDef = CitationDef {
    id: "irc_section_408a",
    short: "IRC §408A, Roth IRAs (Zero Lifetime RMDs)",
    full: "26 U.S.C. §408A: Roth IRA tax-free distributions (§408A(d)) and no lifetime RMDs (§408A(c)(4)).",
    url: "https://www.law.cornell.edu/uscode/text/26/408A",
};
pub const LIMRA_2025_ANNUITY_SALES: CitationDef = CitationDef {
    id: "limra_2025_annuity_sales",
    short: "LIMRA (2026), Final 2025 U.S. Annuity Sales",
    full: "LIMRA (Mar. 2026). 2025 U.S. Retail Annuity Sales: $464.1B total ($14.4B SPIA, 3.1% share).",
    url: "https://www.limra.com/en/newsroom/news-releases/2026/limra-final-u.s.-retail-annuity-sales-set-new-sales-high-totaling-$464.1-billion-in-2025/",
};
pub const SEC_ANNUITIES_GUIDE: CitationDef = CitationDef {
    id: "sec_annuities_guide",
    short: "SEC Investor.gov, Annuities Guide",
    full: "U.S. SEC. Annuities: Fixed, Indexed, RILA, and Variable Annuity Structures and Fees.",
    url: "https://www.investor.gov/introduction-investing/investing-basics/investment-products/annuities",
};
pub const SEC_INDEXED_ANNUITIES_BULLETIN: CitationDef = CitationDef {
    id: "sec_indexed_annuities_bulletin",
    short: "SEC Investor.gov, Indexed Annuities Bulletin",
    full: "U.S. SEC. Updated Investor Bulletin: Indexed Annuities (Caps, Buffers, Floors, Surrenders).",
    url: "https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins/updated-investor-bulletin-indexed-annuities",
};
pub const SEC_VARIABLE_ANNUITIES_GUIDE: CitationDef = CitationDef {
    id: "sec_variable_annuities_guide",
    short: "SEC Investor.gov, Variable Annuities",
    full: "U.S. SEC. Variable Annuities: M&E Charges, Subaccount Fees, Riders, and Surrender Schedules.",
    url: "https://www.investor.gov/introduction-investing/investing-basics/investment-products/annuities/variable-annuities",
};
pub const SEC_RILA_RULE_2024: CitationDef = CitationDef {
    id: "sec_rila_rule_2024",
    short: "SEC Release 2024-81, Form N-4 RILA Rule",
    full: "U.S. SEC (July 2024). Press Release 2024-81: Tailored Form N-4 Disclosures for RILAs.",
    url: "https://www.sec.gov/newsroom/press-releases/2024-81",
};
pub const FINRA_INDEXED_ANNUITIES: CitationDef = CitationDef {
    id: "finra_indexed_annuities",
    short: "FINRA, Indexed Annuities Risks",
    full: "FINRA. The Complicated Risks and Rewards of Indexed Annuities (FIAs vs. RILAs).",
    url: "https://www.finra.org/investors/insights/complicated-risks-and-rewards-indexed-annuities",
};
pub const FINRA_2025_OVERSIGHT_ANNUITIES: CitationDef = CitationDef {
    id: "finra_2025_oversight_annuities",
    short: "FINRA (2025), Oversight: Annuities",
    full: "FINRA (2025). Regulatory Oversight Report: Annuities (Reg BI, Rule 2330, Dividend Omission).",
    url: "https://www.finra.org/rules-guidance/guidance/reports/2025-finra-annual-regulatory-oversight-report/annuities",
};
pub const NAIC_LIFE_INSURANCE: CitationDef = CitationDef {
    id: "naic_life_insurance",
    short: "NAIC (2025), Life Insurance Topic",
    full: "NAIC (Nov. 2025). Insurance Topics: Life Insurance (Term vs. Whole and Universal Life).",
    url: "https://content.naic.org/insurance-topics/life-insurance",
};
pub const GOTTLIEB_SMETTERS_2021: CitationDef = CitationDef {
    id: "gottlieb_smetters_2021",
    short: "Gottlieb & Smetters (2021), AER",
    full: "Gottlieb, D., & Smetters, K. (2021). Lapse-Based Insurance. AER, 111(8), 2377–2416.",
    url: "https://www.aeaweb.org/articles?id=10.1257/aer.20160868",
};
pub const EGAN_GE_TANG_2022: CitationDef = CitationDef {
    id: "egan_ge_tang_2022",
    short: "Egan, Ge & Tang (2022), RFS",
    full: "Egan, M., Ge, S., & Tang, J. (2022). Conflicting Interests in Variable Annuities. RFS, 35(12).",
    url: "https://www.hbs.edu/faculty/Pages/item.aspx?num=63300",
};
pub const DAMODARAN_HISTRET_2026: CitationDef = CitationDef {
    id: "damodaran_histret_2026",
    short: "Damodaran (NYU Stern, 2026), Returns 1928–2025",
    full: "Damodaran, A. (Jan. 2026). Historical Returns on Stocks, Bonds and Bills: 1928–2025. NYU Stern.",
    url: "https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/histretSP.html",
};

pub const ASSET_LOCATION_CITATIONS: [CitationDef; 8] = [
    IRS_PUB_590B,
    IRS_PUB_939,
    ECFR_RMD_ANNUITIES,
    IRS_NOTICE_2025_67,
    IRS_NOTICE_2026_66,
    IRS_TOPIC_409,
    IRC_SECTION_1014,
    IRC_SECTION_408A,
];

pub const METHODOLOGY_CITATIONS: [CitationDef; 26] = [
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
    IRS_PUB_590B,
    IRS_PUB_939,
    ECFR_RMD_ANNUITIES,
    IRS_NOTICE_2025_67,
    IRS_NOTICE_2026_66,
    IRS_TOPIC_409,
    IRC_SECTION_1014,
    IRC_SECTION_408A,
];

pub const PRODUCT_LANDSCAPE_CITATIONS: [CitationDef; 11] = [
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
];

/// Deduplicated union of all 38 Study 03 citations in canonical declaration order.
#[must_use]
pub fn all_citations() -> Vec<CitationDef> {
    let mut out = Vec::with_capacity(38);
    out.extend_from_slice(&METHODOLOGY_CITATIONS);
    out.push(FINKELSTEIN_POTERBA_2002);
    out.extend_from_slice(&PRODUCT_LANDSCAPE_CITATIONS);
    out
}
