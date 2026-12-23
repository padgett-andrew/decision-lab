//! Two-letter USPS jurisdiction codes for all 50 U.S. states plus DC.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Two-letter USPS jurisdiction code for all 50 U.S. states plus the District of Columbia.
///
/// Variant order matches alphabetical full jurisdiction name (identical to `ALL_STATE_CODES`),
/// enabling O(1) index lookup into the embedded 51-state table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "UPPERCASE")]
pub enum StateCode {
    AL,
    AK,
    AZ,
    AR,
    CA,
    CO,
    CT,
    DE,
    DC,
    FL,
    GA,
    HI,
    ID,
    IL,
    IN,
    IA,
    KS,
    KY,
    LA,
    ME,
    MD,
    MA,
    MI,
    MN,
    MS,
    MO,
    MT,
    NE,
    NV,
    NH,
    NJ,
    NM,
    NY,
    NC,
    ND,
    OH,
    OK,
    OR,
    PA,
    RI,
    SC,
    SD,
    TN,
    TX,
    UT,
    VT,
    VA,
    WA,
    WV,
    WI,
    WY,
}

/// All 51 U.S. jurisdictions (50 states + DC) in alphabetical order by full name.
pub const ALL_STATE_CODES: [StateCode; 51] = [
    StateCode::AL,
    StateCode::AK,
    StateCode::AZ,
    StateCode::AR,
    StateCode::CA,
    StateCode::CO,
    StateCode::CT,
    StateCode::DE,
    StateCode::DC,
    StateCode::FL,
    StateCode::GA,
    StateCode::HI,
    StateCode::ID,
    StateCode::IL,
    StateCode::IN,
    StateCode::IA,
    StateCode::KS,
    StateCode::KY,
    StateCode::LA,
    StateCode::ME,
    StateCode::MD,
    StateCode::MA,
    StateCode::MI,
    StateCode::MN,
    StateCode::MS,
    StateCode::MO,
    StateCode::MT,
    StateCode::NE,
    StateCode::NV,
    StateCode::NH,
    StateCode::NJ,
    StateCode::NM,
    StateCode::NY,
    StateCode::NC,
    StateCode::ND,
    StateCode::OH,
    StateCode::OK,
    StateCode::OR,
    StateCode::PA,
    StateCode::RI,
    StateCode::SC,
    StateCode::SD,
    StateCode::TN,
    StateCode::TX,
    StateCode::UT,
    StateCode::VT,
    StateCode::VA,
    StateCode::WA,
    StateCode::WV,
    StateCode::WI,
    StateCode::WY,
];

impl StateCode {
    /// Two-letter uppercase USPS abbreviation (e.g. `"MN"`, `"DC"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AL => "AL",
            Self::AK => "AK",
            Self::AZ => "AZ",
            Self::AR => "AR",
            Self::CA => "CA",
            Self::CO => "CO",
            Self::CT => "CT",
            Self::DE => "DE",
            Self::DC => "DC",
            Self::FL => "FL",
            Self::GA => "GA",
            Self::HI => "HI",
            Self::ID => "ID",
            Self::IL => "IL",
            Self::IN => "IN",
            Self::IA => "IA",
            Self::KS => "KS",
            Self::KY => "KY",
            Self::LA => "LA",
            Self::ME => "ME",
            Self::MD => "MD",
            Self::MA => "MA",
            Self::MI => "MI",
            Self::MN => "MN",
            Self::MS => "MS",
            Self::MO => "MO",
            Self::MT => "MT",
            Self::NE => "NE",
            Self::NV => "NV",
            Self::NH => "NH",
            Self::NJ => "NJ",
            Self::NM => "NM",
            Self::NY => "NY",
            Self::NC => "NC",
            Self::ND => "ND",
            Self::OH => "OH",
            Self::OK => "OK",
            Self::OR => "OR",
            Self::PA => "PA",
            Self::RI => "RI",
            Self::SC => "SC",
            Self::SD => "SD",
            Self::TN => "TN",
            Self::TX => "TX",
            Self::UT => "UT",
            Self::VT => "VT",
            Self::VA => "VA",
            Self::WA => "WA",
            Self::WV => "WV",
            Self::WI => "WI",
            Self::WY => "WY",
        }
    }

    /// Zero-based index in `0..51` matching `ALL_STATE_CODES`.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

impl fmt::Display for StateCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Error returned when parsing an unrecognized U.S. state/DC abbreviation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseStateCodeError(pub String);

impl fmt::Display for ParseStateCodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown U.S. state/DC code: {:?}", self.0)
    }
}

impl std::error::Error for ParseStateCodeError {}

impl FromStr for StateCode {
    type Err = ParseStateCodeError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_uppercase().as_str() {
            "AL" => Ok(Self::AL),
            "AK" => Ok(Self::AK),
            "AZ" => Ok(Self::AZ),
            "AR" => Ok(Self::AR),
            "CA" => Ok(Self::CA),
            "CO" => Ok(Self::CO),
            "CT" => Ok(Self::CT),
            "DE" => Ok(Self::DE),
            "DC" => Ok(Self::DC),
            "FL" => Ok(Self::FL),
            "GA" => Ok(Self::GA),
            "HI" => Ok(Self::HI),
            "ID" => Ok(Self::ID),
            "IL" => Ok(Self::IL),
            "IN" => Ok(Self::IN),
            "IA" => Ok(Self::IA),
            "KS" => Ok(Self::KS),
            "KY" => Ok(Self::KY),
            "LA" => Ok(Self::LA),
            "ME" => Ok(Self::ME),
            "MD" => Ok(Self::MD),
            "MA" => Ok(Self::MA),
            "MI" => Ok(Self::MI),
            "MN" => Ok(Self::MN),
            "MS" => Ok(Self::MS),
            "MO" => Ok(Self::MO),
            "MT" => Ok(Self::MT),
            "NE" => Ok(Self::NE),
            "NV" => Ok(Self::NV),
            "NH" => Ok(Self::NH),
            "NJ" => Ok(Self::NJ),
            "NM" => Ok(Self::NM),
            "NY" => Ok(Self::NY),
            "NC" => Ok(Self::NC),
            "ND" => Ok(Self::ND),
            "OH" => Ok(Self::OH),
            "OK" => Ok(Self::OK),
            "OR" => Ok(Self::OR),
            "PA" => Ok(Self::PA),
            "RI" => Ok(Self::RI),
            "SC" => Ok(Self::SC),
            "SD" => Ok(Self::SD),
            "TN" => Ok(Self::TN),
            "TX" => Ok(Self::TX),
            "UT" => Ok(Self::UT),
            "VT" => Ok(Self::VT),
            "VA" => Ok(Self::VA),
            "WA" => Ok(Self::WA),
            "WV" => Ok(Self::WV),
            "WI" => Ok(Self::WI),
            "WY" => Ok(Self::WY),
            _ => Err(ParseStateCodeError(s.to_string())),
        }
    }
}
