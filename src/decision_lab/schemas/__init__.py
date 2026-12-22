"""Versioned Pydantic v2 and JSON Schema contracts for Decision Lab web bundles."""

from decision_lab.schemas.base import StrictSchemaModel, write_validated_bundle
from decision_lab.schemas.export import (
    JSON_SCHEMA_DRAFT,
    SCHEMA_CONTRACTS,
    SCHEMAS_DIR,
    SchemaContract,
    build_contract_json_schema,
    export_all_schemas,
)
from decision_lab.schemas.nfl_fourth_down import (
    NFL_SCHEMA_FILENAME,
    NFL_SCHEMA_ID,
    NFL_SCHEMA_VERSION,
    NflWebBundle,
)
from decision_lab.schemas.screening_thresholds import (
    SCREENING_SCHEMA_FILENAME,
    SCREENING_SCHEMA_ID,
    SCREENING_SCHEMA_VERSION,
    ScreeningWebBundle,
)
from decision_lab.schemas.spia_annuities import (
    SPIA_SCHEMA_FILENAME,
    SPIA_SCHEMA_ID,
    SPIA_SCHEMA_VERSION,
    SpiaWebBundle,
)
from decision_lab.schemas.spia_asset_location import AssetLocationComparisonSection
from decision_lab.schemas.spia_product_landscape import ProductLandscapeSection

__all__ = [
    "AssetLocationComparisonSection",
    "JSON_SCHEMA_DRAFT",
    "NFL_SCHEMA_FILENAME",
    "NFL_SCHEMA_ID",
    "NFL_SCHEMA_VERSION",
    "NflWebBundle",
    "ProductLandscapeSection",
    "SCHEMA_CONTRACTS",
    "SCHEMAS_DIR",
    "SCREENING_SCHEMA_FILENAME",
    "SCREENING_SCHEMA_ID",
    "SCREENING_SCHEMA_VERSION",
    "SPIA_SCHEMA_FILENAME",
    "SPIA_SCHEMA_ID",
    "SPIA_SCHEMA_VERSION",
    "SchemaContract",
    "ScreeningWebBundle",
    "SpiaWebBundle",
    "StrictSchemaModel",
    "build_contract_json_schema",
    "export_all_schemas",
    "write_validated_bundle",
]
