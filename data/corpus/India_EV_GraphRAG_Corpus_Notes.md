# India EV GraphRAG Corpus Notes

**Purpose:** Supplementary Markdown source for RelationRAG. Use
alongside original datasets; this file is not a substitute for them.

## 1. Recommended CSV sources

### EV registrations by state and month

-   [VAHAN-derived registrations by year, month, state, RTO, norms and
    fuel](https://dataful.in/datasets/21142/)
-   Source organisation: Ministry of Road Transport and Highways (VAHAN
    data).
-   Fields include `year`, `month`, `state`, `rto`, `norms`, `fuel`,
    `value`, `unit`.
-   Coverage shown on dataset page: 2014--2026.
-   Record download date and dataset version because the dataset is
    periodically refreshed.

### EV registrations by manufacturer

-   [VAHAN-derived registrations by year, month, state, RTO, maker and
    fuel type](https://dataful.in/datasets/21105/)
-   Useful fields: `year`, `month`, `state`, `rto`, `maker`, `fuel`,
    `value`, `unit`.
-   Useful for connecting manufacturers to geographic and temporal
    registration observations.

### Charging station locations

-   [India EV Charging Stations community
    compilation](https://github.com/reclaimchennai/india-ev-charging-dataset)
-   The repository describes a merged, geolocated dataset compiled from
    multiple sources.
-   This is community-compiled, not an official government master list.
    Retain source attribution and verification fields.

## 2. Official charging infrastructure references

-   [PIB / Ministry of Heavy Industries, 16 December
    2025](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2204635&lang=1&reg=3):
    reports 29,151 charging stations installed over the preceding five
    years, including 8,805 fast and 20,346 slow stations. It also
    reports 479 FAME-I and 9,097 FAME-II installations and a ₹2,000
    crore PM E-DRIVE allocation for charging infrastructure.
-   [PIB / Ministry of Heavy Industries, 2026
    update](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2246042&lang=1&reg=3):
    gives state-wise OMC EV public charging station figures up to 1
    March 2026.

**Important:** Installed, operational and decommissioned charging
stations are different measures. Preserve measure, source scope and
reporting date.

## 3. Suggested graph model

**Node labels:** `State`, `RTO`, `VehicleManufacturer`,
`VehicleCategory`, `RegistrationObservation`, `ChargingStation`,
`ChargingOperator`, `Policy`, `Scheme`, `Ministry`, `SourceDocument`.

**Relationship types:** -
`(VehicleManufacturer)-[:HAS_REGISTRATION_OBSERVATION]->(RegistrationObservation)` -
`(RegistrationObservation)-[:IN_STATE]->(State)` -
`(RegistrationObservation)-[:AT_RTO]->(RTO)` -
`(ChargingStation)-[:LOCATED_IN]->(State)` -
`(ChargingStation)-[:OPERATED_BY]->(ChargingOperator)` -
`(Scheme)-[:FUNDS_OR_SUPPORTS]->(ChargingInfrastructure)` -
`(Policy)-[:ISSUED_BY]->(Ministry)` -
`(Claim)-[:SUPPORTED_BY]->(SourceDocument)`

A `RegistrationObservation` can store `year`, `month`, `fuel`,
`vehicle_category`, `count`, `unit` and `source_id`. Do not create one
graph node per registered vehicle for aggregate data.

## 4. Provenance fields

For each claim or observation, preserve fields where the source supports
them:

``` json
{
  "source_id": "unique-source-id",
  "source_title": "Original dataset or document title",
  "source_url": "Original source URL",
  "published_at": "YYYY-MM-DD",
  "reported_at": "YYYY-MM-DD",
  "valid_from": null,
  "valid_to": null,
  "geography": "State or India",
  "measure": "installed | operational | registrations",
  "evidence_text": "Supporting passage or row reference"
}
```

Do not invent dates or validity periods; use `null` when not provided.

## 5. Example multi-hop questions

1.  Which states have high EV registration counts and substantial
    reported charging infrastructure?
2.  Which manufacturers have the highest registration counts in a
    selected state and period?
3.  How do charging station counts reported under different schemes
    compare across states?
4.  Which source documents support the reported charging infrastructure
    figures for a state?
5.  How do registration trends and charging infrastructure counts change
    over time?

Questions about co-occurrence or correlation are descriptive, not
causal. Do not claim charging infrastructure caused higher registrations
based only on these datasets.

## 6. Data quality checklist

-   [ ] Keep original CSVs unchanged.
-   [ ] Save source URL, download date and file checksum.
-   [ ] Standardise state and manufacturer names in a separate cleaned
    layer.
-   [ ] Document which fuel categories count as EVs.
-   [ ] Distinguish installed, operational and decommissioned chargers.
-   [ ] Preserve source provenance for every graph relationship.
-   [ ] Flag ambiguous entities for review.
-   [ ] Use the same source corpus for Vector RAG and GraphRAG.

## 7. Sources

1.  MoRTH / VAHAN-derived registrations:
    https://dataful.in/datasets/21142/
2.  VAHAN-derived registrations by maker:
    https://dataful.in/datasets/21105/
3.  Ministry of Heavy Industries, PIB, 16 December 2025:
    https://www.pib.gov.in/PressReleasePage.aspx?PRID=2204635&lang=1&reg=3
4.  Ministry of Heavy Industries, PIB, 2026 OMC update:
    https://www.pib.gov.in/PressReleasePage.aspx?PRID=2246042&lang=1&reg=3
5.  Reclaim Chennai community charging dataset:
    https://github.com/reclaimchennai/india-ev-charging-dataset
