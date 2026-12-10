# Xente Fraud Detection Dataset — Data Dictionary

## Provenance and use

- Official source: [Zindi — Xente Fraud Detection Challenge data](https://zindi.africa/competitions/xente-fraud-detection-challenge/data)
- The challenge describes historical transactions from Xente, an e-commerce and financial-services platform in Uganda. The source describes the challenge files as transactions from 15 November 2018 onward; the local `training.csv` snapshot used here covers 15 Nov 2018–13 Feb 2019.
- The supplied local file has **95,662 rows and 16 columns**. This is the observed local file, not the total transaction count advertised for the full challenge.
- Zindi's published competition rules state that the competition data may not be transmitted, duplicated, published, redistributed, or made available to non-participants, including by uploading to public GitHub. Keep the raw CSV private and out of new commits. See the repository README for an important note about existing Git history.
- The source describes the rows as platform transactions. No claim is made here that the records are public-domain or that the identifiers are officially anonymized.

## Source fields

| Field | Meaning / observed role | Modeling action |
|---|---|---|
| `TransactionId` | Unique transaction identifier | Excluded (identifier) |
| `BatchId` | Identifier for a batch/bulk transaction | Excluded (identifier) |
| `AccountId` | Platform account identifier | Excluded; could create memorization/leakage |
| `SubscriptionId` | Subscription identifier | Excluded; could create memorization/leakage |
| `CustomerId` | Customer identifier | Excluded; could create memorization/leakage |
| `CurrencyCode` | Currency code | Excluded (constant in this file) |
| `CountryCode` | Country code | Excluded (constant in this file) |
| `ProviderId` | Source/provider of the purchased item | Kept as categorical |
| `ProductId` | Purchased item/product code | Kept as categorical |
| `ProductCategory` | Broader product group | Kept as categorical |
| `ChannelId` | Transaction channel code | Kept as categorical |
| `Amount` | Signed transaction amount; negative values represent credits | Kept as numeric; robust-scaled only for models that need scaling |
| `Value` | Absolute transaction value | Kept as numeric; highly correlated with `Amount` |
| `TransactionStartTime` | Transaction start timestamp | Replaced by hour, weekday, day-of-month, month, weekend features |
| `PricingStrategy` | Coded pricing-strategy category | Kept as categorical (one-hot encoded) |
| `FraudResult` | Binary fraud outcome: 1 = fraud, 0 = non-fraud | Target only; never an input |

The field meanings above follow the competition data dictionary and its challenge description. Exact source files require acceptance of Zindi's terms.

## Engineered model inputs (12)

Numeric: `Amount`, `Value`, `Hour`, `DayOfWeek`, `DayOfMonth`, `Month`, `IsWeekend`.

Categorical: `ProviderId`, `ProductId`, `ProductCategory`, `ChannelId`, `PricingStrategy`.

Identifiers, constant columns, original timestamp, and target are excluded. The `Amount != abs(Value)` mismatch indicator present in the exploratory notebook is deliberately omitted: the two monetary fields are already available, highly correlated, and the mismatch pattern may be a source-specific artifact rather than a reliable production signal.
