# EDA Summary

**Shape:** 60,000 rows x 13 columns


## Data types

|                           | dtype          |
|:--------------------------|:---------------|
| transaction_id            | str            |
| customer_id               | str            |
| timestamp                 | datetime64[us] |
| amount                    | float64        |
| transaction_type          | str            |
| merchant_category         | str            |
| location                  | str            |
| is_foreign_transaction    | int64          |
| account_age_days          | int64          |
| customer_avg_amount_30d   | float64        |
| num_transactions_last_24h | int64          |
| hour_of_day               | int64          |
| is_fraud                  | int64          |


## Missing values

No missing values.



## Duplicate rows: 0


## Class distribution

Legitimate: 58,093 | Fraudulent: 1,907 | Fraud rate: 3.18%


## Numeric feature summary

|                           |   count |       mean |         std |   min |    25% |     50% |     75% |     max |
|:--------------------------|--------:|-----------:|------------:|------:|-------:|--------:|--------:|--------:|
| amount                    |   60000 |   89.8091  |  117.652    |  1.06 |  27.88 |   54.44 |  106.93 | 5843.17 |
| account_age_days          |   60000 | 1823.77    | 1052.44     |  1    | 909    | 1826    | 2733    | 3649    |
| customer_avg_amount_30d   |   60000 |   65.3662  |   43.0297   |  4.66 |  36.53 |   54.74 |   81.81 |  635.09 |
| num_transactions_last_24h |   60000 |    1.99127 |    1.40877  |  0    |   1    |    2    |    3    |   10    |
| hour_of_day               |   60000 |   11.5015  |    6.9156   |  0    |   6    |   11    |   17    |   23    |
| is_foreign_transaction    |   60000 |    0.07965 |    0.270753 |  0    |   0    |    0    |    0    |    1    |


## Outlier analysis (IQR, 1.5x rule)

- `amount`: 4,673 outliers (7.79%)
- `account_age_days`: 0 outliers (0.00%)
- `customer_avg_amount_30d`: 2,760 outliers (4.60%)
- `num_transactions_last_24h`: 246 outliers (0.41%)
- `hour_of_day`: 0 outliers (0.00%)


## Correlation with is_fraud

|                           |   correlation |
|:--------------------------|--------------:|
| is_fraud                  |    1          |
| amount                    |    0.109555   |
| is_foreign_transaction    |    0.0898702  |
| num_transactions_last_24h |    0.020951   |
| account_age_days          |   -0.00514583 |
| customer_avg_amount_30d   |   -0.0510834  |
| hour_of_day               |   -0.0512638  |


## Fraud rate by transaction type

| transaction_type   |   fraud_rate_pct |
|:-------------------|-----------------:|
| TRANSFER           |             7.6  |
| CASH_OUT           |             7.5  |
| PAYMENT            |             1.33 |
| CASH_IN            |             1.33 |
| DEBIT              |             1.17 |