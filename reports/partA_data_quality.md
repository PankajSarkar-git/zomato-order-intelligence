# Part A - Data Quality Report

This report evaluates the dataset across four data quality dimensions. Affected rows represent distinct records containing at least one issue within each dimension.

| dimension    | defect                                                                    |   affected_rows | cleaning_action                                                                              |
|:-------------|:--------------------------------------------------------------------------|----------------:|:---------------------------------------------------------------------------------------------|
| Accuracy     | 400 duplicate rows, 25 zero-item rows, 15 negative-distance rows          |             440 | Removed exact duplicates and impossible records                                              |
| Completeness | 1245 missing cells and 246 weather values marked NA                       |            1432 | Preserved missing values during cleaning; imputed using training-set median and weather mode |
| Consistency  | 21 raw city variations, 76 Bangalore rows, 1254 INR text-formatted values |            1325 | Standardized city names and converted INR values to numeric                                  |
| Timeliness   | 0 invalid timestamps and 0 timestamps outside expected date range         |               0 | Parsed timestamps using the two specified date formats and validated the expected date range |

## Validation Summary

- Raw rows: 12,400
- Cleaned training rows: 9,568
- Missing cells before imputation: 1,148
- Missing cells after imputation: 0
- Unique cities after cleaning: 5
- Invalid timestamps after cleaning: 0
- Timestamps outside expected range: 0
