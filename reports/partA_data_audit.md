# Part A - Data Cleaning Audit Report

This report records row counts, missing cells, and outlier counts after each cleaning and preprocessing stage.

| Cleaning Step                          |   Row Count |   Missing Cells |   Outlier Count |
|:---------------------------------------|------------:|----------------:|----------------:|
| Raw Data                               |       12400 |            1245 |               0 |
| After Step 1: Remove Duplicates        |       12000 |            1200 |               0 |
| After Step 2: Standardize Strings      |       12000 |            1440 |               0 |
| After Step 3: Correct Data Types       |       12000 |            1440 |               0 |
| After Step 4: Remove Impossible Values |       11960 |            1437 |               0 |
| After Outlier Flagging: Training       |        9568 |            1148 |             124 |
| After Outlier Flagging: Testing        |        2392 |             289 |              30 |
| After Imputation: Training             |        9568 |               0 |               0 |
| After Imputation: Testing              |        2392 |               0 |               0 |
