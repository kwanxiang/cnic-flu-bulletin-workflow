# CNIC Influenza Bulletin Workflow

This repository contains the code and derived analysis tables for the manuscript:

`From routine influenza bulletins to reusable surveillance data: forecasting and alerting as a public health informatics workflow in China`

## Overview

The project converts weekly Chinese National Influenza Center (CNIC) bulletin reports into a reusable influenza surveillance dataset and evaluates:

- short-term forecasting at 2- and 4-week horizons,
- one-week uncertainty calibration,
- 4-week high-activity alerting,
- robustness under delayed features and frozen latest-season validation,
- independent-source corroboration against the public WHO FluNet China record.

## Repository structure

- `src/`: extraction, data processing, modeling, robustness, alert evaluation, and plotting scripts
- `data/processed/weekly_extracted.csv`: processed weekly extraction table used in the reported analyses
- `data/raw/verified_report_corrections.csv`: manually verified corrections applied to two extracted reports
- `data/raw/flunet_china.csv`: public WHO FluNet China weekly data used for external corroboration
- `diagnostics/extraction_validation/`: manual validation summaries and audit files
- `outputs/tables/`: manuscript and supplement result tables

## Public data sources

- CNIC bulletin archive: `https://ivdc.chinacdc.cn/cnic/`
- WHO FluNet: `https://www.who.int/tools/flunet`

The repository does not include the raw CNIC PDF bulletin archive itself. Those reports remain available from the CNIC public website.

## Suggested run order

From the repository root:

```bash
python3 src/apply_verified_corrections.py
python3 src/build_dataset.py
python3 src/modeling.py
python3 src/robustness.py
python3 src/evaluation.py
python3 src/external_corroboration.py
python3 src/plots.py
```

Depending on the local Python environment, some optional outputs may require `xgboost`, `statsmodels`, `matplotlib`, and `PyMuPDF`.

## Notes

- The main operational endpoints are the 2- and 4-week forecasting tasks and the 4-week alert task.
- The 1-week task is retained mainly for uncertainty calibration.
- WHO FluNet comparison is treated as independent-source corroboration of the recovered national positivity trend, not as formal external validation of the predictive models.
