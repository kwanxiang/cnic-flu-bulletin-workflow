"""
extract_reports.py
==================
Extract structured data from CNIC influenza surveillance weekly report PDFs.
Handles reports from the raw archive, typically using the 2019+ subset.
Outputs CSV and Parquet with one row per report.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)
PDFTOTEXT = shutil.which("pdftotext")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_int(val):
    if val is None:
        return np.nan
    try:
        return int(str(val).replace(",", "").replace(" ", "").replace("\n", ""))
    except (ValueError, TypeError):
        return np.nan


def safe_float(val):
    if val is None:
        return np.nan
    try:
        return float(str(val).replace(",", "").replace(" ", "").replace("\n", ""))
    except (ValueError, TypeError):
        return np.nan


def first_match(pattern, text, group=1, flags=0):
    m = re.search(pattern, text, flags)
    return m.group(group) if m else None


def iso_week_bounds(year, week):
    """Return canonical Monday/Sunday dates for an ISO epidemiological week."""
    try:
        start = date.fromisocalendar(int(year), int(week), 1)
    except (TypeError, ValueError):
        return np.nan, np.nan
    end = start + timedelta(days=6)
    return start.isoformat(), end.isoformat()


def merge_missing_fields(base: dict, updates: dict) -> dict:
    """Fill only missing fields in ``base`` from ``updates``."""
    for key, value in updates.items():
        current = base.get(key, np.nan)
        if pd.isna(current) and not pd.isna(value):
            base[key] = value
    return base


def reconcile_virology_counts(rec: dict) -> dict:
    """Repair obvious hierarchy violations without overriding plausible totals."""
    rec = rec.copy()
    tol = 1e-9

    def _value(key):
        return rec.get(key, np.nan)

    families = [
        ("n_A_total", ["n_A_H1_total", "n_A_H3_total", "n_A_unsub_total"]),
        ("n_B_total", ["n_B_vic_total", "n_B_yam_total"]),
    ]

    for parent_key, child_keys in families:
        parent = _value(parent_key)
        if pd.isna(parent):
            continue

        child_vals = {k: _value(k) for k in child_keys}
        present = {k: v for k, v in child_vals.items() if not pd.isna(v)}
        if not present:
            continue

        child_sum = sum(float(v) for v in present.values())

        # Correct a single child that is clearly corrupted by OCR / table-token bleed.
        if child_sum > parent + 20:
            for child_key, child_val in present.items():
                other_sum = child_sum - float(child_val)
                if child_val > parent + 20 and other_sum <= parent + tol:
                    rec[child_key] = max(parent - other_sum, 0.0)
                    child_vals[child_key] = rec[child_key]
                    child_sum = other_sum + float(rec[child_key])
                    break

        # Keep small inconsistencies by promoting the parent to the detailed breakdown.
        if child_sum > parent + tol and child_sum <= parent + 20:
            rec[parent_key] = child_sum

    family_keys = ["n_A_total", "n_B_total"]
    if all(not pd.isna(_value(k)) for k in family_keys) and not pd.isna(_value("n_pos_total")):
        family_sum = float(_value("n_A_total")) + float(_value("n_B_total"))
        if family_sum > float(_value("n_pos_total")) + tol and family_sum <= float(_value("n_pos_total")) + 20:
            rec["n_pos_total"] = family_sum

    regional_keys = ["n_pos_south", "n_pos_north"]
    if all(not pd.isna(_value(k)) for k in regional_keys):
        regional_sum = float(_value("n_pos_south")) + float(_value("n_pos_north"))
        if pd.isna(_value("n_pos_total")) or (
            regional_sum > float(_value("n_pos_total")) + tol and regional_sum <= float(_value("n_pos_total")) + 20
        ):
            rec["n_pos_total"] = regional_sum

    return rec


def extract_pdf_text(pdf_path: str) -> str:
    try:
        doc = fitz.open(pdf_path)
        pages = [page.get_text("text") for page in doc]
        doc.close()
        text = "\n".join(pages)
        if text.strip():
            return text
    except Exception:
        pass

    if PDFTOTEXT:
        proc = subprocess.run(
            [PDFTOTEXT, pdf_path, "-"],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout

    raise RuntimeError(f"Unable to extract text from {pdf_path}")


# ---------------------------------------------------------------------------
# Field extraction
# ---------------------------------------------------------------------------

def parse_report(text: str, filename: str) -> dict:
    """Parse one report's full text into a structured dict."""
    rec = {"filename": filename}
    nt = _normalize_text(text)

    # ---- A. Meta: issue number ----
    issue_m = first_match(r"第\s*(\d+)\s*期", text)
    rec["report_issue"] = safe_int(issue_m)

    # ---- A. Meta: year and week ----
    fn_m = re.match(r"(\d{4})(\d{2})\.pdf", filename)
    if fn_m:
        rec["year"] = int(fn_m.group(1))
        rec["week"] = int(fn_m.group(2))
    else:
        yw_m = re.search(r"(\d{4})\s*年?第\s*(\d+)\s*[周期]", text)
        if yw_m:
            rec["year"] = int(yw_m.group(1))
            rec["week"] = int(yw_m.group(2))
        else:
            rec["year"] = np.nan
            rec["week"] = np.nan

    # ---- A. Meta: date range ----
    canonical_start, canonical_end = iso_week_bounds(rec["year"], rec["week"])
    rec["start_date"] = canonical_start
    rec["end_date"] = canonical_end

    date_m = re.search(
        r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日[－\-–—]\s*"
        r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日",
        text,
    )
    if date_m:
        try:
            rec["reported_start_date"] = (
                f"{date_m.group(1)}-{int(date_m.group(2)):02d}-{int(date_m.group(3)):02d}"
            )
            rec["reported_end_date"] = (
                f"{date_m.group(4)}-{int(date_m.group(5)):02d}-{int(date_m.group(6)):02d}"
            )
        except Exception:
            rec["reported_start_date"] = np.nan
            rec["reported_end_date"] = np.nan
    else:
        rec["reported_start_date"] = np.nan
        rec["reported_end_date"] = np.nan

    # ---- B. ILI% (South / North) ----
    south_ili = first_match(
        r"南方省份.{0,120}?ILI\s*%?\s*为\s*([\d.]+)\s*%",
        nt,
        flags=re.DOTALL,
    )
    north_ili = first_match(
        r"北方省份.{0,120}?ILI\s*%?\s*为\s*([\d.]+)\s*%",
        nt,
        flags=re.DOTALL,
    )
    rec["ili_pct_south"] = safe_float(south_ili)
    rec["ili_pct_north"] = safe_float(north_ili)

    # ---- C. Table 1: Lab testing results ----
    rec.update(parse_table1(text))

    # ---- C2. Fallback: parse from narrative text ----
    merge_missing_fields(rec, parse_narrative_virology(text, rec))
    rec = reconcile_virology_counts(rec)

    # ---- D. Outbreaks ----
    rec.update(parse_outbreaks(text))

    return rec


def _normalize_text(text: str) -> str:
    """Remove line breaks within Chinese text to fix split-word matching."""
    text = re.sub(r'(?<=[\u4e00-\u9fff])\n(?=[\u4e00-\u9fff])', '', text)
    text = re.sub(r'(?<=[\u4e00-\u9fff])\n(?=[A-Za-z0-9(（])', '', text)
    text = re.sub(r'(?<=[A-Za-z0-9)）%])\n(?=[\u4e00-\u9fff])', '', text)
    return text


def parse_narrative_virology(text: str, rec: dict) -> dict:
    """Fallback: extract virology data from narrative text when table parsing fails."""
    result = {}
    nt = _normalize_text(text)

    for region in ["south", "north"]:
        prefix = "南方省份" if region == "south" else "北方省份"
        pos_key = f"n_pos_{region}"
        rate_key = f"pos_rate_{region}"
        test_key = f"n_test_{region}"
        region_m = re.search(
            rf"{prefix}\s*检测到(?:\s*流感病毒阳性标本\s*(\d[\d,]*)\s*份|\s*流感阳性标本\s*(\d[\d,]*)\s*份|\s*(\d[\d,]*)\s*份流感(?:病毒)?阳性标本)\s*(?:\s*[（(]\s*([\d.]+)\s*%)?",
            nt,
        )
        if region_m:
            n_pos = safe_int(region_m.group(1) or region_m.group(2) or region_m.group(3))
            pos_rate = safe_float(region_m.group(4))
            if not pd.isna(n_pos):
                result[pos_key] = n_pos
            if not pd.isna(pos_rate):
                result[rate_key] = pos_rate
            if not pd.isna(n_pos) and not pd.isna(pos_rate) and pos_rate > 0:
                result[test_key] = int(round(n_pos * 100 / pos_rate))

        region_zero = re.search(
            rf"{prefix}(?:未检测到流感阳性标本|未检测到阳性标本|流感检测阳性数为0|流感检测阳性率为0)",
            nt,
        )
        if region_zero and pos_key not in result:
            result[pos_key] = 0
            if rate_key not in result:
                result[rate_key] = 0.0

        seg_m = re.search(
            rf"{prefix}\s*检测到(?:\s*流感病毒阳性标本\s*\d[\d,]*\s*份|\s*流感阳性标本\s*\d[\d,]*\s*份|\s*\d[\d,]*\s*份流感(?:病毒)?阳性标本).*?(?=南方省份\s*检测到|北方省份\s*检测到|[一二三四五六七八九十]．|图\d|$)",
            nt,
            re.DOTALL,
        )
        if seg_m:
            # The subtype composition is usually reported in the first sentence
            # after the regional positive-count summary; trimming avoids drift into
            # later antigenic-characterization paragraphs with unrelated counts.
            segment = seg_m.group(0)[:320]

            m_ab = re.search(
                r"A\s*型流感\s*(\d[\d,]*)\s*份.*?B\s*型流感\s*(\d[\d,]*)\s*份",
                segment,
                re.DOTALL,
            )
            if m_ab:
                result[f"n_A_{region}"] = safe_int(m_ab.group(1))
                result[f"n_B_{region}"] = safe_int(m_ab.group(2))

            m_h3 = re.search(r"(\d[\d,]*)\s*份为A\s*\(H3N2\)", segment)
            if m_h3:
                result[f"n_A_H3_{region}"] = safe_int(m_h3.group(1))

            m_h1 = re.search(r"(\d[\d,]*)\s*份为甲型H1N1", segment)
            if m_h1:
                result[f"n_A_H1_{region}"] = safe_int(m_h1.group(1))

            m_a_unsub = re.search(
                r"(\d[\d,]*)\s*份(?:为)?A\s*(?:型流感)?未分(?:亚)?型",
                segment,
            )
            if m_a_unsub:
                result[f"n_A_unsub_{region}"] = safe_int(m_a_unsub.group(1))

            m_b_vic = re.search(
                r"(\d[\d,]*)\s*份(?:B\s*型流感)?(?:均)?为?\s*B\s*\(Victoria\)\s*系流感",
                segment,
            )
            if m_b_vic:
                result[f"n_B_vic_{region}"] = safe_int(m_b_vic.group(1))

            m_b_yam = re.search(
                r"(\d[\d,]*)\s*份(?:B\s*型流感)?(?:均)?为?\s*B\s*\(Yamagata\)\s*系流感",
                segment,
            )
            if m_b_yam:
                result[f"n_B_yam_{region}"] = safe_int(m_b_yam.group(1))

    # Total tested and positive from narrative
    m = re.search(
        r"共检测流感样病例(?:监测)?标本\s*(\d[\d,]*)\s*份.*?"
        r"流感病毒阳性标本\s*(\d[\d,]*)\s*份\s*[（(]\s*([\d.]+)\s*%",
        nt, re.DOTALL,
    )
    if m:
        result["n_test_total"] = safe_int(m.group(1))
        result["n_pos_total"] = safe_int(m.group(2))
        result["pos_rate_total"] = safe_float(m.group(3))
    else:
        m2 = re.search(
            r"共检测流感样病例(?:监测)?标本\s*(\d[\d,]*)\s*份", nt
        )
        if m2:
            result["n_test_total"] = safe_int(m2.group(1))
        m_total_pos = re.search(
            r"(?:检测到\s*)?(\d[\d,]*)\s*份流感病毒阳性标本|流感病毒阳性标本\s*(\d[\d,]*)\s*份",
            nt,
        )
        if m_total_pos:
            total_pos = safe_int(m_total_pos.group(1) or m_total_pos.group(2))
            result["n_pos_total"] = total_pos
            n_test = result.get("n_test_total", rec.get("n_test_total", np.nan))
            if not pd.isna(n_test) and n_test > 0:
                result["pos_rate_total"] = round(total_pos / n_test * 100, 2)
        elif re.search(r"未检测到流感病毒阳性标本", nt) and "n_pos_total" not in result:
            result["n_pos_total"] = 0
            result["pos_rate_total"] = 0.0

    # South/North positivity rates from narrative
    m_s = re.search(r"南方省份流感检测阳性率为\s*([\d.]+)\s*%", nt)
    if m_s:
        result["pos_rate_south"] = safe_float(m_s.group(1))

    m_n = re.search(r"北方省份流感检测阳性率为\s*([\d.]+)\s*%", nt)
    if m_n:
        result["pos_rate_north"] = safe_float(m_n.group(1))

    # Derive total counts from regional narrative if needed.
    n_test_south = result.get("n_test_south", rec.get("n_test_south", np.nan))
    n_test_north = result.get("n_test_north", rec.get("n_test_north", np.nan))
    n_pos_south = result.get("n_pos_south", rec.get("n_pos_south", np.nan))
    n_pos_north = result.get("n_pos_north", rec.get("n_pos_north", np.nan))

    if not pd.isna(n_pos_south) and not pd.isna(n_pos_north):
        summed_n_pos = int(n_pos_south + n_pos_north)
        current_total = result.get("n_pos_total", rec.get("n_pos_total", np.nan))
        if pd.isna(current_total) or abs(float(current_total) - summed_n_pos) > 0.5:
            result["n_pos_total"] = summed_n_pos

    if "n_test_total" not in result:
        if not pd.isna(n_test_south) and not pd.isna(n_test_north):
            result["n_test_total"] = int(n_test_south + n_test_north)

    if pd.isna(rec.get("pos_rate_total", np.nan)):
        n_test_total = result.get("n_test_total", rec.get("n_test_total", np.nan))
        n_pos_total = result.get("n_pos_total", rec.get("n_pos_total", np.nan))
        if not pd.isna(n_test_total) and not pd.isna(n_pos_total) and n_test_total > 0:
            result["pos_rate_total"] = round(n_pos_total / n_test_total * 100, 2)

    for family, total_key in [
        ("n_A", "n_A_total"),
        ("n_B", "n_B_total"),
        ("n_A_H3", "n_A_H3_total"),
        ("n_A_H1", "n_A_H1_total"),
        ("n_A_unsub", "n_A_unsub_total"),
        ("n_B_vic", "n_B_vic_total"),
        ("n_B_yam", "n_B_yam_total"),
    ]:
        south_val = result.get(f"{family}_south", rec.get(f"{family}_south", np.nan))
        north_val = result.get(f"{family}_north", rec.get(f"{family}_north", np.nan))
        if not pd.isna(south_val) and not pd.isna(north_val):
            summed_total = int(south_val + north_val)
            current_total = result.get(total_key, rec.get(total_key, np.nan))
            if pd.isna(current_total) or abs(float(current_total) - summed_total) > 0.5:
                result[total_key] = summed_total

    # A型 and B型 counts from narrative
    m_ab = re.search(
        r"A\s*型流感\s*(\d[\d,]*)\s*份.*?"
        r"B\s*型流感\s*(\d[\d,]*)\s*份",
        nt, re.DOTALL,
    )
    if m_ab:
        result["n_A_total"] = safe_int(m_ab.group(1))
        result["n_B_total"] = safe_int(m_ab.group(2))

    return result


def parse_table1(text: str) -> dict:
    """Parse Table 1: lab testing results."""
    result = {}

    table_start = text.find("流感样病例监测实验室检测结果")
    if table_start < 0:
        table_start = text.find("实验室检测结果")
    if table_start < 0:
        return result

    end_candidates = []
    for marker in ["表2", "图1", "（一）流感监测哨点医院报告情况", "流感样病例报告", "三、暴发疫情"]:
        idx = text.find(marker, table_start + 1)
        if idx > table_start:
            end_candidates.append(idx)
    chunk_end = min(end_candidates) if end_candidates else table_start + 1200
    chunk = text[table_start:chunk_end]
    if len(chunk) < 80:
        return result
    if "检测数" not in chunk or "阳性数" not in chunk:
        return result

    rows_config = [
        ("检测数", ["n_test_south", "n_test_north", "n_test_total"]),
        ("阳性数", ["n_pos_south", "n_pos_north", "n_pos_total"]),
        ("A 型",   ["n_A_south", "n_A_north", "n_A_total"]),
        ("A(H1N1)pdm09", ["n_A_H1_south", "n_A_H1_north", "n_A_H1_total"]),
        ("季节性A(H1N1)", ["n_A_H1_seasonal_south", "n_A_H1_seasonal_north", "n_A_H1_seasonal_total"]),
        ("A(H3N2)",      ["n_A_H3_south", "n_A_H3_north", "n_A_H3_total"]),
        ("A(unsubtyped)", ["n_A_unsub_south", "n_A_unsub_north", "n_A_unsub_total"]),
        ("B 型",   ["n_B_south", "n_B_north", "n_B_total"]),
        ("Victoria",     ["n_B_vic_south", "n_B_vic_north", "n_B_vic_total"]),
        ("Yamagata",     ["n_B_yam_south", "n_B_yam_north", "n_B_yam_total"]),
    ]

    for label, fields in rows_config:
        label_nospace = label.replace(" ", "")
        idx = chunk.find(label)
        if idx < 0:
            idx = chunk.find(label_nospace)
        if idx < 0:
            alt = label.replace("(", "（").replace(")", "）")
            idx = chunk.find(alt)
        if idx < 0:
            for f in fields:
                result[f] = np.nan
            continue

        after = chunk[idx + len(label) : idx + len(label) + 250]
        tokens = re.findall(r"(\d[\d,]*)\s*(?:\([\d.]+%?\))?", after)

        for j, f in enumerate(fields):
            if j < len(tokens):
                result[f] = safe_int(tokens[j])
            else:
                result[f] = np.nan

    # Positivity rates from percentage in parentheses
    pos_idx = chunk.find("阳性数")
    if pos_idx >= 0:
        after_pos = chunk[pos_idx : pos_idx + 250]
        pct_matches = re.findall(r"\d[\d,]*\s*\(([\d.]+)%\)", after_pos)
        for j, region in enumerate(["south", "north", "total"]):
            key = f"pos_rate_{region}"
            if j < len(pct_matches):
                result[key] = safe_float(pct_matches[j])
            else:
                n_pos = result.get(f"n_pos_{region}", np.nan)
                n_test = result.get(f"n_test_{region}", np.nan)
                if not pd.isna(n_pos) and not pd.isna(n_test) and n_test > 0:
                    result[key] = round(n_pos / n_test * 100, 1)
                else:
                    result[key] = np.nan

    return result


def parse_outbreaks(text: str) -> dict:
    """Parse outbreak information."""
    result = {}

    no_outbreak = re.search(
        r"全国[（(]?未含港澳台[）)]?[，,]?[下同，]*未报告流感样病例暴\s*发?\s*疫情", text
    )
    if not no_outbreak:
        no_outbreak = re.search(r"全国未报告流感样病例暴\s*发?\s*疫情", text)
    if no_outbreak:
        result["ili_outbreaks_week_total"] = 0
    else:
        week_m = re.search(
            r"全国\s*(?:共\s*)?报告\s*(\d+)\s*起流感样病例暴\s*发?\s*疫情", text
        )
        result["ili_outbreaks_week_total"] = (
            safe_int(week_m.group(1)) if week_m else np.nan
        )

    cum_m = re.search(
        r"流感样病例暴\s*发?\s*疫情\s*[（(]\s*10\s*例及以上\s*[）)]\s*(\d+)\s*起",
        text,
    )
    result["ili_outbreaks_cum_total"] = (
        safe_int(cum_m.group(1)) if cum_m else np.nan
    )

    return result


def _extract_single(pdf_path_str: str) -> tuple[dict, dict]:
    """Worker-safe wrapper for extracting one PDF."""
    pdf_path = Path(pdf_path_str)
    t0 = time.time()
    missing_fields, success = [], True
    try:
        text = extract_pdf_text(str(pdf_path))
        rec = parse_report(text, pdf_path.name)
        for field in ["ili_pct_south", "ili_pct_north", "n_test_total", "n_pos_total"]:
            if pd.isna(rec.get(field, np.nan)):
                missing_fields.append(field)
        if missing_fields:
            success = False
    except Exception as exc:
        rec = {"filename": pdf_path.name}
        success = False
        missing_fields.append(f"EXTRACTION_FAILED: {exc}")

    log_rec = {
        "filename": pdf_path.name,
        "success": success,
        "missing": "; ".join(missing_fields),
        "sec": round(time.time() - t0, 3),
    }
    return rec, log_rec


# ---------------------------------------------------------------------------
# Main extraction pipeline
# ---------------------------------------------------------------------------

def extract_all(
    pdf_dir: str,
    output_dir: str,
    start_year: int | None = None,
    end_year: int | None = None,
    start_yw: int | None = None,
    end_yw: int | None = None,
    workers: int = 1,
):
    """Extract data from PDFs and save to CSV and Parquet."""
    pdf_dir = Path(pdf_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = []
    for path in sorted(pdf_dir.glob("*.pdf")):
        if path.name.startswith("._"):
            continue
        try:
            year = int(path.stem[:4])
            week = int(path.stem[4:6])
        except ValueError:
            continue
        yearweek = year * 100 + week
        if start_year is not None and year < start_year:
            continue
        if end_year is not None and year > end_year:
            continue
        if start_yw is not None and yearweek < start_yw:
            continue
        if end_yw is not None and yearweek > end_yw:
            continue
        pdf_files.append(path)
    if not pdf_files:
        logger.error(f"No PDF files found in {pdf_dir}")
        return None

    logger.info(f"Found {len(pdf_files)} PDF files")
    records, log_records = [], []

    if workers <= 1:
        for pdf_path in tqdm(pdf_files, desc="Extracting"):
            rec, log_rec = _extract_single(str(pdf_path))
            records.append(rec)
            log_records.append(log_rec)
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(_extract_single, str(pdf_path)): pdf_path.name
                for pdf_path in pdf_files
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Extracting"):
                rec, log_rec = future.result()
                records.append(rec)
                log_records.append(log_rec)

    df = pd.DataFrame(records)
    log_df = pd.DataFrame(log_records)
    if "year" in df.columns and "week" in df.columns:
        df = df.sort_values(["year", "week"]).reset_index(drop=True)

    df.to_csv(output_dir / "weekly_extracted.csv",
              index=False, encoding="utf-8-sig")
    df.to_parquet(output_dir / "weekly_extracted.parquet", index=False)
    log_df.to_csv(output_dir / "extraction_log.csv",
                  index=False, encoding="utf-8-sig")

    n_ok = log_df["success"].sum()
    logger.info(f"Done: {n_ok}/{len(log_df)} fully extracted")
    fails = log_df[~log_df["success"]]
    if len(fails):
        for _, r in fails.head(20).iterrows():
            logger.warning(f"  {r['filename']}: {r['missing']}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--start-year", type=int, default=None)
    parser.add_argument("--end-year", type=int, default=None)
    parser.add_argument("--start-yw", type=int, default=None)
    parser.add_argument("--end-yw", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    pdf_dir = Path(args.pdf_dir) if args.pdf_dir else base_dir / "data" / "raw" / "pdfs"
    out_dir = Path(args.output_dir) if args.output_dir else base_dir / "data" / "processed"

    print(f"PDF directory: {pdf_dir}")
    print(f"Output directory: {out_dir}")

    extract_all(
        str(pdf_dir),
        str(out_dir),
        start_year=args.start_year,
        end_year=args.end_year,
        start_yw=args.start_yw,
        end_yw=args.end_yw,
        workers=args.workers,
    )
