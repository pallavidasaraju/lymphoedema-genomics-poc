"""Tests for Primary Lymphoedema Gene Discovery POC data generation."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import pandas as pd
import numpy as np
from sample_data import (
    generate_patients, generate_variants, generate_gene_annotations,
    generate_all, LYMPHOEDEMA_GENES, BACKGROUND_GENES, LYMPHATIC_PHENOTYPES
)


# ─── Patient Tests ───────────────────────────────────────────────────────────

def test_patient_count():
    patients = generate_patients(120)
    assert len(patients) == 120, "Should generate exactly 120 patients"


def test_patient_columns():
    patients = generate_patients(50)
    expected = {"patient_id", "age", "sex", "ethnicity",
                "phenotype_icd10", "phenotype_label", "disease_severity", "family_history"}
    assert expected.issubset(set(patients.columns)), "Missing expected columns"


def test_patient_ids_unique():
    patients = generate_patients(120)
    assert patients["patient_id"].is_unique, "Patient IDs must be unique"


def test_patient_ages_valid():
    patients = generate_patients(100)
    assert patients["age"].between(18, 74).all(), "Ages should be 18–74"


def test_patient_sex_values():
    patients = generate_patients(100)
    assert set(patients["sex"].unique()).issubset({"Female", "Male"}), "Invalid sex values"


def test_patient_severity_range():
    patients = generate_patients(100)
    assert patients["disease_severity"].isin([1, 2, 3]).all(), "Severity must be 1, 2, or 3"


def test_patient_phenotype_icd10_valid():
    patients = generate_patients(100)
    valid_codes = set(LYMPHATIC_PHENOTYPES.keys())
    assert patients["phenotype_icd10"].isin(valid_codes).all(), "Invalid ICD-10 codes"


def test_patient_family_history_boolean():
    patients = generate_patients(50)
    assert patients["family_history"].dtype == bool, "family_history should be boolean"


# ─── Variant Tests ───────────────────────────────────────────────────────────

def test_variant_count():
    variants = generate_variants(600, 120)
    assert len(variants) == 600, "Should generate exactly 600 variants"


def test_variant_columns():
    variants = generate_variants(100, 50)
    expected = {"variant_id", "patient_id", "gene", "chromosome", "position",
                "variant_type", "cadd_score", "gnomad_af", "clinvar_class",
                "zygosity", "is_lymphoedema_gene"}
    assert expected.issubset(set(variants.columns)), "Missing variant columns"


def test_variant_ids_unique():
    variants = generate_variants(200, 50)
    assert variants["variant_id"].is_unique, "Variant IDs must be unique"


def test_cadd_scores_range():
    variants = generate_variants(300, 60)
    assert variants["cadd_score"].between(0, 50).all(), "CADD scores should be 0–50"


def test_gnomad_af_range():
    variants = generate_variants(300, 60)
    assert (variants["gnomad_af"] >= 0).all(), "gnomAD AF cannot be negative"
    assert (variants["gnomad_af"] <= 1).all(), "gnomAD AF cannot exceed 1"


def test_clinvar_class_values():
    variants = generate_variants(200, 50)
    valid = {"Likely Pathogenic", "Variant of Uncertain Significance", "Likely Benign"}
    assert set(variants["clinvar_class"].unique()).issubset(valid), "Invalid ClinVar classes"


def test_lymphoedema_gene_flag():
    variants = generate_variants(200, 50)
    lym_genes = set(LYMPHOEDEMA_GENES)
    for _, row in variants.iterrows():
        if row["is_lymphoedema_gene"]:
            assert row["gene"] in lym_genes, f"{row['gene']} flagged as lymphoedema but not in list"


def test_rare_variants_present():
    """At least some variants should be rare (MAF < 1%)."""
    variants = generate_variants(300, 60)
    rare = variants[variants["gnomad_af"] < 0.01]
    assert len(rare) > 50, "Should have substantial rare variants (MAF < 1%)"


def test_likely_pathogenic_present():
    variants = generate_variants(400, 80)
    path = variants[variants["clinvar_class"] == "Likely Pathogenic"]
    assert len(path) > 0, "Should have some Likely Pathogenic variants"


# ─── Gene Annotation Tests ───────────────────────────────────────────────────

def test_gene_annotation_columns():
    genes = generate_gene_annotations()
    expected = {"gene", "omim_id", "lymphoedema_associated", "pathway",
                "gene_length_kb", "transcript_count"}
    assert expected.issubset(set(genes.columns)), "Missing gene annotation columns"


def test_gene_annotation_count():
    genes = generate_gene_annotations()
    expected_count = len(LYMPHOEDEMA_GENES) + len(BACKGROUND_GENES)
    assert len(genes) == expected_count, "Gene annotation count mismatch"


def test_lymphoedema_genes_all_present():
    genes = generate_gene_annotations()
    annotated = set(genes[genes["lymphoedema_associated"]]["gene"].tolist())
    for g in LYMPHOEDEMA_GENES:
        assert g in annotated, f"Lymphoedema gene {g} missing from annotations"


def test_gene_length_positive():
    genes = generate_gene_annotations()
    assert (genes["gene_length_kb"] > 0).all(), "Gene lengths must be positive"


# ─── Integration Tests ───────────────────────────────────────────────────────

def test_generate_all_returns_three_dfs():
    patients, variants, genes = generate_all()
    assert isinstance(patients, pd.DataFrame), "patients should be DataFrame"
    assert isinstance(variants, pd.DataFrame), "variants should be DataFrame"
    assert isinstance(genes, pd.DataFrame), "genes should be DataFrame"


def test_patient_variant_ids_overlap():
    """All variant patient_ids should exist in the patients table."""
    patients, variants, _ = generate_all()
    patient_set = set(patients["patient_id"])
    assert variants["patient_id"].isin(patient_set).all(), "Variant patient_ids must exist in patients"
