"""
Synthetic data generator for Primary Lymphoedema Gene Discovery Dashboard.
Simulates WES variant data, patient phenotypes, and gene annotations
representative of an ARPA-H LIGHT grant genomics research programme.
"""
import random
import pandas as pd
import numpy as np

random.seed(42)
np.random.seed(42)

# ─── Constants ──────────────────────────────────────────────────────────────

# Candidate genes implicated in lymphatic disorders / Primary Lymphoedema
LYMPHOEDEMA_GENES = [
    "FLT4", "FOXC2", "GATA2", "KIF11", "PIEZO1", "PTPN11",
    "GJC2", "CCBE1", "FAT4", "ADAMTS3", "HGF", "MET",
    "CELSR1", "VANGL1", "NOTCH1", "VEGFC", "NRP2", "ENG"
]

# Other genes (background variants — less likely pathogenic)
BACKGROUND_GENES = [
    "TP53", "BRCA1", "KRAS", "APC", "EGFR", "PTEN",
    "ATM", "CHEK2", "NBN", "RAD51C", "PALB2", "CDH1",
    "MLH1", "MSH2", "PMS2", "MSH6", "STK11", "VHL"
]

CHROMOSOMES = [str(i) for i in range(1, 23)] + ["X"]

VARIANT_TYPES = ["missense_variant", "frameshift_variant", "stop_gained",
                 "splice_region_variant", "synonymous_variant", "intron_variant"]

CONSEQUENCES_SEVERITY = {
    "frameshift_variant": 5,
    "stop_gained": 5,
    "splice_region_variant": 4,
    "missense_variant": 3,
    "synonymous_variant": 1,
    "intron_variant": 1,
}

# ICD-10 phenotype codes for lymphatic conditions
LYMPHATIC_PHENOTYPES = {
    "I89.0": "Lymphoedema NEC",
    "Q82.0": "Hereditary lymphoedema",
    "I89.1": "Lymphangitis",
    "Q82.8": "Congenital lymphatic malformation",
    "D18.1": "Lymphangioma",
}

ETHNICITIES = ["European", "South Asian", "African", "East Asian", "Latin American", "Other"]
SEXES = ["Female", "Male"]


def generate_patients(n: int = 120) -> pd.DataFrame:
    """Generate synthetic patient cohort with phenotype data."""
    patient_ids = [f"PT{str(i).zfill(4)}" for i in range(1, n + 1)]
    ages = np.random.randint(18, 75, size=n)
    sexes = np.random.choice(SEXES, size=n, p=[0.62, 0.38])
    ethnicities = np.random.choice(
        ETHNICITIES, size=n, p=[0.55, 0.15, 0.12, 0.08, 0.06, 0.04]
    )
    # Primary phenotype from OMIM/ICD-10
    phenotype_codes = np.random.choice(
        list(LYMPHATIC_PHENOTYPES.keys()), size=n,
        p=[0.45, 0.30, 0.10, 0.10, 0.05]
    )
    # Disease severity 1-3 (mild / moderate / severe)
    severity = np.random.choice([1, 2, 3], size=n, p=[0.35, 0.45, 0.20])
    # Family history flag
    family_history = np.random.choice([True, False], size=n, p=[0.40, 0.60])

    return pd.DataFrame({
        "patient_id": patient_ids,
        "age": ages,
        "sex": sexes,
        "ethnicity": ethnicities,
        "phenotype_icd10": phenotype_codes,
        "phenotype_label": [LYMPHATIC_PHENOTYPES[c] for c in phenotype_codes],
        "disease_severity": severity,
        "family_history": family_history,
    })


def generate_variants(n_variants: int = 600, n_patients: int = 120) -> pd.DataFrame:
    """Generate synthetic WES variant calls with VEP/CADD annotations."""
    patient_ids = [f"PT{str(i).zfill(4)}" for i in range(1, n_patients + 1)]

    # 70% of variants in lymphoedema-relevant genes, 30% background
    genes = (
        np.random.choice(LYMPHOEDEMA_GENES, size=int(n_variants * 0.70)).tolist()
        + np.random.choice(BACKGROUND_GENES, size=int(n_variants * 0.30)).tolist()
    )
    random.shuffle(genes)

    chromosomes = np.random.choice(CHROMOSOMES, size=n_variants)
    positions = np.random.randint(1_000_000, 250_000_000, size=n_variants)
    variant_types = np.random.choice(
        VARIANT_TYPES, size=n_variants,
        p=[0.45, 0.12, 0.08, 0.15, 0.12, 0.08]
    )

    # CADD phred scores: higher = more deleterious
    # Pathogenic variants tend to score > 20; benign < 10
    cadd_scores = []
    for vt in variant_types:
        if vt in ("frameshift_variant", "stop_gained"):
            cadd_scores.append(round(np.random.uniform(20, 40), 2))
        elif vt == "splice_region_variant":
            cadd_scores.append(round(np.random.uniform(15, 35), 2))
        elif vt == "missense_variant":
            cadd_scores.append(round(np.random.uniform(5, 35), 2))
        else:
            cadd_scores.append(round(np.random.uniform(1, 15), 2))

    # gnomAD allele frequencies — rare variants of interest (MAF < 0.01)
    gnomad_af = []
    for vt in variant_types:
        if vt in ("frameshift_variant", "stop_gained"):
            gnomad_af.append(round(np.random.uniform(0.0, 0.005), 6))
        elif vt == "missense_variant":
            gnomad_af.append(round(np.random.uniform(0.0, 0.05), 6))
        else:
            gnomad_af.append(round(np.random.uniform(0.0, 0.15), 6))

    # ClinVar pathogenicity classification
    clinvar_classes = []
    for cadd, af in zip(cadd_scores, gnomad_af):
        if cadd > 25 and af < 0.001:
            clinvar_classes.append("Likely Pathogenic")
        elif cadd > 20 and af < 0.01:
            clinvar_classes.append("Variant of Uncertain Significance")
        elif cadd > 15:
            clinvar_classes.append("Variant of Uncertain Significance")
        else:
            clinvar_classes.append("Likely Benign")

    # Zygosity
    zygosities = np.random.choice(
        ["Heterozygous", "Homozygous", "Hemizygous"],
        size=n_variants, p=[0.70, 0.20, 0.10]
    )

    assigned_patients = np.random.choice(patient_ids, size=n_variants)

    df = pd.DataFrame({
        "variant_id": [f"VAR{str(i).zfill(5)}" for i in range(1, n_variants + 1)],
        "patient_id": assigned_patients,
        "gene": genes,
        "chromosome": chromosomes,
        "position": positions,
        "variant_type": variant_types,
        "cadd_score": cadd_scores,
        "gnomad_af": gnomad_af,
        "clinvar_class": clinvar_classes,
        "zygosity": zygosities,
        "is_lymphoedema_gene": [g in LYMPHOEDEMA_GENES for g in genes],
    })

    return df


def generate_gene_annotations() -> pd.DataFrame:
    """Gene-level metadata: OMIM IDs, disease associations, pathway info."""
    all_genes = LYMPHOEDEMA_GENES + BACKGROUND_GENES

    omim_ids = {
        "FLT4": "190695", "FOXC2": "602402", "GATA2": "137295",
        "KIF11": "148760", "PIEZO1": "611184", "GJC2": "608803",
        "CCBE1": "612503", "VEGFC": "601528", "NOTCH1": "190198",
        "TP53": "191170", "BRCA1": "113705", "KRAS": "190070",
    }

    pathways = {
        "FLT4": "VEGF signalling / lymphangiogenesis",
        "FOXC2": "Transcription factor / lymphatic valve development",
        "GATA2": "Haematopoiesis / lymphatic development",
        "KIF11": "Cell cycle / kinesin motor",
        "PIEZO1": "Mechanosensing / RBC volume regulation",
        "GJC2": "Gap junction / lymphatic valve maintenance",
        "CCBE1": "VEGF-C processing / lymphangiogenesis",
        "VEGFC": "Lymphangiogenic growth factor",
        "NOTCH1": "Notch signalling / arterial specification",
    }

    records = []
    for gene in all_genes:
        records.append({
            "gene": gene,
            "omim_id": omim_ids.get(gene, ""),
            "lymphoedema_associated": gene in LYMPHOEDEMA_GENES,
            "pathway": pathways.get(gene, "Other / unknown pathway"),
            "gene_length_kb": round(np.random.uniform(5, 250), 1),
            "transcript_count": np.random.randint(1, 12),
        })

    return pd.DataFrame(records)


def generate_all():
    patients = generate_patients(120)
    variants = generate_variants(600, 120)
    genes = generate_gene_annotations()
    return patients, variants, genes


if __name__ == "__main__":
    patients, variants, genes = generate_all()
    patients.to_csv("patients.csv", index=False)
    variants.to_csv("variants.csv", index=False)
    genes.to_csv("gene_annotations.csv", index=False)
    print(f"Generated: {len(patients)} patients, {len(variants)} variants, {len(genes)} gene annotations")
