"""
Primary Lymphoedema Gene Discovery Dashboard
Demonstrates computational genomics approaches for disease gene characterisation.
ARPA-H LIGHT Grant — Lymphovascular Research Group simulation.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sample_data import generate_all

st.set_page_config(
    page_title="Lymphoedema Gene Discovery Dashboard",
    page_icon="🧬",
    layout="wide",
)

# ─── Load Data ───────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    patients, variants, genes = generate_all()
    return patients, variants, genes

patients, variants, genes = load_data()

# ─── Header ──────────────────────────────────────────────────────────────────
st.title("🧬 Primary Lymphoedema Gene Discovery Dashboard")
st.caption(
    "Computational genomics pipeline for candidate gene characterisation | "
    "ARPA-H LIGHT Grant — Lymphovascular Research | "
    "Pallavi Dasaraju — City St George's University London"
)

# ─── KPI Row ─────────────────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)
total_variants = len(variants)
rare_variants = variants[variants["gnomad_af"] < 0.01]
likely_path = variants[variants["clinvar_class"] == "Likely Pathogenic"]
lymph_gene_vars = variants[variants["is_lymphoedema_gene"]]
candidate_genes = variants[
    (variants["is_lymphoedema_gene"]) &
    (variants["cadd_score"] > 20) &
    (variants["gnomad_af"] < 0.01)
]["gene"].nunique()

col1.metric("Total Variants", f"{total_variants:,}")
col2.metric("Rare Variants (MAF < 1%)", f"{len(rare_variants):,}")
col3.metric("Likely Pathogenic", f"{len(likely_path):,}")
col4.metric("Lymphoedema Gene Hits", f"{len(lymph_gene_vars):,}")
col5.metric("Candidate Genes", f"{candidate_genes}")

st.divider()

# ─── Tabs ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔬 Variant Overview",
    "🧪 Candidate Gene Ranking",
    "📊 CADD & gnomAD Filtering",
    "👥 Patient Cohort",
    "🗺️ Phenotype-Genotype Map"
])

# ─── TAB 1: Variant Overview ─────────────────────────────────────────────────
with tab1:
    st.subheader("Variant Type Distribution")
    c1, c2 = st.columns(2)

    vtype_counts = variants["variant_type"].value_counts().reset_index()
    vtype_counts.columns = ["Variant Type", "Count"]
    fig_vtype = px.bar(
        vtype_counts, x="Variant Type", y="Count",
        color="Variant Type",
        title="Variants by VEP Consequence Type",
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    c1.plotly_chart(fig_vtype, use_container_width=True)

    clinvar_counts = variants["clinvar_class"].value_counts().reset_index()
    clinvar_counts.columns = ["ClinVar Class", "Count"]
    fig_clinvar = px.pie(
        clinvar_counts, names="ClinVar Class", values="Count",
        title="ClinVar Pathogenicity Classification",
        color_discrete_sequence=px.colors.qualitative.Pastel
    )
    c2.plotly_chart(fig_clinvar, use_container_width=True)

    st.subheader("CADD Score Distribution by Variant Type")
    fig_cadd_dist = px.violin(
        variants, x="variant_type", y="cadd_score",
        box=True, points="outliers",
        title="CADD Phred Score Distribution per VEP Consequence",
        labels={"cadd_score": "CADD Phred Score", "variant_type": "Variant Type"},
        color="variant_type",
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    st.plotly_chart(fig_cadd_dist, use_container_width=True)

# ─── TAB 2: Candidate Gene Ranking ──────────────────────────────────────────
with tab2:
    st.subheader("Candidate Gene Prioritisation")
    st.info("Genes ranked by composite score: CADD-weighted pathogenic variant burden × rare variant frequency")

    # Aggregate per gene: count likely pathogenic rare variants, mean CADD
    gene_stats = variants[variants["is_lymphoedema_gene"]].groupby("gene").agg(
        total_variants=("variant_id", "count"),
        rare_variants=("gnomad_af", lambda x: (x < 0.01).sum()),
        likely_path_count=("clinvar_class", lambda x: (x == "Likely Pathogenic").sum()),
        mean_cadd=("cadd_score", "mean"),
        max_cadd=("cadd_score", "max"),
    ).reset_index()

    # Composite score: 40% rare variants ratio + 40% likely path + 20% max CADD (normalised)
    gene_stats["rare_ratio"] = gene_stats["rare_variants"] / gene_stats["total_variants"].clip(lower=1)
    gene_stats["path_score"] = gene_stats["likely_path_count"] / gene_stats["total_variants"].clip(lower=1)
    max_cadd_norm = gene_stats["max_cadd"].max()
    gene_stats["candidate_score"] = (
        0.40 * gene_stats["rare_ratio"] +
        0.40 * gene_stats["path_score"] +
        0.20 * (gene_stats["max_cadd"] / max_cadd_norm)
    ).round(3)

    gene_stats = gene_stats.sort_values("candidate_score", ascending=False)

    # Merge pathway annotation
    gene_stats = gene_stats.merge(
        genes[["gene", "pathway", "omim_id"]],
        on="gene", how="left"
    )

    fig_rank = px.bar(
        gene_stats.head(12), x="candidate_score", y="gene",
        orientation="h",
        color="candidate_score",
        color_continuous_scale="Reds",
        title="Top Candidate Genes — Composite Pathogenicity Score",
        labels={"candidate_score": "Score", "gene": "Gene"},
        hover_data=["pathway", "omim_id", "likely_path_count", "rare_variants"]
    )
    fig_rank.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_rank, use_container_width=True)

    st.dataframe(
        gene_stats[["gene", "candidate_score", "rare_variants", "likely_path_count",
                    "mean_cadd", "pathway", "omim_id"]].head(12),
        use_container_width=True
    )

# ─── TAB 3: CADD & gnomAD Filtering ─────────────────────────────────────────
with tab3:
    st.subheader("Pathogenicity Filtering: CADD × gnomAD")
    st.info(
        "Standard disease gene discovery pipeline: filter by CADD phred ≥ 20 AND gnomAD MAF < 1% "
        "to enrich for rare, likely deleterious variants."
    )

    cadd_thresh = st.slider("CADD Phred threshold", 5, 35, 20)
    af_thresh = st.slider("gnomAD MAF threshold", 0.001, 0.05, 0.01, step=0.001, format="%.3f")

    filtered = variants[
        (variants["cadd_score"] >= cadd_thresh) &
        (variants["gnomad_af"] <= af_thresh)
    ]
    lymph_filtered = filtered[filtered["is_lymphoedema_gene"]]

    c1, c2 = st.columns(2)
    c1.metric("Variants passing filter", f"{len(filtered):,}")
    c2.metric("In lymphoedema genes", f"{len(lymph_filtered):,}")

    fig_scatter = px.scatter(
        variants.sample(min(400, len(variants)), random_state=42),
        x="gnomad_af", y="cadd_score",
        color="is_lymphoedema_gene",
        symbol="clinvar_class",
        title="CADD Score vs gnomAD Allele Frequency — Variant Landscape",
        labels={
            "gnomad_af": "gnomAD Allele Frequency",
            "cadd_score": "CADD Phred Score",
            "is_lymphoedema_gene": "Lymphoedema Gene"
        },
        hover_data=["gene", "variant_type", "chromosome"],
        opacity=0.7,
        color_discrete_map={True: "#d62728", False: "#aec7e8"}
    )
    fig_scatter.add_hline(y=cadd_thresh, line_dash="dash", line_color="orange",
                          annotation_text=f"CADD ≥ {cadd_thresh}")
    fig_scatter.add_vline(x=af_thresh, line_dash="dash", line_color="green",
                          annotation_text=f"MAF ≤ {af_thresh}")
    st.plotly_chart(fig_scatter, use_container_width=True)

# ─── TAB 4: Patient Cohort ───────────────────────────────────────────────────
with tab4:
    st.subheader("Patient Cohort Overview — n=120")
    c1, c2 = st.columns(2)

    fig_eth = px.pie(
        patients, names="ethnicity",
        title="Cohort Ethnicity Distribution",
        color_discrete_sequence=px.colors.qualitative.Pastel1
    )
    c1.plotly_chart(fig_eth, use_container_width=True)

    fig_pheno = px.bar(
        patients["phenotype_label"].value_counts().reset_index(),
        x="count", y="phenotype_label", orientation="h",
        title="Phenotype Distribution (ICD-10 / OMIM)",
        labels={"count": "Patients", "phenotype_label": "Phenotype"},
        color_discrete_sequence=["#4C72B0"]
    )
    c2.plotly_chart(fig_pheno, use_container_width=True)

    fig_age = px.histogram(
        patients, x="age", color="sex",
        title="Age Distribution by Sex",
        barmode="overlay", opacity=0.75,
        color_discrete_sequence=["#E377C2", "#1F77B4"]
    )
    st.plotly_chart(fig_age, use_container_width=True)

# ─── TAB 5: Phenotype-Genotype Map ──────────────────────────────────────────
with tab5:
    st.subheader("Phenotype-Genotype Correlation Analysis")
    st.info("Maps rare pathogenic variants in candidate genes to patient phenotypes — core ARPA-H LIGHT analysis.")

    # Join variants with patients
    merged = variants.merge(patients[["patient_id", "phenotype_label", "disease_severity"]], on="patient_id")
    rare_path = merged[
        (merged["gnomad_af"] < 0.01) &
        (merged["clinvar_class"] == "Likely Pathogenic") &
        (merged["is_lymphoedema_gene"])
    ]

    # Heatmap: gene × phenotype count
    heat_data = rare_path.groupby(["gene", "phenotype_label"]).size().reset_index(name="count")
    pivot = heat_data.pivot(index="gene", columns="phenotype_label", values="count").fillna(0)
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).head(12).index]

    fig_heat = px.imshow(
        pivot,
        title="Likely Pathogenic Variant Burden: Gene × Phenotype Heatmap",
        labels={"x": "Phenotype", "y": "Gene", "color": "Variant Count"},
        color_continuous_scale="YlOrRd",
        aspect="auto"
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    # Severity association
    severity_gene = rare_path.groupby("gene")["disease_severity"].mean().reset_index()
    severity_gene.columns = ["gene", "mean_severity"]
    severity_gene = severity_gene.sort_values("mean_severity", ascending=False)

    fig_sev = px.bar(
        severity_gene.head(10), x="gene", y="mean_severity",
        title="Mean Disease Severity Score by Candidate Gene (1=mild, 3=severe)",
        labels={"mean_severity": "Mean Severity", "gene": "Gene"},
        color="mean_severity", color_continuous_scale="Oranges"
    )
    st.plotly_chart(fig_sev, use_container_width=True)

# ─── Footer ──────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "POC: Primary Lymphoedema Gene Discovery | "
    "Data: Synthetic (not real patient data) | "
    "Author: Pallavi Dasaraju | "
    "GitHub: github.com/pallavidasaraju/lymphoedema-genomics-poc"
)
