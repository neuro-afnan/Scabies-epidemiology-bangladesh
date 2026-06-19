"""
=============================================================
Scabies Epidemiology Analysis
Sher-E-Bangla Medical College, Barishal, Bangladesh
=============================================================
Author  : HM Afnan
Date    : 2026
Purpose : Predictors of secondary bacterial infection
          in pediatric scabies patients
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import Table2x2
import warnings
warnings.filterwarnings('ignore')

# ── Style ──────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.titleweight': 'bold',
    'figure.facecolor': 'white',
})

C_BLUE = '#2E86AB'
C_ORANGE = '#E84855'
C_GRAY = '#F5F5F5'

# =============================================================
# 1. LOAD & CLEAN
# =============================================================

df = pd.read_csv('Scabies Data Collection  - Form responses 1.csv')

df.columns = [
    'timestamp', 'age', 'living_area', 'sex', 'water_source',
    'separate_towel', 'family_scabies', 'pets', 'room_crowding',
    'bathing_freq', 'soap_use', 'vitamin_c', 'sunlight',
    'itch_time', 'treatment', 'secondary_infection', 'antibiotic_use'
]

df.drop(columns=['timestamp', 'age', 'itch_time', 'treatment'], inplace=True)

# Binary encoding
for col in ['separate_towel', 'family_scabies', 'pets',
            'vitamin_c', 'sunlight', 'secondary_infection', 'antibiotic_use']:
    df[col] = df[col].map({'Yes': 1, 'No': 0})

df['sex_male'] = (df['sex'] == 'Male').astype(int)
df['urban'] = (df['living_area'] == 'City/ Town').astype(int)
df['pond_water'] = (df['water_source'] == 'Pond/ River').astype(int)
df['low_bathing'] = (df['bathing_freq'] == '≤ 2').astype(int)
df['no_soap'] = (df['soap_use'] == 'Sometimes').astype(int)
df['overcrowded'] = (df['room_crowding'] == '> 2').astype(int)

VARS = {
    'sex_male': 'Male sex',
    'urban': 'Urban residence',
    'family_scabies': 'Family member with scabies',
    'overcrowded': 'Overcrowded room (>2 persons)',
    'pond_water': 'Pond/River water source',
    'separate_towel': 'Uses separate towel',
    'low_bathing': 'Low bathing frequency (≤2/week)',
    'no_soap': 'Inconsistent soap use',
    'vitamin_c': 'Regular Vitamin C intake',
    'sunlight': 'Daily sunlight exposure',
    'antibiotic_use': 'Recent antibiotic use (6 months)',
    'pets': 'Pets at home',
}

print("Data loaded successfully!")
print(f"Total patients     : {len(df)}")
print(f"Secondary infection: {int(df['secondary_infection'].sum())} "
      f"({df['secondary_infection'].mean()*100:.1f}%)")

# =============================================================
# 2. UNIVARIATE ANALYSIS
# =============================================================


def univariate(col):
    ct = pd.crosstab(df[col], df['secondary_infection'])
    if ct.shape != (2, 2):
        return np.nan, np.nan, np.nan, np.nan
    a = ct.iloc[1, 1]
    b = ct.iloc[1, 0]
    c = ct.iloc[0, 1]
    d = ct.iloc[0, 0]
    tbl = Table2x2(np.array([[a, b], [c, d]]))
    p = tbl.test_nominal_association().pvalue
    OR = (a * d) / (b * c) if b * c != 0 else np.nan
    ci = tbl.oddsratio_confint()
    return OR, ci[0], ci[1], p


uni_rows = []
for col, label in VARS.items():
    OR, lo, hi, p = univariate(col)
    uni_rows.append({
        'Variable': label,
        'OR': f"{OR:.2f}" if not np.isnan(OR) else '—',
        '95% CI': f"{lo:.2f} – {hi:.2f}" if not np.isnan(lo) else '—',
        'P-value': f"{p:.3f}",
        'Sig': '✓' if p < 0.05 else '—'
    })

uni_df = pd.DataFrame(uni_rows)
print("\nUnivariate Analysis done!")

# =============================================================
# 3. MULTIVARIABLE LOGISTIC REGRESSION
# =============================================================

cols = list(VARS.keys())
X = df[cols].dropna()
y = df.loc[X.index, 'secondary_infection']
model = sm.Logit(y, sm.add_constant(X)).fit(disp=0)

lr_rows = []
for v in cols:
    aOR = np.exp(model.params[v])
    ci = model.conf_int().loc[v]
    pval = model.pvalues[v]
    lr_rows.append({
        'Variable': VARS[v],
        'aOR': f"{aOR:.2f}",
        '95% CI': f"{np.exp(ci[0]):.2f} – {np.exp(ci[1]):.2f}",
        'P-value': f"{pval:.3f}",
        'Sig': '✓' if pval < 0.05 else '—'
    })

lr_df = pd.DataFrame(lr_rows)
print("Logistic Regression done!")

# =============================================================
# 4. PDF REPORT
# =============================================================


def draw_table(ax, data_df, title):
    ax.axis('off')
    ax.set_title(title, fontsize=11, fontweight='bold', pad=10, loc='left')
    cols_list = list(data_df.columns)
    rows = data_df.values.tolist()
    n_cols = len(cols_list)

    tbl = ax.table(
        cellText=rows,
        colLabels=cols_list,
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)

    for j in range(n_cols):
        cell = tbl[0, j]
        cell.set_facecolor(C_BLUE)
        cell.set_text_props(color='white', fontweight='bold')

    for i, row in enumerate(rows):
        sig = row[-1] == '✓'
        for j in range(n_cols):
            cell = tbl[i+1, j]
            if sig:
                cell.set_facecolor('#FFF3CD')
            elif i % 2 == 0:
                cell.set_facecolor(C_GRAY)
            else:
                cell.set_facecolor('white')


with PdfPages('Scabies_Final_Report.pdf') as pdf:

    # ── PAGE 1: Title + Descriptive Table ──────────────
    fig, axes = plt.subplots(2, 1, figsize=(11, 8.5),
                             gridspec_kw={'height_ratios': [1, 4]})
    fig.subplots_adjust(hspace=0.4)

    axes[0].axis('off')
    axes[0].text(0.5, 0.75,
                 'Predictors of Secondary Bacterial Infection\nin Pediatric Scabies',
                 ha='center', va='center', fontsize=16, fontweight='bold',
                 transform=axes[0].transAxes)
    axes[0].text(0.5, 0.35,
                 'Sher-E-Bangla Medical College, Barishal, Bangladesh  |  2026\n'
                 f'Total Patients: {len(df)}  |  '
                 f'Secondary Infection: {int(df["secondary_infection"].sum())} '
                 f'({df["secondary_infection"].mean()*100:.1f}%)',
                 ha='center', va='center', fontsize=10, color='#444444',
                 transform=axes[0].transAxes)

    desc_rows = []
    for col, label in VARS.items():
        n = int(df[col].sum())
        p = df[col].mean() * 100
        desc_rows.append([label, str(n), f"{p:.1f}%"])
    desc_df = pd.DataFrame(desc_rows, columns=['Variable', 'n', '%'])
    draw_table(axes[1], desc_df, 'Table 1 — Patient Characteristics')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close()

    # ── PAGE 2: Univariate Table ────────────────────────
    fig, ax = plt.subplots(figsize=(11, 8.5))
    fig.subplots_adjust(top=0.92)
    draw_table(ax, uni_df,
               'Table 2 — Univariate Analysis: Predictors of Secondary Infection')
    fig.text(0.5, 0.02,
             'OR = Odds Ratio  |  CI = Confidence Interval  |  ✓ = p < 0.05',
             ha='center', fontsize=9, color='gray')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close()

    # ── PAGE 3: Logistic Regression Table ──────────────
    fig, ax = plt.subplots(figsize=(11, 8.5))
    fig.subplots_adjust(top=0.92)
    draw_table(ax, lr_df,
               'Table 3 — Multivariable Logistic Regression\n'
               f'Pseudo R²={model.prsquared:.3f}  |  '
               f'AIC={model.aic:.1f}  |  N={int(model.nobs)}')
    fig.text(0.5, 0.02,
             'aOR = Adjusted Odds Ratio  |  ✓ = p < 0.05',
             ha='center', fontsize=9, color='gray')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close()

    # ── PAGE 4: Bar Charts ──────────────────────────────
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle(
        'Figure 1 — Key Variable Distributions by Secondary Infection Status',
        fontsize=12, fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.4)

    plot_vars = [
        ('low_bathing',    'Low Bathing Frequency', gs[0, 0]),
        ('vitamin_c',      'Vitamin C Intake',      gs[0, 1]),
        ('sunlight',       'Sunlight Exposure',     gs[0, 2]),
        ('antibiotic_use', 'Antibiotic Use',        gs[1, 0]),
        ('overcrowded',    'Overcrowded Room',      gs[1, 1]),
        ('pets',           'Pets at Home',          gs[1, 2]),
    ]

    for col, title, pos in plot_vars:
        ax = fig.add_subplot(pos)
        grp = df.groupby('secondary_infection')[col].value_counts(
            normalize=True).unstack(fill_value=0)
        grp.index = ['No Sec.Inf', 'Sec.Inf']
        grp.columns = ['Absent', 'Present']
        grp.plot(kind='bar', ax=ax,
                 color=[C_BLUE, C_ORANGE],
                 edgecolor='white', width=0.6)
        ax.set_title(title)
        ax.set_ylabel('Proportion')
        ax.tick_params(axis='x', rotation=0)
        ax.set_ylim(0, 1.15)
        ax.legend(fontsize=7)

    pdf.savefig(fig, bbox_inches='tight')
    plt.close()

    # ── PAGE 5: Forest Plot ─────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 8.5))
    fig.suptitle(
        'Figure 2 — Forest Plot: Adjusted Odds Ratios (Logistic Regression)',
        fontsize=12, fontweight='bold')

    ORs = [np.exp(model.params[v]) for v in cols]
    CIlo = [np.exp(model.conf_int().loc[v, 0]) for v in cols]
    CIhi = [np.exp(model.conf_int().loc[v, 1]) for v in cols]
    ylabels = [VARS[v] for v in cols]
    ypos = list(range(len(cols)))
    colors = [C_ORANGE if model.pvalues[v] < 0.05 else C_BLUE for v in cols]

    ax.errorbar(ORs, ypos,
                xerr=[np.array(ORs) - np.array(CIlo),
                      np.array(CIhi) - np.array(ORs)],
                fmt='o', color=C_BLUE, ecolor='#999999',
                capsize=4, markersize=7, linewidth=1.5)

    for i, (OR, color) in enumerate(zip(ORs, colors)):
        ax.scatter(OR, i, color=color, s=60, zorder=5)

    ax.axvline(1, color='red', linestyle='--',
               lw=1.5, label='OR = 1 (no effect)')
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylabels, fontsize=9)
    ax.set_xlabel('Adjusted OR (95% CI)', fontsize=10)
    ax.grid(axis='x', linestyle=':', alpha=0.5)
    ax.legend(fontsize=9)
    ax.set_facecolor(C_GRAY)

    fig.text(0.5, 0.02,
             'Orange = p<0.05  |  Blue = not significant  |  Red line = OR of 1',
             ha='center', fontsize=9, color='gray')

    pdf.savefig(fig, bbox_inches='tight')
    plt.close()

print("PDF Report saved: Scabies_Report.pdf")
print("ALL DONE!")
