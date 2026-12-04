import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

# ============================================================
# GLOBAL FONT SETTINGS (Individual X and Y Tick Control)
# ============================================================
FONT = {
    "base": 14.5,
    "figure_title": 18.5,
    "panel_title": 22.5,
    "axis_label": 17.5,
    "xtick_label": 15.5,  # Adjust compound names (x-axis tick size) here
    "ytick_label": 12.5,  # Adjust numbers (y-axis tick size) here
    "legend": 13.5,
    "significance": 12.5,
    "ns_label": 12.5,
    "panel_label": 20.5,
}

plt.rcParams.update({
    "font.size": FONT["base"],
    "axes.titlesize": FONT["panel_title"],
    "axes.labelsize": FONT["axis_label"],
    "xtick.labelsize": FONT["xtick_label"],
    "ytick.labelsize": FONT["ytick_label"],
    "legend.fontsize": FONT["legend"],
    "figure.titlesize": FONT["figure_title"],
})

# ================================================================
# DATA ANALYSIS & FILE COMBINATION (WITH DIRECT EXP TAGGING)
# ================================================================

csv_filename_1 = "qPCR_AP1_Ct.csv"
csv_filename_2 = "qPCR_AP1_Ct_replicates_3_4.csv"

if not os.path.exists(csv_filename_1):
    raise FileNotFoundError(f"Could not find '{csv_filename_1}' in current directory.")
if not os.path.exists(csv_filename_2):
    raise FileNotFoundError(f"Could not find '{csv_filename_2}' in current directory.")

df1 = pd.read_csv(csv_filename_1)
df1['Exp_ID'] = 'Exp1'

df2 = pd.read_csv(csv_filename_2)
if 'Well' in df2.columns:
    df2 = df2[df2['Well'] != 'B14']
df2['Exp_ID'] = 'Exp2'

df = pd.concat([df1, df2], ignore_index=True)

# Parse numeric Cq values
df['Cq_num'] = pd.to_numeric(df['Cq'], errors='coerce')


# Parse sample name and biological replicate number (#1 through #4)
def parse_sample(s):
    if pd.isna(s) or s == "":
        return None, None
    s = str(s).strip()
    for rep in ["#1", "#2", "#3", "#4"]:
        if rep in s:
            return s.replace(rep, "").strip(), rep.replace("#", "")
    return s, None


df[['Sample_Group', 'Bio_Rep']] = df['Sample'].apply(lambda x: pd.Series(parse_sample(x)))
df_valid = df.dropna(subset=['Cq_num', 'Sample_Group']).copy()

# ================================================================
# OUTLIER EXCLUSIONS & REPLICATE ALIGNMENT
# ================================================================

# 1. Exclude Well O05 from Exp 1 (X24442, Rep 2, GAPDH, Cq ~ 26.05)
if 'Well' in df_valid.columns:
    df_valid = df_valid[df_valid['Well'] != 'O05']
elif 'well' in df_valid.columns:
    df_valid = df_valid[df_valid['well'] != 'O05']
else:
    df_valid = df_valid[
        ~(
                (df_valid['Sample_Group'] == 'X24442')
                & (df_valid['Bio_Rep'] == '2')
                & (df_valid['Target'] == 'GAPDH')
                & (np.isclose(df_valid['Cq_num'], 26.05, atol=1e-2))
        )
    ]

# 2. Omit Replicate #4 for C- and C+ controls
df_valid = df_valid[
    ~((df_valid['Sample_Group'].isin(['C-', 'C+'])) & (df_valid['Bio_Rep'] == '4'))
]

# 3. For X24444: Drop original #1 (Exp1 outlier), and rename #2 -> #1, #3 -> #2, #4 -> #3
df_valid = df_valid[
    ~((df_valid['Sample_Group'] == 'X24444') & (df_valid['Bio_Rep'] == '1'))
]


def adjust_x24444_rep(row):
    if row['Sample_Group'] == 'X24444':
        if row['Bio_Rep'] == '2':
            return '1'
        elif row['Bio_Rep'] == '3':
            return '2'
        elif row['Bio_Rep'] == '4':
            return '3'
    return row['Bio_Rep']


df_valid['Bio_Rep'] = df_valid.apply(adjust_x24444_rep, axis=1)

# 4. Omit entire Replicate #3 for all groups EXCEPT C- and C+
df_valid = df_valid[
    ~(
            (~df_valid['Sample_Group'].isin(['C-', 'C+']))
            & (df_valid['Bio_Rep'] == '3')
    )
]

# 5. Assign technical well index and apply automated 0.5 Cq median deviation filter with audit logging
df_valid['Tech_No'] = (
    df_valid.groupby(['Target', 'Sample_Group', 'Bio_Rep', 'Exp_ID'])
    .cumcount()
    .add(1)
)

removed_tech_log = []


def filter_tech_outliers_with_logging(group, threshold=0.5):
    if len(group) == 3:
        cqs = group['Cq_num'].values
        med = np.median(cqs)
        devs = np.abs(cqs - med)
        keep_mask = devs <= threshold

        for idx, keep in enumerate(keep_mask):
            if not keep:
                row = group.iloc[idx]
                removed_tech_log.append({
                    'Target': row['Target'],
                    'Sample_Group': row['Sample_Group'],
                    'Bio_Rep': row['Bio_Rep'],
                    'Exp_ID': row['Exp_ID'],
                    'Tech_No': row['Tech_No'],
                    'Cq_Val': row['Cq_num'],
                    'Median': med,
                    'Deviation': devs[idx],
                    'Reason': f"Exceeded 0.5 Cq deviation from triplicate median ({devs[idx]:.2f} > 0.5, Median: {med:.2f})"
                })
        return group[keep_mask]
    return group


df_valid = (
    df_valid.groupby(['Target', 'Sample_Group', 'Bio_Rep', 'Exp_ID'], group_keys=False)
    .apply(filter_tech_outliers_with_logging)
    .reset_index(drop=True)
)

df_removed_tech = pd.DataFrame(removed_tech_log)

# Average technical replicates strictly on Sample_Group, Bio_Rep, Exp_ID, and Target
tech_means = df_valid.groupby(['Sample_Group', 'Bio_Rep', 'Exp_ID', 'Target'])['Cq_num'].mean().reset_index()
tech_means.rename(columns={'Cq_num': 'Cq_tech'}, inplace=True)

# Pivot targets to columns
piv = tech_means.pivot(index=['Sample_Group', 'Bio_Rep', 'Exp_ID'], columns='Target', values='Cq_tech').reset_index()

ref_target = 'GAPDH'
pos_control = 'C+'
neg_control = 'C-'
roi_targets = ['COX-2', 'mPGES-1', 'COX-1']  # Target order

# Calculate dCq = Cq(Target) - Cq(GAPDH)
for target in roi_targets:
    piv[f'dCq_{target}'] = piv[target] - piv[ref_target]

# Calculate Experiment-Specific Control C+ Baselines (Per Target Gene)
exp_control_dCq_means = {}
for target in roi_targets:
    exp_control_dCq_means[target] = {
        'Exp1': piv[(piv['Sample_Group'] == pos_control) & (piv['Exp_ID'] == 'Exp1')][f'dCq_{target}'].mean(),
        'Exp2': piv[(piv['Sample_Group'] == pos_control) & (piv['Exp_ID'] == 'Exp2')][f'dCq_{target}'].mean()
    }

# Calculate ddCq & Relative Expression (2^-ddCq) with Exact Source-Based Experiment Normalization
results = []
for target in roi_targets:
    for _, row in piv.iterrows():
        sg = row['Sample_Group']
        bio_rep = row['Bio_Rep']
        exp_id = row['Exp_ID']
        dcq = row[f'dCq_{target}']

        ctrl_dcq_ref = exp_control_dCq_means[target][exp_id]

        ddcq = dcq - ctrl_dcq_ref
        rel_exp = 2 ** (-ddcq) * 100
        results.append({
            'Sample_Group': sg,
            'Bio_Rep': bio_rep,
            'Exp_ID': exp_id,
            'Target': target,
            'dCq': dcq,
            'ddCq': ddcq,
            'Rel_Exp': rel_exp
        })

df_res = pd.DataFrame(results)

# Filtering sample groups
sample_order = ['C-', 'C+', 'KIT C', 'X24475', 'X24437', 'X24444', 'X24442', 'X24435']
df_filtered = df_res[df_res['Sample_Group'].isin(sample_order)].copy()

# Compute summary means and SEMs for target genes
summary_list = []
for tgt in roi_targets:
    for sg in sample_order:
        sub = df_filtered[(df_filtered['Target'] == tgt) & (df_filtered['Sample_Group'] == sg)]
        vals = sub['Rel_Exp'].dropna().values
        mean_val = vals.mean() if len(vals) > 0 else np.nan
        sem_val = stats.sem(vals, ddof=1) if len(vals) > 1 else 0.0
        summary_list.append({'Target': tgt, 'Sample_Group': sg, 'Mean': mean_val, 'SEM': sem_val})
df_summary = pd.DataFrame(summary_list)


# ================================================================
# COMPREHENSIVE DATA TABLE PRINTING
# ================================================================

def print_full_data_table(df_valid, df_filtered, df_summary, sample_order, roi_targets):
    print("\n" + "=" * 135)
    print(" " * 22 + "COMPLETE qPCR DATA TABLE (EXPERIMENT-SPECIFIC NORMALIZED $2^{-\\Delta\\Delta C_q}$)")
    print("=" * 135)

    header = f"{'Sample':<10} | {'Target':<8} | {'Bio Rep':<7} | {'Exp ID':<6} | {'Technical Cq Values':<25} | {'Mean Cq':<8} | {'dCq (vs GAPDH)':<14} | {'Rel. Exp (2^-ddCq)':<18}"
    print(header)
    print("-" * 135)

    for sg in sample_order:
        gapdh_reps = sorted(
            df_valid[(df_valid['Sample_Group'] == sg) & (df_valid['Target'] == 'GAPDH')]['Bio_Rep'].dropna().unique(),
            key=str)
        gapdh_mean_list = []

        for b_rep in gapdh_reps:
            sub_gap = df_valid[
                (df_valid['Sample_Group'] == sg) &
                (df_valid['Bio_Rep'] == str(b_rep)) &
                (df_valid['Target'] == 'GAPDH')
                ]
            exp_id = sub_gap['Exp_ID'].iloc[0] if not sub_gap.empty else "N/A"
            tech_cqs = sub_gap['Cq_num'].dropna().values

            tech_str = ", ".join([f"{cq:.2f}" for cq in tech_cqs]) if len(tech_cqs) > 0 else "N/A"
            mean_tech_cq = tech_cqs.mean() if len(tech_cqs) > 0 else np.nan
            if not np.isnan(mean_tech_cq):
                gapdh_mean_list.append(mean_tech_cq)

            print(
                f"{sg:<10} | {'GAPDH':<8} | #{b_rep:<6} | {exp_id:<6} | {tech_str:<25} | {mean_tech_cq:<8.2f} | {'Ref (0.000)':<14} | {'N/A':<18}")

        if len(gapdh_mean_list) > 0:
            g_mean = np.mean(gapdh_mean_list)
            g_sem = stats.sem(gapdh_mean_list, ddof=1) if len(gapdh_mean_list) > 1 else 0.0
            print(
                f"  >>> OVERALL [{sg:<7}GAPDH ]: Mean Cq = {g_mean:.2f} ± {g_sem:.2f} (SEM, n={len(gapdh_mean_list)})")
        print("-" * 135)

    for sg in sample_order:
        for tgt in roi_targets:
            sub_res = df_filtered[(df_filtered['Sample_Group'] == sg) & (df_filtered['Target'] == tgt)].sort_values(
                'Bio_Rep')

            for _, r_row in sub_res.iterrows():
                b_rep = r_row['Bio_Rep']
                exp_id = r_row['Exp_ID']
                dcq = r_row['dCq']
                rel_exp = r_row['Rel_Exp']

                tech_cqs = df_valid[
                    (df_valid['Sample_Group'] == sg) &
                    (df_valid['Bio_Rep'] == str(b_rep)) &
                    (df_valid['Target'] == tgt)
                    ]['Cq_num'].dropna().values

                tech_str = ", ".join([f"{cq:.2f}" for cq in tech_cqs]) if len(tech_cqs) > 0 else "N/A"
                mean_tech_cq = tech_cqs.mean() if len(tech_cqs) > 0 else np.nan

                print(
                    f"{sg:<10} | {tgt:<8} | #{b_rep:<6} | {exp_id:<6} | {tech_str:<25} | {mean_tech_cq:<8.2f} | {dcq:<14.3f} | {rel_exp:<18.4f}")

            sum_row = df_summary[(df_summary['Sample_Group'] == sg) & (df_summary['Target'] == tgt)]
            if not sum_row.empty:
                m_val = sum_row['Mean'].values[0]
                s_val = sum_row['SEM'].values[0]
                n_reps = len(sub_res)
                print(f"  >>> OVERALL [{sg:<7} {tgt:<7}]: Mean Rel. Exp = {m_val:.4f} ± {s_val:.4f} (SEM, n={n_reps})")
            print("-" * 125)


print_full_data_table(df_valid, df_filtered, df_summary, sample_order, roi_targets)

# ================================================================
# INDEPENDENT PAIRWISE T-TEST: C- vs C+ (IL-1β Induction Validation)
# ================================================================
print("\n" + "=" * 75)
print("       PAIRWISE STUDENT'S T-TEST SUMMARY (C- vs C+ Induction)")
print("=" * 75)

for tgt in roi_targets:
    tgt_df = df_filtered[df_filtered['Target'] == tgt]
    c_minus_vals = tgt_df[tgt_df['Sample_Group'] == neg_control]['Rel_Exp'].dropna().values
    c_plus_vals = tgt_df[tgt_df['Sample_Group'] == pos_control]['Rel_Exp'].dropna().values

    if len(c_minus_vals) > 1 and len(c_plus_vals) > 1:
        t_stat, p_val = stats.ttest_ind(c_minus_vals, c_plus_vals)
        mean_c_minus = c_minus_vals.mean()
        mean_c_plus = c_plus_vals.mean()
        sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
        print(f"Target Gene: {tgt}")
        print(f"  C- Mean: {mean_c_minus:.4f} | C+ Mean: {mean_c_plus:.4f}")
        print(f"  Student's t-test (C- vs C+): t = {t_stat:.4f}, p = {p_val:.4f} ({sig})")

print("=" * 75 + "\n")

# Statistical Analysis: One-way ANOVA & Dunnett's test vs C+
p_values = {}
print("=" * 75)
print("             STATISTICAL ANALYSIS SUMMARY (ANOVA & Dunnett's)")
print("=" * 75)

for tgt in roi_targets:
    p_values[tgt] = {}
    tgt_df = df_filtered[df_filtered['Target'] == tgt]

    groups = [g for g in sample_order]
    samples_dict = {g: tgt_df[tgt_df['Sample_Group'] == g]['Rel_Exp'].dropna().values for g in groups if
                    len(tgt_df[tgt_df['Sample_Group'] == g]['Rel_Exp'].dropna().values) > 0}

    valid_groups_for_anova = [vals for vals in samples_dict.values() if len(vals) >= 1]
    if len(valid_groups_for_anova) >= 2:
        f_stat, anova_p = stats.f_oneway(*valid_groups_for_anova)
    else:
        f_stat, anova_p = np.nan, np.nan

    print(f"\nTarget Gene: {tgt}")
    print(f"  One-Way ANOVA: F = {f_stat:.4f}, p = {anova_p:.4f}")

    ctrl_vals = samples_dict.get(pos_control, np.array([]))
    other_groups = [g for g in sample_order if g != pos_control and g in samples_dict]
    group_vals = [samples_dict[g] for g in other_groups]

    if len(ctrl_vals) >= 1 and len(group_vals) > 0:
        dunnett_res = stats.dunnett(*group_vals, control=ctrl_vals)
        for grp, p_val in zip(other_groups, dunnett_res.pvalue):
            p_values[tgt][grp] = p_val
            mean_val = tgt_df[tgt_df['Sample_Group'] == grp]['Rel_Exp'].mean()
            sig = "***" if p_val < 0.001 else ("**" if p_val < 0.01 else ("*" if p_val < 0.05 else "ns"))
            print(f"  {grp} vs {pos_control:<10} | Mean Rel. Exp: {mean_val:.4f} | p-value: {p_val:.4f} ({sig})")

print("=" * 75 + "\n")

# ================================================================
# AUDIT LOG: REMOVED TECHNICAL REPLICATES
# ================================================================
print("=" * 85)
print("           TECHNICAL REPLICATE OUTLIER AUDIT LOG (0.5 Cq Rule)")
print("=" * 85)
if not df_removed_tech.empty:
    print(f"Total technical replicates removed: {len(df_removed_tech)}\n")
    print(df_removed_tech[['Target', 'Sample_Group', 'Bio_Rep', 'Exp_ID', 'Tech_No', 'Cq_Val', 'Reason']].to_string(
        index=False))
else:
    print("No technical replicates were removed based on the 0.5 Cq deviation threshold.")
print("=" * 85 + "\n")

# ================================================================
# PLOTTING
# ================================================================

blot_image_path = "x_axis_table.png"  # Image containing Panel B (table + gel bands)
has_img = blot_image_path is not None

ratios = [3.2]
if has_img:
    ratios.append(0.4)
    ratios.append(0.65)

fig = plt.figure(figsize=(7, 7.4))

gs = fig.add_gridspec(
    len(ratios),
    1,
    height_ratios=ratios,
    hspace=0.05,
    left=0.19,
    right=0.98,
    top=0.93,
    bottom=0.02
)

x_min = -0.5
x_max = len(sample_order) - 0.5
x_pos = np.arange(len(sample_order))

ax = fig.add_subplot(gs[0, 0])

sns.set_style("white")

width = 0.22
separation = 0.27

x_t1 = x_pos - separation  # COX-2
x_t2 = x_pos  # mPGES-1
x_t3 = x_pos + separation  # COX-1

compound_colors = {
    'KIT C': '#E0E0E0',
    'X24475': '#C0C0C0',
    'X24437': '#A0A0A0',
    'X24444': '#808080',
    'X24442': '#606060',
    'X24435': '#404040'
}

bar_colors = [
    'white' if n == neg_control else 'black' if n == pos_control else compound_colors[n]
    for n in sample_order
]

target_config = {
    'COX-2': {'x_coords': x_t1, 'hatch': ''},
    'mPGES-1': {'x_coords': x_t2, 'hatch': '///'},
    'COX-1': {'x_coords': x_t3, 'hatch': '...'}
}

# Plot Bars
for i, sg in enumerate(sample_order):
    for tgt in roi_targets:
        cfg = target_config[tgt]
        xc = cfg['x_coords'][i]
        hatch_val = cfg['hatch']

        m_vals = df_summary[(df_summary['Target'] == tgt) & (df_summary['Sample_Group'] == sg)]['Mean'].values
        s_vals = df_summary[(df_summary['Target'] == tgt) & (df_summary['Sample_Group'] == sg)]['SEM'].values

        if len(m_vals) > 0 and not np.isnan(m_vals[0]):
            m = m_vals[0]
            s = s_vals[0]

            bar = ax.bar(xc, m, width, yerr=s, color=bar_colors[i], edgecolor='black', linewidth=1.5, capsize=3,
                         hatch=hatch_val)

            if sg == pos_control and hatch_val != '':
                ax.bar(xc, m, width, color='none', edgecolor='white', linewidth=0, hatch=hatch_val,
                       zorder=bar[0].get_zorder() + 1)

# Plot Individual Replicate Points with White Borders (Dynamic offsets for n=3 vs n=2)
for i, sg in enumerate(sample_order):
    sub_group = df_filtered[df_filtered['Sample_Group'] == sg]
    reps_in_group = sorted(sub_group['Bio_Rep'].unique(), key=str)
    n_reps = len(reps_in_group)

    if n_reps == 3:
        rep_offsets = [-0.06, 0.0, 0.06]
    elif n_reps == 2:
        rep_offsets = [-0.04, 0.04]
    else:
        rep_offsets = [0.0] * n_reps

    for tgt in roi_targets:
        cfg = target_config[tgt]
        xc = cfg['x_coords'][i]

        for r_idx, rep_name in enumerate(reps_in_group):
            sub_pt = sub_group[(sub_group['Target'] == tgt) & (sub_group['Bio_Rep'] == rep_name)]
            if not sub_pt.empty:
                v = sub_pt['Rel_Exp'].values[0]
                ax.scatter(xc + rep_offsets[r_idx], v, facecolor='black', s=26, zorder=3, alpha=0.8,
                           edgecolors='white', linewidth=0.7)

# Custom Legend Patches
t1_patch = mpatches.Patch(facecolor='#E0E0E0', edgecolor='black', linewidth=1.5)
t2_patch = mpatches.Patch(facecolor='#E0E0E0', edgecolor='black', linewidth=1.5, hatch='///')
t3_patch = mpatches.Patch(facecolor='#E0E0E0', edgecolor='black', linewidth=1.5, hatch='...')

ax.legend(
    [t1_patch, t2_patch, t3_patch],
    roi_targets,
    frameon=False,
    loc='upper left',
    handlelength=1.2,
    handleheight=1.2
)

# Significance Markers & Brackets
max_data_top = 0
for i, sg in enumerate(sample_order):
    if sg == pos_control:
        continue
    group_max = 0
    for tgt in roi_targets:
        sub_m = df_summary[(df_summary['Target'] == tgt) & (df_summary['Sample_Group'] == sg)]['Mean'].values
        sub_s = df_summary[(df_summary['Target'] == tgt) & (df_summary['Sample_Group'] == sg)]['SEM'].values
        if len(sub_m) > 0 and not np.isnan(sub_m[0]):
            group_max = max(group_max, sub_m[0] + sub_s[0])
    max_data_top = max(max_data_top, group_max)

dynamic_top_limit = max(max_data_top * 1.08, 400)

for i, sg in enumerate(sample_order):
    if sg == pos_control:
        continue

    group_p_vals = [p_values[tgt].get(sg, 1.0) for tgt in roi_targets if sg in p_values[tgt]]
    all_ns = len(group_p_vals) > 0 and all(p >= 0.05 for p in group_p_vals)

    if all_ns:
        group_max = 0
        for tgt in roi_targets:
            sub_m = df_summary[(df_summary['Target'] == tgt) & (df_summary['Sample_Group'] == sg)]['Mean'].values
            sub_s = df_summary[(df_summary['Target'] == tgt) & (df_summary['Sample_Group'] == sg)]['SEM'].values
            if len(sub_m) > 0 and not np.isnan(sub_m[0]):
                group_max = max(group_max, sub_m[0] + sub_s[0])

        b_left = x_t1[i] - (width / 2)
        b_right = x_t3[i] + (width / 2)
        b_y = group_max + 10
        b_drop = 5

        ax.plot([b_left, b_right], [b_y, b_y], color='black', lw=1.2)
        ax.plot([b_left, b_left], [b_y, b_y - b_drop], color='black', lw=1.2)
        ax.plot([b_right, b_right], [b_y, b_y - b_drop], color='black', lw=1.2)
        ax.text((b_left + b_right) / 2, b_y + 0.01, 'ns', ha='center', va='bottom', fontsize=FONT["ns_label"],
                fontweight='bold')
    else:
        for tgt in roi_targets:
            cfg = target_config[tgt]
            xc = cfg['x_coords'][i]
            p = p_values[tgt].get(sg, None)
            if p is not None:
                sub_m = df_summary[(df_summary['Target'] == tgt) & (df_summary['Sample_Group'] == sg)]['Mean'].values
                sub_s = df_summary[(df_summary['Target'] == tgt) & (df_summary['Sample_Group'] == sg)]['SEM'].values
                if len(sub_m) > 0 and not np.isnan(sub_m[0]):
                    y_pos = sub_m[0] + sub_s[0] + 5

                    if p < 0.05:
                        sig_text = '***' if p < 0.001 else ('**' if p < 0.01 else '*')
                    else:
                        sig_text = 'ns'

                    ax.text(xc, y_pos, sig_text, ha='center', va='bottom', fontsize=FONT["significance"],
                            fontweight='bold')

# Axis Labels and Formatting
ax.set_ylabel(f'Relative normalized expression \n Target / GAPDH (% of C+)', fontweight='bold')
ax.set_title('COX-2, mPGES-1 & COX-1 qPCR', fontweight='bold', pad=15)
ax.set_xlim(x_min, x_max)
ax.set_xticks(x_pos)
ax.set_xticklabels(sample_order, rotation=45, ha='center', fontsize=FONT["xtick_label"])
ax.set_ylim(0, dynamic_top_limit)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1.5)
ax.spines['bottom'].set_linewidth(1.5)

ax.axhline(y=100, color='gray', linestyle='--', linewidth=1, alpha=0.5)

if has_img:
    ax_img = fig.add_subplot(gs[2, 0], sharex=ax)
    try:
        img = mpimg.imread(blot_image_path)
        h_orig, w_orig = img.shape[:2]
        ax_img.imshow(img, extent=[x_min - 1.75, x_max - 0.3, 0, h_orig], aspect='auto', interpolation='bilinear',
                      clip_on=False)
    except FileNotFoundError:
        ax_img.text(0.5, 0.5, 'Image file not found', ha='center', va='center', fontsize=12)
    ax_img.set_xlim(x_min, x_max)
    ax_img.axis('off')

plt.savefig('qPCR_AP1.png', dpi=600, bbox_inches='tight')
plt.show()
