import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import textwrap

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import networkx as nx

from scipy.stats import f_oneway
from statsmodels.stats.multicomp import pairwise_tukeyhsd

import statsmodels.api as sm

# 1. Setup and Data Loading
# Ensure the CSV file is in the same directory as this script
group_name = "sega"
if group_name == "sega":
    filename = 'Tantsuarvamused - Segarühmad_koopia1.csv'
    dance_years = {
    'Kihnuratas': [2017, 2022], 'Meie Lugu': [2017], 'Külmale maale': [2017], 
    'Minek': [2017], 'Kagu-Eesti tantsud': [2017, 2020, 2022, 2023],
    'Eesti muld ja Eesti süda': [2018], 'Soovide valss': [2018, 2024], 
    'Tuljak': [2018, 2019, 2021, 2023, 2024], 'Tule, tantsime': [2018], 
    'Kolhoosi tants': [2018], 'Oma õnne sepad': [2018],
    'Kuhaanuška': [2019, 2020, 2022], 'Kuulujutt': [2019, 2022], 
    'Kui merelt tulen ma': [2019, 2022], 'Õhtu jõudis kätte': [2019, 2021], 
    'Kiigelaul': [2019, 2021, 2022], 'Kumõška': [2020, 2021, 2022], 
    'Mul pole mõisa': [2021, 2022], 'Käivad Virus vihtlemas': [2021], 
    'Hällu pääle kutsminõ': [2021], 'Mehe mõõt': [2021], 'Põhjapöörd': [2021], 
    'Nina telos': [2021, 2022], 'Laupäeva õhtul lauluga': [2021],
    'Ivvo': [2022], 'Selle metsa taga': [2022], 'Vaid see on armastus': [2022, 2024], 
    'Uus labajalg': [2022], 'Kikkapuu': [2022, 2025], 'Ratas': [2022], 
    'Suvi käib väikeses toas': [2022, 2025], 'Kadrel': [2023], 'Pööripäev': [2023], 
    'Jaan-Kaera labajalg': [2023], 'Paunvere reinlender': [2024], 'Kohtumised': [2024],
    'Esimene valss': [2025], 'Ropp reinlender': [2025], 'Kosjatants': [2025], 
    'Sõpradele': [2025], 'Ingliska matlott': [2025], 'Inglistsahh': [2025], 
    'Väikses paadis': [2025]
}

df = pd.read_csv(filename)

# Define which columns are the dance ratings (skip timestamp and calculated averages)
# Based on the CSV structure, dance columns are between index 1 and 42
dance_cols = df.columns[1:43]

# Calculate 'Dances Known' for each person (ratings > 0)
df['dances_known'] = (df[dance_cols] > 0).sum(axis=1)


# ---------------------------------------------------------
# 2. General Statistical Analysis
# ---------------------------------------------------------
dance_stats_list = []
CURRENT_YEAR = 2026
era_order = ['2017-2020', '2021-2023', '2024-2026']
for col in dance_cols:
    ratings = df[col]
    known_ratings = ratings[ratings > 0] # Filter out the 0s
    
    clean_name = col.split('(')[0].strip()
    years = dance_years.get(clean_name, [np.nan])
    first_year = min(years)
    last_year = max(years)
    age = CURRENT_YEAR - first_year if not np.isnan(first_year) else np.nan
    # if first_year <= 2020:
    #     era = era_order[0]
    # elif first_year <= 2023:
    #     era = era_order[1]
    # else:
    #     era = era_order[2]

    if last_year <= 2020:
        era = era_order[0]
    elif last_year <= 2023:
        era = era_order[1]
    else:
        era = era_order[2]

    mean_val = known_ratings.mean()
    std_val = known_ratings.std()
    count_known = len(known_ratings)
    sem_val = std_val / np.sqrt(count_known) if count_known > 0 else 0
    knowledge_perc = (count_known / len(df)) * 100
    
    dance_stats_list.append({
        'Dance': col,
        'Mean Rating': mean_val,
        'Std Dev': std_val,
        'SEM': sem_val,
        'Count Known': count_known,
        'Knowledge %': knowledge_perc,
        'First Year': first_year,
        'Last Year': last_year,
        'Age': age,
        'Era': era
    })

stats_df = pd.DataFrame(dance_stats_list)

age_corr = stats_df[['Age', 'Mean Rating']].corr().iloc[0,1]

# ALL DANCES: Mean, Std Dev, and Count (Excluding 0s)
print("ALL DANCE STATISTICS (Excluding 0s):")
print(stats_df[['Dance', 'Mean Rating', 'Std Dev', 'Count Known']].sort_values(by='Mean Rating', ascending=False).to_string(index=False))

# TOP 10 DANCES BY MEAN RATING (Excluding 0s)
print("\nTOP 10 DANCES BY MEAN RATING:")
print(stats_df.sort_values(by='Mean Rating', ascending=False).head(10)[['Dance', 'Mean Rating']])

# MOST CONTROVERSIAL (Modified to include Std Dev and Count)
print("\nMOST CONTROVERSIAL DANCES (Highest Rating Variance):")
print(stats_df.sort_values(by='Std Dev', ascending=False).head(10)[['Dance', 'Std Dev', 'Count Known']].to_string(index=False))

print(f"CORRELATION: Dance 'Age' vs Mean Rating: {age_corr:.3f}")
print("\nERA PERFORMANCE ANALYSIS:")
print(stats_df.groupby('Era')[['Mean Rating', 'Count Known']].mean().sort_values(by='Mean Rating', ascending=False))

recency_corr = stats_df[['Last Year', 'Mean Rating']].corr().iloc[0,1]

print(f"CORRELATION: Last Year Learned vs Mean Rating: {recency_corr:.3f}")

# ---------------------------------------------------------
# 3. Pearson Correlation Analysis
# (Correlation between person's experience level and their rating)
# ---------------------------------------------------------
correlations = []
for col in dance_cols:
    subset = df[df[col] > 0]
    if len(subset) > 5:  # Only correlate if we have enough data points
        corr = subset[col].corr(subset['dances_known'])
        correlations.append({'Dance': col, 'Correlation': corr})

corr_df = pd.DataFrame(correlations).sort_values(by='Correlation', ascending=False)
print("\nPEARSON CORRELATION (Dances Known vs Rating):")
print("Top Positive (Veterans like more):")
print(corr_df.head(5))
print("\nTop Negative (Newcomers like more/Veterans like less):")
print(corr_df.tail(5))

# ---------------------------------------------------------
# 4. Rating Gap Analysis (Newcomers vs Veterans)
# ---------------------------------------------------------
# Split group into Newcomers/Veterans based on median knowledge
median_val = df['dances_known'].median()
df['Group'] = np.where(df['dances_known'] > median_val, 'Veteran', 'Newcomer')

target_old_dances = ['Külmale maale', 'Pööripäev', 'Kumõška', 'Selle metsa taga']
gap_analysis = []

for dance in target_old_dances:
    for group in ['Newcomer', 'Veteran']:
        ratings = df[(df['Group'] == group) & (df[dance] > 0)][dance]
        if not ratings.empty:
            gap_analysis.append({
                'Dance': dance,
                'Group': group,
                'Mean Rating': ratings.mean(),
                'Count': len(ratings)
            })

gap_df = pd.DataFrame(gap_analysis)

# ---------------------------------------------------------
# 5. Visualizations
# ---------------------------------------------------------
sns.set_theme(style="whitegrid")
########
# Graph A: Distribution of Dances Known
########
plt.figure(figsize=(10, 8))
sns.histplot(df['dances_known'], bins=10, kde=True, color='green')
#plt.title('Distribution of Number of Dances Known per Person')
plt.xticks(fontsize=20) 
plt.yticks(fontsize=20)
plt.xlabel('Tantsude arv, mille kohta tantsija andis nullist erineva hinnangu', fontsize=20)
plt.ylabel('Tantsijate arv', fontsize=20)
plt.savefig(f'{group_name}_dances_known_dist.png')
plt.close()

########
# Graph B: Dance Popularity (Knowledge vs Rating)
########
CHAR_LIMIT = 15
DOT_MIN_SIZE = 100
DOT_MAX_SIZE = 1500
OPACITY = 0.7
plt.figure(figsize=(18, 14))
sns.scatterplot(
    data=stats_df, 
    x='Knowledge %', 
    y='Mean Rating', 
    size='Count Known', 
    sizes=(DOT_MIN_SIZE, DOT_MAX_SIZE), # Applying the new sizes
    alpha=OPACITY,                      # Applying the new opacity
    color='royalblue', 
    legend=False                        # Hidden because labels explain the dots
)

plt.xticks(fontsize=20) 
plt.yticks(fontsize=20)

# Logic to prevent label overlap with tighter vertical constraints
labeled_positions = []
def is_overlapping(x, y, label_list, thresh_x=3.5, thresh_y=0.045): # Reduced thresh_y for tighter fit
    for lx, ly in label_list:
        if abs(x - lx) < thresh_x and abs(y - ly) < thresh_y:
            return True
    return False

# Sort by Mean Rating to place labels systematically
stats_df_sorted = stats_df.sort_values('Mean Rating', ascending=False)

for i in range(len(stats_df_sorted)):
    x = stats_df_sorted.iloc[i]['Knowledge %']
    y = stats_df_sorted.iloc[i]['Mean Rating']
    dance = stats_df_sorted.iloc[i]['Dance']
    
    # 4. Apply the wrap
    wrapped_dance = textwrap.fill(dance, width=CHAR_LIMIT)
    
    # Offsets for placement
    offsets = [(1.0, 0), (1.0, 0.04), (1.0, -0.04), (-1.0, 0), (1.0, 0.08)]
    
    placed = False
    for ox, oy in offsets:
        if not is_overlapping(x + ox, y + oy, labeled_positions):
            plt.text(x + ox, y + oy, wrapped_dance, fontsize=16, verticalalignment='center')
            labeled_positions.append((x + ox, y + oy))
            placed = True
            break
            
    if not placed:
        plt.text(x + 1.0, y + 0.1, wrapped_dance, fontsize=10, verticalalignment='center')
#plt.title('Dance Popularity: Tighter Label Placement', fontsize=18)
plt.xlabel('% tantsijatest, kes andsid tantsule nullist erineva hinnangu', fontsize=20)
plt.ylabel('Keskmine hinnang', fontsize=20)
plt.grid(True, linestyle='--', alpha=0.4)
plt.xlim(stats_df['Knowledge %'].min() - 5, 115) 
plt.tight_layout()
plt.savefig(f'{group_name}_popularity_map_tight_labels.png')
plt.close()

# Graph C: Rating Gap for Specific Old Dances
# plt.figure(figsize=(10, 6))
# sns.barplot(data=gap_df, x='Dance', y='Mean Rating', hue='Group')
# #plt.title('Rating Gap: Newcomers vs Veterans for Specific "Old" Dances')
# plt.ylim(0, 5.5)
# plt.savefig(f'{group_name}_rating_gap.png')

# plt.show()

# sns.set_theme(style="whitegrid")

#######
# Graph D_esmakordselt: Mean Rating by Debut Year
#######
plt.figure(figsize=(12, 6))
plt.xticks(fontsize=20) 
plt.yticks(fontsize=20)
sns.regplot(data=stats_df.dropna(subset=['First Year']), 
            x='First Year', 
            y='Mean Rating', 
            scatter_kws={'s':100, 'alpha':0.6}, 
            line_kws={'color':'red'}
        )
#plt.title('How Dance Debut Year Affects Ratings', fontsize=16)
plt.xlabel('Aasta, mil tantsu esimest korda tantsiti', fontsize=20)
plt.ylabel('Keskmine hinnang', fontsize=20)
plt.xticks(range(2017, 2027))
plt.tight_layout()
plt.savefig(f'{group_name}_rating_by_year.png')
plt.close()

#######
# Graph D_viimati: Mean Rating by Last Danced Year
#######
plt.figure(figsize=(12, 6))
plt.xticks(fontsize=20) 
plt.yticks(fontsize=20)
# Using 'Last Year' (the maximum year from the dance_years mapping)
sns.regplot(
    data=stats_df.dropna(subset=['Last Year']), 
    x='Last Year', 
    y='Mean Rating', 
    scatter_kws={'s':100, 'alpha':0.6}, 
    line_kws={'color':'red'}
)

#plt.title('How Last Danced Year Affects Ratings', fontsize=16)
plt.xlabel('Aasta, mil tantsu viimati tantsiti', fontsize=20)
plt.ylabel('Keskmine hinnang', fontsize=20)
plt.xticks(range(2017, 2027))
plt.tight_layout()
plt.savefig(f'{group_name}_rating_by_last_year.png')
#plt.show()
plt.close()

#######
# Graph E_esmakordselt: Debut Year Distribution
#######
plt.figure(figsize=(12, 6))

# Prepare data: use First Year, drop NaNs, and convert to integer for clean labels
debut_df = stats_df.dropna(subset=['First Year']).copy()
debut_df['First Year'] = debut_df['First Year'].astype(int)

# Sort by year to ensure the timeline flows correctly
debut_df = debut_df.sort_values('First Year')

sns.boxplot(
    data=debut_df,
    x='First Year', 
    y='Mean Rating', 
    palette='magma', # Using a different palette to distinguish from the "Last Year" chart
    width=0.4 
)

# Overlay individual dances to show density
sns.stripplot(
    data=debut_df,
    x='First Year', 
    y='Mean Rating', 
    color='black', 
    alpha=0.3
)


plt.xlabel('Aasta, mil tantsu esimest korda tantsiti', fontsize=20)
plt.ylabel('Keskmine hinnang', fontsize=20)
plt.xticks(fontsize=20) 
plt.yticks(fontsize=20)

plt.tight_layout()
plt.savefig(f'{group_name}_rating_distribution_by_debut_year.png')
#plt.show()
plt.close()

#######
# Graph E_viimati: Year Distribution
#######
plt.figure(figsize=(12, 6)) # Widened to fit years 2017-2025 comfortably

plot_df = stats_df.dropna(subset=['Last Year']).copy()
plot_df['Last Year'] = plot_df['Last Year'].astype(int)

sns.boxplot(
    data=plot_df,
    x='Last Year', 
    y='Mean Rating', 
    palette='viridis', # A gradient palette looks nice across a timeline
    width=0.4 
)

# Optional: Add the individual dances as dots to see the density per year
sns.stripplot(
    data=plot_df,
    x='Last Year', 
    y='Mean Rating', 
    color='black', 
    alpha=0.3
)

plt.xlabel('Aasta, mil tantsu viimati tantsiti', fontsize=20)
plt.ylabel('Keskmine hinnang', fontsize=20)
plt.xticks(fontsize=20) 
plt.yticks(fontsize=20)

plt.tight_layout()
plt.savefig(f'{group_name}_rating_distribution_by_year.png')
#plt.show()
plt.close()

#######
# GRAPH F: Horizontal Dance Rankings (Descending with Error Bars)
#######
sorted_stats = stats_df.sort_values(by='Mean Rating', ascending=False)

plt.figure(figsize=(12, 16))
sns.barplot(
    data=sorted_stats, 
    y='Dance', 
    x='Mean Rating', 
    palette='coolwarm'
)

# Manually adding the Error Bars (using SEM)
plt.errorbar(
    x=sorted_stats['Mean Rating'], 
    y=np.arange(len(sorted_stats)), 
    xerr=sorted_stats['SEM'], 
    fmt='none', 
    c='black', 
    capsize=3
)

plt.xlabel('Keskmine hinnang', fontsize=20)
plt.ylabel(None)
plt.xticks(fontsize=20) 
plt.yticks(fontsize=20)
plt.xlim(0, 5.5) 
plt.tight_layout()
plt.savefig(f'{group_name}_dance_rankings_descending.png')
#plt.show()
plt.close()

# ---------------------------------------------------------
# 6. Dance Affinity Analysis (Pairwise Correlations)
# ---------------------------------------------------------
# Compute correlation matrix for all dance columns
affinity_matrix = df[dance_cols].corr()

# Melt the matrix to find the strongest pairs
pairs = affinity_matrix.unstack().reset_index()
pairs.columns = ['Dance A', 'Dance B', 'Correlation']

# Filter out self-correlation and duplicates
pairs = pairs[pairs['Dance A'] != pairs['Dance B']]
pairs['abs_corr'] = pairs['Correlation'].abs()
top_pairs = pairs.sort_values(by='Correlation', ascending=False).drop_duplicates(subset=['abs_corr']).head(10)

print("\n--- TOP DANCE AFFINITIES (If you like A, you likely like B) ---")
print(top_pairs[['Dance A', 'Dance B', 'Correlation']].to_string(index=False))

# ---------------------------------------------------------
# 7. Advanced Grouping: K-Means Clustering
# ---------------------------------------------------------
# We group dances based on their "Personality": popularity, average score, and controversy
cluster_features = ['Mean Rating', 'Std Dev', 'Knowledge %']
# Fill any NaNs with 0 for the scaler (e.g. dances with 0 std dev)
stats_df_clean = stats_df.fillna(0)

scaler = StandardScaler()
scaled_data = scaler.fit_transform(stats_df_clean[cluster_features])

# We use 3 clusters to find "Hits", "Niches", and "Polarizers"
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
stats_df['Cluster'] = kmeans.fit_predict(scaled_data)

# Visualizing the Clusters
plt.figure(figsize=(12, 8))
sns.scatterplot(
    data=stats_df, 
    x='Knowledge %', 
    y='Mean Rating', 
    hue='Cluster', 
    size='Std Dev', 
    sizes=(50, 500), 
    palette='viridis', 
    alpha=0.7
)

# Adding labels for specific dances within the cluster plot
for i in range(len(stats_df)):
    plt.text(stats_df['Knowledge %'].iloc[i] + 1, stats_df['Mean Rating'].iloc[i], 
             stats_df['Dance'].iloc[i], fontsize=9, alpha=0.8)

plt.xlabel('Tuntus (%)', fontsize=20)
plt.ylabel('Keskmine hinnang', fontsize=20)
plt.legend(title='Klaster', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(f'{group_name}_dance_clusters_scatter.png')
plt.close()

# ---------------------------------------------------------
# 8. Visualizing Relationships: Correlation Heatmap
# ---------------------------------------------------------
plt.figure(figsize=(16, 14))
# We use the affinity_matrix computed earlier
sns.heatmap(affinity_matrix, cmap='coolwarm', center=0, annot=False, square=True)
plt.xticks(fontsize=18) 
plt.yticks(fontsize=18)
#plt.title('Tantsude vahelise seose kuumakaart', fontsize=20)
plt.tight_layout()
plt.savefig(f'{group_name}_dance_heatmap.png')

# ---------------------------------------------------------
# 9. Affinity Network Graph
# ---------------------------------------------------------
# Setting a threshold: only show connections where correlation is strong (r >= 0.6)
threshold = 0.6

G = nx.Graph()

# Add dances as nodes
for dance in stats_df['Dance']:
    G.add_node(dance)

# Add edges based on the affinity matrix
links = affinity_matrix.stack().reset_index()
links.columns = ['A', 'B', 'Weight']
strong_links = links[(links['Weight'] >= threshold) & (links['A'] != links['B'])]

for _, row in strong_links.iterrows():
    G.add_edge(row['A'], row['B'], weight=row['Weight'])

plt.figure(figsize=(15, 15))
# spring_layout makes related dances "clump" together
pos = nx.spring_layout(G, k=0.9, seed=42)

# Draw nodes
nx.draw_networkx_nodes(G, pos, node_size=1200, node_color='skyblue', alpha=0.9)

# Draw edges (thicker lines for stronger correlations)
edges = G.edges()
weights = [G[u][v]['weight'] * 3 for u, v in edges]
nx.draw_networkx_edges(G, pos, width=weights, edge_color='gray', alpha=0.4)

# Draw labels with wrapping for long names
labels = {node: textwrap.fill(node, width=12) for node in G.nodes()}
nx.draw_networkx_labels(G, pos, labels, font_size=16)

#plt.title(f'Tantsude sugulusvõrgustik (r >= {threshold})', fontsize=20)
plt.axis('off')
plt.tight_layout()
plt.savefig(f'{group_name}_dance_network.png')

plt.show()

# ---------------------------------------------------------
# 10. Cluster Diagnostics
# ---------------------------------------------------------
print("\n--- DANCE CLUSTER ASSIGNMENTS ---")
for i in range(3):
    cluster_members = stats_df[stats_df['Cluster'] == i]['Dance'].values
    cluster_stats = stats_df[stats_df['Cluster'] == i][['Mean Rating', 'Knowledge %', 'Std Dev']].mean()
    
    print(f"\nCLUSTER {i}:")
    print(f"Dances: {', '.join(cluster_members)}")
    print(f"Averages -> Rating: {cluster_stats['Mean Rating']:.2f}, "
          f"Known: {cluster_stats['Knowledge %']:.1f}%, "
          f"Disagreement (StdDev): {cluster_stats['Std Dev']:.2f}")

# ---------------------------------------------------------
# 11. Cluster Significance Testing (ANOVA & Post-Hoc)
# ---------------------------------------------------------
print("\n--- STATISTICAL SIGNIFICANCE TESTS (Clusters) ---")

# Extract mean ratings for each cluster
c0_ratings = stats_df[stats_df['Cluster'] == 0]['Mean Rating'].dropna()
c1_ratings = stats_df[stats_df['Cluster'] == 1]['Mean Rating'].dropna()
c2_ratings = stats_df[stats_df['Cluster'] == 2]['Mean Rating'].dropna()

# 1. One-Way ANOVA
f_stat, p_anova = f_oneway(c0_ratings, c1_ratings, c2_ratings)
print(f"One-Way ANOVA P-Value: {p_anova:.4e}")

if p_anova < 0.05:
    print("RESULT: Statistically significant difference between clusters found (p < 0.05).")
    
    # 2. Tukey HSD Post-Hoc Test
    # This identifies exactly WHICH clusters are different from each other
    tukey = pairwise_tukeyhsd(endog=stats_df['Mean Rating'], 
                              groups=stats_df['Cluster'], 
                              alpha=0.05)
    print("\n--- Pairwise Comparison (Tukey HSD) ---")
    print(tukey)
else:
    print("RESULT: No statistically significant difference found between clusters.")

# ---------------------------------------------------------
# 12. Written Analysis Pointers
# ---------------------------------------------------------
# Use these logic blocks to inform your written report
if p_anova < 0.001:
    significance_note = "highly significant"
elif p_anova < 0.05:
    significance_note = "significant"
else:
    significance_note = "not statistically significant"

print(f"\nWRITING TIP: You can state that the divide in group sentiment between the three clusters is {significance_note}.")


from scipy.stats import pearsonr, f_oneway

# ---------------------------------------------------------
# 13. Temporal Significance Analysis (First Year vs Last Year)
# ---------------------------------------------------------
print("\n--- TEMPORAL SIGNIFICANCE ANALYSIS ---")

# 1. Significance of First Year (Debut) Correlation
mask_first = stats_df[['First Year', 'Mean Rating']].dropna()
r_first, p_first = pearsonr(mask_first['First Year'], mask_first['Mean Rating'])

# 2. Significance of Last Year (Recency) Correlation
mask_last = stats_df[['Last Year', 'Mean Rating']].dropna()
r_last, p_last = pearsonr(mask_last['Last Year'], mask_last['Mean Rating'])

print(f"Debut Year Correlation: r = {r_first:.3f}, p-value = {p_first:.4e}")
print(f"Last Danced Correlation: r = {r_last:.3f}, p-value = {p_last:.4e}")

# 3. ANOVA: Is there a significant difference between specific years?
# Group ratings by the year they were last danced
years_groups = [stats_df[stats_df['Last Year'] == y]['Mean Rating'].dropna() 
                for y in sorted(stats_df['Last Year'].unique()) 
                if not np.isnan(y)]

f_stat_yrs, p_anova_yrs = f_oneway(*years_groups)
print(f"\nANOVA (Year-by-Year Comparison): p-value = {p_anova_yrs:.4e}")

# 14. Finding the "True Classics" (Residual Analysis)
print("\n--- THE 'TRUE CLASSICS' (Dances that beat the Recency Bias) ---")

# We use Last Year as the predictor
mask = stats_df.dropna(subset=['Last Year', 'Mean Rating'])
X = sm.add_constant(mask['Last Year'])
y = mask['Mean Rating']

model = sm.OLS(y, X).fit()
mask['Residual'] = model.resid
stats_df = stats_df.merge(mask[['Dance', 'Residual']], on='Dance', how='left')

# The highest positive residuals are the "True Classics"
# (They are rated high despite being 'old' in terms of last rotation)
true_classics = mask.sort_values(by='Residual', ascending=False).head(5)

print("Top 5 Dances that are rated higher than the 'Recency Trend' predicts:")
print(true_classics[['Dance', 'Mean Rating', 'Last Year', 'Residual']].to_string(index=False))

# 5. Save Final CSV
stats_df.round(3).to_csv(f'{group_name}_final_dance_analysis.csv', index=False)
print(f"{group_name}_final_dance_analysis.csv created.")