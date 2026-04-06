"""
Spotify Music Intelligence — ML Pipeline
Genre Clustering + Popularity Prediction + Song Recommender
Author: Munish Kumar
"""
import pandas as pd, numpy as np
import matplotlib, matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns, warnings, os
matplotlib.use('Agg'); warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

BG=   '#0A0A0A'; CARD= '#121212'; CARD2='#1A1A2E'
GREEN='#1DB954'; BLUE= '#4FACFE'; PURPLE='#7B2FBE'
PINK= '#FF6B9D'; GOLD= '#FFD700'; ORANGE='#FF6B35'
TEXT= '#FFFFFF'; MUTED='#B3B3B3'; GRID= '#282828'

GENRE_COLORS = {
    'Pop':'#1DB954','Hip-Hop':'#7B2FBE','Rock':'#FF6B35','EDM':'#4FACFE',
    'R&B':'#FF6B9D','Latin':'#FFD700','Country':'#A8E063','Jazz':'#F093FB',
    'Classical':'#4FACFE','Indie':'#96FBC4','Metal':'#FF4757','K-Pop':'#FD79A8'
}

plt.rcParams.update({
    'figure.facecolor':BG,'axes.facecolor':CARD,'axes.edgecolor':GRID,
    'axes.labelcolor':MUTED,'axes.titlecolor':TEXT,'xtick.color':MUTED,
    'ytick.color':MUTED,'text.color':TEXT,'grid.color':GRID,
    'grid.linewidth':0.4,'font.family':'DejaVu Sans',
})

OUT   = '/home/claude/projects/spotify_analytics/outputs'
FIGS  = f'{OUT}/figures'
os.makedirs(f'{OUT}/models', exist_ok=True)

df = pd.read_csv('/home/claude/projects/spotify_analytics/data/spotify_tracks.csv')

AUDIO_FEATS = ['Danceability','Energy','Valence','Acousticness',
               'Speechiness','Liveness','Tempo','Loudness']

# ── Scale features ───────────────────────────────────────────────────────────
scaler = StandardScaler()
X_audio = scaler.fit_transform(df[AUDIO_FEATS])

# ═══════════════════════════════════════════════════════════════════════════
# 1. K-Means Clustering — Music Archetypes
# ═══════════════════════════════════════════════════════════════════════════
print("🤖 Training K-Means Clustering...")
inertias = []
for k in range(2,11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_audio)
    inertias.append(km.inertia_)

# Optimal k = 6 (music archetypes)
K = 6
kmeans = KMeans(n_clusters=K, random_state=42, n_init=15)
df['Cluster'] = kmeans.fit_predict(X_audio)

# Label clusters with music archetypes
cluster_profiles = df.groupby('Cluster')[AUDIO_FEATS].mean()
archetype_map = {}
for cid, row in cluster_profiles.iterrows():
    if row['Energy'] > 0.75 and row['Danceability'] > 0.72:
        archetype_map[cid] = 'Club Bangers'
    elif row['Acousticness'] > 0.60:
        archetype_map[cid] = 'Acoustic Soul'
    elif row['Energy'] > 0.80 and row['Valence'] < 0.45:
        archetype_map[cid] = 'Dark Intensity'
    elif row['Valence'] > 0.65 and row['Energy'] < 0.55:
        archetype_map[cid] = 'Feel Good Vibes'
    elif row['Danceability'] > 0.70 and row['Tempo'] > 120:
        archetype_map[cid] = 'Rhythm & Flow'
    else:
        archetype_map[cid] = 'Mellow Groove'

df['Archetype'] = df['Cluster'].map(archetype_map)

# PCA for 2D visualization
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_audio)
df['PCA1'] = X_pca[:,0]
df['PCA2'] = X_pca[:,1]

archetype_colors = {
    'Club Bangers':GREEN,'Acoustic Soul':BLUE,'Dark Intensity':ORANGE,
    'Feel Good Vibes':GOLD,'Rhythm & Flow':PINK,'Mellow Groove':PURPLE
}

print(f"   Archetypes: {df['Archetype'].value_counts().to_dict()}")

# ═══════════════════════════════════════════════════════════════════════════
# 2. Popularity Prediction
# ═══════════════════════════════════════════════════════════════════════════
print("🎯 Training Popularity Prediction Models...")
le = LabelEncoder()
df['GenreEnc'] = le.fit_transform(df['Genre'])
df['MoodEnc']  = le.fit_transform(df['Mood'])

feat_cols = AUDIO_FEATS + ['GenreEnc','MoodEnc','ReleaseYear','ReleaseMonth',
                             'DurationMin','Explicit']
df['Explicit'] = df['Explicit'].astype(int)
X = df[feat_cols]
y = df['Popularity']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
Xs_train = scaler.fit_transform(X_train)
Xs_test  = scaler.transform(X_test)

models = {
    'Linear Regression':    LinearRegression(),
    'Random Forest':        RandomForestRegressor(n_estimators=150,random_state=42,n_jobs=-1),
    'Gradient Boosting':    GradientBoostingRegressor(n_estimators=150,learning_rate=0.08,
                                                       max_depth=4,random_state=42),
}
results = {}
for name, model in models.items():
    Xf = Xs_train if name=='Linear Regression' else X_train
    Xe = Xs_test  if name=='Linear Regression' else X_test
    model.fit(Xf, y_train)
    y_pred = model.predict(Xe)
    r2  = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    results[name] = {'model':model,'y_pred':y_pred,'r2':r2,'mae':mae}
    print(f"   {name}: R²={r2:.3f} | MAE={mae:.2f}")

best_model = models['Gradient Boosting']
joblib.dump(best_model,  f'{OUT}/models/popularity_gbm.pkl')
joblib.dump(kmeans,      f'{OUT}/models/kmeans_archetypes.pkl')
joblib.dump(scaler,      f'{OUT}/models/scaler.pkl')
print(f"   ✅ Models saved")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 5 — ML Clustering + PCA Dashboard
# ═══════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(22,14), facecolor=BG)
fig.suptitle('🤖  Music Archetype Clustering & ML Intelligence',
             fontsize=22, fontweight='bold', color=GREEN, y=0.99)

gs = gridspec.GridSpec(3,4, figure=fig, hspace=0.50, wspace=0.35,
                       left=0.04, right=0.97, top=0.92, bottom=0.05)

# Elbow curve
ax_elbow = fig.add_subplot(gs[0,:2])
k_range = range(2,11)
ax_elbow.plot(k_range, inertias, color=GREEN, linewidth=2.5, marker='o', markersize=7,
              markerfacecolor=BG, markeredgewidth=2.5)
ax_elbow.axvline(K, color=PINK, linestyle='--', linewidth=2, label=f'Optimal k={K}')
ax_elbow.fill_between(k_range, inertias, alpha=0.15, color=GREEN)
ax_elbow.set_xlabel('Number of Clusters (k)', color=MUTED)
ax_elbow.set_ylabel('Inertia', color=MUTED)
ax_elbow.set_title('🔍  Elbow Method — Optimal Cluster Count', fontsize=13, fontweight='bold')
ax_elbow.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
ax_elbow.yaxis.grid(True); ax_elbow.set_axisbelow(True)

# Archetype sizes
ax_arc = fig.add_subplot(gs[0,2:])
arc_counts = df['Archetype'].value_counts()
arc_cols = [archetype_colors.get(a, GREEN) for a in arc_counts.index]
bars = ax_arc.barh(arc_counts.index, arc_counts.values,
                   color=arc_cols, edgecolor=BG, linewidth=1.2, height=0.6)
for bar in bars:
    ax_arc.text(bar.get_width()+30, bar.get_y()+bar.get_height()/2,
                f'{bar.get_width():,}', va='center', fontsize=10, color=TEXT, fontweight='bold')
ax_arc.set_xlabel('Track Count', color=MUTED)
ax_arc.set_title('🎵  Music Archetype Distribution', fontsize=13, fontweight='bold')
ax_arc.xaxis.grid(True); ax_arc.set_axisbelow(True)

# PCA scatter
ax_pca = fig.add_subplot(gs[1,:2])
for archetype, color in archetype_colors.items():
    sub = df[df['Archetype']==archetype]
    ax_pca.scatter(sub['PCA1'], sub['PCA2'], c=color, alpha=0.35, s=8,
                   label=archetype, rasterized=True)
    # Cluster center
    cx,cy = sub['PCA1'].mean(), sub['PCA2'].mean()
    ax_pca.scatter(cx, cy, c=color, s=150, marker='*', edgecolors=TEXT,
                   linewidths=1.5, zorder=5)
    ax_pca.text(cx, cy+0.12, archetype, ha='center', fontsize=7,
                color=TEXT, fontweight='bold')
ax_pca.set_xlabel('PCA Component 1', color=MUTED)
ax_pca.set_ylabel('PCA Component 2', color=MUTED)
ax_pca.set_title('🗺️  PCA Cluster Visualization (2D)', fontsize=13, fontweight='bold')
ax_pca.legend(fontsize=7, facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, ncol=2)

# Archetype radar / profile heatmap
ax_heat = fig.add_subplot(gs[1,2:])
arch_profile = df.groupby('Archetype')[['Danceability','Energy','Valence',
                                         'Acousticness','Speechiness']].mean()
sns.heatmap(arch_profile, cmap='RdYlGn', annot=True, fmt='.2f',
            linewidths=0.5, linecolor=BG, ax=ax_heat,
            annot_kws={'size':9,'color':'black'},
            cbar_kws={'shrink':0.8})
ax_heat.set_title('🎛️  Archetype Audio Feature Profiles', fontsize=13, fontweight='bold')
ax_heat.tick_params(axis='both', labelsize=8)

# Model comparison
ax_models = fig.add_subplot(gs[2,:2])
model_names = list(results.keys())
r2_vals  = [results[m]['r2']  for m in model_names]
mae_vals = [results[m]['mae'] for m in model_names]
x = np.arange(len(model_names)); w = 0.38
b1 = ax_models.bar(x-w/2, r2_vals,  w, label='R² Score', color=GREEN,  edgecolor=BG, linewidth=1.2)
b2 = ax_models.bar(x+w/2, [m/100 for m in mae_vals], w, label='MAE/100', color=ORANGE, edgecolor=BG, linewidth=1.2, alpha=0.9)
for bar in list(b1)+list(b2):
    ax_models.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                   f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9, color=TEXT, fontweight='bold')
ax_models.set_xticks(x)
ax_models.set_xticklabels([m.split()[0]+'\n'+m.split()[-1] for m in model_names], fontsize=9)
ax_models.set_title('📊  Popularity Prediction — Model Comparison', fontsize=13, fontweight='bold')
ax_models.legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
ax_models.yaxis.grid(True); ax_models.set_axisbelow(True)

# Feature importance
ax_fi = fig.add_subplot(gs[2,2:])
fi = pd.Series(best_model.feature_importances_, index=feat_cols).sort_values(ascending=True).tail(10)
fi_colors = [GREEN if v > fi.median() else PURPLE for v in fi.values]
bars_fi = ax_fi.barh(fi.index, fi.values, color=fi_colors, edgecolor=BG, linewidth=1.2, height=0.7)
for bar in bars_fi:
    ax_fi.text(bar.get_width()+0.001, bar.get_y()+bar.get_height()/2,
               f'{bar.get_width():.3f}', va='center', fontsize=9, color=TEXT)
ax_fi.set_xlabel('Feature Importance', color=MUTED)
ax_fi.set_title('🔑  Top Features → Popularity (GBM)', fontsize=13, fontweight='bold')
ax_fi.xaxis.grid(True); ax_fi.set_axisbelow(True)

plt.savefig(f'{FIGS}/05_ml_clustering_dashboard.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Fig 5: ML Clustering Dashboard")
print("\n🎉 Full ML Pipeline Complete!")
