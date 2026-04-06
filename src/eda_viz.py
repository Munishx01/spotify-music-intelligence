"""
Spotify Music Intelligence — EDA Visualizations
Author: Munish Kumar
"""
import pandas as pd, numpy as np
import matplotlib, matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns, warnings
matplotlib.use('Agg'); warnings.filterwarnings('ignore')

# ── Spotify-Inspired Dark Theme ──────────────────────────────────────────────
BG     = '#0A0A0A'
CARD   = '#121212'
CARD2  = '#1A1A2E'
GREEN  = '#1DB954'   # Spotify green
GREEN2 = '#1ED760'
PURPLE = '#7B2FBE'
PINK   = '#FF6B9D'
BLUE   = '#4FACFE'
GOLD   = '#FFD700'
ORANGE = '#FF6B35'
TEXT   = '#FFFFFF'
MUTED  = '#B3B3B3'
GRID   = '#282828'

GENRE_COLORS = {
    'Pop':'#1DB954','Hip-Hop':'#7B2FBE','Rock':'#FF6B35','EDM':'#4FACFE',
    'R&B':'#FF6B9D','Latin':'#FFD700','Country':'#A8E063','Jazz':'#F093FB',
    'Classical':'#4FACFE','Indie':'#96FBC4','Metal':'#FF4757','K-Pop':'#FD79A8'
}

plt.rcParams.update({
    'figure.facecolor':BG,'axes.facecolor':CARD,'axes.edgecolor':GRID,
    'axes.labelcolor':MUTED,'axes.titlecolor':TEXT,'xtick.color':MUTED,
    'ytick.color':MUTED,'text.color':TEXT,'grid.color':GRID,
    'grid.linewidth':0.4,'font.family':'DejaVu Sans','font.size':10,
})

df  = pd.read_csv('/home/claude/projects/spotify_analytics/data/spotify_tracks.csv')
OUT = '/home/claude/projects/spotify_analytics/outputs/figures'

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Executive Music Intelligence Dashboard
# ═══════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(22,14), facecolor=BG)

# Title banner
fig.text(0.5, 0.97, '🎵  SPOTIFY MUSIC INTELLIGENCE DASHBOARD',
         ha='center', fontsize=24, fontweight='bold', color=GREEN)
fig.text(0.5, 0.945, f'{len(df):,} Tracks  ·  {df["Artist"].nunique()} Artists  ·  {df["Genre"].nunique()} Genres  ·  {df["ReleaseYear"].min()}–{df["ReleaseYear"].max()}',
         ha='center', fontsize=11, color=MUTED)

gs = gridspec.GridSpec(3,4, figure=fig, hspace=0.50, wspace=0.35,
                       left=0.04, right=0.97, top=0.91, bottom=0.05)

# KPI Cards
kpis = [
    ('Total Tracks',    f"{len(df):,}",                          GREEN),
    ('Total Streams',   f"{df['Streams'].sum()/1e9:.1f}B",       BLUE),
    ('Avg Popularity',  f"{df['Popularity'].mean():.0f}/100",     GOLD),
    ('Avg Danceability',f"{df['Danceability'].mean()*100:.0f}%",  PINK),
]
for i,(lbl,val,color) in enumerate(kpis):
    ax = fig.add_subplot(gs[0,i])
    for sp in ax.spines.values(): sp.set_edgecolor(color); sp.set_linewidth(2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.5,0.65,val,transform=ax.transAxes,ha='center',va='center',
            fontsize=26,fontweight='bold',color=color)
    ax.text(0.5,0.22,lbl,transform=ax.transAxes,ha='center',va='center',
            fontsize=10,color=MUTED)

# Streams by Genre — horizontal bar
ax1 = fig.add_subplot(gs[1,:2])
genre_streams = df.groupby('Genre')['Streams'].sum().sort_values() / 1e9
colors_g = [GENRE_COLORS.get(g, GREEN) for g in genre_streams.index]
bars = ax1.barh(genre_streams.index, genre_streams.values,
                color=colors_g, edgecolor=BG, linewidth=1, height=0.7)
for bar in bars:
    ax1.text(bar.get_width()+0.3, bar.get_y()+bar.get_height()/2,
             f'{bar.get_width():.1f}B', va='center', fontsize=9, color=TEXT, fontweight='bold')
ax1.set_xlabel('Total Streams (Billions)', color=MUTED)
ax1.set_title('🎶  Total Streams by Genre', fontsize=13, fontweight='bold', pad=10)
ax1.xaxis.grid(True); ax1.set_axisbelow(True)

# Top 10 Artists by streams
ax2 = fig.add_subplot(gs[1,2:])
top_artists = df.groupby('Artist')['Streams'].sum().sort_values(ascending=False).head(10) / 1e9
bar_colors = [GREEN if i==0 else BLUE if i<3 else PURPLE for i in range(len(top_artists))]
bars2 = ax2.bar(range(len(top_artists)), top_artists.values,
                color=bar_colors, edgecolor=BG, linewidth=1, width=0.7)
for i, bar in enumerate(bars2):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
             f'{bar.get_height():.1f}B', ha='center', va='bottom',
             fontsize=8, color=TEXT, fontweight='bold')
    if i==0:
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()/2,
                 '👑', ha='center', va='center', fontsize=14)
ax2.set_xticks(range(len(top_artists)))
ax2.set_xticklabels([a.split()[-1] for a in top_artists.index], rotation=30, ha='right', fontsize=8)
ax2.set_ylabel('Streams (Billions)', color=MUTED)
ax2.set_title('🏆  Top 10 Artists by Total Streams', fontsize=13, fontweight='bold', pad=10)
ax2.yaxis.grid(True); ax2.set_axisbelow(True)

# Yearly streaming trend
ax3 = fig.add_subplot(gs[2,:2])
yearly = df.groupby('ReleaseYear').agg(Streams=('Streams','sum'), Tracks=('TrackID','count')).reset_index()
ax3.fill_between(yearly['ReleaseYear'], yearly['Streams']/1e9, alpha=0.25, color=GREEN)
ax3.plot(yearly['ReleaseYear'], yearly['Streams']/1e9,
         color=GREEN, linewidth=3, marker='o', markersize=7,
         markerfacecolor=BG, markeredgewidth=2.5, markeredgecolor=GREEN)
for _, row in yearly.iterrows():
    ax3.text(row['ReleaseYear'], row['Streams']/1e9+1.2, f"{row['Streams']/1e9:.0f}B",
             ha='center', fontsize=8, color=GREEN, fontweight='bold')
ax3b = ax3.twinx()
ax3b.bar(yearly['ReleaseYear'], yearly['Tracks'], color=PURPLE, alpha=0.35, width=0.6)
ax3b.set_ylabel('Track Count', color=PURPLE); ax3b.tick_params(axis='y', colors=PURPLE)
ax3b.set_facecolor(CARD)
ax3.set_xlabel('Release Year', color=MUTED)
ax3.set_ylabel('Streams (Billions)', color=GREEN)
ax3.set_title('📈  Streaming Trends by Release Year', fontsize=13, fontweight='bold', pad=10)
ax3.yaxis.grid(True); ax3.set_axisbelow(True)
ax3.set_xticks(yearly['ReleaseYear'])

# Mood distribution
ax4 = fig.add_subplot(gs[2,2:])
mood_data = df['Mood'].value_counts()
mood_colors = {'Happy':GOLD,'Energetic':GREEN,'Romantic':PINK,'Chill':BLUE,
               'Motivational':ORANGE,'Melancholic':PURPLE,'Sad':'#636E72','Angry':'#FF4757'}
colors_m = [mood_colors.get(m, MUTED) for m in mood_data.index]
wedges,texts,autotexts = ax4.pie(
    mood_data, labels=mood_data.index, autopct='%1.1f%%',
    colors=colors_m, startangle=90, pctdistance=0.78,
    wedgeprops=dict(width=0.55, edgecolor=BG, linewidth=2))
for t in texts: t.set_color(TEXT); t.set_fontsize(8)
for at in autotexts: at.set_color(TEXT); at.set_fontweight('bold'); at.set_fontsize(8)
ax4.set_title('🎭  Track Mood Distribution', fontsize=13, fontweight='bold', pad=10)

plt.savefig(f'{OUT}/01_music_intelligence_dashboard.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Fig 1: Music Intelligence Dashboard")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Audio Features Deep Dive
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2,3, figsize=(20,12), facecolor=BG)
fig.suptitle('🎛️  Audio Features Deep Dive — Genre Intelligence',
             fontsize=20, fontweight='bold', color=TEXT, y=1.01)
axes = axes.flatten()

features = ['Danceability','Energy','Valence','Acousticness','Tempo','Loudness']
feat_colors = [GREEN, ORANGE, GOLD, BLUE, PINK, PURPLE]
feat_labels = ['Danceability','Energy','Valence (Positivity)','Acousticness','Tempo (BPM)','Loudness (dB)']

for i,(feat,color,label) in enumerate(zip(features,feat_colors,feat_labels)):
    ax = axes[i]
    genre_feat = df.groupby('Genre')[feat].median().sort_values(ascending=False)
    bar_colors = [GENRE_COLORS.get(g, color) for g in genre_feat.index]
    bars = ax.bar(range(len(genre_feat)), genre_feat.values,
                  color=bar_colors, edgecolor=BG, linewidth=0.8, width=0.75, alpha=0.92)
    # Highlight top
    bars[0].set_edgecolor(TEXT); bars[0].set_linewidth(2)
    ax.set_xticks(range(len(genre_feat)))
    ax.set_xticklabels(genre_feat.index, rotation=35, ha='right', fontsize=7.5)
    ax.set_title(f'{label}', fontsize=12, fontweight='bold', color=color)
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    # Winner label
    winner = genre_feat.index[0]
    ax.text(0, genre_feat.values[0]*1.02, f'#{1} {winner}', ha='center',
            fontsize=7, color=TEXT, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{OUT}/02_audio_features_deepdive.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Fig 2: Audio Features Deep Dive")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Popularity Intelligence & Correlation Web
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2,2, figsize=(18,13), facecolor=BG)
fig.suptitle('🔥  Popularity Intelligence & Music DNA Analysis',
             fontsize=20, fontweight='bold', color=TEXT)

# Scatter: Danceability vs Popularity coloured by genre
ax = axes[0,0]
for genre in df['Genre'].unique():
    sub = df[df['Genre']==genre]
    ax.scatter(sub['Danceability'], sub['Popularity'],
               c=GENRE_COLORS.get(genre, MUTED), alpha=0.3, s=8, label=genre, rasterized=True)
ax.set_xlabel('Danceability', color=MUTED)
ax.set_ylabel('Popularity Score', color=MUTED)
ax.set_title('Danceability vs Popularity', fontsize=13, fontweight='bold')
handles = [mpatches.Patch(color=GENRE_COLORS.get(g,MUTED), label=g) for g in df['Genre'].unique()]
ax.legend(handles=handles, fontsize=6, ncol=2, facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
ax.yaxis.grid(True); ax.xaxis.grid(True); ax.set_axisbelow(True)

# Energy vs Valence — mood quadrant
ax2 = axes[0,1]
ax2.axvline(0.5, color=GRID, linewidth=1.5, linestyle='--')
ax2.axhline(0.5, color=GRID, linewidth=1.5, linestyle='--')
mood_scatter_colors = df['Mood'].map(mood_colors).fillna(MUTED)
ax2.scatter(df['Valence'], df['Energy'], c=mood_scatter_colors,
            alpha=0.25, s=7, rasterized=True)
# Quadrant labels
ax2.text(0.75,0.92,'⚡ ENERGETIC\nHAPPY',ha='center',transform=ax2.transAxes,
         fontsize=9,color=GREEN,fontweight='bold')
ax2.text(0.25,0.92,'⚡ ENERGETIC\nDARK',ha='center',transform=ax2.transAxes,
         fontsize=9,color=ORANGE,fontweight='bold')
ax2.text(0.75,0.08,'😌 CALM\nHAPPY',ha='center',transform=ax2.transAxes,
         fontsize=9,color=BLUE,fontweight='bold')
ax2.text(0.25,0.08,'😔 CALM\nDARK',ha='center',transform=ax2.transAxes,
         fontsize=9,color=PURPLE,fontweight='bold')
ax2.set_xlabel('Valence (Musical Positivity →)', color=MUTED)
ax2.set_ylabel('Energy →', color=MUTED)
ax2.set_title('Energy vs Valence — Mood Quadrant Map', fontsize=13, fontweight='bold')
ax2.set_xlim(0,1); ax2.set_ylim(0,1)

# Monthly release heatmap
ax3 = axes[1,0]
pivot = df.pivot_table(values='Streams', index='Genre',
                       columns='ReleaseMonth', aggfunc='sum') / 1e9
month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
pivot.columns = month_names
cmap = sns.color_palette("RdYlGn", as_cmap=True)
sns.heatmap(pivot, cmap=cmap, annot=True, fmt='.0f',
            linewidths=0.5, linecolor=BG, ax=ax3,
            cbar_kws={'label':'Streams (B)'},
            annot_kws={'size':7,'color':'black'})
ax3.set_title('📅  Streams Heatmap: Genre × Release Month', fontsize=13, fontweight='bold')
ax3.tick_params(axis='both', labelsize=8)
ax3.set_xlabel('Release Month', color=MUTED)
ax3.set_ylabel('Genre', color=MUTED)

# Popularity distribution by genre (violin)
ax4 = axes[1,1]
genres_sorted = df.groupby('Genre')['Popularity'].median().sort_values(ascending=False).index
data_v = [df[df['Genre']==g]['Popularity'].values for g in genres_sorted]
parts = ax4.violinplot(data_v, positions=range(len(genres_sorted)),
                       showmedians=True, showextrema=False)
for i,(body,g) in enumerate(zip(parts['bodies'], genres_sorted)):
    body.set_facecolor(GENRE_COLORS.get(g, GREEN))
    body.set_alpha(0.75)
parts['cmedians'].set_color(TEXT); parts['cmedians'].set_linewidth(2)
ax4.set_xticks(range(len(genres_sorted)))
ax4.set_xticklabels(genres_sorted, rotation=35, ha='right', fontsize=8)
ax4.set_ylabel('Popularity Score', color=MUTED)
ax4.set_title('🎯  Popularity Distribution by Genre', fontsize=13, fontweight='bold')
ax4.yaxis.grid(True); ax4.set_axisbelow(True)

plt.tight_layout()
plt.savefig(f'{OUT}/03_popularity_intelligence.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Fig 3: Popularity Intelligence")

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Genre Evolution Over Years
# ═══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1,2, figsize=(20,9), facecolor=BG)
fig.suptitle('📊  Genre Evolution & Music Trend Analysis (2015–2024)',
             fontsize=18, fontweight='bold', color=TEXT)

# Stacked area chart — genre share over years
yearly_genre = df.groupby(['ReleaseYear','Genre'])['Streams'].sum().unstack(fill_value=0)
yearly_genre_pct = yearly_genre.div(yearly_genre.sum(axis=1), axis=0) * 100
genre_order = yearly_genre.sum().sort_values(ascending=False).index
colors_area = [GENRE_COLORS.get(g, MUTED) for g in genre_order]
axes[0].stackplot(yearly_genre_pct.index,
                  [yearly_genre_pct[g] for g in genre_order],
                  labels=genre_order, colors=colors_area, alpha=0.85)
axes[0].set_xlabel('Year', color=MUTED)
axes[0].set_ylabel('Share of Streams (%)', color=MUTED)
axes[0].set_title('Genre Market Share Evolution', fontsize=14, fontweight='bold')
axes[0].legend(loc='upper left', fontsize=7.5, ncol=2,
               facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
axes[0].yaxis.grid(True, alpha=0.3); axes[0].set_axisbelow(True)
axes[0].set_xticks(yearly_genre_pct.index)

# Audio feature evolution
feat_trend = df.groupby('ReleaseYear')[['Danceability','Energy','Valence','Acousticness']].mean()
feat_colors_t = [GREEN, ORANGE, GOLD, BLUE]
feat_names_t  = ['Danceability','Energy','Valence','Acousticness']
for feat, color, name in zip(feat_trend.columns, feat_colors_t, feat_names_t):
    axes[1].plot(feat_trend.index, feat_trend[feat]*100,
                 color=color, linewidth=2.5, marker='o', markersize=5,
                 markerfacecolor=BG, markeredgewidth=2, label=name)
axes[1].set_xlabel('Year', color=MUTED)
axes[1].set_ylabel('Average Score (%)', color=MUTED)
axes[1].set_title('Audio Feature Trends Over Time', fontsize=14, fontweight='bold')
axes[1].legend(facecolor=CARD, edgecolor=GRID, labelcolor=TEXT)
axes[1].yaxis.grid(True); axes[1].xaxis.grid(True, alpha=0.3); axes[1].set_axisbelow(True)
axes[1].set_xticks(feat_trend.index)

plt.tight_layout()
plt.savefig(f'{OUT}/04_genre_evolution.png', dpi=150, bbox_inches='tight', facecolor=BG)
plt.close()
print("✅ Fig 4: Genre Evolution")
print("\n🎉 All EDA visualizations complete!")
