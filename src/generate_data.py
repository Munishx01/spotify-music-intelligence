"""
Spotify Music Analytics — Dataset Generator
Author: Munish Kumar
"""
import pandas as pd
import numpy as np

np.random.seed(42)
n = 15000

genres = ['Pop','Hip-Hop','Rock','EDM','R&B','Latin','Country','Jazz','Classical','Indie','Metal','K-Pop']
genre_weights = [0.18,0.15,0.13,0.12,0.10,0.09,0.07,0.05,0.04,0.04,0.02,0.01]

artists_by_genre = {
    'Pop':       ['Taylor Swift','Ed Sheeran','Ariana Grande','Dua Lipa','Harry Styles','Olivia Rodrigo','Billie Eilish','The Weeknd'],
    'Hip-Hop':   ['Drake','Kendrick Lamar','Post Malone','Travis Scott','J. Cole','Cardi B','Nicki Minaj','Eminem'],
    'Rock':      ['Imagine Dragons','Twenty One Pilots','Coldplay','Foo Fighters','Arctic Monkeys','The 1975','Linkin Park','Green Day'],
    'EDM':       ['Martin Garrix','Calvin Harris','Marshmello','Kygo','Avicii','Zedd','Skrillex','Tiesto'],
    'R&B':       ['SZA','Frank Ocean','Beyonce','Bruno Mars','H.E.R.','Daniel Caesar','Khalid','Giveon'],
    'Latin':     ['Bad Bunny','J Balvin','Ozuna','Shakira','Maluma','Rosalia','Karol G','Daddy Yankee'],
    'Country':   ['Morgan Wallen','Luke Combs','Chris Stapleton','Kacey Musgraves','Zac Brown Band','Blake Shelton'],
    'Jazz':      ['Norah Jones','Diana Krall','John Coltrane','Miles Davis','Esperanza Spalding'],
    'Classical': ['Ludovico Einaudi','Yo-Yo Ma','Lang Lang','Hilary Hahn','Max Richter'],
    'Indie':     ['Arctic Monkeys','Tame Impala','Vampire Weekend','Mac DeMarco','Bon Iver','Phoebe Bridgers'],
    'Metal':     ['Metallica','Slipknot','Tool','Bring Me The Horizon','Disturbed'],
    'K-Pop':     ['BTS','BLACKPINK','TWICE','EXO','Stray Kids'],
}

moods = ['Happy','Sad','Energetic','Chill','Romantic','Angry','Motivational','Melancholic']
keys  = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
modes = ['Major','Minor']
years = list(range(2015, 2025))

genre_arr = np.random.choice(genres, n, p=genre_weights)

# Genre-specific audio feature profiles
genre_profiles = {
    'Pop':       dict(energy=0.68, valence=0.65, danceability=0.72, acousticness=0.22, tempo_base=118),
    'Hip-Hop':   dict(energy=0.65, valence=0.55, danceability=0.80, acousticness=0.15, tempo_base=90),
    'Rock':      dict(energy=0.82, valence=0.50, danceability=0.52, acousticness=0.18, tempo_base=130),
    'EDM':       dict(energy=0.88, valence=0.62, danceability=0.78, acousticness=0.08, tempo_base=128),
    'R&B':       dict(energy=0.55, valence=0.55, danceability=0.72, acousticness=0.30, tempo_base=95),
    'Latin':     dict(energy=0.75, valence=0.72, danceability=0.82, acousticness=0.25, tempo_base=110),
    'Country':   dict(energy=0.60, valence=0.60, danceability=0.58, acousticness=0.55, tempo_base=105),
    'Jazz':      dict(energy=0.42, valence=0.58, danceability=0.50, acousticness=0.70, tempo_base=105),
    'Classical': dict(energy=0.28, valence=0.45, danceability=0.25, acousticness=0.92, tempo_base=88),
    'Indie':     dict(energy=0.58, valence=0.52, danceability=0.56, acousticness=0.40, tempo_base=115),
    'Metal':     dict(energy=0.92, valence=0.35, danceability=0.42, acousticness=0.08, tempo_base=145),
    'K-Pop':     dict(energy=0.75, valence=0.70, danceability=0.78, acousticness=0.18, tempo_base=125),
}

energy=[];valence=[];dance=[];acoustic=[];tempo_arr=[];speechiness=[];liveness=[];loudness=[]
for g in genre_arr:
    p = genre_profiles[g]
    energy.append(    np.clip(np.random.normal(p['energy'],0.12),0,1))
    valence.append(   np.clip(np.random.normal(p['valence'],0.15),0,1))
    dance.append(     np.clip(np.random.normal(p['danceability'],0.12),0,1))
    acoustic.append(  np.clip(np.random.normal(p['acousticness'],0.15),0,1))
    tempo_arr.append( np.clip(np.random.normal(p['tempo_base'],18),50,210))
    speechiness.append(np.clip(np.random.beta(2,8),0,1))
    liveness.append(  np.clip(np.random.beta(2,8),0,1))
    loudness.append(  np.random.uniform(-18,-3))

energy=np.array(energy); valence=np.array(valence)
dance=np.array(dance);   acoustic=np.array(acoustic)

# Popularity model
popularity = np.clip(
    50
    + 20*(dance > 0.7)
    + 15*(energy > 0.75)
    + 10*(valence > 0.65)
    - 8*(acoustic > 0.7)
    + np.random.normal(0,12,n), 0, 100).astype(int)

streams = np.round(
    popularity**2.2 * np.random.uniform(800,4500,n) + np.random.normal(0,500000,n)
).clip(10000).astype(int)

release_year = np.random.choice(years, n, p=[0.05,0.06,0.07,0.08,0.09,0.10,0.11,0.12,0.14,0.18])
release_month = np.random.choice(range(1,13), n)
duration_ms = np.random.normal(210000, 40000, n).clip(90000, 420000).astype(int)

artist_arr = [np.random.choice(artists_by_genre[g]) for g in genre_arr]
mood_arr   = []
for e, v in zip(energy, valence):
    if v>0.65 and e>0.65: mood_arr.append('Happy')
    elif v>0.65 and e<0.45: mood_arr.append('Romantic')
    elif v<0.40 and e<0.50: mood_arr.append('Sad')
    elif v<0.40 and e>0.70: mood_arr.append('Angry')
    elif e>0.80:             mood_arr.append('Energetic')
    elif e<0.40:             mood_arr.append('Chill')
    elif e>0.65:             mood_arr.append('Motivational')
    else:                    mood_arr.append('Melancholic')

df = pd.DataFrame({
    'TrackID':       [f'TRK-{str(i+1).zfill(5)}' for i in range(n)],
    'Artist':        artist_arr,
    'Genre':         genre_arr,
    'ReleaseYear':   release_year,
    'ReleaseMonth':  release_month,
    'Popularity':    popularity,
    'Streams':       streams,
    'DurationMs':    duration_ms,
    'DurationMin':   np.round(duration_ms/60000, 2),
    'Danceability':  np.round(dance,3),
    'Energy':        np.round(energy,3),
    'Valence':       np.round(valence,3),
    'Acousticness':  np.round(acoustic,3),
    'Speechiness':   np.round(speechiness,3),
    'Liveness':      np.round(liveness,3),
    'Loudness':      np.round(loudness,2),
    'Tempo':         np.round(tempo_arr,1),
    'Key':           np.random.choice(keys, n),
    'Mode':          np.random.choice(modes, n, p=[0.62,0.38]),
    'Mood':          mood_arr,
    'Explicit':      np.random.choice([True,False], n, p=[0.28,0.72]),
    'InPlaylist':    np.random.choice([True,False], n, p=[0.45,0.55]),
})

df.to_csv('/home/claude/projects/spotify_analytics/data/spotify_tracks.csv', index=False)
print(f"✅ Dataset: {len(df):,} tracks")
print(f"   Genres: {df['Genre'].nunique()} | Artists: {df['Artist'].nunique()}")
print(f"   Avg Popularity: {df['Popularity'].mean():.1f} | Total Streams: {df['Streams'].sum()/1e9:.2f}B")
