
import streamlit as st
import pandas as pd
import numpy as np
import librosa
import joblib
import tempfile
import os
import plotly.graph_objects as go
import requests
from language_detector import detect_language, detector

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Echoes - Music Intelligence",
    page_icon="🎵",
    layout="wide"
)

# ==========================================
# ECHOES — DARK VIOLET DESIGN SYSTEM
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0B0912;
    color: #F5F3FF;
}

[data-testid="stSidebar"] {
    background-color: #151020;
    border-right: 1px solid #302440;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 2rem;
}

h1, h2, h3 {
    color: #F5F3FF !important;
    font-weight: 700 !important;
}

p, label, .stMarkdown {
    color: #C4BDD4;
}

.stButton > button {
    background: linear-gradient(135deg, #8B5CF6, #6D28D9);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.2rem;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #A78BFA, #7C3AED);
    border: none;
    transform: translateY(-2px);
}

[data-testid="stMetric"] {
    background-color: #1B1628;
    border: 1px solid #352747;
    padding: 18px;
    border-radius: 14px;
}

[data-testid="stFileUploader"] {
    background-color: #1B1628;
    border: 1px dashed #8B5CF6;
    border-radius: 14px;
    padding: 15px;
}

hr {
    border-color: #302440;
}

/* INPUT FIELDS */
.stTextInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"] > div,
.stNumberInput input {
    background-color: #1B1628 !important;
    color: #F5F3FF !important;
    border: 1px solid #403052 !important;
    border-radius: 10px !important;
}

/* DROPDOWN OPTIONS */
[data-baseweb="popover"] {
    background-color: #1B1628 !important;
}

[data-baseweb="menu"] {
    background-color: #1B1628 !important;
}

[role="option"] {
    color: #F5F3FF !important;
}

/* EXPANDERS */
[data-testid="stExpander"] {
    background-color: #1B1628;
    border: 1px solid #352747;
    border-radius: 12px;
}

/* CONTENT CONTAINERS */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #1B1628;
    border: 1px solid #352747;
    border-radius: 14px;
    padding: 12px;
}

/* SIDEBAR NAVIGATION */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #D8CFF0;
    font-weight: 500;
}

/* CAPTIONS */
.stCaption {
    color: #958AA8 !important;
}

/* AUDIO PLAYER */
audio {
    width: 100%;
    border-radius: 10px;
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

h1 {
    letter-spacing: -1px;
}

h2 {
    margin-top: 1.5rem;
}


/* ==========================================
   HOMEPAGE
========================================== */

.echoes-hero {
    padding: 48px 42px;
    margin: 10px 0 35px 0;
    border-radius: 22px;
    background:
        radial-gradient(
            circle at 90% 10%,
            rgba(139, 92, 246, 0.20),
            transparent 38%
        ),
        linear-gradient(
            135deg,
            #1B1628,
            #110D1C
        );
    border: 1px solid #352747;
}

.echoes-eyebrow {
    color: #A78BFA;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
    margin-bottom: 20px;
}

.echoes-hero h1 {
    color: #F5F3FF;
    font-size: 52px;
    font-weight: 800;
    line-height: 1.15;
    letter-spacing: -1.5px;
    margin-bottom: 18px;
}

.echoes-hero h1 span {
    color: #A78BFA;
}

.echoes-description {
    color: #B9AECF;
    font-size: 16px;
    line-height: 1.8;
    max-width: 650px;
}

/* ==========================================
   HOMEPAGE — FEATURE CARDS
========================================== */

.echoes-card-title {
    color: #F5F3FF;
    font-size: 19px;
    font-weight: 700;
    margin-bottom: 8px;
}

.echoes-card-description {
    color: #A99DBD;
    font-size: 13px;
    line-height: 1.7;
    min-height: 45px;
}

/* Card hover effect */

[data-testid="stVerticalBlockBorderWrapper"] {
    transition: all 0.25s ease;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: #8B5CF6;
    box-shadow: 0 8px 28px rgba(139, 92, 246, 0.12);
}

/* Homepage buttons */

.echoes-home-button .stButton button {
    width: 100%;
    background: #251C35;
    border: 1px solid #493660;
    color: #DCCBFF;
    border-radius: 9px;
    font-size: 13px;
}

.echoes-home-button .stButton button:hover {
    background: #392653;
    border-color: #A78BFA;
    color: white;
}

/* Responsive hero */

@media (max-width: 768px) {
    .echoes-hero {
        padding: 30px 22px;
    }

    .echoes-hero h1 {
        font-size: 36px;
    }
}

</style>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

ML_FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "tempo"
]


# ==========================================
# 2. FILE PATH HELPER
# ==========================================

def get_file_path(*parts):

    possible_paths = [
        os.path.join(BASE_DIR, *parts),
        os.path.join(PROJECT_DIR, *parts)
    ]

    for path in possible_paths:
        if os.path.exists(path):
            return path

    raise FileNotFoundError(
        f"File not found: {os.path.join(*parts)}. "
        "Please check your Echoes project folder."
    )


# ==========================================
# 3. LOAD GENRE CLASSIFICATION MODEL
# ==========================================

@st.cache_resource
def load_genre_model():

    model_path = get_file_path(
        "datasets", "gtzan",
        "final_genre_classifier.pkl"
    )

    features_path = get_file_path(
        "datasets", "gtzan",
        "genre_feature_names.pkl"
    )

    model = joblib.load(model_path)
    feature_names = joblib.load(features_path)

    return model, feature_names


model, feature_names = load_genre_model()


# ==========================================
# 4. LOAD SPOTIFY DATA AND MODELS
# ==========================================

@st.cache_resource
def load_recommendation_data():




    spotify_path = get_file_path(
        "datasets", "Spotify",
        "echoes_clustered.csv"
    )

    df = pd.read_csv(spotify_path)

    print("Dataset Columns:")
    print(df.columns.tolist())

    print("\nFirst 5 Rows:")
    print(df.head())

    track_column = "track_name"

    if "artists" in df.columns:
        artist_column = "artists"

    elif "artist_name" in df.columns:
        artist_column = "artist_name"

    else:
        raise ValueError("Artist column not found.")

    required = ML_FEATURES + [
        track_column,
        artist_column,
        "cluster"
    ]

    missing_columns = [
        column for column in required
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in Spotify dataset: {missing_columns}"
        )

    numeric_columns = ML_FEATURES + ["cluster"]

    if "popularity" in df.columns:
        numeric_columns.append("popularity")

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=required
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No valid Spotify rows remain after cleaning."
        )

    scaler = StandardScaler()

    scaled_features = scaler.fit_transform(
        df[ML_FEATURES]
    )

    similarity_model = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_neighbors=min(11, len(df)),
        n_jobs=-1
    )

    similarity_model.fit(scaled_features)

    return (
        df,
        scaler,
        scaled_features,
        similarity_model,
        track_column,
        artist_column
    )


(
    spotify_df,
    spotify_scaler,
    spotify_scaled,
    similarity_model,
    track_column,
    artist_column
) = load_recommendation_data()

spotify_df["track_id"] = spotify_df["track_id"].astype(str)

# ==========================================
# LOAD LANGUAGE DATABASE
# ==========================================

language_database_path = get_file_path(
    "language_database.csv"
)
print("LANGUAGE DATABASE FILE:", language_database_path)

language_database = pd.read_csv(
    language_database_path
)

language_database["track_id"] = (
    language_database["track_id"].astype(str)
)

language_database = language_database.drop_duplicates(
    subset="track_id",
    keep="last"
)

# Map each Spotify track ID to its detected language
language_map = (
    language_database
    .set_index("track_id")["language"]
    .to_dict()
)


# ==========================================
# AUTOMATIC LANGUAGE DETECTION
# ==========================================

def fetch_song_language(song):

    track_id = str(song["track_id"])

    st.write("DEBUG — Track ID:", track_id)
    st.write("DEBUG — Is track in database:", track_id in language_map)
    st.write("DEBUG — Existing language:", language_map.get(track_id, "No record"))

    global language_database

    track_id = str(song["track_id"])

    # Check whether language is already available
    if track_id in language_map:
        return language_map[track_id]

    st.info("🌍 Language not found. Checking song lyrics...")

    params = {
        "track_name": song["track_name"],
        "artist_name": song["artists"],
        "album_name": song["album_name"],
        "duration": round(song["duration_ms"] / 1000)
    }

    headers = {
        "User-Agent": "Echoes/1.0 (Music Discovery Project)"
    }

    try:

        response = requests.get(
            "https://lrclib.net/api/get",
            params=params,
            headers=headers,
            timeout=15
        )

        if response.status_code == 404:

            language = "Unknown"
            status = "No match found"

        elif response.status_code == 429:

            st.warning(
                "Lyrics service rate limit reached. Try again later."
            )
            return "Unknown"

        elif response.status_code == 200:

            data = response.json()

            if data.get("instrumental"):

                language = "Instrumental"
                status = "Instrumental"

            
            else:

                lyrics = data.get("plainLyrics")

                if lyrics and len(lyrics.strip()) >= 50:

                    # Check writing system
                    devanagari_count = sum(
                        '\u0900' <= char <= '\u097F'
                        for char in lyrics
                    )

                    latin_count = sum(
                        'a' <= char.lower() <= 'z'
                        for char in lyrics
                    )

                    st.write("DEBUG — Lyrics length:", len(lyrics))
                    st.write("DEBUG — Devanagari characters:", devanagari_count)
                    st.write("DEBUG — Latin characters:", latin_count)

                    # Inspect language prediction confidence
                    confidence_values = detector.compute_language_confidence_values(
                        lyrics
                    )

                    top_candidates = sorted(
                        confidence_values,
                        key=lambda item: item.value,
                        reverse=True
                    )[:5]

                    st.write(
                        "LRCLIB matched song:",
                        data.get("trackName"),
                        "-",
                        data.get("artistName")
                    )

                    st.write(
                        "Top language predictions:",
                        [
                            (
                                item.language.name.title(),
                                round(item.value, 4)
                            )
                            for item in top_candidates
                        ]
                    )

                    language = detect_language(lyrics)
                    status = "Lyrics found"

                else:

                    language = "Unknown"
                    status = "Lyrics unavailable or too short"

        else:

            st.warning(
                f"Lyrics service returned error: {response.status_code}"
            )
            return "Unknown"

        # Save the result
        new_record = pd.DataFrame([{
            "track_id": track_id,
            "track_name": song["track_name"],
            "artists": song["artists"],
            "language": language,
            "status": status
        }])

        language_database = pd.concat(
            [language_database, new_record],
            ignore_index=True
        )

        language_database = language_database.drop_duplicates(
            subset="track_id",
            keep="last"
        )

        language_database.to_csv(
            language_database_path,
            index=False
        )

        print("SAVED TRACK ID:", track_id)
        print("SAVED LANGUAGE:", language)

        # Update the in-memory lookup
        language_map[track_id] = language

        return language

    except requests.RequestException as error:

        st.warning(f"Could not retrieve lyrics: {error}")
        return "Unknown"


language_explorer_df = spotify_df.merge(
    language_database[
        ["track_id", "language", "status"]
    ],
    on="track_id",
    how="inner"
)

print("Language database connected!")
print(
    "Songs with language records:",
    len(language_explorer_df)
)


# ==========================================
# AVAILABLE LANGUAGES
# ==========================================

available_languages = sorted(
    language_explorer_df[
        ~language_explorer_df["language"].isin(
            ["Unknown", "Instrumental"]
        )
    ]["language"]
    .dropna()
    .unique()
    .tolist()
)

print("Available languages:", available_languages)

# ==========================================
# 5. AUDIO FEATURE EXTRACTION
# ==========================================

def extract_audio_features(file_path):

    y, sr = librosa.load(
        file_path,
        duration=30
    )

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13
    )

    chroma = librosa.feature.chroma_stft(
        y=y,
        sr=sr
    )

    spectral = librosa.feature.spectral_centroid(
        y=y,
        sr=sr
    )

    zcr = librosa.feature.zero_crossing_rate(y)

    rms = librosa.feature.rms(y=y)

    return np.hstack([
        np.mean(mfcc, axis=1),
        np.mean(chroma, axis=1),
        np.mean(spectral, axis=1),
        np.mean(zcr, axis=1),
        np.mean(rms, axis=1)
    ])


# ==========================================
# 6. SIMILAR SONG RECOMMENDATION
# ==========================================

def recommend_similar_songs(
    song_name,
    artist_name=None,
    n_recommendations=10,
    selected_languages=None
):

    matches = spotify_df[
        spotify_df[track_column].astype(str).str.contains(
            song_name,
            case=False,
            na=False,
            regex=False
        )
    ]

    if artist_name:

        matches = matches[
            matches[artist_column].astype(str).str.contains(
                artist_name,
                case=False,
                na=False,
                regex=False
            )
        ]

    if matches.empty:
        return None

    song_index = matches.index[0]

    original_song = str(
        spotify_df.loc[song_index, track_column]
    ).strip().casefold()

    original_artist = str(
        spotify_df.loc[song_index, artist_column]
    ).strip().casefold()

    distances, indices = similarity_model.kneighbors(
        spotify_scaled[song_index].reshape(1, -1),
        n_neighbors=len(spotify_df)
    )

    recommendations = []
    seen_songs = set()

    for distance, index in zip(
        distances[0],
        indices[0]
    ):

        # Apply language filter
        candidate_track_id = str(
            spotify_df.iloc[index]["track_id"]
        )

        candidate_language = language_map.get(
            candidate_track_id,
            "Unknown"
        )

        if selected_languages and candidate_language not in selected_languages:
            continue
        song = str(
            spotify_df.iloc[index][track_column]
        ).strip()

        artist = str(
            spotify_df.iloc[index][artist_column]
        ).strip()

        song_key = (
            song.casefold(),
            artist.casefold()
        )

        if song_key == (
            original_song,
            original_artist
        ):
            continue

        if song_key in seen_songs:
            continue

        seen_songs.add(song_key)

        recommendations.append({
            "Song": song,
            "Artist": artist,
            "Similarity (%)": round(
                (1 - distance) * 100,
                2
            )
        })

        if len(recommendations) >= n_recommendations:
            break

    return pd.DataFrame(recommendations)


# ==========================================
# 7. MOOD-BASED RECOMMENDATION PROFILES
# ==========================================

MOOD_PROFILES = {

    "Happy": [
        0.75, 0.80, 0.85, 0.20, 0.05, 125
    ],

    "Sad": [
        0.35, 0.30, 0.20, 0.65, 0.10, 85
    ],

    "Calm": [
        0.30, 0.20, 0.50, 0.85, 0.40, 80
    ],

    "Energetic": [
        0.85, 0.95, 0.75, 0.10, 0.05, 140
    ],

    "Focus": [
        0.30, 0.40, 0.45, 0.60, 0.80, 100
    ],

    "Romantic": [
        0.50, 0.45, 0.75, 0.50, 0.10, 95
    ]
}



def recommend_by_mood(
    mood,
    n_recommendations=10,
    selected_languages=None
):

    if mood not in MOOD_PROFILES:
        return None

    mood_data = pd.DataFrame(
        [MOOD_PROFILES[mood]],
        columns=ML_FEATURES
    )

    mood_scaled = spotify_scaler.transform(
        mood_data
    )

    similarities = cosine_similarity(
        mood_scaled,
        spotify_scaled
    )[0]

    # Find eligible songs based on selected languages
    if selected_languages:

        eligible_indices = []

        for index, song in spotify_df.iterrows():

            track_id = str(song["track_id"])

            language = language_map.get(
                track_id,
                "Unknown"
            )

            if language in selected_languages:
                eligible_indices.append(index)

        eligible_indices = np.array(eligible_indices)

    else:

        eligible_indices = np.arange(len(spotify_df))


    # Remove duplicate songs before ranking
    eligible_songs = spotify_df.iloc[
        eligible_indices
    ].copy()

    eligible_songs["_song_key"] = (
        eligible_songs[track_column]
        .astype(str)
        .str.strip()
        .str.casefold()
    )

    eligible_songs["_artist_key"] = (
        eligible_songs[artist_column]
        .astype(str)
        .str.strip()
        .str.casefold()
    )

    eligible_songs["_position"] = eligible_indices

    eligible_songs = eligible_songs.drop_duplicates(
        subset=["_song_key", "_artist_key"],
        keep="first"
    )

    eligible_indices = eligible_songs[
        "_position"
    ].to_numpy()

    # No matching songs
    if len(eligible_indices) == 0:
        return pd.DataFrame(
            columns=["Song", "Artist", "Similarity (%)"]
        )
    
    

    # Rank only eligible songs
    sorted_positions = np.argsort(
        similarities[eligible_indices]
    )[::-1]

    top_indices = eligible_indices[
        sorted_positions[:n_recommendations]
    ]

    recommendations = spotify_df.iloc[
        top_indices
    ][[track_column, artist_column]].copy()

    recommendations.columns = [
        "Song",
        "Artist"
    ]

    recommendations["Similarity (%)"] = np.round(
        similarities[top_indices] * 100,
        2
    )

    return recommendations.reset_index(drop=True)



# ==========================================
# 8. SOUND DNA ANALYSIS
# ==========================================

def find_song(song_name, artist_name=None):

    matches = spotify_df[
        spotify_df[track_column].astype(str).str.contains(
            song_name,
            case=False,
            na=False,
            regex=False
        )
    ]

    if artist_name:

        matches = matches[
            matches[artist_column].astype(str).str.contains(
                artist_name,
                case=False,
                na=False,
                regex=False
            )
        ]

    if matches.empty:
        return None

    return matches.iloc[0]


# ==========================================
# UPDATED SOUND DNA RADAR CHART
# ==========================================

def create_sound_dna_chart(song):

    tempo_normalised = np.clip(
        (float(song["tempo"]) - 50) / 150,
        0,
        1
    )

    categories = [
        "Danceability",
        "Energy",
        "Valence",
        "Acousticness",
        "Instrumentalness",
        "Tempo (normalised)"
    ]

    values = [
        float(song["danceability"]),
        float(song["energy"]),
        float(song["valence"]),
        float(song["acousticness"]),
        float(song["instrumentalness"]),
        float(tempo_normalised)
    ]

    # Close the radar chart
    radar_values = values + [values[0]]
    radar_categories = categories + [categories[0]]

    # Numerical values displayed beside the radar points
    value_labels = [
        f"{value:.2f}" for value in radar_values
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Scatterpolar(

            r=radar_values,
            theta=radar_categories,

            fill="toself",
            fillcolor="rgba(0, 255, 255, 0.13)",

            name="Sound DNA",

            mode="lines+markers+text",

            text=value_labels,
            textposition="top center",

            # Numerical values beside points
            textfont=dict(
                color="#00FFFF",
                size=16,
                family="Arial",
            ),

            # Radar line and point markers
            line=dict(
                color="#00FFFF",
                width=3
            ),

            marker=dict(
                size=10,
                color="#00FFFF",
                line=dict(
                    color="#FFFFFF",
                    width=1
                )
            ),

            hovertemplate=(
                "<b>%{theta}</b><br>"
                "Value: %{r:.3f}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(

        title=dict(
            text="Musical Personality Radar",
            font=dict(
                color="#FFFFFF",
                size=22
            ),
            x=0.5
        ),

        paper_bgcolor="#111827",
        plot_bgcolor="#111827",

        font=dict(
            color="#FFFFFF",
            family="Arial"
        ),

        polar=dict(

            bgcolor="#111827",

            radialaxis=dict(
                visible=True,
                range=[0, 1],
                tickmode="linear",
                tick0=0,
                dtick=0.2,
                tickformat=".1f",

                # Numerical scale labels
                tickfont=dict(
                    color="#00FFFF",
                    size=13
                ),

                gridcolor="rgba(255,255,255,0.25)",
                linecolor="rgba(255,255,255,0.4)"
            ),

            angularaxis=dict(

                # Feature names
                tickfont=dict(
                    color="#FFFFFF",
                    size=13
                ),

                gridcolor="rgba(255,255,255,0.2)",
                linecolor="rgba(255,255,255,0.4)"
            )
        ),

        showlegend=False,
        height=550,

        margin=dict(
            l=80,
            r=80,
            t=90,
            b=80
        ),

        hoverlabel=dict(
            bgcolor="#1F2937",
            font_color="#FFFFFF"
        )
    )

    return fig


# ==========================================
# 9. MAIN INTERFACE
# ==========================================

# ==========================================
# ECHOES SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("""
    <div style="padding: 10px 0 25px 0;">
        <h1 style="color:#A78BFA; font-size:30px;">
            ◈ ECHOES
        </h1>
        <p style="color:#958AA8; font-size:12px;">
            MUSIC INTELLIGENCE PLATFORM
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    selected_page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Analyse Music",
            "Similar Songs",
            "Mood Studio",
            "Sound DNA",
            "Explore Clusters",
            "Language Explorer"
        ],
        key="selected_page",
        label_visibility="visible"
    )

    st.markdown("---")

    st.caption("Powered by Machine Learning")
    st.caption("Echoes © 2026")

# ==========================================
# MAIN PAGE HEADER
# ==========================================



if selected_page == "Home":

    # ==========================================
    # HERO SECTION
    # ==========================================

    st.markdown("""
    <div class="echoes-hero">
        <p class="echoes-eyebrow">YOUR MUSIC, DECODED</p>
        <h1>
            Discover the <span>science</span><br>
            behind your sound.
        </h1>
        <p class="echoes-description">
            Explore your music through machine learning.
            Decode genres, uncover moods, discover similar songs
            and understand the unique DNA of every track.
        </p>
    </div>
    """, unsafe_allow_html=True)


    # ==========================================
    # EXPLORE ECHOES
    # ==========================================

    st.markdown("""
    <p style="color:#A78BFA; font-size:11px; font-weight:700;
    letter-spacing:3px;">
        YOUR MUSIC EXPERIENCE
    </p>

    <h2 style="color:#F5F3FF; font-size:28px; font-weight:800;
    margin-top:5px;">
        Explore Echoes
    </h2>

    <p style="color:#958AA8; font-size:14px;">
        Six ways to understand, explore and discover music.
    </p>
    """, unsafe_allow_html=True)

    # ==========================================
    # FEATURE DEFINITIONS
    # ==========================================

    features = [

        {
            "icon": "🎧",
            "name": "Analyse Music",
            "description": (
                "Discover the genre and hidden "
                "characteristics of your audio."
            ),
            "button": "Analyse a track",
            "page": "Analyse Music"
        },

        {
            "icon": "💫",
            "name": "Mood Studio",
            "description": (
                "Find songs that resonate with "
                "your current mood."
            ),
            "button": "Explore moods",
            "page": "Mood Studio"
        },

        {
            "icon": "🧬",
            "name": "Sound DNA",
            "description": (
                "Uncover the unique musical "
                "fingerprint of every track."
            ),
            "button": "Decode Sound DNA",
            "page": "Sound DNA"
        },

        {
            "icon": "🎵",
            "name": "Similar Songs",
            "description": (
                "Discover tracks with similar "
                "musical characteristics."
            ),
            "button": "Find similar songs",
            "page": "Similar Songs"
        },

        {
            "icon": "🌌",
            "name": "Explore Clusters",
            "description": (
                "Explore how machine learning "
                "groups music together."
            ),
            "button": "Explore clusters",
            "page": "Explore Clusters"
        },

        {
            "icon": "🌍",
            "name": "Language Explorer",
            "description": (
                "Discover music and explore songs "
                "across different languages."
            ),
            "button": "Explore languages",
            "page": "Language Explorer"
        }

    ]


    # ==========================================
    # FEATURE CARD GRID
    # ==========================================

    for row_start in range(0, len(features), 3):

        columns = st.columns(3, gap="medium")

        for column, feature in zip(
            columns,
            features[row_start:row_start + 3]
        ):

            with column:

                with st.container(border=True):

                    st.markdown(
                        f"""
                        <div style="
                            font-size: 30px;
                            margin-bottom: 14px;
                        ">
                            {feature["icon"]}
                        </div>

                        <div class="echoes-card-title">
                            {feature["name"]}
                        </div>

                        <div class="echoes-card-description">
                            {feature["description"]}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    st.markdown(
                        '<div class="echoes-home-button">',
                        unsafe_allow_html=True
                    )

                    st.button(
                        feature["button"],
                        key=f"home_{feature['page']}",
                        use_container_width=True,
                        on_click=lambda page=feature["page"]: (
                            st.session_state.update(
                                selected_page=page
                            )
                        )
                    )

                    st.markdown("</div>", unsafe_allow_html=True)


    # ==========================================
    # HOMEPAGE FOOTER MESSAGE
    # ==========================================

    st.markdown("""
    <div style="text-align:center; margin-top:50px;">
        <p style="color:#A78BFA; font-size:13px;
        font-weight:700; letter-spacing:3px;">
            ECHOES
        </p>
        <p style="color:#756985; font-size:12px;">
            Every song has a story. Discover yours.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# 10. GENRE CLASSIFICATION
# ==========================================

if selected_page == "Analyse Music":

    st.markdown("""
    <div style="padding: 10px 0 25px 0;">

        <p style="color:#A78BFA; font-size:12px;
                  font-weight:700; letter-spacing:3px;">
            MACHINE LEARNING
        </p>

        <h1 style="font-size:38px; font-weight:800;">
            🎧 Genre Intelligence
        </h1>

        <p style="color:#B9AECF; font-size:16px;">
            Upload a track and let Echoes uncover its musical identity.
        </p>

    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload your music",
        type=["mp3", "wav", "au"],
        key="genre_upload"
    )

    if uploaded_file is not None:

        st.audio(uploaded_file)

        if st.button(
            "Analyse My Music",
            type="primary"
        ):

            temp_path = None

            with st.spinner("Analysing your music..."):

                try:

                    suffix = os.path.splitext(
                        uploaded_file.name
                    )[1]

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=suffix
                    ) as temp_file:

                        temp_file.write(
                            uploaded_file.getvalue()
                        )

                        temp_path = temp_file.name

                    features = extract_audio_features(
                        temp_path
                    )

                    if len(features) != len(feature_names):
                        raise ValueError(
                            "Extracted feature count does not match model."
                        )

                    features_df = pd.DataFrame(
                        [features],
                        columns=feature_names
                    )

                    probabilities = model.predict_proba(
                        features_df
                    )[0]

                    predicted_genre = model.classes_[
                        np.argmax(probabilities)
                    ]

                    confidence = np.max(probabilities) * 100

                    st.success(
                        f"Predicted Genre: {predicted_genre.title()}"
                    )

                    st.metric(
                        "Highest Genre Probability",
                        f"{confidence:.2f}%"
                    )

                    results = pd.DataFrame({
                        "Genre": model.classes_,
                        "Probability (%)": probabilities * 100
                    })

                    results = results.sort_values(
                        "Probability (%)",
                        ascending=False
                    )

                    st.subheader(
                        "Genre Probability Breakdown"
                    )

                    st.bar_chart(
                        results.set_index("Genre")
                    )

                    st.dataframe(
                        results,
                        use_container_width=True,
                        hide_index=True
                    )

                except Exception as e:

                    st.error(
                        f"Could not analyse audio: {e}"
                    )

                finally:

                    if temp_path and os.path.exists(temp_path):
                        os.remove(temp_path)


# ==========================================
# 11. SIMILAR SONG RECOMMENDATION
# ==========================================


if selected_page == "Similar Songs":

    st.markdown("""
    <div style="padding: 10px 0 25px 0;">

        <p style="color:#A78BFA; font-size:12px;
                  font-weight:700; letter-spacing:3px;">
            INTELLIGENT RECOMMENDATIONS
        </p>

        <h1 style="font-size:38px; font-weight:800;">
            🎵 Discover Similar Sounds
        </h1>

        <p style="color:#B9AECF; font-size:16px;">
            Find tracks that share similar musical characteristics.
        </p>

    </div>
    """, unsafe_allow_html=True)

    similar_song_name = st.text_input(
        "Enter song name",
        key="similar_song"
    )

    similar_artist_name = st.text_input(
        "Artist name (optional)",
        key="similar_artist"
    )

    similar_count = st.slider(
        "Number of recommendations",
        min_value=5,
        max_value=20,
        value=10,
        key="similar_count"
    )

    selected_similar_languages = st.multiselect(
        "Filter recommendations by language",
        options=available_languages,
        default=[],
        placeholder="Choose one or more languages (empty = all)",
        key="similar_languages"
    )

    if st.button("Find Similar Songs"):

        if similar_song_name.strip():

            with st.spinner("Finding similar songs..."):

                try:

                    recommendations = recommend_similar_songs(
                    similar_song_name.strip(),
                    similar_artist_name.strip() or None,
                    similar_count,
                    selected_similar_languages
                )

                    if recommendations is None or recommendations.empty:

                        st.warning(
                            "Song not found. Try another song name."
                        )

                    else:

                        st.success(
                            "Here are your similar songs!"
                        )

                        st.dataframe(
                            recommendations,
                            use_container_width=True,
                            hide_index=True
                        )

                except Exception as e:

                    st.error(
                        f"Recommendation error: {e}"
                    )

        else:

            st.warning("Please enter a song name.")


# ==========================================
# 12. MOOD-BASED MUSIC RECOMMENDATION
# ==========================================

if selected_page == "Mood Studio":

    st.markdown("""
    <div style="padding: 10px 0 25px 0;">

        <p style="color:#A78BFA; font-size:12px;
                  font-weight:700; letter-spacing:3px;">
            MUSIC MEETS EMOTION
        </p>

        <h1 style="font-size:38px; font-weight:800;">
            💫 Music for Your Mood
        </h1>

        <p style="color:#B9AECF; font-size:16px;">
            Discover music that resonates with how you feel.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.write(
        "Tell Echoes how you feel, and discover "
        "music that matches your mood."
    )

    selected_mood = st.selectbox(
        "How are you feeling today?",
        list(MOOD_PROFILES.keys())
    )

    number_of_songs = st.slider(
        "Number of songs",
        min_value=5,
        max_value=20,
        value=10,
        key="mood_count"
    )

    selected_mood_languages = st.multiselect(
        "Filter playlist by language",
        options=available_languages,
        default=[],
        placeholder="Choose one or more languages (empty = all)",
        key="mood_languages"
    )


    if st.button("Recommend Songs for My Mood"):

        with st.spinner(
            f"Finding music for your {selected_mood.lower()} mood..."
        ):

            try:

                mood_recommendations = recommend_by_mood(
                    selected_mood,
                    number_of_songs,
                    selected_mood_languages
                )

                if mood_recommendations.empty:

                    st.warning(
                        "No songs found for the selected languages. "
                        "Try selecting more languages."
                    )

                else:

                    st.success(
                        f"Your {selected_mood} mood playlist is ready!"
                    )

                    st.dataframe(
                        mood_recommendations,
                        use_container_width=True,
                        hide_index=True
                    )

            except Exception as e:

                st.error(
                    f"Mood recommendation error: {e}"
                )


# ==========================================
# 13. SOUND DNA - MUSICAL PERSONALITY
# ==========================================


if selected_page == "Sound DNA":

    st.markdown("""
    <div style="padding: 10px 0 25px 0;">

        <p style="color:#A78BFA; font-size:12px;
                  font-weight:700; letter-spacing:3px;">
            THE SCIENCE OF SOUND
        </p>

        <h1 style="font-size:38px; font-weight:800;">
            🧬 Decode Your Sound DNA
        </h1>

        <p style="color:#B9AECF; font-size:16px;">
            Explore the unique acoustic fingerprint hidden inside every song.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.write(
        "Explore the musical personality of a song "
        "through its audio features."
    )

    sound_dna_song = st.text_input(
        "Enter a song name",
        key="sound_dna_song"
    )

    sound_dna_artist = st.text_input(
        "Artist name (optional)",
        key="sound_dna_artist"
    )

    if st.button("Explore Sound DNA"):

        if sound_dna_song.strip():

            song = find_song(
                sound_dna_song.strip(),
                sound_dna_artist.strip() or None
            )

            if song is None:

                st.warning(
                    "Song not found. Try another song name "
                    "or check the artist name."
                )

            else:

                st.success(
                    f"Sound DNA: {song[track_column]}"
                )

                st.write(
                    f"**Artist:** {song[artist_column]}"
                )

                sound_dna_chart = create_sound_dna_chart(song)

                st.plotly_chart(
                    sound_dna_chart,
                    use_container_width=True,
                    config={"displayModeBar": False}
                )

                st.subheader(
                    "🎵 Audio Feature Breakdown"
                )

                feature_col1, feature_col2, feature_col3 = st.columns(3)

                feature_col1.metric(
                    "Danceability",
                    f"{float(song['danceability']):.3f}"
                )

                feature_col2.metric(
                    "Energy",
                    f"{float(song['energy']):.3f}"
                )

                feature_col3.metric(
                    "Valence",
                    f"{float(song['valence']):.3f}"
                )

                feature_col4, feature_col5, feature_col6 = st.columns(3)

                feature_col4.metric(
                    "Acousticness",
                    f"{float(song['acousticness']):.3f}"
                )

                feature_col5.metric(
                    "Instrumentalness",
                    f"{float(song['instrumentalness']):.3f}"
                )

                feature_col6.metric(
                    "Tempo",
                    f"{float(song['tempo']):.1f} BPM"
                )

                st.subheader(
                    "Understanding Your Sound"
                )

                descriptions = {

                    "Danceability": (
                        "Indicates how suitable the track is for dancing."
                    ),

                    "Energy": (
                        "Represents the intensity and activity of the track."
                    ),

                    "Valence": (
                        "Describes the musical positivity conveyed by the track."
                    ),

                    "Acousticness": (
                        "Estimates how acoustic the track sounds."
                    ),

                    "Instrumentalness": (
                        "Estimates the likelihood that the track contains no vocals."
                    ),

                    "Tempo": (
                        "Represents the estimated speed of the track in BPM."
                    )
                }

                for feature_name, description in descriptions.items():

                    st.write(
                        f"**{feature_name}:** {description}"
                    )

                st.caption(
                    "Note: Tempo is normalised only for the radar chart. "
                    "Its original BPM value is shown above. "
                    "These features describe audio characteristics, "
                    "not a definitive judgement of a song's mood."
                )

        else:

            st.warning("Please enter a song name.")


# ==========================================
# 14. K-MEANS CLUSTER EXPLORER
# ==========================================


if selected_page == "Explore Clusters":

    st.markdown("""
    <div style="padding: 10px 0 25px 0;">

        <p style="color:#A78BFA; font-size:12px;
                  font-weight:700; letter-spacing:3px;">
            UNSUPERVISED MACHINE LEARNING
        </p>

        <h1 style="font-size:38px; font-weight:800;">
            🌌 Explore Music Universes
        </h1>

        <p style="color:#B9AECF; font-size:16px;">
            Discover hidden patterns and relationships between songs through clustering.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.write(
        "Discover groups of songs with similar audio "
        "characteristics using Echoes' K-Means clustering."
    )

    if "cluster" in spotify_df.columns:

        available_clusters = sorted(
            spotify_df["cluster"].dropna().unique()
        )

        st.subheader("📊 Cluster Overview")

        cluster_counts = (
            spotify_df["cluster"]
            .value_counts()
            .sort_index()
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Songs",
            f"{len(spotify_df):,}"
        )

        col2.metric(
            "Number of Clusters",
            len(available_clusters)
        )

        col3.metric(
            "Largest Cluster",
            f"{cluster_counts.max():,}"
        )

        st.subheader("Cluster Distribution")

        cluster_chart_data = (
            cluster_counts
            .rename_axis("Cluster")
            .reset_index(name="Number of Songs")
        )

        st.bar_chart(
            cluster_chart_data,
            x="Cluster",
            y="Number of Songs"
        )

        st.subheader("🔍 Explore an Individual Cluster")

        selected_cluster = st.selectbox(
            "Select a music cluster",
            available_clusters
        )

        cluster_data = spotify_df[
            spotify_df["cluster"] == selected_cluster
        ].copy()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Songs in Cluster",
            f"{len(cluster_data):,}"
        )

        col2.metric(
            "Average Energy",
            f"{cluster_data['energy'].mean():.3f}"
        )

        col3.metric(
            "Average Valence",
            f"{cluster_data['valence'].mean():.3f}"
        )

        st.subheader(
            "🎵 Cluster Audio Characteristics"
        )

        cluster_features = [
            "danceability",
            "energy",
            "valence",
            "acousticness",
            "instrumentalness",
            "tempo"
        ]

        cluster_summary = (
            cluster_data[cluster_features]
            .mean()
            .to_frame("Average Value")
            .round(3)
        )

        st.dataframe(
            cluster_summary,
            use_container_width=True
        )

        st.subheader(
            "🎶 Songs Belonging to This Cluster"
        )

        search_query = st.text_input(
            "Search songs or artists in this cluster",
            key="cluster_search"
        )

        filtered_cluster = cluster_data.copy()

        if search_query.strip():

            search_mask = (
                filtered_cluster[track_column]
                .astype(str)
                .str.contains(
                    search_query,
                    case=False,
                    na=False,
                    regex=False
                )
                |
                filtered_cluster[artist_column]
                .astype(str)
                .str.contains(
                    search_query,
                    case=False,
                    na=False,
                    regex=False
                )
            )

            filtered_cluster = filtered_cluster[search_mask]

        display_columns = [
            track_column,
            artist_column,
            "track_genre",
            "popularity"
        ]

        display_columns = [
            col for col in display_columns
            if col in filtered_cluster.columns
        ]

        st.caption(
            f"Showing up to 50 of {len(filtered_cluster):,} matching songs."
        )

        st.dataframe(
            filtered_cluster[display_columns].head(50),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "K-Means cluster information is unavailable."
        )


# ==========================================
# 15. LANGUAGE EXPLORER
# ==========================================

if selected_page == "Language Explorer":

    st.markdown("""
    <div style="padding: 10px 0 25px 0;">

        <p style="color:#A78BFA; font-size:12px;
                  font-weight:700; letter-spacing:3px;">
            MUSIC WITHOUT BORDERS
        </p>

        <h1 style="font-size:38px; font-weight:800;">
            🌍 Explore Music Languages
        </h1>

        <p style="color:#B9AECF; font-size:16px;">
            Travel across languages through music and discover songs from around the world.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.write(
        "Discover songs from different languages "
        "using Echoes' language detection system."
    )

    if language_explorer_df.empty:

        st.info("No language records are available yet.")

    else:

        # Language statistics
        language_counts = (
            language_explorer_df["language"]
            .fillna("Unknown")
            .value_counts()
            .sort_values(ascending=False)
        )

        total_songs = len(language_explorer_df)

        detected_languages = language_explorer_df[
            ~language_explorer_df["language"].isin(
                ["Unknown", "Instrumental"]
            )
        ]["language"].nunique()

        instrumental_count = (
            language_explorer_df["language"] == "Instrumental"
        ).sum()

        # Summary metrics
        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Songs with Records",
            f"{total_songs:,}"
        )

        col2.metric(
            "Languages Detected",
            detected_languages
        )

        col3.metric(
            "Instrumental Tracks",
            int(instrumental_count)
        )

        # Language distribution
        st.subheader("📊 Language Distribution")

        language_chart = (
            language_counts
            .rename_axis("Language")
            .reset_index(name="Number of Songs")
        )

        st.bar_chart(
            language_chart,
            x="Language",
            y="Number of Songs"
        )

        # Search by language
        st.subheader("🔎 Find Songs by Language")

        available_languages = sorted(
            language_explorer_df["language"]
            .fillna("Unknown")
            .unique()
            .tolist()
        )

        selected_language = st.selectbox(
            "Select a language",
            available_languages,
            key="language_selection"
        )

        filtered_songs = language_explorer_df[
            language_explorer_df["language"].fillna("Unknown")
            == selected_language
        ].copy()

        # Search by song or artist
        search_query = st.text_input(
            "Search by song or artist",
            key="language_search"
        )

        if search_query.strip():

            search_mask = (
                filtered_songs[track_column]
                .astype(str)
                .str.contains(
                    search_query,
                    case=False,
                    na=False,
                    regex=False
                )
                |
                filtered_songs[artist_column]
                .astype(str)
                .str.contains(
                    search_query,
                    case=False,
                    na=False,
                    regex=False
                )
            )

            filtered_songs = filtered_songs[search_mask]

        st.caption(
            f"Showing {len(filtered_songs):,} matching songs."
        )

        # Display results
        display_columns = [
            track_column,
            artist_column,
            "language",
            "status"
        ]

        if "track_genre" in filtered_songs.columns:
            display_columns.append("track_genre")

        if "popularity" in filtered_songs.columns:
            display_columns.append("popularity")

        st.dataframe(
            filtered_songs[display_columns].head(100),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "This feature currently covers only songs present in "
            "the language database, not the entire Spotify dataset. "
            "Unknown means lyrics were unavailable, too short, "
            "or no matching LRCLIB entry was found."
        )

# ==========================================
# 16. FOOTER
# ==========================================

st.divider()

st.caption(
    "Echoes | Music Intelligence & Recommendation System"
)
