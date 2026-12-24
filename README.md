# Echoes

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://manasviverma006-echoes-app-exxajc.streamlit.app/)

**Live Demo:** https://manasviverma006-echoes-app-exxajc.streamlit.app/

#  Echoes — AI-Powered Music Intelligence & Recommendation System

**Echoes** is a machine learning-based music intelligence platform that analyses musical characteristics, classifies songs by genre, discovers similarities between tracks, and recommends music based on the listener's selected mood.

The project combines **supervised learning, unsupervised learning, audio feature extraction, and content-based recommendation techniques** to create an interactive music discovery experience.

##  Key Features

- **Mood-Based Music Recommendation:** Discover songs based on moods such as Happy, Sad, Calm, Energetic, and Romantic using audio features like energy, valence, danceability, and acousticness.
- **Music Genre Classification:** Predict a song's genre using machine learning algorithms trained on extracted audio features.
- **Similar Song Recommendation:** Find tracks that share similar musical characteristics using cosine similarity and K-Nearest Neighbors.
- **Music Clustering:** Group songs with similar audio characteristics using the K-Means clustering algorithm.
- **Sound DNA:** Visualise the musical characteristics of a song through its audio feature profile.
- **Data Visualisation:** Explore music patterns and clusters using PCA and interactive charts.

##  Machine Learning Algorithms

| Algorithm / Technique | Application |
|---|---|
| Logistic Regression | Baseline genre classification |
| K-Nearest Neighbors (KNN) | Genre prediction and similar-song retrieval |
| Random Forest | Genre classification |
| Support Vector Machine (SVM) | Genre classification comparison |
| K-Means Clustering | Grouping similar songs |
| PCA | Visualising music clusters in 2D |
| Cosine Similarity | Ranking similar songs |
| StandardScaler | Feature scaling and preprocessing |

##  Tech Stack

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Audio Processing:** Librosa
- **Visualisation:** Matplotlib, Seaborn, Plotly
- **Web Application:** Streamlit
- **Model Persistence:** Joblib

##  Datasets

The project uses publicly available music datasets:

- **Spotify Tracks Dataset:** For mood-based recommendations, song similarity, and clustering.
- **GTZAN Music Genre Dataset:** For audio analysis and music genre classification.
- **DEAM Dataset (Optional):** For exploring music emotion recognition using valence and arousal annotations.

##  How It Works

1. Collect music datasets and preprocess the available data.
2. Extract or select relevant musical features.
3. Train machine learning models for genre classification.
4. Apply K-Means clustering to discover groups of similar songs.
5. Use cosine similarity to identify tracks with similar audio characteristics.
6. Map user-selected moods to target audio-feature profiles.
7. Display recommendations, predictions, and visualisations through an interactive Streamlit application.

##  Project Objectives

- Explore how machine learning can be applied to music analysis.
- Understand the relationship between audio features and music genres.
- Build a content-based music recommendation system.
- Apply both supervised and unsupervised machine learning techniques.
- Create an interactive platform that makes music discovery more personalised.

##  Project Status

**In Development**

Echoes is being developed as a beginner-friendly, two-person machine learning project, with the goal of building a functional and interactive music intelligence platform.

---

*Discover the patterns behind every beat. Find the music that matches your mood. Welcome to Echoes.* 🎧
