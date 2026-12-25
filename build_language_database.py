
import pandas as pd
import requests
import time
import os

from language_detector import detect_language

DATASET_PATH = "datasets/Spotify/echoes_clustered.csv"
DATABASE_PATH = "language_database.csv"

BATCH_SIZE = 50
DELAY = 1.0

API_URL = "https://lrclib.net/api/get"
HEADERS = {
    "User-Agent": "Echoes/1.0 (Music Discovery Project)"
}

# Load Spotify dataset
df = pd.read_csv(DATASET_PATH)

# Load existing database
if os.path.exists(DATABASE_PATH):
    database = pd.read_csv(DATABASE_PATH)
else:
    database = pd.DataFrame(columns=[
        "track_id", "track_name", "artists", "language", "status"
    ])

# Also reuse the earlier 20-song test
if os.path.exists("echoes_language_test.csv"):
    previous = pd.read_csv("echoes_language_test.csv")
    database = pd.concat([database, previous], ignore_index=True)

database = database.drop_duplicates(
    subset="track_id", keep="last"
)

# Only completed results should be skipped
completed_statuses = [
    "Lyrics found",
    "Instrumental",
    "No match found",
    "Lyrics unavailable or too short"
]

completed_ids = set(
    database.loc[
        database["status"].isin(completed_statuses),
        "track_id"
    ].astype(str)
)

# Select songs not yet processed
remaining = df[
    ~df["track_id"].astype(str).isin(completed_ids)
]

batch = remaining.head(BATCH_SIZE)

print("\nECHOES LANGUAGE DATABASE")
print("------------------------")
print("Existing records:", len(database))
print("Remaining songs:", len(remaining))
print("This batch:", len(batch))
print()

processed = 0

for _, song in batch.iterrows():

    track_id = str(song["track_id"])
    track = song["track_name"]
    artist = song["artists"]

    print("Checking:", track, "-", artist)

    params = {
        "track_name": track,
        "artist_name": artist,
        "album_name": song["album_name"],
        "duration": round(song["duration_ms"] / 1000)
    }

    try:
        response = requests.get(
            API_URL,
            params=params,
            headers=HEADERS,
            timeout=20
        )

        if response.status_code == 200:
            data = response.json()
            lyrics = data.get("plainLyrics")

            if data.get("instrumental"):
                language = "Instrumental"
                status = "Instrumental"

            elif lyrics and len(lyrics.strip()) >= 50:
                language = detect_language(lyrics)
                status = "Lyrics found"

            else:
                language = "Unknown"
                status = "Lyrics unavailable or too short"

        elif response.status_code == 404:
            language = "Unknown"
            status = "No match found"

        elif response.status_code == 429:
            print("Rate limit reached. Stopping batch.")
            break

        else:
            print("API error:", response.status_code)
            continue

        new_record = pd.DataFrame([{
            "track_id": track_id,
            "track_name": track,
            "artists": artist,
            "language": language,
            "status": status
        }])

        database = pd.concat(
            [database, new_record],
            ignore_index=True
        )

        database = database.drop_duplicates(
            subset="track_id", keep="last"
        )

        # Save after EVERY successful API response
        database.to_csv(DATABASE_PATH, index=False)

        processed += 1

        print("Detected:", language)
        print("Progress:", processed, "/", len(batch))
        print("-" * 35)

        time.sleep(DELAY)

    except requests.RequestException as error:
        print("Request failed:", error)
        continue

print("\nBATCH COMPLETED")
print("New songs processed:", processed)
print("Total database records:", len(database))
print("\nLanguage Summary:")
print(database["language"].value_counts())
print("\nSaved to:", DATABASE_PATH)
