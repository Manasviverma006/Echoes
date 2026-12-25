
from lingua import Language, LanguageDetectorBuilder

# Use all languages supported by Lingua
detector = LanguageDetectorBuilder.from_all_languages().build()


def detect_language(text):

    if not text or not text.strip():
        return "Unknown"

    # Check whether lyrics contain Devanagari script
    has_devanagari = any(
        '\u0900' <= char <= '\u097F'
        for char in text
    )

    if has_devanagari:
        return "Hindi"

    detected = detector.detect_language_of(text)

    if detected is None:
        return "Unknown"

    return detected.name.title()
    

if __name__ == "__main__":
    sample_lyrics = [
        "I love listening to music every day.",
        "मुझे संगीत सुनना बहुत पसंद है।",
        "오늘은 정말 좋은 날이에요.",
        "Me encanta escuchar música.",
        "Je voudrais écouter de la musique.",
        "今日はとてもいい天気です。",
        "Ich liebe Musik."
    ]

    for lyrics in sample_lyrics:
        print("Lyrics:", lyrics)
        print("Language:", detect_language(lyrics))
        print("-" * 40)