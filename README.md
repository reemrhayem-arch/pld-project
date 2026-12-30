# PLDS Project 1: Specialised Models Pipeline

Team: Reem Rhayem (10659), Rana Elhajj (10681). Instructor: Dr. Hussein Hazimeh, 2026–2027.
## Project Repository

GitHub Repository: https://github.com/reemrhayem-arch/pld-project

Arabic/Lebanese news content from the public Al Jadeed Facebook page: comments (AraBERT-family
sentiment + NER), images (YOLO + Python classes) and speech (Whisper). Python >= 3.12.

## Setup
    python -m venv .venv
    .venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt
    copy .env.example .env        # only needed for scraping

## Run
    python -m src.run_pipeline                        # clean, text, vision, transcripts
    python -m src.run_pipeline --steps speech         # Whisper
    python -m src.run_pipeline --steps scrape         # overwrites data/ and uses Apify credit

    python -m src.run_pipeline --steps compare       # second sentiment model (bonus)
    streamlit run app.py                             # demo (bonus)

## Models
- Sentiment: CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment (dialectal Arabic BERT)
- NER: hatmimoha/arabic-ner (PER, LOC, ORG kept)
- Detection: yolo11m.pt
- Speech: faster-whisper small, language forced to `ar`

## Outputs
`outputs/`: comments_clean.csv, text_results.csv, figures/, tables/, image_objects.json,
annotated/, transcripts/, transcripts.csv, transcript_results.csv, run_info.json

## Data notes
Authors are replaced by user_001, ... Mentions of commenters are replaced by [USER] (not exhaustive; a manual pass was also applied to the saved data, so re-scraping needs a new check).
`data/post_urls.txt` lists the posts that returned comments.

## AI assistance
AI assistants (Claude) were used to help write and organise code and documentation.
Every member has reviewed and can explain the code.
