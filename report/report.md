# Specialised Models Pipeline for Lebanese Social Media Content
Programming Languages for Data Science, Dr. Hussein Hazimeh, 2026–2027
Team: [names, IDs]

## 1. Introduction
Goal: scrape Arabic/Lebanese content and analyse text, images and speech with one specialised model per modality.

## 2. Data
Source: public Al Jadeed Facebook page, scraped with apify-client.
- Comments: 1477 from 37 posts, 1357 anonymised users; 1451 after cleaning.
- Images: 30 downloaded, 12 kept (at least three distinct objects).
- Audio: 6 tracks, 16 kHz mono, about 16 minutes in total.

Cleaning: 16 empty/URL/emoji-only and 10 duplicate comments removed; diacritics and tatweel removed,
alef and ya forms unified, repeated characters reduced.
Ethics: public content only, keys in .env, user names anonymised.

## 3. Method and architecture
Apify -> data/ -> {cleaning -> sentiment + NER, YOLO -> Python classes, Whisper -> .txt} -> outputs/
[Explain why each model was chosen.]

## 4. Implementation
ApifyScraper, TextCleaner, TextAnalyzer, ImageAnalyzer, DetectedObject (+ subclasses created with type()),
SpeechTranscriber. CLI: src/run_pipeline.py. Seeds fixed; versions in outputs/run_info.json.
Attributes: dominant HSV colour; size = relative box area (<5% small, <25% medium, else large);
position = thirds of the image width.

## 5. Results
### 5.1 Sentiment and NER
[Insert sentiment figure, counts, top 10 PER/LOC/ORG, 5 correct and 5 wrong examples.]
### 5.2 Images
[Insert 3-4 annotated images and a table of classes.]
### 5.3 Speech
[Insert transcripts.csv and examples of good and bad output.]

## 6. Limitations
- No manual gold set, so model quality is judged by inspection only.
- Sarcasm, dialect and Arabizi are likely to be hard for the text models.
- YOLO uses general COCO classes; some detections look wrong (e.g. a wall picture labelled TV).
- Colour is computed on the whole box, background included.
- Whisper small makes errors on dialect; a 30 s track produced only a generic phrase, likely a hallucination.

## 7. Contributions
[Each member: what she did, matching Git and Notion.]

## 8. AI assistance
AI assistants (Claude) were used to help write code and documentation.
