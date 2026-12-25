# PROJECT 1 – FACEBOOK (AL JADEED)

## 1. TEAM PAGE

*Reem Rhayem (10659):* Data collection, Data cleaning, Image processing

*Rana Elhajj (10681):* Text analysis (Sentiment Analysis + NER), Whisper, Model comparison, Demo

*Both:* GitHub, Report, Presentation

Project: Project 1
Platform: Facebook (Al Jadeed)

## 2. TASK BOARD (Kanban)

| Task | Status | Owner | Due date |
|---|---|---|---|
| Scraping | Done | Reem | [23/12/2026] |
| Cleaning | Done | Reem | [23/12/2026] |
| Sentiment + NER | Done | Rana | [24/12/2026] |
| YOLO + classes | Done | Reem | [24/12/2026] |
| Whisper | Done | Rana | [24/12/2026] |
| Repo + README | Done | Reem, Rana | [24/12/2026] |
| Report | Doing | Reem, Rana | [24/12/2026] |
| Presentation + demo | To do | Reem, Rana | 07/01/2027 |

## 3. MEETING NOTES

Date: 24/12/2026
Attendees: Reem Rhayem and Rana Elhajj

Decisions:
- Collect data using Apify from Python.
- Use Arabic BERT for sentiment analysis.
- Use YOLO for image object detection.
- Use Whisper for Arabic speech transcription.

Next Steps:
- Rehearse the presentation.
- Test the live demo.

## 4. DATA LOG

| Source / Actor | Date | Records |
|---|---|---|
| apify/facebook-comments-scraper | 24/12/2026 | 1,477 comments from 37 posts |
| apify/facebook-posts-scraper | 24/12/2026 | 30 images downloaded |
| YOLO processing | 24/12/2026 | 29 images processed, 11 kept, 33 objects retained |
| yt-dlp (not Apify) | 24/12/2026 | 5 audio tracks, 15.7 minutes total |

Data Cleaning:
- 1 duplicate image removed manually.
- 1,451 comments retained after cleaning.
- 26 comments removed:
  - 16 empty, URL-only or emoji-only comments.
  - 10 duplicate comments.

## 5. MODEL LOG

| Model | Parameters | Reason |
|---|---|---|
| CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment | Batch size 16, Max length 512 | Main dialectal Arabic sentiment analysis |
| CAMeL-Lab/bert-base-arabic-camelbert-msa-sentiment | Batch size 16, Max length 512 | Sentiment model comparison |
| hatmimoha/arabic-ner | Aggregation = first | Arabic Named Entity Recognition (PER, LOC, ORG) |
| YOLO11m (yolo11m.pt) | Confidence = 0.25 | Object detection |
| faster-whisper small | Language = ar, int8, CPU | Arabic speech transcription |

Prompts: None (no LLM used in Project 1).

## 6. RESULTS

### 6.1 Sentiment analysis
- Total cleaned comments: 1,451.
- Negative: 883 (60.9%).
- Positive: 354 (24.4%).
- Neutral: 214 (14.7%).

### 6.2 Named Entity Recognition (NER)
- PER (Persons): 358 mentions.
- LOC (Locations): 299 mentions.
- ORG (Organizations): 186 mentions.
- Total: 843 entity mentions.

### 6.3 YOLO object detection
- Images downloaded: 30.
- Duplicate images removed manually: 1.
- Images processed: 29.
- Images kept (at least 3 distinct objects): 11.
- Objects retained: 33.
- Maximum: 3 objects per image.
- Each detected object includes three attributes: color, size, position.

### 6.4 Whisper speech recognition
- Audio tracks: 5.
- Total duration: 15.7 minutes.
- Five transcripts generated.
- Model: faster-whisper small.
- Language: Arabic (ar).
- Device: CPU.
- Quantization: int8.

### 6.5 Transcript analysis
- Total text chunks analysed: 20.
- Negative: 17.
- Neutral: 3.

### 6.6 Model comparison
- Agreement: 75.7%.
- Cohen's Kappa: 0.555.
- Interpretation: Moderate agreement.
- No manually labelled gold dataset was available.

### 6.7 GitHub repository
https://github.com/reemrhayem-arch/pld-project
