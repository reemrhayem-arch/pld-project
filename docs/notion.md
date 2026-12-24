# 1. Team page
Members: Reem Rhayem (10659), Rana Elhajj (10681). Roles: Reem: data, cleaning, images. Rana: AraBERT, Whisper, comparison, demo. Both: Git, report, presentation.
# 2. Task board (Kanban: To do / Doing / Done)
| Task | Status | Owner | Due date |
|---|---|---|---|
| Scraping | Done | [fill] | [fill] |
| Cleaning | Done | [fill] | [fill] |
| Sentiment + NER | Done | [fill] | [fill] |
| YOLO + classes | Done | [fill] | [fill] |
| Whisper | Done | [fill] | [fill] |
| Repo + README | To do | [fill] | [fill] |
| Report (names, contributions) | Doing | [fill] | [fill] |
| Presentation + demo | To do | [fill] | [fill] |

# 3. Meeting notes
[date — who attended — decisions — next steps]
# 4. Data log
| Actor | Date | Records |
| apify/facebook-comments-scraper | 2026-12-24 | 1477 comments |
| apify/facebook-posts-scraper | 2026-12-24 | 30 images |
| yt-dlp (not Apify) | 2026-12-24 | 5 audio tracks |
# 5. Model log
| Model | Parameters | Reason |
| camelbert-da-sentiment | batch 16, max 512 | trained for dialectal Arabic sentiment |
| hatmimoha/arabic-ner | aggregation=first | Arabic BERT, has PER/LOC/ORG |
| yolo11m.pt | conf 0.25 | pretrained, good speed/accuracy balance |
| faster-whisper small | ar, int8, CPU | runs on a laptop |
# 6. Results
Repository link: [fill]

- Comments: 1477 collected, 1451 after cleaning
- Sentiment: 883 negative (60.9%), 354 positive (24.4%), 214 neutral (14.7%)
- Images: 30 downloaded, 11 kept, 3 objects each
- Audio: 5 tracks, 15.7 minutes, transcribed
- Second sentiment model: 75.7% agreement, Cohen's kappa 0.555

Figures to upload: outputs/figures/sentiment_distribution.png, outputs/figures/model_comparison.png
