# 1. Team page
- Reem Rhayem (10659): data, cleaning, images
- Rana Elhajj (10681): text (sentiment + NER), Whisper, comparison, demo
- Both: Git, report, presentation
- Project 1 | Platform: Facebook (Al Jadeed)

# 2. Task board
| Task | Status | Owner | Due date |
|---|---|---|---|
| Scraping | Done | Reem | 24/12/2026 |
| Cleaning | Done | Reem | 24/12/2026 |
| YOLO + classes | Done | Reem | 24/12/2026 |
| Sentiment + NER | Done | Rana | 24/12/2026 |
| Whisper | Done | Rana | 24/12/2026 |
| Model comparison | Done | Rana | 24/12/2026 |
| Streamlit demo | Done | Rana | 24/12/2026 |
| Repo + README | Done | Reem, Rana | 25/12/2026 |
| Report | Done | Reem, Rana | 25/12/2026 |
| Presentation + demo | To do | Reem, Rana | 07/01/2027 |

# 3. Meeting notes
24/12/2026, Reem and Rana.
Decisions: collect data with Apify from Python; use Arabic BERT, YOLO and Whisper.
Next steps: presentation and demo.

# 4. Data log
| Actor | Date | Records |
|---|---|---|
| apify/facebook-comments-scraper | 24/12/2026 | 1477 comments |
| apify/facebook-posts-scraper | 24/12/2026 | 30 images |
| yt-dlp (not Apify) | 24/12/2026 | 5 audio tracks |


# 5. Model log
| Model | Parameters | Reason |
|---|---|---|
| CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment | batch 16, max 512 | main sentiment model, dialectal Arabic |
| CAMeL-Lab/bert-base-arabic-camelbert-msa-sentiment | batch 16, max 512 | comparison only, Modern Standard Arabic |
| hatmimoha/arabic-ner | aggregation=first | Arabic PER/LOC/ORG |
| yolo11m.pt | conf 0.25 | speed/accuracy balance |
| faster-whisper small | language ar, int8, CPU | runs on a laptop |

Prompts: none (Project 1 uses no LLM)
# 6. Results
Repository link: https://github.com/reemrhayem-arch/pld-project
- Comments: 1477 collected, 1451 after cleaning
- Sentiment: 883 negative (60.9%), 354 positive (24.4%), 214 neutral (14.7%)
- Images: 30 downloaded, 11 kept, 3 objects each
- Audio: 5 tracks, 15.7 minutes
- Model comparison: 75.7% agreement, kappa 0.555
