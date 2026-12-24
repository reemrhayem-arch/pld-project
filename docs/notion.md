# 1. Team page
Members / IDs / roles: [fill] — Project 1 — Platform: Facebook (Al Jadeed)
# 2. Task board (Kanban: To do / Doing / Done; add owner and due date)
Scraping · Cleaning · Sentiment+NER · YOLO · Whisper · Repo+README · Report · Presentation
# 3. Meeting notes
[date — who attended — decisions — next steps]
# 4. Data log
| Actor | Date | Records |
| apify/facebook-comments-scraper | 2026-12-24 | 1477 comments |
| apify/facebook-posts-scraper | 2026-12-24 | 30 images |
| yt-dlp (not Apify) | 2026-12-24 | 6 audio tracks |
# 5. Model log
| Model | Parameters | Reason |
| camelbert-da-sentiment | batch 16, max 512 | trained for dialectal Arabic sentiment |
| hatmimoha/arabic-ner | aggregation=first | Arabic BERT, has PER/LOC/ORG |
| yolo11m.pt | conf 0.25 | pretrained, good speed/accuracy balance |
| faster-whisper small | ar, int8, CPU | runs on a laptop |
# 6. Results
Repository link: [fill] + main figures and tables
