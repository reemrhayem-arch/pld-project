"""Data acquisition with Apify (comments, images, audio)."""
import logging
import os
import re
import subprocess
import tempfile
import wave
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

log = logging.getLogger(__name__)


class ApifyScraper:
    """Scrapes public Facebook content and stores it under data/."""

    def __init__(self, data_dir: Path = Path("data"), page_url: str = "https://www.facebook.com/aljadeedtv.news") -> None:
        from apify_client import ApifyClient
        load_dotenv()
        self.client = ApifyClient(os.environ["APIFY_TOKEN"])
        self.data_dir = data_dir
        self.page_url = page_url

    def _run(self, actor: str, run_input: dict) -> list[dict]:
        run = self.client.actor(actor).call(run_input=run_input)
        return list(self.client.dataset(run["defaultDatasetId"]).iterate_items())

    def scrape_comments(self, limit_per_post: int = 40) -> None:
        """Scrape comments of the posts in data/post_urls.txt and anonymise authors."""
        urls = (self.data_dir / "post_urls.txt").read_text(encoding="utf-8").split()
        items = self._run("apify/facebook-comments-scraper",
                          {"startUrls": [{"url": u} for u in urls], "resultsLimit": limit_per_post})
        names = {str(i.get("profileName") or "").strip() for i in items}
        names = sorted((n for n in names if " " in n), key=len, reverse=True)
        users: dict[str, str] = {}
        rows = []
        for item in items:
            text = item.get("text")
            if not text:
                continue
            for name in names:
                text = text.replace(name, "[USER]")
            author = item.get("profileId") or item.get("profileName")
            rows.append({"comment_id": item.get("id"), "post_id": item.get("inputUrl"),
                         "user_id": users.setdefault(author, f"user_{len(users) + 1:03d}"),
                         "date": item.get("date"), "likes": item.get("likesCount"), "text": text})
        df = pd.DataFrame(rows).drop_duplicates("comment_id")
        df.to_csv(self.data_dir / "comments.csv", index=False, encoding="utf-8-sig")
        log.info("Saved %d comments", len(df))

    def scrape_images(self, max_images: int = 30) -> None:
        """Download post images into data/images_all/."""
        out = self.data_dir / "images_all"
        out.mkdir(parents=True, exist_ok=True)
        posts = self._run("apify/facebook-posts-scraper",
                          {"startUrls": [{"url": self.page_url}], "resultsLimit": 60})
        count = 0
        for post in posts:
            for media in post.get("media") or []:
                link = (media.get("photo_image") or {}).get("uri") or media.get("thumbnail")
                if link and count < max_images:
                    response = requests.get(link, timeout=30)
                    if response.ok:
                        count += 1
                        (out / f"image{count}.jpg").write_bytes(response.content)
        log.info("Saved %d images", count)

    def scrape_audio(self, max_tracks: int = 6) -> None:
        """Extract 16 kHz mono audio (30 s to 5 min) from the scraped posts."""
        import imageio_ffmpeg
        import yt_dlp
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        out = self.data_dir / "audio"
        out.mkdir(parents=True, exist_ok=True)
        urls = pd.read_csv(self.data_dir / "comments.csv")["post_id"].dropna().unique()
        count = 0
        for url in urls:
            if count == max_tracks:
                break
            if not re.match(r"https?://", url):
                continue
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    options = {"format": "bestaudio/best", "outtmpl": f"{tmp}/temp.%(ext)s",
                               "ffmpeg_location": ffmpeg}
                    with yt_dlp.YoutubeDL(options) as ydl:
                        ydl.download([url])
                    source = next(Path(tmp).glob("temp.*"))
                    target = out / f"track{count + 1}.wav"
                    subprocess.run([ffmpeg, "-y", "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
                                    str(target)], check=True, capture_output=True)
                    with wave.open(str(target)) as wav:
                        seconds = wav.getnframes() / wav.getframerate()
                    if 30 <= seconds <= 300:
                        count += 1
                    else:
                        target.unlink()
                except Exception as error:  # a failed video must not stop the run
                    log.warning("Skipped %s: %s", url, error)
        log.info("Saved %d tracks", count)
