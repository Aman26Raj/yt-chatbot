

import re
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import (
    CouldNotRetrieveTranscript,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)

from config import TRANSCRIPT_LANGUAGES

VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


class TranscriptError(Exception):
    """A transcript problem, with a message that is safe to show to the user."""


def extract_video_id(url_or_id: str) -> str:
    """Return the 11-character video ID from a YouTube URL (or a bare ID)."""
    text = url_or_id.strip()
    if VIDEO_ID_PATTERN.match(text):
        return text

    
    if "://" not in text:
        text = "https://" + text
    parsed = urlparse(text)
    host = (parsed.hostname or "").lower()
    parts = [part for part in parsed.path.split("/") if part]

    video_id = ""
    if host == "youtu.be":
        video_id = parts[0] if parts else ""
    elif host == "youtube.com" or host.endswith(".youtube.com"):
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [""])[0]
        elif len(parts) >= 2 and parts[0] in ("shorts", "embed", "live"):
            video_id = parts[1]

    if not VIDEO_ID_PATTERN.match(video_id):
        raise TranscriptError("That doesn't look like a YouTube video link.")
    return video_id


def get_transcript(video_id: str) -> str:
    """Download the transcript and join it into one string."""
    try:
        ytt_api = YouTubeTranscriptApi()
        fetched = ytt_api.fetch(video_id, languages=TRANSCRIPT_LANGUAGES)
        transcript = " ".join(chunk["text"] for chunk in fetched.to_raw_data())

    except TranscriptsDisabled as error:
        raise TranscriptError("No captions available for this video.") from error
    except NoTranscriptFound as error:
        raise TranscriptError("This video has no English transcript.") from error
    except VideoUnavailable as error:
        raise TranscriptError("This video is unavailable.") from error
    except RequestBlocked as error: 
        raise TranscriptError(
            "YouTube is blocking transcript requests from your network. "
            "Wait a while, or try a different network."
        ) from error
    except CouldNotRetrieveTranscript as error: 
        raise TranscriptError(
            "YouTube did not return a transcript for this video."
        ) from error
    except Exception as error:  
        raise TranscriptError(
            "Could not reach YouTube. Check your internet connection and try again."
        ) from error

    if not transcript.strip():
        raise TranscriptError("The transcript for this video is empty.")
    return transcript
