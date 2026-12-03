"""Conservative solo-song checks shared by download and dataset preparation."""

import re
import unicodedata


def normalize_name(value):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", value).casefold())


def artist_aliases(name, extra=()):
    names = [name, re.sub(r"\([^)]*\)", "", name), *re.findall(r"\(([^)]+)\)", name), *extra]
    return {normalize_name(value) for value in names if isinstance(value, str) and value.strip()}


def rejection_reason(song, artist_id, lyrics=None, aliases=(), include_collabs=False):
    primary = song.get("primary_artist") or {}
    if primary.get("id") is not None and primary["id"] != artist_id:
        return "other_primary_artist"
    if not include_collabs:
        if any(a.get("id") != artist_id for a in song.get("primary_artists", [])):
            return "multiple_primary_artists"
        if song.get("featured_artists"):
            return "featured_artists"
        if re.search(r"\b(?:feat\.?|ft\.?)\s|при участии", song.get("title", ""), re.I):
            return "guest_in_title"
    if song.get("lyrics_state") not in (None, "complete"):
        return "incomplete_lyrics"
    if re.search(r"\bsnippet\b|\bсниппет\b", song.get("title", ""), re.I):
        return "snippet"
    if song.get("instrumental"):
        return "instrumental"
    if re.search(r"track\s?list|album art|liner notes|booklet|setlist", song.get("title", ""), re.I):
        return "not_a_song"
    if lyrics is None:
        return None
    if not lyrics.strip():
        return "empty_lyrics"
    if re.search(r"\[(?:Текст из отрывка|Текст из сниппета|Snippet)\b", lyrics, re.I):
        return "snippet"
    if not include_collabs:
        allowed = set(aliases) | artist_aliases(primary.get("name", ""))
        for header in re.findall(r"(?m)^\s*\[([^\]\n]+)\]", lyrics):
            if ":" not in header:
                continue
            section, speakers = header.split(":", 1)
            # A part name such as [Часть I: Название] is not a vocalist credit.
            if not re.match(
                r"(?:куплет|припев|интро|аутро|бридж|предприпев|пост[- ]?припев|"
                r"переход|хук|рефрен|интерлюдия|скит|verse|chorus|intro|outro|"
                r"bridge|hook|pre[- ]?chorus|post[- ]?chorus|refrain|interlude|skit)\b",
                section, re.I,
            ):
                continue
            names = re.split(r"\s*(?:&|,|;|/)\s*|\s+(?:и|and|x|feat\.?|ft\.?|with)\s+",
                             speakers.strip(), flags=re.I)
            unknown = [name.strip() for name in names
                       if name.strip() and normalize_name(name) not in allowed]
            if unknown:
                return "guest_or_unknown_speaker: " + ", ".join(unknown)
    return None


def lyrics_fingerprint(lyrics):
    lyrics = re.sub(r"(?m)^\s*\[[^\]\n]+\]\s*$", "", lyrics)
    lyrics = re.sub(r"(?m)^You might also like$|\d*Embed$", "", lyrics)
    return " ".join(unicodedata.normalize("NFC", lyrics).casefold().split())
