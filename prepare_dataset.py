"""Build readable four-field song datasets from the local Genius downloads."""

import argparse
from collections import defaultdict
from datetime import date
import html
import json
from pathlib import Path
import re
import unicodedata

from storage import save_record
from song_filters import artist_aliases, rejection_reason


SECTION = re.compile(r"^\[([^\[\]]+)\]$")
CAPTION = re.compile(r"^\[(?:текст (?:песни|трека)|lyrics\b).*\]$", re.IGNORECASE)
UI_LINE = re.compile(r"^(?:You might also like|Embed|\d+Embed)$", re.IGNORECASE)


def split_sections(lyrics):
    """Yield each Genius section with its original heading and line breaks."""
    heading, lines = '', []
    for line in lyrics.splitlines():
        match = SECTION.fullmatch(line.strip())
        if match:
            if lines:
                yield heading, '\n'.join(lines)
            heading, lines = match[1], []
        elif line.strip():
            lines.append(line)
    if lines:
        yield heading, '\n'.join(lines)


def clean_text(lyrics, title=""):
    """Preserve lyrics and line breaks; remove UI and section speaker labels."""
    lyrics = unicodedata.normalize("NFC", html.unescape(lyrics))
    lyrics = lyrics.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for line in lyrics.splitlines():
        line = line.replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")
        line = re.sub(r"[\t ]+", " ", line).strip()
        if CAPTION.fullmatch(line) or UI_LINE.fullmatch(line):
            continue
        if title and line.casefold() == f"{title} Lyrics".casefold():
            continue
        # Older Genius pages attach an Embed widget counter to the last line.
        line = re.sub(r"\d+Embed$", "", line).rstrip()
        section = SECTION.fullmatch(line)
        if section:
            line = "[" + section[1].split(":", 1)[0].strip() + "]"
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def lyrics_without_headers(text):
    """Lyrics without section headings, for duplicate detection and statistics."""
    lines = [line for line in text.splitlines() if not SECTION.fullmatch(line)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def description_plain(song):
    """Use Genius's plain description; absent descriptions remain null."""
    description = song.get("description")
    value = description.get("plain") if isinstance(description, dict) else None
    if not isinstance(value, str) or value.strip() in ("", "?"):
        return None
    return value.strip()


def release_date(song):
    """Keep known date precision; never substitute collection date for release date."""
    value = song.get("release_date")
    if value:
        try:
            parts = str(value).split("-")
            if not re.fullmatch(r"\d{4}(?:-\d{2}){0,2}", str(value)):
                return None
            date(int(parts[0]), int(parts[1]) if len(parts) > 1 else 1,
                 int(parts[2]) if len(parts) > 2 else 1)
            return str(value)
        except ValueError:
            return None
    parts = song.get("release_date_components") or {}
    year, month, day = parts.get("year"), parts.get("month"), parts.get("day")
    if year is None:
        return None
    try:
        date(year, month if month is not None else 1, day if day is not None else 1)
        if month is None:
            return f"{year:04d}"
        if day is None:
            return f"{year:04d}-{month:02d}"
        return f"{year:04d}-{month:02d}-{day:02d}"
    except (TypeError, ValueError):
        return None


def export_text_views(records, folder):
    """Refresh readable text files and archive files excluded by the new filter."""
    folder.mkdir(parents=True, exist_ok=True)
    desired, used = {}, set()
    for record in records:
        stem = re.sub(r'[/\\:\x00-\x1f]', "_", record["title"]).strip(" .") or "song"
        while len(stem.encode("utf-8")) > 180:
            stem = stem[:-1]
        name, index = stem + ".txt", 2
        while name.casefold() in used:
            name = f"{stem} ({index}).txt"
            index += 1
        used.add(name.casefold())
        desired[name] = record["text"]
    for old_path in folder.glob("*.txt"):
        if old_path.name not in desired:
            archive = folder.parent.parent / "texts_excluded" / folder.name
            archive.mkdir(parents=True, exist_ok=True)
            destination = archive / old_path.name
            index = 2
            while destination.exists():
                destination = archive / f"{old_path.stem} ({index}).txt"
                index += 1
            old_path.replace(destination)
    for name, text in desired.items():
        (folder / name).write_text(text + "\n", encoding="utf-8")


def prepare_dataset(input_dir, output_dir, include_collabs=False):
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    paths = sorted(input_dir.glob("*/*.json"))
    if not paths:
        raise ValueError(f"Нет исходных песен в {input_dir}")
    grouped = defaultdict(list)
    fingerprints = defaultdict(set)
    report = {"input_songs": len(paths), "saved_songs": 0, "artists": {}}
    owners = defaultdict(set)
    for path in paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        artist_id, artist_name = str(raw["artist_id"]), raw["artist_name"]
        stats = report["artists"].setdefault(artist_id, {
            "name": artist_name, "input_songs": 0, "saved_songs": 0,
            "empty_skipped": 0, "duplicates_skipped": 0, "missing_dates": 0,
            "missing_descriptions": 0,
            "solo_filter_skipped": [],
            "lyric_lines": 0, "words": 0, "flagged_titles": [],
        })
        stats["input_songs"] += 1
        song = raw["song"]
        reason = rejection_reason(
            song, raw["artist_id"], raw["lyrics"],
            artist_aliases(artist_name, raw.get("artist_aliases", [])), include_collabs,
        )
        if reason:
            stats["solo_filter_skipped"].append({"title": song["title"], "reason": reason})
            continue
        text = clean_text(raw["lyrics"], song["title"])
        lyric_body = lyrics_without_headers(text)
        if not lyric_body:
            stats["empty_skipped"] += 1
            continue
        fingerprint = " ".join(lyric_body.casefold().split())
        owners[fingerprint].add(artist_id)
        if fingerprint in fingerprints[artist_id]:
            stats["duplicates_skipped"] += 1
            continue
        fingerprints[artist_id].add(fingerprint)
        record = {
            "title": song["title"],
            "release_date": release_date(song),
            "plain": description_plain(song),
            "text": text,
        }
        grouped[artist_id].append(record)
        stats["saved_songs"] += 1
        stats["missing_dates"] += record["release_date"] is None
        stats["missing_descriptions"] += record["plain"] is None
        line_count = sum(bool(line.strip()) for line in lyric_body.splitlines())
        stats["lyric_lines"] += line_count
        stats["words"] += len(lyric_body.split())
        if line_count < 8 or re.search(r"unreleased|нерелиз|special|\*", song["title"], re.I):
            stats["flagged_titles"].append(song["title"])

    # Output a file even when all the artist's records were filtered out.
    for artist_id, stats in report["artists"].items():
        safe_name = re.sub(r'[/\\:\x00-\x1f]', "_", stats["name"]).strip(" .")
        folder = output_dir / f"{safe_name or 'artist'} — {artist_id}"
        destination = folder / "songs.json"
        records = sorted(grouped[artist_id], key=lambda row: row["title"].casefold())
        save_record(destination, records)
        export_text_views(records, output_dir.parent / "texts" / artist_id)
        stats["file"] = str(destination)
        report["saved_songs"] += len(records)
        print(f"{stats['name']}: {len(records)} песен → {destination}")
    report["cross_artist_duplicate_groups"] = sum(len(ids) > 1 for ids in owners.values())
    save_record(output_dir / "report.json", report)
    print(f"Всего сохранено: {report['saved_songs']}; отчёт: {output_dir / 'report.json'}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Подготовить датасет из четырёх полей")
    parser.add_argument("--input", type=Path, default=Path("data/raw/genius"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--include-collabs", action="store_true")
    args = parser.parse_args()
    try:
        prepare_dataset(args.input, args.output, args.include_collabs)
    except (ValueError, KeyError, OSError, TypeError) as error:
        parser.exit(1, f"Подготовка остановлена: {error}\n")


if __name__ == "__main__":
    main()
