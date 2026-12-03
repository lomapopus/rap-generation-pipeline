"""Load cleaned lyric fragments and split independent song groups."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

from prepare_dataset import clean_text, lyrics_without_headers


@dataclass(frozen=True)
class Fragment:
    text: str
    artist: str
    song: str
    title: str


def lyric_lines(text):
    """Discard metadata and section headings, preserving actual lyric lines."""
    if not isinstance(text, str):
        raise ValueError("Текст должен быть строкой.")
    body = lyrics_without_headers(clean_text(text))
    return [line.strip() for line in body.splitlines() if line.strip()]


def split_fragments(text, lines_per_fragment=8, min_lines=4):
    """Non-overlapping blocks; keep a final block only if it has >= min_lines."""
    if not 1 <= min_lines <= lines_per_fragment:
        raise ValueError("Нужно 1 <= min_lines <= lines_per_fragment.")
    lines = lyric_lines(text)
    return ["\n".join(lines[start:start + lines_per_fragment])
            for start in range(0, len(lines), lines_per_fragment)
            if len(lines[start:start + lines_per_fragment]) >= min_lines]


def fingerprint(text):
    normalized = " ".join(re.findall(r"\w+", text.casefold()))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_fragments(data_dir=Path("data/processed"), lines_per_fragment=8, min_lines=4):
    """Use only prepared songs, never mix raw/processed/txt copies of a song."""
    data_dir = Path(data_dir)
    paths = sorted(data_dir.glob("*/songs.json"))
    if not paths:
        raise ValueError(f"Нет */songs.json в {data_dir}. Запустите prepare_dataset.py.")
    fragments = []
    for path in paths:
        # prepare_dataset names folders '<artist name> — <artist id>'.
        artist = path.parent.name.rsplit(" — ", 1)[0]
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError(f"Ожидался список песен: {path}")
        for record in records:
            title = record["title"]
            body = "\n".join(lyric_lines(clean_text(record["text"], title)))
            song = fingerprint(body)
            fragments.extend(Fragment(block, artist, song, title)
                             for block in split_fragments(body, lines_per_fragment, min_lines))

    # Drop ambiguous identical blocks shared by different artists; deduplicate
    # repeated choruses within a song, without throwing away song provenance.
    owners = defaultdict(set)
    for fragment in fragments:
        owners[fingerprint(fragment.text)].add(fragment.artist)
    seen, unique = set(), []
    for fragment in fragments:
        key = fingerprint(fragment.text)
        identity = (fragment.artist, fragment.song, key)
        if len(owners[key]) == 1 and identity not in seen:
            seen.add(identity)
            unique.append(fragment)
    if len({fragment.artist for fragment in unique}) < 2:
        raise ValueError("Для классификации нужны фрагменты хотя бы двух исполнителей.")
    return unique


def song_groups(fragments):
    """Keep songs sharing an identical block together, including alternate takes."""
    import numpy as np

    parent = {fragment.song: fragment.song for fragment in fragments}

    def find(song):
        while parent[song] != song:
            parent[song] = parent[parent[song]]
            song = parent[song]
        return song

    seen = {}
    for fragment in fragments:
        key = fingerprint(fragment.text)
        if key in seen:
            parent[find(fragment.song)] = find(seen[key])
        else:
            seen[key] = fragment.song
    return np.array([find(fragment.song) for fragment in fragments])


def split_dataset(fragments, test_size=0.2, random_state=42):
    """Stratify whole song groups, then map their split to individual blocks."""
    import numpy as np
    from sklearn.model_selection import train_test_split

    if not 0 < test_size < 1:
        raise ValueError("test_size должен быть между 0 и 1.")
    groups = song_groups(fragments)
    group_artists = {group: fragment.artist for group, fragment in zip(groups, fragments)}
    grouped = defaultdict(list)
    for group, artist in sorted(group_artists.items()):
        grouped[artist].append(group)
    train_groups, test_groups = set(), set()
    for artist, artist_groups in grouped.items():
        if len(artist_groups) < 3:
            raise ValueError(f"{artist}: нужно хотя бы 3 независимые группы песен.")
        test_count = max(1, int(np.ceil(len(artist_groups) * test_size)))
        if len(artist_groups) - test_count < 2:
            raise ValueError(f"{artist}: после test-разбиения нужно минимум 2 группы для CV.")
        train, test = train_test_split(artist_groups, test_size=test_count,
                                       random_state=random_state)
        train_groups.update(train)
        test_groups.update(test)
    train_indices = np.flatnonzero(np.isin(groups, sorted(train_groups)))
    test_indices = np.flatnonzero(np.isin(groups, sorted(test_groups)))
    return train_indices, test_indices, groups


def grouped_cv(labels, groups, random_state=42):
    """Stratify at song-group level so every CV fold has every artist."""
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    unique_groups = np.unique(groups)
    group_labels = np.array([labels[np.flatnonzero(groups == group)[0]]
                             for group in unique_groups])
    n_splits = min(5, min(Counter(group_labels).values()))
    if n_splits < 2:
        raise ValueError("Недостаточно независимых песен для кросс-валидации.")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return [(np.flatnonzero(np.isin(groups, unique_groups[train])),
             np.flatnonzero(np.isin(groups, unique_groups[valid])))
            for train, valid in cv.split(unique_groups, group_labels)]
