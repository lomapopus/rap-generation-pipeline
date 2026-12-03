from .rhyme import STRESS_SOURCE


def select_candidates(rows, *, artist_weight=.5, rhyme_weight=.5, stress_source=STRESS_SOURCE):
    artists = dict.fromkeys(row['artist'] for row in rows)
    selected, style_only = {}, {}
    for artist in artists:
        eligible = [row for row in rows if row['artist'] == artist and row['within_line_range'] and 'score' in row]
        selected[artist] = max(eligible, key=lambda row: row['score'], default=None)
        style_only[artist] = max(eligible, key=lambda row: row['artist_probability'], default=None)
    return dict(selected=selected, classifier_only=style_only,
                valid_candidates=sum(row['within_line_range'] for row in rows),
                scored_candidates=sum('score' in row for row in rows),
                total_candidates=len(rows),
                stress_source=stress_source, score_weights=dict(rhyme=rhyme_weight, artist=artist_weight))
