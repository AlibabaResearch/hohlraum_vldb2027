"""Stable, bounded-line JSON for published selections and dependency DAGs."""
import json


def _entry(value):
    encoder = json.JSONEncoder(separators=(',', ':'))
    compact = encoder.encode(value)
    if len(compact) <= 32000:
        return compact
    lines, line = [], ''
    for token in encoder.iterencode(value):
        if len(token) > 32000:
            raise ValueError('A JSON scalar exceeds the bundled line limit')
        if len(line) + len(token) > 32000:
            lines.append(line)
            line = ''
        line += token
    lines.append(line)
    return '\n'.join(lines)


def write_bundled_json(stream, value):
    """Write a list/iterable of rows or a dependency mapping as valid JSON.

    Keep each entry compact, wrapping oversized entries between JSON tokens.
    The encoder escapes non-ASCII characters so character and byte limits agree.
    """
    mapping = isinstance(value, dict)
    stream.write('{\n' if mapping else '[\n')
    entries = ({key: item} for key, item in value.items()) if mapping else value
    for index, item in enumerate(entries):
        if index:
            stream.write(',\n')
        encoded = _entry(item)
        stream.write(encoded[1:-1] if mapping else encoded)
    stream.write('\n}\n' if mapping else '\n]\n')
