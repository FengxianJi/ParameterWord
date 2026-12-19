"""Check that a numeric target is absent as a whole number."""

import re


def answer_pattern(value):
    # Do not count 2 inside 12 or 20.
    value = value.strip()
    pattern = re.escape(value)
    if value and value[0].isdigit():
        pattern = r"(?<!\d)" + pattern
    if value and value[-1].isdigit():
        pattern += r"(?!\d)"
    return re.compile(pattern, re.I)
