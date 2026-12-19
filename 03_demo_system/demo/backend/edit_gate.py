"""Opt-in on edits. Controls describe two facts that must survive the edit."""
import re
from parameterword_arch.shared.text_utils import exact, normalize_answer

def answer_pattern(value):
    # Do not count 2 inside 12 or 20.
    value = value.strip()
    pattern = re.escape(value)
    if value and value[0].isdigit():
        pattern = r'(?<!\d)' + pattern
    if value and value[-1].isdigit():
        pattern += r'(?!\d)'
    return re.compile(pattern, re.I)

def prepare(old, new, controls):
    if len(controls) != 2:
        raise ValueError('Full validation requires two protected questions.')
    keys = {normalize_answer(new['question']), normalize_answer(old['question'])}
    for c in controls:
        q = normalize_answer(c['question'])
        ref = c['answer'].strip()
        if not q or q in keys or not normalize_answer(ref):
            raise ValueError('Use two distinct controls with answers, separate from the target.')
        keys.add(q)
        for unit in (old, new):
            text = unit['content']
            spans = [m.span() for m in answer_pattern(ref).finditer(text)]
            if len(spans) != 1:
                raise ValueError('Scope conflict. Each protected answer must occur once before and after the edit.')
            lo, hi = spans[0]
            for m in answer_pattern(unit['answer']).finditer(text):
                if m.start() < hi and lo < m.end():
                    raise ValueError('Scope conflict. The target and protected answers overlap.')

def validate(writer, kind, path, meta, controls):
    eligible = 0
    for i, c in enumerate(controls, 1):
        q = c['question'].strip()
        before = writer.without_block(meta, q)
        after = writer.answer(kind, path, meta, q)
        if exact(before, [c['answer']]):
            eligible += 1
            if not exact(after, [c['answer']]):
                raise ValueError(f'Behavioral regression. Protected answer {i} became incorrect after activation. Update rejected.')
    return {'mode':'full','monitors':2,'eligible':eligible}
