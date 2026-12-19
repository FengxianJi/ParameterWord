"""Reference functions loaded by the experiment drivers."""
from __future__ import annotations
def _math_text_map(text):
    """Return canonical characters and their original source spans."""
    normalized=[];spans=[];index=0
    commands={r"\mu":"μ",r"\approx":"≈",r"\sim":"~"}
    while index<len(text):
        command=next((c for c in commands if text.startswith(c,index)
                      and (index+len(c)==len(text) or not text[index+len(c)].isalpha())),None)
        if command:
            value=commands[command];end=index+len(command)
        else:value=unicodedata.normalize("NFKC",text[index]);end=index+1
        for char in value.casefold():
            if not char.isspace() and char not in ("$"+"{}_"):
                normalized.append(char);spans.append((index,end))
        index=end
    return "".join(normalized),spans

def _mapped_math_edit(sentence,old_answer,new_answer):
    if not any(c in sentence for c in (r"\mu",r"\approx",r"\sim")):return None
    canonical,spans=_math_text_map(sentence)
    old,_=_math_text_map(old_answer);new,new_spans=_math_text_map(new_answer)
    if not old or old==new:return None
    matches=list(re.finditer(re.escape(old),canonical))
    if len(matches)!=1:return None
    prefix=0
    while prefix<min(len(old),len(new)) and old[prefix]==new[prefix]:prefix+=1
    suffix=0
    while suffix<min(len(old)-prefix,len(new)-prefix) and old[-1-suffix]==new[-1-suffix]:suffix+=1
    old_end=len(old)-suffix;new_end=len(new)-suffix
    offset=matches[0].start()
    start=spans[offset+prefix][0] if prefix<len(old) else spans[offset+len(old)-1][1]
    end=spans[offset+old_end-1][1] if old_end>prefix else start
    replacement=new_answer[new_spans[prefix][0]:new_spans[new_end-1][1]] if new_end>prefix else ""
    return sentence[:start]+replacement+sentence[end:],start,end

def edited_document(source,source_sentence,old_answer,new_answer,statement,*,rewrite=None):
    if not source_sentence or source.count(source_sentence)!=1:
        raise ValueError("target source sentence is missing or ambiguous in the document")
    if not old_answer or not new_answer:raise ValueError("empty edit answer")
    occurrences=list(re.finditer(re.escape(old_answer),source_sentence,flags=re.IGNORECASE))
    strategy="unique_literal_answer_span"
    # A bare website address must not match the prefix of its /download or /wiki URLs.
    if re.fullmatch(r"https?://\S+",old_answer,flags=re.I):
        matches=list(re.finditer(r"https?://[A-Za-z0-9._~:/?#@\[\]!$&'()*+,;=%-]+",source_sentence))
        occurrences=[m for m in matches if m.group().rstrip(".,;:!?)").casefold()==old_answer.casefold()]
        strategy="unique_complete_url"
    changed_span=None
    if len(occurrences)==1:
        match=occurrences[0]
        end=match.start()+len(old_answer) if strategy=="unique_complete_url" else match.end()
        revised=source_sentence[:match.start()]+new_answer+source_sentence[end:]
        changed_span=[match.start(),end]
    else:
        mapped=_mapped_math_edit(source_sentence,old_answer,new_answer)
        if mapped is not None:
            revised,start,end=mapped;changed_span=[start,end]
            strategy="unique_normalized_math_value_minimal_patch"
        else:
            if rewrite is None:
                raise ValueError("a nonliteral or ambiguous edit needs an explicit sentence rewriter")
            revised=rewrite(source_sentence,statement)
            if not isinstance(revised,str) or not revised.strip() or revised.strip()==source_sentence.strip():
                raise ValueError("rewriter returned empty or unchanged text")
            revised=revised.strip()
            strategy="frozen_base_sentence_rewrite"
    if revised==source_sentence:raise ValueError("edit did not change source")
    start=source.index(source_sentence);end=start+len(source_sentence)
    candidate=source[:start]+revised+source[end:]
    return candidate,{"strategy":strategy,"source_sha256":digest(source),
        "candidate_sha256":digest(candidate),"span_start":start,"span_end":end,
        "original_sentence":source_sentence,"revised_sentence":revised,
        "changed_span_within_sentence":changed_span,
        "outside_sentence_unchanged":True,
        "semantic_validation":"requires target and boundary QA gate"}
