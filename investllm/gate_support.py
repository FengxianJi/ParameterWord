from pwd2l_data import normalize_answer

def supported(pred,sentence):
    phrase=normalize_answer(pred)
    return bool(phrase) and (' '+phrase+' ') in (' '+normalize_answer(sentence)+' ')

def anchored(old,src,e):
    answer=normalize_answer(old)
    if not answer or supported(old,e['source_sentence']):return False
    span=' '+answer+' '
    return (' '+normalize_answer(src)+' ').count(span)==1 and supported(old,e['cut'])
