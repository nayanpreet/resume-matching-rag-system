"""Conservative lexical guardrails. These are not semantic entailment or proof.
Missing lexical anchors flag uncertainty; they cannot prove a skill is absent.
"""
import re

_WORDS = dict(zip('one two three four five six seven eight nine ten eleven twelve'.split(), range(1,13)))

def _number(s):
    return _WORDS[s.lower()] if s.lower() in _WORDS else float(s)

def _duration(text):
    return [_number(x) for x in re.findall(r'\b(\d+(?:\.\d+)?|'+ '|'.join(_WORDS)+r')\s*\+?\s*years?\b', text, re.I)]

def _tokens(s):
    return re.findall(r'[A-Za-z0-9]+', s.lower())

_STOP = set('a an the and or of in on to for with using by from at as is are be both either such including equivalent related field experience experienced strong hands practical proficiency knowledge skills ability demonstrated demonstrate familiarity working work years year least minimum professional relevant required preferred candidate implementing developing building managing supporting implementing'.split())

def _stem(s):
    for ending in ('ing','ed','s'):
        if s.endswith(ending) and len(s)>len(ending)+3:
            return s[:-len(ending)]
    return s

def _has(term, text):
    return bool(re.search(r'(?<!\w)'+re.escape(term)+r'(?!\w)', text, re.I))

def semantic_review_flags(claim: str, quotations: list[str]) -> list[str]:
    evidence = ' '.join(quotations)
    if not evidence:
        return []
    flags = []
    # Discover names from spelling and explicit tool slots, not a technology list.
    words = re.findall(r'\b[A-Za-z][A-Za-z0-9]*(?:[+#]+)?\b', claim)
    names = {w for w in words if w.lower() not in _STOP and (w.isupper() and len(w)>1 or any(c.isupper() for c in w[1:]))}
    for m in re.finditer(r'\b(?:using|with|in)\s+(?:both\s+|either\s+)?([A-Z][A-Za-z0-9+#]+)\b', claim):
        names.add(m.group(1))
    # Explicit alternatives need one named alternative, not all names.
    has_or = bool(re.search(r'\bor\b', claim, re.I))
    absent = sorted(w for w in names if not _has(w, evidence))
    if absent and (not has_or or len(absent)==len(names)):
        flags.append('Named condition not explicitly established: '+', '.join(absent))
    thresholds = _duration(claim)
    if thresholds and not any(v>=max(thresholds) for v in _duration(evidence)):
        flags.append('Requested duration not established by an explicit duration statement; dates require manual review')
    if re.search(r'\b(?:completed|earned|graduated|degree|bachelor|master)\b', claim, re.I):
        levels = re.findall(r"\b(?:bachelor|master|doctorate|doctoral|associate)\b", claim, re.I)
        degree_passages = [q for q in quotations if any(_has(level, q) for level in levels)] if levels else [q for q in quotations if re.search(r"\bdegree\b", q, re.I)]
        if degree_passages and all(re.search(r'\b(?:expected|anticipated|in progress|currently pursuing)\b', q, re.I) for q in degree_passages):
            flags.append('Degree completion may be unresolved')
    # Generic overlap is only a conservative screen, never a positive entailment test.
    content = {_stem(w) for w in _tokens(claim) if w not in _STOP and len(w)>2}
    present = {_stem(w) for w in _tokens(evidence)}
    if len(content)>=2 and len(content & present)/len(content)<0.45 and not (names and len(absent)<len(names)):
        flags.append('Low textual coverage of qualification; semantic support requires review')
    # A missing final content word may indicate an unestablished object of work.
    # This deliberately flags paraphrases rather than asserting a contradiction.
    tail_words = [_stem(w) for w in _tokens(claim) if w not in _STOP and len(w)>2]
    if tail_words and not has_or and not names and tail_words[-1] not in present:
        flags.append('Specific final condition not explicitly covered; review possible paraphrases')
    # A conjunctive requirement mentioning a specific action/object pair should not
    # get an unqualified positive if its distinctive object never appears.
    for m in re.finditer(r'\b(?:and)\s+(?:\w+ing\s+)?([a-z]+(?:\s+[a-z]+){0,2})[.]?$', claim, re.I):
        tail = [_stem(w) for w in _tokens(m.group(1)) if w not in _STOP and len(w)>2]
        if tail and not set(tail).issubset(present):
            flags.append('Final conjunctive condition not explicitly covered; review wording and equivalents')
    return flags
