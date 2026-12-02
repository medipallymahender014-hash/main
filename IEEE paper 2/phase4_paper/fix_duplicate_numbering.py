"""Real bug fix: the conference-template-a4 template's 'Heading 2' and
'figure caption' paragraph styles carry their own built-in auto-numbering
(a list definition in numbering.xml referenced from styles.xml), invisible
in python-docx's paragraph.text but rendered by Word on top of whatever
text is actually typed. Since fill_template.py's extract_source() detects
subsection letters ("A. ...") and figure captions ("Fig. N. ...") by
matching literal typed text, both ended up rendered twice ("L. A. Control
Task...", "Fig. 2.  Fig. 2. ..."). Fix: for every paragraph using one of
these two styles, add an explicit <w:numPr><w:numId w:val="0"/></w:numPr>
override in its pPr, which cancels the inherited list numbering for just
that paragraph while leaving the typed text (our real, single numbering)
untouched.
"""
import sys
import docx
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

AFFECTED_STYLES = {"Heading 2", "figure caption", "references"}


def strip_inherited_numbering(path_in, path_out):
    doc = docx.Document(path_in)
    fixed = 0
    for p in doc.paragraphs:
        if p.style.name not in AFFECTED_STYLES:
            continue
        pPr = p._p.get_or_add_pPr()
        existing = pPr.find(qn('w:numPr'))
        if existing is not None:
            pPr.remove(existing)
        numPr = OxmlElement('w:numPr')
        ilvl = OxmlElement('w:ilvl')
        ilvl.set(qn('w:val'), '0')
        numId = OxmlElement('w:numId')
        numId.set(qn('w:val'), '0')
        numPr.append(ilvl)
        numPr.append(numId)
        pPr.append(numPr)
        fixed += 1
    doc.save(path_out)
    print(f"Stripped inherited auto-numbering on {fixed} paragraphs -> {path_out}")


if __name__ == "__main__":
    strip_inherited_numbering(sys.argv[1], sys.argv[2])
