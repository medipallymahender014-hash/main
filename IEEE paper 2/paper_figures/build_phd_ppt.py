"""
PhD review deck: STAGE-Net (IEEE) + ECOG-HRLNet (Scopus) + Paper-3 roadmap.
Built with python-pptx since node/pptxgenjs is not available on this machine.
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn
import copy

# ---------- Theme ----------
DK1 = RGBColor(0x1B, 0x28, 0x38)
DK2 = RGBColor(0x0F, 0x1B, 0x26)
LT1 = RGBColor(0xFF, 0xFF, 0xFF)
LT2 = RGBColor(0xEA, 0xF2, 0xF1)
ACCENT1 = RGBColor(0x2C, 0x7A, 0x7B)  # teal
ACCENT2 = RGBColor(0xF5, 0xA6, 0x23)  # amber
ACCENT3 = RGBColor(0x6B, 0x4C, 0x9A)  # purple
ACCENT4 = RGBColor(0xC0, 0x39, 0x2B)  # red
ACCENT5 = RGBColor(0x3C, 0x6E, 0x71)  # slate teal
ACCENT6 = RGBColor(0x8E, 0x9A, 0xAF)  # muted blue-grey
HEAD_FONT = "Cambria"
BODY_FONT = "Calibri"

IMG_ARCH = r"C:\Users\kalya\PD\IOT_coDE\paper_figures\ecog_hrlnet_architecture.png"

SW, SH = Inches(13.333), Inches(7.5)

prs = Presentation()
prs.slide_width = SW
prs.slide_height = SH
BLANK = prs.slide_layouts[6]


def add_slide():
    return prs.slides.add_slide(BLANK)


def set_bg(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def textbox(slide, x, y, w, h, text, size=14, bold=False, italic=False,
            color=DK1, font=BODY_FONT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
            charspace=None):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.name = font
    r.font.color.rgb = color
    if charspace:
        rPr = r._r.get_or_add_rPr()
        rPr.set('spc', str(int(charspace * 100)))
    return tb


def bullets(slide, x, y, w, h, items, size=13.5, color=DK1, font=BODY_FONT, space_after=8):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        # bullet char
        pPr = p._pPr
        if pPr is None:
            pPr = p._p.get_or_add_pPr()
        buChar = pPr.makeelement(qn('a:buChar'), {'char': '\u25AA'})
        buFont = pPr.makeelement(qn('a:buFont'), {'typeface': 'Arial'})
        pPr.append(buFont)
        pPr.append(buChar)
        pPr.set('marL', '228600')
        pPr.set('indent', '-228600')
        r = p.add_run()
        r.text = item
        r.font.size = Pt(size)
        r.font.name = font
        r.font.color.rgb = color
    return tb


def rounded_box(slide, x, y, w, h, fill_color, shadow=True):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    shp.adjustments[0] = 0.08
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    shp.line.fill.background()
    shp.shadow.inherit = False
    if shadow:
        el = shp._element.spPr
        from pptx.oxml.ns import qn as _qn
        effectLst = el.makeelement(_qn('a:effectLst'), {})
        outerShdw = el.makeelement(_qn('a:outerShdw'), {
            'blurRad': '60000', 'dist': '20000', 'dir': '5400000', 'rotWithShape': '0'})
        clr = el.makeelement(_qn('a:srgbClr'), {'val': '999999'})
        alpha = el.makeelement(_qn('a:alpha'), {'val': '30000'})
        clr.append(alpha)
        outerShdw.append(clr)
        effectLst.append(outerShdw)
        el.append(effectLst)
    return shp


def rect_plain(slide, x, y, w, h, fill_color):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def tag(slide, x, y, text, color):
    w = Inches(0.25 + len(text) * 0.095)
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, Inches(0.34))
    shp.adjustments[0] = 0.5
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.size = Pt(11)
    r.font.bold = True
    r.font.name = BODY_FONT
    r.font.color.rgb = LT1
    return w


def stat_callout(slide, x, y, w, h, value, label, color):
    rounded_box(slide, x, y, w, h, LT2)
    textbox(slide, x, y + Inches(0.12), w, h - Inches(0.55), value, size=28, bold=True,
            color=color, font=HEAD_FONT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)
    textbox(slide, x, y + h - Inches(0.5), w, Inches(0.4), label, size=10.5,
            color=DK2, font=BODY_FONT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.TOP)


def arrow(slide, x, y, w, h, color):
    shp = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x, y, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False


def table(slide, x, y, w, h, rows, col_widths=None, header_fill=DK1):
    nrows, ncols = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nrows, ncols, x, y, w, h).table
    if col_widths:
        for i, cw in enumerate(col_widths):
            gt.columns[i].width = cw
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = gt.cell(ri, ci)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if ri == 0 else LT1
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = str(val)
            r.font.size = Pt(12.5)
            r.font.name = BODY_FONT
            r.font.bold = (ri == 0)
            r.font.color.rgb = LT1 if ri == 0 else DK1
    return gt


def kicker_title(slide, kicker, title):
    set_bg(slide, LT1)
    textbox(slide, Inches(0.6), Inches(0.35), Inches(11.5), Inches(0.35), kicker,
            size=12, bold=True, color=ACCENT1, font=BODY_FONT, charspace=1.5)
    textbox(slide, Inches(0.6), Inches(0.68), Inches(11.9), Inches(0.7), title,
            size=26, bold=True, color=DK1, font=HEAD_FONT)


def section_divider(label, title):
    s = add_slide()
    set_bg(s, DK1)
    textbox(s, Inches(0.8), Inches(2.6), Inches(11.7), Inches(0.5), label,
            size=16, bold=True, color=ACCENT2, font=BODY_FONT, charspace=2)
    textbox(s, Inches(0.8), Inches(3.1), Inches(11.7), Inches(1.4), title,
            size=34, bold=True, color=LT1, font=HEAD_FONT)
    return s


# ============================================================ 1. TITLE
s = add_slide()
set_bg(s, DK1)
textbox(s, Inches(0.8), Inches(2.5), Inches(11.7), Inches(1.6), "STAGE-Net & ECOG-HRLNet",
        size=40, bold=True, color=LT1, font=HEAD_FONT)
textbox(s, Inches(0.8), Inches(4.1), Inches(11.7), Inches(1.2),
        "Graph-Hierarchical Reinforcement Learning for Smart-Home Energy Optimization\n"
        "PhD Research Review \u2014 IEEE Paper, Scopus Paper, and Paper-3 Roadmap",
        size=18, color=LT2, font=BODY_FONT)

# ============================================================ 2. OVERVIEW
s = add_slide()
kicker_title(s, "OVERVIEW", "Three-Paper Research Arc, One Shared Codebase")
cols = [
    ("Paper 1", "STAGE-Net", "IEEE Conference", "Revised \u2014 ready for venue fit check", ACCENT1),
    ("Paper 2", "ECOG-HRLNet", "Scopus Journal", "Revised \u2014 2 known fixes open", ACCENT3),
    ("Paper 3", "Planned", "Scopus Journal", "Not started \u2014 direction proposed", ACCENT2),
]
w, gap, x0, y0, h = Inches(3.7), Inches(0.35), Inches(0.6), Inches(1.7), Inches(4.3)
for i, (n, t, sub, status, c) in enumerate(cols):
    x = x0 + i * (w + gap)
    rounded_box(s, x, y0, w, h, LT2)
    rect_plain(s, x, y0, w, Inches(0.55), c)
    textbox(s, x, y0 + Inches(0.08), w, Inches(0.4), n, size=13, bold=True, color=LT1,
            font=BODY_FONT, align=PP_ALIGN.CENTER)
    textbox(s, x + Inches(0.25), y0 + Inches(0.8), w - Inches(0.5), Inches(0.6), t,
            size=20, bold=True, color=DK1, font=HEAD_FONT)
    textbox(s, x + Inches(0.25), y0 + Inches(1.35), w - Inches(0.5), Inches(0.4), sub,
            size=13, italic=True, color=DK2, font=BODY_FONT)
    textbox(s, x + Inches(0.25), y0 + h - Inches(0.9), w - Inches(0.5), Inches(0.7), status,
            size=13, bold=True, color=c, font=BODY_FONT)
    if i < 2:
        arrow(s, x + w + Inches(0.03), y0 + h / 2 - Inches(0.12), gap - Inches(0.06), Inches(0.24), ACCENT6)
textbox(s, Inches(0.6), Inches(6.3), Inches(12.1), Inches(0.7),
        "Both published-track papers share one real architecture and one real codebase (IOT_coDE) \u2014 "
        "the journal paper extends the conference paper with deeper evaluation, not a different model.",
        size=12.5, italic=True, color=DK2, font=BODY_FONT)

# ============================================================ 3. SHARED ARCHITECTURE
s = add_slide()
kicker_title(s, "SHARED FOUNDATION", "One Architecture, Two Papers")
s.shapes.add_picture(IMG_ARCH, Inches(0.6), Inches(1.55), height=Inches(4.6))
bullets(s, Inches(8.2), Inches(1.6), Inches(4.5), Inches(4.6), [
    "Contextual GRU \u2014 60-step temporal encoder over occupancy, time, price",
    "Graph Attention Network (GAT) \u2014 device-interaction modeling",
    "Two real fusion paths: gated-residual (classification) vs. plain concatenation (PPO) \u2014 not the same mechanism",
    "Hierarchical PPO: Manager (hourly strategy) + Worker (5-min device control)",
    "1.28M parameters, ~14.7 ms CPU inference latency",
])
textbox(s, Inches(0.6), Inches(6.35), Inches(7.4), Inches(0.5),
        "Real architecture diagram (Fig. 1, corrected and verified against production code this session)",
        size=11, italic=True, color=ACCENT6, font=BODY_FONT)

# ============================================================ PAPER 1 DIVIDER
section_divider("PAPER 1 \u2014 IEEE CONFERENCE", "STAGE-Net")

# ============================================================ 4. Problem & Motivation
s = add_slide()
kicker_title(s, "PAPER 1 \u00b7 MOTIVATION", "The Problem, and What Reviewers Demanded")
bullets(s, Inches(0.6), Inches(1.7), Inches(7.3), Inches(4.6), [
    "Smart-home energy management needs adaptive, device-aware control \u2014 flat RL doesn't scale with appliance count",
    "Prior HEMS work is largely flat-policy, non-graph, or non-hierarchical (rarely both graph-aware AND hierarchical)",
    "Paper was desk-rejected once (ICITEICS 2026) on: scope fit, novelty, technical depth, literature review, presentation quality",
])
items = [
    ("Technical depth", "Real PPO/energy results added (was missing)"),
    ("Novelty", "4 real competing HEMS papers added + explicit gap"),
    ("Presentation", "Numbering, citations, diagrams all corrected"),
]
y = Inches(1.7)
for k, v in items:
    rounded_box(s, Inches(8.1), y, Inches(4.6), Inches(1.35), LT2)
    textbox(s, Inches(8.35), y + Inches(0.12), Inches(4.1), Inches(0.4), k, size=15, bold=True,
            color=ACCENT4, font=HEAD_FONT)
    textbox(s, Inches(8.35), y + Inches(0.55), Inches(4.1), Inches(0.7), v, size=12.5, color=DK1, font=BODY_FONT)
    y += Inches(1.55)

# ============================================================ 5. Two Experiments
s = add_slide()
kicker_title(s, "PAPER 1 \u00b7 METHODOLOGY", "Two Experiments \u2014 Deliberately Kept Separate")
boxes = [
    ("Experiment 1", "Real-Data Predictive Benchmark", [
        "UCI Individual Household Electric Power Consumption \u2014 90-day, single household",
        "25,907 chronological samples, 70/15/15 split (non-leaky)",
        "Evaluates the state-representation backbone",
    ], ACCENT1),
    ("Experiment 2", "Synthetic Closed-Loop Control", [
        "SmartHomeEnv \u2014 16 appliances, 24h horizon, 5-min steps",
        "Hierarchical PPO Manager/Worker optimization",
        "Evaluates the control policy, not real households",
    ], ACCENT3),
]
for i, (t, st, pts, c) in enumerate(boxes):
    x = Inches(0.6) + i * Inches(6.1)
    rounded_box(s, x, Inches(1.65), Inches(5.8), Inches(4.3), LT2)
    tag(s, x + Inches(0.3), Inches(1.95), t, c)
    textbox(s, x + Inches(0.3), Inches(2.4), Inches(5.2), Inches(0.6), st, size=17, bold=True,
            color=DK1, font=HEAD_FONT)
    bullets(s, x + Inches(0.3), Inches(3.15), Inches(5.2), Inches(2.6), pts)
textbox(s, Inches(0.6), Inches(6.2), Inches(12.1), Inches(0.6),
        "\u201cNo claim is made that the UCI dataset directly validates the closed-loop energy controller.\u201d "
        "\u2014 stated explicitly in the paper", size=13, italic=True, color=ACCENT4, font=BODY_FONT)

# ============================================================ 6. Key Results (Paper 1)
s = add_slide()
kicker_title(s, "PAPER 1 \u00b7 RESULTS", "Key Results \u2014 Real, Verified Numbers")
stat_callout(s, Inches(0.6), Inches(1.65), Inches(2.9), Inches(1.9), "96.52%", "Classification accuracy (MCC 0.9311)", ACCENT1)
stat_callout(s, Inches(3.65), Inches(1.65), Inches(2.9), Inches(1.9), "71.1%", "Energy reduction vs. rule-based", ACCENT2)
stat_callout(s, Inches(6.7), Inches(1.65), Inches(2.9), Inches(1.9), "99.8%", "Comfort-violation reduction", ACCENT3)
stat_callout(s, Inches(9.75), Inches(1.65), Inches(2.9), Inches(1.9), "75.2%", "Peak-demand reduction", ACCENT5)

rows = [
    ["Method", "Reward", "Energy (kWh)", "Peak (kW)"],
    ["Rule-Based", "\u2212140.47", "412.997", "28.130"],
    ["Flat PPO", "\u221228.26", "150.101", "10.123"],
    ["Graph-Aware RL", "\u221243.16", "183.224", "14.580"],
    ["STAGE-Net (Proposed)", "\u221216.37", "119.312", "6.968"],
]
table(s, Inches(0.6), Inches(3.85), Inches(7.7), Inches(2.6), rows)
textbox(s, Inches(0.6), Inches(6.55), Inches(7.7), Inches(0.4),
        "Table VI \u2014 PPO energy-optimization results (mean, 30 stochastic episodes)",
        size=11, italic=True, color=ACCENT6, font=BODY_FONT)
bullets(s, Inches(8.55), Inches(3.9), Inches(4.1), Inches(2.4), [
    "Graph \u00d7 Hierarchy ablation: neither alone helps much (\u221221 range) \u2014 only the full combination reaches \u221216.4",
    "Confirms graph attention + hierarchy are complementary, not independently sufficient",
])

# ============================================================ 7. Status & Scope
s = add_slide()
kicker_title(s, "PAPER 1 \u00b7 STATUS", "What's Resolved, and What's Still Scope-Limited")
tag(s, Inches(0.6), Inches(1.6), "RESOLVED", ACCENT1)
tag(s, Inches(6.9), Inches(1.6), "OPEN / SCOPE-LIMITED", ACCENT4)
bullets(s, Inches(0.6), Inches(2.15), Inches(5.9), Inches(4.3), [
    "Real PPO/energy results replacing the missing-evidence gap",
    "Table/figure/reference numbering fixed (auto-numbering bug found & fixed)",
    "Architecture diagram corrected to match real code (no gate on PPO path)",
    "Overclaiming language qualified throughout (\u201csimulated\u201d, \u201cedge-oriented\u201d)",
])
bullets(s, Inches(6.9), Inches(2.15), Inches(5.9), Inches(4.3), [
    "Single household (UCI), not multi-home",
    "Synthetic SmartHomeEnv \u2014 no real closed-loop deployment",
    "Federated learning: design motivation only, not validated",
    "p-value claim reframed \u2014 seed-level mean\u00b1std is the primary evidence",
])

# ============================================================ PAPER 2 DIVIDER
section_divider("PAPER 2 \u2014 SCOPUS JOURNAL", "ECOG-HRLNet")

# ============================================================ 8. What's Deeper
s = add_slide()
kicker_title(s, "PAPER 2 \u00b7 SCOPE", "Same Model, Journal-Depth Evaluation")
items = [
    ("Ablation Study", "5 configs \u00d7 200 episodes: graph, hierarchy, context, privacy each removed"),
    ("5-Seed Significance", "Mann-Whitney U vs. every baseline, p < 10\u207b\u00b9\u2077"),
    ("Multi-Label Classification", "Binary / 3-class / 5-class power-mode tasks"),
    ("Differential-Privacy Budget", "R\u00e9nyi-DP accounting across federated rounds"),
    ("Edge-Deployment Profiling", "Latency, model size, parameter count at inference scale"),
    ("Real Energy/Comfort/Peak Table", "Added this session \u2014 physical outcomes, not just reward"),
]
w2, gap2, x0b, y0b = Inches(3.85), Inches(0.25), Inches(0.6), Inches(1.65)
for i, (h, b) in enumerate(items):
    col, row = i % 3, i // 3
    x = x0b + col * (w2 + gap2)
    y = y0b + row * Inches(2.4)
    rounded_box(s, x, y, w2, Inches(2.15), LT2)
    textbox(s, x + Inches(0.22), y + Inches(0.18), w2 - Inches(0.44), Inches(0.55), h, size=15,
            bold=True, color=ACCENT3, font=HEAD_FONT)
    textbox(s, x + Inches(0.22), y + Inches(0.75), w2 - Inches(0.44), Inches(1.3), b, size=12,
            color=DK1, font=BODY_FONT)

# ============================================================ 9. Key Results (Paper 2)
s = add_slide()
kicker_title(s, "PAPER 2 \u00b7 RESULTS", "Key Results \u2014 Verified Against Real Code This Session")
stat_callout(s, Inches(0.6), Inches(1.65), Inches(2.9), Inches(1.7), "99.5/100/96.9%", "Binary/3-class/5-class accuracy", ACCENT1)
stat_callout(s, Inches(3.65), Inches(1.65), Inches(2.9), Inches(1.7), "p<10\u207b\u00b9\u2077", "Significance vs. every baseline (5 seeds)", ACCENT2)
stat_callout(s, Inches(6.7), Inches(1.65), Inches(2.9), Inches(1.7), "47.7%", "Max degradation w/o privacy (ablation)", ACCENT4)
stat_callout(s, Inches(9.75), Inches(1.65), Inches(2.9), Inches(1.7), "71.1%", "Real energy reduction (new Table 15)", ACCENT5)

rows2 = [
    ["Method", "Energy (kWh)", "Comfort Viol.", "Peak (kW)"],
    ["Rule-Based", "412.997", "22.530", "28.130"],
    ["Flat RL", "150.101", "0.450", "10.123"],
    ["Graph-Aware RL", "183.224", "2.775", "14.580"],
    ["ECOG-HRLNet (Proposed)", "119.312", "0.045", "6.968"],
]
table(s, Inches(0.6), Inches(3.65), Inches(7.7), Inches(2.5), rows2)
textbox(s, Inches(0.6), Inches(6.3), Inches(7.7), Inches(0.5),
        "Table 15 (new, this session) \u2014 real 30-episode stochastic evaluation, same checkpoints cited elsewhere in the paper",
        size=11, italic=True, color=ACCENT6, font=BODY_FONT)
bullets(s, Inches(8.55), Inches(3.7), Inches(4.1), Inches(2.3), [
    "Prior tables reported only abstract \u201creward\u201d \u2014 this table adds the real physical quantities (kWh, comfort, kW)",
    "Same methodology as Paper 1's Table VI, applied to the Scopus paper's own checkpoints",
])

# ============================================================ 10. Status & Open Items
s = add_slide()
kicker_title(s, "PAPER 2 \u00b7 STATUS", "What's Resolved, and What's Still Open")
tag(s, Inches(0.6), Inches(1.6), "RESOLVED", ACCENT1)
bullets(s, Inches(0.6), Inches(2.15), Inches(11.9), Inches(1.7), [
    "Ablation, 5-seed significance, and multi-label tables verified exact-match against results/sci/*.json",
    "Real energy/comfort/peak table added (Table 15 / Fig. 14) \u2014 was previously missing",
    "Same simulation-scope honesty as Paper 1 (not real-world deployment)",
])
tag(s, Inches(0.6), Inches(4.0), "OPEN \u2014 NEEDS FIXING BEFORE SUBMISSION", ACCENT4)
rows3 = [
    ["Issue", "Problem", "Fix"],
    ["Table 11 numeric error", "Context-Adaptive RL \u201cMean Last-20\u201d shows \u221244.96", "Should read \u221248.96 (verified vs. real JSON)"],
    ["Table 14 DP-accuracy", "Identical \u201c92.82% (est.)\u201d repeated across all 5 privacy rounds", "No real per-round experiment exists \u2014 relabel honestly or run a real one"],
]
table(s, Inches(0.6), Inches(4.55), Inches(11.9), Inches(2.2), rows3,
      col_widths=[Inches(3.3), Inches(4.7), Inches(3.9)])

# ============================================================ PAPER 3 DIVIDER
section_divider("PAPER 3 \u2014 PLANNED (SCOPUS)", "What Comes Next")

# ============================================================ 11. Proposed Direction
s = add_slide()
kicker_title(s, "PAPER 3 \u00b7 PROPOSAL", "Proposed Direction \u2014 Not Yet Started")
boxes3 = [
    ("Option A", "Real Federated-Learning Experiment", [
        "training/federated.py already exists in the codebase, unused by any paper",
        "Directly answers the recurring reviewer gap: \u201cprivacy is a design motivation, not validated\u201d",
        "Real multi-client FedAvg + DP result would be a genuine new contribution",
    ], ACCENT1),
    ("Option B", "Simulation Sensitivity / Robustness Study", [
        "Vary occupancy, TOU pricing, appliance demand (\u00b120%) systematically",
        "Flagged as missing in both Paper 1 and Paper 2 reviews this session",
        "Strengthens the RL claim without a new architecture",
    ], ACCENT2),
]
for i, (t, st, pts, c) in enumerate(boxes3):
    x = Inches(0.6) + i * Inches(6.1)
    rounded_box(s, x, Inches(1.65), Inches(5.8), Inches(4.5), LT2)
    tag(s, x + Inches(0.3), Inches(1.95), t, c)
    textbox(s, x + Inches(0.3), Inches(2.4), Inches(5.2), Inches(0.8), st, size=16, bold=True,
            color=DK1, font=HEAD_FONT)
    bullets(s, x + Inches(0.3), Inches(3.25), Inches(5.2), Inches(2.7), pts)
textbox(s, Inches(0.6), Inches(6.35), Inches(12.1), Inches(0.6),
        "Reused from Papers 1\u20132: architecture, codebase, baselines, evaluation methodology. "
        "Net-new: the experiment itself.", size=12.5, italic=True, color=DK2, font=BODY_FONT)

# ============================================================ 12. Next Steps
s = add_slide()
kicker_title(s, "PAPER 3 \u00b7 NEXT STEPS", "Concrete Next Actions")
steps = [
    ("1", "Verify training/federated.py is real and runnable \u2014 check before committing to Option A"),
    ("2", "Pick direction (A or B) based on what's actually feasible to run"),
    ("3", "Scope the real experiment \u2014 no fabricated results, same discipline as Papers 1\u20132"),
    ("4", "Run it, verify outputs against logged JSON, draft the paper around real numbers"),
]
y = Inches(1.8)
for n, t in steps:
    circ = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.7), y, Inches(0.55), Inches(0.55))
    circ.fill.solid(); circ.fill.fore_color.rgb = ACCENT3
    circ.line.fill.background(); circ.shadow.inherit = False
    tf = circ.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = n; r.font.size = Pt(18); r.font.bold = True
    r.font.name = HEAD_FONT; r.font.color.rgb = LT1
    textbox(s, Inches(1.55), y + Inches(0.05), Inches(10.8), Inches(0.5), t, size=15, color=DK1, font=BODY_FONT, anchor=MSO_ANCHOR.MIDDLE)
    y += Inches(0.95)
textbox(s, Inches(0.7), Inches(6.3), Inches(11.8), Inches(0.5),
        "No timeline committed \u2014 work has not started. This is a scoping plan, not a schedule.",
        size=12.5, italic=True, color=ACCENT4, font=BODY_FONT)

# ============================================================ 13. Closing Summary
s = add_slide()
set_bg(s, DK1)
textbox(s, Inches(0.8), Inches(0.6), Inches(11.7), Inches(0.8), "Summary", size=32, bold=True, color=LT1, font=HEAD_FONT)
cols3 = [
    ("Paper 1 (IEEE)", ["Real results added", "Diagrams & numbering fixed", "Ready for venue-fit check"], ACCENT1),
    ("Paper 2 (Scopus)", ["Deeper evaluation verified", "2 known fixes remain", "Otherwise submission-track"], ACCENT3),
    ("Paper 3 (Planned)", ["Direction proposed, not started", "Federated learning or sensitivity study", "Real experiment required"], ACCENT2),
]
w3, gap3, x0c, y0c = Inches(3.8), Inches(0.3), Inches(0.8), Inches(1.9)
for i, (h, b, c) in enumerate(cols3):
    x = x0c + i * (w3 + gap3)
    rounded_box(s, x, y0c, w3, Inches(4.3), DK2, shadow=False)
    rect_plain(s, x, y0c, w3, Inches(0.12), c)
    textbox(s, x + Inches(0.3), y0c + Inches(0.35), w3 - Inches(0.6), Inches(0.6), h, size=18, bold=True, color=LT1, font=HEAD_FONT)
    bullets(s, x + Inches(0.3), y0c + Inches(1.05), w3 - Inches(0.6), Inches(3.0), b, color=LT2)

OUT = r"C:\Users\kalya\PD\PhD_STAGE-Net_ECOG-HRLNet_Review.pptx"
prs.save(OUT)
print("Wrote", OUT)
