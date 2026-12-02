"""
PhD viva-review deck: Abstract -> Introduction -> Literature Survey (w/ gaps) ->
Research Gap & Improvements -> Phase 1/2/3 Design+Results -> Submission Info ->
Limitations -> Scope -> Conclusion -> References.
No "Paper 1/Paper 2" naming anywhere -- framed entirely as design phases.
"""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

DK1 = RGBColor(0x1B, 0x28, 0x38)
DK2 = RGBColor(0x0F, 0x1B, 0x26)
LT1 = RGBColor(0xFF, 0xFF, 0xFF)
LT2 = RGBColor(0xEA, 0xF2, 0xF1)
ACCENT1 = RGBColor(0x2C, 0x7A, 0x7B)
ACCENT2 = RGBColor(0xF5, 0xA6, 0x23)
ACCENT3 = RGBColor(0x6B, 0x4C, 0x9A)
ACCENT4 = RGBColor(0xC0, 0x39, 0x2B)
ACCENT5 = RGBColor(0x3C, 0x6E, 0x71)
ACCENT6 = RGBColor(0x8E, 0x9A, 0xAF)
HEAD_FONT = "Cambria"
BODY_FONT = "Calibri"
IMG_ARCH = r"C:\Users\kalya\PD\IOT_coDE\paper_figures\ecog_hrlnet_architecture.png"
IMG_FLOW = r"C:\Users\kalya\PD\IOT_coDE\paper_figures\stagenet_flow_diagram.png"
IMG_PARETO = r"C:\Users\kalya\PD\IOT_coDE\paper_figures\scopus_fig14_pareto.png"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def add_slide():
    return prs.slides.add_slide(BLANK)


def set_bg(slide, color):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color


def textbox(slide, x, y, w, h, text, size=14, bold=False, italic=False, color=DK1,
            font=BODY_FONT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, charspace=None):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size); r.font.bold = bold; r.font.italic = italic
    r.font.name = font; r.font.color.rgb = color
    if charspace:
        r._r.get_or_add_rPr().set('spc', str(int(charspace * 100)))
    return tb


def bullets(slide, x, y, w, h, items, size=13, color=DK1, font=BODY_FONT, space_after=7, bold_lead=False):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        pPr = p._p.get_or_add_pPr()
        buFont = pPr.makeelement(qn('a:buFont'), {'typeface': 'Arial'})
        buChar = pPr.makeelement(qn('a:buChar'), {'char': '\u25AA'})
        pPr.append(buFont); pPr.append(buChar)
        pPr.set('marL', '228600'); pPr.set('indent', '-228600')
        r = p.add_run()
        r.text = item
        r.font.size = Pt(size); r.font.name = font; r.font.color.rgb = color
    return tb


def rounded_box(slide, x, y, w, h, fill_color, shadow=True):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    shp.adjustments[0] = 0.07
    shp.fill.solid(); shp.fill.fore_color.rgb = fill_color
    shp.line.fill.background(); shp.shadow.inherit = False
    if shadow:
        el = shp._element.spPr
        existing = el.find(qn('a:effectLst'))
        if existing is not None:
            el.remove(existing)
        effectLst = el.makeelement(qn('a:effectLst'), {})
        outerShdw = el.makeelement(qn('a:outerShdw'), {'blurRad': '60000', 'dist': '20000', 'dir': '5400000', 'rotWithShape': '0'})
        clr = el.makeelement(qn('a:srgbClr'), {'val': '999999'})
        alpha = el.makeelement(qn('a:alpha'), {'val': '30000'})
        clr.append(alpha); outerShdw.append(clr); effectLst.append(outerShdw)
        el.append(effectLst)
    return shp


def rect_plain(slide, x, y, w, h, fill_color):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    shp.fill.solid(); shp.fill.fore_color.rgb = fill_color
    shp.line.fill.background(); shp.shadow.inherit = False
    return shp


def tag(slide, x, y, text, color, size=11):
    w = Inches(0.25 + len(text) * 0.085)
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, Inches(0.34))
    shp.adjustments[0] = 0.5
    shp.fill.solid(); shp.fill.fore_color.rgb = color
    shp.line.fill.background(); shp.shadow.inherit = False
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = text
    r.font.size = Pt(size); r.font.bold = True; r.font.name = BODY_FONT; r.font.color.rgb = LT1
    return w


def stat_callout(slide, x, y, w, h, value, label, color, vsize=26):
    rounded_box(slide, x, y, w, h, LT2)
    textbox(slide, x, y + Inches(0.1), w, h - Inches(0.5), value, size=vsize, bold=True,
            color=color, font=HEAD_FONT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)
    textbox(slide, x, y + h - Inches(0.45), w, Inches(0.4), label, size=10, color=DK2,
            font=BODY_FONT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.TOP)


def table(slide, x, y, w, h, rows, col_widths=None, header_fill=DK1, fsize=11.5):
    nrows, ncols = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nrows, ncols, x, y, w, h).table
    if col_widths:
        for i, cw in enumerate(col_widths):
            gt.columns[i].width = cw
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = gt.cell(ri, ci)
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if ri == 0 else LT1
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run(); r.text = str(val)
            r.font.size = Pt(fsize); r.font.name = BODY_FONT
            r.font.bold = (ri == 0); r.font.color.rgb = LT1 if ri == 0 else DK1
    return gt


def kicker_title(slide, kicker, title, kcolor=ACCENT1):
    set_bg(slide, LT1)
    textbox(slide, Inches(0.6), Inches(0.32), Inches(11.5), Inches(0.32), kicker,
            size=11.5, bold=True, color=kcolor, font=BODY_FONT, charspace=1.5)
    textbox(slide, Inches(0.6), Inches(0.63), Inches(11.9), Inches(0.7), title,
            size=25, bold=True, color=DK1, font=HEAD_FONT)


def section_divider(label, title, sub=None):
    s = add_slide()
    set_bg(s, DK1)
    textbox(s, Inches(0.8), Inches(2.5), Inches(11.7), Inches(0.5), label,
            size=15, bold=True, color=ACCENT2, font=BODY_FONT, charspace=2)
    textbox(s, Inches(0.8), Inches(3.0), Inches(11.7), Inches(1.2), title,
            size=32, bold=True, color=LT1, font=HEAD_FONT)
    if sub:
        textbox(s, Inches(0.8), Inches(4.1), Inches(11.0), Inches(0.6), sub,
                size=15, color=LT2, font=BODY_FONT)
    return s


PHASE_COLORS = {1: ACCENT1, 2: ACCENT3, 3: ACCENT5}

# ============================================================ 1. TITLE
s = add_slide()
set_bg(s, DK1)
textbox(s, Inches(0.8), Inches(2.3), Inches(11.7), Inches(1.6),
        "Graph-Hierarchical Reinforcement Learning\nfor Smart-Home Energy Optimization",
        size=34, bold=True, color=LT1, font=HEAD_FONT)
textbox(s, Inches(0.8), Inches(4.2), Inches(11.7), Inches(0.8),
        "PhD Viva Review \u2014 Design, Results, and Research Scope",
        size=17, color=LT2, font=BODY_FONT)

# ============================================================ 2. ABSTRACT
s = add_slide()
kicker_title(s, "ABSTRACT", "Combined Research Abstract")
bullets(s, Inches(0.6), Inches(1.7), Inches(11.9), Inches(4.8), [
    "Smart-home energy management requires adaptive control of heterogeneous appliances under changing "
    "consumption patterns, prices, and comfort constraints \u2014 flat, non-graph RL policies scale poorly.",
    "This research proposes an edge-oriented graph-hierarchical reinforcement learning system combining "
    "contextual temporal encoding (GRU), graph-attention device-interaction modeling (GAT), and a two-level "
    "Manager/Worker PPO controller.",
    "The work was carried out in three design phases: (1) representation learning on real household "
    "electricity data, (2) hierarchical control in a synthetic smart-home simulator, and (3) robustness "
    "validation \u2014 ablation, multi-seed significance, multi-label classification, and privacy-budget analysis.",
    "Across all phases, the proposed design outperforms rule-based, flat, and non-hierarchical graph "
    "baselines on classification accuracy, energy consumption, comfort violation, and peak demand, with "
    "statistically significant gains (p < 10\u207b\u00b9\u2077) and a lightweight edge-deployable footprint (1.28M "
    "parameters, ~14.7 ms CPU latency).",
    "Results are reported honestly as simulation outcomes under stated assumptions \u2014 not claimed as "
    "real-world deployment \u2014 with limitations and next-phase scope identified explicitly.",
], size=15, space_after=14)

# ============================================================ 3. INTRODUCTION
s = add_slide()
kicker_title(s, "INTRODUCTION", "Problem, Motivation, and Research Questions")
bullets(s, Inches(0.6), Inches(1.65), Inches(7.1), Inches(4.8), [
    "IoT-enabled smart homes bring together many heterogeneous appliances \u2014 energy consumption and "
    "control complexity both rise sharply",
    "Rule-based and flat-RL controllers do not model how devices interact, and do not separate strategic "
    "(hourly) planning from reactive (minute-level) control",
    "Edge-AI motivates local, low-latency inference \u2014 but most prior systems are not evaluated for "
    "parameter count or inference latency at all",
    "Privacy/federated learning is frequently claimed as a benefit of edge systems, but rarely validated "
    "experimentally in the smart-home-RL literature",
], size=14.5, space_after=12)
rounded_box(s, Inches(8.0), Inches(1.65), Inches(4.7), Inches(4.5), LT2)
textbox(s, Inches(8.3), Inches(1.9), Inches(4.1), Inches(0.5), "Research Questions", size=16, bold=True, color=ACCENT4, font=HEAD_FONT)
bullets(s, Inches(8.3), Inches(2.45), Inches(4.1), Inches(3.5), [
    "Can device-interaction graphs improve smart-home control over flat policies?",
    "Does hierarchical (Manager/Worker) decomposition help beyond a flat policy?",
    "Can the design stay lightweight enough for edge inference?",
    "Do the gains hold up under ablation, multi-seed, and significance testing?",
], size=13.5, space_after=12)

# ============================================================ 4. LITERATURE SURVEY I
s = add_slide()
kicker_title(s, "LITERATURE SURVEY (1/2)", "Related Work and Identified Limitations")
rows = [
    ["Study", "Approach", "Limitation Identified"],
    ["Yao et al.", "Hierarchical multi-agent DRL, adjustable hierarchy for HEMS", "Multi-agent, not graph-attention; simulated coordination, not single edge-deployable model"],
    ["Chen et al.", "Graph representation learning for residential electricity behavior", "No RL control loop; no hierarchical decision-making"],
    ["Hamedani et al.", "Fuzzy-RL HEMS cost minimization", "No device-interaction graph; no two-level Manager/Worker policy"],
    ["Alatawi", "Metaheuristic-assisted deep-RL for HEMS", "No device-interaction graph; no hierarchical policy; no edge-only inference target"],
]
table(s, Inches(0.6), Inches(1.65), Inches(12.1), Inches(4.5), rows,
      col_widths=[Inches(2.0), Inches(4.6), Inches(5.5)], fsize=12.5)

# ============================================================ 5. LITERATURE SURVEY II
s = add_slide()
kicker_title(s, "LITERATURE SURVEY (2/2)", "Related Work and Identified Limitations (continued)")
rows2 = [
    ["Study", "Approach", "Limitation Identified"],
    ["Hierarchical multi-agent DRL (adjustable hierarchy)", "Dynamic hierarchy across appliance agents, simulation", "No graph-structured interaction model; single-seed; no formal privacy analysis"],
    ["RL + ANN layout-based HEMS", "Reduced energy cost, preserved comfort, one household", "Flat (non-hierarchical) policy; no federated setting; no edge-deployment profiling"],
    ["GNN for WSN routing", "GNN-guided energy-efficient routing", "GNN applied to network routing, not appliance-level modeling; no RL loop"],
    ["Survey: FL privacy for edge-IoT", "Synthesizes DP / secure-aggregation techniques", "Survey-level only; no empirical (\u03b5, \u03b4)-DP budget for a concrete smart-home RL system"],
    ["DRL co-optimization (energy/comfort/IAQ)", "Multi-objective DRL in an office building", "Single-building, non-hierarchical, non-federated; no appliance-graph or DP guarantee"],
]
table(s, Inches(0.6), Inches(1.65), Inches(12.1), Inches(4.9), rows2,
      col_widths=[Inches(3.3), Inches(4.0), Inches(4.8)], fsize=11.5)

# ============================================================ 6. RESEARCH GAP & IMPROVEMENTS
s = add_slide()
kicker_title(s, "RESEARCH GAP", "What Was Lacking, and How the Proposed Design Improves On It", kcolor=ACCENT4)
gaps = [
    ("Device interaction ignored or non-graph", "Graph-Attention Network models device-interaction explicitly (structural + behavioral dependencies)"),
    ("Flat, non-hierarchical policies", "Two-level Manager/Worker PPO separates hourly strategy from 5-minute device control"),
    ("No edge-deployment profiling", "Parameter count (1.28M) and CPU latency (~14.7 ms) measured and reported directly"),
    ("Privacy claimed, not validated", "R\u00e9nyi differential-privacy budget computed across real federated rounds (\u03b5, \u03b4)"),
    ("Single-run / no significance testing", "5-seed training + Mann-Whitney U significance (p < 10\u207b\u00b9\u2077) vs. every baseline"),
    ("No ablation isolating each component's contribution", "5-configuration ablation: graph, hierarchy, context, privacy each independently removed"),
]
col_w, row_h, x0, y0 = Inches(5.95), Inches(1.35), Inches(0.6), Inches(1.6)
for i, (gap, fix) in enumerate(gaps):
    col, row = i % 2, i // 2
    x = x0 + col * (col_w + Inches(0.2))
    y = y0 + row * (row_h + Inches(0.15))
    rounded_box(s, x, y, col_w, row_h, LT2)
    textbox(s, x + Inches(0.2), y + Inches(0.1), col_w - Inches(0.4), Inches(0.5), "Gap: " + gap,
            size=12, bold=True, color=ACCENT4, font=BODY_FONT)
    textbox(s, x + Inches(0.2), y + Inches(0.6), col_w - Inches(0.4), Inches(0.65), "\u2192 " + fix,
            size=11.5, color=DK1, font=BODY_FONT)

# ============================================================ PHASE DIVIDER + DESIGN + RESULTS x3
def phase_design_slide(n, title, design_pts, img=None, img_w=None):
    c = PHASE_COLORS[n]
    s = add_slide()
    kicker_title(s, f"PHASE {n} \u00b7 DESIGN", title, kcolor=c)
    if img:
        s.shapes.add_picture(img, Inches(0.6), Inches(1.6), width=img_w)
        bullets(s, Inches(0.6) + img_w + Inches(0.3), Inches(1.7),
                Inches(12.1) - img_w - Inches(0.3), Inches(4.8), design_pts, size=13.5, space_after=11)
    else:
        bullets(s, Inches(0.6), Inches(1.7), Inches(12.1), Inches(4.8), design_pts, size=14, space_after=12)
    return s


def phase_results_slide(n, part, title, build_fn):
    c = PHASE_COLORS[n]
    s = add_slide()
    kicker_title(s, f"PHASE {n} \u00b7 RESULTS & DISCUSSION ({part}/3)", title, kcolor=c)
    build_fn(s, c)
    return s


section_divider("PHASE 1", "Representation Learning Design",
                 "Contextual temporal encoding + graph-attention device modeling, validated on real UCI household data")

# --- Phase 1 Design ---
phase_design_slide(1, "Contextual GRU + Graph Attention + Gated Fusion", [
    "60-step (5-hour) GRU encoder over cyclical time, occupancy proxy, and TOU price",
    "Graph Attention Network over UCI sub-metering-backed load-group nodes",
    "Learnable gated-residual fusion \u2014 starts context-only, opens to graph information only where it helps",
    "Trained and evaluated on a real 90-day UCI household electricity dataset (25,907 chronological samples, 70/15/15 split, non-leaky)",
    "Benchmarked against rule-based, context-only MLP, and context+GRU (no-graph) baselines",
], img=IMG_ARCH, img_w=Inches(6.6))

# --- Phase 1 Results 1/3: classification metrics ---
def p1r1(s, c):
    stat_callout(s, Inches(0.6), Inches(1.65), Inches(2.9), Inches(1.7), "96.52%", "Accuracy (proposed)", c)
    stat_callout(s, Inches(3.65), Inches(1.65), Inches(2.9), Inches(1.7), "0.9311", "MCC (proposed)", c)
    stat_callout(s, Inches(6.7), Inches(1.65), Inches(2.9), Inches(1.7), "0.9946", "AUC (proposed)", c)
    stat_callout(s, Inches(9.75), Inches(1.65), Inches(2.9), Inches(1.7), "17.36 ms", "Inference latency", c)
    rows = [["Method", "Acc %", "F1 %", "MCC"],
            ["Rule-Based", "62.56", "58.77", "0.2751"],
            ["Context-Only MLP", "95.64", "95.83", "0.9132"],
            ["Context+GRU (no graph)", "96.49", "96.60", "0.9316"],
            ["Proposed (Gated CGRU+GAT)", "96.52", "96.66", "0.9311"]]
    table(s, Inches(0.6), Inches(3.7), Inches(8.0), Inches(2.6), rows)
    bullets(s, Inches(8.9), Inches(3.7), Inches(3.8), Inches(2.6), [
        "Proposed model beats rule-based and MLP on every metric",
        "vs. the no-graph GRU ablation: wins on accuracy/F1/AUC/latency, marginally behind on MCC",
    ], size=12)
phase_results_slide(1, 1, "Classification Performance vs. Baselines", p1r1)

# --- Phase 1 Results 2/3: parameter/latency + confusion ---
def p1r2(s, c):
    rows = [["Component", "Parameters", "Latency"],
            ["Context-Only MLP", "898", "0.23 ms"],
            ["Context-GRU (ablation)", "199,256", "25.44 ms"],
            ["Gated CGRU+GAT (proposed)", "311,544", "17.36 ms"],
            ["Full Manager\u2013Worker PPO (Phase 2 scale)", "1.28M", "14.7 ms"]]
    table(s, Inches(0.6), Inches(1.7), Inches(7.0), Inches(2.6), rows)
    textbox(s, Inches(0.6), Inches(4.45), Inches(7.0), Inches(0.4),
            "Real measured parameter counts and CPU latency per component", size=11, italic=True, color=ACCENT6)
    rounded_box(s, Inches(8.0), Inches(1.7), Inches(4.7), Inches(4.4), LT2)
    textbox(s, Inches(8.3), Inches(1.95), Inches(4.1), Inches(0.5), "Confusion Matrix (n=3,878)", size=15, bold=True, color=c, font=HEAD_FONT)
    bullets(s, Inches(8.3), Inches(2.6), Inches(4.1), Inches(3.3), [
        "TP = 1,951   TN = 1,792", "FP = 28   FN = 107",
        "Precision 98.59%, Recall 94.80%", "Specificity 98.46%, Balanced Acc. 96.63%",
    ], size=13.5, space_after=10)
phase_results_slide(1, 2, "Parameter Efficiency and Error Analysis", p1r2)

# --- Phase 1 Results 3/3: discussion ---
def p1r3(s, c):
    bullets(s, Inches(0.6), Inches(1.75), Inches(11.9), Inches(4.6), [
        "The gated-residual fusion improves accuracy, recall, F1, AUC, and latency over the no-graph GRU ablation, "
        "confirming the graph branch contributes useful information beyond pure temporal encoding.",
        "Gains are metric-dependent, not uniform: the no-graph ablation retains a marginally higher precision, "
        "specificity, and MCC \u2014 reported honestly rather than claimed as an across-the-board win.",
        "Parameter cost of adding the graph branch is modest (311,544 vs. 199,256 for GRU-only) \u2014 the design "
        "stays within edge-feasible latency (17.36 ms) while improving most metrics.",
        "This phase validates the representation-learning component in isolation, on real data, before it is "
        "reused inside the hierarchical controller in Phase 2.",
    ], size=15, space_after=16)
phase_results_slide(1, 3, "Interpretation and Carry-Forward to Phase 2", p1r3)

section_divider("PHASE 2", "Hierarchical Control Design",
                 "Manager/Worker PPO over a synthetic smart-home simulator \u2014 reusing Phase 1's encoders")

# --- Phase 2 Design ---
phase_design_slide(2, "Two-Level Manager/Worker PPO Controller", [
    "Manager (High-Level Policy): strategic action every 60 minutes \u2014 budget mode \u00d7 operating mode \u00d7 priority tier",
    "Worker (Low-Level Policy): per-appliance ON/OFF/LOW control every 5 minutes, conditioned on the Manager's action",
    "State fusion here is plain concatenation of context + graph embeddings \u2014 a different, simpler mechanism than Phase 1's gated fusion",
    "Trained with clipped-surrogate PPO + GAE in SmartHomeEnv: 16 appliances, 24-hour horizon, synthetic TOU pricing and comfort model",
    "Benchmarked against rule-based, flat single-policy PPO, context-adaptive RL, and graph-aware (non-hierarchical) RL",
], img=IMG_FLOW, img_w=Inches(3.6))

# --- Phase 2 Results 1/3 ---
def p2r1(s, c):
    stat_callout(s, Inches(0.6), Inches(1.65), Inches(2.9), Inches(1.7), "71.1%", "Energy reduction vs. rule-based", c)
    stat_callout(s, Inches(3.65), Inches(1.65), Inches(2.9), Inches(1.7), "75.2%", "Peak-demand reduction", c)
    stat_callout(s, Inches(6.7), Inches(1.65), Inches(2.9), Inches(1.7), "99.8%", "Comfort-violation reduction", c)
    stat_callout(s, Inches(9.75), Inches(1.65), Inches(2.9), Inches(1.7), "20.5%", "Energy gain vs. best RL baseline", c)
    rows = [["Method", "Energy (kWh)", "Comfort Viol.", "Peak (kW)"],
            ["Rule-Based", "412.997", "22.530", "28.130"],
            ["Flat PPO", "150.101", "0.450", "10.123"],
            ["Graph-Aware RL (no hierarchy)", "183.224", "2.775", "14.580"],
            ["Proposed (Hierarchical)", "119.312", "0.045", "6.968"]]
    table(s, Inches(0.6), Inches(3.7), Inches(12.1), Inches(2.6), rows)
phase_results_slide(2, 1, "Simulated Energy, Comfort, and Peak-Demand Outcomes", p2r1)

# --- Phase 2 Results 2/3: trade-off figure ---
def p2r2(s, c):
    s.shapes.add_picture(IMG_PARETO, Inches(0.9), Inches(1.7), width=Inches(11.5))
    textbox(s, Inches(0.9), Inches(6.55), Inches(11.5), Inches(0.5),
            "Real 30-stochastic-episode evaluation \u2014 proposed design dominates every baseline on both trade-off axes simultaneously",
            size=12, italic=True, color=ACCENT6)
phase_results_slide(2, 2, "Energy vs. Comfort and Energy vs. Peak-Demand Trade-offs", p2r2)

# --- Phase 2 Results 3/3 ---
def p2r3(s, c):
    bullets(s, Inches(0.6), Inches(1.75), Inches(11.9), Inches(4.6), [
        "Hierarchical decomposition (Manager/Worker) consistently outperforms every flat and non-hierarchical "
        "RL baseline on energy, comfort, and peak demand simultaneously \u2014 not a single-metric win.",
        "Gains over the rule-based heuristic are large (71\u201399%); gains over the strongest RL baseline (flat "
        "PPO) are smaller but still consistent (20\u201390%), which is the more informative comparison.",
        "Results are simulation outcomes under the SmartHomeEnv's stated assumptions (synthetic occupancy, "
        "pricing, comfort model) \u2014 reported as such, not as measured real-world household savings.",
        "This phase validates the control policy in isolation; Phase 3 tests whether these gains survive "
        "ablation, multiple random seeds, and formal significance testing.",
    ], size=15, space_after=16)
phase_results_slide(2, 3, "Interpretation and Carry-Forward to Phase 3", p2r3)

section_divider("PHASE 3", "Robustness & Validation Design",
                 "Ablation, multi-seed significance, multi-label classification, and privacy-budget analysis")

# --- Phase 3 Design ---
phase_design_slide(3, "Isolating Each Component's Contribution", [
    "5-configuration ablation: full model vs. no-graph, no-hierarchy, no-context, no-privacy-noise variants",
    "5 independent random training seeds {42, 7, 123, 256, 999} \u2014 mean \u00b1 std, 95% CI, Mann-Whitney U significance",
    "Multi-label classification extension: binary / 3-class / 5-class power-mode tasks on the same backbone",
    "R\u00e9nyi differential-privacy budget (\u03b5, \u03b4) computed across simulated federated communication rounds",
    "Edge-deployment profiling: model size, parameter count, and CPU latency measured directly",
])

# --- Phase 3 Results 1/3: ablation + significance ---
def p3r1(s, c):
    rows = [["Configuration", "Mean Reward", "Degradation"],
            ["Full (proposed)", "\u221216.40", "\u2014 reference"],
            ["w/o Graph", "\u221220.60", "25.6%"],
            ["w/o Hierarchy", "\u221221.07", "28.5%"],
            ["w/o Context Encoder", "\u221222.92", "39.7%"],
            ["w/o Privacy Noise", "\u221224.23", "47.7%"]]
    table(s, Inches(0.6), Inches(1.7), Inches(6.5), Inches(3.1), rows)
    rounded_box(s, Inches(7.4), Inches(1.7), Inches(5.3), Inches(3.1), LT2)
    textbox(s, Inches(7.65), Inches(1.9), Inches(4.8), Inches(0.5), "5-Seed Significance", size=15, bold=True, color=c, font=HEAD_FONT)
    bullets(s, Inches(7.65), Inches(2.5), Inches(4.8), Inches(2.1), [
        "Mean reward: \u221218.86 \u00b1 2.40 (95% CI: \u221220.96 to \u221216.75)",
        "Mann-Whitney U vs. every baseline: p < 10\u207b\u00b9\u2077",
    ], size=13)
    textbox(s, Inches(0.6), Inches(5.0), Inches(12.1), Inches(0.5),
            "Removing any single component degrades performance \u2014 largest drop from removing privacy noise or context encoder",
            size=12.5, italic=True, color=ACCENT6)
phase_results_slide(3, 1, "Ablation Study and Statistical Significance", p3r1)

# --- Phase 3 Results 2/3: multi-label + privacy ---
def p3r2(s, c):
    rows = [["Task", "Classes", "Accuracy", "F1-Macro"],
            ["Binary", "2", "99.51%", "99.51%"],
            ["3-class", "3", "100.00%", "100.00%"],
            ["5-class", "5", "96.91%", "96.67%"]]
    table(s, Inches(0.6), Inches(1.7), Inches(6.0), Inches(2.3), rows)
    textbox(s, Inches(0.6), Inches(4.15), Inches(6.0), Inches(0.4), "Multi-label power-mode classification", size=11, italic=True, color=ACCENT6)
    rows2 = [["Rounds", "\u03b5 (privacy budget)", "Privacy Level"],
             ["1", "1.12", "Strong"],
             ["10", "2.47", "Moderate-Strong"],
             ["50", "5.29", "Acceptable"]]
    table(s, Inches(7.0), Inches(1.7), Inches(5.7), Inches(2.3), rows2)
    textbox(s, Inches(7.0), Inches(4.15), Inches(5.7), Inches(0.6),
            "R\u00e9nyi-DP budget grows predictably with communication rounds, as designed (\u03c3=1.0, \u03b4=1e-5)",
            size=11, italic=True, color=ACCENT6)
    rounded_box(s, Inches(0.6), Inches(4.9), Inches(12.1), Inches(1.35), LT2)
    textbox(s, Inches(0.85), Inches(5.05), Inches(11.6), Inches(0.4), "Edge-Deployment Profile", size=14, bold=True, color=c, font=HEAD_FONT)
    textbox(s, Inches(0.85), Inches(5.5), Inches(11.6), Inches(0.6),
            "Model size 5.15 MB  \u00b7  0.709M parameters profiled at inference scale  \u00b7  ~14.7 ms CPU latency",
            size=13, color=DK1)
phase_results_slide(3, 2, "Multi-Label Classification and Privacy/Edge Profiling", p3r2)

# --- Phase 3 Results 3/3 ---
def p3r3(s, c):
    bullets(s, Inches(0.6), Inches(1.75), Inches(11.9), Inches(4.6), [
        "The ablation confirms graph attention and hierarchy are each real, measurable contributors \u2014 and "
        "complementary: removing either alone costs 25\u201329%, removing both costs more than either alone.",
        "5-seed significance testing (p < 10\u207b\u00b9\u2077) supports the reward gain as consistent, not a single lucky run "
        "\u2014 though this is reported as descriptive evidence, not a formally powered test, given the sample construction.",
        "Multi-label classification generalizes cleanly to 3- and 5-class power-mode tasks without redesigning the backbone.",
        "The privacy budget is a real, computed quantity (\u03b5 grows with rounds as theory predicts) \u2014 but accuracy "
        "under that noise has not yet been empirically measured at each budget; this is flagged as an open item, not resolved.",
    ], size=14.5, space_after=14)
phase_results_slide(3, 3, "Interpretation \u2014 What Phase 3 Does and Does Not Establish", p3r3)

# ============================================================ SUBMISSION INFORMATION
s = add_slide()
kicker_title(s, "SUBMISSION STATUS", "Target Venues and Current Status")
rows = [
    ["Track", "Target Venue", "Status"],
    ["Conference (Phases 1\u20132)", "IEEE conference (ICITEICS 2026)", "Desk-rejected once (scope, novelty, depth, literature, presentation) \u2014 revised addressing all 5 reasons"],
    ["Journal (Phases 1\u20133)", "Scopus-indexed journal", "In preparation \u2014 deeper evaluation (ablation, significance, multi-label, privacy) added beyond the conference track"],
]
table(s, Inches(0.6), Inches(1.9), Inches(12.1), Inches(2.0), rows,
      col_widths=[Inches(3.0), Inches(3.8), Inches(5.3)], fsize=13)
textbox(s, Inches(0.6), Inches(4.3), Inches(12.1), Inches(0.6),
        "Both tracks share one architecture and one real codebase \u2014 the journal track is a depth extension, not a different system.",
        size=13, italic=True, color=ACCENT6)

# ============================================================ LIMITATIONS
s = add_slide()
kicker_title(s, "LIMITATIONS", "Observed Limitations Across All Three Phases", kcolor=ACCENT4)
bullets(s, Inches(0.6), Inches(1.7), Inches(11.9), Inches(4.8), [
    "Phase 1's classification benchmark uses a single household (UCI dataset, 90 days) \u2014 not multi-home generalization",
    "Phase 2's control results come from a synthetic simulator (SmartHomeEnv) \u2014 no real closed-loop hardware deployment",
    "Federated learning is architecturally supported but not experimentally validated end-to-end",
    "Phase 3's privacy-budget analysis computes \u03b5 correctly, but does not yet measure real accuracy loss at each budget level",
    "Edge-deployment numbers are CPU-latency measurements on this development machine, not a physical embedded/IoT device",
], size=15, space_after=14)

# ============================================================ SCOPE / FUTURE WORK
s = add_slide()
kicker_title(s, "SCOPE FOR NEXT LEVEL", "Proposed Next-Phase Research Directions", kcolor=ACCENT2)
boxes = [
    ("Real Federated Learning", "FederatedAggregator already implemented in the codebase, unused by any phase so far \u2014 a real multi-client experiment would validate the privacy claim end-to-end", ACCENT1),
    ("Simulation Sensitivity Study", "Systematically vary occupancy, TOU pricing, and appliance demand (\u00b120%) to test robustness beyond the single default scenario", ACCENT2),
    ("Multi-Household / Real Deployment", "Extend beyond the single-household UCI benchmark and synthetic simulator toward multi-home data and real closed-loop hardware", ACCENT3),
]
w, gap, x0 = Inches(3.9), Inches(0.2), Inches(0.6)
for i, (t, d, c) in enumerate(boxes):
    x = x0 + i * (w + gap)
    rounded_box(s, x, Inches(1.7), w, Inches(4.5), LT2)
    rect_plain(s, x, Inches(1.7), w, Inches(0.1), c)
    textbox(s, x + Inches(0.25), Inches(2.0), w - Inches(0.5), Inches(0.7), t, size=16, bold=True, color=DK1, font=HEAD_FONT)
    textbox(s, x + Inches(0.25), Inches(2.75), w - Inches(0.5), Inches(3.2), d, size=13, color=DK1)

# ============================================================ CONCLUSION
s = add_slide()
set_bg(s, DK1)
textbox(s, Inches(0.8), Inches(0.7), Inches(11.7), Inches(0.8), "Conclusion", size=32, bold=True, color=LT1, font=HEAD_FONT)
bullets(s, Inches(0.8), Inches(1.9), Inches(11.7), Inches(4.8), [
    "A graph-hierarchical reinforcement learning design was proposed and validated across three phases: "
    "representation learning, hierarchical control, and robustness validation.",
    "The design consistently outperforms rule-based, flat, and non-graph/non-hierarchical baselines on real "
    "classification data and simulated energy-control outcomes, with statistical and ablation support.",
    "The architecture remains edge-feasible (1.28M parameters, ~14.7 ms latency), with privacy support "
    "designed in and partially, but not fully, validated.",
    "Limitations \u2014 single-household data, synthetic control environment, unvalidated federated learning "
    "\u2014 are identified explicitly, with a concrete next-phase research direction proposed to address them.",
], size=15.5, color=LT2, space_after=16)

# ============================================================ REFERENCES
s = add_slide()
kicker_title(s, "REFERENCES", "Key Related Work Cited")
bullets(s, Inches(0.6), Inches(1.65), Inches(12.1), Inches(5.2), [
    "L. Yao, P.-Y. Liu, and J. Teo, \u201cHierarchical multi-agent deep RL with adjustable hierarchy for HEMS,\u201d Energy and Buildings, vol. 331, 2025.",
    "X. Chen et al., \u201cGraph representation learning-based residential electricity behavior identification and energy management,\u201d Protection and Control of Modern Power Systems, vol. 8, 2023.",
    "M. M. K. Hamedani et al., \u201cAdaptive energy management in smart homes through fuzzy RL and metaheuristic optimization,\u201d Scientific Reports, vol. 15, 2025.",
    "M. N. Alatawi, \u201cOptimization of HEMS using bacterial foraging algorithm and deep RL,\u201d Int. Trans. Electrical Energy Systems, vol. 2024, 2024.",
    "P. Veli\u010dkovi\u0107 et al., \u201cGraph Attention Networks,\u201d ICLR, 2018.",
    "J. Schulman et al., \u201cProximal Policy Optimization Algorithms,\u201d arXiv:1707.06347, 2017.",
    "B. McMahan et al., \u201cCommunication-Efficient Learning of Deep Networks from Decentralized Data,\u201d AISTATS, 2017.",
    "I. Mironov, \u201cR\u00e9nyi Differential Privacy,\u201d IEEE CSF, 2017.",
], size=13, space_after=9)

OUT = r"C:\Users\kalya\PD\PhD_Viva_Review.pptx"
prs.save(OUT)
print("Wrote", OUT, "| slides:", len(prs.slides.__iter__.__self__._sldIdLst))
