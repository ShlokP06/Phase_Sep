"""
Run this script to generate the presentation .pptx file.
    pip install python-pptx
    python report/create_presentation.py
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import copy

# ── Color palette ──────────────────────────────────────────────────────────────
NAVY   = RGBColor(0x0D, 0x2B, 0x55)   # slide background / title bar
BLUE   = RGBColor(0x1A, 0x6B, 0xB5)   # accents
LIGHT  = RGBColor(0xE8, 0xF2, 0xFF)   # light background boxes
WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
GOLD   = RGBColor(0xF5, 0xA6, 0x23)   # highlight
GRAY   = RGBColor(0x55, 0x55, 0x55)
GREEN  = RGBColor(0x21, 0x96, 0x53)

prs = Presentation()
prs.slide_width  = Inches(13.33)
prs.slide_height = Inches(7.5)

BLANK = prs.slide_layouts[6]  # completely blank layout

# ── Helper functions ───────────────────────────────────────────────────────────

def add_rect(slide, l, t, w, h, fill=None, line=None, line_w=Pt(0)):
    shape = slide.shapes.add_shape(1, Inches(l), Inches(t), Inches(w), Inches(h))
    shape.line.width = line_w
    if fill:
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
    else:
        shape.fill.background()
    if line:
        shape.line.color.rgb = line
    else:
        shape.line.fill.background()
    return shape

def add_text(slide, text, l, t, w, h,
             size=18, bold=False, color=WHITE, align=PP_ALIGN.LEFT,
             italic=False, wrap=True):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb

def slide_bg(slide, color=NAVY):
    add_rect(slide, 0, 0, 13.33, 7.5, fill=color)

def header_bar(slide, title, subtitle=None):
    add_rect(slide, 0, 0, 13.33, 1.3, fill=NAVY)
    add_text(slide, title, 0.3, 0.05, 12.5, 0.7,
             size=28, bold=True, color=WHITE, align=PP_ALIGN.LEFT)
    if subtitle:
        add_text(slide, subtitle, 0.3, 0.75, 12.5, 0.45,
                 size=14, color=GOLD, align=PP_ALIGN.LEFT)

def bullet_box(slide, title, bullets, l, t, w, h,
               title_color=BLUE, bullet_color=RGBColor(0x22,0x22,0x22),
               bg=LIGHT, icon="▸"):
    add_rect(slide, l, t, w, h, fill=bg, line=BLUE, line_w=Pt(1.2))
    add_text(slide, title, l+0.1, t+0.05, w-0.2, 0.38,
             size=14, bold=True, color=title_color)
    tb = slide.shapes.add_textbox(Inches(l+0.1), Inches(t+0.42),
                                  Inches(w-0.2), Inches(h-0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    for b in bullets:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_before = Pt(3)
        run = p.add_run()
        run.text = f"{icon}  {b}"
        run.font.size = Pt(11.5)
        run.font.color.rgb = bullet_color

def divider(slide, t, color=BLUE):
    add_rect(slide, 0.3, t, 12.73, 0.04, fill=color)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 1 — Title
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
add_rect(s, 0, 0, 13.33, 7.5, fill=NAVY)
# Decorative stripe
add_rect(s, 0, 5.8, 13.33, 0.12, fill=GOLD)
add_rect(s, 0, 5.92, 13.33, 1.58, fill=RGBColor(0x08,0x1C,0x3B))

add_text(s, "Predicting Protein Saturation Concentration", 0.6, 1.3, 12.0, 0.8,
         size=34, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
add_text(s, "via Deep Learning and Biophysical Modelling", 0.6, 2.0, 12.0, 0.6,
         size=28, bold=True, color=GOLD, align=PP_ALIGN.CENTER)
divider(s, 2.72, BLUE)
add_text(s,
         "Integrating CASPULE Sticker-Spacer Physics  ·  ESM-2 Sequence Embeddings  ·  AlphaFold3 Structure",
         0.6, 2.85, 12.0, 0.5, size=14, color=RGBColor(0xBB,0xD4,0xF0),
         align=PP_ALIGN.CENTER)
add_text(s, "Shlok  |  Department of Chemical Engineering", 0.6, 5.95, 12.0, 0.4,
         size=13, color=RGBColor(0xCC,0xCC,0xCC), align=PP_ALIGN.CENTER)
add_text(s, "Preliminary Report  —  2026", 0.6, 6.3, 12.0, 0.4,
         size=12, color=GOLD, align=PP_ALIGN.CENTER)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 2 — Motivation
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
add_rect(s, 0, 0, 13.33, 7.5, fill=WHITE)
header_bar(s, "Why Predict Csat?", "The biology and computational challenge of liquid–liquid phase separation")

bullet_box(s, "What is LLPS?",
    ["Proteins condense into membrane-less organelles (stress granules, nucleoli, P-bodies)",
     "Governed by a two-phase boundary — dense phase + dilute phase",
     "Csat = protein concentration at the phase boundary",
     "Below Csat: homogeneous solution  |  Above Csat: condensate forms"],
    0.3, 1.45, 6.1, 2.6)

bullet_box(s, "Why Does It Matter?",
    ["ALS, FTD, cancer — driven by dysregulated condensates",
     "Drug design: modulate Csat to dissolve pathological aggregates",
     "Synthetic biology: engineer condensates as reaction compartments"],
    6.6, 1.45, 6.4, 2.6)

bullet_box(s, "The Computational Gap",
    ["Measuring Csat experimentally is slow, expensive, condition-sensitive",
     "No general sequence-to-Csat predictor exists yet",
     "ESM-2 + sticker-spacer physics + AlphaFold3 now make this tractable"],
    0.3, 4.2, 12.7, 2.0, bg=RGBColor(0xFF, 0xF8, 0xE1))

add_rect(s, 0.3, 4.2, 12.7, 2.0, fill=RGBColor(0xFF, 0xF8, 0xE1), line=GOLD, line_w=Pt(1.5))
add_text(s, "Our Goal", 0.4, 4.25, 3.0, 0.35, size=13, bold=True, color=RGBColor(0x8B,0x60,0x00))
tb = s.shapes.add_textbox(Inches(0.4), Inches(4.65), Inches(12.5), Inches(1.4))
tf = tb.text_frame; tf.word_wrap = True
for txt, sz, bd, col in [
    ("Amino acid sequence  →  log₁₀(Csat)", 18, True, NAVY),
    ("   using ESM-2 embeddings + CASPULE sticker-spacer features + AlphaFold3 structural annotations", 12, False, GRAY),
]:
    p = tf.paragraphs[0] if txt == "Amino acid sequence  →  log₁₀(Csat)" else tf.add_paragraph()
    r = p.add_run(); r.text = txt; r.font.size = Pt(sz); r.font.bold = bd; r.font.color.rgb = col

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 3 — Paper 1: CASPULE
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
add_rect(s, 0, 0, 13.33, 7.5, fill=WHITE)
header_bar(s, "Paper 1: CASPULE  (Chattaraj et al., 2025 — Harvard)",
           "Condensate Analysis of Sticker Spacer Polymers Using the LAMMPS Engine")

bullet_box(s, "Core Idea: Sticker-Spacer Decomposition",
    ["Every protein residue is either a STICKER or a SPACER",
     "Stickers: Aromatic (F,Y,W) + Charged (K,R,D,E) → form specific reversible bonds",
     "Spacers: remaining residues → non-specific cohesion only",
     "Key constraint: each sticker has valency = 1 (bonds at most ONE partner at a time)"],
    0.3, 1.45, 8.0, 2.65)

# Sticker-spacer visual
add_rect(s, 8.55, 1.45, 4.5, 2.65, fill=LIGHT, line=BLUE, line_w=Pt(1))
add_text(s, "Chain schematic", 8.65, 1.50, 4.2, 0.35, size=12, bold=True, color=BLUE)
# Draw beads
colors_beads = [BLUE,GRAY,GRAY,GOLD,GRAY,BLUE,GRAY,GRAY,GOLD,GRAY,BLUE,GRAY]
for i, c in enumerate(colors_beads):
    add_rect(s, 8.65 + i*0.33, 2.1, 0.28, 0.28, fill=c)
add_text(s, "●  Sticker (F/Y/W/K/R/D/E)    ●  Spacer",
         8.65, 2.5, 4.2, 0.3, size=10, color=GRAY)
add_text(s, "Valency = 1:\nSticker can bond only ONE partner\n→ kinetic arrest, metastable droplets",
         8.65, 2.85, 4.2, 1.1, size=11, color=RGBColor(0x33,0x33,0x33))

bullet_box(s, "Pipeline: Setup → Simulate → Analyse",
    ["Step 1: Build sticker-spacer polymer, pack chains with Moltemplate + PACKMOL",
     "Step 2: Langevin dynamics in LAMMPS (NVE + fix langevin, T=310K)",
     "Step 3: Cluster size distribution, sticker saturation, radial density via graph analysis"],
    0.3, 4.25, 6.1, 2.55)

bullet_box(s, "Key Finding",
    ["Es drives cluster formation (primary); Ens controls compaction (secondary)",
     "Sticker saturation plateaus before full compaction → two distinct timescales",
     "Spacers alone CANNOT trigger LLPS — stickers are essential",
     "Valency-1 constraint produces metastable multi-droplet states not seen with LJ alone"],
    6.6, 4.25, 6.4, 2.55, bg=RGBColor(0xE8,0xFF,0xEE))

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 4 — Physical Parameters
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
add_rect(s, 0, 0, 13.33, 7.5, fill=WHITE)
header_bar(s, "Physical Parameters and Their Significance",
           "Quantities that control whether and at what concentration a protein phase-separates")

params = [
    ("Es  — Specific Sticker Energy", BLUE,
     ["Well-depth of shifted-harmonic sticker-sticker bond",
      "Primary driver: controls ONSET of phase separation",
      "Low Es (2-4 kT) → dispersed  |  Med (6 kT) → droplets  |  High (>8 kT) → gel",
      "Sequence proxy: aromatic fraction fFYW + total sticker fraction"]),
    ("Ens — Non-Specific LJ Cohesion", RGBColor(0x6A,0x0D,0xAD),
     ["Lennard-Jones well-depth for ALL bead pairs (spacers + stickers)",
      "Secondary driver: controls dense-phase COMPACTION and density",
      "Higher Ens → more compact cluster → lower dilute-phase Csat",
      "Sequence proxy: hydrophobic fraction fVILMFA"]),
    ("κ — Charge Patterning", RGBColor(0xB5,0x45,0x00),
     ["Measures blockiness of charge distribution (Das & Pappu, 2013)",
      "κ=0 (alternating) → intra-chain satisfaction → suppresses LLPS → high Csat",
      "κ=1 (blocky) → inter-chain attraction → promotes LLPS → low Csat",
      "Computed from sequence in O(N) time"]),
    ("Sticker Spacing Pattern", GREEN,
     ["Valency-1 constraint means spacing matters, not just sticker count",
      "Uniform spacing → efficient inter-chain crosslinking → low Csat",
      "Clustered stickers → local valency exhaustion → high Csat",
      "Features: mean and std of inter-sticker gap (normalised by length N)"]),
]

for i, (title, col, bullets) in enumerate(params):
    row, col_idx = divmod(i, 2)
    x = 0.3 + col_idx * 6.55
    y = 1.45 + row * 3.0
    add_rect(s, x, y, 6.4, 2.8, fill=LIGHT, line=col, line_w=Pt(1.8))
    add_text(s, title, x+0.12, y+0.07, 6.1, 0.38, size=13, bold=True, color=col)
    tb = s.shapes.add_textbox(Inches(x+0.12), Inches(y+0.48), Inches(6.1), Inches(2.2))
    tf = tb.text_frame; tf.word_wrap = True; first=True
    for b in bullets:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        r = p.add_run(); r.text = f"▸  {b}"; r.font.size = Pt(11.5)
        r.font.color.rgb = RGBColor(0x22,0x22,0x22)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 5 — Paper 2: DIAMOND DeepClust
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
add_rect(s, 0, 0, 13.33, 7.5, fill=WHITE)
header_bar(s, "Paper 2: DIAMOND DeepClust  (Buchfink et al., Nature Methods 2026)",
           "Ultra-fast clustering of the protein universe — used here for dataset splitting")

bullet_box(s, "What It Does",
    ["Clusters protein sequences at any identity threshold using cascaded DIAMOND v.2 alignment",
     "Applied to 19 billion biosphere proteins → 544 million non-singleton clusters",
     "36× faster than MMseqs2, comparable sensitivity (68.6% vs 62.3%)",
     "Linear mode scales to trillions of sequences on distributed compute"],
    0.3, 1.45, 6.1, 2.8)

bullet_box(s, "Performance (NR database, 546M sequences)",
    ["DIAMOND DeepClust: 19 hours  |  Sensitivity 68.6%  |  Precision 95.5%",
     "MMseqs2: 29 days  |  Sensitivity 62.3%  |  Precision 95.5%",
     "FLSHclust: 17 days  |  Sensitivity 49.7%  |  Precision 96.5%",
     "Also improves AlphaFold2 pLDDT by avg +7.73 for rare sequences"],
    6.6, 1.45, 6.4, 2.8, bg=RGBColor(0xE8,0xFF,0xEE))

bullet_box(s, "Why It Matters for Our Project",
    ["Csat datasets are SMALL (~200-1000 proteins). Data leakage = artificial inflation of test accuracy",
     "Solution: cluster all labelled proteins at 30% identity; assign WHOLE clusters to train/val/test",
     "DIAMOND DeepClust makes this fast and reliable even as our dataset grows",
     "Also: richer MSAs from DeepClust database could improve AlphaFold3 predictions for IDR-rich proteins"],
    0.3, 4.4, 12.7, 2.5, bg=RGBColor(0xFF,0xF3,0xCD))
add_rect(s, 0.3, 4.4, 12.7, 2.5, fill=None, line=GOLD, line_w=Pt(1.5))

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 6 — AlphaFold3
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
add_rect(s, 0, 0, 13.33, 7.5, fill=WHITE)
header_bar(s, "AlphaFold3 — Structural Features for Csat Prediction",
           "Abramson et al., Nature 2024  |  Access application submitted")

outputs = [
    (".cif file\n3D coordinates", BLUE,
     "Cα distance matrix (N×N)\nContact map at 8Å threshold\nSecondary structure (via DSSP)"),
    ("pLDDT\nPer-residue [0-100]", RGBColor(0x6A,0x0D,0xAD),
     "< 50 → intrinsically disordered (IDR)\nIDRs = exposed stickers → low Csat\nBest single AF3 feature for LLPS"),
    ("PAE matrix\nN×N positional error", RGBColor(0xB5,0x45,0x00),
     "High PAE between domains → flexible linker\nEncodes multi-domain architecture\nRelevant for multivalent LLPS"),
]

for i, (title, col, desc) in enumerate(outputs):
    x = 0.3 + i * 4.3
    add_rect(s, x, 1.4, 4.1, 1.3, fill=col)
    add_text(s, title, x+0.1, 1.45, 3.9, 1.2, size=14, bold=True,
             color=WHITE, align=PP_ALIGN.CENTER)
    add_rect(s, x, 2.72, 4.1, 1.7, fill=LIGHT, line=col, line_w=Pt(1.2))
    add_text(s, desc, x+0.1, 2.77, 3.9, 1.6, size=12, color=GRAY)

# How used
add_rect(s, 0.3, 4.6, 12.7, 2.6, fill=LIGHT, line=BLUE, line_w=Pt(1))
add_text(s, "How We Use AF3 in the Model", 0.45, 4.65, 8.0, 0.38,
         size=14, bold=True, color=BLUE)
steps = [
    ("pLDDT [N]", "1D CNN over sequence", "[64-dim] disorder pattern vector"),
    ("Contact map [N×N]", "Pool: mean, std, fraction<8Å", "3 scalars → compactness"),
    ("(Future) PAE [N×N]", "Spectral embedding or GNN", "Domain-level flexibility"),
]
for j, (inp, proc, out) in enumerate(steps):
    y = 5.1 + j * 0.55
    add_text(s, f"▸  {inp}", 0.45, y, 3.5, 0.48, size=12, color=NAVY)
    add_text(s, f"→  {proc}", 4.0, y, 4.0, 0.48, size=12, color=GRAY)
    add_text(s, f"→  {out}", 8.1, y, 4.8, 0.48, size=12, color=GREEN, bold=True)

add_text(s, "⚠  AF3 access pending. ESMFold (open-source) available as interim substitute with identical feature extraction.",
         0.3, 7.1, 12.7, 0.35, size=11, color=RGBColor(0xAA,0x55,0x00), italic=True)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 7 — Model Architecture
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
add_rect(s, 0, 0, 13.33, 7.5, fill=WHITE)
header_bar(s, "Proposed Architecture",
           "Multi-modal deep learning model: sequence + physics + structure → Csat")

# Draw architecture diagram using shapes
boxes = [
    # (label, x, y, w, h, fill, text_color)
    ("Amino acid\nsequence", 0.25, 3.2, 1.8, 0.8, NAVY, WHITE),
    ("ESM-2\n(650M params)", 2.5, 1.5, 2.0, 0.8, BLUE, WHITE),
    ("Sticker-Spacer\nfeatures", 2.5, 3.2, 2.0, 0.8, RGBColor(0x6A,0x0D,0xAD), WHITE),
    ("AlphaFold3\noutputs", 2.5, 4.9, 2.0, 0.8, RGBColor(0xB5,0x45,0x00), WHITE),
    ("Mean pool\n[1280]", 5.1, 1.5, 1.8, 0.8, LIGHT, BLUE),
    ("Scalars\n[10]", 5.1, 3.2, 1.8, 0.8, LIGHT, RGBColor(0x6A,0x0D,0xAD)),
    ("CNN encoder\n[64]", 5.1, 4.9, 1.8, 0.8, LIGHT, RGBColor(0xB5,0x45,0x00)),
    ("Concat\n[1354]", 7.5, 3.2, 1.7, 0.8, RGBColor(0xDD,0xEE,0xFF), NAVY),
    ("MLP\n256 → 128", 9.7, 3.2, 1.7, 0.8, BLUE, WHITE),
    ("log₁₀(Csat)", 11.9, 3.2, 1.2, 0.8, GREEN, WHITE),
]

for label, x, y, w, h, fill, tc in boxes:
    add_rect(s, x, y, w, h, fill=fill, line=RGBColor(0xAA,0xAA,0xAA), line_w=Pt(0.8))
    add_text(s, label, x+0.05, y+0.05, w-0.1, h-0.1,
             size=11, bold=True, color=tc, align=PP_ALIGN.CENTER)

# Arrows — horizontal connectors
arrow_pairs = [
    (2.05, 3.6,  2.5, 3.6),   # seq → ESM block (angled handled by visual)
    (4.5,  1.9,  5.1, 1.9),
    (4.5,  3.6,  5.1, 3.6),
    (4.5,  5.3,  5.1, 5.3),
    (6.9,  1.9,  7.5, 3.6),
    (6.9,  3.6,  7.5, 3.6),
    (6.9,  5.3,  7.5, 3.6),
    (9.2,  3.6,  9.7, 3.6),
    (11.4, 3.6, 11.9, 3.6),
]
for x1, y1, x2, y2 in arrow_pairs:
    line_shape = s.shapes.add_connector(1,
        Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line_shape.line.color.rgb = BLUE
    line_shape.line.width = Pt(1.5)

# Feature dim labels
add_text(s, "dim: 1280", 5.05, 2.35, 1.9, 0.3, size=9, color=GRAY, align=PP_ALIGN.CENTER)
add_text(s, "dim: 10", 5.05, 4.05, 1.9, 0.3, size=9, color=GRAY, align=PP_ALIGN.CENTER)
add_text(s, "dim: 64", 5.05, 5.75, 1.9, 0.3, size=9, color=GRAY, align=PP_ALIGN.CENTER)

# Loss
add_rect(s, 0.3, 6.4, 12.7, 0.75, fill=RGBColor(0xF0,0xF4,0xFF), line=BLUE, line_w=Pt(0.8))
add_text(s,
         "Training:  MSE loss on log₁₀(Csat)  |  AdamW optimiser  |  Cosine LR schedule  |"
         "  Pearson R on validation set  |  Dataset splits via DIAMOND DeepClust (30% identity)",
         0.4, 6.45, 12.5, 0.65, size=11, color=NAVY)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 8 — Sticker-Spacer Feature Engineering
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
add_rect(s, 0, 0, 13.33, 7.5, fill=WHITE)
header_bar(s, "Sticker-Spacer Feature Engineering",
           "src/features/sticker_spacer.py  — physics-grounded scalars from sequence alone")

rows = [
    ("fFYW — Aromatic fraction",     "F, Y, W content",           "Es proxy",    "Higher → stronger sticker bonds → lower Csat"),
    ("fKR  — Positive charge frac.", "K, R content",              "Es proxy",    "Electrostatic sticker density"),
    ("fDE  — Negative charge frac.", "D, E content",              "Es proxy",    "Electrostatic sticker density"),
    ("Net charge",                   "fKR − fDE",                 "Repulsion",   "High net charge → intra-chain repulsion → high Csat"),
    ("fVILMFA — Hydrophobic frac.",  "V,I,L,M,F,A content",      "Ens proxy",   "Bulk cohesion; compact dense phase → lower Csat"),
    ("Sticker fraction",             "Aromatic + charged / N",    "Es combined", "Combined sticker density along chain"),
    ("Mean sticker gap",             "Mean(Δpos) / N",            "Valency pat.","Low gap → dense stickers → efficient crosslinking"),
    ("Std sticker gap",              "Std(Δpos) / N",             "Valency pat.","Regularity of sticker spacing"),
    ("κ — Charge kappa",             "Das & Pappu 2013 formula",  "Charge block","High κ → blocky → promotes LLPS → low Csat"),
    ("Length N",                     "len(sequence)",             "Multivalency","Longer chains → more stickers → more crosslinks"),
]

add_rect(s, 0.3, 1.35, 12.73, 0.5, fill=NAVY)
for j, header in enumerate(["Feature", "From sequence", "Maps to", "Effect on Csat"]):
    add_text(s, header, [0.35, 3.5, 6.8, 9.1][j], 1.4, [3.1, 3.3, 2.25, 3.95][j], 0.4,
             size=11, bold=True, color=WHITE)

for i, (feat, src, maps, effect) in enumerate(rows):
    bg = LIGHT if i % 2 == 0 else WHITE
    y = 1.85 + i * 0.48
    add_rect(s, 0.3, y, 12.73, 0.48, fill=bg)
    vals = [feat, src, maps, effect]
    xs = [0.35, 3.5, 6.8, 9.1]
    ws = [3.1, 3.3, 2.25, 3.95]
    for j, (v, x, w) in enumerate(zip(vals, xs, ws)):
        col = BLUE if j == 2 else RGBColor(0x22,0x22,0x22)
        bold = j == 2
        add_text(s, v, x, y+0.03, w, 0.42, size=10.5, color=col, bold=bold)

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 9 — Implementation Status
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
add_rect(s, 0, 0, 13.33, 7.5, fill=WHITE)
header_bar(s, "Current Implementation Status",
           "proteins_sep/ repository — all core modules in place")

done = [
    ("src/features/sticker_spacer.py", "10 physics-grounded scalar features from sequence"),
    ("src/features/af3_parser.py",     "Parse .cif + *_confidences.json → pLDDT, contact map, Cα coords"),
    ("src/features/esm_embedder.py",   "ESM-2 per-residue embeddings with mean-pooling"),
    ("src/data/dataset.py",            "CsatDataset class; lazy-loads .pt feature files; from_csv()"),
    ("src/models/af3_encoder.py",      "1D CNN over pLDDT + contact map statistics → [64]"),
    ("src/models/csat_model.py",       "CsatPredictor: concat → 2-layer MLP → log₁₀(Csat)"),
    ("train.py",                       "AdamW + cosine LR, MSE loss, Pearson R, wandb logging, checkpointing"),
    ("scripts/featurize.py",           "Batch AF3 feature extraction over directory of outputs"),
    ("tests/",                         "Unit tests for parser and model forward pass"),
]

pending = [
    ("Dataset acquisition",     "Mittag lab (FUS/hnRNPA1), Hardenberg 2021, LLPSDB v2, PhaSepDB"),
    ("Dataset splitting",       "DIAMOND DeepClust at 30% identity threshold"),
    ("AlphaFold3 access",       "Application submitted — ESMFold available as interim substitute"),
    ("Model training & tuning", "Once labelled Csat data is assembled"),
]

add_rect(s, 0.3, 1.4, 6.2, 5.75, fill=RGBColor(0xE8,0xFF,0xEE), line=GREEN, line_w=Pt(1.2))
add_text(s, "✓  Completed", 0.4, 1.45, 5.9, 0.38, size=13, bold=True, color=GREEN)
tb = s.shapes.add_textbox(Inches(0.4), Inches(1.88), Inches(6.0), Inches(5.1))
tf = tb.text_frame; tf.word_wrap = True; first=True
for fname, desc in done:
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    first = False
    p.space_before = Pt(4)
    r = p.add_run(); r.text = f"▸  {fname}"; r.font.size = Pt(11); r.font.bold = True
    r.font.color.rgb = NAVY
    p2 = tf.add_paragraph()
    r2 = p2.add_run(); r2.text = f"    {desc}"; r2.font.size = Pt(10)
    r2.font.color.rgb = GRAY

add_rect(s, 6.8, 1.4, 6.2, 5.75, fill=RGBColor(0xFF,0xF8,0xE1), line=GOLD, line_w=Pt(1.2))
add_text(s, "⏳  Pending", 6.9, 1.45, 5.9, 0.38, size=13, bold=True, color=RGBColor(0x8B,0x60,0x00))
tb2 = s.shapes.add_textbox(Inches(6.9), Inches(1.88), Inches(6.0), Inches(5.1))
tf2 = tb2.text_frame; tf2.word_wrap = True; first=True
for task, detail in pending:
    p = tf2.paragraphs[0] if first else tf2.add_paragraph()
    first = False
    p.space_before = Pt(8)
    r = p.add_run(); r.text = f"▸  {task}"; r.font.size = Pt(12); r.font.bold = True
    r.font.color.rgb = RGBColor(0x8B,0x60,0x00)
    p2 = tf2.add_paragraph()
    r2 = p2.add_run(); r2.text = f"    {detail}"; r2.font.size = Pt(11)
    r2.font.color.rgb = GRAY

# ══════════════════════════════════════════════════════════════════════════════
# SLIDE 10 — Summary & Next Steps
# ══════════════════════════════════════════════════════════════════════════════
s = prs.slides.add_slide(BLANK)
add_rect(s, 0, 0, 13.33, 7.5, fill=NAVY)
add_rect(s, 0, 5.7, 13.33, 0.1, fill=GOLD)

add_text(s, "Summary & Next Steps", 0.5, 0.3, 12.3, 0.7,
         size=30, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
divider(s, 1.05, GOLD)

summary_pts = [
    "CASPULE gives us the physics: Es (sticker bonds) and Ens (cohesion) determine Csat",
    "DIAMOND DeepClust gives us honest evaluation: identity-based train/test splits",
    "AlphaFold3 gives us structural context: pLDDT identifies IDRs (the key LLPS drivers)",
    "ESM-2 gives us evolutionary sequence context in a 1280-dim embedding",
    "All four streams are integrated into a single MLP regression model — fully implemented",
]
tb = s.shapes.add_textbox(Inches(0.6), Inches(1.25), Inches(12.1), Inches(3.0))
tf = tb.text_frame; tf.word_wrap = True; first=True
for pt in summary_pts:
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    first = False; p.space_before = Pt(5)
    r = p.add_run(); r.text = f"✓  {pt}"; r.font.size = Pt(13.5); r.font.color.rgb = WHITE

add_rect(s, 0.5, 4.35, 12.33, 1.15, fill=RGBColor(0x14,0x3C,0x70), line=GOLD, line_w=Pt(1.2))
add_text(s, "Immediate Next Steps", 0.65, 4.4, 8.0, 0.38, size=13, bold=True, color=GOLD)
next_steps = "1. Acquire Csat datasets (Hardenberg 2021, LLPSDB, Mittag lab)   "
next_steps += "2. Run DIAMOND DeepClust to split   "
next_steps += "3. Train baseline ESM-2 + sticker-spacer model   "
next_steps += "4. Add AF3 features once access granted"
add_text(s, next_steps, 0.65, 4.82, 12.0, 0.58, size=12, color=WHITE)

add_text(s, "Thank you  —  Questions?", 0.5, 5.85, 12.33, 0.6,
         size=22, bold=True, color=GOLD, align=PP_ALIGN.CENTER)
add_text(s, "Shlok  |  Department of Chemical Engineering  |  " + "2026",
         0.5, 6.55, 12.33, 0.45,
         size=12, color=RGBColor(0xBB,0xD4,0xF0), align=PP_ALIGN.CENTER)

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = "report/presentation.pptx"
prs.save(out_path)
print(f"Saved: {out_path}")
