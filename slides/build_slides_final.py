"""Final submitted deck: the presented Deep Learning Day deck with corrections. Output: slides/surf_swell_final.pptx"""
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
DARK, GREY, RED = RGBColor(0x11, 0x11, 0x11), RGBColor(0x55, 0x55, 0x55), RGBColor(0xD6, 0x27, 0x28)


def title(s, text):
    tb = s.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.9))
    p = tb.text_frame.paragraphs[0]
    p.text = text; p.font.size = Pt(32); p.font.bold = True; p.font.color.rgb = DARK


def bullets(s, items, left, top, width, height, size=20):
    tf = s.shapes.add_textbox(left, top, width, height).text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        sub = it.startswith("  ")
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ("– " if sub else "• ") + it.strip()
        p.font.size = Pt(size - 3 if sub else size); p.font.color.rgb = GREY if sub else DARK
        p.level = 1 if sub else 0
        p.space_after = Pt(8)


def image(s, path, left, top, width=None, height=None):
    s.shapes.add_picture(path, left, top, width=width, height=height)


def slide(t):
    s = prs.slides.add_slide(BLANK); title(s, t); return s



I = Inches
def cap(s, text, left, top, width, size=13):
    tf = s.shapes.add_textbox(left, top, width, I(0.6)).text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = text; p.font.size = Pt(size); p.font.color.rgb = DARK; p.font.bold = True
# Title
s = prs.slides.add_slide(BLANK)
tf = s.shapes.add_textbox(I(0.8), I(2.2), I(11.7), I(3)).text_frame; tf.word_wrap = True
p = tf.paragraphs[0]; p.text = "Can deep learning forecast good surf better than surf apps?"; p.font.size = Pt(40); p.font.bold = True
for txt, sz in [("A buoy-aware deep correction of NOAA's swell forecast", 22),
                ("Sayid & August", 20)]:
    q = tf.add_paragraph(); q.text = txt; q.font.size = Pt(sz); q.font.color.rgb = GREY; q.space_before = Pt(14)

# 1. Problem
s = slide("1. Problem and research questions")
bullets(s, ["Surf apps like Surfline start from physics wave forecasts such as NOAA's", "Those forecasts don't use live buoy readings, and they over-predict long-period swell (right)", 'Q1: Can deep learning give a better chance-of-good-surf forecast?', 'Q2: Does it beat NOAA, a standard statistical fix (EMOS), and a linear model?', 'Q3: Why is it better? Does the network learn real ocean physics?', "Change from our proposal: a buoy-only model can't see swell that hasn't arrived yet, so the network now reads NOAA's forecast too"], I(0.6), I(1.4), I(6.8), I(5.8), size=17)
image(s, "figures/noaa_bias_by_band.png", I(7.5), I(1.7), width=I(5.6))

# 2. Method
s = slide("2. Method: SpecDA, a buoy-aware correction of NOAA's swell forecast")
boxes = [("NOAA spectrum +\nlive buoy (24 h)", 0.4), ("CNN over periods +\ntransformer over leads", 2.95),
         ("Variant: learned\ntime warp per period", 5.5), ("Variant: noise injection\n→ sampled futures", 8.05), ("6 swell bands,\n7 days, + P(good surf)", 10.6)]
for i, (txt, x) in enumerate(boxes):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, I(x), I(1.35), I(2.25), I(1.0))
    sh.fill.solid(); sh.fill.fore_color.rgb = RGBColor(0xDD, 0xEB, 0xF7) if i in (2, 3) else RGBColor(0xF2, 0xF2, 0xF2)
    sh.line.color.rgb = RGBColor(0x99, 0x99, 0x99)
    tf = sh.text_frame; tf.word_wrap = True; tf.paragraphs[0].text = txt
    for p in tf.paragraphs:
        p.font.size = Pt(13); p.font.color.rgb = DARK
    if i < 4:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, I(x + 2.27), I(1.7), I(0.26), I(0.3))
        ar.fill.solid(); ar.fill.fore_color.rgb = RGBColor(0x99, 0x99, 0x99); ar.line.fill.background()
image(s, "figures/v3_example_events.png", I(0.4), I(2.55), width=I(7.6))
bullets(s, ["Inputs: NOAA's 7-day forecast plus the last 24 hours measured at the buoy", 'A CNN reads across swell periods; a transformer (attention) links the forecast hours together', 'We also tested a variant whose learned time warp can shift each swell earlier or later', 'That variant turns random noise into many possible futures (1 seed, about 1% better)', 'SpecDA predicts a mean and spread per band, trained with CRPS, which rewards accurate, calibrated forecasts', 'Left: 2-day-ahead groundswell in 2017 (black = buoy, red = NOAA, blue = ours)'], I(8.2), I(2.6), I(4.9), I(4.8), size=14)

# 3. Setup
s = slide("3. Experiment setup")
image(s, "figures/setup_buoys_years_final.png", I(1.0), I(1.2), width=I(11.0))
bullets(s, ['Data: NOAA wave forecasts (5 runs, every 3 h, 7 days out) and 3 NOAA buoys (Hawaii, SF, Monterey), 2012-2019', 'Pick settings on 2016 (train 2012-2015, 2018-2019), then add 2016 to training and test once on 2017', 'We compare against raw NOAA, EMOS (the standard statistical fix) and a linear model on a subset of the same inputs'], I(0.6), I(6.0), I(12.2), I(1.5), size=14)

# 4. Results
s = slide("4. Results: a better chance-of-good-surf forecast, every day out to 7")
image(s, "figures/v2_surf_quality.png", I(0.3), I(1.25), width=I(6.4))
image(s, "figures/v2_crps_2017.png", I(6.8), I(1.25), width=I(3.1))
image(s, "figures/v3_gain_heatmap.png", I(9.95), I(1.3), width=I(3.3))
bullets(s, ['Chance of 12-25 s swell over 1 m (left): Brier score 32-52% lower than NOAA\'s, 5-17% lower than EMOS\'s; NOAA over-forecasts it', 'Swell height error, CRPS (middle): 29-50% lower than NOAA and 11-26% lower than EMOS, at every day out to 7', 'Biggest gains on 17-25 s groundswell, the long-period swell surfers want (right)'], I(0.6), I(4.35), I(12.4), I(3), size=16)

# 5. What DL adds
s = slide("5. Why it is better: what deep learning adds, and what didn't help")
image(s, "figures/v4_generator_final.png", I(0.3), I(1.3), width=I(8.0))
image(s, "figures/v2_data_scaling.png", I(8.4), I(1.3), width=I(4.7))
bullets(s, ['The time warp settles at a 1.5 h shift at every period (about 1% better), most likely a smoothing effect, not real timing', 'With 1 year the network ties the linear model; with 6 years it wins by 3-7% (right)', "What didn't help: a graph network across buoys (too few upstream buoys) and a physics loss (more physical, same accuracy)"], I(0.6), I(4.55), I(12.4), I(2.8), size=16)

# 6. Next steps
s = slide("6. What the network learned, and next steps")
image(s, "figures/probe_gefs_pulse.png", I(0.1), I(1.25), height=I(2.0))
image(s, "figures/probe_buoy_early_arrival.png", I(6.45), I(1.25), height=I(2.0))
image(s, "figures/sae_groundswell_feature.png", I(10.1), I(1.2), height=I(2.05))
cap(s, "Left: an injected swell pulse keeps NOAA's timing. Middle: a swell seen at the buoy is trusted for 1 day. So the network learned to blend in buoy data, not to move waves across the ocean. Right: a sparse autoencoder finds a long-period feature that fires about 18 h before a swell-height feature, the same delay as real swells.", I(0.4), I(3.4), I(12.5), 14)
bullets(s, ["Next: SurfNet, one network from forecast to 'is it good surf?' (not built yet)", 'CNN over swell period x direction, because direction decides which breaks get the swell; transformer over hours', 'Wind gating (FiLM): wind scales the swell features up or down, because offshore wind cleans waves and onshore wind ruins them', 'Pretrain on 8 years of buoys, then fine-tune on real Oahu surf reports (Goddard-Caldwell), since surf labels are scarce', 'Explain it with sparse autoencoders and integrated gradients'], I(0.5), I(4.2), I(12.4), I(3.3), size=15)

prs.save("slides/surf_swell_final.pptx")
print("saved")
