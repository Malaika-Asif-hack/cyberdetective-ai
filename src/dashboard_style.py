"""Visual identity for the interactive Gradio workspace."""
from __future__ import annotations

import gradio as gr

from . import config


COLORS = {
    "background": "#09080D", "surface": "#111019", "raised": "#191624",
    "border": "#30283F", "text": "#F5F4F8", "muted": "#ADA5BE",
    "violet": "#8B5CF6", "lavender": "#BCA4FF", "soft": "#6D5AA7",
    "positive": "#74C8AD", "warning": "#E5B570", "error": "#F295AA",
}

THEME = gr.themes.Base(
    primary_hue="violet", secondary_hue="violet", neutral_hue="slate", radius_size="md",
    font=["Inter", "Segoe UI", "sans-serif"],
    font_mono=["JetBrains Mono", "Consolas", "monospace"],
).set(**{
    # The workspace has the same violet palette in either OS color mode.
    key + mode: value
    for key, value in {
        "body_background_fill": COLORS["background"], "body_text_color": COLORS["text"],
        "body_text_color_subdued": COLORS["muted"], "background_fill_primary": COLORS["surface"],
        "background_fill_secondary": COLORS["raised"], "block_background_fill": COLORS["surface"],
        "block_border_color": COLORS["border"], "block_border_width": "1px", "block_shadow": "none",
        "block_label_background_fill": COLORS["raised"], "block_label_text_color": COLORS["muted"],
        "block_title_text_color": COLORS["text"], "border_color_primary": COLORS["border"],
        "input_background_fill": "#0D0C13", "input_border_color": COLORS["border"],
        "input_border_color_focus": COLORS["lavender"],
        "color_accent_soft": "#2A2040", "link_text_color": COLORS["lavender"],
        "button_primary_background_fill": "#7044CE", "button_primary_background_fill_hover": "#7D51D8",
        "button_primary_text_color": "#FFFFFF", "button_primary_border_color": "#9466F3",
        "button_primary_border_color_hover": COLORS["lavender"],
        "button_secondary_background_fill": COLORS["raised"],
        "button_secondary_background_fill_hover": "#272039",
        "button_secondary_border_color": COLORS["border"], "button_secondary_text_color": COLORS["text"],
        "table_even_background_fill": COLORS["surface"], "table_odd_background_fill": "#14121E",
        "table_border_color": COLORS["border"], "slider_color": COLORS["violet"],
        "loader_color": COLORS["lavender"], "error_background_fill": "#2C1521",
        "error_text_color": COLORS["error"], "error_border_color": "#66374E",
    }.items()
    for mode in ("", "_dark")
}, color_accent=COLORS["violet"])

HEADER = """
<header class="cd-header">
    <a class="cd-brand" href="#studio">
        <span class="cd-brand-mark" aria-hidden="true"><i></i></span>
        <span>CyberDetective <b>AI</b></span>
    </a>
    <a class="cd-workspace-link" href="#case-controls">Open a case <span aria-hidden="true">↗</span></a>
</header>
<section class="cd-hero">
    <div class="cd-hero-copy">
        <div class="cd-kicker">Digital forensics workspace</div>
        <h1>Every trace<br>tells a <em>story.</em></h1>
        <p>Messy evidence. Missing timestamps. One clear timeline.</p>
        <a class="cd-hero-action" href="#case-controls">Explore the workspace <span aria-hidden="true">↓</span></a>
    </div>
    <figure class="cd-schematic">
        <div class="cd-schematic-art" aria-hidden="true">
            <span class="cd-orbit cd-orbit-outer"></span>
            <span class="cd-orbit cd-orbit-inner"></span>
            <span class="cd-beam cd-beam-a"></span><span class="cd-beam cd-beam-b"></span>
            <span class="cd-beam cd-beam-c"></span><span class="cd-beam cd-beam-d"></span>
            <span class="cd-beam cd-beam-e"></span>
            <span class="cd-point cd-point-a"></span><span class="cd-point cd-point-b"></span>
            <span class="cd-point cd-point-c"></span><span class="cd-point cd-point-d"></span>
            <span class="cd-point cd-point-e"></span>
            <span class="cd-core"><i></i></span>
        </div>
        <figcaption>Evidence network <span>Illustration</span></figcaption>
    </figure>
</section>
"""

CSS = ".gradio-container {" + "".join(f"--cd-{key}:{value};" for key, value in COLORS.items()) + "}" + """
:root { color-scheme: dark; }
body { background: #09080D; }
.gradio-container {
    --cd-heading: "Space Grotesk", Inter, "Segoe UI", sans-serif;
    --cd-mono: "JetBrains Mono", Consolas, monospace;
    --cd-radius: 14px;
    --cd-ease: 160ms ease;
    max-width: 1440px !important;
    padding: 0 clamp(16px, 4vw, 60px) 24px !important;
    background: var(--cd-background) !important;
}
.gradio-container :is(a, button, input, textarea, [tabindex]):focus-visible {
    outline: 2px solid var(--cd-lavender);
    outline-offset: 3px;
}
#studio, #case-controls, #investigation-tabs { scroll-margin-top: 14px; }
.cd-header {
    min-height: 67px; display: flex; align-items: center; justify-content: space-between;
    gap: 12px; border-bottom: 1px solid var(--cd-border);
}
.cd-header a, .cd-hero a { text-decoration: none; }
.cd-brand {
    display: inline-flex; align-items: center; gap: 11px; color: var(--cd-text) !important;
    font: 700 clamp(16px, 2vw, 21px)/1 var(--cd-heading); letter-spacing: -.035em;
}
.cd-brand b { color: var(--cd-lavender); }
.cd-brand-mark, .cd-core {
    display: grid; place-items: center; background: linear-gradient(145deg, #9D75FF, #7044CE);
    box-shadow: 0 0 22px #8B5CF64D, inset 0 1px #FFFFFF44;
}
.cd-brand-mark { width: 34px; height: 34px; border-radius: 10px; flex-shrink: 0; }
.cd-brand-mark i, .cd-core i { width: 13px; height: 13px; border: 2px solid white; border-radius: 50%; position: relative; }
.cd-brand-mark i::after, .cd-core i::after {
    content: ""; position: absolute; width: 7px; height: 2px; background: white;
    border-radius: 2px; transform: rotate(45deg); top: 9px; left: 8px;
}
.cd-workspace-link, .cd-hero-action {
    display: inline-flex; align-items: center; gap: 10px; border-radius: 9px;
    color: var(--cd-text) !important; font-size: 13px; font-weight: 650;
    transition: background var(--cd-ease), border-color var(--cd-ease);
}
.cd-workspace-link { background: #7044CE; border: 1px solid #9869FF; padding: 8px 13px; }
.cd-workspace-link:hover { background: #7D51D8; }
.cd-hero-action { border: 1px solid #4B396C; background: #181223; padding: 9px 13px; }
.cd-hero-action:hover { background: #251936; border-color: var(--cd-lavender); }
.cd-hero-action span { color: var(--cd-lavender); }
.cd-hero {
    display: grid; grid-template-columns: 1fr minmax(300px, .92fr); align-items: center;
    gap: clamp(16px, 5vw, 72px); padding: clamp(24px, 3.2vw, 44px) 0;
}
.cd-hero-copy { animation: cd-enter 480ms ease-out both; }
.cd-kicker, .cd-schematic figcaption, .cd-kpi-label {
    font-family: var(--cd-mono); text-transform: uppercase; letter-spacing: .105em;
}
.cd-kicker { display: flex; align-items: center; gap: 9px; color: var(--cd-lavender); font-size: 11px; font-weight: 650; }
.cd-kicker::before { content: ""; width: 7px; height: 7px; border: 1px solid currentColor; border-radius: 2px; }
.cd-hero h1 {
    margin: 13px 0 10px; color: var(--cd-text); font: 700 clamp(43px, 5.8vw, 81px)/.99 var(--cd-heading);
    letter-spacing: -.075em;
}
.cd-hero h1 em { color: var(--cd-lavender); font-style: normal; }
.cd-hero p { margin: 0 0 19px; color: var(--cd-muted); font-size: clamp(13px, 1.3vw, 16px); }
.cd-schematic {
    margin: 0; overflow: hidden; border: 1px solid #382951; border-radius: 17px;
    background: #0F0B18; box-shadow: 0 10px 48px #6A38B421;
    animation: cd-enter 540ms ease-out both;
}
.cd-schematic-art {
    position: relative; height: clamp(166px, 20vw, 235px); overflow: hidden;
    background: radial-gradient(ellipse at center, #44236A90, transparent 76%),
                linear-gradient(#BCA4FF13 1px, transparent 1px),
                linear-gradient(90deg, #BCA4FF13 1px, transparent 1px), #100C1A;
    background-size: auto, 24px 24px, 24px 24px, auto;
    background-position: center;
}
.cd-schematic figcaption {
    display: flex; justify-content: space-between; gap: 8px; padding: 11px 15px;
    border-top: 1px solid #382951; color: var(--cd-lavender); font-size: 10px;
}
.cd-schematic figcaption span { color: var(--cd-muted); }
.cd-orbit, .cd-core, .cd-point, .cd-beam { position: absolute; }
.cd-orbit, .cd-core { top: 50%; left: 50%; translate: -50% -50%; }
.cd-orbit { border: 1px solid #AD8DF544; border-radius: 50%; width: 82%; height: 81%; rotate: -12deg; }
.cd-orbit-inner { width: 59%; height: 66%; rotate: 16deg; border-style: dashed; }
.cd-core { width: 49px; height: 49px; border-radius: 14px; box-shadow: 0 0 0 10px #A881FF1C, 0 0 40px #A881FF81; }
.cd-core i { scale: 1.25; }
.cd-beam { left: 50%; top: 50%; height: 1px; width: var(--span); transform-origin: left; rotate: var(--angle);
    background: linear-gradient(90deg, #A782FF, #A782FF33); }
.cd-beam-a { --span: 31%; --angle: -12deg; }
.cd-beam-b { --span: 32%; --angle: 12deg; }
.cd-beam-c { --span: 32%; --angle: 194deg; }
.cd-beam-d { --span: 27%; --angle: 158deg; }
.cd-beam-e { --span: 19%; --angle: -48deg; }
.cd-point {
    inset: var(--y) auto auto var(--x); width: 9px; height: 9px; translate: -50% -50%;
    border: 1px solid #D9C7FF; background: #8B5CF6; border-radius: 50%;
    box-shadow: 0 0 0 4px #8B5CF63B, 0 0 17px #A881FFB0;
}
.cd-point-a { --x: 80%; --y: 37%; }
.cd-point-b { --x: 81%; --y: 64%; }
.cd-point-c { --x: 19%; --y: 34%; }
.cd-point-d { --x: 25%; --y: 71%; }
.cd-point-e { --x: 62%; --y: 22%; }
@keyframes cd-enter { from { opacity: 0; transform: translateY(7px); } to { opacity: 1; transform: translateY(0); } }

#workspace-heading { border-top: 1px solid var(--cd-border); padding-top: 18px; }
.cd-section-heading h2 { color: var(--cd-text); margin: 0 0 3px; font: 700 25px/1.2 var(--cd-heading); letter-spacing: -.04em; }
.cd-section-heading p { color: var(--cd-muted); margin: 0; font-size: 13px; }
#case-controls {
    align-items: center; gap: 10px; padding: 10px; border-radius: var(--cd-radius);
    border: 1px solid var(--cd-border); background: #0D0C13;
}
#case-controls > * { min-width: 150px !important; }
#case-controls #run-investigation { min-width: 154px !important; min-height: 44px; }
.cd-disclaimer {
    color: var(--cd-muted); background: #131019; border: 1px solid var(--cd-border);
    border-left: 2px solid var(--cd-soft); border-radius: 8px; padding: 8px 12px;
    font-size: 12px; line-height: 1.5;
}

#investigation-tabs { display: grid; grid-template-columns: 210px minmax(0, 1fr); gap: 14px; border: 0; background: transparent; }
#investigation-tabs > .tab-wrapper {
    align-self: start; position: sticky; top: 12px; height: auto;
    min-width: 0; padding: 7px; border: 1px solid var(--cd-border);
    border-radius: var(--cd-radius); background: var(--cd-surface); overflow: visible;
}
#investigation-tabs .tab-container {
    display: flex; flex-direction: column; align-items: stretch; height: auto;
    gap: 3px; padding-right: 2px;
}
/* Gradio measures this hidden row to decide which buttons fit in its native tab list. */
#investigation-tabs .tab-container.visually-hidden {
    inset: 7px 7px auto; width: auto; margin: 0; pointer-events: none;
}
#investigation-tabs .tab-container::after { display: none; }
#investigation-tabs .tab-container button {
    text-align: left; justify-content: flex-start; position: relative; width: 100%;
    height: auto; min-height: 37px; padding: 7px 9px 7px 29px; border: 1px solid transparent;
    border-radius: 8px; background: transparent; color: var(--cd-muted); font-size: 12px;
    white-space: normal; transition: background var(--cd-ease), color var(--cd-ease);
}
#investigation-tabs .tab-container button::before {
    content: ""; position: absolute; left: 11px; top: 50%; width: 8px; height: 8px;
    border: 1px solid currentColor; border-radius: 2px; transform: translateY(-50%);
}
#investigation-tabs .tab-container button:hover { color: var(--cd-text); background: #211A31; }
#investigation-tabs .tab-container button:is(.selected, [aria-selected="true"]) {
    background: #241A38; color: #E4D8FF; border-color: #4B396C;
}
#investigation-tabs .tab-container button:is(.selected, [aria-selected="true"])::before {
    background: var(--cd-lavender); box-shadow: 0 0 10px #BCA4FF66;
}
#investigation-tabs .tab-container button::after { display: none; }
#investigation-tabs > .tabitem {
    min-width: 0; padding: 0; border: 0; background: transparent;
}
#investigation-tabs :is(.block, .cd-panel) {
    border-radius: var(--cd-radius); min-width: 0;
}
.cd-panel { border: 1px solid var(--cd-border) !important; background: var(--cd-surface) !important; padding: 16px !important; }
.cd-panel :is(h2, h3, h4) { font-family: var(--cd-heading); letter-spacing: -.025em; }
.cd-panel h3:not(:first-child) { margin-top: 1.45em; }
.cd-panel pre { background: #0D0C13 !important; border: 1px solid var(--cd-border); }
.cd-panel table { display: block; max-width: 100%; overflow-x: auto; }
#investigation-tabs [role="grid"] table { font-size: 12px; }
#investigation-tabs [role="grid"] th { font-family: var(--cd-mono); }
#investigation-tabs [role="grid"] th button { color: var(--cd-lavender); }
#investigation-tabs [role="grid"] tbody tr:hover td { background-color: #211A31; }
#investigation-tabs [role="grid"] td { font-variant-numeric: tabular-nums; }
#evaluation-plots .block { background: var(--cd-raised); }
.gradio-container button.primary { transition: background var(--cd-ease), box-shadow var(--cd-ease); }
.gradio-container button.primary:hover { box-shadow: 0 0 19px #8B5CF636; }

.cd-kpis { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1px; padding: 1px;
    border-radius: var(--cd-radius); overflow: hidden; background: var(--cd-border); }
.cd-kpi { padding: 14px 15px 13px; background: var(--cd-surface); }
.cd-kpi-label { color: var(--cd-lavender); font-size: 10px; line-height: 1.4; }
#case-summary .cd-kpi-value {
    color: var(--cd-text); font-family: var(--cd-heading); font-weight: 700;
    font-size: clamp(17px, 1.8vw, 24px); line-height: 1.1;
    letter-spacing: -.04em; margin: 6px 0 5px; overflow-wrap: anywhere; font-variant-numeric: tabular-nums;
}
.cd-kpi-sub { color: var(--cd-muted); font-size: 11px; line-height: 1.4; }
.cd-kpi .ok { color: var(--cd-positive); }
.cd-kpi .warn { color: var(--cd-warning); }
.cd-kpi .alert { color: var(--cd-error); }

@media (max-width: 970px) {
    #investigation-tabs { grid-template-columns: minmax(0, 1fr); }
    #investigation-tabs > .tab-wrapper { position: relative; top: auto; }
    #investigation-tabs .tab-container { flex-direction: row; flex-wrap: wrap; }
    #investigation-tabs .tab-container button { width: auto; }
}
@media (max-width: 620px) {
    .cd-header { min-height: 57px; }
    .cd-hero { grid-template-columns: minmax(0, 1fr); gap: 19px; }
    .cd-schematic-art { height: 145px; }
    .cd-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    #case-controls > * { flex: 1 1 100% !important; }
}
@media (prefers-reduced-motion: reduce) {
    .cd-hero-copy, .cd-schematic { animation: none; }
    .gradio-container :is(button, a) { transition: none !important; }
}
"""


# All chart series now originate in config.PALETTE.
def style_plot(fig):
    fig.update_layout(template="plotly_dark", paper_bgcolor=COLORS["surface"],
        plot_bgcolor=COLORS["surface"], font=dict(color=COLORS["text"], family="Inter, Segoe UI, sans-serif"),
        legend_bgcolor="rgba(17,16,25,0.92)")
    return fig

CSS += """
#investigation-tabs .tab-container { overflow: visible !important; flex-wrap: wrap !important; }
#investigation-tabs .tab-container button { white-space: normal; min-height: 38px; }
#investigation-tabs .tab-wrapper { overflow: visible !important; }
.cd-graph-fullscreen { position: fixed !important; inset: 10px; z-index: 99999; overflow: auto; padding: 16px; background: #111019 !important; border: 1px solid #8B5CF6; border-radius: 14px; }
.cd-graph-fullscreen .js-plotly-plot { min-height: 74vh; }
"""
