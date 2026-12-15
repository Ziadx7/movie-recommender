"""
ui.py - look and feel of the app (CSS + HTML builders).
No Streamlit import here, so the pieces can be previewed or tested anywhere.
Idea: every recommendation is a cinema ticket; a projector beam and a film strip open the page.
"""
import html

esc = html.escape

# genre -> (emoji, dark colour, darker colour)  white text stays readable on all of them
GENRE_STYLE = {
    "Action": ("💥", "#b3261e", "#6d1410"), "Adventure": ("🧭", "#2e7d32", "#14401a"),
    "Animation": ("🎨", "#0d8f9e", "#065058"), "Comedy": ("😂", "#b86e00", "#6b3a00"),
    "Crime": ("🕵️", "#7a1f2b", "#3d0f16"), "Documentary": ("🎞️", "#455a64", "#222d32"),
    "Drama": ("🎭", "#8a5a2b", "#4a2e12"), "Family": ("🧸", "#1f8a70", "#0c4a3c"),
    "Fantasy": ("🐉", "#6a3fb5", "#2e1a63"), "History": ("🏛️", "#7a6a3a", "#3b341b"),
    "Horror": ("👻", "#5b2a86", "#2a0f45"), "Music": ("🎵", "#c2410c", "#6b2208"),
    "Mystery": ("🔍", "#3b4a8c", "#1c2552"), "Romance": ("💕", "#c2185b", "#6a0c33"),
    "Science Fiction": ("🚀", "#1f5fbf", "#0d2a5c"), "Thriller": ("😱", "#2f3e52", "#161e2a"),
    "War": ("⚔️", "#5d6b2f", "#2c3315"), "Western": ("🤠", "#a0522d", "#552a14"),
}
DEFAULT_STYLE = ("🎬", "#4a5568", "#232a36")


def style_for(genres):
    return GENRE_STYLE.get(genres[0], DEFAULT_STYLE) if genres else DEFAULT_STYLE


CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;600&family=Barlow+Condensed:wght@600;700&display=swap');
.stApp{background:radial-gradient(80% 50% at 12% -8%,#26384f 0%,transparent 62%),#0f1722;color:#f3ead6}
html,body,[class*="css"]{font-family:'Barlow',system-ui,'Segoe UI',sans-serif}
header[data-testid="stHeader"]{background:transparent}
footer{visibility:hidden}
.block-container{max-width:1080px;padding-top:2rem}
[data-testid="stSidebar"]{background:#0a111a;border-right:1px solid rgba(255,210,138,.12)}
.stTextInput input{background:#16212f;border:1px solid rgba(255,210,138,.28);border-radius:12px;color:#f3ead6;font-size:1.08rem;padding:.85rem 1rem}
.stTextInput input:focus{border-color:#ffd28a;box-shadow:0 0 0 3px rgba(255,210,138,.22)}
.stButton>button{border-radius:999px;border:1px solid rgba(255,210,138,.35);background:transparent;color:#f3ead6;transition:border-color .2s,color .2s,background .2s}
.stButton>button:hover{border-color:#ffd28a;color:#ffd28a}
.stButton>button:focus-visible{outline:2px solid #ffd28a;outline-offset:2px}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"]{background:#ffd28a;color:#1a1208;border:0;font-weight:700}
.stButton>button[kind="primary"]:hover,.stButton>button[data-testid="stBaseButton-primary"]:hover{background:#ffe2b4;color:#1a1208}
button[data-baseweb="tab"]{font-family:'Barlow Condensed',sans-serif;font-size:1.15rem}

.hero{position:relative;overflow:hidden;border-radius:22px;margin-bottom:1.6rem;border:1px solid rgba(255,210,138,.16);background:linear-gradient(180deg,#16212f,#0c131c)}
.beam{position:absolute;top:-25%;left:-8%;width:78%;height:150%;pointer-events:none;filter:blur(14px);transform-origin:0 30%;
background:conic-gradient(from 95deg at 0% 22%,transparent 0 8deg,rgba(255,210,138,.26) 24deg,transparent 42deg);animation:sway 10s ease-in-out infinite alternate}
@keyframes sway{from{transform:rotate(-5deg)}to{transform:rotate(7deg)}}
.hero-in{position:relative;padding:46px 40px 30px}
.hero h1{font-family:'Barlow Condensed','Arial Narrow',sans-serif !important;font-weight:700 !important;font-size:clamp(2.4rem,6.5vw,4.4rem) !important;line-height:1 !important;margin:0 0 .35em !important;padding:0 !important;color:#f7efdc !important;max-width:14em;letter-spacing:.005em}
.lede{max-width:56ch;font-size:1.08rem;line-height:1.55;color:#d9cfb8}
.facts{display:flex;flex-wrap:wrap;gap:10px;margin-top:20px}
.facts span{padding:5px 14px;border-radius:999px;border:1px solid rgba(255,210,138,.3);color:#ffd28a;font-size:.92rem}
.strip{position:relative;background:#070b11;border-top:8px dotted rgba(243,234,214,.22);border-bottom:8px dotted rgba(243,234,214,.22);padding:10px 0;overflow:hidden}
.track{display:flex;gap:12px;width:max-content;animation:roll 55s linear infinite}
.fr{flex:none;width:78px;height:56px;border-radius:5px;display:grid;place-items:center;font-size:1.5rem;background:linear-gradient(135deg,var(--c1),var(--c2))}
@keyframes roll{to{transform:translateX(-50%)}}

.mode{margin:6px 0 10px;padding:8px 14px;border-left:3px solid #ffd28a;background:rgba(255,210,138,.07);border-radius:0 8px 8px 0;color:#f3ead6}

.tk{container-type:inline-size}
.ticket{display:grid;grid-template-columns:1fr 140px;margin:14px 0;position:relative;filter:drop-shadow(0 14px 20px rgba(0,0,0,.38));animation:print .75s cubic-bezier(.2,.8,.2,1) both;animation-delay:calc(var(--i)*150ms)}
@keyframes print{from{opacity:0;transform:translateY(-20px) rotate(-.7deg)}to{opacity:1;transform:none}}
.main{position:relative;overflow:hidden;padding:18px 24px 18px;border-radius:16px 0 0 16px;color:#fff;background:linear-gradient(115deg,var(--c1),var(--c2))}
.glyph{position:absolute;right:-4px;bottom:-16px;font-size:7rem;line-height:1;opacity:.17}
.no{font:600 .95rem 'Barlow Condensed',sans-serif;opacity:.82}
.ttl{font:700 1.85rem/1.05 'Barlow Condensed','Arial Narrow',sans-serif;margin:.15em 0 .4em}
.meta{display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:.9rem;margin-bottom:.55em}
.meta>span:first-child{opacity:.85;margin-right:4px}
.gn{padding:1px 10px;border:1px solid rgba(255,255,255,.55);border-radius:999px;font-size:.82rem}
.ov{max-width:64ch;font-size:.92rem;line-height:1.5;opacity:.92;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden}
.why{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-top:.8em;font-size:.85rem}
.why>span:first-child{opacity:.75;margin-right:2px}
.kw{padding:1px 10px;border-radius:6px;background:rgba(0,0,0,.28)}
.stub{position:relative;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px;padding:16px 10px;border-radius:0 16px 16px 0;background:#f3ead6;color:#2a2116;border-left:2px dashed #b9a982}
.stub::before,.stub::after{content:"";position:absolute;left:-12px;width:22px;height:22px;border-radius:50%;background:#0f1722}
.stub::before{top:-11px}.stub::after{bottom:-11px}
@property --p{syntax:'<number>';inherits:false;initial-value:0}
.ring{--p:var(--pct);width:76px;height:76px;border-radius:50%;display:grid;place-items:center;background:conic-gradient(var(--c1) calc(var(--p)*1%),#d6c9a8 0);animation:fill 1.3s .45s cubic-bezier(.2,.8,.2,1) both}
.ring::before{content:"";grid-area:1/1;width:58px;height:58px;border-radius:50%;background:#f3ead6}
.ring b{grid-area:1/1;position:relative;font:700 1.45rem 'Barlow Condensed',sans-serif}
@keyframes fill{from{--p:0}}
.lbl{font-size:.8rem;color:#6b5d44}
.rt{font:600 1.05rem 'Barlow Condensed',sans-serif}
@container (max-width:520px){
.ticket{grid-template-columns:1fr}
.main{border-radius:16px 16px 0 0}
.stub{flex-direction:row;justify-content:center;gap:16px;border-left:0;border-top:2px dashed #b9a982;border-radius:0 0 16px 16px}
.stub::before,.stub::after{display:none}
.ttl{font-size:1.5rem}}
@media (prefers-reduced-motion:reduce){.beam,.track,.ticket,.ring{animation:none !important}}
</style>"""


def hero_html(summary):
    lo, hi = summary["years"]
    frames = "".join(
        f'<div class="fr" style="--c1:{c1};--c2:{c2}">{e}</div>' for e, c1, c2 in GENRE_STYLE.values())
    return (f'<div class="hero"><div class="beam"></div><div class="hero-in">'
            f'<h1>What do you feel like watching?</h1>'
            f'<div class="lede">Type a movie you loved, or describe a plot. The app compares the story '
            f'text of every film in the catalogue and prints the closest matches as tickets.</div>'
            f'<div class="facts"><span>{summary["movies"]:,} films</span>'
            f'<span>{summary["distinct_genres"]} genres</span><span>{lo} to {hi}</span></div></div>'
            f'<div class="strip"><div class="track">{frames}{frames}</div></div></div>')


def banner_html(text):
    return f'<div class="mode">{esc(text)}</div>'


def ticket_html(n, r):
    genres = r.get("genres") or []
    emoji, c1, c2 = style_for(genres)
    pct = int(round(max(0.0, min(float(r["score"]), 1.0)) * 100))
    year = r["year"] if r.get("year") else "Year unknown"
    chips = "".join(f'<span class="gn">{esc(g)}</span>' for g in genres[:4])
    kws = ("".join(f'<span class="kw">{esc(k)}</span>' for k in r["shared_keywords"])
           or '<span class="kw">no shared words</span>')
    return (f'<div class="tk"><div class="ticket" style="--c1:{c1};--c2:{c2};--i:{n - 1}">'
            f'<div class="main"><div class="glyph">{emoji}</div><div class="no">Pick {n}</div>'
            f'<div class="ttl">{esc(r["title"])}</div>'
            f'<div class="meta"><span>{year}</span>{chips}</div>'
            f'<div class="ov">{esc(r["overview"])}</div>'
            f'<div class="why"><span>Matches on</span>{kws}</div></div>'
            f'<div class="stub"><div class="ring" style="--pct:{pct}"><b>{pct}</b></div>'
            f'<div class="lbl">% similar</div><div class="rt">★ {r["vote_average"]:.1f}</div></div>'
            f'</div></div>')
