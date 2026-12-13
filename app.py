"""Uber pickups in New York: dashboard.   streamlit run app.py

Everything shown comes from real trips (FiveThirtyEight / NYC TLC), already aggregated
to hour x taxi zone in research/panels. No synthetic data, no simulated forecasts.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent / "research"
BLUE, INK, MUTED, GRID = "#257de0", "#191919", "#666666", "#ececea"
BAND = "rgba(37,125,224,0.18)"
RAMP = ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
PERIODS = {"Apr–Sep 2014": "uber2014", "Jan–Jun 2015": "uber2015"}
TESTS = {"uber2014": "September 2014", "uber2015": "May and June 2015"}

st.set_page_config(page_title="Uber pickups in New York", page_icon="🗽", layout="wide")
st.html("""<style>
.block-container {padding-top: 4.5rem; max-width: 1240px}
h1 {font-size: 2rem !important; letter-spacing: -0.02em}
h3 {font-size: 1.1rem !important}
[data-testid="stMetricValue"] {font-size: 1.7rem; font-variant-numeric: tabular-nums}
</style>""")


# ---------- data ----------

@st.cache_data
def panel(name):
    z = np.load(ROOT / "panels" / f"{name}.npz")
    Y = z["Y"].astype(np.int32)
    return Y, pd.date_range(str(z["start"]), periods=len(Y), freq="h")


@st.cache_data
def zones():
    z = pd.read_csv(ROOT / "panels" / "zones.csv")
    dup = z.zone.duplicated(keep=False)          # e.g. the two zones both named Corona
    z["label"] = np.where(dup, z.zone + " (" + z.zone_id.astype(str) + ")", z.zone) + ", " + z.borough
    return z


@st.cache_data
def outlines():
    return json.loads((ROOT / "panels" / "zones.geojson").read_text())


@st.cache_data
def bases():
    return pd.read_csv(ROOT / "panels" / "bases.csv")


@st.cache_data
def forecast(name):
    z = np.load(ROOT / "results" / f"app_{name}.npz")
    out = {k: z[k] for k in ("lo", "hi", "mid", "naive", "train_mean")}
    out["idx"] = pd.date_range(str(z["start"]), periods=len(out["lo"]), freq="h")
    return out


@st.cache_data
def result(name):
    return pd.read_csv(ROOT / "results" / f"{name}.csv")


def clock(h):
    return f"{h % 12 or 12} {'am' if h % 24 < 12 else 'pm'}"


def style(fig, height=300, **kw):
    fig.update_layout(height=height, margin=dict(l=0, r=8, t=8, b=0), paper_bgcolor="white",
                      plot_bgcolor="white", font=dict(color=MUTED, size=12), showlegend=False,
                      hoverlabel=dict(bgcolor="white", font=dict(color=INK), bordercolor="#d0d0ce"), **kw)
    fig.update_xaxes(showgrid=False, linecolor="#cfcfcd", ticks="", fixedrange=True, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, ticks="", fixedrange=True, automargin=True)
    return fig


def show(fig, key):
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


def period_picker(key):
    return PERIODS[st.segmented_control("Period", list(PERIODS), default="Jan–Jun 2015",
                                        key=key, required=True)]


# ---------- pages ----------

def demand():
    st.title("Where and when New York takes an Uber")
    a, b, c = st.columns([2, 2, 3], gap="large")
    with a:
        name = period_picker("p1")
    with b:
        days = st.segmented_control("Days", ["All", "Weekdays", "Weekends"], default="All", required=True)
    with c:
        h0, h1 = st.slider("Hours of the day", 0, 24, (0, 24), format="%d:00")
    if h0 == h1:
        st.info("Choose a range of at least one hour.")
        return
    Y, idx = panel(name)
    dow, hod = idx.dayofweek, idx.hour
    by_day = {"All": dow >= 0, "Weekdays": dow < 5, "Weekends": dow >= 5}[days]
    sel = by_day & (hod >= h0) & (hod < h1)
    z = zones()
    tot = Y[sel].sum(0)
    per_hour = Y[sel].mean(0)

    prof = pd.Series(Y[by_day].sum(1)).groupby(hod[by_day]).mean()
    top = int(tot.argmax())
    quiet = int((per_hour < 2).sum())
    k = st.columns(4)
    k[0].metric("Pickups", f"{tot.sum():,}")
    k[1].metric("Busiest hour", clock(int(prof.iloc[h0:h1].idxmax())))
    k[2].metric("Busiest zone", z.zone[top])
    k[3].metric("Zones under 2 pickups an hour", f"{quiet} of {len(z)}")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Pickups per hour by taxi zone")
        # Colour on a log scale: demand spans four orders of magnitude.
        ticks = [0, 1, 10, 100]
        fig = go.Figure(go.Choropleth(
            geojson=outlines(), locations=z.zone_id, z=np.log10(1 + per_hour),
            colorscale=RAMP, marker_line=dict(color="white", width=0.5),
            customdata=np.stack([z.label, per_hour.round(2), tot], 1),
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} pickups an hour"
                          "<br>%{customdata[2]:,} in total<extra></extra>",
            colorbar=dict(title="per hour", tickvals=[np.log10(1 + t) for t in ticks], ticktext=[str(t) for t in ticks],
                          thickness=10, len=0.45, x=0.02, y=0.98, xanchor="left", yanchor="top", outlinewidth=0)))
        fig.update_geos(fitbounds="locations", visible=False, projection_type="mercator", bgcolor="white")
        show(style(fig, 560, dragmode=False), "map")
    with right:
        st.subheader("Busiest zones")
        t = pd.DataFrame({"Zone": z.label, "Pickups": tot, "Share": tot / max(tot.sum(), 1) * 100})
        t = t.sort_values("Pickups", ascending=False)
        st.dataframe(t, hide_index=True, height=540, width="stretch", column_config={
            "Pickups": st.column_config.NumberColumn(format="localized"),
            "Share": st.column_config.NumberColumn(format="%.1f%%")})

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Average pickups through the day")
        inside = (prof.index >= h0) & (prof.index < h1)
        fig = go.Figure(go.Bar(x=[clock(h) for h in prof.index], y=prof, marker_color=np.where(inside, BLUE, "#d9d9d7"),
                               hovertemplate="%{x}: %{y:,.0f} pickups<extra></extra>"))
        show(style(fig, 290, bargap=0.25), "profile")
    with right:
        st.subheader("Average pickups by weekday and hour")
        g = pd.Series(Y.sum(1)).groupby([dow, hod]).mean().unstack()
        fig = go.Figure(go.Heatmap(z=g, x=[clock(h) for h in g.columns], y=DAYS, colorscale=RAMP, xgap=2, ygap=2,
                                   colorbar=dict(thickness=10, outlinewidth=0),
                                   hovertemplate="%{y} %{x}: %{z:,.0f} pickups<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        show(style(fig, 290), "heat")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Pickups per day")
        d = pd.Series(Y.sum(1), idx).resample("D").sum()
        fig = go.Figure(go.Scatter(x=d.index, y=d, mode="lines", line=dict(color=BLUE, width=2),
                                   hovertemplate="%{x|%a %d %b %Y}: %{y:,}<extra></extra>"))
        low = d.idxmin()
        if name == "uber2015":
            fig.add_annotation(x=low, y=d[low], text="Blizzard, 27 Jan", ax=60, ay=10, showarrow=True,
                               arrowhead=0, arrowcolor=MUTED, font=dict(color=INK))
        fig.update_yaxes(rangemode="tozero")
        show(style(fig, 260, hovermode="x"), "daily")
    with right:
        st.subheader("Pickups by dispatch base")
        b = bases().query("dataset == @name").sort_values("trips")
        fig = go.Figure(go.Bar(x=b.trips, y=b.base, orientation="h", marker_color=BLUE, text=b.trips,
                               texttemplate="%{x:.3s}", textposition="outside", cliponaxis=False, textfont_color=INK,
                               hovertemplate="%{y}: %{x:,}<extra></extra>"))
        fig.update_xaxes(visible=False, range=[0, b.trips.max() * 1.15])
        show(style(fig, 260, bargap=0.3), "bases")
    st.caption("Weekday, daily and base charts always cover the whole period. Trips: NYC Taxi & Limousine "
               "Commission, obtained by FiveThirtyEight. The 2014 map leaves out 2% of trips that began outside the city's taxi zones.")


def forecasts_page():
    st.title("Next-hour demand forecast")
    a, b, c = st.columns([2, 3, 2], gap="large")
    with a:
        name = period_picker("p2")
    f, z = forecast(name), zones()
    Y, idx = panel(name)
    y = Y[-len(f["idx"]):]
    active = np.flatnonzero(f["train_mean"] > 0)
    order = active[np.argsort(z.label.to_numpy()[active])]
    with b:
        start = order.tolist().index(int(np.argmax(f["train_mean"])))
        i = st.selectbox("Zone", order, index=start, format_func=lambda j: z.label[j])
    dates = f["idx"].normalize().unique()
    with c:
        day = st.date_input("Week starting", dates[7].date(), min_value=dates[0].date(),
                            max_value=dates[-7].date(), key=f"day_{name}")
    s = f["idx"].get_loc(pd.Timestamp(day))
    w = slice(s, s + 168)
    lo, hi, mid, yy, t = f["lo"][w, i], f["hi"][w, i], f["mid"][w, i], y[w, i], f["idx"][w]
    miss = (yy < lo) | (yy > hi)

    k = st.columns(4)
    k[0].metric("Typical error, this zone", f"{np.abs(y[:, i] - f['mid'][:, i]).mean():.2f} pickups")
    k[1].metric("Error if you copied last week", f"{np.abs(y[:, i] - f['naive'][:, i]).mean():.2f} pickups")
    k[2].metric("Hours inside the range", f"{((y[:, i] >= f['lo'][:, i]) & (y[:, i] <= f['hi'][:, i])).mean():.1%}",
                help="The range aims for 90%. Quiet zones run higher, because zero alone can cover more than 90% of hours.")
    k[3].metric("Average range width", f"{(f['hi'][:, i] - f['lo'][:, i]).mean():.1f} pickups")

    st.subheader(f"{z.label[i]}, {t[0]:%d %b} to {t[-1]:%d %b %Y}")
    fig = go.Figure()
    fig.add_scatter(x=t, y=hi, mode="lines", line=dict(width=0, shape="hvh"), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=t, y=lo, mode="lines", line=dict(width=0, shape="hvh"), fill="tonexty", fillcolor=BAND,
                    name="90% range", hoverinfo="skip")
    fig.add_scatter(x=t, y=mid, mode="lines", line=dict(color=BLUE, width=2), name="Forecast", hoverinfo="skip")
    fig.add_scatter(x=t, y=yy, mode="lines", line=dict(color=INK, width=1.5), name="Actual",
                    customdata=np.stack([lo, hi, mid], 1),
                    hovertemplate="%{x|%a %d %b, %H:00}<br>Actual <b>%{y}</b><br>Forecast %{customdata[2]:.1f}"
                                  "<br>Range %{customdata[0]:.0f} to %{customdata[1]:.0f}<extra></extra>")
    fig.add_scatter(x=t[miss], y=yy[miss], mode="markers", name="Outside range", hoverinfo="skip",
                    marker=dict(color="#dc3c3d", size=8, symbol="diamond", line=dict(color="white", width=1.5)))
    style(fig, 420, hovermode="x")
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.08, x=0, font=dict(color=INK)))
    fig.update_yaxes(title="pickups per hour", rangemode="tozero")
    show(fig, "fc")
    with st.expander("See the numbers"):
        st.dataframe(pd.DataFrame({"Hour": t, "Actual": yy, "Forecast": mid, "Low": lo, "High": hi, "Outside range": miss}),
                     hide_index=True, width="stretch")
    st.caption(f"Scored on {TESTS[name]}, which the model never trained on. Each hour is forecast using only earlier hours. "
               "Model: LightGBM quantile regression, with ranges adjusted online by adaptive conformal inference.")


def research_page():
    st.title("Better demand ranges for quiet neighbourhoods")
    Y, _ = panel("uber2014")
    quiet = int((Y.mean(0) < 2).sum())
    d, p, r = result("confirm_methods"), result("confirm_paired"), result("confirm_rates")
    st.markdown(
        f"Most forecasting papers work where demand is high. CONTINA, a recent method for demand ranges, deletes every "
        f"region averaging under 2 trips an hour. In this Uber data that would discard **{quiet} of {Y.shape[1]} zones** in 2014. "
        "This project keeps them, finds out what goes wrong there, and fixes it.")

    st.subheader("What goes wrong")
    st.markdown(
        "Adaptive methods widen a range after a miss and narrow it after a hit, aiming to be right 90% of the time. "
        "In a quiet zone, “0 pickups” alone can be right 95% of the time. The method reads that as too cautious and keeps "
        "narrowing until the range is **empty**: it contains no possible answer, so it is certain to miss. "
        "The fix is to stop narrowing once a range is down to a single whole number.")

    st.subheader("Does the fix help? Change in quiet-zone score on two months kept for this test")
    c = p[(p.status == "confirmatory") & (p.variant == "integer-aware") & (p.zones == "quiet")]
    names = ["ACI", "CONTINA", "CONTINA (published rate)", "Tracker"]
    cols = st.columns(2, gap="large")
    for col, fold, title in zip(cols, ["Jul 2014", "Mar 2015"], ["July 2014", "March 2015"]):
        fig = go.Figure()
        fig.add_vline(x=0, line=dict(color="#8a8a88", width=1))
        for model, colour, dy in (("LightGBM", BLUE, 0.14), ("GraphNet", "#f47230", -0.14)):
            g = c[(c.fold == fold) & (c.model == model)].set_index("method").loc[names]
            fig.add_scatter(x=g.change_pct, y=np.arange(4)[::-1] + dy, mode="markers", name=model,
                            marker=dict(color=colour, size=10, symbol="circle" if dy > 0 else "square"),
                            error_x=dict(type="data", symmetric=False, array=g.ci_high - g.change_pct,
                                         arrayminus=g.change_pct - g.ci_low, color=colour, thickness=2, width=0),
                            customdata=np.stack([g.index, g.ci_low, g.ci_high], 1),
                            hovertemplate="%{customdata[0]}, " + model + "<br><b>%{x:+.1f}%</b> (95% interval "
                                          "%{customdata[1]:.1f} to %{customdata[2]:.1f})<extra></extra>")
        style(fig, 290)
        fig.update_layout(showlegend=True, legend=dict(orientation="h", y=1.15, x=0, font=dict(color=INK)))
        fig.update_xaxes(range=[-11.5, 1.5], ticksuffix="%", showgrid=True, gridcolor=GRID)
        fig.update_yaxes(tickvals=[3, 2, 1, 0], ticktext=names, showgrid=False, tickfont_color=INK)
        with col:
            st.markdown(f"**{title}**")
            show(fig, f"forest_{fold}")
    st.caption("Further left is better. The score (Winkler) charges for wide ranges and for misses. Bars are 95% intervals from "
               "resampling blocks of days. Blue circles and orange squares are two different forecasting models.")

    k = st.columns(3)
    m = d[(d.status == "confirmatory") & (d.method == "CONTINA (published rate)") & (d.variant == "original")]
    busy = p[(p.status == "confirmatory") & (p.variant == "integer-aware") & (p.zones == "busy")].change_pct
    k[0].metric("Comparisons where the fix helped", f"{int((c.ci_high < 0).sum())} of {len(c)}")
    k[1].metric("Quiet-zone misses that were empty ranges", f"up to {m.empty_share_of_quiet_misses.max():.0%}",
                help="CONTINA at its published learning rate. The fix brings this to zero.")
    k[2].metric("Largest change in busy zones", f"{busy[busy.abs().idxmax()]:+.1f}%", help="Positive is slightly worse.")

    st.subheader("What did not work")
    s = result("paired")
    s = s[s.zones.str.startswith("quiet")]
    a, b = s[s.versus == "Tracker, no pooling"].change_pct, s[s.versus == "SPACT, random map"].change_pct
    worst = r[(r.status == "confirmatory") & (r.method == "CONTINA") & (r.gamma == 0.05)].pivot_table(
        index=["fold", "model"], columns="variant", values="winkler_quiet")
    harm = ((worst["integer-aware"] / worst["original"] - 1) * 100)
    st.markdown(
        f"- **Sharing information between neighbouring zones.** This was the first idea, and the one CONTINA's authors suggest. "
        f"It made quiet zones {a.min():.1f}% to {a.max():.1f}% worse than the same method without sharing, and a shuffled map did about as well as the real one "
        f"({b.min():+.1f}% to {b.max():+.1f}%).\n"
        f"- **The fix with a very fast learning rate.** With CONTINA at rate 0.05 it was {harm.min():.1f}% to {harm.max():.1f}% worse. "
        "Tuning on past data avoids that setting.\n"
        "- **Large gains everywhere.** The benefit was clear in July 2014 and small in March 2015.")

    st.subheader("Papers behind this")
    st.dataframe(pd.DataFrame([
        ("CONTINA: confidence intervals for traffic demand", "Transportation Research Part C, 2026", "Closest prior work; drops quiet regions", "https://doi.org/10.1016/j.trc.2025.105502"),
        ("Uncertainty of travel demand with probabilistic GNNs", "IEEE Trans. Intelligent Transportation Systems, 2024", "Choice of distribution matters more than network", "https://doi.org/10.1109/TITS.2024.3367779"),
        ("Sparse travel demand with spatial-temporal GNNs", "ACM KDD, 2022", "Models the many zeros directly", "https://doi.org/10.1145/3534678.3539093"),
        ("Adaptive conformal inference under distribution shift", "NeurIPS, 2021", "The adaptive method the fix is added to", "https://proceedings.neurips.cc/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html"),
        ("Short-term ride-hailing demand with deep learning (UberNet)", "J. Big Data Analytics in Transportation, 2021", "Also studies 2014 Uber pickups in New York; point forecasts only", "https://doi.org/10.1007/s42421-021-00041-4"),
    ], columns=["Paper", "Published in", "Why it matters here", "Link"]), hide_index=True, width="stretch", column_order=["Paper", "Link", "Published in", "Why it matters here"],
        column_config={"Link": st.column_config.LinkColumn(display_text="Open")})
    st.caption("Method, proof, protocol and code are in the research folder.")


@st.cache_data
def facts(name):
    Y, idx = panel(name)
    z, city = zones(), pd.Series(Y.sum(1))
    tot = Y.sum(0)
    top = np.argsort(-tot)[:5]
    hour, day = city.groupby(idx.hour).mean(), city.groupby(idx.dayofweek).mean()
    boro = pd.Series(tot).groupby(z.borough).sum().sort_values(ascending=False)
    b = bases().query("dataset == @name").iloc[0]
    return {
        "total": f"{tot.sum():,} pickups were recorded.",
        "zone": "The busiest zones are " + ", ".join(f"{z.zone[i]} ({tot[i]:,})" for i in top) + ".",
        "hour": f"Demand peaks at {clock(int(hour.idxmax()))} with {hour.max():,.0f} pickups an hour, "
                f"and is lowest at {clock(int(hour.idxmin()))} with {hour.min():,.0f}.",
        "day": f"{DAYS[day.idxmax()]} is the busiest day and {DAYS[day.idxmin()]} the quietest.",
        "borough": "By borough: " + ", ".join(f"{k} {v / tot.sum():.1%}" for k, v in boro.items()) + ".",
        "base": f"Base {b.base} dispatched the most trips, {b.trips:,}.",
    }


KEYWORDS = {"borough": ("borough", "manhattan", "brooklyn", "queens", "bronx", "staten"),
            "base": ("base", "dispatch"), "hour": ("hour", "peak", "time", "when", "rush"),
            "day": ("day", "week"), "zone": ("zone", "area", "neighborhood", "neighbourhood", "where", "busiest"),
            "total": ("total", "how many", "trips")}


def ask_gemini(key, question, context):
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError:
        return "Gemini support needs one more package: `pip install langchain-google-genai`"
    try:
        llm = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-flash-latest"),
                                     google_api_key=key, temperature=0.2)
        return llm.invoke("Answer in 2 to 4 sentences using only these facts about Uber pickups in New York. If they "
                          f"do not contain the answer, say so.\n\n{context}\n\nQuestion: {question}").content
    except Exception as e:
        return f"Gemini could not answer: {type(e).__name__}. Check the key, or clear it to use the built-in answers."


def ask():
    st.title("Ask about the trips")
    a, b = st.columns([2, 3], gap="large")
    with a:
        name = period_picker("p3")
    with b:
        key = st.text_input("Gemini API key (optional)", type="password",
                            help="Without a key, questions are matched to facts computed from the data.")
    f = facts(name)
    log = st.session_state.setdefault("chat", [])
    q = None
    if not log:
        picks = ["Which zones are busiest?", "When does demand peak?", "How do the boroughs compare?", "Which base dispatches most?"]
        for col, p in zip(st.columns(4), picks):
            if col.button(p, width="stretch"):
                q = p
    q = st.chat_input("Ask about zones, hours, days, boroughs or bases") or q
    if q:
        if key:
            answer = ask_gemini(key, q, "\n".join(f.values()))
        else:
            hits = [k for k, words in KEYWORDS.items() if any(w in q.lower() for w in words)][:2]
            answer = " ".join(f[k] for k in hits) or "I can answer about zones, hours, days, boroughs, bases and totals. " + f["total"]
        period = next(k for k, v in PERIODS.items() if v == name)
        log += [("user", q), ("assistant", f"{answer} ({period})")]
        st.rerun()
    for role, text in log:
        with st.chat_message(role, avatar=":material/person:" if role == "user" else ":material/local_taxi:"):
            st.markdown(text)
    if log and st.button("Clear conversation"):
        st.session_state.chat = []
        st.rerun()


st.navigation([
    st.Page(demand, title="Demand", icon=":material/map:", default=True),
    st.Page(forecasts_page, title="Forecast", icon=":material/show_chart:", url_path="forecast"),
    st.Page(research_page, title="Research", icon=":material/science:", url_path="research"),
    st.Page(ask, title="Ask", icon=":material/chat:", url_path="ask"),
], position="top").run()
