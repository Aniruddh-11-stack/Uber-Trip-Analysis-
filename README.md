# Uber Trip Analysis: New York City

18.7 million real Uber pickups (April to September 2014, January to June 2015), an interactive
dashboard, next-hour demand forecasts for every taxi zone, and a study of why demand ranges fail
in quiet neighbourhoods.

![Demand page: pickups by zone, hour, weekday, day and dispatch base](docs/dashboard_demand.png)

**Contents:** [Run it](#run-the-dashboard) · [Dashboard tour](#dashboard-tour) · [The data](#the-data) ·
[Exploring the data](#exploring-the-data) · [Research](#the-research-in-brief) · [Files](#files)

## Run the dashboard

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt   # research code and notebook: requirements-research.txt
streamlit run app.py
```

No download needed: hourly counts for all 263 zones are included.

## Dashboard tour

**Demand** (shown above). Filter by period, weekdays or weekends, and hours of the day. The map
shades each taxi zone by pickups per hour.

**Forecast.** Pick any zone and week to compare the next-hour forecast with what happened. The shaded
band is the 90% range, and red diamonds mark hours that fell outside it.

![Forecast page: actual pickups, forecast and 90% range for Midtown Center](docs/dashboard_forecast.png)

**Research.** The problem found in quiet neighbourhoods, the fix, the test results and what did not work.

![Research page: effect of the fix in two held-out months](docs/dashboard_research.png)

**Ask.** Plain-English questions answered with facts computed from the data. A Gemini key is optional.

![Ask page: a question about boroughs and its answer](docs/dashboard_ask.png)

## The data

Each raw record is one pickup: a time, a place and the dispatch base that sent the car. For analysis,
pickups are counted per hour in each of New York's 263 taxi zones.

| | April to September 2014 | January to June 2015 |
|---|---|---|
| Pickups in the raw files | 4,534,327 | 14,270,479 |
| Pickups used | 4,443,251 (98.0%) | 14,264,215 (99.96%) |
| Location given as | latitude and longitude | taxi zone number |
| Average pickups per day | 24,280 | 78,808 |
| Zone-hours with no pickups | 58% | 32% |

Unused pickups fell outside the taxi zones or had an unknown zone. There are no fares, destinations,
drop-offs or rider details, so this data cannot answer questions about price or trip length. It also
has a gap from October to December 2014.

## Exploring the data

### Uber was growing fast

![Pickups per day in both periods](docs/eda_growth.png)

Average daily pickups rose 81% from April to September 2014 (18,483 to 33,538) and 49% from January to
June 2015 (63,002 to 93,847). A model trained on old months therefore tends to guess too low. The
sharpest drop is the blizzard of 27 January 2015: no pickups at all were recorded from 11 pm on the 26th until 8 am.

### Weekdays follow work, weekends follow nightlife

![Average pickups by hour, weekdays against weekends](docs/eda_daily_rhythm.png)

Weekdays have a morning peak (7 am in 2014, 8 am in 2015) and a larger evening one (5 pm, then 7 pm).
Weekends have no morning peak and stay busy past midnight: in 2015, midnight was the busiest weekend hour.

### The busiest time of the week moved

![Average pickups by weekday and hour](docs/eda_weekly_heatmap.png)

In 2014 the busiest hour of the week was Thursday at 5 pm. By 2015 it was Saturday at 11 pm, and
Saturday had gone from a middling day to the busiest.

### Demand is concentrated in Manhattan, a little less each year

![Share of pickups by borough](docs/eda_boroughs.png)

Manhattan's share fell from 77.5% to 72.7% as Brooklyn, Queens and the Bronx grew. Half of the 2014
pickups came from about 20 zones. JFK and LaGuardia airports each account for about 2%. The chart leaves out
Newark Airport, which had 0.7% in 2014.

### Most zones are quiet

![Number of zones by average pickups per hour](docs/eda_quiet_zones.png)

Orange bars are zones averaging under 2 pickups an hour: 181 of 263 in 2014 and 124 in 2015. They hold
only 5.5% and 2.7% of pickups, so overall averages hide them. They are the subject of the research below.

The two periods use different location formats, and 2015 includes more dispatch bases (eight against
five), so treat comparisons between years as approximate.

## The research in brief

Recent work on demand ranges deletes regions averaging under 2 trips an hour. Here that is 181 of
263 zones in 2014. Keeping them exposes a fault: adaptive methods shrink ranges in quiet zones until
they are empty. Stopping at a single whole number improved the quiet-zone score in all 16 comparisons
on two months held back for the test: by 2% to 9% in July 2014 and about 1% or less in March 2015.
Details, proof and limitations: [research/README.md](research/README.md).

Forecast error on months the models never trained on (mean absolute error, pickups per zone per hour):

| Test period | Same hour last week | LightGBM | Graph network |
|---|---|---|---|
| September 2014 | 2.19 | 1.58 | 1.55 |
| May and June 2015 | 4.33 | 3.01 | 3.05 |

## Files

```
app.py                     dashboard
research/                  data pipeline, EDA charts, forecasters, interval methods, results, tests
docs/                      images used in this page
Uber_Trip_Analysis.ipynb   original walkthrough notebook (runs on synthetic sample data)
```

The notebook's numbers come from randomly generated trips, so treat it as a tutorial, not as findings.
Rebuild the charts above with `python -m research.eda`.

## Data source

NYC Taxi & Limousine Commission trip records, obtained by
[FiveThirtyEight](https://github.com/fivethirtyeight/uber-tlc-foil-response); zone map from the TLC.
