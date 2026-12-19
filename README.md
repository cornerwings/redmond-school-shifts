# Redmond school distance shifts

An unofficial map of how the LWSD boundary realignment scenarios (A, B, C; December 2026 drafts) change walking distance to elementary and middle school for homes around Redmond.

Live site: https://redmond-school-shifts.amplify.app

## How it works

Walking distances are shortest routes on the OpenStreetMap walk network. Unnamed dirt and gravel trails are left out (`WALK_POLICY=no_unpaved`, the default in `src/compute.py`). Each home snaps to the street named in its address. The walk limits are 1.5 mi for elementary and 2 mi for middle school.

## Pipeline

```sh
uv venv && uv pip install -r requirements.txt
python src/fetch_parcels.py    # King County parcels + address points -> data/work
python src/compute.py          # walk graph + distances (WALK_POLICY=all|no_unpaved|named|nodirt|streets)
python src/export.py           # -> out/web/*.json
python src/export_detail.py    # routes and streets -> out/web
```

`out/web/index.html` is edited by hand. No script writes it.

## Deploy (AWS Amplify Gen 3)

```sh
cp out/web/* deploy/public/
cd deploy
aws amplifygen3 deploy --prebuilt public                 # preview
aws amplifygen3 deploy -e production --prebuilt public   # production
```

## Layout

- `src/`: distance pipeline
- `students/`: student-density modeling experiments
- `data/raw/`: district boundaries, schools and capacity (assessor extracts and the board PDF are not committed)
- `out/web/`: the static site
