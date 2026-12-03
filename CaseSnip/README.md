# CaseSnip

Upload an Indian court judgment as a PDF and get back the three paragraphs that carry the
decision (the ratio decidendi), the outcome and the areas of law.

Live site: https://casesnip.vercel.app

## Layout

| Folder | What it is | Hosted on |
|---|---|---|
| `site/` | The website: static HTML, CSS and JavaScript, no build step | Vercel |
| `api/` | The model service: FastAPI on CPU, running three InLegalBERT-based models (ratio paragraphs, outcome, areas of law) | Azure Container Apps |

```
site/
  index.html               all screens: home, reading, result
  assets/                  app.js, site.css, icons
  data/sample-result.json  a real result, shown as the sample
  gavel-reveal/            the 3D gavel animation that plays when a result arrives
  vercel.json              security headers
api/
  server/app.py            the web service: endpoints, upload checks, rate limit
  casesnip/
    text.py                PDF text, the outcome a judgment states, word chunks
    paragraphs.py          headnote and paragraph splitting
    layers.py              network parts shared by the three models
    ratio.py               ratio paragraphs
    outcome.py             outcome (the judgment's own words first, the model otherwise)
    areas.py               areas of law with their citations
    citations.py           citation patterns
    taxonomy.py            which area a statute or Article belongs to
    title.py               case title read from the PDF
  weights/                 per-area thresholds; the three model files go here
  Dockerfile, requirements.txt
```

## How it works

The page sends the PDF to the model service and shows the answer in two steps:

1. `POST /api/analyse` (multipart: `file`) returns two JSON lines. The first holds the ratio
   paragraphs and the outcome.
2. The second line, `{"areas": ...}`, holds the areas of law with the citations found for each.

`GET /api/health` reports whether the models are loaded, and `GET /api/sample` returns the
bundled sample result. The service accepts browser calls only from the site's own addresses
and from `http://127.0.0.1:8766`.

## Run the website locally

```bash
cd site
python -m http.server 8766
```

Open http://127.0.0.1:8766/. Add `#sample` to the address to open the sample result without
uploading anything.

The address of the model service is set in `site/index.html`
(`<meta name="ratio-api" content="...">`). If it changes, also update `connect-src` in the
Content-Security-Policy in `site/index.html` and `site/vercel.json`.

## Run the model service

The model files (about 520 MB each) are not in this repository. Place them in `api/weights/`:

- `o3_ratio_integral_lex_s101_fp32.pt`
- `o1_outcome_integral_hidden1_fp32.pt`
- `o2_areas_integral_pars_s101_fp32.pt`

Then build and run the container:

```bash
cd api
docker build -t casesnip-api .
docker run -p 7860:7860 casesnip-api
```

## Deploy

- Website: a Vercel project with its root directory set to `site/`.
- Model service: push the image to a container registry and run it on Azure Container Apps
  (2 vCPU, 4 GiB, scale to zero).

## Limits

- Text-based PDFs only, up to 20 MB.
- An uploaded PDF is written to a temporary file, read once and deleted. Nothing is stored.
- A research prototype, not legal advice.

Licence: AGPL-3.0, because the model service uses PyMuPDF.
