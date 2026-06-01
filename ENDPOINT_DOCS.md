# Lens Modal Endpoint Documentation

## Overview

This service hosts the `microsoft/Lens` text-to-image model on Modal behind an asynchronous HTTP API.

## Base URL

| Tier | Description | Base URL |
|------|-------------|----------|
| H100 | Hopper GPU endpoint using MXFP4 text-encoder kernels | `https://mariecoderinc--lens-inference-lensinference-web.modal.run` |

The unique endpoint is produced by the Modal app name `lens-inference` and web function name `lensinference_web`. GPU work is handled by the `LensInference` class.

## Usage

### Submit a Job

```bash
curl -X POST "https://mariecoderinc--lens-inference-lensinference-web.modal.run/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A cinematic mountain lake at sunrise, soft mist, detailed reflections",
    "model": "lens",
    "steps": 20,
    "cfg": 5.0,
    "base_resolution": 1440,
    "aspect_ratio": "1:1"
  }'
```

### Poll a Job

```bash
curl "https://mariecoderinc--lens-inference-lensinference-web.modal.run/result/{job_id}"
```

Completed jobs return PNG bytes. Queued, generating, and failed jobs return JSON status.

## Request Fields

| Field | Type | Required | Default | Notes |
|-------|------|----------|---------|-------|
| `prompt` | string | Yes | none | Text prompt for image generation. |
| `model` | string | No | `lens` | Only `lens` is valid. |
| `steps` | integer | No | `20` | Lens default for `microsoft/Lens`. |
| `cfg` | number | No | `5.0` | Guidance scale. |
| `base_resolution` | integer | No | `1440` | Must be `1024` or `1440`. |
| `aspect_ratio` | string | No | `1:1` | One of `1:2`, `9:16`, `2:3`, `3:4`, `1:1`, `4:3`, `3:2`, `16:9`, `2:1`. |
| `width` / `height` | integer | No | null | Compatibility fields. If supplied without `aspect_ratio`, the closest supported Lens aspect ratio is used. |
| `seed` | integer | No | null | Enables deterministic generation. |
| `negative_prompt`, `scheduler`, `pag_scale`, `sag_scale` | mixed | No | null | Accepted for compatibility but ignored by Lens. |

## Deploy

Create the Hugging Face token secret before warming or deploying:

```bash
modal secret create --force huggingface-token \
  HF_TOKEN=<your-hugging-face-token> \
  HUGGING_FACE_HUB_TOKEN=<your-hugging-face-token>
```

Warm the persistent Hugging Face cache volume, then deploy the endpoint:

```bash
modal run modal_lens.py::warm_cache
modal deploy modal_lens.py --strategy recreate
```

The deployment is configured for `GPU_TYPE = "H100"` in `config.py`. H100 keeps the GPT-OSS text encoder on the MXFP4 path; the Modal image pins `kernels>=0.11.0,<0.12.0` for compatibility with `transformers==5.8.0`.

## Smoke Test

```bash
python test_inference.py
```

The latest verified test completed as job `cef87544-976c-4edb-9ec4-37d987bb3d8e` and saved `test_output_lens.png` as a `1024 x 1024` PNG.

## Python Client

```python
import modal

Model = modal.Cls.lookup("lens-inference", "LensInference")
Model().process_job.remote(
    job_id="test-job",
    input_data={
        "prompt": "A cat holding a sign that says hello world",
        "model": "lens",
        "steps": 20,
        "cfg": 5.0,
        "base_resolution": 1440,
        "aspect_ratio": "1:1",
    },
)
```
