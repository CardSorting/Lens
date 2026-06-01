# Async Image Generation API (Lens)

This workspace supports only `microsoft/Lens`. Clients submit a generation request, receive a `job_id`, then poll until the generated PNG is available.

## Base URL

`https://mariecoderinc--lens-inference-lensinference-web.modal.run`

There is no authentication layer in the current FastAPI app. CORS is open for browser clients.

## Model

| Model ID | Hugging Face repository |
|----------|--------------------------|
| `lens` | `microsoft/Lens` |

The request body must omit `model` or set it to `"lens"`. Any other value is rejected by schema validation.

## Behavior Notes

- Jobs are stored in Modal state and generated in the background by the `LensInference` worker.
- Completed images are stored as `{job_id}.png` in the Modal Hugging Face cache volume and returned as raw PNG bytes.
- Defaults match the `microsoft/Lens` model card: `steps=20`, `cfg=5.0`, `base_resolution=1440`, and `aspect_ratio="1:1"`.
- `width` and `height` are compatibility fields. Lens generation uses `aspect_ratio`; if dimensions are supplied without `aspect_ratio`, the worker selects the closest supported Lens aspect ratio.
- `negative_prompt`, `scheduler`, `pag_scale`, and `sag_scale` are accepted for compatibility but are not sent to the Lens pipeline.
- The deployed worker uses `GPU_TYPE = "H100"` and keeps the GPT-OSS text encoder on the MXFP4 path with `kernels>=0.11.0,<0.12.0`.

## Backend Integration

Use a dedicated model ID and endpoint:

```ts
export const MODEL_IDS = {
    LENS: 'lens'
} as const;

export const MODEL_ENDPOINTS = {
    [MODEL_IDS.LENS]: 'https://mariecoderinc--lens-inference-lensinference-web.modal.run'
} as const;

export const MODEL_GENERATION_PARAMS = {
    [MODEL_IDS.LENS]: {
        defaultSteps: 20,
        defaultCfg: 5.0,
        baseResolution: 1440,
        aspectRatio: '1:1',
        hiresFix: false
    }
} as const;
```

Example worker request body:

```json
{
  "prompt": "A cinematic mountain lake at sunrise, soft mist, detailed reflections",
  "model": "lens",
  "steps": 20,
  "cfg": 5.0,
  "base_resolution": 1440,
  "aspect_ratio": "1:1"
}
```

## Submit Generation Job

`POST {BASE_URL}/generate`

Success response:

```json
{
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "queued"
}
```

Invalid request bodies return `422 Unprocessable Entity`.

## Poll Status / Get Result

`GET {BASE_URL}/result/{job_id}`

Alias:

`GET {BASE_URL}/jobs/{job_id}`

Queued or generating response:

```json
{
  "status": "generating",
  "updated_at": 1705512345.123,
  "job_id": "550e8400-e29b-41d4-a716-446655440000"
}
```

Completed jobs return `Content-Type: image/png`.

## Local Smoke Test

```bash
python test_inference.py
```

The latest verified smoke test completed as job `cef87544-976c-4edb-9ec4-37d987bb3d8e` and saved `test_output_lens.png` as a `1024 x 1024` PNG.

## Modal Setup

Create the Hugging Face token secret before warming or deploying:

```bash
modal secret create --force huggingface-token \
  HF_TOKEN=<your-hugging-face-token> \
  HUGGING_FACE_HUB_TOKEN=<your-hugging-face-token>
```

Warm the persistent Hugging Face cache volume:

```bash
modal run modal_lens.py::warm_cache
```

Then deploy the unique endpoint:

```bash
modal deploy modal_lens.py --strategy recreate
```
