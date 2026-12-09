"""Generación automatizada de imágenes promocionales con FLUX vía Replicate (1:1, 16:9, 9:16)."""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from PIL import Image

DEFAULT_MODEL = "black-forest-labs/flux-schnell"
REPLICATE_API_BASE = "https://api.replicate.com/v1/models"
POLL_INTERVAL_SECONDS = 2
POLL_TIMEOUT_SECONDS = 120

BRAND_DESCRIPTION = (
    "AURA ROAST, a fictional artisanal specialty coffee brand with matte black "
    "and warm copper minimalist packaging, roasted coffee beans, and warm golden "
    "morning studio lighting"
)

PROMO_SPECS: list[dict[str, str]] = [
    {
        "ratio": "1:1",
        "filename": "promo_1x1.png",
        "placement": "Instagram Feed Post",
        "composition": (
            "Centered editorial product photography of an AURA ROAST specialty coffee bag "
            "next to a ceramic pour-over cup with rich crema on a travertine stone surface, "
            "scattered roasted beans, soft dramatic morning light, clean negative space at the top."
        ),
    },
    {
        "ratio": "16:9",
        "filename": "promo_16x9.png",
        "placement": "Web Hero Banner",
        "composition": (
            "Wide cinematic banner shot with the AURA ROAST coffee bag and steaming espresso "
            "positioned on the right third of a warm wooden café counter, roasted beans and "
            "subtle copper accents, generous clean dark-warm negative space on the left for web copy."
        ),
    },
    {
        "ratio": "9:16",
        "filename": "promo_9x16.png",
        "placement": "Instagram Story / Reel Cover",
        "composition": (
            "Vertical luxury commercial shot of freshly brewed specialty coffee being poured "
            "into a glass beside the AURA ROAST matte black coffee bag on a dark slate table, "
            "rising aromatic steam backlit by golden sunlight, clean upper and lower margins."
        ),
    },
]


def build_prompt(composition: str, brand: str = BRAND_DESCRIPTION) -> str:
    return (
        f"High-end commercial promotional photography for {brand}. "
        f"{composition} "
        "Photorealistic, 85mm lens, shallow depth of field, rich textures, "
        "no watermarks, no cluttered text overlays, studio color grading."
    )


def _format_http_error(exc: requests.HTTPError) -> str:
    resp = exc.response
    if resp is None:
        return str(exc)
    detail = ""
    try:
        body = resp.json()
        detail = body.get("detail") or body.get("title") or ""
    except ValueError:
        detail = resp.text[:200].strip()
    return f"HTTP {resp.status_code}" + (f": {detail}" if detail else "")


def generate_image(
    api_token: str,
    model: str,
    prompt: str,
    aspect_ratio: str,
    output_path: Path,
) -> tuple[int, int]:
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
        "Prefer": "wait=60",
    }
    payload = {
        "input": {
            "prompt": prompt,
            "aspect_ratio": aspect_ratio,
            "output_format": "png",
            "num_outputs": 1,
        }
    }

    url = f"{REPLICATE_API_BASE}/{model}/predictions"
    response = requests.post(url, headers=headers, json=payload, timeout=90)
    response.raise_for_status()
    prediction = response.json()

    poll_headers = {"Authorization": f"Bearer {api_token}"}
    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
    while prediction.get("status") in {"starting", "processing"}:
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Tiempo de espera agotado ({POLL_TIMEOUT_SECONDS}s) esperando la generación."
            )
        time.sleep(POLL_INTERVAL_SECONDS)
        poll_url = prediction["urls"]["get"]
        poll_resp = requests.get(poll_url, headers=poll_headers, timeout=30)
        poll_resp.raise_for_status()
        prediction = poll_resp.json()

    if prediction.get("status") != "succeeded":
        raise RuntimeError(
            f"Error de Replicate ({prediction.get('status')}): {prediction.get('error')}"
        )

    output = prediction.get("output")
    image_url = output[0] if isinstance(output, list) and output else output
    if not isinstance(image_url, str):
        raise RuntimeError(f"Respuesta inesperada de Replicate: {output!r}")

    img_resp = requests.get(image_url, timeout=60)
    img_resp.raise_for_status()

    image = Image.open(io.BytesIO(img_resp.content))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG")
    return image.size


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Genera piezas promocionales en formatos 1:1, 16:9 y 9:16 con FLUX (Replicate)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("part1/output"),
        help="Directorio donde se guardarán las imágenes generadas (default: part1/output).",
    )
    parser.add_argument(
        "--brand",
        type=str,
        default=BRAND_DESCRIPTION,
        help="Descripción del producto o marca ficticia para las piezas promocionales.",
    )
    args = parser.parse_args()

    api_token = os.getenv("REPLICATE_API_TOKEN")
    if not api_token:
        print(
            "Error: falta REPLICATE_API_TOKEN en el archivo .env de la raíz.\n"
            "Obtén tu token en https://replicate.com/account/api-tokens",
            file=sys.stderr,
        )
        sys.exit(1)

    model = os.getenv("REPLICATE_IMAGE_MODEL", DEFAULT_MODEL)
    print(f"Generando piezas promocionales con '{model}' (Replicate)...")

    failed = 0
    for spec in PROMO_SPECS:
        ratio = spec["ratio"]
        out_file = args.output_dir / spec["filename"]
        prompt = build_prompt(spec["composition"], brand=args.brand)

        print(f" -> [{ratio}] {spec['placement']}...")
        try:
            actual_w, actual_h = generate_image(
                api_token=api_token,
                model=model,
                prompt=prompt,
                aspect_ratio=ratio,
                output_path=out_file,
            )
            print(f"    Guardada en {out_file} ({actual_w}x{actual_h})")
        except requests.HTTPError as exc:
            failed += 1
            print(
                f"    Error de API en formato {ratio}: {_format_http_error(exc)}",
                file=sys.stderr,
            )
        except (requests.RequestException, TimeoutError, RuntimeError, OSError) as exc:
            failed += 1
            print(
                f"    Error generando formato {ratio}: {exc}",
                file=sys.stderr,
            )

    if failed:
        print(
            f"Finalizado con {failed} error(es) de {len(PROMO_SPECS)} piezas.",
            file=sys.stderr,
        )
        sys.exit(1)

    print("Proceso completado.")


if __name__ == "__main__":
    main()
