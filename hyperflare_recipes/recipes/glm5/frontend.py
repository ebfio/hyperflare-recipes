# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Resolve and annotate GLM-5 / GLM-5.3 chat templates for Helios."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from ignition.preparation.frontend import annotated_template_asset, downloaded_template_asset

_GLM53_ASSETS = Path(__file__).resolve().parent.parent / "glm53" / "assets"
_CALIBRATED_SHA256 = "34d5ee66b12fa6446cdae131c352b8f68cd85369e0e6fda115583805fada3891"

_ROLE_TAG_PATTERN = re.compile(r"(\{\{-?\s*['\"]<\|(?:system|user|assistant|observation)\|>['\"])")


def _annotate_generic_glm_template(text: str) -> dict[str, str]:
    """Ensure message boundary ``{%- mark -%}`` markers exist on custom GLM-5 Jinja templates."""
    if "{%- mark -%}" in text or "{% mark %}" in text:
        annotated = text
    else:
        annotated = _ROLE_TAG_PATTERN.sub(r"{%- mark -%}\1", text)
        if "{%- mark -%}" not in annotated:
            annotated = "{%- mark -%}" + text
    digest = hashlib.sha256(annotated.encode("utf-8")).hexdigest()
    return {"text": annotated, "sha256": digest}


def chat_template_asset(snapshot: str | Path, *, cache_dir: Path | None = None) -> dict[str, str]:
    """Return annotated ``{"text": ..., "sha256": ...}`` for a GLM-5 / GLM-5.3 checkpoint."""
    snapshot = Path(snapshot)
    jinja_path = snapshot / "chat_template.jinja"
    if jinja_path.is_file():
        source = jinja_path.read_bytes()
    else:
        tok_cfg_path = snapshot / "tokenizer_config.json"
        if not tok_cfg_path.is_file():
            raise FileNotFoundError(f"neither chat_template.jinja nor tokenizer_config.json found in {snapshot}")
        tok_cfg = json.loads(tok_cfg_path.read_text())
        tpl = tok_cfg.get("chat_template")
        if isinstance(tpl, list) and tpl:
            tpl = tpl[0].get("template")
        if not isinstance(tpl, str) or not tpl:
            raise ValueError(f"missing chat_template string in {tok_cfg_path}")
        source = tpl.encode("utf-8")

    sha = hashlib.sha256(source).hexdigest()
    if sha == _CALIBRATED_SHA256 and (_GLM53_ASSETS / "chat_template.zai.patch.json").is_file():
        return downloaded_template_asset(_GLM53_ASSETS / "chat_template.zai.patch.json", cache_dir=cache_dir)

    for patch_path in sorted(_GLM53_ASSETS.glob("chat_template*.patch.json")):
        patch = json.loads(patch_path.read_text())
        if patch.get("source_sha256") == sha:
            return annotated_template_asset(source, patch_path)

    return _annotate_generic_glm_template(source.decode("utf-8"))
