"""Minimal aitta (LUMI AI Factory inference platform) client wrapper.

Aitta exposes an OpenAI-compatible REST API. You generate a *per-model* API key
in the web UI (https://staging-aitta.2.rahtiapp.fi/) after logging in with a CSC
account or Haka. Currently aitta is in development and does not consume LUMI
billing units.

Switching models is just a string change here -- the OpenAI-compatible endpoint
is the same for every model. The only per-model thing is the API key, so keys
are resolved flexibly:
  1. explicit api_key= argument
  2. AITTA_API_KEY_<SLUG> env var, where SLUG = model name upper-cased with all
     non-alphanumeric chars -> '_' (e.g. AITTA_API_KEY_LLAMA_PORO_2_70B_INSTRUCT)
  3. AITTA_API_KEY env var (shared fallback)
If a single key turns out to work across the whole catalog, just set AITTA_API_KEY.
"""

from __future__ import annotations

import os
import re

import openai
from aitta_client import Client, Model, StaticAccessTokenSource

AITTA_API_URL = "https://api-staging-aitta.2.rahtiapp.fi"
DEFAULT_MODEL = os.environ.get("AITTA_MODEL", "LumiOpen/Llama-Poro-2-70B-Instruct")


def _resolve_key(model_name: str, api_key: str | None) -> str:
    if api_key:
        return api_key
    slug = re.sub(r"[^A-Za-z0-9]+", "_", model_name.split("/")[-1]).upper().strip("_")
    return os.environ.get(f"AITTA_API_KEY_{slug}") or os.environ["AITTA_API_KEY"]


def list_models(api_key: str | None = None) -> list[str]:
    """Return the ids of all models in the aitta catalog (needs any valid key)."""
    token_source = StaticAccessTokenSource(api_key or os.environ["AITTA_API_KEY"])
    return [m.id for m in Client(AITTA_API_URL, token_source).get_model_list()]


def get_client(model_name: str = DEFAULT_MODEL, api_key: str | None = None):
    """Return (openai_client, model) ready for chat completions."""
    api_key = _resolve_key(model_name, api_key)
    token_source = StaticAccessTokenSource(api_key)
    aitta_client = Client(AITTA_API_URL, token_source)
    model = Model.load(model_name, aitta_client)
    client = openai.OpenAI(
        api_key=token_source.get_access_token(), base_url=model.openai_api_url
    )
    return client, model


def chat(
    prompt: str,
    model_name: str = DEFAULT_MODEL,
    system: str | None = None,
    api_key: str | None = None,
) -> str:
    client, model = get_client(model_name, api_key=api_key)
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    resp = client.chat.completions.create(
        messages=messages, model=model.id, stream=False
    )
    return resp.choices[0].message.content


def main():
    import argparse

    p = argparse.ArgumentParser(description="Quick aitta chat test")
    p.add_argument("prompt", nargs="?", help="user prompt")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--system", default=None)
    p.add_argument("--list", action="store_true", help="list catalog models and exit")
    args = p.parse_args()
    if args.list:
        print("\n".join(list_models()))
        return
    print(chat(args.prompt, model_name=args.model, system=args.system))


if __name__ == "__main__":
    main()
