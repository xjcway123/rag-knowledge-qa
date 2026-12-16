"""LLM 封装：OpenAI 兼容协议，默认对接 DeepSeek；没有 Key 时优雅降级为抽取式回答。"""

from __future__ import annotations

import json
import re


class LLMClient:
    def __init__(self, settings):
        self.settings = settings
        self.model = settings.llm_model
        self.base_url = settings.llm_base_url
        self.api_key = settings.llm_api_key
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens
        self._client = None

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=60, max_retries=2)
        return self._client

    def chat(self, messages: list[dict], temperature: float | None = None, max_tokens: int | None = None) -> str:
        if not self.available:
            raise RuntimeError("未配置 LLM API Key（KBQA_LLM_API_KEY），无法调用生成模型")
        resp = self._client_call(
            messages,
            temperature=self.temperature if temperature is None else temperature,
            max_tokens=self.max_tokens if max_tokens is None else max_tokens,
        )
        return resp

    def _client_call(self, messages: list[dict], temperature: float, max_tokens: int) -> str:
        client = self._get_client()
        completion = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (completion.choices[0].message.content or "").strip()


def extract_json_array(text: str) -> list[str]:
    """从模型输出里抠出 JSON 数组，容忍 ```json 包裹与前后废话。"""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return [str(x).strip() for x in data if str(x).strip()]
    except Exception:
        pass
    bracket = re.search(r"\[[\s\S]*\]", text)
    if bracket:
        try:
            data = json.loads(bracket.group(0))
            if isinstance(data, list):
                return [str(x).strip() for x in data if str(x).strip()]
        except Exception:
            pass
    return []
