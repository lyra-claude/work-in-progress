"""Preregistered label normalization (fixed before any residual statistic was computed).

Rules (see PREREG.md section 2):
  model_org  = vendor of the base pretrained weights. Case/alias normalization,
               plus two corrections where metadata contradicts the base model.
  model_key  = normalized model_display (formatting variants merged); 'Multiple'
               stays 'Multiple' and such submissions are excluded from pair groups.
  agent_key  = agent_org as given (stripped); '' = missing.
"""
ORG_ALIAS = {"mistral": "Mistral", "deepseek": "DeepSeek", "Z-AI": "Z.ai"}
# Metadata contradicts the base model (model_org says OpenAI, weights are Qwen-family):
ORG_OVERRIDE = {
    "20240918_lingma-agent_lingma-swe-gpt-72b": "Qwen",
    "20240918_lingma-agent_lingma-swe-gpt-7b": "Qwen",
    "20241002_lingma-agent_lingma-swe-gpt-72b": "Qwen",
    "20241002_lingma-agent_lingma-swe-gpt-7b": "Qwen",
    "20250629_deepswerl_r2eagent_tts": "Qwen",  # DeepSWE-Preview = Qwen3-32B finetune
}
DISPLAY_ALIAS = {
    "Claude 3.5-Sonnet-20241022": "Claude 3.5 Sonnet",
    "CodeAct v2.1 (claude-3-5-sonnet-20241022)": "Claude 3.5 Sonnet",
    "swe-search": "Claude 3.5 Sonnet",
    "Claude 3.7 Sonnet w/ Review Heavy": "Claude 3.7 Sonnet",
    "Claude Sonnet 4": "Claude 4 Sonnet",
    "Claude Opus 4.5": "Claude 4.5 Opus",
    "GPT 5": "GPT-5",
    "GLM 4.5": "GLM-4.5",
    "GLM 4.6": "GLM-4.6",
    "Kimi K2 Instruct": "Kimi K2",
    "Qwen3-Coder 480B/A35B Instruct": "Qwen3-Coder-480B-A35B-Instruct",
    "TTS(Bo8)": "Skywork-SWE-32B",          # Skywork-SWE-32B + test-time scaling
    "TTS(Bo16)": "DeepSWE-Preview",          # DeepSWE-Preview + test-time scaling
}
DISPLAY_OVERRIDE = {
    # Skywork-SWE-32B is a finetune; its display names the base, the TTS twin is 'TTS(Bo8)'
    "20250616_Skywork-SWE-32B": "Skywork-SWE-32B",
    # June-2024 run predates claude-3-5-sonnet-20241022 (tags.model is a metadata error)
    "20240620_sweagent_claude3.5sonnet": "Claude 3.5 Sonnet (2024-06-20)",
}


def org(sub, raw):
    raw = (raw or "").strip()
    return ORG_OVERRIDE.get(sub, ORG_ALIAS.get(raw, raw))


def model_key(sub, raw):
    raw = (raw or "").strip()
    return DISPLAY_OVERRIDE.get(sub, DISPLAY_ALIAS.get(raw, raw))


def agent_key(raw):
    return (raw or "").strip()
