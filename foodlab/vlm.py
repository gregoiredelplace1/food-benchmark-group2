"""One interface for three vision-language models, with a disk cache for every call.

    vlm = load_vlm("qwen")      # Qwen3-VL-2B, runs locally (Mac, Colab GPU, or slowly on CPU)
    vlm = load_vlm("gemma")     # Gemma 4 E2B, runs locally
    vlm = load_vlm("gemini")    # Gemini Flash-Lite through the free tier (needs GEMINI_API_KEY)
    text = vlm.ask("TR-0001.jpg", "List the foods and their grams as JSON.")

Every answer is stored in cache/calls/<model>.jsonl. Asking the same question again
returns the stored answer, so notebooks re-run instantly and stay within free quotas.
"""
import base64
import hashlib
import io
import json
import os
import threading
import time

from PIL import Image

from .data import ROOT

CACHE_DIR = os.path.join(ROOT, "cache", "calls")
_CACHE_LOCK = threading.Lock()      # parallel calls write to the same cache file
_CLIENT_LOCK = threading.Lock()     # ... and must share a single Gemini client

MODELS = {
    "qwen": "Qwen/Qwen3-VL-2B-Instruct",
    "gemma": "google/gemma-4-E2B-it",
    "gemini": "gemini-3.5-flash-lite",
}


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_image(x):
    """-> (PIL image, digest). The digest identifies the image in the cache key. It is taken from
    the image FILE bytes, not from decoded pixels, so it is identical on every machine."""
    if isinstance(x, Image.Image):
        img = x.convert("RGB")
        return img, getattr(x, "_digest", None) or "px" + hashlib.sha1(img.resize((64, 64)).tobytes()).hexdigest()[:16]
    if isinstance(x, str) and x.startswith("data:"):
        x = base64.b64decode(x.split(",", 1)[1])
    if not isinstance(x, bytes):
        with open(x, "rb") as f:
            x = f.read()
    return Image.open(io.BytesIO(x)).convert("RGB"), hashlib.sha1(x).hexdigest()[:20]


def user_message(prompt, image=None):
    """A chat message in the format used throughout: text plus (optionally) one image."""
    content = ([{"type": "image", "image": image}] if image is not None else []) + [{"type": "text", "text": prompt}]
    return {"role": "user", "content": content}


class VLM:
    """Base class: caching and the convenience method ``ask``. Subclasses implement _generate."""

    def __init__(self, name, model_id, use_cache=True):
        self.name, self.model_id, self.use_cache = name, model_id, use_cache
        self.calls = self.cache_hits = 0
        self._cache = {}
        os.makedirs(CACHE_DIR, exist_ok=True)
        self._path = os.path.join(CACHE_DIR, self._cache_name() + ".jsonl")
        if os.path.exists(self._path):
            for line in open(self._path, encoding="utf-8"):
                try:
                    r = json.loads(line)
                    self._cache[r["key"]] = r["text"]
                except ValueError:
                    pass

    # -- public API ---------------------------------------------------------------
    def ask(self, image, prompt, system=None, max_new_tokens=400):
        """One image + one instruction -> the model's text answer."""
        msgs = ([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else [])
        return self.chat(msgs + [user_message(prompt, image)], max_new_tokens=max_new_tokens)

    def chat(self, messages, max_new_tokens=400):
        """messages: [{"role": "system"|"user"|"assistant", "content": [parts]}], parts are
        {"type": "text", "text": ...} or {"type": "image", "image": path | PIL image}."""
        loaded = []
        for m in messages:
            parts = [{"type": "text", "text": m["content"]}] if isinstance(m["content"], str) else m["content"]
            new = []
            for p in parts:
                if p["type"] == "image":
                    img, digest = _load_image(p["image"])
                    p = {"type": "image", "image": img, "digest": digest}
                new.append(p)
            loaded.append({"role": m["role"], "content": new})
        messages = loaded
        key = self._key(messages, max_new_tokens)
        self.calls += 1
        if self.use_cache and key in self._cache:
            self.cache_hits += 1
            return self._cache[key]
        if os.environ.get("WORKSHOP_CACHE_ONLY") == "1":          # for checking that a notebook replays fully
            raise RuntimeError("WORKSHOP_CACHE_ONLY is set and this call is not in the cache (%s)" % self.model_id)
        text = self._generate(messages, max_new_tokens)
        if not text.strip():                       # empty answer (e.g. token limit reached): not cached,
            return text                            # so that a rerun asks again instead of replaying it
        with _CACHE_LOCK:
            self._cache[key] = text
            with open(self._path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "text": text}, ensure_ascii=False) + "\n")
        return text

    # -- internals ----------------------------------------------------------------
    def _cache_name(self):
        return self.model_id.replace("/", "__")

    def _key(self, messages, max_new_tokens):
        flat = [[m["role"]] + [p["text"] if p["type"] == "text" else p["digest"]
                               for p in m["content"]] for m in messages]
        return hashlib.sha1(json.dumps([self.model_id, max_new_tokens, flat]).encode()).hexdigest()

    def _generate(self, messages, max_new_tokens):
        raise NotImplementedError

    def __repr__(self):
        return "%s(%s) calls=%d, from cache=%d" % (type(self).__name__, self.model_id, self.calls, self.cache_hits)


class LocalVLM(VLM):
    """An open-weight VLM from Hugging Face, run on this machine with transformers.

    The weights are loaded on first use, so a notebook that only replays cached answers
    never downloads the model.
    """

    def __init__(self, name, model_id, device=None, max_image_side=768, **kw):
        super().__init__(name, model_id, **kw)
        self.device = device or pick_device()
        self.max_image_side = max_image_side
        self.model = self.processor = None

    def load(self):
        if self.model is None:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
            from transformers.utils import logging as hf_logging
            hf_logging.disable_progress_bar()
            print("loading %s on %s (first use only) ..." % (self.model_id, self.device))
            dtype = torch.float32 if self.device == "cpu" else torch.bfloat16 if self.device == "cuda" else torch.float16
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.model = AutoModelForImageTextToText.from_pretrained(self.model_id, dtype=dtype).to(self.device).eval()
        return self

    def prepare(self, messages):
        """Chat messages -> model inputs (token ids and pixel values) on the right device."""
        self.load()
        clean = []
        for m in messages:
            parts = []
            for p in m["content"]:
                if p["type"] == "image":
                    img = p["image"].copy()
                    img.thumbnail((self.max_image_side, self.max_image_side))      # limit the number of image tokens
                    p = {"type": "image", "image": img}
                parts.append(p)
            clean.append({"role": m["role"], "content": parts})
        messages = clean
        inputs = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors="pt")
        return inputs.to(self.device)

    def _generate(self, messages, max_new_tokens):
        import torch
        inputs = self.prepare(messages)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class GeminiVLM(VLM):
    """Gemini through the Google AI Studio free tier. Needs the GEMINI_API_KEY variable.

    Free-tier limits are low and change often (check aistudio.google.com/rate-limit), so
    calls are spaced out and every answer is cached.
    """

    def __init__(self, name, model_id, min_seconds_between_calls=6.0, **kw):
        # GEMINI_THINKING=minimal|low|medium|high limits the thinking of "thinking" models (faster, cheaper).
        # Empty = the model's default. Each level has its own cache file.
        self.thinking = os.environ.get("GEMINI_THINKING", "").strip().lower() or None
        super().__init__(name, model_id, **kw)
        self.gap, self._last, self.client = min_seconds_between_calls, 0.0, None

    def _cache_name(self):
        return super()._cache_name() + ("__thinking-" + self.thinking if self.thinking else "")

    def _generate(self, messages, max_new_tokens):
        from google import genai
        from google.genai import types
        with _CLIENT_LOCK:                               # parallel calls: one shared client
            if self.client is None:
                key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
                if not key:
                    raise RuntimeError("Set GEMINI_API_KEY (free key from aistudio.google.com) to call Gemini. "
                                       "Cached answers work without a key.")
                # timeout: without it, a call cut by a network drop or a laptop sleep waits forever
                # 600 s: large thinking models (Gemini 4) sometimes take more than 120 s (error 504)
                self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=600_000))
        system = "\n".join(p["text"] for m in messages if m["role"] == "system" for p in m["content"])
        contents = []
        for m in messages:
            if m["role"] == "system":
                continue
            parts = [p["image"] if p["type"] == "image" else p["text"] for p in m["content"]]
            contents.append(types.Content(role="model" if m["role"] == "assistant" else "user",
                                          parts=[types.Part.from_text(text=x) if isinstance(x, str)
                                                 else types.Part.from_bytes(data=_jpeg(x), mime_type="image/jpeg")
                                                 for x in parts]))
        # "thinking" models (3.8 Flash, Gemini 4...) count their thinking in this limit:
        # GEMINI_TOKEN_MARGIN=8000 for them, otherwise the JSON answer is cut off
        margin = int(os.environ.get("GEMINI_TOKEN_MARGIN", 600))
        cfg = types.GenerateContentConfig(temperature=0.0, max_output_tokens=max_new_tokens + margin,
                                          thinking_config=(types.ThinkingConfig(thinking_level=self.thinking.upper())
                                                           if self.thinking else None),
                                          system_instruction=system or None)
        for attempt in range(6):
            wait = self.gap - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self.client.models.generate_content(model=self.model_id, contents=contents, config=cfg)
                try:                                    # why the model stopped (STOP, MAX_TOKENS, SAFETY...)
                    self.last_finish_reason = str(r.candidates[0].finish_reason)
                except (AttributeError, IndexError, TypeError):
                    self.last_finish_reason = "?"
                return (r.text or "").strip()
            except Exception as e:                      # rate limit or busy server: wait and retry; else: raise
                msg = str(e)
                retry = ("429", "RESOURCE_EXHAUSTED", "500", "503", "504", "DEADLINE_EXCEEDED", "UNAVAILABLE", "INTERNAL",
                         "timed out", "Timeout",
                         "Connect", "Disconnected", "RemoteProtocolError",
                         # dropped connection (e.g. laptop asleep): retry with a fresh connection
                         "Broken pipe", "Errno 32", "Connection reset", "EOF occurred", "SSL", "client has been closed")
                if any(code in msg or code in type(e).__name__ for code in retry):
                    time.sleep(20 * (attempt + 1))
                    continue
                raise
        raise RuntimeError("Gemini free-tier quota exhausted for %s. Use cached answers or try later." % self.model_id)


def _jpeg(img):
    b = io.BytesIO()
    img.save(b, format="JPEG", quality=90)
    return b.getvalue()


def load_vlm(name="qwen", **kw):
    """name: 'qwen', 'gemma', 'gemini', or a full model id."""
    model_id = MODELS.get(name, name)
    if model_id.startswith("gemini"):
        return GeminiVLM(name, model_id, **kw)
    return LocalVLM(name, model_id, **kw)


# ------------------------------------------------------------------ DSPy bridge
def as_dspy_lm(vlm, max_tokens=400):
    """Wrap one of our VLMs as a DSPy language model, so DSPy optimisers can drive it.

    DSPy (3.5+) talks to models through an "engine" with one method,
    complete(Request) -> Response. This engine translates DSPy's request into our chat
    format and returns the text. Our own disk cache is used; DSPy's cache is switched off.
    """
    import dspy
    from dspy.lm15 import ImagePart, Message, Response, TextPart, Usage

    class Engine:
        def complete(self, request):
            msgs = []
            if request.system:
                sys_text = request.system if isinstance(request.system, str) else \
                    "".join(p.text for p in request.system if isinstance(p, TextPart))
                msgs.append({"role": "system", "content": [{"type": "text", "text": sys_text}]})
            for m in request.messages:
                parts = []
                for p in m.parts:
                    if isinstance(p, TextPart):
                        parts.append({"type": "text", "text": p.text})
                    elif isinstance(p, ImagePart):
                        src = p.path or (base64.b64decode(p.data) if p.data else p.url)
                        parts.append({"type": "image", "image": src if not hasattr(src, "__fspath__") else str(src)})
                role = "assistant" if m.role == "assistant" else "system" if m.role == "developer" else "user"
                msgs.append({"role": role, "content": parts})
            limit = getattr(request.config, "max_tokens", None) or max_tokens
            text = vlm.chat(msgs, max_new_tokens=int(limit))
            return Response(id=None, model=vlm.model_id, message=Message.assistant([TextPart(text)]),
                            finish_reason="stop", usage=Usage(input_tokens=0, output_tokens=0, total_tokens=0))

    return dspy.BaseLM(model=vlm.model_id, engine=Engine(), cache=False, temperature=0.0, max_tokens=max_tokens)
