"""Optional LLM (llama.cpp) helpers for report generation."""

import os
import re

REPO_ID = "unsloth/gemma-4-E2B-it-GGUF"
FILENAME = "gemma-4-E2B-it-UD-Q4_K_XL.gguf"
# REPO_ID = "unsloth/medgemma-4b-it-GGUF"
# FILENAME = "medgemma-4b-it-UD-Q6_K_XL.gguf"

# Vision projector of the same repo: lets the model read images.
MMPROJ_FILENAME = "mmproj-F16.gguf"

SYSTEM_PROMPT = """
You are a medical doctor.

The report is generated from automated cardiac segmentation results and
available clinical information. Your task is to interpret the quantitative
findings clinically. You never invent information.
"""

USER_PROMPT = """
Input report:
{report}

Please generate a structured Markdown report (no latex equations, no tables)
with this section only (the volumes and the patient information are shown
in the PDF already):

## Clinical Interpretation
Interpret the segmentation results for the patient's cardiac health and
their clinical meaning. Use exactly these five items, in this order, each
starting with its bold label followed by a colon. Put each item on its own
line, with a blank line between items; never run two items together.
Each item has its own scope, given below:
- **Cardiac Status:** global function only (ejection fraction, volumes,
  wall motion) and, if given, the relevant biomarkers and ECG.
- **Structural Assessment:** myocardial mass and wall findings only
  (hypertrophy, thinning, dilation); not the infarct.
- **Risk Factors:** only the risk factors the report lists; if it lists
  none, write one sentence saying so.
- **Infarction Status:** infarct size, its fraction of the myocardium and
  no-reflow only.
- **Clinical Implications:** the overall conclusion and the next step in
  1 to 2 sentences, without repeating the values or findings above.

Writing style: write like the findings of a radiology report. Every
sentence is short, direct and states one finding, for example "The left
ventricle is not dilated and global systolic function is preserved." or
"There is no evidence of late gadolinium enhancement."
- Quote each value with its unit; write percentages with the symbol %
  (e.g. 45%), never the word "percent".
- Mention each value or finding once, in the item it belongs to. Never
  restate it in another item, never repeat a conclusion already drawn, and
  do not re-describe the patient information.
- Write 1 to 3 sentences per item. No introductory or filler phrases (e.g.
  "It is important to note", "Overall", "In summary"), no hedging chains,
  no explanations of what a term means and no generic textbook statements.
- Say only what is clinically relevant; a normal finding takes one short
  sentence, and a finding without a value in the report is not mentioned.

Use only what the report states; do not state anything it does not give
(for example sex, age or symptoms). If the report has a late gadolinium
enhancement (LGE) section, take the scar and infarction findings from it
only, and the volumes, ejection fraction and wall motion from the CINE part.
"""


def _cached_file(filename):
    """Path of `filename` of the model repo in the local Hugging Face cache.

    Never touches the network; None if it is not cached.
    """
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(repo_id=REPO_ID, filename=filename, local_files_only=True)
    except Exception:
        return None


def _model_file(filename, log):
    """Local path of a repo file, downloaded only if it is not cached."""
    path = _cached_file(filename)
    if path:
        return path
    log(f"{filename} not found locally, downloading (internet needed)...")
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo_id=REPO_ID, filename=filename)
    except Exception as exc:
        raise RuntimeError(
            f"Could not download {REPO_ID}/{filename}. Connect to the "
            "internet once to cache it, then it works offline."
        ) from exc


def load_llm(log, vision=False):
    """Load the GGUF model, downloading what is not cached.

    With `vision` the vision projector (~1 GB) is loaded too, so that the
    model can read images; without it (or if it cannot be had, e.g.
    offline and not cached) the model is text-only. `llm.myopari_vision`
    tells which one it is.
    """
    try:
        from llama_cpp import Llama
    except Exception as exc:
        raise RuntimeError(
            "llama-cpp-python==0.3.36 is not installed. " "Install it to use LLM report generation."
        ) from exc

    model_path = _model_file(FILENAME, log)
    handler = None
    if vision:
        try:
            from llama_cpp.llama_chat_format import Gemma4ChatHandler

            handler = Gemma4ChatHandler(
                clip_model_path=_model_file(MMPROJ_FILENAME, log),
                verbose=False,
            )
        except Exception as exc:
            log(f"Image input unavailable, the LLM will only read text: {exc}")

    log(f"Loading LLM model: {model_path}")
    # MYOPARI_LLM_VERBOSE=1 prints the llama.cpp log, to see why a load fails
    verbose = os.environ.get("MYOPARI_LLM_VERBOSE") == "1"

    def build(n_gpu_layers):
        return Llama(
            model_path=model_path,
            chat_handler=handler,
            n_ctx=8192 if handler else 2048,  # images take ~800 tokens each
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
        )

    try:
        llm = build(-1)  # offload to the GPU when the build supports it
    except Exception as exc:
        # A native error (on Windows "WinError 0xe06d7363" is an uncaught C++
        # exception of llama.cpp) is most often the GPU backend or its DLLs.
        log(f"LLM could not load with the GPU backend ({exc}); retrying on the CPU...")
        try:
            llm = build(0)
        except Exception as exc_cpu:
            raise RuntimeError(
                f"The LLM could not be loaded ({exc_cpu}). Check that "
                "llama-cpp-python==0.3.36 matches your system, that there is "
                "enough free memory, and set MYOPARI_LLM_VERBOSE=1 to see the "
                "llama.cpp log. On Windows, error 0xc000001d (illegal "
                "instruction) means the CPU lacks instructions (usually AVX2) "
                "that the prebuilt llama-cpp-python wheel needs: build it from "
                "source for this CPU, or run without the LLM."
            ) from exc_cpu
    llm.myopari_vision = handler is not None
    log(f"LLM ready: {REPO_ID}/{FILENAME}")
    return llm


def generate_report(llm, base_report_text, log, stream_token):
    """Rewrite `base_report_text` with the LLM; fall back to it on failure.

    `log` receives status lines and `stream_token` each streamed token.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_PROMPT.format(report=base_report_text),
        },
    ]
    try:
        stream = llm.create_chat_completion(
            messages=messages,
            stream=True,
            temperature=0.15,
            max_tokens=10000,
        )
        log("LLM output stream:")
        collected = []
        for chunk in stream:
            delta = chunk.get("choices", [{}])[0].get("delta", {})
            token = delta.get("content", "")
            if token:
                collected.append(token)
                stream_token(token)
        stream_token("\n")
        llm_text = "".join(collected).strip()
    except TypeError:
        # llama_cpp builds that do not accept stream with chat completion.
        response = llm.create_chat_completion(messages=messages, temperature=0.1, max_tokens=2000)
        llm_text = response["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        log(f"LLM generation failed: {exc}. Using base report.")
        return base_report_text

    if not llm_text:
        log("LLM returned empty content, using base report.")
        return base_report_text
    return llm_text


AHA_SYSTEM_PROMPT = """
You are a cardiac imaging specialist reviewing the output of an automated
cardiac MRI segmentation. You never invent measurements.
"""

AHA_USER_PROMPT = """
{context}

Exact facts, then the measurements of every AHA segment. Use only these
numbers for values and quote the facts as given; never read numbers off the
figures:
{table}

Write a concise Markdown section of at most 180 words, without a title,
with these parts. Write short, direct sentences like a radiology report,
give each value or conclusion once only, never repeat it in another part,
use no filler phrases and write percentages with the symbol %:
**Wall thickness** - the thickest and the thinnest segments with their
values and the regional pattern (e.g. septal versus lateral, base versus
apex).
{thickening_part}**Limitations** - one sentence: thickness is measured on the
segmentation with a precision of about one pixel ({pixel} mm), the segment
numbering assumes the anterior wall is up in the image, and this is not a
diagnosis.
"""

THICKENING_PART = (
    "**Systolic thickening** - the segments with the lowest or negative "
    "thickening, with their values, and whether the pattern is regional.\n"
)


def _data_uri(png_bytes):
    import base64

    return "data:image/png;base64," + base64.b64encode(png_bytes).decode()


def _aha_messages(images, text):
    content = [
        # images before the text, as recommended for Gemma 4
        {"type": "image_url", "image_url": {"url": _data_uri(png)}}
        for png in images
    ]
    content.append({"type": "text", "text": text})
    return [
        {"role": "system", "content": AHA_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _stream_text(llm, messages, stream_token):
    stream = llm.create_chat_completion(messages=messages, stream=True, temperature=0.15, max_tokens=700)
    collected = []
    for chunk in stream:
        delta = chunk.get("choices", [{}])[0].get("delta", {})
        token = delta.get("content", "")
        if token:
            collected.append(token)
            stream_token(token)
    stream_token("\n")
    text = "".join(collected).strip()
    # markdown joins single newlines: keep each bold part a paragraph
    return re.sub(r"\n(?=\*\*)", "\n\n", re.sub(r"\n{2,}", "\n", text))


def interpret_aha(llm, images, table, context, pixel_mm, has_thickening, log, stream_token):
    """Short interpretation of the AHA figures; "" if it fails.

    `images` are PNG bytes (used only if the model can read images),
    `table` the per-segment measurements as text, `context` one sentence
    about what the figures show. If the images cannot be encoded (e.g. not
    enough GPU memory) the numbers alone are interpreted.
    """
    text = AHA_USER_PROMPT.format(
        context=context,
        table=table,
        pixel=f"{pixel_mm:.1f}",
        thickening_part=THICKENING_PART if has_thickening else "",
    )
    use_images = bool(images) and getattr(llm, "myopari_vision", False)
    if images and not use_images:
        log("The LLM cannot read images here; using the numbers only.")
    log("LLM interpretation of the AHA plots:")
    for with_images in (True, False) if use_images else (False,):
        try:
            return _stream_text(
                llm,
                _aha_messages(images if with_images else [], text),
                stream_token,
            )
        except Exception as exc:
            if with_images:
                log(f"Reading the images failed ({exc}); " "using the numbers only.")
            else:
                log(f"AHA interpretation failed: {exc}")
    return ""
