import base64
import html
import io
import json
import os
import re
from collections import deque
from typing import Any, Dict, List, Optional

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from groq import APIStatusError, AuthenticationError, Groq, RateLimitError
from PIL import Image
from pypdf import PdfReader

load_dotenv()

st.set_page_config(
    page_title="AI Visual Concept Deconstructor",
    page_icon=":material/psychology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Current Groq free-tier compatible models (verified late 2026)
VISION_MODEL = "qwen/qwen3.8-27b"
TEXT_MODELS = {
    "GPT-OSS 120B (Best quality)": "openai/gpt-oss-120b",
    "GPT-OSS 20B (Fastest)": "openai/gpt-oss-20b",
    "Qwen 3.8 27B (Multimodal)": "qwen/qwen3.8-27b",
}

LANGUAGES = {
    "English": "Write all explanations, labels, examples, and quiz items in clear, simple English.",
    "Roman Urdu": (
        "Write all explanations, analogies, step-by-step points, examples, and quiz items in "
        "natural, easy-to-read Roman Urdu (Urdu written in English/Latin alphabet, as commonly used "
        "in Pakistan). Keep standard technical terms, formulas, and JSON keys in English."
    ),
    "Bilingual (English + Roman Urdu)": (
        "For every explanation, step, example, and quiz question, write a short English line "
        "followed by its easy Roman Urdu meaning in parentheses or on the next line. "
        "Keep all JSON keys in English."
    ),
}

LEVELS = ["Beginner (ELI5)", "High School / Intermediate", "University / Technical"]


def build_core_system_prompt(language: str, level: str) -> str:
    lang_instruction = LANGUAGES[language]
    return f"""You are an expert educator, visual thinker, and instructional designer.
Your task is to deconstruct any concept (from text, paragraph, image, or PDF excerpt) for a student at the **{level}** level.

Language requirement: {lang_instruction}

Respond ONLY with a valid JSON object matching this exact schema (keep JSON keys in English):
{{
  "title": "Short clear title of the concept",
  "simplified_explanation": {{
    "one_liner": "One-sentence plain summary",
    "detailed_explanation": "Clear 2-3 sentence easy explanation",
    "analogy": "Everyday analogy that makes the concept click",
    "key_terms": [
      {{"term": "Key term", "meaning": "Simple 1-sentence definition"}}
    ]
  }},
  "concept_map": {{
    "description": "1-2 sentence overview of how the ideas connect",
    "nodes": [
      {{"id": "N1", "label": "Main Concept", "detail": "1 short sentence explaining this node"}},
      {{"id": "N2", "label": "Sub Concept", "detail": "1 short sentence explaining this node"}}
    ],
    "edges": [
      {{"from": "N1", "to": "N2", "label": "short relation"}}
    ]
  }},
  "step_by_step": [
    {{
      "step_number": 1,
      "title": "Short step title",
      "explanation": "What happens in this step and why it matters"
    }}
  ],
  "real_world_examples": [
    {{
      "title": "Example title",
      "scenario": "Concrete real-life situation",
      "connection": "How it demonstrates the concept"
    }}
  ],
  "quiz": [
    {{
      "question": "Clear multiple-choice question",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "answer_index": 0,
      "explanation": "Short explanation of why this option is correct"
    }}
  ]
}}

Rules:
- Include 3 to 5 items in key_terms.
- Include 5 to 8 nodes in concept_map.nodes (first node N1 must be the main root concept). Keep every node label under 24 characters and detail concise.
- Include connected directed edges in concept_map.edges using only node IDs defined in concept_map.nodes. Keep edge labels under 18 characters.
- Include 4 to 6 items in step_by_step.
- Include 3 concrete items in real_world_examples.
- Include 4 multiple-choice questions in quiz, each with exactly 4 options and an integer `answer_index` from 0 to 3.
- Stay accurate, concise, and strictly grounded in the provided input."""


def build_simulation_system_prompt(language: str, level: str) -> str:
    lang_instruction = LANGUAGES[language]
    return f"""You are a creative front-end educator who builds compact, self-contained interactive HTML/CSS/JS learning simulations.

Create a clean, working, responsive interactive simulation that lets a **{level}** learner experiment with the given concept (using sliders, buttons, toggles, or clickable steps that visually update a diagram, chart, progress indicator, or animated SVG/Canvas in real time).

Language requirement for all visible UI labels and short instructions: {lang_instruction}

Output ONLY raw HTML starting with `<!DOCTYPE html>` and ending with `</html>`.
Do NOT wrap in markdown code fences. Do NOT include any external CDN links, external images, or external scripts. Use clean light/neutral styling with clear contrast, large readable fonts, a max width of 100%, and zero console errors."""


def build_tutor_system_prompt(data: Dict[str, Any], language: str, level: str) -> str:
    lang_instruction = LANGUAGES[language]
    title = data.get("title", "this concept")
    simp = data.get("simplified_explanation", {})
    summary = simp.get("detailed_explanation", "")
    steps = "; ".join(
        f"Step {s.get('step_number', i+1)}: {s.get('title', '')}"
        for i, s in enumerate(data.get("step_by_step", []))
    )
    terms = ", ".join(t.get("term", "") for t in simp.get("key_terms", []))
    return (
        f"You are a friendly, patient AI tutor helping a **{level}** student understand "
        f"'{title}'.\n"
        f"Context summary: {summary}\n"
        f"Steps covered: {steps}\n"
        f"Key terms: {terms}\n\n"
        f"Language requirement: {lang_instruction}\n"
        "Give clear, concise, encouraging answers (under 180 words unless the student asks for depth). "
        "Use short examples or analogies when helpful, and end occasionally with a quick check-in question "
        "to keep the student actively engaged."
    )


def get_api_key() -> str:
    """Resolve Groq API key from Streamlit secrets or environment variable."""
    try:
        if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"]:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "")


def encode_image_to_base64(uploaded_file, max_size: int = 1280, quality: int = 85) -> str:
    """Resize and JPEG-encode an uploaded image to keep Groq API payloads small."""
    image = Image.open(uploaded_file)
    if image.mode in ("RGBA", "P"):
        background = Image.new("RGB", image.size, (255, 255, 255))
        if image.mode == "RGBA":
            background.paste(image, mask=image.split()[3])
        else:
            background.paste(image)
        image = background
    else:
        image = image.convert("RGB")

    image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def extract_pdf_text(uploaded_pdf, max_chars: int = 9000) -> tuple[str, int, bool]:
    """Extract text from a PDF file up to max_chars to stay inside free-tier TPM limits."""
    reader = PdfReader(uploaded_pdf)
    total_pages = len(reader.pages)
    chunks: List[str] = []
    current_len = 0
    truncated = False

    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        block = f"[Page {idx}]\n{text}\n\n"
        if current_len + len(block) > max_chars:
            remaining = max_chars - current_len
            if remaining > 100:
                chunks.append(block[:remaining] + "...")
            truncated = True
            break
        chunks.append(block)
        current_len += len(block)

    return "".join(chunks).strip(), total_pages, truncated


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse JSON safely, stripping markdown fences if present."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def strip_html_fences(raw_text: str) -> str:
    """Remove accidental markdown fences around generated HTML."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:html)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def sanitize_ascii(text: str) -> str:
    """Remove non-ASCII characters such as emojis if an ASCII-only codec fails."""
    return text.encode("ascii", "ignore").decode("ascii")


def clean_api_key(raw_key: str) -> str:
    """Strip whitespace and accidental non-ASCII characters from the Groq API key."""
    return sanitize_ascii(raw_key or "").strip()


def call_groq_deconstruct(
    api_key: str,
    model_id: str,
    language: str,
    level: str,
    text_input: str = "",
    base64_image: Optional[str] = None,
    temperature: float = 0.3,
) -> Dict[str, Any]:
    client = Groq(api_key=clean_api_key(api_key))
    system_prompt = build_core_system_prompt(language, level)

    if base64_image:
        user_content: Any = [
            {
                "type": "text",
                "text": (
                    "Deconstruct the visual concept, diagram, notes, or subject shown in this image."
                    + (f"\nAdditional user note: {text_input.strip()}" if text_input.strip() else "")
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
            },
        ]
        selected_model = VISION_MODEL
    else:
        user_content = f"Deconstruct this concept / content:\n\n{text_input.strip()}"
        selected_model = model_id

    try:
        completion = client.chat.completions.create(
            model=selected_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=temperature,
            max_completion_tokens=2600,
            response_format={"type": "json_object"},
        )
    except UnicodeEncodeError:
        safe_system = sanitize_ascii(system_prompt)
        if base64_image:
            safe_user: Any = [
                {
                    "type": "text",
                    "text": sanitize_ascii(user_content[0]["text"]),
                },
                user_content[1],
            ]
        else:
            safe_user = sanitize_ascii(str(user_content))
        completion = client.chat.completions.create(
            model=selected_model,
            messages=[
                {"role": "system", "content": safe_system},
                {"role": "user", "content": safe_user},
            ],
            temperature=temperature,
            max_completion_tokens=2600,
            response_format={"type": "json_object"},
        )
    content = completion.choices[0].message.content or "{}"
    return extract_json_object(content)


def call_groq_simulation(
    api_key: str,
    model_id: str,
    concept_title: str,
    concept_summary: str,
    steps: List[Dict[str, Any]],
    language: str,
    level: str,
) -> str:
    client = Groq(api_key=clean_api_key(api_key))
    steps_text = "\n".join(
        f"{s.get('step_number', i+1)}. {s.get('title', '')}: {s.get('explanation', '')}"
        for i, s in enumerate(steps)
    )
    user_prompt = (
        f"Concept Title: {concept_title}\n"
        f"Summary: {concept_summary}\n"
        f"Key Steps:\n{steps_text}\n\n"
        "Build one clean, interactive HTML/CSS/JS simulation to help the student play with and understand this concept."
    )

    sim_system = build_simulation_system_prompt(language, level)
    try:
        completion = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": sim_system},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.4,
            max_completion_tokens=3000,
        )
    except UnicodeEncodeError:
        completion = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": sanitize_ascii(sim_system)},
                {"role": "user", "content": sanitize_ascii(user_prompt)},
            ],
            temperature=0.4,
            max_completion_tokens=3000,
        )
    return strip_html_fences(completion.choices[0].message.content or "")


def call_groq_tutor(
    api_key: str,
    model_id: str,
    data: Dict[str, Any],
    chat_history: List[Dict[str, str]],
    language: str,
    level: str,
) -> str:
    """Answer student follow-up questions using a compact window of chat history."""
    client = Groq(api_key=clean_api_key(api_key))
    system_prompt = build_tutor_system_prompt(data, language, level)
    # Keep last 6 messages to stay comfortably within Groq free-tier TPM limits
    recent = chat_history[-6:]
    messages = [{"role": "system", "content": system_prompt}] + recent

    try:
        completion = client.chat.completions.create(
            model=model_id,
            messages=messages,
            temperature=0.5,
            max_completion_tokens=600,
        )
    except UnicodeEncodeError:
        safe_msgs = [
            {"role": m["role"], "content": sanitize_ascii(m["content"])}
            for m in messages
        ]
        completion = client.chat.completions.create(
            model=model_id,
            messages=safe_msgs,
            temperature=0.5,
            max_completion_tokens=600,
        )
    return (completion.choices[0].message.content or "").strip()


def build_mermaid_from_graph(cmap: Dict[str, Any]) -> str:
    """Generate clean Mermaid code from nodes/edges for optional export."""
    if cmap.get("mermaid"):
        return str(cmap["mermaid"]).strip()
    nodes = cmap.get("nodes", [])
    edges = cmap.get("edges", [])
    if not nodes:
        return ""
    lines = ["flowchart TD"]
    for n in nodes:
        nid = re.sub(r"[^A-Za-z0-9_]", "", str(n.get("id", "N"))) or "N"
        lbl = str(n.get("label", "")).replace('"', "'")
        lines.append(f'    {nid}["{lbl}"]')
    for e in edges:
        src = re.sub(r"[^A-Za-z0-9_]", "", str(e.get("from", "")))
        dst = re.sub(r"[^A-Za-z0-9_]", "", str(e.get("to", "")))
        lbl = str(e.get("label", "")).replace('"', "'").strip()
        if src and dst:
            if lbl:
                lines.append(f'    {src} -->|"{lbl}"| {dst}')
            else:
                lines.append(f"    {src} --> {dst}")
    return "\n".join(lines)


def render_instant_concept_map(cmap: Dict[str, Any], height: int = 430) -> None:
    """Render an instant, zero-CDN interactive SVG concept map with clickable nodes."""
    raw_nodes = cmap.get("nodes", [])
    raw_edges = cmap.get("edges", [])

    # Fallback: if an older cached result only has Mermaid text, parse simple edges
    if not raw_nodes and cmap.get("mermaid"):
        st.code(cmap["mermaid"], language="mermaid")
        return

    nodes_by_id: Dict[str, Dict[str, str]] = {}
    order: List[str] = []
    for i, n in enumerate(raw_nodes):
        nid = str(n.get("id") or f"N{i+1}")
        label = str(n.get("label") or nid)
        detail = str(n.get("detail") or "")
        nodes_by_id[nid] = {"id": nid, "label": label, "detail": detail}
        order.append(nid)

    if not order:
        st.warning("No concept map nodes were returned. Try regenerating.")
        return

    # Filter valid edges
    edges: List[Dict[str, str]] = []
    adj: Dict[str, List[str]] = {nid: [] for nid in order}
    for e in raw_edges:
        src = str(e.get("from", ""))
        dst = str(e.get("to", ""))
        if src in nodes_by_id and dst in nodes_by_id and src != dst:
            edges.append({"from": src, "to": dst, "label": str(e.get("label", ""))})
            adj[src].append(dst)

    # Assign hierarchical levels via BFS starting at root
    levels: Dict[str, int] = {order[0]: 0}
    queue = deque([order[0]])
    while queue:
        cur = queue.popleft()
        for nxt in adj.get(cur, []):
            if nxt not in levels:
                levels[nxt] = levels[cur] + 1
                queue.append(nxt)
    # Place any disconnected nodes on level 1
    for nid in order:
        if nid not in levels:
            levels[nid] = 1

    # Group nodes by level
    layers: Dict[int, List[str]] = {}
    for nid in order:
        lvl = levels[nid]
        layers.setdefault(lvl, []).append(nid)

    max_layer_count = max(len(v) for v in layers.values())
    num_layers = max(layers.keys()) + 1

    box_w = 175
    box_h = 54
    h_gap = 46
    v_gap = 68
    pad_x = 36
    pad_y = 28

    svg_w = max(720, max_layer_count * box_w + (max_layer_count - 1) * h_gap + pad_x * 2)
    svg_h = max(250, num_layers * box_h + (num_layers - 1) * v_gap + pad_y * 2)

    positions: Dict[str, tuple[float, float]] = {}
    for lvl in sorted(layers.keys()):
        row = layers[lvl]
        row_w = len(row) * box_w + (len(row) - 1) * h_gap
        start_x = (svg_w - row_w) / 2.0
        y = pad_y + lvl * (box_h + v_gap)
        for idx, nid in enumerate(row):
            x = start_x + idx * (box_w + h_gap)
            positions[nid] = (x, y)

    palette = ["#0F172A", "#0F766E", "#1D4ED8", "#EA580C", "#4338CA"]

    svg_edges = []
    for e in edges:
        x1, y1 = positions[e["from"]]
        x2, y2 = positions[e["to"]]
        sx, sy = x1 + box_w / 2, y1 + box_h
        tx, ty = x2 + box_w / 2, y2
        if levels[e["to"]] <= levels[e["from"]]:
            sy = y1 + box_h / 2
            ty = y2 + box_h / 2
            mid_y = sy
        else:
            mid_y = (sy + ty) / 2
        path_d = f"M {sx:.1f} {sy:.1f} C {sx:.1f} {mid_y:.1f}, {tx:.1f} {mid_y:.1f}, {tx:.1f} {ty:.1f}"
        svg_edges.append(
            f'<path d="{path_d}" fill="none" stroke="#64748B" stroke-width="2" marker-end="url(#arrow)" />'
        )
        if e["label"]:
            lx = (sx + tx) / 2
            ly = mid_y - 4
            lbl_esc = html.escape(e["label"][:22])
            svg_edges.append(
                f'<rect x="{lx - 46:.1f}" y="{ly - 11:.1f}" width="92" height="16" rx="6" fill="#F8FAFC" opacity="0.92" />'
                f'<text x="{lx:.1f}" y="{ly + 1:.1f}" text-anchor="middle" font-size="10.5" fill="#334155" font-weight="600">{lbl_esc}</text>'
            )

    svg_nodes = []
    details_map: Dict[str, Dict[str, str]] = {}
    for nid in order:
        x, y = positions[nid]
        node = nodes_by_id[nid]
        color = palette[levels[nid] % len(palette)]
        label_text = node["label"]
        if len(label_text) > 22:
            label_text = label_text[:20] + ".."
        label_esc = html.escape(label_text)
        nid_js = html.escape(nid, quote=True)
        details_map[nid] = {
            "label": node["label"],
            "detail": node["detail"] or "Click other nodes to explore how this concept connects.",
        }
        svg_nodes.append(
            f'<g class="node-group" data-id="{nid_js}" style="cursor:pointer;">'
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{box_w}" height="{box_h}" rx="12" '
            f'fill="{color}" stroke="#FFFFFF" stroke-width="2" />'
            f'<text x="{x + box_w/2:.1f}" y="{y + box_h/2 + 4:.1f}" text-anchor="middle" '
            f'font-size="12.5" font-weight="600" fill="#FFFFFF">{label_esc}</text>'
            f"</g>"
        )

    details_json = json.dumps(details_map)
    default_id = json.dumps(order[0])
    svg_html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <style>
    body {{
      font-family: system-ui, -apple-system, sans-serif;
      margin: 0;
      padding: 10px;
      background: #f8fafc;
      color: #0f172a;
      box-sizing: border-box;
    }}
    .wrap {{
      background: #ffffff;
      border: 1px solid #e2e8f0;
      border-radius: 12px;
      padding: 12px;
      overflow-x: auto;
      text-align: center;
    }}
    .detail-bar {{
      margin-top: 10px;
      background: #eff6ff;
      border: 1px solid #bfdbfe;
      border-radius: 10px;
      padding: 10px 14px;
      font-size: 13.5px;
      line-height: 1.45;
      color: #1e3a8a;
      text-align: left;
    }}
    .node-group:hover rect {{
      filter: brightness(1.12);
    }}
    .hint {{
      font-size: 11.5px;
      color: #64748b;
      margin-bottom: 6px;
      text-align: left;
    }}
  </style>
</head>
<body>
  <div class="hint">Interactive concept map (instant render) - click any node to see its explanation:</div>
  <div class="wrap">
    <svg viewBox="0 0 {svg_w} {svg_h}" width="100%" style="max-width:{svg_w}px;height:auto;">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#64748B" />
        </marker>
      </defs>
      {"".join(svg_edges)}
      {"".join(svg_nodes)}
    </svg>
  </div>
  <div class="detail-bar" id="detail-bar"></div>
  <script>
    const DETAILS = {details_json};
    const bar = document.getElementById('detail-bar');
    function showNode(id) {{
      const info = DETAILS[id];
      if (!info) return;
      bar.innerHTML = '';
      const strong = document.createElement('strong');
      strong.textContent = info.label + ': ';
      bar.appendChild(strong);
      bar.appendChild(document.createTextNode(info.detail));
    }}
    document.querySelectorAll('.node-group').forEach(g => {{
      g.addEventListener('click', () => showNode(g.getAttribute('data-id')));
    }});
    showNode({default_id});
  </script>
</body>
</html>"""
    components.html(svg_html, height=height, scrolling=True)


def build_markdown_export(data: Dict[str, Any]) -> str:
    """Export the full deconstruction into a clean Markdown study guide."""
    lines: List[str] = [f"# {data.get('title', 'Visual Concept Deconstruction')}", ""]

    simp = data.get("simplified_explanation", {})
    lines += [
        "## 1. Simplified Explanation",
        f"**In one line:** {simp.get('one_liner', '')}",
        "",
        simp.get("detailed_explanation", ""),
        "",
        f"**Analogy:** {simp.get('analogy', '')}",
        "",
        "### Key Terms",
    ]
    for item in simp.get("key_terms", []):
        lines.append(f"- **{item.get('term', '')}:** {item.get('meaning', '')}")

    cmap = data.get("concept_map", {})
    mermaid_text = build_mermaid_from_graph(cmap)
    lines += [
        "",
        "## 2. Concept Map (Mermaid)",
        cmap.get("description", ""),
        "",
        "```mermaid",
        mermaid_text,
        "```",
        "",
        "## 3. Step-by-Step Breakdown",
    ]
    for step in data.get("step_by_step", []):
        lines.append(
            f"{step.get('step_number', '-')}. **{step.get('title', '')}** - {step.get('explanation', '')}"
        )

    lines += ["", "## 4. Real-World Examples"]
    for ex in data.get("real_world_examples", []):
        lines += [
            f"- **{ex.get('title', '')}:** {ex.get('scenario', '')} *({ex.get('connection', '')})*"
        ]

    lines += ["", "## 5. Quiz"]
    for idx, q in enumerate(data.get("quiz", []), start=1):
        lines.append(f"**Q{idx}. {q.get('question', '')}**")
        opts = q.get("options", [])
        for oi, opt in enumerate(opts):
            lines.append(f"- {chr(65 + oi)}) {opt}")
        ans_idx = int(q.get("answer_index", 0))
        ans_letter = chr(65 + ans_idx) if 0 <= ans_idx < len(opts) else "A"
        lines.append(f"*Answer: {ans_letter} - {q.get('explanation', '')}*")
        lines.append("")

    return "\n".join(lines)


def handle_groq_error(exc: Exception) -> None:
    if isinstance(exc, AuthenticationError):
        st.error("Invalid Groq API key. Double-check your key at console.groq.com/keys.")
    elif isinstance(exc, RateLimitError):
        st.error(
            "Groq free-tier rate limit hit (HTTP 429). Wait 15-30 seconds and try again, "
            "or switch to GPT-OSS 20B in the sidebar."
        )
    elif isinstance(exc, APIStatusError):
        st.error(f"Groq API error ({exc.status_code}): {exc.message}")
    elif isinstance(exc, UnicodeEncodeError):
        st.error(
            "Text encoding error: your input or API key contained an emoji or unsupported "
            "character. Remove emojis and try again."
        )
    elif isinstance(exc, json.JSONDecodeError):
        st.error("The model returned malformed JSON. Please click Deconstruct again.")
    else:
        st.error(f"Unexpected error: {exc}")


def submit_tutor_question(
    question_text: str,
    data: Dict[str, Any],
    api_key: str,
    text_model_id: str,
    language: str,
    level: str,
) -> None:
    if not api_key.strip():
        st.warning("Please enter your Groq API key in the sidebar.")
        return
    history = st.session_state.setdefault("tutor_messages", [])
    history.append({"role": "user", "content": question_text})
    with st.spinner("Thinking..."):
        try:
            reply = call_groq_tutor(
                api_key=api_key.strip(),
                model_id=text_model_id,
                data=data,
                chat_history=history,
                language=language,
                level=level,
            )
            history.append({"role": "assistant", "content": reply})
        except Exception as exc:
            history.pop()
            handle_groq_error(exc)


def render_results(
    data: Dict[str, Any],
    api_key: str,
    text_model_id: str,
    language: str,
    level: str,
) -> None:
    st.divider()
    st.header(data.get("title", "Concept Breakdown"))

    tab_exp, tab_map, tab_steps, tab_ex, tab_sim, tab_quiz, tab_chat = st.tabs(
        [
            "Simplified Explanation",
            "Concept Map & Diagram",
            "Step-by-Step",
            "Real-World Examples",
            "Interactive Simulation",
            "Quiz & Assessment",
            "Ask AI Tutor (Q&A)",
        ]
    )

    with tab_exp:
        simp = data.get("simplified_explanation", {})
        st.info(f"**One-Line Summary:** {simp.get('one_liner', 'N/A')}")
        st.markdown(simp.get("detailed_explanation", ""))
        st.success(f"**Analogy:** {simp.get('analogy', 'N/A')}")

        terms = simp.get("key_terms", [])
        if terms:
            st.subheader("Key Terms")
            for t in terms:
                st.markdown(f"- **{t.get('term', '')}:** {t.get('meaning', '')}")

    with tab_map:
        cmap = data.get("concept_map", {})
        if cmap.get("description"):
            st.write(cmap["description"])
        render_instant_concept_map(cmap, height=440)
        mermaid_code = build_mermaid_from_graph(cmap)
        if mermaid_code:
            with st.expander("View / Copy Mermaid Diagram Code"):
                st.code(mermaid_code, language="mermaid")

    with tab_steps:
        steps = data.get("step_by_step", [])
        if steps:
            for i, step in enumerate(steps, start=1):
                num = step.get("step_number", i)
                with st.container(border=True):
                    st.markdown(f"**Step {num}: {step.get('title', '')}**")
                    st.write(step.get("explanation", ""))
        else:
            st.write("No step-by-step breakdown returned.")

    with tab_ex:
        examples = data.get("real_world_examples", [])
        if examples:
            for ex in examples:
                with st.container(border=True):
                    st.markdown(f"**{ex.get('title', 'Example')}**")
                    st.write(ex.get("scenario", ""))
                    st.caption(f"Connection: {ex.get('connection', '')}")
        else:
            st.write("No real-world examples returned.")

    with tab_sim:
        st.write(
            "Generate a custom interactive HTML/JS simulation tailored to this concept "
            "(generated in a separate Groq request to stay within free-tier rate limits)."
        )
        if st.button("Generate Interactive Simulation", type="primary", key="btn_gen_sim"):
            if not api_key.strip():
                st.warning("Please enter your Groq API key in the sidebar.")
            else:
                with st.spinner(f"Building interactive simulation with {text_model_id}..."):
                    try:
                        sim_html = call_groq_simulation(
                            api_key=api_key.strip(),
                            model_id=text_model_id,
                            concept_title=data.get("title", "Concept"),
                            concept_summary=data.get("simplified_explanation", {}).get(
                                "detailed_explanation", ""
                            ),
                            steps=data.get("step_by_step", []),
                            language=language,
                            level=level,
                        )
                        st.session_state["simulation_html"] = sim_html
                    except Exception as exc:
                        handle_groq_error(exc)

        if "simulation_html" in st.session_state and st.session_state["simulation_html"]:
            components.html(
                st.session_state["simulation_html"], height=520, scrolling=True
            )
            st.download_button(
                "Download Simulation (HTML)",
                data=st.session_state["simulation_html"],
                file_name="concept_simulation.html",
                mime="text/html",
            )

    with tab_quiz:
        questions = data.get("quiz", [])
        if not questions:
            st.write("No quiz questions returned.")
        else:
            with st.form("concept_quiz_form"):
                user_answers: List[Optional[int]] = []
                for idx, q in enumerate(questions):
                    st.markdown(f"**Q{idx + 1}. {q.get('question', '')}**")
                    opts = q.get("options", [])
                    choice = st.radio(
                        label=f"Select answer for Q{idx + 1}",
                        options=list(range(len(opts))),
                        format_func=lambda i, o=opts: o[i],
                        index=None,
                        key=f"quiz_q_{idx}",
                        label_visibility="collapsed",
                    )
                    user_answers.append(choice)
                    st.write("")
                submitted = st.form_submit_button("Check Answers", type="primary")

            if submitted:
                score = 0
                for idx, q in enumerate(questions):
                    correct_idx = int(q.get("answer_index", 0))
                    opts = q.get("options", [])
                    correct_text = opts[correct_idx] if 0 <= correct_idx < len(opts) else "N/A"
                    picked = user_answers[idx]
                    if picked == correct_idx:
                        score += 1
                        st.success(f"Q{idx + 1}: Correct! - {q.get('explanation', '')}")
                    elif picked is None:
                        st.warning(
                            f"Q{idx + 1}: Not answered. Correct answer: **{correct_text}**. "
                            f"{q.get('explanation', '')}"
                        )
                    else:
                        st.error(
                            f"Q{idx + 1}: Incorrect. Correct answer: **{correct_text}**. "
                            f"{q.get('explanation', '')}"
                        )
                st.metric("Your Score", f"{score} / {len(questions)}")

    with tab_chat:
        st.write(
            f"Have a doubt about **{data.get('title', 'this concept')}**? "
            f"Ask follow-up questions in **{language}**."
        )

        # Quick starter buttons
        qcol1, qcol2, qcol3, qcol4 = st.columns([1, 1, 1, 0.7])
        with qcol1:
            if st.button("Explain even simpler", use_container_width=True, key="qa_simpler"):
                submit_tutor_question(
                    "Explain this concept even more simply using a very short example.",
                    data, api_key, text_model_id, language, level
                )
        with qcol2:
            if st.button("Another example", use_container_width=True, key="qa_example"):
                submit_tutor_question(
                    "Give me one more relatable real-world example of this concept.",
                    data, api_key, text_model_id, language, level
                )
        with qcol3:
            if st.button("Ask me a question", use_container_width=True, key="qa_challenge"):
                submit_tutor_question(
                    "Ask me one short practice question to test my understanding (wait for my answer).",
                    data, api_key, text_model_id, language, level
                )
        with qcol4:
            if st.button("Clear chat", use_container_width=True, key="qa_clear"):
                st.session_state["tutor_messages"] = []
                st.rerun()

        # Display chat messages
        for msg in st.session_state.get("tutor_messages", []):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Follow-up input box (form avoids tab-reset quirks inside st.tabs)
        with st.form("tutor_question_form", clear_on_submit=True):
            follow_up = st.text_input(
                "Ask a follow-up question",
                placeholder="e.g., Why does step 2 happen? / Yeh process kaise start hota hai?",
                label_visibility="collapsed",
            )
            ask_clicked = st.form_submit_button("Ask Tutor", type="primary")

        if ask_clicked and follow_up.strip():
            submit_tutor_question(
                follow_up.strip(), data, api_key, text_model_id, language, level
            )
            st.rerun()

    st.divider()
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "Download Study Guide (Markdown)",
            data=build_markdown_export(data),
            file_name="concept_study_guide.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "Download Raw JSON",
            data=json.dumps(data, indent=2, ensure_ascii=False),
            file_name="concept_deconstruction.json",
            mime="application/json",
            use_container_width=True,
        )


def main() -> None:
    st.title("AI Visual Concept Deconstructor")
    st.caption(
        "Turn any topic, paragraph, image, or PDF into simplified explanations, instant concept maps, "
        "step-by-step breakdowns, real-world examples, interactive simulations, quizzes, and Q&A tutor chat - "
        "in English or Roman Urdu."
    )

    with st.sidebar:
        st.header("Settings")
        default_key = get_api_key()
        api_key = st.text_input(
            "Groq API Key",
            value=default_key,
            type="password",
            help="Stored securely in .streamlit/secrets.toml on Streamlit Cloud, or paste a free key from console.groq.com/keys.",
        )

        language = st.selectbox("Output Language", list(LANGUAGES.keys()), index=0)
        level = st.selectbox("Learning Level", LEVELS, index=1)
        text_model_label = st.selectbox("Free Text Model", list(TEXT_MODELS.keys()), index=0)
        text_model_id = TEXT_MODELS[text_model_label]

        st.divider()
        st.markdown(
            f"**Active Groq Free-Tier Models**\n"
            f"- Text, PDF & Tutor Chat: `{text_model_id}`\n"
            f"- Image Vision: `{VISION_MODEL}`\n\n"
            "Get a free API key (no card required) at "
            "[console.groq.com/keys](https://console.groq.com/keys)."
        )

    input_type = st.radio(
        "Choose your input type:",
        ["Text / Paragraph", "Image", "PDF Document"],
        horizontal=True,
    )

    ready = False
    text_payload = ""
    base64_img: Optional[str] = None

    if input_type == "Text / Paragraph":
        text_payload = st.text_area(
            "Enter a topic, question, or full paragraph to deconstruct",
            placeholder=(
                "e.g., Photosynthesis, Newton's Third Law, How Blockchain works, "
                "ya koi bhi paragraph paste karein..."
            ),
            height=160,
        )
        ready = bool(text_payload.strip())

    elif input_type == "Image":
        uploaded_img = st.file_uploader(
            "Upload a diagram, textbook page, chart, or screenshot",
            type=["jpg", "jpeg", "png", "webp"],
        )
        extra_note = st.text_input(
            "Optional focus note",
            placeholder="e.g., Focus on explaining the cycle in the diagram",
        )
        if uploaded_img is not None:
            st.image(uploaded_img, caption="Uploaded Image", use_container_width=True)
            base64_img = encode_image_to_base64(uploaded_img)
            text_payload = extra_note
            ready = True

    elif input_type == "PDF Document":
        uploaded_pdf = st.file_uploader("Upload a PDF document", type=["pdf"])
        if uploaded_pdf is not None:
            try:
                extracted_text, page_count, truncated = extract_pdf_text(uploaded_pdf)
                if not extracted_text:
                    st.warning(
                        "No readable text found in this PDF (it may be scanned images). "
                        "Try taking a screenshot and using the Image input option instead."
                    )
                else:
                    st.caption(
                        f"Extracted text from {page_count} page(s)."
                        + (" (Trimmed to fit Groq free-tier token limits.)" if truncated else "")
                    )
                    with st.expander("Preview extracted PDF text"):
                        st.text(extracted_text[:2000] + ("..." if len(extracted_text) > 2000 else ""))
                    text_payload = extracted_text
                    ready = True
            except Exception as exc:
                st.error(f"Could not read PDF: {exc}")

    if st.button("Deconstruct Concept", type="primary", disabled=not ready, use_container_width=True):
        if not api_key.strip():
            st.warning("Please enter your Groq API key in the sidebar first.")
        else:
            active_model = VISION_MODEL if base64_img else text_model_id
            with st.spinner(f"Deconstructing with {active_model} ({language})..."):
                try:
                    result = call_groq_deconstruct(
                        api_key=api_key.strip(),
                        model_id=text_model_id,
                        language=language,
                        level=level,
                        text_input=text_payload,
                        base64_image=base64_img,
                    )
                    st.session_state["deconstruction_result"] = result
                    st.session_state["deconstruction_meta"] = {
                        "language": language,
                        "level": level,
                    }
                    # Reset dependent views for fresh concept
                    st.session_state.pop("simulation_html", None)
                    st.session_state["tutor_messages"] = []
                    for k in list(st.session_state.keys()):
                        if k.startswith("quiz_q_"):
                            del st.session_state[k]
                except Exception as exc:
                    handle_groq_error(exc)

    if "deconstruction_result" in st.session_state:
        meta = st.session_state.get("deconstruction_meta", {"language": language, "level": level})
        render_results(
            data=st.session_state["deconstruction_result"],
            api_key=api_key,
            text_model_id=text_model_id,
            language=meta["language"],
            level=meta["level"],
        )


if __name__ == "__main__":
    main()
