"""Generate an offline, blind transcription form beside the prepared WAV files."""

import hashlib
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
directory = ROOT / "runs/comparison"
rows = json.loads((directory / "manifest.json").read_text())
fields = []
for index, row in enumerate(rows, start=1):
    filename = html.escape(row["file"], quote=True)
    digest = html.escape(row["sha256"], quote=True)
    fields.append(f'<section><h2>Clip {index}</h2><audio controls preload="none" src="{filename}"></audio>'
                  f'<textarea aria-label="Transcript for clip {index}" data-sha="{digest}"></textarea></section>')
key = hashlib.sha256("".join(row["sha256"] for row in rows).encode()).hexdigest()
page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Hinglish transcript review</title><style>
body{font:17px system-ui;max-width:46rem;margin:2rem auto;padding:1rem;color:#152431}
section{border-top:1px solid #ced8dc;padding:1rem 0}h2{font-size:1rem}audio,textarea{display:block;width:100%}
textarea{min-height:3.4rem;font:inherit;margin:0.5rem 0}button{padding:.6rem;cursor:pointer}
</style><h1>Hinglish transcript review</h1><p>Listen to each clip. Write what you hear in Devanagari for Hindi and Latin script for English.
Leave uncertain recordings blank. Download your work before closing this page.</p>
<button id="save">Download transcripts</button><p id="status"></p>''' + "".join(fields) + '''
<script>
const fields = [...document.querySelectorAll("textarea")];
const storageKey = "hinglish-review-KEY";
function current() {
  return Object.fromEntries(fields.filter(f => f.value.trim()).map(f => [f.dataset.sha, f.value.trim()]));
}
function status() {
  document.getElementById("status").textContent = Object.keys(current()).length + " of " + fields.length + " transcribed";
}
try {
  const prior = JSON.parse(localStorage.getItem(storageKey) || "{}");
  fields.forEach(f => f.value = prior[f.dataset.sha] || "");
} catch {}
document.addEventListener("input", () => {status(); try {localStorage.setItem(storageKey, JSON.stringify(current()))} catch {}});
document.getElementById("save").onclick = () => {
  const url = URL.createObjectURL(new Blob([JSON.stringify(current(), null, 2)], {type:"application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "reviewed-transcripts.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
status();
</script></html>'''.replace("KEY", key)
(directory / "review.html").write_text(page)
