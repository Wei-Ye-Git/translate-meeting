import re
import sys
import json
from datetime import datetime
from pathlib import Path

session = Path(sys.argv[1])
source = session / "meeting_transcript_20261021_150056_368230.txt"
duration = 1549.5
pattern = re.compile(r"^\[(\d{2}:\d{2}\.\d{3})-(\d{2}:\d{2}\.\d{3})\]\s+(?:(.*?)\s+)?\[EN\]\s+(.*)$")

def to_seconds(value):
    m, s = value.split(":")
    return int(m) * 60 + float(s)

def timecode(value):
    ms = round(value * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"

lines = source.read_text(encoding="utf-8-sig").splitlines()
cues, current = [], None
for line in lines:
    match = pattern.match(line)
    if match:
        if current and current["zh"]:
            cues.append(current)
        start, end, tags, en = match.groups()
        current = {"start": to_seconds(start), "end": to_seconds(end), "tags": tags or "", "en": en.strip(), "zh": ""}
    elif current and line.startswith("[ZH]"):
        current["zh"] = line[4:].strip()
if current and current["zh"]:
    cues.append(current)
cues.sort(key=lambda c: (c["start"], c["end"]))
for cue in cues:
    if not (0 <= cue["start"] < cue["end"] <= duration):
        raise ValueError(f"Invalid candidate cue: {cue}")

messages = json.loads(
    (Path(__file__).parent / "locales" / "meeting-candidate-zh-CN.json").read_text(
        encoding="utf-8"
    )
)
stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
out = session / f"output_{stamp}"
out.mkdir()
stem = "meeting_20261021_150056_368230"
en_srt, bi_srt, table = [], [], []
for n, cue in enumerate(cues, 1):
    tc = f"{timecode(cue['start'])} --> {timecode(cue['end'])}"
    en_srt.append(f"{n}\n{tc}\n{cue['en']}")
    bi_srt.append(f"{n}\n{tc}\n{cue['en']}\n{cue['zh']}")
    table.append(f"| {n} | {tc} | {messages['cue_unconfirmed']} | {cue['en'].replace('|', '\\|')} | {cue['zh'].replace('|', '\\|')} | {messages['cue_boundary_note']} | {cue['tags'] or messages['cue_needs_review']} |")

def save(name, value):
    (out / f"{stem}{name}").write_text(value.rstrip() + "\n", encoding="utf-8")

save(".en.srt", "\n\n".join(en_srt))
save("_en+zh.srt", "\n\n".join(bi_srt))
save("_split.md", messages["split_header"] + "\n\n" + "\n".join(table))

report_template = (
    Path(__file__).parent
    / "report_templates"
    / "meeting-candidate-zh-CN.md"
).read_text(encoding="utf-8")
report = report_template.replace("{english_content}", """The meeting opened with a short wait for more participants. The facilitator welcomed everyone to the third workshop and said the group would first review the second workshop, focusing on what plan mode had changed and what participants had experienced. The workshop series was organized around planning, prompting, and guardrails. Before code is written, the team should explore the ticket, clarify the expected outcome, create a written plan, read it, and iterate on it. Keeping the work in manageable slices was presented as useful both for controlling token use and for making the intended result clear.

The facilitator said the team had held several one-to-one conversations, including with some level-two participants, and thanked attendees for sharing their experiences. Participants were asked to complete a feedback form with free-text answers so the trainers could better understand what they wanted, what they needed, and where they encountered pain points. The group then reviewed responses and asked how well planning before coding fit participants’ day-to-day work.

One participant described planning as a way to discover behavior changes and details that were not explicit in the ticket. The plan helped expose edge cases and compatibility checks involving old user data. A step-by-step guide was described as a useful outcome: it can make the AI’s proposed work easier to understand and can give both AI and human reviewers clearer context in a pull request. The discussion also connected plans with verification: a plan can include unit tests, a use case, or an integration test, and can help the work reach a testable state.

The facilitator encouraged participants not to fall behind on the lecture series and invited anyone who needed help to arrange a one-to-one session. Participants noted that splitting a large ticket into smaller steps can make it more manageable and easier to follow when reviewing one’s own changes. The meeting also acknowledged a tradeoff: planning and discussing a task with AI can feel like extra work when a small prompt might seem sufficient. Plan mode, and a “Grill Me” add-on mentioned in the source transcript, were discussed as ways to iteratively clarify requirements and discover issues, including unexpected legacy-code problems.

The discussion cautioned that a one-line change is not necessarily a simple change: even a tiny code edit can have a substantial impact. A suggested practice was to ask AI to assess the risk and impact of a specific line change, with or without a full plan, to help avoid rework. The available transcript ends with thanks for the review and a request to join another meeting shortly, with a brief break in between.""").replace("{table_rows}", "\n".join(table)).replace("{cue_count}", str(len(cues))).replace("{coverage_rows}", "\n".join(f"| {n} | {timecode(c['start'])}–{timecode(c['end'])} | {messages['coverage_existing_transcript']} | {messages['cue_unconfirmed']} | {n} | {n} | {n} | {n} |" for n, c in enumerate(cues, 1)))
save("_report.md", report)
save("_en_transcript.md", messages["english_transcript_header"] + "\n\n" + report_template.split("{english_content}\n\n## 2.", 1)[0].split("## 1.", 1)[1].split("\n\n", 1)[1] + "\n\n" + """The meeting opened with a short wait for more participants. The facilitator welcomed everyone to the third workshop and said the group would first review the second workshop, focusing on what plan mode had changed and what participants had experienced. The workshop series was organized around planning, prompting, and guardrails. Before code is written, the team should explore the ticket, clarify the expected outcome, create a written plan, read it, and iterate on it. Keeping the work in manageable slices was presented as useful both for controlling token use and for making the intended result clear.

The facilitator said the team had held several one-to-one conversations, including with some level-two participants, and thanked attendees for sharing their experiences. Participants were asked to complete a feedback form with free-text answers so the trainers could better understand what they wanted, what they needed, and where they encountered pain points. The group then reviewed responses and asked how well planning before coding fit participants’ day-to-day work.

One participant described planning as a way to discover behavior changes and details that were not explicit in the ticket. The plan helped expose edge cases and compatibility checks involving old user data. A step-by-step guide was described as a useful outcome: it can make the AI’s proposed work easier to understand and can give both AI and human reviewers clearer context in a pull request. The discussion also connected plans with verification: a plan can include unit tests, a use case, or an integration test, and can help the work reach a testable state.

The facilitator encouraged participants not to fall behind on the lecture series and invited anyone who needed help to arrange a one-to-one session. Participants noted that splitting a large ticket into smaller steps can make it more manageable and easier to follow when reviewing one’s own changes. The meeting also acknowledged a tradeoff: planning and discussing a task with AI can feel like extra work when a small prompt might seem sufficient. Plan mode, and a “Grill Me” add-on mentioned in the source transcript, were discussed as ways to iteratively clarify requirements and discover issues, including unexpected legacy-code problems.

The discussion cautioned that a one-line change is not necessarily a simple change: even a tiny code edit can have a substantial impact. A suggested practice was to ask AI to assess the risk and impact of a specific line change, with or without a full plan, to help avoid rework. The available transcript ends with thanks for the review and a request to join another meeting shortly, with a brief break in between.""")
save("_review.md", messages["review_report"])
save("_segmentation_review.md", messages["segmentation_review"])

ledger = [f"| {n} | {timecode(c['start'])}–{timecode(c['end'])} | {messages['coverage_existing_transcript']} | {messages['cue_unconfirmed']} | {n} | {n} | {n} | {n} |" for n, c in enumerate(cues, 1)]
save("_coverage_ledger.md", messages["coverage_header"].replace("{rows}", "\n".join(ledger)))
save("_text_alignment_report.md", messages["alignment_report"].format(cue_count=len(cues)))
print(f"{out}\nCue count: {len(cues)}")
