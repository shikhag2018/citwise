import json
from pathlib import Path

folder = Path("data/processed/eu_banking/without_images")
for file in folder.glob("*AI-ACT*.jsonl"):
    for row in file.open(encoding="utf-8"):
        page = json.loads(row)
        text = page["page_content"]
        position = text.find("decisions that can influence")
        if position != -1:
            print(page["page_number"], repr(text[position : position + 60]))