#!/usr/bin/env python3
"""Build crossword_phone.html: one self-contained page for a phone or any browser.

It combines phone_template.html (photo, corner marking, checking) with the editor
from crossword_template.html, so the photo never leaves the device and the editor
runs in the same page. Run after editing either template:

    python build_phone.py
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PHONE_TEMPLATE = os.path.join(HERE, "phone_template.html")
EDITOR_TEMPLATE = os.path.join(HERE, "crossword_template.html")
OUTPUT = os.path.join(HERE, "crossword_phone.html")


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def main():
    phone = read(PHONE_TEMPLATE)
    editor = read(EDITOR_TEMPLATE)

    style = re.search(r"<style>(.*?)</style>", editor, re.S)
    body = re.search(r"<body>(.*)</body>", editor, re.S)
    if not style or not body:
        sys.exit("crossword_template.html has no <style> or <body> to copy")

    if "/*EDITOR_CSS*/" not in phone or "<!--EDITOR_BODY-->" not in phone:
        sys.exit("phone_template.html is missing its EDITOR_CSS or EDITOR_BODY marker")

    page = (phone
            .replace("/*EDITOR_CSS*/", style.group(1).strip())
            .replace("<!--EDITOR_BODY-->", body.group(1).strip()))

    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
