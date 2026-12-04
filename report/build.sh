#!/bin/sh
# Prints report.html to report.pdf with headless Chrome (US Letter, no header or footer). Makes no API calls.
cd "$(dirname "$0")" && google-chrome --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf=report.pdf "file://$PWD/report.html" 2>/dev/null && echo "wrote report/report.pdf"
