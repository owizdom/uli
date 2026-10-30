#!/bin/sh
# Builds uli.pdf from uli.tex and refs.bib with pdflatex and bibtex.
set -e
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error uli.tex >/dev/null
bibtex uli >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error uli.tex >/dev/null
pdflatex -interaction=nonstopmode -halt-on-error uli.tex >/dev/null
rm -f uli.aux uli.log uli.out uli.bbl uli.blg
echo "built uli.pdf"
