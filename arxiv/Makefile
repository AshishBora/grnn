# Simple Makefile for compiling LaTeX sources.

FILES=grnn_jmlr

all:  clean latex bibtex tex

bibtex: $(FILES).tex
	bibtex $(FILES)

latex:  $(FILES).tex
	pdflatex $(FILES)

tex:    $(FILES).tex
	pdflatex $(FILES)
	pdflatex $(FILES)

clean:
	rm -f *.acn *.acr *.alg *.aux *.bbl *.blg *.glg *.glo *.gls *.ist *.lof *.log *.lot *.out *.toc