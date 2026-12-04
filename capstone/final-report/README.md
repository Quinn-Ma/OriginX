# ELEC 594 final report

**From Vision to Action: Four Interactive Skills on a Physical SO-101 Arm**  
Qinzhen Ma · Rice University · Fall 2026

This directory contains the compiled report and its complete LaTeX source. The references are defined in `main.tex`. `figures.tex` contains the vector control diagrams. `robot-photo.jpeg` is the original setup photograph from slide 3 of the final presentation. `robot-results.png` assembles the four original demonstration frames from slide 7 in reading order. The timing figure is defined in `main.tex`.

## Build

Run the following from this directory with TeX Live and `latexmk` installed. The supplied `IEEEtran.cls` is the unmodified IEEE conference class. The build uses `graphicx`, `booktabs`, TikZ, `cite`, and `hyperref`.

```sh
latexmk -pdf -halt-on-error main.tex
```

The build generates `main.pdf`. The PDF prepared for Canvas and the project repository is `ELEC594_Final_Report_Qinzhen_Ma.pdf`.
