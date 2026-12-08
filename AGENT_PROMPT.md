# Task for the coding agent

Build the project described in README.md, following its folder structure.

## Starting material (in reference/)
- `kolam_engine.py`, `studio.html`: square-grid generator with simple style learning. Reuse what fits.
- `main.py` and other old files: earlier analyser. Its frontend and backend routes do not match.
- Treat all of it as untested in a browser.

## Work in this order, stopping after each step to show me the result
1. Set up folders, virtual environment and requirements. Move the square-grid generator into backend/ and frontend/ and run it.
2. Inspect the CSV in data/raw/. Do not assume the column layout: print a sample and plot 5 paths as images. Wait for my confirmation.
3. Add the diamond grid to engine.py. Test that every dot is enclosed and the stroke count is correct.
4. Convert each CSV path into cross/turn choices. Redraw it and compare with the original.
5. Learn from those choices, with some kolams held out. Generate new designs and report how many are single-stroke, symmetric and not copies of the dataset.
6. Finish the frontend: dot size, count, single-stroke option, gallery, SVG download.

## Rules
- Start with simple statistics. Propose a neural model only if there is a measured reason.
- Do not claim something works without running it. Never show hard-coded results as AI output.
- If the data does not match the README, tell me before changing the plan.
- Keep code small and readable, and update the README as you go.
- Credit the dataset author.
