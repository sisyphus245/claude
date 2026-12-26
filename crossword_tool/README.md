# Crossword photo → editable crossword

Takes a photo (or screenshot) of an empty crossword, finds the grid, straightens it,
crops everything else away, and writes an editable crossword you can open in a browser.

## Setup

```
pip install opencv-python-headless numpy
```

## Use

```
python crossword_extract.py photo.jpg -o my_crossword
```

Then open `my_crossword/crossword.html` in any browser.

Output folder:

| File | What it is |
| --- | --- |
| `grid_cropped.png` | The straightened grid, nothing else |
| `grid.json` | Size, black squares (`#`), and numbered words |
| `crossword.html` | Editable crossword: type letters, toggle black squares, write clues. Download JSON to save |
| `debug_outline.jpg` | The photo with the detected outline drawn in red, to check it found the right thing |
| `debug_cells.png` | The cropped grid with the detected black squares tinted red |

### If detection is wrong

- Wrong outline: pass the four grid corners by hand, in photo pixels, clockwise from
  top-left: `--corners "x1,y1,x2,y2,x3,y3,x4,y4"`
- Wrong size: pass `--rows` and `--cols`

## In the editor

- Click a square and type. Click it again (or press Space) to switch Across/Down. Arrow keys move.
- **Edit layout** turns on click-to-toggle for black/white squares. Numbers and word lists update.
- Clue boxes sit beside the grid. Clues are saved with **Download JSON**.

The editor has no clue text from the photo: the tool finds the grid, not the clues.

## Tests

```
python test_crossword_extract.py
```

The tests build a synthetic phone-style photo (skewed, blurred, noisy, with a dark
background and a clue bar around the grid) and check the 13×13 black-square pattern and
all 25 numbers come back exactly.

## On a phone

`crossword_phone.html` is a single page that does everything on the device: pick or take a
photo, tap the four grid corners, check the detected black squares, then edit. No photo
leaves the phone and no internet connection is needed.

To rebuild it after editing `phone_template.html` or `crossword_template.html`:

```
python build_phone.py
```

Open `crossword_phone.html` on the phone (copy it over, or host it anywhere).
