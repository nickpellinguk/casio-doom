# ELIZA

Joseph Weizenbaum's 1966 ELIZA, running its DOCTOR script on the fx-7000G.

## Sources

- **The original program.** Weizenbaum's MAD-SLIP source was found in the MIT archives in 2021. Rupert Lane and others reconstructed the missing SLIP library and got it running on a CTSS emulator (`rupertl/eliza-ctss`).
- **The behaviour this port follows.** Anthony Hay's faithful C++ reproduction (`anthay/ELIZA`), checked against the original.
- **The script.** Hay's transcription of the DOCTOR script from the January 1966 CACM paper, in `doctor.txt`.

All three are CC0.

## Files

| File | What it is |
|---|---|
| `eliza.py` | The Python reference. It reproduces the paper's 15-exchange conversation exactly. |
| `rom.py` | Compiles the script into 9.8 KB of ROM tables, with a byte-level model of the engine. |
| `native.py` | The NM-320 engine: tokenizer, keystack, pattern matcher, reassembly, memory and SLIP hash. |
| `ui.py` | The original 3×5 font, the screen layout, the key map, and a model of the terminal. |
| `term.py` | The native terminal: a 24 × 10 text grid, word wrap, key scanning and the chat loop. It builds `out/rom-eliza` and types the CACM conversation into it. Every screen matches the model. |

## Keys

Letters need no ALPHA. Other keys:

| Key | Types |
|---|---|
| Ans | space |
| `.` | full stop |
| EXP | comma |
| `:` | apostrophe |
| DEL | rubs out a character |
| AC | clears the line |
| EXE | sends the line |
