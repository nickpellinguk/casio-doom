# minibox

A tiny Busybox-like shell on the fx-7000G, running in a fake terminal of 24 × 10 characters.

![minibox on the calculator](minibox-native.gif)

```
$ cat fruit | sort | uniq
$ grep apple fruit | wc
$ echo hello casio > /tmp/hi
$ cat /tmp/hi | rev
$ echo strawberry | grep -o r | wc -l
$ grep -q kiwi fruit && echo yum
```

Quotes (`"a  b | c"` or `'…'`) keep spaces and `| > ; &` as plain characters. `*` and `?` in the last part of a path expand to the matching names, sorted (`cat ~/f*`, `ls /etc/p*`); a word with no match, or with quotes, is left as it is. `~` at the start of a word is `/home/casio`. ▲ and ▼ at the prompt bring back the last 4 lines.

`a; b` runs both, `a && b` runs `b` only if `a` succeeded, `a || b` only if it failed. A command's exit status is 0, or 1 for an error, `false`, or `grep` finding nothing; `echo $?` shows the last one. A line that doesn't parse runs nothing and prints `syntax error`.

Commands:

| Command | Does |
|---|---|
| `echo`, `yes [words]` | print the words (`yes`: again and again, until the output is full) |
| `ls`, `cd`, `pwd` | the file tree |
| `rm FILE…` | delete files in `/tmp` |
| `cat`, `tac`, `nl`, `rev` | files or input as they are, last line first, numbered, each line backwards |
| `head [-N]`, `tail [-N]` | the first or last N lines (5) |
| `grep [-v] [-c] [-o] [-q] PAT` | lines containing PAT; `-v` the others, `-c` just count them, `-o` each match on its own line, `-q` nothing (just the status) |
| `sort [-r]`, `uniq [-c]` | sort (reversed); drop repeated lines (counting them) |
| `wc [-l]` | lines, words, characters (`-l`: just lines) |
| `tr ABC XYZ` | swap characters in the input |
| `cut -cA-B` | characters A to B of each line (also `-cN`, `-cA-`, `-c-B`) |
| `seq N`, `seq A B` | count |
| `more` | page the output: 9 lines, then `--more--`. Any key: a page; EXE or ▼: a line; AC or q: quit |
| `less` | a viewer over the screen: ▲ ▼ (or EXE) scroll a line, Ans (space) a page, AC or q quits and puts the screen back. Lines longer than 24 are cut |
| `uname [-a]`, `help`, `clear`, `true`, `false` | |

Numbers are 8-bit, and any command's output stops at 255 characters. `more` and `less` page only as the last command of a line (`seq 30 | less`); elsewhere they are `cat`. `a | b` pipes; `> file` writes a file and `>> file` adds to one, but only under `/tmp`, which lives in RAM until power-off (6 files). The rest of the tree is in ROM: `/etc`, `/proc`, `/home/casio` and `/bin`.

Some lines to try, as in this recording from the Python model:

![demo lines](minibox-demos.gif)

## How it is built

| File | What it is |
|---|---|
| `shell.py` | The Python reference: the shell, the file tree, the terminal and the font. It also makes `minibox.gif` and `minibox-demos.gif`. |
| `vm.py` | A small bytecode VM with 24 opcodes and 128 byte variables, its assembler, and the Python VM. |
| `prog.py` | The shell written as VM code, 7.7 KB. In the Python VM it matches `shell.py`'s console (the shell, its line editing and the pagers, driven by keys) on 223 test steps. |
| `native.py` | The NM-320 side, 2.4 KB. It holds the VM interpreter and the terminal (put, backspace, clear, scroll, the `_` cursor, and ELIZA's band renderer with a 64-glyph font). It also handles keys. It builds `out/rom-minibox`, types the 223 steps in, and compares every screen with the model; all 223 match, and so does a DEL/AC editing test. |

The interpreter keeps the VM's pc in IY and its variables at `$4000` through IZ, so each variable access is a single register-offset load or store. Opcodes dispatch through two page tables. Most commands finish in under a second, and none of the tests takes more than 3 s. `sort` is an insertion sort of the lines' starts and lengths; `ls /bin` sorts 23 names in under 2 s.

## Keys

Letters need no ALPHA (the same layout as ELIZA: A is on x⁻¹, Z on 0). Ans types a space, and `.` and `:` type themselves, EXP types `,`. DEL and AC edit the line, and EXE runs it.

SHIFT, then a key, types a symbol. On the emulator page you can just type symbols and digits on your own keyboard: the ROM's `keys.json` tells the page to send SHIFT first.

On the calculator:

| Key | Types | Key | Types |
|---|---|---|---|
| digits | the digit | × ÷ + − | `* / + -` |
| x⁻¹ | `\|` | °′″ | `>` |
| hyp | `~` | sin | `<` |
| cos | `=` | tan | `$` |
| (−) | `#` | → | `"` |
| ( ) | `( )` | xʸ | `@` |
| ˣ√ | `&` | . | `;` |
| EXP | `?` | Ans | `_` |
| : | `'` | | |

[Run it in the emulator](https://nickpellinguk.github.io/casio-doom/docs/emulator/?rom=nickpellinguk/casio-doom/out/rom-minibox&title=minibox)

```bash
python3 examples/minibox/native.py
```
