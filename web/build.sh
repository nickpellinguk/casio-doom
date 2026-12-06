#!/bin/sh
# Builds the web emulator: web/core (the C port of the emulator core) compiled with emscripten
# into one JavaScript file with the WebAssembly inside, put into web/page.html, written to
# docs/emulator/index.html (served by GitHub Pages from /docs). No ROM images go into the page:
# it loads them from the address given in its URL (see web/README.md).
# Needs emscripten (3.1.6 was used: Ubuntu's "emscripten" package).
set -e
cd "$(dirname "$0")"
OUT=${OUT:-../docs/emulator}
mkdir -p "$OUT" build
emcc -O2 core/fx.c core/script.c core/web.c -o build/fx.js \
    -s MODULARIZE=1 -s EXPORT_NAME=FxEmu -s SINGLE_FILE=1 -s ALLOW_MEMORY_GROWTH=1 \
    -s FORCE_FILESYSTEM=1 -s ENVIRONMENT=web,node \
    -s EXPORTED_FUNCTIONS='["_web_rom0","_web_rom1","_web_ram","_web_regs","_web_charset","_web_start","_web_script","_web_script_error","_web_script_done","_web_key","_web_advance","_web_screen","_web_pc","_malloc","_free"]' \
    -s EXPORTED_RUNTIME_METHODS='["FS","cwrap","ccall","HEAPU8","UTF8ToString"]'
python3 - "$OUT/index.html" <<'PY'
import sys
js = open('build/fx.js').read().replace('</script', '<\\/script')
page = open('page.html').read().replace('/*FXJS*/', js)
open(sys.argv[1], 'w').write(page)
print(f'{sys.argv[1]}: {len(page) // 1024}KB')
PY
