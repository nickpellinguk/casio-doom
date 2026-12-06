/* The browser's side of the emulator (compiled with emscripten, see web/build.sh): ROM images
   are copied into the exported buffers, then the page calls web_advance once per animation
   frame with the emulated milliseconds to run. A key script (fxrun's format) can play first. */
#include <stdlib.h>
#include <string.h>
#include "fx.h"
#include "script.h"

static uint8_t charset[2048];
static int pending;          /* ms left of the script's current wait */

uint8_t *web_rom0(void) { return &rom0[0][0]; }        /* 3 * 0x1800 */
uint8_t *web_rom1(void) { return rom1; }               /* 0x8000 */
uint8_t *web_ram(void) { return ram; }                 /* 0x2000 */
uint8_t *web_regs(void) { return mr; }                 /* 128 */
uint8_t *web_charset(void) { return charset; }         /* 2048 */

void web_start(void)
{
	fx_load_charset(charset);
	fx_keys_clear();
	fx_reset();
}

/* 1 if the script compiled; it plays from the next web_advance */
int web_script(const char *text) { pending = 0; return script_compile(text); }
const char *web_script_error(void) { return script_error(); }
int web_script_done(void) { return pending == 0 && script_done(); }

void web_key(int code, int down) { fx_key(code, down); }

/* run ms of emulated time, playing the script while there is one */
void web_advance(int ms)
{
	while (ms > 0) {
		step_t *s;
		if (pending > 0) {
			int n = pending < ms ? pending : ms;
			fx_run_ms(n); pending -= n; ms -= n;
			continue;
		}
		s = script_next();
		if (!s) { fx_run_ms(ms); return; }
		if (s->kind == S_RUN) pending = s->arg;
		else if (s->kind == S_KEY) fx_key(abs(s->arg), s->arg > 0);
	}
}

/* 96 x 64 bytes, 1 for a dark pixel */
uint8_t *web_screen(void)
{
	static uint8_t px[96 * 64];
	int x, y;
	fx_render();
	for (y = 0; y < 64; y++) for (x = 0; x < 96; x++) px[y * 96 + x] = (uint8_t)fx_pixel(x, y);
	return px;
}

int web_pc(void) { return pc; }
