/* fxcli: a native build of the C core with fxrun's script runner, used by check.sh to compare
   the C port with the Pascal fxrun.   fxcli [-d romdir] script.txt  (- for stdin) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fx.h"
#include "script.h"

static const char *romdir = "rom";

static int load(const char *name, void *buf, size_t size, int required)
{
	char path[1024];
	FILE *f;
	snprintf(path, sizeof path, "%s/%s", romdir, name);
	f = fopen(path, "rb");
	if (!f) { if (required) { fprintf(stderr, "fxcli: missing %s\n", path); exit(1); } return 0; }
	size = fread(buf, 1, size, f);
	fclose(f);
	return (int)size;
}

static void shot(const char *fname, int scale)
{
	FILE *f = fopen(fname, "wb");
	int x, y, i, j;
	if (!f) { fprintf(stderr, "fxcli: cannot write %s\n", fname); exit(1); }
	fx_render();
	fprintf(f, "P5\n%d %d\n255\n", 96 * scale, 64 * scale);
	for (y = 0; y < 64; y++)
		for (j = 0; j < scale; j++)
			for (x = 0; x < 96; x++)
				for (i = 0; i < scale; i++) fputc(fx_pixel(x, y) ? 40 : 200, f);
	fclose(f);
}

int main(int argc, char **argv)
{
	const char *script = NULL;
	char *text;
	size_t n = 0, cap = 1 << 16;
	FILE *f;
	uint8_t charset[2048];
	int i, scale = 4;
	step_t *s;
	for (i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "-d") && i + 1 < argc) romdir = argv[++i];
		else script = argv[i];
	}
	if (!script) { fprintf(stderr, "usage: fxcli [-d romdir] script.txt\n"); return 2; }
	load("charset.bin", charset, sizeof charset, 1);
	fx_load_charset(charset);
	load("rom0.bin", rom0, sizeof rom0, 1);
	memset(rom1, 0xFF, sizeof rom1);
	load("rom1.bin", rom1, sizeof rom1, 0);
	load("ram.bin", ram, sizeof ram, 0);
	load("register.bin", mr, sizeof mr, 0);
	fx_reset();

	f = strcmp(script, "-") ? fopen(script, "r") : stdin;
	if (!f) { fprintf(stderr, "fxcli: cannot open %s\n", script); return 1; }
	text = malloc(cap);
	while ((i = fgetc(f)) != EOF) { if (n + 1 >= cap) text = realloc(text, cap *= 2); text[n++] = (char)i; }
	text[n] = 0;
	if (!script_compile(text)) { fprintf(stderr, "fxcli: %s\n", script_error()); return 1; }
	while ((s = script_next())) {
		switch (s->kind) {
		case S_RUN: fx_run_ms(s->arg); break;
		case S_KEY: fx_key(abs(s->arg), s->arg > 0); break;
		case S_SCALE: scale = s->arg; break;
		case S_SHOT: shot(s->text, scale); break;
		case S_ASCII: {
			int x, y;
			fx_render();
			printf("+"); for (x = 0; x < 96; x++) printf("-"); printf("+\n");
			for (y = 0; y < 64; y++) {
				printf("|");
				for (x = 0; x < 96; x++) putchar(fx_pixel(x, y) ? '#' : ' ');
				printf("|\n");
			}
			printf("+"); for (x = 0; x < 96; x++) printf("-"); printf("+\n");
			break; }
		case S_REGS: {
			char *t = strdup(s->text), *tok, *sv = NULL;
			printf("REGS");
			for (tok = strtok_r(t, " ", &sv); tok; tok = strtok_r(NULL, " ", &sv))
				printf(" %02X", mr[strtol(tok, NULL, 16) & 127]);
			printf("\n");
			free(t);
			break; }
		}
	}
	return 0;
}
