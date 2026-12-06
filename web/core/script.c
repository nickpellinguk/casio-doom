/* fxrun's key scripts (src/fxrun.pas), compiled to a queue of steps so that the web page can
   play one while the emulator runs frame by frame. Commands: wait MS, press KEY..., hold MS,
   gap MS, type TEXT, init, and (command line only) ascii, regs R..., shot FILE, scale N.
   program FILE types a listing (EXE after each line). "record" is ignored. */
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "script.h"

static step_t *steps;
static int nsteps, cap, pos;
static int HoldMs = 60, GapMs = 60;
static char err[200];

static void add(int kind, int arg, const char *text)
{
	if (nsteps == cap) { cap = cap ? 2 * cap : 256; steps = realloc(steps, cap * sizeof *steps); }
	steps[nsteps].kind = kind;
	steps[nsteps].arg = arg;
	steps[nsteps].text = text ? strdup(text) : NULL;
	nsteps++;
}

static void press(int code)
{
	add(S_KEY, code, NULL); add(S_RUN, HoldMs, NULL);
	add(S_KEY, -code, NULL); add(S_RUN, GapMs, NULL);
}

static const char *KeyNames[NKEYS_S] = {
	"SHIFT", "ALPHA", "PROG", "LEFT", "RIGHT", "MODE", "MDISP", "GRAPH",
	"RANGE", "UP", "DOWN", "GT", ":", "ENG", "SQRT", "X2", "LOG", "LN",
	"RECIP", "DMS", "HYP", "SIN", "COS", "TAN", "NEG", "STO", "(", ")",
	"POW", "XROOT", "7", "8", "9", "DEL", "AC", "4", "5", "6", "*", "/",
	"1", "2", "3", "+", "-", "0", ".", "EXP", "ANS", "EXE", "OFF", "INIT", "HD" };
static const char Letters[] = "ABCDEFGHIJKLMNOaaPQRSTUVWXYZ[] ";

int script_find_key(const char *name)
{
	char u[32];
	int i;
	for (i = 0; name[i] && i < 31; i++) u[i] = (char)toupper((unsigned char)name[i]);
	u[i] = 0;
	for (i = 0; i < NKEYS_S; i++) if (!strcmp(KeyNames[i], u)) return i + 1;
	if (!strcmp(u, "ENTER") || !strcmp(u, "RET")) return 50;
	if (!strcmp(u, "G<->T") || !strcmp(u, "G-T")) return 12;
	if (!strcmp(u, "->") || !strcmp(u, "ARROW")) return 26;
	if (!strcmp(u, "X^2")) return 16;
	if (!strcmp(u, "X^Y") || !strcmp(u, "^")) return 29;
	if (!strcmp(u, "1/X")) return 19;
	if (!strcmp(u, "(-)")) return 25;
	return 0;
}

static int find_shifted(const char *name)
{
	static const char *Names[] = { "PLOT", "LINE", "CLS", "ABS", ",", "COMMA", "THEN", "=>", "GOTO", "LBL",
		"ISZ", "DSZ", "FACTOR", "INT", "FRAC", "PI", "RAN#", "MCL", "?", "DISP",
		"=", "<>", ">=", "<=", ">", "<", "PRINT", "ASIN", "ACOS", "ATAN" };
	static const int Codes[] = { 7, 10, 12, 29, 27, 27, 31, 31, 3, 4,
		36, 41, 9, 15, 16, 48, 47, 34, 26, 13, 32, 33, 37, 38, 42, 43, 49, 22, 23, 24 };
	char u[32];
	int i;
	for (i = 0; name[i] && i < 31; i++) u[i] = (char)toupper((unsigned char)name[i]);
	u[i] = 0;
	for (i = 0; i < 30; i++) if (!strcmp(Names[i], u)) return Codes[i];
	return 0;
}

static const struct { const char *text; int shift, code; } Keywords[] = {
	{ "tan\xE2\x81\xBB\xC2\xB9", 1, 24 }, { "\xE2\x88\x9A", 0, 15 }, { "\xE2\x89\xA0", 1, 33 },
	{ "\xC2\xB2", 0, 16 }, { "\xE2\x87\x92", 1, 31 }, { "\xE2\x86\x92", 0, 26 },
	{ "\xE2\x97\xA2", 1, 13 }, { "\xC3\xB7", 0, 40 }, { "?", 1, 26 },
	{ "Graph Y=", 0, 8 }, { "Range", 0, 9 }, { "Plot", 1, 7 }, { "Line", 1, 10 }, { "Cls", 1, 12 },
	{ "Abs", 1, 29 }, { "Lbl", 1, 4 }, { "Goto", 1, 3 }, { "Isz", 1, 36 }, { "Dsz", 1, 41 },
	{ "Prog", 0, 3 }, { "Int", 1, 15 }, { "Frac", 1, 16 }, { "sin", 0, 22 }, { "cos", 0, 23 },
	{ "tan", 0, 24 }, { "Ran#", 1, 47 }, { "pi", 1, 48 }, { "(-)", 0, 25 }, { "=>", 1, 31 },
	{ "->", 0, 26 }, { "<>", 1, 33 }, { ">=", 1, 37 }, { "<=", 1, 38 }, { ">", 1, 42 },
	{ "<", 1, 43 }, { "=", 1, 32 } };

static int type_text(const char *s)
{
	size_t i = 0, n = strlen(s), j;
	while (i < n) {
		int matched = 0;
		for (j = 0; j < sizeof Keywords / sizeof *Keywords; j++) {
			size_t L = strlen(Keywords[j].text);
			if (!strncmp(s + i, Keywords[j].text, L)) {
				unsigned char last = (unsigned char)Keywords[j].text[L - 1];
				if (Keywords[j].shift) press(1);
				press(Keywords[j].code);
				i += L;
				if (i < n && s[i] == ' ' && (isalpha(last) || last == 0xB9)) i++;
				matched = 1;
				break;
			}
		}
		if (matched) continue;
		{
			char c = (char)toupper((unsigned char)s[i++]), one[2] = { c, 0 };
			const char *p;
			int k;
			if (c == ',') { press(1); press(27); continue; }
			k = script_find_key(one);
			if (!k && c == '"') { press(2); press(3); continue; }
			if (!k) {
				p = c ? strchr(Letters, c) : NULL;
				if (!p || c == 'a') { snprintf(err, sizeof err, "cannot type '%c'", c); return 0; }
				press(2); press((int)(p - Letters) + 19);
				continue;
			}
			press(k);
		}
	}
	return 1;
}

static char *trim(char *s)
{
	char *e;
	while (*s && isspace((unsigned char)*s)) s++;
	e = s + strlen(s);
	while (e > s && isspace((unsigned char)e[-1])) *--e = 0;
	return s;
}

static int type_program(const char *fname)
{
	FILE *f = fopen(fname, "r");
	char line[4096];
	if (!f) { snprintf(err, sizeof err, "missing %s", fname); return 0; }
	while (fgets(line, sizeof line, f)) {
		char *t = trim(line);
		if (!*t || *t == '#') continue;
		if (!type_text(t)) { fclose(f); return 0; }
		press(50);
	}
	fclose(f);
	return 1;
}

int script_compile(const char *text)
{
	char *buf = strdup(text), *line, *save = NULL, *nl;
	int lineno = 0, ok = 1;
	script_clear();
	HoldMs = 60; GapMs = 60;
	err[0] = 0;
	for (line = buf; line && ok; line = save) {
		char *cmd, *rest, *sp;
		nl = strchr(line, '\n');
		save = nl ? nl + 1 : NULL;
		if (nl) *nl = 0;
		lineno++;
		line = trim(line);
		if (!*line || *line == '#') continue;
		sp = strchr(line, ' ');
		cmd = line; rest = "";
		if (sp) { *sp = 0; rest = trim(sp + 1); }
		for (sp = cmd; *sp; sp++) *sp = (char)tolower((unsigned char)*sp);
		if (!strcmp(cmd, "wait")) add(S_RUN, atoi(rest), NULL);
		else if (!strcmp(cmd, "hold")) HoldMs = atoi(rest);
		else if (!strcmp(cmd, "gap")) GapMs = atoi(rest);
		else if (!strcmp(cmd, "scale")) add(S_SCALE, atoi(rest), NULL);
		else if (!strcmp(cmd, "shot")) add(S_SHOT, 0, rest);
		else if (!strcmp(cmd, "ascii")) add(S_ASCII, 0, NULL);
		else if (!strcmp(cmd, "regs")) add(S_REGS, 0, rest);
		else if (!strcmp(cmd, "init")) press(52);
		else if (!strcmp(cmd, "type")) ok = type_text(rest);
		else if (!strcmp(cmd, "program")) ok = type_program(rest);
		else if (!strcmp(cmd, "record")) ;
		else if (!strcmp(cmd, "press")) {
			char *tok, *sv = NULL;
			for (tok = strtok_r(rest, " \t", &sv); tok && ok; tok = strtok_r(NULL, " \t", &sv)) {
				int n = 1, k;
				char *star = strrchr(tok, '*');
				if (star && star > tok && star[1]) {
					char *end;
					long v = strtol(star + 1, &end, 10);
					if (!*end) { n = (int)v; *star = 0; }
				}
				k = script_find_key(tok);
				if (k) while (n-- > 0) press(k);
				else {
					k = find_shifted(tok);
					if (!k) { snprintf(err, sizeof err, "line %d: unknown key %s", lineno, tok); ok = 0; }
					else while (n-- > 0) { press(1); press(k); }
				}
			}
		} else { snprintf(err, sizeof err, "line %d: unknown command %s", lineno, cmd); ok = 0; }
	}
	free(buf);
	if (!ok) script_clear();
	return ok;
}

const char *script_error(void) { return err; }

void script_clear(void)
{
	int i;
	for (i = 0; i < nsteps; i++) free(steps[i].text);
	nsteps = 0; pos = 0;
}

step_t *script_next(void) { return pos < nsteps ? &steps[pos++] : NULL; }
step_t *script_peek(void) { return pos < nsteps ? &steps[pos] : NULL; }
int script_done(void) { return pos >= nsteps; }
