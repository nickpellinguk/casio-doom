/* The fx-7000G / FX-8000G emulator core: a C port of the core units (def, cpu, decode, exec,
   lcd, keyboard, fa80) of Piotr Piatek's FX-8000G emulator (https://pisi.com.pl/piotr433/),
   made so the emulator can be compiled to WebAssembly. Behaviour follows the Pascal original
   instruction for instruction; web/core/check.sh compares the two. */
#ifndef FX_H
#define FX_H
#include <stdint.h>

#define ROM0SIZE 0x1800
#define ROM1SIZE 0x8000
#define RAMSIZE  0x2000
#define LCDSIZE  0x0600
#define XTAL     910            /* CPU clock, kHz */
#define NKEYS    53

extern uint8_t rom0[ROM0SIZE][3], rom1[ROM1SIZE], ram[RAMSIZE], mr[128];
extern uint8_t lcdimage[LCDSIZE], lcdchr[256][16];
extern uint16_t pc;
extern uint8_t ie, ifreg, ko, ki;

/* rom0: 3 x ROM0SIZE bytes; charset: 2048 bytes as in charset.bin (unpacked here) */
void fx_load_charset(const uint8_t *charset);
void fx_reset(void);                  /* power-on reset, as fxrun does at start */
void fx_run_ms(int ms);               /* run for ms of emulated time */
void fx_run_cycles(int ms);           /* one RunCycles(ms) step (fxrun's inner loop) */
void fx_key(int code, int down);      /* key codes 1..53 as in keyboard.pas */
void fx_keys_clear(void);
void fx_render(void);                 /* lcdimage <- the visible display */
int  fx_pixel(int x, int y);          /* after fx_render: 1 if (x, y) of 96x64 is dark */

#endif
