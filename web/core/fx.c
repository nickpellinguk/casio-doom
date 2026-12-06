/* C port of the core of Piotr Piatek's FX-8000G emulator (see fx.h), plus the run loop of
   src/fxrun.pas. Names and structure follow the Pascal units so the two can be compared. */
#include <string.h>
#include <stddef.h>
#include "fx.h"

/* ---- def.pas ---- */
#define C_bit  0x80
#define H_bit  0x40
#define V_bit  0x20
#define NZ_bit 0x10
#define UZ_bit 0x08
#define LZ_bit 0x04
static const uint8_t INT_enable[3] = { 0x10, 0x20, 0x40 };
static const uint8_t INT_serv[3]   = { 0x20, 0x40, 0x80 };
static const uint8_t INT_input[3]  = { 0x02, 0x04, 0x08 };
#define EN2_bit 0x10
#define EN1_bit 0x01
#define VDD2_bit 0x80
#define OP_bit   0x20
#define LCDCE    0x01
#define INT_LATENCY 7

uint8_t rom0[ROM0SIZE][3], rom1[ROM1SIZE], ram[RAMSIZE], mr[128];
uint8_t ko, ki, ie, ifreg, asreg, flag;
uint16_t pc;
static uint8_t iemask;
static uint16_t savepc;
static int irqcnt[3];
static uint8_t dummysrc = 0xFF, dummydst;
static uint8_t opcode[3];
static int opindex;
static int cycles, acycles;
typedef void (*Proc0)(void);
static Proc0 procptr;
static int OscFreq = XTAL;
static int CpuSleep;
static int Cntl;

/* ---- forward declarations ---- */
static uint8_t *IoRdPtr(int index);
static uint8_t *IoWrPtr(int index);
static void IntReq(int i);
static void LcdInit(void);
static void KeyHandle(void);
static void OnSerialTick(void);
static uint8_t lcdctrl;
static int onrate;
static int SerialRate = 10000;

static uint8_t *SrcPtr(uint16_t address)
{
	uint8_t *p = &dummysrc;
	switch (ie & iemask & 0x03) {
	case 0:
		if (address & 0x4000) p = &ram[address & 0x1FFF];
		else if (address < 0x4000) p = &rom1[address];
		else p = &rom1[address - 0x4000];
		break;
	case 1: p = IoRdPtr(address & 7); break;
	case 2: Cntl = 1; break;
	case 3: Cntl = 0; break;
	}
	return p;
}

static uint8_t *DstPtr(uint16_t address)
{
	uint8_t *p = &dummydst;
	switch (ie & iemask & 0x03) {
	case 0: if (address & 0x4000) p = &ram[address & 0x1FFF]; break;
	case 1: p = IoWrPtr(address & 7); break;
	case 2: Cntl = 1; break;
	case 3: Cntl = 0; break;
	}
	return p;
}

static uint16_t FetchOpcode(void)
{
	savepc = pc;
	if (pc < ROM0SIZE) {
		opcode[0] = rom0[pc][0]; opcode[1] = rom0[pc][1]; opcode[2] = rom0[pc][2];
	} else {
		iemask = 0xFC;
		opcode[0] = *SrcPtr(pc);
		opcode[1] = *SrcPtr((uint16_t)(pc + 1));
		opcode[2] = *SrcPtr((uint16_t)(pc + 2));
		iemask = 0xFF;
		cycles += 2;
	}
	opindex = 1;
	pc++;
	return (uint16_t)(opcode[0] | ((opcode[1] << 1) & 0x0100));
}

static uint8_t FetchByte(void)
{
	uint8_t b = opcode[opindex];
	if (pc > ROM0SIZE) { pc++; cycles += 2; }
	opindex++;
	return b;
}

static void DoPorts(void)
{
	if (ifreg & EN1_bit) lcdctrl |= VDD2_bit;
	else {
		if (lcdctrl & VDD2_bit) LcdInit();
		lcdctrl &= ~VDD2_bit;
		ifreg &= ~INT_input[1];
	}
	if (ifreg & EN2_bit) {
		if ((ifreg & INT_input[0]) == 0) IntReq(0);
		ifreg |= INT_input[0];
	} else ifreg &= ~INT_input[0];
}

/* ---- keyboard.pas (any number of keys held, not just 3) ---- */
static const uint8_t KeyTab[NKEYS + 1][2] = { {0, 0},
	{0x42,0x01},{0x42,0x02},{0x50,0x04},{0x44,0x08},{0x44,0x10},{0x42,0x04},{0x44,0x01},{0x44,0x02},
	{0x44,0x04},{0x44,0x20},{0x44,0x40},{0x44,0x80},{0x50,0x01},{0x50,0x02},{0x50,0x08},{0x50,0x10},
	{0x50,0x20},{0x50,0x40},{0x60,0x02},{0x60,0x04},{0x60,0x08},{0x60,0x10},{0x60,0x20},{0x50,0x80},
	{0x60,0x01},{0x84,0x08},{0x84,0x10},{0x84,0x20},{0x60,0x40},{0x60,0x80},{0x81,0x01},{0x81,0x02},
	{0x81,0x04},{0x84,0x40},{0x41,0x01},{0x81,0x08},{0x81,0x10},{0x81,0x20},{0x81,0x40},{0x81,0x80},
	{0x82,0x01},{0x82,0x02},{0x82,0x04},{0x82,0x40},{0x82,0x80},{0x82,0x08},{0x82,0x10},{0x82,0x20},
	{0x84,0x80},{0x42,0x08},{0x42,0x40},{0x42,0x80},{0xA0,0x80} };
static uint8_t held[NKEYS + 1];
static int TestCounter;

static void KeyHandle(void)
{
	int i;
	if (ko < 0x40) return;
	ki = TestCounter ? 0x10 : 0x00;
	for (i = 1; i <= NKEYS; i++)
		if (held[i] && (KeyTab[i][0] & ko) == KeyTab[i][0]) ki |= KeyTab[i][1];
	if (ki & 0x01) CpuSleep = 0;
}

void fx_key(int code, int down)
{
	if (code >= 1 && code <= NKEYS) held[code] = down ? 1 : 0;
	KeyHandle();
}

void fx_keys_clear(void) { memset(held, 0, sizeof held); KeyHandle(); }

/* ---- fa80.pas (no tape or printer attached: comm.pas reads nothing, writes nothing) ---- */
static uint8_t io_wr[8];
static uint8_t io_rd[8] = { 0xC0, 0x38, 0x1A, 0x10, 0x02, 0x00, 0x00, 0x00 };
static uint8_t OldIoWr6;
static int SerialLength, TxCounter, RxCounter, RxData, LineCounter;

static int CommRead(void) { return -1; }
static void CommWrite(uint8_t b) { (void)b; }

static void IoInit(void) { OldIoWr6 = io_wr[6]; }

static void OnWriteDataReg(void)
{
	if (io_wr[1] & 0x01) { io_rd[0] |= 0x01; TxCounter = SerialLength; }
}

static void SerialSetting(void)
{
	static const int baud_div[8] = { (1000*XTAL)/9600, (1000*XTAL)/4800, (1000*XTAL)/2400,
		(1000*XTAL)/1200, (1000*XTAL)/600, (1000*XTAL)/300, (1000*XTAL)/150, (1000*XTAL)/75 };
	SerialRate = baud_div[(io_wr[0] >> 5) & 7];
	SerialLength = 9;
	if ((io_wr[0] & 0x08) == 0) SerialLength++;
	if ((io_wr[0] & 0x04) == 0) SerialLength++;
	if ((io_wr[0] & 0x10) == 0) SerialLength++;
	LineCounter = 0;
}

static void OnWritePrnCtrl(void)
{
	if (io_wr[6] & 0x04) { io_rd[4] &= 0xFB; io_wr[6] &= 0xFB; }
	if ((io_wr[6] & 0x01) && !(OldIoWr6 & 0x01)) { CommWrite(io_wr[5]); io_rd[4] |= 0x04; }
	OldIoWr6 = io_wr[6];
}

static uint8_t *IoWrPtr(int index)
{
	index &= 7;
	switch (index) {
	case 0: procptr = SerialSetting; break;
	case 3: procptr = OnWriteDataReg; break;
	case 6: procptr = OnWritePrnCtrl; break;
	}
	return &io_wr[index];
}

static void OnReadSerialDataReg(void)
{
	io_rd[0] &= 0xDD;
	io_rd[1] &= 0xF8;
	ifreg &= ~INT_input[2];
}

static uint8_t *IoRdPtr(int index)
{
	io_rd[3] = 0x10;              /* | CommSwitches (all off) */
	if (index == 2) procptr = OnReadSerialDataReg;
	return &io_rd[index & 7];
}

static uint8_t Parity(uint8_t x)
{
	x ^= x >> 4; x ^= (uint8_t)(x << 2); x ^= (uint8_t)(x << 1);
	return x & 0x08;
}

static void MtWrite(void)
{
	if (LineCounter == 0) { CommWrite(0x0D); CommWrite(0x0A); }
	if (io_rd[0] & 0x01) {
		uint8_t x = io_wr[3];
		CommWrite((uint8_t)(((x & 0x1F) << 1) + 0x30));
		CommWrite((uint8_t)(((x & 0xE0) >> 5) + Parity(x) + 0x60));
		io_rd[0] &= 0xFE;
	} else { CommWrite(0x6F); CommWrite(0x6F); }
	if (++LineCounter >= 32) LineCounter = 0;
}

static int MtRead(void)
{
	int x1, x2;
	io_rd[0] |= 0xC0;
	do {
		do { x1 = CommRead(); if (x1 < 0) return -1; } while (!(x1 >= 0x30 && x1 <= 0x6F));
		x2 = CommRead(); if (x2 < 0) return -1;
	} while (!(x2 >= 0x30 && x2 <= 0x6F));
	if ((x1 & 1) == 0) {
		x1 = ((x1 - 0x30) >> 1) | ((x2 & 7) << 5);
		if (Parity((uint8_t)x1) != (uint8_t)(x2 & 8)) { io_rd[0] |= 0x20; io_rd[1] |= 0x01; }
		return x1;
	}
	if (x1 == 0x6F && x2 == 0x6F) io_rd[0] &= 0x3F;
	return 0x100;
}

static void OnSerialTick(void)
{
	if (TxCounter == 0 && (io_wr[1] & 1) && (io_wr[0] & 1)) TxCounter = SerialLength;
	if (TxCounter > 0) {
		if (--TxCounter == 0) {
			if ((io_wr[0] & 1) == 0) io_rd[0] &= 0xFE; else MtWrite();
		}
	}
	if (io_wr[1] & 0x02) {
		if (RxCounter == 0) {
			RxData = (io_wr[0] & 1) == 0 ? -1 : MtRead();
			if (RxData >= 0) RxCounter = SerialLength;
		}
		if (RxCounter > 0) {
			RxCounter--;
			if (RxCounter == 0 && RxData <= 0xFF) {
				io_rd[2] = (uint8_t)RxData;
				if (io_wr[2] & 1) {
					if ((ifreg & INT_input[2]) == 0) IntReq(2);
					ifreg |= INT_input[2];
				}
				if ((io_rd[0] & 0x02) == 0) io_rd[0] |= 0x02;
				else { io_rd[0] |= 0x20; io_rd[1] |= 0x02; }
			}
		}
	}
}

/* ---- lcd.pas (REVERSE_SEGMENT_DIRECTION defined) ---- */
uint8_t lcdimage[LCDSIZE], lcdchr[256][16];
typedef struct { uint8_t mem[16]; uint32_t offset, page, col, row; } TCursorParam;
static const int ontab[16] = { 8192, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 2048, 4096, 4096, 4096, 4096 };
static uint8_t param[6];
static uint8_t lcdmem[2][768];
static uint32_t lstate, lindex, TopRow, CharWidth;
static int Visible;
static uint8_t DataByte;
static TCursorParam cursor[2];
static uint32_t curmode;

static void LcdInit(void)
{
	memset(lcdmem, 0, sizeof lcdmem);
	memset(param, 0, sizeof param);
	lstate = 0; lindex = 0; TopRow = 0; onrate = 8192; CharWidth = 8; Visible = 0;
	memset(cursor, 0, sizeof cursor);
	curmode = 0;
}

static void LcdSync(void) { lstate = 0; }

static void Nexus(uint8_t *x, uint8_t y, uint8_t kind)
{
	switch (kind) {
	case 0: *x = (uint8_t)(~*x & y); break;
	case 1: *x ^= y; break;
	case 2: case 6: *x = 0; break;
	case 3: *x &= (uint8_t)~y; break;
	case 4: *x = y; break;
	case 5: *x |= y; break;
	}
	*x &= 0xF;
}

static uint8_t LcdTransfer(uint8_t data)
{
	uint8_t result = 0xF;
	uint32_t i;
	data &= 0xF;
	if ((lcdctrl & VDD2_bit) == 0) LcdInit();
	else if (lcdctrl & LCDCE) {
		if (lcdctrl & OP_bit) {                 /* command */
			if (lstate < 6) param[lstate++] = data;
			switch (param[0]) {
			case 1: case 2: case 3:
				if (lstate == 3) lindex = data;
				else if (lstate == 4) {
					lindex += (data & 7) << 4;
					if (lindex >= 96) lindex -= 32;
					if (data > 7) lindex += 96;
				} else if (lstate == 5) lindex += 192 * (data & 3);
				break;
			case 4: if (lstate == 2) Visible = (data & 1) != 0; break;
			case 6: case 7:
				lindex = 0;
				if (lstate == 3) cursor[param[1] & 1].offset = data;
				break;
			case 8:
				if (lstate == 2) { TopRow = 48 * (uint32_t)(data & 0xC); CharWidth = 8 - (uint32_t)(data & 3); }
				break;
			case 9: if (lstate == 2) curmode = data; break;
			case 0xB: lindex = 0; break;
			case 0xD: if (lstate == 2) onrate = ontab[data]; break;
			case 0xE: {
				TCursorParam *c = &cursor[param[1] & 1];
				if (lstate == 3) c->col = data;
				else if (lstate == 4) { c->col += (data & 7) << 4; c->page = data > 7 ? 96 : 0; }
				else if (lstate == 5) c->row = 192 * (data & 3);
				break; }
			}
		} else {                                /* data */
			switch (param[0]) {
			case 1:
				lindex %= 768;
				if ((param[1] >> 1) == 7) result = lcdmem[param[1] & 1][(lindex + TopRow) % 768];
				lindex++;
				break;
			case 2:
				lindex %= 768;
				Nexus(&lcdmem[param[1] & 1][(lindex + TopRow) % 768], data, param[1] >> 1);
				lindex++;
				break;
			case 3:
				if ((lstate & 8) == 0) DataByte = data;
				else {
					DataByte += data << 4;
					for (i = 0; i < 2 * CharWidth; i++) {
						lindex %= 768;
						Nexus(&lcdmem[param[1] & 1][(lindex + TopRow) % 768], lcdchr[DataByte][i], param[1] >> 1);
						lindex++;
					}
				}
				lstate ^= 8;
				break;
			case 6:
				lindex &= 0xF;
				cursor[param[1] & 1].mem[lindex] = data;
				lindex++;
				break;
			case 7:
				if ((lstate & 8) == 0) DataByte = data;
				else {
					DataByte += data << 4;
					memcpy(cursor[param[1] & 1].mem, lcdchr[DataByte], 16);
				}
				lstate ^= 8;
				break;
			case 0xB:
				lcdchr[0xFC | param[2]][lindex & 0xF] = data;
				lindex++;
				break;
			}
		}
	}
	return result;
}

void fx_render(void)
{
	uint32_t i, j, n, x, extra;
	uint8_t m;
	if (!Visible) { memset(lcdimage, 0, sizeof lcdimage); return; }
	n = 768 - TopRow;
	memcpy(&lcdimage[0], &lcdmem[0][TopRow], n);
	memcpy(&lcdimage[768], &lcdmem[1][TopRow], n);
	if (TopRow) {
		memcpy(&lcdimage[n], &lcdmem[0][0], TopRow);
		memcpy(&lcdimage[768 + n], &lcdmem[1][0], TopRow);
	}
	if (curmode & 1) {
		for (j = 0; j < 2; j++) {
			TCursorParam *c = &cursor[j];
			extra = j == 0 ? (CharWidth - 1) << 1 : 0;
			m = (uint8_t)(curmode >> 1);
			x = c->col - extra;
			n = 768 * j + c->row + c->page + x;
			for (i = 0; i < (CharWidth << 1); i++) {
				if ((int32_t)(x + i) >= 0) {
					if (x + i > 95) break;
					Nexus(&lcdimage[(n + i) % LCDSIZE], c->mem[(c->offset - x + i) & 0xF], m);
				}
			}
		}
	}
}

int fx_pixel(int x, int y)
{
	int w = y % 8, idx = (y / 8) * 192 + x * 2 + (w / 4);
	return (lcdimage[idx] & (0x8 >> (w % 4))) != 0;
}

void fx_load_charset(const uint8_t *charset)
{
	int size, i;
	uint8_t raw[128][16];
	memcpy(raw, charset, 2048);
	for (size = 127; size >= 0; size--)
		for (i = 15; i >= 0; i--) {
			lcdchr[2*size + i/8][2*(i%8)] = raw[size][i] >> 4;
			lcdchr[2*size + i/8][2*(i%8) + 1] = raw[size][i] & 0xF;
		}
}

/* ---- exec.pas ---- */
enum { IX = 0, IY = 1, IZ = 2, V3 = 3, V2 = 4, V1 = 5, V0 = 6, SP = 7 };
static const uint8_t cc[8] = { 0x00, 0x00, LZ_bit, UZ_bit, NZ_bit, V_bit, H_bit, C_bit };
#define NONE_REG 255
static uint8_t regbank, regstep;
static uint16_t ea;

typedef void (*Proc2)(void *op2);
typedef void (*Proc3)(uint8_t x, uint8_t y);
typedef void (*Proc4)(uint8_t x);
typedef void (*Proc5)(uint8_t *x, uint8_t *y);
typedef uint8_t (*Func3)(uint8_t x, uint8_t y);
typedef uint16_t (*Func4)(uint8_t x, uint8_t y);
typedef uint8_t (*Func5)(uint8_t *x, uint8_t y);

static uint8_t Reg1(uint8_t x) { return ((x >> 1) & 0x38) | (x & 0x07); }

static uint8_t Reg2(uint8_t x)
{
	if ((x & 0x10) == 0) x = (x >> 5) | ((x << 3) & 0x38);
	else if ((asreg & 1) == 0) x = (asreg >> 1) & 0x3F;
	else x = ((asreg >> 1) & 0x07) | ((x << 3) & 0x38);
	return x | 0x40;
}

static uint8_t Reg3(uint8_t x, uint8_t y)
{
	if ((y & 0x10) == 0) x = (x & 0x07) | ((y << 3) & 0x38);
	else if ((asreg & 1) == 0) x = (asreg >> 1) & 0x3F;
	else x = ((asreg >> 1) & 0x07) | ((y << 3) & 0x38);
	return x | 0x40;
}

static uint8_t AsLimit(uint8_t y)
{
	if ((y & 0x10) == 0) return NONE_REG;
	if ((asreg & 1) == 0) return ((asreg >> 1) & 0x3F) | 0x47;
	return ((asreg >> 4) & 0x07) | ((y << 3) & 0x38) | 0x40;
}

static uint8_t Rl1(uint8_t x, uint8_t y) { return ((x >> 1) & 0x38) | (y >> 5); }
static uint8_t Im6(uint8_t x, uint8_t y) { return (y & 0x1F) | ((~x << 2) & 0x20); }

static uint8_t Ireg(void)
{
	uint8_t r = opcode[0] & 0x03;
	if (r > IZ) { iemask = 0xFC; r = SP; }
	return r;
}

static void NextReg(uint8_t *x) { *x = (*x & 0xF8) | ((*x + regstep) & 0x07); }

static uint16_t Wreg(uint8_t x, uint8_t y) { (void)y; return (uint16_t)((mr[x | 0x78] << 8) | mr[x | 0x38]); }

static uint16_t PostIncw(uint8_t x, uint8_t y)
{
	uint16_t r = Wreg(x, 0), z = (uint16_t)(r + y);
	mr[x | 0x38] = (uint8_t)z; mr[x | 0x78] = (uint8_t)(z >> 8);
	return r;
}

static uint16_t PostDecw(uint8_t x, uint8_t y)
{
	uint16_t r, z;
	regstep = 0xFF;
	r = Wreg(x, 0); z = (uint16_t)(r - y);
	mr[x | 0x38] = (uint8_t)z; mr[x | 0x78] = (uint8_t)(z >> 8);
	return r;
}

static uint16_t PreIncw(uint8_t x, uint8_t y)
{
	uint16_t r = (uint16_t)(Wreg(x, 0) + y);
	mr[x | 0x38] = (uint8_t)r; mr[x | 0x78] = (uint8_t)(r >> 8);
	return r;
}

static uint16_t PreDecw(uint8_t x, uint8_t y)
{
	uint16_t r;
	regstep = 0xFF;
	r = (uint16_t)(Wreg(x, 0) - y);
	mr[x | 0x38] = (uint8_t)r; mr[x | 0x78] = (uint8_t)(r >> 8);
	return r;
}

static void PlusOffset(uint8_t x) { ea = (uint16_t)(ea + x); }
static void MinusOffset(uint8_t x) { regstep = 0xFF; ea = (uint16_t)(ea - x); }

/* arithmetic and logic */
static void ZeroBits(uint8_t x)
{
	if (x) flag |= NZ_bit;
	if ((x & 0xF0) == 0) flag |= UZ_bit;
	if ((x & 0x0F) == 0) flag |= LZ_bit;
}

static uint8_t OpAd(uint8_t x, uint8_t y)
{
	uint32_t in1 = x, in2 = y, out = in1 + in2, temp;
	if (flag & C_bit) out++;
	temp = in1 ^ in2 ^ out;
	flag &= NZ_bit;
	if (out > 0xFF) flag |= C_bit;
	if (temp & 0x10) flag |= H_bit;
	if (temp & 0x80) flag |= V_bit;
	ZeroBits((uint8_t)out);
	return (uint8_t)out;
}

static uint8_t OpSb(uint8_t x, uint8_t y)
{
	uint32_t in1 = x, in2 = y, out = in1 - in2, temp;
	if (flag & C_bit) out--;
	temp = in1 ^ in2 ^ out;
	flag &= NZ_bit;
	if (out > 0xFF) flag |= C_bit;
	if (temp & 0x10) flag |= H_bit;
	if (temp & 0x80) flag |= V_bit;
	ZeroBits((uint8_t)out);
	return (uint8_t)out;
}

static uint8_t OpAdb(uint8_t x, uint8_t y)
{
	uint32_t in1 = x, in2 = y, out = (in1 & 0x0F) + (in2 & 0x0F);
	if (flag & C_bit) out++;
	flag &= NZ_bit;
	if (out > 0x09) {
		out = ((out + 0x06) & 0x0F) | 0x10;
		if (out > 0x1F) out -= 0x10;
		flag |= H_bit;
	}
	out += (in1 & 0xF0) + (in2 & 0xF0);
	if ((in1 ^ in2 ^ out) & 0x80) flag |= V_bit;
	if (out > 0x9F) { out += 0x60; flag |= C_bit; }
	ZeroBits((uint8_t)out);
	return (uint8_t)out;
}

static uint8_t OpSbb(uint8_t x, uint8_t y)
{
	uint32_t in1 = x, in2 = y, out = (in1 & 0x0F) - (in2 & 0x0F);
	if (flag & C_bit) out--;
	flag &= NZ_bit;
	if (out > 0x09) { out = (out - 0x06) | (uint32_t)-0x10; flag |= H_bit; }
	out += (in1 & 0xF0) - (in2 & 0xF0);
	if ((in1 ^ in2 ^ out) & 0x80) flag |= V_bit;
	if (out > 0x9F) { out -= 0x60; flag |= C_bit; }
	ZeroBits((uint8_t)out);
	return (uint8_t)out;
}

static uint8_t OpAn(uint8_t x, uint8_t y) { uint8_t r = x & y; flag &= NZ_bit; ZeroBits(r); return r; }
static uint8_t OpBit(uint8_t x, uint8_t y) { uint8_t r = (uint8_t)(~x & y); flag &= NZ_bit; ZeroBits(r); return r; }
static uint8_t OpXr(uint8_t x, uint8_t y) { uint8_t r = x ^ y; flag &= NZ_bit; ZeroBits(r); return r; }
static uint8_t OpNa(uint8_t x, uint8_t y) { flag = (flag & NZ_bit) | (C_bit | V_bit | H_bit); return (uint8_t)~(x & y); }
static uint8_t OpOr(uint8_t x, uint8_t y) { uint8_t r = x | y; flag = (flag & NZ_bit) | (C_bit | V_bit | H_bit); ZeroBits(r); return r; }
static uint8_t OpLd(uint8_t x, uint8_t y) { (void)x; return y; }

static uint8_t OpRod(uint8_t *x, uint8_t y)
{
	uint8_t z = *x;
	(void)y;
	regstep = 0xFF;
	*x = *x >> 1;
	if (flag & C_bit) *x |= 0x80;
	flag &= NZ_bit;
	if (z & 1) flag |= C_bit;
	ZeroBits(*x);
	return 0;
}
static uint8_t OpRou(uint8_t *x, uint8_t y) { (void)y; *x = OpAd(*x, *x); return 0; }
static uint8_t OpMtb(uint8_t *x, uint8_t y) { (void)y; *x = OpAdb(*x, *x); return 0; }
static uint8_t OpInv(uint8_t *x, uint8_t y)
{
	(void)y;
	*x = (uint8_t)~*x;
	flag = (flag & NZ_bit) | (C_bit | V_bit | H_bit);
	ZeroBits(*x);
	return 0;
}
static uint8_t OpCmp(uint8_t *x, uint8_t y) { (void)y; *x = OpSb(0, *x); return 0; }
static uint8_t OpCmpb(uint8_t *x, uint8_t y) { (void)y; *x = OpSbb(0, *x); return 0; }
static uint8_t OpSwp1(uint8_t *x, uint8_t y) { (void)y; *x = (uint8_t)((*x << 4) | (*x >> 4)); return 0; }
static uint8_t OpDiu(uint8_t *x, uint8_t y)
{
	uint8_t r = *x >> 4;
	*x = (uint8_t)((*x << 4) | y);
	flag &= NZ_bit; ZeroBits(*x);
	return r;
}
static uint8_t OpDid(uint8_t *x, uint8_t y)
{
	uint8_t r;
	regstep = 0xFF;
	r = (uint8_t)(*x << 4);
	*x = (uint8_t)((*x >> 4) | y);
	flag &= NZ_bit; ZeroBits(*x);
	return r;
}
static uint8_t OpByu(uint8_t *x, uint8_t y) { uint8_t r = *x; *x = y; flag &= NZ_bit; ZeroBits(*x); return r; }
static uint8_t OpByd(uint8_t *x, uint8_t y) { uint8_t r; regstep = 0xFF; r = *x; *x = y; flag &= NZ_bit; ZeroBits(*x); return r; }
static uint8_t OpBnus(uint8_t *x, uint8_t y) { uint8_t r = *x; *x = (uint8_t)((y << 4) | (y >> 4)); return r; }

static void OpXc(uint8_t *x, uint8_t *y) { uint8_t t = *x; *x = *y; *y = t; }
static void OpXcls(uint8_t *x, uint8_t *y)
{
	uint8_t t = (uint8_t)((*y >> 4) | (*x & 0xF0));
	*x = (uint8_t)((*x << 4) | (*y & 0x0F));
	*y = t;
}
static void OpXchs(uint8_t *x, uint8_t *y)
{
	uint8_t t = (uint8_t)((*y << 4) | (*x & 0x0F));
	*x = (uint8_t)((*x >> 4) | (*y & 0xF0));
	*y = t;
}
static void OpSwp2(uint8_t *x, uint8_t *y)
{
	*x = (uint8_t)((*x << 4) | (*x >> 4));
	*y = (uint8_t)((*y << 4) | (*y >> 4));
}

static void OpKo(uint8_t x) { ko = x; KeyHandle(); }
static void OpIf(uint8_t x) { ifreg = (ifreg & 0xEE) | (x & 0x11); DoPorts(); }
static void OpAs(uint8_t x) { asreg = x; }
static void OpIe(uint8_t x)
{
	int i;
	ie = x;
	for (i = 0; i < 3; i++)
		if ((x & INT_enable[i]) == 0) { ifreg &= ~INT_serv[i]; irqcnt[i] = 0; }
}
static void OpFl(uint8_t x) { flag = x; }

/* instruction groups */
#define F5(op2) ((Func5)(op2))
#define F3(op2) ((Func3)(op2))
#define F4(op2) ((Func4)(op2))
#define P3(op2) ((Proc3)(op2))
#define P4(op2) ((Proc4)(op2))
#define P5(op2) ((Proc5)(op2))

static void UnReg(void *op2)
{
	if (op2 != (void *)OpSwp1) flag = 0;
	F5(op2)(&mr[regbank | Reg1(FetchByte())], 0);
}

static void RotReg(void *op2)
{
	flag &= C_bit;
	F5(op2)(&mr[regbank | Reg1(FetchByte())], 0);
}

static void ary_unary(void *op2, int rot)
{
	uint8_t x, y, z, dstf, dstl;
	if (rot) flag &= C_bit;
	x = FetchByte(); y = FetchByte();
	if (regbank) { dstf = Reg3(x, y); dstl = AsLimit(y); }
	else { dstf = Reg1(x); dstl = NONE_REG; }
	x &= 0x07; y >>= 5;
	if (rot) z = 0;
	else if (op2 == (void *)OpBnus) z = mr[dstf];
	else { flag = 0; z = 0; }
	for (;;) {
		z = F5(op2)(&mr[dstf], z);
		cycles += 4;
		if (x == y) return;
		if (dstf == (dstl ^ ((regstep >> 1) & 0x07))) {
			for (;;) {
				NextReg(&x);
				dstf = 0;
				z = F5(op2)(&dstf, z);
				cycles += 4;
				if (x == y) return;
			}
		}
		NextReg(&x); NextReg(&dstf);
	}
}
static void UnAry(void *op2) { ary_unary(op2, 0); }
static void RotAry(void *op2) { ary_unary(op2, 1); }

static void Mtbm(void *op2)
{
	uint8_t x, y, z;
	flag = 0;
	x = FetchByte(); y = FetchByte();
	y = regbank | Rl1(x, y);
	x = regbank | Reg1(x);
	z = 0;
	for (;;) {
		z = F5(op2)(&mr[x], z);
		cycles += 4;
		if (x == y) break;
		NextReg(&x);
	}
}

static void Xreg(void *op2)
{
	uint8_t src, dst;
	if (op2 != (void *)OpLd) flag = 0;
	src = Reg1(FetchByte()); dst = Reg2(FetchByte());
	mr[dst] = F3(op2)(mr[dst], mr[src]);
	cycles += 4;
}

static void Yreg(void *op2)
{
	uint8_t src, dst;
	if (op2 != (void *)OpLd) flag = 0;
	dst = Reg1(FetchByte()); src = Reg2(FetchByte());
	mr[dst] = F3(op2)(mr[dst], mr[src]);
	cycles += 4;
}

static void TXreg(void *op2)
{
	uint8_t src, dst;
	flag = 0;
	src = Reg1(FetchByte()); dst = Reg2(FetchByte());
	F3(op2)(mr[dst], mr[src]);
	cycles += 4;
}

static void TYreg(void *op2)
{
	uint8_t src, dst;
	flag = 0;
	dst = Reg1(FetchByte()); src = Reg2(FetchByte());
	F3(op2)(mr[dst], mr[src]);
	cycles += 4;
}

static void ExchReg(void *op2)
{
	uint8_t x, y;
	y = Reg1(FetchByte()); x = Reg2(FetchByte());
	P5(op2)(&mr[x], &mr[y]);
	cycles += 4;
}

static void RegIm8(void *op2)
{
	uint8_t x;
	if (op2 != (void *)OpLd) flag = 0;
	x = regbank | Reg1(FetchByte());
	mr[x] = F3(op2)(mr[x], FetchByte());
	cycles += 4;
}

static void TRegIm8(void *op2)
{
	uint8_t x;
	flag = 0;
	x = regbank | Reg1(FetchByte());
	F3(op2)(mr[x], FetchByte());
	cycles += 4;
}

static void Xary(void *op2)
{
	uint8_t x1, x2, srcf, srcl, dstf, dstl;
	if (op2 != (void *)OpLd) flag = 0;
	x1 = FetchByte(); x2 = FetchByte();
	srcf = Reg1(x1); srcl = Rl1(x1, x2); dstf = Reg3(x1, x2); dstl = AsLimit(x2);
	for (;;) {
		mr[dstf] = F3(op2)(mr[dstf], mr[srcf]);
		cycles += 4;
		if (srcf == srcl) return;
		if (dstf == dstl)
			for (;;) {
				NextReg(&srcf);
				F3(op2)(0, mr[srcf]);
				cycles += 4;
				if (srcf == srcl) return;
			}
		NextReg(&srcf); NextReg(&dstf);
	}
}

static void Yary(void *op2)
{
	uint8_t x1, x2, srcf, srcl, dstf, dstl;
	if (op2 != (void *)OpLd) flag = 0;
	x1 = FetchByte(); x2 = FetchByte();
	dstf = Reg1(x1); dstl = Rl1(x1, x2); srcf = Reg3(x1, x2); srcl = AsLimit(x2);
	for (;;) {
		mr[dstf] = F3(op2)(mr[dstf], mr[srcf]);
		cycles += 4;
		if (dstf == dstl) return;
		if (srcf == srcl)
			for (;;) {
				NextReg(&dstf);
				mr[dstf] = F3(op2)(mr[dstf], 0);
				cycles += 4;
				if (dstf == dstl) return;
			}
		NextReg(&srcf); NextReg(&dstf);
	}
}

static void TXary(void *op2)
{
	uint8_t x1, x2, srcf, srcl, dstf, dstl;
	flag = 0;
	x1 = FetchByte(); x2 = FetchByte();
	srcf = Reg1(x1); srcl = Rl1(x1, x2); dstf = Reg3(x1, x2); dstl = AsLimit(x2);
	for (;;) {
		F3(op2)(mr[dstf], mr[srcf]);
		cycles += 4;
		if (srcf == srcl) return;
		if (dstf == dstl)
			for (;;) {
				NextReg(&srcf);
				F3(op2)(0, mr[srcf]);
				cycles += 4;
				if (srcf == srcl) return;
			}
		NextReg(&srcf); NextReg(&dstf);
	}
}

static void TYary(void *op2)
{
	uint8_t x1, x2, srcf, srcl, dstf, dstl;
	flag = 0;
	x1 = FetchByte(); x2 = FetchByte();
	dstf = Reg1(x1); dstl = Rl1(x1, x2); srcf = Reg3(x1, x2); srcl = AsLimit(x2);
	for (;;) {
		F3(op2)(mr[dstf], mr[srcf]);
		cycles += 4;
		if (dstf == dstl) return;
		if (srcf == srcl)
			for (;;) {
				NextReg(&dstf);
				F3(op2)(mr[dstf], 0);
				cycles += 4;
				if (dstf == dstl) return;
			}
		NextReg(&srcf); NextReg(&dstf);
	}
}

static void ExchAry(void *op2)
{
	uint8_t x1, x2, srcf, srcl, dstf, dstl;
	x1 = FetchByte(); x2 = FetchByte();
	srcf = Reg1(x1); srcl = Rl1(x1, x2); dstf = Reg3(x1, x2); dstl = AsLimit(x2);
	for (;;) {
		P5(op2)(&mr[dstf], &mr[srcf]);
		cycles += 4;
		if (srcf == srcl) return;
		if (dstf == dstl)
			for (;;) {
				NextReg(&srcf);
				dstf = 0;
				P5(op2)(&dstf, &mr[srcf]);
				cycles += 4;
				if (srcf == srcl) return;
			}
		NextReg(&srcf); NextReg(&dstf);
	}
}

static void AryIm6(void *op2)
{
	uint8_t x, y, z;
	if (op2 != (void *)OpLd) flag = 0;
	x = FetchByte(); y = FetchByte();
	z = Im6(x, y);
	y = regbank | Rl1(x, y);
	x = regbank | Reg1(x);
	for (;;) {
		mr[x] = F3(op2)(mr[x], z);
		cycles += 4;
		if (x == y) break;
		NextReg(&x);
		if (op2 != (void *)OpLd) z = 0;
	}
}

static void TAryIm6(void *op2)
{
	uint8_t x, y, z;
	flag = 0;
	x = FetchByte(); y = FetchByte();
	z = Im6(x, y);
	y = regbank | Rl1(x, y);
	x = regbank | Reg1(x);
	for (;;) {
		F3(op2)(mr[x], z);
		cycles += 4;
		if (x == y) break;
		NextReg(&x);
		z = 0;
	}
}

static void Ldw(void *op2)
{
	uint8_t dst = (opcode[0] & 0x07) | 0x38;
	(void)op2;
	mr[dst | 0x40] = FetchByte();
	mr[dst] = FetchByte();
	cycles += 4;
}

static void AdwSbw(void *op2)
{
	uint8_t r = Ireg();
	F4(op2)(r, FetchByte());
	cycles += 6;
}

static void Cond(void *op2)
{
	uint8_t x1 = FetchByte(), x2 = FetchByte();
	if (flag & cc[opcode[0] & 7]) P3(op2)(x1, x2);
	cycles += 4;
}
static void NotCond(void *op2)
{
	uint8_t x1 = FetchByte(), x2 = FetchByte();
	if ((flag & cc[opcode[0] & 7]) == 0) P3(op2)(x1, x2);
	cycles += 4;
}
static void KeyCond(void *op2)
{
	uint8_t x1 = FetchByte(), x2 = FetchByte();
	if (ki) P3(op2)(x1, x2);
	cycles += 4;
}
static void NotKeyCond(void *op2)
{
	uint8_t x1 = FetchByte(), x2 = FetchByte();
	if (ki == 0) P3(op2)(x1, x2);
	cycles += 4;
}

static void Jump(uint8_t x1, uint8_t x2) { pc = (uint16_t)((x1 << 8) | x2); }

static void Call(uint8_t x1, uint8_t x2)
{
	iemask = 0xFC;
	*DstPtr(PreDecw(SP, 1)) = (uint8_t)pc;
	*DstPtr(PreDecw(SP, 1)) = (uint8_t)(pc >> 8);
	pc = (uint16_t)((x1 << 8) | x2);
	cycles += 6;
}

static void Trap(void *op2)
{
	(void)op2;
	FetchByte();
	Call(mr[V3 | 0x78], mr[V3 | 0x38]);
	cycles += 6;
}

static void Ijmp(uint8_t x1, uint8_t x2)
{
	pc = (uint16_t)((mr[Reg2(x2)] << 8) | mr[Reg1(x1)]);
	cycles += 2;
}

static void Rtn(void *op2)
{
	uint8_t x1, x2;
	(void)op2;
	iemask = 0xFC;
	x1 = *SrcPtr(PostIncw(SP, 1));
	x2 = *SrcPtr(PostIncw(SP, 1));
	pc = (uint16_t)((x1 << 8) | x2);
	cycles += 10;
}

static void Cani(void *op2)
{
	int i;
	(void)op2;
	for (i = 0; i < 3; i++)
		if (irqcnt[i] != 0) { ifreg &= ~INT_serv[i]; irqcnt[i] = 0; break; }
	cycles += 4;
}

static void Rti(void *op2) { Cani(op2); Rtn(op2); cycles -= 4; }
static void Nop(void *op2) { (void)op2; cycles += 4; }

static void BlockCopy(void *op2)
{
	uint8_t *dst = DstPtr(F4(op2)(IZ, 1));
	uint8_t *src = SrcPtr(F4(op2)(IX, 1));
	*dst = *src;
	if (mr[IX + 56] != mr[IY + 56] || mr[IX + 120] != mr[IY + 120]) pc = savepc;
	cycles += 14;
}

static void BlockSearch(void *op2)
{
	uint8_t *p = DstPtr(F4(op2)(Ireg(), 1));
	if (*p != mr[regbank | Reg1(FetchByte())])
		if (Wreg(Ireg(), 0) != Wreg(IY, 0)) pc = savepc;
	cycles += 16;
}

static void StMemoReg(void *op2)
{
	uint8_t *p = DstPtr(F4(op2)(Ireg(), 1));
	*p = mr[regbank | Reg1(FetchByte())];
	cycles += 12;
}

static void StMemoIm8(void *op2)
{
	uint8_t *p = DstPtr(F4(op2)(Ireg(), 1));
	*p = FetchByte();
	cycles += 6;
}

static void StmMemoAry(void *op2)
{
	uint8_t dst = Ireg(), x, y;
	x = FetchByte(); y = FetchByte();
	y = regbank | Rl1(x, y);
	x = regbank | Reg1(x);
	for (;;) {
		*DstPtr(F4(op2)(dst, 1)) = mr[x];
		cycles += 4;
		if (x == y) break;
		NextReg(&x);
	}
	cycles += 8;
}

static void StImOffsReg(void *op2)
{
	uint8_t x;
	ea = Wreg(Ireg(), 0);
	x = Reg1(FetchByte());
	P4(op2)(FetchByte());
	*DstPtr(ea) = mr[x];
	cycles += 12;
}

static void StRegOffsReg(void *op2)
{
	uint8_t x;
	ea = Wreg(Ireg(), 0);
	P4(op2)(mr[Reg1(FetchByte())]);
	x = Reg2(FetchByte());
	*DstPtr(ea) = mr[x];
	cycles += 12;
}

static void StmImOffsAry(void *op2)
{
	uint8_t x, y;
	ea = Wreg(Ireg(), 0);
	x = FetchByte(); y = FetchByte();
	P4(op2)(Im6(x, y));
	y = Rl1(x, y);
	x = Reg1(x);
	for (;;) {
		*DstPtr(ea) = mr[x];
		cycles += 4;
		if (x == y) break;
		NextReg(&x);
		P4(op2)(1);
	}
	cycles += 8;
}

static void StmRegOffsAry(void *op2)
{
	uint8_t x, y, first, last;
	ea = Wreg(Ireg(), 0);
	x = FetchByte(); y = FetchByte();
	P4(op2)(mr[Reg1(x)]);
	first = Reg1(x); last = Rl1(x, y);
	x = Reg3(x, y);
	for (;;) {
		*DstPtr(ea) = mr[x];
		cycles += 4;
		if (first == last) break;
		NextReg(&first); NextReg(&x);
		P4(op2)(1);
	}
	cycles += 8;
}

static void LdRegMemo(void *op2)
{
	uint8_t r = regbank | Reg1(FetchByte());
	mr[r] = *SrcPtr(F4(op2)(Ireg(), 1));
	cycles += 12;
}

static void LdmAryMemo(void *op2)
{
	uint8_t src = Ireg(), x, y;
	x = FetchByte(); y = FetchByte();
	y = regbank | Rl1(x, y);
	x = regbank | Reg1(x);
	for (;;) {
		mr[x] = *SrcPtr(F4(op2)(src, 1));
		cycles += 4;
		if (x == y) break;
		NextReg(&x);
	}
	cycles += 8;
}

static void LdRegImOffs(void *op2)
{
	uint8_t x;
	ea = Wreg(Ireg(), 0);
	x = Reg1(FetchByte());
	P4(op2)(FetchByte());
	mr[x] = *SrcPtr(ea);
	cycles += 12;
}

static void LdRegRegOffs(void *op2)
{
	uint8_t x;
	ea = Wreg(Ireg(), 0);
	P4(op2)(mr[Reg1(FetchByte())]);
	x = Reg2(FetchByte());
	mr[x] = *SrcPtr(ea);
	cycles += 12;
}

static void LdmAryImOffs(void *op2)
{
	uint8_t x, y;
	ea = Wreg(Ireg(), 0);
	x = FetchByte(); y = FetchByte();
	P4(op2)(Im6(x, y));
	y = Rl1(x, y);
	x = Reg1(x);
	for (;;) {
		mr[x] = *SrcPtr(ea);
		cycles += 4;
		if (x == y) break;
		NextReg(&x);
		P4(op2)(1);
	}
	cycles += 8;
}

static void LdmAryRegOffs(void *op2)
{
	uint8_t x, y, first, last;
	ea = Wreg(Ireg(), 0);
	x = FetchByte(); y = FetchByte();
	P4(op2)(mr[Reg1(x)]);
	first = Reg1(x); last = Rl1(x, y);
	x = Reg3(x, y);
	for (;;) {
		mr[x] = *SrcPtr(ea);
		cycles += 4;
		if (first == last) break;
		NextReg(&first); NextReg(&x);
		P4(op2)(1);
	}
	cycles += 8;
}

static void PstIm8(void *op2) { P4(op2)(FetchByte()); cycles += 4; }
static void PstReg(void *op2) { P4(op2)(mr[regbank | Reg1(FetchByte())]); cycles += 4; }
static void Gst(void *op2) { mr[regbank | Reg1(FetchByte())] = *(uint8_t *)op2; cycles += 4; }

static void Off(void *op2)
{
	(void)op2;
	CpuSleep = 1;
	pc = 0; ie = 0; ifreg = 0;
	irqcnt[0] = irqcnt[1] = irqcnt[2] = 0;
	lcdctrl = 0;
	LcdInit();
	DoPorts();
	ko = 0x41;
	KeyHandle();
}

/* LCD transfers */
static void Ldle(void *op2)
{
	uint8_t x;
	(void)op2;
	LcdSync();
	x = regbank | Reg1(FetchByte());
	lcdctrl = (lcdctrl & ~0x3F) | (FetchByte() & 0x3F);
	mr[x] = LcdTransfer(0);
	cycles += 8;
	mr[x] |= (uint8_t)(LcdTransfer(0) << 4);
}

static void Ldlo(void *op2)
{
	uint8_t x;
	(void)op2;
	LcdSync();
	x = regbank | Reg1(FetchByte());
	lcdctrl = (lcdctrl & ~0x3F) | (FetchByte() & 0x3F);
	mr[x] = LcdTransfer(0);
	cycles += 8;
}

static void Stle(void *op2)
{
	uint8_t x;
	(void)op2;
	LcdSync();
	x = regbank | Reg1(FetchByte());
	lcdctrl = (lcdctrl & ~0x3F) | (FetchByte() & 0x3F);
	LcdTransfer(mr[x]);
	cycles += 8;
	LcdTransfer(mr[x] >> 4);
}

static void Stlo(void *op2)
{
	uint8_t x;
	(void)op2;
	LcdSync();
	x = regbank | Reg1(FetchByte());
	lcdctrl = (lcdctrl & ~0x3F) | (FetchByte() & 0x3F);
	LcdTransfer(mr[x]);
	cycles += 8;
}

static void lcd_multi(int load, int even)
{
	uint8_t x, y;
	LcdSync();
	x = FetchByte(); y = FetchByte();
	lcdctrl = (lcdctrl & ~0x3F) | Im6(x, y);
	y = regbank | Rl1(x, y);
	x = regbank | Reg1(x);
	for (;;) {
		if (load) mr[x] = LcdTransfer(0); else LcdTransfer(mr[x]);
		cycles += 8;
		if (even) {
			if (load) mr[x] |= (uint8_t)(LcdTransfer(0) << 4); else LcdTransfer(mr[x] >> 4);
			if (x == y) break;
		} else {
			if (x == y) break;
			if (load) mr[x] |= (uint8_t)(LcdTransfer(0) << 4); else LcdTransfer(mr[x] >> 4);
		}
		NextReg(&x);
	}
}
static void Ldlem(void *op2) { (void)op2; lcd_multi(1, 1); }
static void Ldlom(void *op2) { (void)op2; lcd_multi(1, 0); }
static void Stlem(void *op2) { (void)op2; lcd_multi(0, 1); }
static void Stlom(void *op2) { (void)op2; lcd_multi(0, 0); }

/* ---- decode.pas ---- */
static const struct { Proc2 h; void *op2; } dtab[512] = {
#include "dtab.inc"
};

static void ExecInstr(void)
{
	uint16_t kod = FetchOpcode();
	regbank = (uint8_t)((~opcode[0] << 3) & 0x40);
	regstep = 1;
	dtab[kod].h(dtab[kod].op2);
}

/* ---- cpu.pas ---- */
static void CpuReset(void)
{
	procptr = NULL; pc = 0; ko = ki = asreg = flag = ie = 0; iemask = 0xFF; ifreg = 0;
	irqcnt[0] = irqcnt[1] = irqcnt[2] = 0; acycles = 0; CpuSleep = 0;
}

static void IntReq(int i)
{
	if ((ie & INT_enable[i]) && irqcnt[i] == 0) irqcnt[i] = -INT_LATENCY - 1;
}

static int CpuRun(void)
{
	int i;
	if (procptr) { Proc0 p = procptr; p(); procptr = NULL; }
	cycles = 0;
	if (CpuSleep) cycles += 6;
	else {
		i = 0;
		while (i < 3) {
			if (ifreg & INT_serv[i]) i = 3;
			else if (irqcnt[i] > 0) {
				ifreg |= INT_serv[i];
				Call(mr[126 - i], mr[62 - i]);
				cycles += 16;
				break;
			} else i++;
		}
		if (i == 3) ExecInstr();
		iemask = 0xFF;
	}
	for (i = 0; i < 3; i++) {
		if (irqcnt[i] < -INT_LATENCY) irqcnt[i] = -INT_LATENCY;
		else if (irqcnt[i] < 0) irqcnt[i] += cycles;
	}
	return cycles;
}

/* ---- fxrun.pas: reset and the run loop (TMainForm.OnRunTimer) ---- */
static int OnCounter, SerialCounter;

void fx_reset(void)
{
	lcdctrl = 0;
	LcdInit();
	OnCounter = 0;
	TestCounter = 0;
	IoInit();
	CpuReset();
	DoPorts();
}

void fx_run_cycles(int ms)
{
	int x;
	acycles += OscFreq * ms;
	while (acycles > 0) {
		switch (ie & 0x84) {
		case 0x80: x = 2; break;
		case 0x84: x = 4 * onrate; break;
		default: x = 1;
		}
		x *= CpuRun();
		acycles -= x;
		if ((lcdctrl & VDD2_bit) == 0 || (ie & 0x84) == 0x84) {
			OnCounter = 2 * onrate;
			ifreg &= ~INT_input[1];
		} else {
			OnCounter -= x;
			if (OnCounter < 0) {
				OnCounter += 2 * onrate;
				if (OnCounter < 0) OnCounter = 2 * onrate;
				ifreg ^= INT_input[1];
				if (ifreg & INT_input[1]) IntReq(1);
			}
		}
		SerialCounter -= x;
		while (SerialCounter < 0) { SerialCounter += SerialRate; OnSerialTick(); }
	}
}

void fx_run_ms(int ms)
{
	while (ms > 1000) { fx_run_cycles(1000); ms -= 1000; }
	fx_run_cycles(ms);
}
