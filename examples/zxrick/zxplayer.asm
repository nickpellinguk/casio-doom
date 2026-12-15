; Rick on the 128K Spectrum: 8x8 VQ player (built by zxz80.py; assemble with pasmo).
;
; Memory while playing:
;   $4000-$5AFF  screen (bank 5)
;   $5B00-$75FF  BASE: the shot's base screen, cell order (768 cells x 8 bytes), then 768 attributes
;   $7600-$7CFF  packed data;  $7D00-$7D70 the stack; $7D7D jp irq; $7E00-$7F00 the IM 2 vector table
;   $8000-$83FF  this code and the script (bank 2: uncontended, so it runs at full speed)
;   $8400-...    BUF: the current chunk of frame stream, unpacked; then the music, then packed data
;   $C000-$FFFF  bank 0: the codebook (2048 blocks x 8 bytes) - other banks hold packed data, paged in to unpack
;
; Frame stream, 16-bit little-endian words, a cell counter running 0..767:
;   %0 sss iii iiiiiiii   skip s cells, then codebook block i, black ink on white   (attr 56)
;   %1 sss iii iiiiiiii   ... blue ink on white                                      (attr 57)
;   %01 kkkkkk kkkkkkkk   skip k cells, then put back the base cell
;   %11000000 kkkkkkkk    skip k cells
;   $FFFF                 end of frame
; Script entries: 1, bank, addr: unpack a base screen and draw it;  2, bank, addr, frames: unpack a chunk of
; stream and play its frames;  0: back to the start.

BASE    equ $5B00
BATTR   equ BASE + 6144
BUF     equ $8400
BOOK    equ $C000
TICKS   equ 4                   ; 50 Hz / 4 = 12.5 fps
        include "zxplayer_music.inc"   ; MUSIC: the AY register stream, MTICKS interrupts long

        org $8000

start:  di
        ld sp, $7D70
        ld hl, $7E00            ; IM 2 table: 257 x $7D -> handler at $7D7D
        ld de, $7E01
        ld bc, 256
        ld (hl), $7D
        ldir
        ld a, $7E
        ld i, a
        im 2
        xor a
        out ($FE), a            ; black border
        ld (tick), a
        ei

script_start:
        ld ix, script
next:   ld a, (ix+0)
        or a
        jr z, script_start
        dec a
        jr nz, chunk
        ld a, (ix+1)            ; base screen
        call page
        ld l, (ix+2)
        ld h, (ix+3)
        ld de, BASE
        call unlz
        call drawbase
        ld de, 4
        add ix, de
        jr next

chunk:  ld a, (ix+1)
        call page
        ld l, (ix+2)
        ld h, (ix+3)
        ld de, BUF
        call unlz
        xor a                   ; the codebook back at $C000
        call page
        ld b, (ix+4)
        ld hl, BUF
frames: push bc
        call wait
        call doframe
framedone:
        pop bc
        djnz frames
        ld de, 5
        add ix, de
        jr next

page:   or $10                  ; 48 BASIC ROM, normal screen
        push bc
        ld bc, $7FFD
        out (c), a
        pop bc
        ret

wait:   ld a, (tick)            ; until TICKS interrupts since the last frame
        sub TICKS
        jr c, wait
        ld (tick), a
        ret

; --- one frame: HL = its stream, left just past it
doframe:
        ld bc, 0                ; cell
fl:     ld e, (hl)
        inc hl
        ld d, (hl)
        inc hl
        ld a, d
        cp $FF
        ret z
        and $C0
        cp $C0
        jr z, lskip
        cp $40
        jr z, restore
        push hl                 ; codebook block
        ld a, d
        rrca
        rrca
        rrca
        and 7
        add a, c
        ld c, a
        jr nc, fl1
        inc b
fl1:    ld a, d
        rlca
        and 1
        add a, 56
        ld (attrv), a
        ld a, d
        and 7
        ld h, a
        ld l, e
        add hl, hl
        add hl, hl
        add hl, hl
        ld a, h
        or BOOK / 256
        ld h, a
        call blit
        ld a, (attrv)
        call setattr
        pop hl
        inc bc
        jr fl

lskip:  ld a, e
        add a, c
        ld c, a
        jr nc, fl
        inc b
        jr fl

restore:
        push hl
        ld a, d
        and $3F
        ld h, a
        ld l, e
        add hl, bc
        ld b, h
        ld c, l
        add hl, hl
        add hl, hl
        add hl, hl
        ld de, BASE
        add hl, de
        call blit
        ld hl, BATTR
        add hl, bc
        ld a, (hl)
        call setattr
        pop hl
        inc bc
        jr fl

; --- 8 bytes from HL to cell BC's pixel rows
blit:   ld a, b
        add a, a
        add a, a
        add a, a
        or $40
        ld d, a
        ld e, c
        rept 7
        ld a, (hl)
        ld (de), a
        inc l                   ; sources are 8-byte aligned
        inc d
        endm
        ld a, (hl)
        ld (de), a
        ret

setattr:
        ld hl, $5800
        add hl, bc
        ld (hl), a
        ret

drawbase:
        ld bc, 0
        ld hl, BASE
db1:    push hl
        call blit
        pop hl
        ld de, 8
        add hl, de
        inc bc
        ld a, b
        cp 3
        jr nz, db1
        ld hl, BATTR
        ld de, $5800
        ld bc, 768
        ldir
        ret

; --- LZ unpack (lzpack.py) from HL to DE
unlz:   ld a, (hl)
        inc hl
        cp $80
        jr nc, lzm
        ld c, a
        ld b, 0
        inc bc
        ldir
        jr unlz
lzm:    sub $80
        ret z
        add a, 2
        ld c, a
        ld b, 0
        ld a, (hl)
        inc hl
        push hl
        ld h, (hl)
        ld l, a
        push de
        ex de, hl
        or a
        sbc hl, de
        pop de
        ldir
        pop hl
        inc hl
        jr unlz

tick:   defb 0
attrv:  defb 0

script:
        include "zxplayer_script.inc"


; --- the interrupt (IM 2 jumps here from $7D7D): the frame tick, then one step of the music:
; a 14-bit mask of the AY registers that change, then their values; it loops after MTICKS steps
irq:    push af
        push bc
        push de
        push hl
        ld hl, tick
        inc (hl)
        ld hl, (mptr)
        ld e, (hl)
        inc hl
        ld d, (hl)
        inc hl
        xor a                   ; register 0..13
mloop:  srl d
        rr e
        jr nc, mskip
        ld bc, $FFFD
        out (c), a              ; select
        ld b, $BF
        push af
        ld a, (hl)
        out (c), a              ; write
        pop af
        inc hl
mskip:  inc a
        cp 14
        jr nz, mloop
        ld (mptr), hl
        ld hl, (mcount)
        dec hl
        ld a, h
        or l
        jr nz, mok
        ld hl, MUSIC
        ld (mptr), hl
        ld hl, MTICKS
mok:    ld (mcount), hl
        pop hl
        pop de
        pop bc
        pop af
        ei
        reti

mptr:   defw MUSIC
mcount: defw MTICKS
code_end:
