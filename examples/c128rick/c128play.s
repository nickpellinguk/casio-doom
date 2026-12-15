; Shots 1-10 of the sprite puppet on a C128 (C128 mode) with a 1750 REU holding the screens (c128build.py).
;
; The REU image is a run of frames: a count of ops, the ops (dest word, length word), then the data the copy ops
; read, in order. A copy op is one REU -> C128 DMA: the REU address carries on from where the last one ended,
; so the player only sets the destination and the length. Flagged lengths:
;     $4000 | mode   screen mode for the shot: 0 hires, 1 multicolour
;     $8000 | cell   mirror: this op's dest (a cell, 0-999) is the flipped image of the given cell: its 8 bitmap
;                    bytes reversed through REV1 (hires) or REV2 (multicolour pixel pairs), screen + colour copied
; A count of $FFFF ends the image: play it again. Frames every 80 ms (12.5 fps): four 20 ms underflows of CIA 1 timer A.
;
; Memory (all RAM, bank 0, I/O in): VIC bank 2, screen RAM $8000, bitmap $A000; ops buffer $3000.

        .setcpu "6502"
BITMAP  = $A000
SCREEN  = $8000
COLRAM  = $D800
OPBUF   = $3000
REU     = $DF00
TICKS   = 19705 - 1                 ; 20 ms of the PAL phi2 clock (985248 Hz); a frame is 4 of them

zp_op   = $FA                       ; pointer into the ops buffer
zp_t    = $FC                       ; target cell pointer (scratch)
zp_s    = $FE                       ; source cell pointer (scratch)
cnt     = $02                       ; ops left in this frame (16-bit)
dst     = $04
len     = $06
cell    = $08
mode    = $0A

.segment "CODE"
        .word $1C01                 ; load address
        .word next, 10
        .byte $9E, "7181", 0        ; 10 SYS 7181
next:   .word 0

start:  sei
        lda #$3E                    ; MMU: RAM bank 0 everywhere, I/O at $D000
        sta $FF00
        lda #$7F                    ; no CIA interrupts
        sta $DC0D
        sta $DD0D
        lda $DC0D
        lda $DD0D
        lda #0
        sta $D01A                   ; no VIC interrupts
        sta $D020
        sta $D021
        sta $D015                   ; no sprites
        sta $D030                   ; 1 MHz
        lda $DD02
        ora #$03
        sta $DD02
        lda $DD00
        and #$FC
        ora #$01                    ; VIC bank 2: $8000-$BFFF
        sta $DD00
        lda #$08                    ; screen at +$0000, bitmap at +$2000
        sta $D018
        lda #$3B                    ; bitmap mode, screen on, 25 rows
        sta $D011
        lda #$C8
        sta $D016
        lda #<TICKS
        sta $DC04
        lda #>TICKS
        sta $DC05
        lda #%00010001              ; timer A: load, run continuously
        sta $DC0E

restart:
        lda #0
        sta REU+4
        sta REU+5
        sta REU+6
        sta REU+$0A                 ; both addresses count up

frame:  lda #<cnt                   ; the op count
        sta REU+2
        lda #>cnt
        sta REU+3
        lda #2
        sta REU+7
        lda #0
        sta REU+8
        lda #$91                    ; execute now, REU -> C128
        sta REU+1
        lda cnt
        and cnt+1
        cmp #$FF
        beq restart
        lda cnt                     ; no change at all this frame: nothing to fetch
        ora cnt+1
        bne :+
        jmp wait
:       lda cnt                     ; the ops: 4 x count bytes into the buffer
        asl
        sta len
        lda cnt+1
        rol
        sta len+1
        asl len
        rol len+1
        lda len
        sta REU+7
        lda len+1
        sta REU+8
        lda #<OPBUF
        sta REU+2
        sta zp_op
        lda #>OPBUF
        sta REU+3
        sta zp_op+1
        lda #$91
        sta REU+1

op:     lda cnt
        ora cnt+1
        bne :+
        jmp wait
:       lda cnt
        bne :+
        dec cnt+1
:       dec cnt
        ldy #0
        lda (zp_op),y
        sta dst
        iny
        lda (zp_op),y
        sta dst+1
        iny
        lda (zp_op),y
        sta len
        iny
        lda (zp_op),y
        sta len+1
        lda zp_op
        clc
        adc #4
        sta zp_op
        bcc :+
        inc zp_op+1
:       bit len+1
        bmi mirror
        bvs setmode
        lda dst                     ; a copy: the REU address carries on
        sta REU+2
        lda dst+1
        sta REU+3
        lda len
        sta REU+7
        lda len+1
        sta REU+8
        lda #$91
        sta REU+1
        jmp op

setmode:
        lda dst
        sta mode
        beq :+
        lda #$D8                    ; multicolour
        sta $D016
        lda #>REV2
        sta revp+2
        jmp op
:       lda #$C8
        sta $D016
        lda #>REV1
        sta revp+2
        jmp op

mirror: lda dst                     ; target cell -> zp_t (bitmap), keep screen offset in t_scr
        sta cell
        lda dst+1
        sta cell+1
        jsr cellptr
        lda zp_t
        sta t_bm
        lda zp_t+1
        sta t_bm+1
        lda cell
        sta t_sc
        lda cell+1
        sta t_sc+1
        lda len                     ; partner cell
        sta cell
        lda len+1
        and #$03
        sta cell+1
        jsr cellptr
        lda zp_t
        sta zp_s
        lda zp_t+1
        sta zp_s+1
        lda t_bm
        sta zp_t
        lda t_bm+1
        sta zp_t+1
        ldy #7
:       lda (zp_s),y
        tax
revp:   lda REV1,x                  ; self-modified: REV1 or REV2
        sta (zp_t),y
        dey
        bpl :-
        lda cell                    ; screen and colour bytes: partner -> target
        sta zp_s
        lda cell+1
        clc
        adc #>SCREEN
        sta zp_s+1
        lda t_sc
        sta zp_t
        lda t_sc+1
        clc
        adc #>SCREEN
        sta zp_t+1
        ldy #0
        lda (zp_s),y
        sta (zp_t),y
        lda zp_s+1
        clc
        adc #>(COLRAM - SCREEN)
        sta zp_s+1
        lda zp_t+1
        clc
        adc #>(COLRAM - SCREEN)
        sta zp_t+1
        lda (zp_s),y
        sta (zp_t),y
        jmp op

; cell (0-999) -> zp_t = BITMAP + row * 320 + col * 8; cell keeps its value
cellptr:
        lda cell
        sta zp_s
        lda cell+1
        sta zp_s+1
        ldx #0                      ; row = cell / 40 by subtraction
:       lda zp_s
        sec
        sbc #40
        tay
        lda zp_s+1
        sbc #0
        bcc :+
        sta zp_s+1
        sty zp_s
        inx
        bne :-
:       lda zp_s                    ; col * 8 (col < 40: fits 9 bits)
        asl
        asl
        asl
        sta zp_t
        lda #0
        rol
        sta zp_t+1
        lda zp_t
        clc
        adc rowlo,x
        sta zp_t
        lda zp_t+1
        adc rowhi,x
        sta zp_t+1
        rts

wait:   lda $DC0D                   ; next frame on the timer: 4 underflows since the last frame
        and #$01
        beq wait
        inc tick
        lda tick
        cmp #4
        bcc wait
        lda #0
        sta tick
        jmp frame

tick:   .byte 0

t_bm:   .word 0
t_sc:   .word 0
rowlo:
        .repeat 25, i
        .byte <(BITMAP + i * 320)
        .endrepeat
rowhi:
        .repeat 25, i
        .byte >(BITMAP + i * 320)
        .endrepeat

        .align 256
        .include "tables.inc"
