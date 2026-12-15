; The full-fat Rick on a C64 with a 1 MB REU (1764/1750 type registers at $DF00), from c64build.py's image.
;
; Two VIC banks ($4000, $C000: screen +$0000, sprites +$0400, bitmap +$2000) and two code buffers ($1000, $2800)
; alternate: frame g shows from bank g&1 while g+1 is built in the other. Frame g's own code (in its buffer)
; runs the sprite multiplexing by raster interrupts and ends each screen with an interrupt at line 251 here.
; In the vertical blank the player copies (REU DMA) what the hidden frame needs, op by op, stopping before the
; next screen's first sprite interrupt; when it is all there and the frame has shown 4 times (80 ms), it flips.
; An op is dest, length (+ $8000 bank-relative, + $4000 code-buffer relative); the REU address carries on.
; Sprite shapes the $C000 bank keeps under the I/O area ($D000-$DFFF) are copied with I/O switched out, the
; transfer started by the REU's $FF00 trigger.

        .setcpu "6502"
        .include "frames.inc"
REU     = $DF00
OPBUF   = $8000                     ; up to 4 KB of ops
TABLE   = $9000                     ; the frame table: 16 bytes a frame

zp_op   = $FA
cnt     = $02                       ; ops left in the job (16-bit)
dst     = $04
len     = $06
job     = $08                       ; 0 idle, 1 S(g-1), 2 S(g), 3 X(g), 4 done
g       = $09                       ; frame shown
h       = $0A                       ; frame being built (g+1, wrapping)
shown   = $0B                       ; screens shown of frame g
first   = $0C                       ; first interrupt line of the screen to come
tp      = $0D                       ; pointer into the table (2)
bankhi  = $0F                       ; hidden bank's high byte
codehi  = $10                       ; hidden code buffer's high byte
loaded  = $11                       ; job's op list fetched
nextirq = $12                       ; the line of the next raster interrupt (the frames' code keeps it)
rhi     = $13
dlo     = $14
bud     = $15                       ; DMA budget (2)
tmp     = $17                       ; (2)
tmp2    = $19                       ; (2)
rel     = $1B

.segment "CODE"
        .word $0801
        .word bnext, 10
        .byte $9E, "2061", 0        ; 10 SYS 2061
bnext:  .word 0
        jmp start                   ; $080D
        jmp vbl                     ; $0810: the frames' code ends each screen here
        .assert * = $0813, error, "vbl entry must be at $0810"

start:  sei
        lda #$7F
        sta $DC0D
        sta $DD0D
        lda $DC0D
        lda $DD0D
        lda #$35                    ; RAM, I/O; no BASIC, no KERNAL
        sta $01
        lda #<nmi
        sta $FFFA
        lda #>nmi
        sta $FFFB
        lda #0
        sta $D020
        sta $D015
        ; the frame table into RAM
        lda #<TABLE
        sta REU+2
        lda #>TABLE
        sta REU+3
        lda #0
        sta REU+4
        sta REU+5
        sta REU+6
        sta REU+$0A
        lda #<(NFRAMES * 16)
        sta REU+7
        lda #>(NFRAMES * 16)
        sta REU+8
        lda #$91
        sta REU+1
        ; frame 0 built in full, synchronously, then shown
        lda #$FF                    ; g = -1, so h = 0
        sta g
        jsr newjob
:       jsr step
        lda job
        cmp #4
        bne :-
        jsr flip
        lda #<vbl
        sta $FFFE
        lda #>vbl
        sta $FFFF
        lda #251
        sta $D012
        sta nextirq
        lda #$3B
        sta $D011
        lda #1
        sta $D01A                   ; raster interrupts
        lda #$01
        sta $D019
        cli
idle:   lda job                     ; build the next frame whenever the raster leaves room
        cmp #4
        beq idle
        jsr room                    ; dlo: lines to the next sprite interrupt (if carry)
        bcc idle
        lda dlo                     ; budget = (lines - 6) * 56 bytes of DMA and overhead
        sec
        sbc #6
        sta bud
        lda #0
        sta bud+1
        ldx #4                      ; x 16
:       asl bud
        rol bud+1
        dex
        bne :-
        lda bud                     ; x 16 + x 32 + x 8 = x 56
        sta tmp
        lda bud+1
        sta tmp+1
        asl tmp
        rol tmp+1
        lda bud+1
        lsr
        sta tmp2+1
        lda bud
        ror
        sta tmp2
        clc
        lda tmp
        adc tmp2
        sta tmp
        lda tmp+1
        adc tmp2+1
        sta tmp+1
        clc
        lda bud
        adc tmp
        sta bud
        lda bud+1
        adc tmp+1
        sta bud+1
more:   lda #80                     ; an op's own cost: 80 + its length
        sta len
        lda #0
        sta len+1
        jsr step
        lda job
        cmp #4
        beq idle
        lda bud                     ; budget -= 80 + len
        sec
        sbc len
        sta bud
        lda bud+1
        sbc len+1
        sta bud+1
        lda bud
        sec
        sbc #80
        sta bud
        lda bud+1
        sbc #0
        sta bud+1
        bpl more
        jmp idle

nmi:    rti

; ---- the vertical blank: flip when the next frame is built and this one has shown 4 times; start the screen
vbl:    pha
        txa
        pha
        tya
        pha
        lda #1
        sta $D019
        inc shown
        lda job
        cmp #4
        bne :+
        lda shown
        cmp #4
        bcc :+
        jsr flip
:       jsr setup                   ; frame g's setup: its first interrupt (and nextirq)
        pla
        tay
        pla
        tax
        pla
        rti

setup:  lda g
        and #1
        bne :+
        jmp $1000
:       jmp $2800

; carry set if the next sprite interrupt is more than 12 lines off: room for one op (at most ~9 lines of DMA)
room:   lda $D011                   ; raster high bit
        asl
        lda #0
        rol
        sta rhi
        lda nextirq                 ; d = nextirq - raster
        sec
        sbc $D012
        sta dlo
        lda #0
        sbc rhi
        bmi neg
        lda dlo                     ; 0 <= d <= 251
        cmp #13
        rts
neg:    cmp #$FF
        bne neg2
        lda dlo                     ; -256 <= d < 0: d + 312 = dlo + 56
        clc
        adc #56
        bcs big
        sta dlo
        cmp #13
        rts
neg2:   lda dlo                     ; d < -256: d + 312 = dlo - 200
        sec
        sbc #200
        sta dlo
        cmp #13
        rts
big:    lda #255
        sta dlo
        sec
        rts

; ---- flip: frame h goes on screen (its colour RAM ops now), and the next one starts building
flip:   lda h
        sta g
        lda #0
        sta shown
        jsr tableptr                ; tp -> h's entry
        lda g
        and #1
        tax
        lda $DD00
        and #$FC
        ora banksel,x
        sta $DD00
        ldy #6                      ; C list
        jsr runlist_sync
        ldy #9
        lda (tp),y
        sta first
        ; fall through: start building h = g + 1
newjob: lda g
        clc
        adc #1
        cmp #NFRAMES
        bcc :+
        lda #0
:       sta h
        and #1
        tax
        lda bankhis,x
        sta bankhi
        lda codehis,x
        sta codehi
        lda #1
        sta job
        lda #0
        sta loaded
        rts

banksel: .byte $02, $00             ; $DD00 bits: bank 1 ($4000), bank 3 ($C000)
bankhis: .byte $40, $C0
codehis: .byte $10, $28

; tp = TABLE + h * 16 (A = frame)
tableptr:
        lda h
tpa:    sta tp
        lda #0
        sta tp+1
        ldx #4
:       asl tp
        rol tp+1
        dex
        bne :-
        lda tp+1
        clc
        adc #>TABLE
        sta tp+1
        rts

; one step of the build: fetch the job's op list, or do one op; next job when a list is done
step:   lda loaded
        bne doop
        ; which list: job 1 S(h-1), 2 S(h), 3 X(h)
        lda job
        cmp #1
        bne :+
        lda h                       ; h - 1, wrapping
        sec
        sbc #1
        bcs s1
        lda #NFRAMES - 1
s1:     jsr tpa
        ldy #0
        jmp fetch
:       lda h
        jsr tpa
        ldy #0
        lda job
        cmp #2
        beq fetch
        ldy #3
fetch:  jsr getlist                 ; carry clear: empty
        bcs :+
        inc job
        rts
:       lda #1
        sta loaded
        rts
doop:   lda cnt
        ora cnt+1
        bne :+
        lda #0
        sta loaded
        inc job
        rts
:       jmp oneop

; list REU address at (tp),y (3 bytes, 0 = none) -> count and ops into OPBUF; REU address left at the data
getlist:
        lda (tp),y
        sta REU+4
        iny
        ora (tp),y
        sta cnt
        lda (tp),y
        sta REU+5
        iny
        lda (tp),y
        sta REU+6
        ora cnt
        bne :+
        clc
        rts
:       lda #<cnt
        sta REU+2
        lda #>cnt
        sta REU+3
        lda #2
        sta REU+7
        lda #0
        sta REU+8
        lda #$91
        sta REU+1
        lda cnt                     ; ops: 4 x count bytes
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
        sec
        rts

; the list at (tp),y, all of it now (colour RAM at a flip)
runlist_sync:
        jsr getlist
        bcc done
:       lda cnt
        ora cnt+1
        beq done
        jsr oneop
        jmp :-
done:   rts

; one op from OPBUF: REU -> dest
oneop:  lda cnt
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
:       lda #0
        sta rel
        lda len+1
        bpl :+
        dec rel                     ; bank-relative (only these can be RAM under I/O)
        and #$3F
        sta len+1
        lda dst+1
        clc
        adc bankhi
        sta dst+1
        jmp go
:       and #$40
        beq go
        lda len+1                   ; code-buffer relative
        and #$3F
        sta len+1
        lda dst+1
        clc
        adc codehi
        sta dst+1
go:     lda dst
        sta REU+2
        lda dst+1
        sta REU+3
        lda len
        sta REU+7
        lda len+1
        sta REU+8
        lda dst+1
        cmp #$D0
        bcc plain
        cmp #$E0
        bcs plain
        lda rel                     ; $D000-$DFFF of the $C000 bank: RAM under I/O
        beq plain                   ; (absolute $D8xx is colour RAM: plain I/O write)
        lda #$81                    ; armed: starts on a write to $FF00
        sta REU+1
        php
        sei                         ; no interrupt while I/O is out
        lda #$34
        sta $01
        lda $FF00                   ; the bitmap byte there, written back unchanged
        sta $FF00
        lda #$35
        sta $01
        plp
        rts
plain:  lda #$91
        sta REU+1
        rts
