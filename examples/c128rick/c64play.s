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
.include "music.inc"
REU     = $DF00
OPBUF   = $8000                     ; up to 4 KB of ops (3 bytes each)
MINROOM = 5                         ; lines: less is not worth a look
OPCOST  = 35                        ; cycles an op costs beyond its bytes
LISTCOST = 150                      ; fetching a list's op headers
TABLE   = $9000                     ; the frame table: 16 bytes a frame

zp_op   = $FA
cnt     = $02                       ; ops left in the job (16-bit)
dst     = $04
len     = $06
job     = $08                       ; see DONE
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
opy     = $1E
pre     = $1F                       ; the frame whose code is already in its buffer (prebuilt)
regs    = $20                       ; (7) REU registers kept across a flip
mptr    = $28                       ; (2) the music: next tick's data
mtick   = $2A                       ; (2) and its number
mcnt    = $2C
obh     = $2D                       ; the op buffer getlist fills (page)
OPBUF2  = $B000                     ; the flip's (colour RAM ops)
MUSIC   = $9800                     ; the tune, copied here at the start (it loads under the code buffers)
DONE    = 5                         ; jobs: 1 F, 2 S, 3 X, 4 K, 5 done; 6 K(h+1) ahead, 7 that done; 8 flipped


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
        lda #<musicsrc              ; the tune to $9800 (the code buffers will cover where it loaded)
        sta tp
        lda #>musicsrc
        sta tp+1
        lda #<MUSIC
        sta dst
        lda #>MUSIC
        sta dst+1
        ldx #>(MUSICLEN + 255)
        ldy #0
:       lda (tp),y
        sta (dst),y
        iny
        bne :-
        inc tp+1
        inc dst+1
        dex
        bne :-
        ldx #24                     ; SID silent until the first tick
        lda #0
:       sta $D400,x
        dex
        bpl :-
        jsr mrestart
        lda #>OPBUF
        sta obh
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
        lda #$FF
        sta pre
        jsr newjob
        lda #1
        sta job
:       jsr step
        lda job
        cmp #DONE
        bne :-
        jsr flip
        jsr newjob
        lda #1                      ; frame 1 too from its full screen (the main loop builds it)
        sta job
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
        cmp #8
        bne :+
        jsr newjob                  ; flipped: start on the next
        jmp idle
:       cmp #7
        beq idle
        cmp #DONE
        bne bld
        php                         ; built and waiting: the code of the one after, ahead
        sei
        lda job
        cmp #DONE
        bne :+
        lda #6
        sta job
        lda #0
        sta loaded
:       plp
        jmp idle
bld:
        jsr room                    ; dlo: lines to the next sprite interrupt (if carry)
        bcc idle
        lda dlo                     ; budget = (lines - 3) * 44 cycles: x 32 + x 8 + x 4
        sec
        sbc #3
        sta bud
        lda #0
        sta bud+1
        asl bud                     ; x 4
        rol bud+1
        asl bud
        rol bud+1
        lda bud
        sta tmp
        lda bud+1
        sta tmp+1
        asl tmp                     ; x 8
        rol tmp+1
        clc
        lda bud
        adc tmp
        sta bud
        lda bud+1
        adc tmp+1
        sta bud+1
        asl tmp                     ; x 32
        rol tmp+1
        asl tmp
        rol tmp+1
        clc
        lda bud
        adc tmp
        sta bud
        lda bud+1
        adc tmp+1
        sta bud+1
more:   lda job
        cmp #DONE
        beq idle3
        cmp #7
        bcc :+
idle3:  jmp idle
:       lda loaded
        bne ops
        lda bud                     ; fetching a list
        sec
        sbc #<LISTCOST
        sta bud
        lda bud+1
        sbc #>LISTCOST
        sta bud+1
        bpl :+
        jmp idle
:       jsr fetch
        jmp more
ops:    ldy opy                     ; the ops, inline: each one's cost checked before it runs (no overrun)
oploop: lda cnt
        ora cnt+1
        beq endl
        iny
        iny
        lda (zp_op),y               ; length | under I/O
        dey
        dey
        tax
        and #$7F
        clc
        adc #OPCOST
        sta tmp
        lda bud
        sec
        sbc tmp
        sta bud
        bcs :+
        dec bud+1
        bmi stop
:       lda (zp_op),y
        sta REU+2
        iny
        lda (zp_op),y
        sta REU+3
        iny
        iny
        txa
        bmi ioop
        sta REU+7
        lda #$91
        sta REU+1
nx:     lda cnt
        bne :+
        dec cnt+1
:       dec cnt
        cpy #250
        bcc oploop
        tya
        clc
        adc zp_op
        sta zp_op
        bcc :+
        inc zp_op+1
:       ldy #0
        beq oploop
ioop:   jsr io_do
        jmp nx
stop:   sty opy
        jmp idle
endl:   sty opy
        jsr endlist
        jmp more

nmi:    rti

; ---- the vertical blank: flip when the next frame is built and this one has shown 4 times; start the screen
vbl:    pha
        txa
        pha
        tya
        pha
        lda #1
        sta $D019
        jsr mplay                   ; the music first: a steady 50 Hz
        inc shown
        lda job
        cmp #DONE
        bcc :+
        cmp #8
        beq :+
        lda shown
        cmp #4
        bcc :+
        jsr flip
        lda #8                      ; the main loop starts the next
        sta job
:       jsr setup                   ; frame g's setup: its first interrupt (and nextirq)
        pla
        tay
        pla
        tax
        pla
        rti

setup:  lda g
        and #3
        asl
        tax
        lda codebufs,x
        sta sj+1
        lda codebufs+1,x
        sta sj+2
sj:     jmp $FFFF

codebufs: .word $1000, $1A00, $2400, $2E00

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
        cmp #MINROOM
        rts
neg:    cmp #$FF
        bne neg2
        lda dlo                     ; -256 <= d < 0: d + 312 = dlo + 56
        clc
        adc #56
        bcs big
        sta dlo
        cmp #MINROOM
        rts
neg2:   lda dlo                     ; d < -256: d + 312 = dlo - 200
        sec
        sbc #200
        sta dlo
        cmp #MINROOM
        rts
big:    lda #255
        sta dlo
        sec
        rts

; ---- flip: frame h goes on screen (its colour RAM ops now), and the next one starts building
flip:   ldx h
        stx g
        lda shown                   ; 4 refreshes a frame on average: a late frame's extra ones come off
        sec                         ; the next (it shows for 3), keeping to 12.5 frames a second
        sbc #4
        cmp #13
        bcc :+
        lda #12                     ; (at most 12 behind: a second's slip, about)
:       sta shown
        lda g
        and #1
        tax
        lda $DD00
        and #$FC
        ora banksel,x
        sta $DD00
        ldx #6                      ; the REU registers, for a build in progress
:       lda REU+2,x
        sta regs,x
        dex
        bpl :-
        lda len                     ; (getlist's too: the flip can come in the middle of one)
        pha
        lda len+1
        pha
        lda cnt
        pha
        lda cnt+1
        pha
        lda zp_op
        pha
        lda zp_op+1
        pha
        lda opy
        pha
        lda tp
        pha
        lda tp+1
        pha
        jsr tableptr
        lda #>OPBUF2                ; its own op buffer: a build may be part way through OPBUF
        sta obh
        ldy #6                      ; C list
        jsr runlist_sync
        lda #>OPBUF
        sta obh
        ldy #9
        lda (tp),y
        sta first
        pla
        sta tp+1
        pla
        sta tp
        pla
        sta opy
        pla
        sta zp_op+1
        pla
        sta zp_op
        pla
        sta cnt+1
        pla
        sta cnt
        pla
        sta len+1
        pla
        sta len
        ldx #6
:       lda regs,x
        sta REU+2,x
        dex
        bpl :-
        rts

; start building h = g + 1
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
        lda #2                      ; (job 1, the full screen, only at the start)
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

; one step of the build (no budget): fetch the job's list, or do one op, or finish the list
step:   lda loaded
        bne :+
        jmp fetch
:       lda cnt
        ora cnt+1
        beq endlist
        jmp fastop
endlist:
        lda #0
        sta loaded
nextjob:                            ; (the vertical blank may flip meanwhile: job 8 stays)
        php
        sei
        lda job
        cmp #8
        beq nj9
        cmp #6
        bne :+
        lda h                       ; K(h+1) is in
        jsr hnext
        sta pre
        lda #7
        sta job
        bne nj9
:       inc job
        lda job
        cmp #4
        bne nj9
        lda pre                     ; K(h) already there?
        cmp h
        bne nj9
        inc job
        lda #$FF                    ; used: a loop later that buffer holds other code
        sta pre
nj9:    plp
        rts

hnext:  clc                         ; A + 1, wrapping
        adc #1
        cmp #NFRAMES
        bcc :+
        lda #0
:       rts

; the job's list into OPBUF: job 1 F(h) (start only), 2 S(h), 3 X(h); empty: next job
fetch:  lda job
        cmp #6
        bne :+
        lda h                       ; K(h+1)
        jsr hnext
        jsr tpa
        ldy #13
        bne fl
:       lda h
        jsr tpa
        ldx job
        ldy listoff-1,x
fl:     jsr getlist                 ; carry clear: empty
        bcs :+
        jmp nextjob
:       lda #1
        sta loaded
        rts

listoff: .byte 10, 0, 3, 13           ; F, S, X, K in a frame's table entry

; list REU address at (tp),y (3 bytes, 0 = none) -> count and its ops (3 bytes each) into OPBUF;
; the REU address is left at the data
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
        lda cnt                     ; ops: 3 x count bytes
        asl
        sta len
        lda cnt+1
        rol
        sta len+1
        lda len
        clc
        adc cnt
        sta REU+7
        lda len+1
        adc cnt+1
        sta REU+8
        lda #0                      ; ops to the page in obh (OPBUF, or OPBUF2 for the flip's colour list)
        sta REU+2
        sta zp_op
        lda obh
        sta REU+3
        sta zp_op+1
        lda #$91
        sta REU+1
        lda #0
        sta REU+8                   ; every op is under 128 bytes
        sta opy
        sec
        rts

; the list at (tp),y, all of it now (colour RAM at a flip)
runlist_sync:
        jsr getlist
        bcc done
:       lda cnt
        ora cnt+1
        beq done
        jsr fastop
        jmp :-
done:   rts

; one op: destination (absolute, the build knew the bank) and length; bit 7 of the length:
; the destination is RAM under I/O ($D000-$DFFF of the $C000 bank)
fastop: ldy opy
        lda (zp_op),y
        sta REU+2
        iny
        lda (zp_op),y
        sta REU+3
        iny
        lda (zp_op),y
        iny
        sty opy
        tax
        bmi fio
        sta REU+7
        lda #$91
        sta REU+1
next:   lda cnt
        bne :+
        dec cnt+1
:       dec cnt
        lda opy                     ; keep y in reach: move the pointer on
        cmp #250
        bcc :++
        clc
        adc zp_op
        sta zp_op
        bcc :+
        inc zp_op+1
:       lda #0
        sta opy
:       rts
fio:    jsr io_do
        jmp next
io_do:  and #$7F
        sta REU+7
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

; ---- the music: one tick per refresh; a tick is a count and (register, value) pairs
mplay:  ldy #0
        lda (mptr),y
        beq mdone
        sta mcnt
:       iny
        lda (mptr),y
        tax
        iny
        lda (mptr),y
        sta $D400,x
        dec mcnt
        bne :-
mdone:  iny                         ; past this tick
        tya
        clc
        adc mptr
        sta mptr
        bcc :+
        inc mptr+1
:       inc mtick
        bne :+
        inc mtick+1
:       lda mtick
        cmp #<MUSICTICKS
        bne :+
        lda mtick+1
        cmp #>MUSICTICKS
        bne :+
mrestart:
        lda #<MUSIC
        sta mptr
        lda #>MUSIC
        sta mptr+1
        lda #0
        sta mtick
        sta mtick+1
:       rts

musicsrc:
        .include "musicdata.inc"
