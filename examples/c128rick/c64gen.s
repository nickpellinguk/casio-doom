; c64gen.s: frame code from its script (see c64gen.py), on the C64, for the loader.
; In:  gsp = script, gop = output buffer, gorg = the address the code will run at, gbank = $43 or $C3
;      (the sprite pointers' page in the frame's VIC bank). jsr gen. Out: gop past the last byte.
VBLENT  = $0810                     ; the player's vertical-blank entry
NEXTIRQ = $12
VBLANK  = 251
gsp     = $E0                       ; (2) script
gop     = $E2                       ; (2) output
gorg    = $E4                       ; (2) where the code runs
gbank   = $E6
ginch   = $E7                       ; in an interrupt (not the setup)
gplo    = $E8                       ; (2) the link's lda #<next, to patch
gphi    = $EA                       ; (2) and its lda #>next
gjp     = $EC                       ; (2) the pending jmp, to patch (hi 0: none)
gdel    = $EE                       ; (2) gorg - output start: pc = gop + gdel

        .export gen
gen:    sec                         ; gdel = gorg - gop
        lda gorg
        sbc gop
        sta gdel
        lda gorg+1
        sbc gop+1
        sta gdel+1
        lda #0
        sta ginch
        sta gjp+1
gloop:  jsr gnext
        cmp #$40
        bcs gtok
        tax                         ; a write: lda #v / sta reg
        lda #$A9
        jsr gput
        jsr gnext
        jsr gput
        lda #$8D
        jsr gput
        cpx #$30
        bcs :+
        txa
        jsr gput
        lda #$D0
        jsr gput
        jmp gloop
:       txa                         ; sprite pointer: bank + $3F8 + k
        clc
        adc #$F8 - $30
        jsr gput
        lda gbank
        jsr gput
        jmp gloop
gtok:   bne :+
        jsr gnext                   ; $40: wait for line L
        pha
        ldx #0
        jsr gwait1
        pla
        jsr gput
        lda #$90
        jsr gput
        lda #$F9
        jsr gput
        jmp gloop
:       cmp #$41
        bne gend
        jsr gnext                   ; $41: the next interrupt at L
        pha
        jsr gack
        pla
        pha
        jsr glink
        pla
        ldx ginch
        beq :+
        jsr gendch
        jmp :++
:       lda #$60                    ; (the setup: rts)
        jsr gput
:       jsr gpc                     ; patch the link (and a pending jmp) to here
        ldy #0
        txa
        sta (gplo),y
        lda gpc1
        sta (gphi),y
        lda ginch
        beq :+
        lda gjp+1
        beq :+
        txa
        sta (gjp),y
        iny
        lda gpc1
        sta (gjp),y
        lda #0
        sta gjp+1
:       lda #$48                    ; pha
        jsr gput
        lda #1
        sta ginch
        jmp gloop
gend:   jsr gack                    ; $42: on to the vertical blank
        lda #VBLANK
        jsr glink
        ldy #0
        lda #<VBLENT
        sta (gplo),y
        lda #>VBLENT
        sta (gphi),y
        lda ginch
        beq :+
        lda #VBLANK
        jsr gendch
        ldy #0
        lda #<VBLENT
        sta (gjp),y
        iny
        lda #>VBLENT
        sta (gjp),y
        rts
:       lda #$60
        jmp gput

gack:   lda ginch                   ; in an interrupt: lda #1 / sta $D019
        beq gack9
        ldx #4
gack1:  lda gtack,x
        jsr gput
        dex
        bpl gack1
gack9:  rts
gtack:  .byte $D0, $19, $8D, $01, $A9   ; (backwards)

glink:  pha                         ; lda #<n / sta $FFFE / lda #>n / sta $FFFF / lda #L / sta $D012 / sta NEXTIRQ
        lda #$A9
        jsr gput
        lda gop
        sta gplo
        lda gop+1
        sta gplo+1
        lda #0
        jsr gput
        lda #$8D
        jsr gput
        lda #$FE
        jsr gput
        lda #$FF
        jsr gput
        lda #$A9
        jsr gput
        lda gop
        sta gphi
        lda gop+1
        sta gphi+1
        lda #0
        jsr gput
        lda #$8D
        jsr gput
        lda #$FF
        jsr gput
        jsr gput
        lda #$A9
        jsr gput
        pla
        jsr gput
        lda #$8D
        jsr gput
        lda #$12
        jsr gput
        lda #$D0
        jsr gput
        lda #$85
        jsr gput
        lda #NEXTIRQ
        jmp gput

gendch: pha                         ; lda $D012 / cmp #L / bcc +4 / pla / jmp ? / pla / rti
        ldx #0
        jsr gwait1
        pla
        jsr gput
        lda #$90
        jsr gput
        lda #4
        jsr gput
        lda #$68
        jsr gput
        lda #$4C
        jsr gput
        lda gop
        sta gjp
        lda gop+1
        sta gjp+1
        lda #0
        jsr gput
        jsr gput
        lda #$68
        jsr gput
        lda #$40
        jmp gput

gwait1: lda #$AD                    ; lda $D012 / cmp #
        jsr gput
        lda #$12
        jsr gput
        lda #$D0
        jsr gput
        lda #$C9
        jmp gput

gpc:    clc                         ; X = pc lo, gpc1 = pc hi
        lda gop
        adc gdel
        tax
        lda gop+1
        adc gdel+1
        sta gpc1
        rts
gpc1:   .byte 0

gnext:  ldy #0                      ; the next script byte
        lda (gsp),y
        inc gsp
        bne :+
        inc gsp+1
:       rts

gput:   ldy #0                      ; one byte out
        sta (gop),y
        inc gop
        bne :+
        inc gop+1
:       rts
