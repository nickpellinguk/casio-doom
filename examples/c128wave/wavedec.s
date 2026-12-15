; Binary (GF(2)) wavelet decoder: 4-grey 160x200 multicolour bitmap, C64 mode (C128 after GO 64).
; Stream (see wave.py): two bit-planes, each: LL 20x25 raw bits, then 9 detail bands (coarsest first) as
; quadtrees: node bit 0 = all zero, 1 = four children; a 1x1 node's bit is the coefficient.
; Each plane: coefficients (one byte each) into COEF, XOR-Haar lifting undone, packed into the bitmap:
; plane 0 -> high bit of each fat pixel, plane 1 -> low bit. Colours: 00 black, 01 dark grey (screen high
; nybble), 11 grey (colour RAM), 10 light grey (screen low nybble) - the Gray code order of the four levels.

COEF    = $4000                 ; 160 x 200 bytes, to $BCFF (BASIC ROM switched out)
SCREEN  = $C000                 ; VIC bank 3
BITMAP  = $E000                 ; under the KERNAL (switched out)

bitptr  = $02                   ; zero page
bitbuf  = $04
bitcnt  = $05
qy      = $06
qx      = $07
qs      = $08
by0     = $09
bx0     = $0a
bh      = $0b
bw      = $0c
ptr     = $0d
ptr2    = $0f
cx      = $11
half    = $12
lim     = $13
plane   = $14
lev     = $15
acc     = $16
cnt     = $17
band    = $18

        .segment "LOADADDR"
        .word $0801
        .segment "EXEHDR"
        .word next, 10
        .byte $9e, "2061", 0
next:   .word 0

        .segment "CODE"
.export start, done
start:  sei
        lda #$35                ; RAM everywhere but I/O
        sta $01
        lda #0
        sta $d020
        sta $d021
        lda $dd00               ; VIC bank 3 ($c000)
        and #$fc
        sta $dd00
        lda #$08                ; screen $c000, bitmap $e000
        sta $d018
        lda #$3b                ; bitmap mode, screen on
        sta $d011
        lda #$18                ; multicolour
        sta $d016
        ; screen: dark grey (11) high, light grey (15) low; colour RAM grey (12)
        ldx #0
@col:   lda #$bf
        sta SCREEN,x
        sta SCREEN+$100,x
        sta SCREEN+$200,x
        sta SCREEN+$2e8,x
        lda #$0c
        sta $d800,x
        sta $d900,x
        sta $da00,x
        sta $dae8,x
        inx
        bne @col
        ; clear the bitmap ($e000-$ff3f), leaving the vectors at $fffa alone
        lda #<BITMAP
        sta ptr
        lda #>BITMAP
        sta ptr+1
        ldx #31
        jsr clear
        lda #0
        ldy #$3f
@bl:    sta $ff00,y
        dey
        bpl @bl
        jsr tables
        lda #<stream
        sta bitptr
        lda #>stream
        sta bitptr+1
        lda #0
        sta bitcnt
        sta plane
@plane: lda #<COEF
        sta ptr
        lda #>COEF
        sta ptr+1
        ldx #125                ; 32000 bytes
        jsr clear
        jsr decode_bands
        jsr unlift
        jsr pack
        inc plane
        lda plane
        cmp #2
        bne @plane
done:   jmp done

; clear X pages from ptr
clear:  lda #0
        ldy #0
@c:     sta (ptr),y
        iny
        bne @c
        inc ptr+1
        dex
        bne @c
        rts

; row tables: COEF + y*160, BITMAP + (y>>3)*320 + (y&7)
tables: lda #<COEF
        sta ptr
        lda #>COEF
        sta ptr+1
        lda #<BITMAP
        sta ptr2
        lda #>BITMAP
        sta ptr2+1
        ldx #0
@t:     lda ptr
        sta rowlo,x
        clc
        adc #160
        sta ptr
        lda ptr+1
        sta rowhi,x
        adc #0
        sta ptr+1
        txa
        and #7
        ora ptr2
        sta bmlo,x
        lda ptr2+1
        sta bmhi,x
        txa
        and #7
        cmp #7
        bne @n
        lda ptr2                ; next character row: +320
        clc
        adc #<320
        sta ptr2
        lda ptr2+1
        adc #>320
        sta ptr2+1
@n:     inx
        cpx #200
        bne @t
        rts

; one bit from the stream -> carry
getbit: dec bitcnt
        bpl @have
        ldy #0
        lda (bitptr),y
        sta bitbuf
        inc bitptr
        bne @s
        inc bitptr+1
@s:     lda #7
        sta bitcnt
@have:  asl bitbuf
        rts

; coef[by0+qy][bx0+qx] = 1
setone: lda qy
        clc
        adc by0
        tax
        lda qx
        clc
        adc bx0
        clc
        adc rowlo,x
        sta ptr
        lda rowhi,x
        adc #0
        sta ptr+1
        ldy #0
        lda #1
        sta (ptr),y
        rts

decode_bands:
        ; LL: 25 rows x 20, raw
        lda #0
        sta by0
        sta bx0
        sta qy
@lly:   lda #0
        sta qx
@llx:   jsr getbit
        bcc @ll0
        jsr setone
@ll0:   inc qx
        lda qx
        cmp #20
        bne @llx
        inc qy
        lda qy
        cmp #25
        bne @lly
        ; the nine detail bands
        lda #0
        sta band
@b:     ldx band
        lda tby0,x
        sta by0
        lda tbx0,x
        sta bx0
        lda tbh,x
        sta bh
        lda tbw,x
        sta bw
        lda tbs,x
        sta qs
        lda #0
        sta qy
        sta qx
        jsr qt
        inc band
        lda band
        cmp #9
        bne @b
        rts

; quadtree node (qy, qx, qs) in the current band; keeps qy, qx, qs
qt:     lda qy
        cmp bh
        bcs @ret
        lda qx
        cmp bw
        bcs @ret
        lda qs
        cmp #1
        bne @inner
        jsr getbit
        bcc @ret
        jmp setone
@inner: jsr getbit
        bcc @ret
        lda qs
        pha
        lda qx
        pha
        lda qy
        pha
        lsr qs
        jsr qt                  ; (y, x)
        lda qx
        clc
        adc qs
        sta qx
        jsr qt                  ; (y, x+h)
        lda qx
        sec
        sbc qs
        sta qx
        lda qy
        clc
        adc qs
        sta qy
        jsr qt                  ; (y+h, x)
        lda qx
        clc
        adc qs
        sta qx
        jsr qt                  ; (y+h, x+h)
        pla
        sta qy
        pla
        sta qx
        pla
        sta qs
@ret:   rts

; undo the lifting, coarsest level first: per level, columns then rows
unlift: lda #2
        sta lev
@lv:    ldx lev
        lda levh,x
        sta bh                  ; h
        lsr
        sta half
        lda levw,x
        sta bw                  ; w
        ; columns: x = 0..w-1
        lda #0
        sta cx
@colx:  ldx #0                  ; gather column into tmp
@g:     lda rowlo,x
        sta ptr
        lda rowhi,x
        sta ptr+1
        ldy cx
        lda (ptr),y
        sta tmp,x
        inx
        cpx bh
        bne @g
        ldx #0                  ; scatter: y = 2i <- tmp[i], 2i+1 <- tmp[i] ^ tmp[i+h/2]
        stx cnt                 ; cnt = i
@sc:    lda rowlo,x
        sta ptr
        lda rowhi,x
        sta ptr+1
        ldy cnt
        lda tmp,y
        ldy cx
        sta (ptr),y
        sta acc
        inx
        lda rowlo,x
        sta ptr
        lda rowhi,x
        sta ptr+1
        lda cnt
        clc
        adc half
        tay
        lda tmp,y
        eor acc
        ldy cx
        sta (ptr),y
        inx
        inc cnt
        lda cnt
        cmp half
        bne @sc
        inc cx
        lda cx
        cmp bw
        beq @rows
        jmp @colx
@rows:  ; rows: y = 0..h-1
        lda bw
        lsr
        sta half
        ldx #0
@rowy:  stx cnt
        lda rowlo,x
        sta ptr
        lda rowhi,x
        sta ptr+1
        ldy #0
@rg:    lda (ptr),y
        sta tmp,y
        iny
        cpy bw
        bne @rg
        ldx #0                  ; x = i
        ldy #0                  ; y = 2i
@rs:    lda tmp,x
        sta (ptr),y
        sta acc
        iny
        stx lim
        txa
        clc
        adc half
        tax
        lda tmp,x
        eor acc
        sta (ptr),y
        iny
        ldx lim
        inx
        cpx half
        bne @rs
        ldx cnt
        inx
        cpx bh
        bne @rowy
        dec lev
        bmi @out
        jmp @lv
@out:   rts

; coefficients (0/1 bytes) -> bitmap bits of this plane
pack:   ldx #0
@py:    stx cnt
        lda rowlo,x
        sta ptr
        lda rowhi,x
        sta ptr+1
        lda bmlo,x
        sta ptr2
        lda bmhi,x
        sta ptr2+1
        lda #0
        sta cx                  ; coefficient index along the row
        lda #40
        sta lim                 ; cells
@cell:  lda #0
        sta acc
        ldx #4
        ldy cx
@px:    asl acc
        asl acc
        lda (ptr),y
        ora acc
        sta acc
        iny
        dex
        bne @px
        sty cx
        lda plane
        bne @lo
        asl acc                 ; plane 0: the high bit of each pair
@lo:    ldy #0
        lda acc
        ora (ptr2),y
        sta (ptr2),y
        lda ptr2
        clc
        adc #8
        sta ptr2
        bcc @nc
        inc ptr2+1
@nc:    dec lim
        bne @cell
        ldx cnt
        inx
        cpx #200
        bne @py
        rts

; bands: HL, LH, HH for levels 2, 1, 0 (y0, x0, h, w, quadtree side)
tby0:   .byte 0, 25, 25,   0, 50, 50,   0, 100, 100
tbx0:   .byte 20, 0, 20,   40, 0, 40,   80, 0, 80
tbh:    .byte 25, 25, 25,  50, 50, 50,  100, 100, 100
tbw:    .byte 20, 20, 20,  40, 40, 40,  80, 80, 80
tbs:    .byte 32, 32, 32,  64, 64, 64,  128, 128, 128
levh:   .byte 200, 100, 50
levw:   .byte 160, 80, 40

        .segment "BSS"
rowlo:  .res 200
rowhi:  .res 200
bmlo:   .res 200
bmhi:   .res 200
tmp:    .res 200

        .segment "DATA"
stream: .incbin "frame.bin"
