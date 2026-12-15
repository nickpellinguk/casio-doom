; Binary (GF(2)) wavelet decoder: 4-grey 160x200 multicolour bitmap, C64 mode (C128 after GO 64).
; Stream (see wave.py): two bit-planes, each: LL 20x25 raw bits, then 9 detail bands (coarsest first) as
; quadtrees: node bit 0 = all zero, 1 = four children; a 1x1 node's bit is the coefficient.
;
; Coefficients are kept packed, 8 to a byte (20 bytes a row, pixel x at bit 7-(x&7) of byte x>>3), in plane
; buffer A. Undoing the XOR-Haar lifting, coarsest level first:
;   columns: rows i (s) and h/2+i (d) of A -> rows 2i = s, 2i+1 = s^d of B: one EOR per 8 coefficients;
;   rows:    bytes k (s) and w/16+k (d) of each B row -> A bytes 2k, 2k+1 by interleaving the bits of s and
;            s^d through 256-entry spreading tables (the coarsest level, 20 bits a half, goes bit by bit).
; Each plane then goes to the bitmap through the same tables: plane 0 -> high bit of each fat pixel (stored),
; plane 1 -> low bit (ORed). Colours: 00 black, 01 dark grey (screen high nybble), 11 grey (colour RAM), 10 light
; grey (screen low nybble) - the Gray code order of the four levels, so the planes are the bitmap's two bits.

BUFA    = $4000                 ; 200 rows x 20 bytes
BUFB    = $5000
SCREEN  = $c000                 ; VIC bank 3
BITMAP  = $e000                 ; under the KERNAL (switched out)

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
ptr3    = $11
half    = $13
wb      = $14                   ; level width in bytes
hb      = $15                   ; half width in bytes
plane   = $16
lev     = $17
cnt     = $18
band    = $19
sv      = $1a
ev      = $1b
k       = $1c
i       = $1d

ptr4    = $1e
lim     = $20
dd      = $21                   ; 3 bytes

        .export start, done

; next stream bit -> carry. bitbuf holds the bits left with a 1 below them; empty when only that 1 is left.
.macro GETBIT
        asl bitbuf
        bne :+
        jsr refill
:
.endmacro

        .segment "LOADADDR"
        .word $0801
        .segment "EXEHDR"
        .word next, 10
        .byte $9e, "2061", 0
next:   .word 0

        .segment "CODE"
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
        ldx #0
@col:   lda #$bf                ; dark grey (11) high, light grey (15) low
        sta SCREEN,x
        sta SCREEN+$100,x
        sta SCREEN+$200,x
        sta SCREEN+$2e8,x
        lda #$0c                ; grey (12)
        sta $d800,x
        sta $d900,x
        sta $da00,x
        sta $dae8,x
        inx
        bne @col
        jsr tables
        lda #<stream
        sta bitptr
        lda #>stream
        sta bitptr+1
        lda #$80
        sta bitbuf
        lda #0
        sta plane
@plane: lda #<BUFA              ; clear plane buffer A (4000 bytes: 16 pages)
        sta ptr
        lda #>BUFA
        sta ptr+1
        lda #0
        tay
        ldx #16
@clr:   sta (ptr),y
        iny
        bne @clr
        inc ptr+1
        dex
        bne @clr
        jsr decode_bands
        jsr unlift
        jsr pack
        inc plane
        lda plane
        cmp #2
        bne @plane
done:   jmp done

; row tables and spreading tables
tables: lda #<BUFA
        sta ptr
        lda #>BUFA
        sta ptr+1
        lda #<BUFB
        sta ptr3
        lda #>BUFB
        sta ptr3+1
        lda #<BITMAP
        sta ptr2
        lda #>BITMAP
        sta ptr2+1
        ldx #0
@t:     lda ptr
        sta alo,x
        clc
        adc #20
        sta ptr
        lda ptr+1
        sta ahi,x
        adc #0
        sta ptr+1
        lda ptr3
        sta blo,x
        clc
        adc #20
        sta ptr3
        lda ptr3+1
        sta bhi,x
        adc #0
        sta ptr3+1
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
        ; e7[b]: high nybble of b to bits 7,5,3,1; l7[b]: low nybble to 7,5,3,1; e6, l6: the same, to 6,4,2,0
        ldx #0
@s:     txa
        jsr spread
        sta e7,x
        lsr
        sta e6,x
        txa
        asl
        asl
        asl
        asl
        jsr spread
        sta l7,x
        lsr
        sta l6,x
        inx
        bne @s
        rts

; A's high nybble abcd -> a0b0c0d0
spread: sta sv
        lda #0
        ldy #4
@sp:    asl sv
        rol
        asl
        dey
        bne @sp
        rts

; the bit buffer ran dry: next byte, its top bit -> carry, a 1 shifted in below the rest
refill: ldy #0
        lda (bitptr),y
        inc bitptr
        bne @s
        inc bitptr+1
@s:     sec
        rol
        sta bitbuf
        rts

; A[by0+qy] bit (bx0+qx) = 1
setone: jsr addr
        ldy #0
        lda (ptr),y
        ora mask,x
        sta (ptr),y
        rts

; ptr = byte of A holding (by0+qy, bx0+qx), X = its bit number
addr:   lda qy
        clc
        adc by0
        tax
        lda qx
        clc
        adc bx0
        tay
        lsr
        lsr
        lsr
        clc
        adc alo,x
        sta ptr
        lda ahi,x
        adc #0
        sta ptr+1
        tya
        and #7
        tax
        rts

decode_bands:
        lda #0                  ; LL: 25 rows x 20, raw
        sta by0
        sta bx0
        sta qy
@lly:   lda #0
        sta qx
@llx:   GETBIT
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
        lda #0                  ; the nine detail bands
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
        bcs @r
        lda qx
        cmp bw
        bcs @r
        lda qs
        cmp #2
        beq @two
        bcs @inner
        GETBIT                  ; 1x1
        bcc @r
        jmp setone
@r:     rts
@two:   GETBIT                  ; 2x2 node, its four bits straight into A (x is even: one byte)
        bcc @r
        jsr addr
        lda mask,x
        sta sv
        lsr
        sta ev
        GETBIT
        bcc @a
        ldy #0
        lda (ptr),y
        ora sv
        sta (ptr),y
@a:     GETBIT
        bcc @b
        ldy #0
        lda (ptr),y
        ora ev
        sta (ptr),y
@b:     ldx qy
        inx
        cpx bh
        bcs @r2
        lda ptr
        clc
        adc #20
        sta ptr
        bcc @c
        inc ptr+1
@c:     GETBIT
        bcc @d
        ldy #0
        lda (ptr),y
        ora sv
        sta (ptr),y
@d:     GETBIT
        bcc @r2
        ldy #0
        lda (ptr),y
        ora ev
        sta (ptr),y
        
@r2:    rts
@inner: GETBIT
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

; undo the lifting, coarsest level first
unlift: lda #2
        sta lev
@lv:    ldx lev
        lda levh,x
        sta bh
        lsr
        sta half                ; h/2
        lda levwb,x
        sta wb
        lsr
        sta hb                  ; w/16 (bytes in a half; 2.5 at the coarsest level)
        ; columns: B row 2i = A row i, B row 2i+1 = A row i ^ A row h/2+i
        lda #0
        sta i
@cv:    ldx i
        lda alo,x
        sta ptr
        lda ahi,x
        sta ptr+1
        txa
        clc
        adc half
        tax
        lda alo,x
        sta ptr3
        lda ahi,x
        sta ptr3+1
        lda i
        asl
        tax
        lda blo,x
        sta ptr2
        lda bhi,x
        sta ptr2+1
        ldy wb
        dey
@cb:    lda (ptr),y
        sta (ptr2),y
        dey
        bpl @cb
        inx
        lda blo,x
        sta ptr2
        lda bhi,x
        sta ptr2+1
        ldy wb
        dey
@cx:    lda (ptr),y
        eor (ptr3),y
        sta (ptr2),y
        dey
        bpl @cx
        inc i
        lda i
        cmp half
        bne @cv
        ; rows: B -> A
        lda lev
        cmp #2
        bne @fast
        jsr rows_slow
        jmp @next
@fast:  ldx #0
@rv:    stx i
        lda blo,x
        sta ptr
        clc
        adc hb
        sta ptr3                ; ptr3: the d half of the same B row
        lda bhi,x
        sta ptr+1
        adc #0
        sta ptr3+1
        lda alo,x
        sta ptr2
        lda ahi,x
        sta ptr2+1
        lda #0
        sta k
        sta cnt                 ; output byte 2k
@rk:    ldy k                   ; s = B[k], e = s ^ B[hb+k]
        lda (ptr),y
        sta sv
        eor (ptr3),y
        sta ev
        tax
        lda e6,x
        ldx sv
        ora e7,x
        ldy cnt
        sta (ptr2),y
        ldx ev
        lda l6,x
        ldx sv
        ora l7,x
        iny
        sta (ptr2),y
        iny
        sty cnt
        inc k
        lda k
        cmp hb
        bne @rk
        ldx i
        inx
        cpx bh
        bne @rv
@next:  dec lev
        bmi @out
        jmp @lv
@out:   rts

; coarsest level rows (40 coefficients, halves of 20 bits): s = bytes 0, 1 and the high nybble of 2; d = the
; low nybble of 2 and bytes 3, 4, moved up a nybble to line up with s; then the same interleave as the others
rows_slow:
        ldx #0
@ry:    stx i
        lda blo,x
        sta ptr
        lda bhi,x
        sta ptr+1
        lda alo,x
        sta ptr2
        lda ahi,x
        sta ptr2+1
        ldy #2                  ; d0 = B2<<4 | B3>>4
        lda (ptr),y
        asl
        asl
        asl
        asl
        sta ev
        iny
        lda (ptr),y
        lsr
        lsr
        lsr
        lsr
        ora ev
        sta dd
        lda (ptr),y             ; d1 = B3<<4 | B4>>4
        asl
        asl
        asl
        asl
        sta ev
        iny
        lda (ptr),y
        lsr
        lsr
        lsr
        lsr
        ora ev
        sta dd+1
        lda (ptr),y             ; d2 = B4<<4
        asl
        asl
        asl
        asl
        sta dd+2
        ldy #0                  ; bytes 0, 1: full
@k:     lda (ptr),y
        sta sv
        eor dd,y
        sta ev
        tya
        asl
        sta cnt
        tya
        pha
        ldy cnt
        ldx sv
        lda e7,x
        ldx ev
        ora e6,x
        sta (ptr2),y
        iny
        ldx sv
        lda l7,x
        ldx ev
        ora l6,x
        sta (ptr2),y
        pla
        tay
        iny
        cpy #2
        bne @k
        lda (ptr),y             ; byte 2: its high nybble only -> A byte 4
        sta sv
        eor dd+2
        tax
        lda e6,x
        ldx sv
        ora e7,x
        ldy #4
        sta (ptr2),y
        ldx i
        inx
        cpx #50
        beq @done
        jmp @ry
@done:  rts

; plane (A) -> bitmap: each byte (8 fat pixels) makes two bitmap bytes, 8 apart; plane 0 stores the high
; bits of each pair, plane 1 adds the low ones
.macro PACKROW t1, t2, op
        .local h, kk
        lda #0
        sta k
        ldx #2
        stx cnt
h:      lda #0
        sta lim
kk:     ldy k
        lda (ptr),y
        tax
        ldy lim
        lda t1,x
        .if op
        ora (ptr2),y
        .endif
        sta (ptr2),y
        lda t2,x
        .if op
        ora (ptr4),y
        .endif
        sta (ptr4),y
        inc k
        tya
        clc
        adc #16
        sta lim
        cmp #160
        bne kk
        lda ptr2
        clc
        adc #160
        sta ptr2
        bcc :+
        inc ptr2+1
:       lda ptr4
        clc
        adc #160
        sta ptr4
        bcc :+
        inc ptr4+1
:       dec cnt
        bne h
.endmacro

pack:   ldx #0
pk_py:    stx i
        lda alo,x
        sta ptr
        lda ahi,x
        sta ptr+1
        lda bmlo,x
        sta ptr2
        clc
        adc #8
        sta ptr4
        lda bmhi,x
        sta ptr2+1
        adc #0
        sta ptr4+1
        lda plane
        bne pk_p1
        PACKROW e7, l7, 0
        jmp pk_nx
pk_p1:    PACKROW e6, l6, 1
pk_nx:    ldx i
        inx
        cpx #200
        beq pk_out
        jmp pk_py
pk_out:   rts

; bands: HL, LH, HH for levels 2, 1, 0 (y0, x0, h, w, quadtree side)
tby0:   .byte 0, 25, 25,   0, 50, 50,   0, 100, 100
tbx0:   .byte 20, 0, 20,   40, 0, 40,   80, 0, 80
tbh:    .byte 25, 25, 25,  50, 50, 50,  100, 100, 100
tbw:    .byte 20, 20, 20,  40, 40, 40,  80, 80, 80
tbs:    .byte 32, 32, 32,  64, 64, 64,  128, 128, 128
levh:   .byte 200, 100, 50
levwb:  .byte 20, 10, 5
mask:   .byte $80, $40, $20, $10, $08, $04, $02, $01

        .segment "BSS"
alo:    .res 200
ahi:    .res 200
blo:    .res 200
bhi:    .res 200
bmlo:   .res 200
bmhi:   .res 200
        .align 256
e7:     .res 256
e6:     .res 256
l7:     .res 256
l6:     .res 256

        .segment "DATA"
stream: .incbin "frame.bin"
