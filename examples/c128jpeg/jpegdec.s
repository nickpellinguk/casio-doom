; Baseline greyscale JPEG decoder (Y only), 160x200 -> 4-grey multicolour bitmap, C64 mode (C128 after GO 64).
; Exactly the integer arithmetic of jpeg.py: Huffman (F.16), dequantise, separable IDCT with K[v][x] (|K| <= 63)
;   R[u][x] = floor(sum_v F[u][v] K[v][x] / 128), f[y][x] = floor(sum_u R[u][x] K[u][y] / 128) + 128 (clamped),
; 4x4 ordered dither to black, dark grey, light grey, white (in their real brightness), written straight into the bitmap block by block.
; Multiplies: 8 x 8 bits by quarter squares, sq[n] = floor(n*n/4) (tables from build.py).

BITMAP  = $e000
SCREEN  = $c000

; zero page
src     = $02                   ; jpeg byte pointer
bitbuf  = $04
seglen  = $05                   ; 2
tmp     = $07                   ; 2
code    = $09                   ; 2
len     = $0b
toff    = $0c                   ; 0 = DC tables, 17 = AC tables
valp    = $0d                   ; 2: pointer to the table's values
sz      = $0f
val     = $10                   ; 2
pred    = $12                   ; 2
kk      = $14
rowmask = $15
fa      = $16                   ; 2: |F|
fsgn    = $18
p0      = $19                   ; 3: product
acc     = $1c                   ; 3
bx      = $1f
by      = $20
xx      = $21
yy      = $22
u       = $23
v       = $24
ptr     = $25                   ; 2
ptr2    = $27                   ; 2
ma      = $29                   ; multiplier operands
mb      = $2a
mr      = $2b                   ; 2
cnt     = $2d
qv      = $2e
nz      = $2f
ccode   = $30
kb      = $31
jj      = $32
tlo     = $33                   ; 2 (low byte 0)
thi     = $35                   ; 2
pl      = $38                   ; 4 products, 24-bit
pm      = $3c
ph      = $58
a0      = $40                   ; 8 accumulators, 24-bit
a1      = $48
a2      = $50

        .export start, done

        .segment "LOADADDR"
        .word $0801
        .segment "EXEHDR"
        .word next, 10
        .byte $9e, "2061", 0
next:   .word 0

; next bit -> carry (FF00 in the data is one FF)
.macro GETBIT
        asl bitbuf
        bne :+
        jsr refill
:
.endmacro

        .segment "CODE"
start:  sei
        lda #$35
        sta $01
        lda #0
        sta $d020
        sta $d021
        lda $dd00
        and #$fc
        sta $dd00
        lda #$08
        sta $d018
        lda #$3b
        sta $d011
        lda #$18
        sta $d016
        ldx #0
@col:   lda #$b1                ; 01 dark grey, 10 white
        sta SCREEN,x
        sta SCREEN+$100,x
        sta SCREEN+$200,x
        sta SCREEN+$2e8,x
        lda #$0f                ; 11 light grey
        sta $d800,x
        sta $d900,x
        sta $da00,x
        sta $dae8,x
        inx
        bne @col
        lda #0
        sta tlo
        sta thi
        jsr markers
        jsr scan
done:   jmp done

; ---- markers ----------------------------------------------------------------------------------------------------
rdbyte: ldy #0
        lda (src),y
        inc src
        bne :+
        inc src+1
:       rts

markers:
        lda #<(jpeg+2)          ; past FFD8
        sta src
        lda #>(jpeg+2)
        sta src+1
@m:     jsr rdbyte              ; FF
        jsr rdbyte
        pha
        jsr rdbyte
        sta seglen+1
        jsr rdbyte
        sta seglen
        lda seglen              ; seglen -= 2: what follows
        sec
        sbc #2
        sta seglen
        bcs :+
        dec seglen+1
:       pla
        cmp #$db
        beq @dqt
        cmp #$c4
        beq @dht
        cmp #$da
        beq @sos
@skip:  lda src                 ; any other segment: step over it
        clc
        adc seglen
        sta src
        lda src+1
        adc seglen+1
        sta src+1
        jmp @m
@dqt:   jsr rdbyte              ; precision/table byte
        ldx #0
@q:     jsr rdbyte
        sta qt,x
        inx
        cpx #64
        bne @q
        jmp @m
@dht:   jsr dht
        jmp @m
@sos:   lda src                 ; the entropy-coded data starts after the SOS header
        clc
        adc seglen
        sta src
        lda src+1
        adc seglen+1
        sta src+1
        rts

; one DHT segment (may hold several tables): limit[l] = first code of length l + count, mincode, valptr
dht:
@t:     lda seglen
        ora seglen+1
        bne :+
        rts
:       jsr rdbyte
        and #$10
        beq @dc
        lda #17
        sta toff
        lda #<acvals
        sta ptr2
        lda #>acvals
        sta ptr2+1
        jmp @go
@dc:    lda #0
        sta toff
        lda #<dcvals
        sta ptr2
        lda #>dcvals
        sta ptr2+1
@go:    ldx #0                  ; 16 counts
@c:     jsr rdbyte
        sta counts,x
        inx
        cpx #16
        bne @c
        lda #0
        sta code
        sta code+1
        sta cnt                 ; k: values so far
        ldx toff
        inx                     ; l = 1
        ldy #0
@l:     lda cnt
        sta valptr,x
        lda code
        sta minlo,x
        lda code+1
        sta minhi,x
        lda code
        clc
        adc counts,y
        sta code
        sta limlo,x
        lda code+1
        adc #0
        sta code+1
        sta limhi,x
        lda cnt
        clc
        adc counts,y
        sta cnt
        asl code
        rol code+1
        inx
        iny
        cpy #16
        bne @l
        ldx #0                  ; the values
        lda cnt
        sta tmp
        beq @nv
@v:     stx tmp+1
        jsr rdbyte
        ldy tmp+1
        sta (ptr2),y
        ldx tmp+1
        inx
        cpx tmp
        bne @v
@nv:    lda seglen              ; seglen -= 17 + count
        sec
        sbc #17
        sta seglen
        bcs :+
        dec seglen+1
:       lda seglen
        sec
        sbc cnt
        sta seglen
        bcs :+
        dec seglen+1
:       jmp @t

; ---- bits ---------------------------------------------------------------------------------------------------------
refill: ldy #0
        lda (src),y
        inc src
        bne :+
        inc src+1
:       cmp #$ff
        bne @n
        inc src                 ; FF00: skip the 00
        bne @n
        inc src+1
@n:     sec
        rol
        sta bitbuf
        rts

; sz bits -> val (16-bit), extended to signed (JPEG F.12)
recv:   lda #0
        sta val
        sta val+1
        ldx sz
        beq @r
@b:     GETBIT
        rol val
        rol val+1
        dex
        bne @b
        ldx sz                  ; top bit clear: negative: val - 2^sz + 1
        dex
        lda val
        and bitlo,x
        bne @r
        lda val+1
        and bithi,x
        bne @r
        ldx sz
        lda val
        sec
        sbc bitlo,x
        sta val
        lda val+1
        sbc bithi,x
        sta val+1
        inc val
        bne @r
        inc val+1
@r:     rts

; Huffman symbol (table toff) -> A
huff:   lda #0
        sta code
        sta code+1
        ldx toff
@l:     inx
        GETBIT
        rol code
        rol code+1
        lda code+1              ; code < limit[l] ?
        cmp limhi,x
        bcc @found
        bne @l
        lda code
        cmp limlo,x
        bcs @l
@found: lda code
        sec
        sbc minlo,x
        clc
        adc valptr,x
        tay
        lda toff
        bne @ac
        lda dcvals,y
        rts
@ac:    lda acvals,y
        rts

; ---- multiply: |F| (fa, 16) * mb (8) -> p0..p2 (24, unsigned) ----------------------------------------------------
; mul8: ma * mb -> mr (16): sq[a+b] - sq[|a-b|]
mul8:   lda ma
        clc
        adc mb
        tax
        bcs @hi
        lda sqlo,x
        sta mr
        lda sqhi,x
        sta mr+1
        jmp @d
@hi:    lda sqlo2,x
        sta mr
        lda sqhi2,x
        sta mr+1
@d:     lda ma
        sec
        sbc mb
        bcs @p
        eor #$ff
        adc #1
@p:     tax
        lda mr
        sec
        sbc sqlo,x
        sta mr
        lda mr+1
        sbc sqhi,x
        sta mr+1
        rts

mul16:  lda fa
        sta ma
        jsr mul8
        lda mr
        sta p0
        lda mr+1
        sta p0+1
        lda fa+1
        sta ma
        jsr mul8
        lda p0+1
        clc
        adc mr
        sta p0+1
        lda mr+1
        adc #0
        sta p0+2
        rts

; ---- one block ------------------------------------------------------------------------------------------------------
scan:   lda #$80
        sta bitbuf
        lda #0
        sta pred
        sta pred+1
        sta by
@by:    lda #0
        sta bx
@bx:    jsr block
        jsr idct
        jsr put
        inc bx
        lda bx
        cmp #20
        bne @bx
        inc by
        lda by
        cmp #25
        bne @by
        rts

; coefficients of one block into flo/fhi (natural order), dequantised; rowmask: rows with any nonzero
block:  ldx #63
        lda #0
@z:     sta flo,x
        sta fhi,x
        dex
        bpl @z
        sta rowmask
        sta nz
        lda #0                  ; DC
        sta toff
        jsr huff
        sta sz
        jsr recv
        lda pred
        clc
        adc val
        sta pred
        lda pred+1
        adc val+1
        sta pred+1
        sta val+1
        lda pred
        sta val
        lda #0
        sta kk
        jsr store
        lda #17
        sta toff
        lda #1
        sta kk
@ac:    jsr huff
        sta tmp
        and #$0f
        sta sz
        lda tmp
        lsr
        lsr
        lsr
        lsr
        ldx sz
        bne @nz
        cmp #15
        bne @eob
        lda kk                  ; ZRL: 16 zeros
        clc
        adc #16
        sta kk
        jmp @next
@nz:    clc
        adc kk
        sta kk
        jsr recv
        jsr store
        inc kk
@next:  lda kk
        cmp #64
        bcc @ac
@eob:   rts

; F[zz[kk]] = val * qt[kk] (16-bit, signed)
store:  ldx kk
        lda qt,x
        sta mb
        lda val+1
        sta fsgn
        bpl @pos
        lda #0
        sec
        sbc val
        sta fa
        lda #0
        sbc val+1
        sta fa+1
        jmp @m
@pos:   lda val
        sta fa
        lda val+1
        sta fa+1
@m:     ora fa
        beq @r                  ; zero: nothing to store
        jsr mul16
        ldx kk
        ldy zz,x
        lda fsgn
        bpl @s
        lda #0
        sec
        sbc p0
        sta flo,y
        lda #0
        sbc p0+1
        sta fhi,y
        jmp @mk
@s:     lda p0
        sta flo,y
        lda p0+1
        sta fhi,y
@mk:    tya
        lsr
        lsr
        lsr
        tax
        lda rowmask
        ora bit8,x
        sta rowmask
        lda kk                  ; nz counts AC coefficients
        beq @r
        inc nz
@r:     rts

; ---- IDCT -----------------------------------------------------------------------------------------------------------
; acc += sign * |F| * |K| for F in fa/fsgn, K index in Y (kmag, ksgn)
mac:    lda kmag,y
        beq @r
        sta mb
        jsr mul16
        lda ksgn,y
        eor fsgn
        bmi @sub
        lda acc
        clc
        adc p0
        sta acc
        lda acc+1
        adc p0+1
        sta acc+1
        lda acc+2
        adc p0+2
        sta acc+2
@r:     rts
@sub:   lda acc
        sec
        sbc p0
        sta acc
        lda acc+1
        sbc p0+1
        sta acc+1
        lda acc+2
        sbc p0+2
        sta acc+2
        rts

; load F (flo/fhi index X) or R (rlo/rhi index X, with rsrc set) into fa/fsgn; Z set when zero
ldf:    lda fhi,x
        sta fsgn
        bpl @p
        lda #0
        sec
        sbc flo,x
        sta fa
        lda #0
        sbc fhi,x
        sta fa+1
        lda #1                  ; nonzero (Z clear)
        rts
@p:     sta fa+1
        lda flo,x
        sta fa
        ora fa+1
        rts

ldr:    lda rhi,x
        sta fsgn
        bpl @p
        lda #0
        sec
        sbc rlo,x
        sta fa
        lda #0
        sbc rhi,x
        sta fa+1
        lda #1                  ; nonzero (Z clear)
        rts
@p:     sta fa+1
        lda rlo,x
        sta fa
        ora fa+1
        rts

; acc >> 7 -> mr (16-bit)
shr7:   lda acc
        asl
        lda acc+1
        rol
        sta mr
        lda acc+2
        rol
        sta mr+1
        rts

idct:   lda nz                  ; DC only (or nothing): one flat value
        beq @flat
        jmp @full
@flat:
        lda #0
        sta acc
        sta acc+1
        sta acc+2
        ldx #0
        jsr ldf
        beq @fz
        ldy #0                  ; K[0][0] = 45
        jsr mac
@fz:    jsr shr7
        lda mr                  ; R
        sta rlo
        lda mr+1
        sta rhi
        lda #0
        sta acc
        sta acc+1
        sta acc+2
        ldx #0
        jsr ldr
        beq @rz
        ldy #0
        jsr mac
@rz:    jsr shr7
        jsr clamp
        ldx #63
@f:     sta yb,x
        dex
        bpl @f
        rts
@full:  ; rows: R[u][x] = sum_v F[u][v] K[v][x] >> 7, for rows in rowmask
        lda #0
        sta u
@ru:    ldx u
        lda rowmask
        and bit8,x
        bne @row
        jmp @rnext
@row:   jsr clracc
        lda #0
        sta v
@rv:    lda u                   ; F[u][v]
        asl
        asl
        asl
        ora v
        tax
        jsr ldf
        beq @rvz
        ldx v
        jsr prods               ; |F| times each magnitude in K row v
        lda v
        asl
        asl
        asl
        sta kb
        jsr accum               ; acc[x] +-= those, x = 0..7
@rvz:   inc v
        lda v
        cmp #8
        bne @rv
        lda u
        asl
        asl
        asl
        sta kb
        ldx #0
@rs:    lda a0,x                ; R[u][x] = acc[x] >> 7
        asl
        lda a1,x
        rol
        sta tmp
        lda a2,x
        rol
        pha
        txa
        ora kb
        tay
        pla
        sta rhi,y
        lda tmp
        sta rlo,y
        inx
        cpx #8
        bne @rs
@rnext: inc u
        lda u
        cmp #8
        beq @cols
        jmp @ru
@cols:  ; columns: f[y][x] = sum_u R[u][x] K[u][y] >> 7
        lda #0
        sta xx
@cx:    jsr clracc
        lda #0
        sta u
@cu:    ldx u
        lda rowmask
        and bit8,x
        beq @cuz
        lda u
        asl
        asl
        asl
        ora xx
        tax
        jsr ldr
        beq @cuz
        ldx u
        jsr prods
        lda u
        asl
        asl
        asl
        sta kb
        jsr accum
@cuz:   inc u
        lda u
        cmp #8
        bne @cu
        ldx #0
@co:    lda a0,x
        asl
        lda a1,x
        rol
        sta mr
        lda a2,x
        rol
        sta mr+1
        stx jj
        jsr clamp
        pha
        lda jj
        asl
        asl
        asl
        ora xx
        tay
        pla
        sta yb,y
        ldx jj
        inx
        cpx #8
        bne @co
        inc xx
        lda xx
        cmp #8
        beq @out
        jmp @cx
@out:   rts

clracc: lda #0
        ldx #7
@c:     sta a0,x
        sta a1,x
        sta a2,x
        dex
        bpl @c
        rts

; X = row r of K: P[j] = |F| * kmags[4r+j] for j < kcnt[r]
prods:  lda kcnt,x
        sta cnt
        txa
        asl
        asl
        sta kb
        lda #0
        sta jj
@p:     lda jj
        ora kb
        tax
        lda kmags,x             ; magnitude number: its two table pages
        asl
        clc
        adc #>mtab
        sta tlo+1
        adc #1
        sta thi+1
        ldy fa                  ; |F| * m = T[lo] + T[hi] << 8
        lda (tlo),y
        ldx jj
        sta pl,x
        lda (thi),y
        sta tmp
        ldy fa+1
        lda (tlo),y
        clc
        adc tmp
        sta pm,x
        lda (thi),y
        adc #0
        sta ph,x
        ldy jj
        iny
        sty jj
        cpy cnt
        bne @p
        rts

; acc[t] += (ksgn[kb+t] ^ fsgn) * P[kidx[kb+t]], t = 0..7: through the unrolled routine for row kb/8 and
; the sign of F (rts trick: push its address - 1)
accum:  lda kb
        lsr
        lsr
        bit fsgn
        bpl :+
        ora #1
:       tax
        lda accth,x
        pha
        lda acctl,x
        pha
        rts

        .include "accum.inc"

; mr + 128 clamped to 0..255 -> A
clamp:  lda mr
        clc
        adc #128
        tax
        lda mr+1
        adc #0
        beq @ok
        bmi @lo
        lda #255
        rts
@lo:    lda #0
        rts
@ok:    txa
        rts

; ---- block to bitmap: level = (G[v] + T) >> 8, two cells of 4 fat pixels a row ----------------------------------------
put:    lda by                  ; ptr = BITMAP + by*320 + bx*16
        tax
        lda rowlo,x
        sta ptr
        lda rowhi,x
        sta ptr+1
        lda bx                  ; + bx*16
        asl
        asl
        asl
        asl
        clc
        adc ptr
        sta ptr
        lda ptr+1
        adc #0
        sta ptr+1
        lda bx
        lsr
        lsr
        lsr
        lsr
        clc
        adc ptr+1
        sta ptr+1
        lda #0
        sta yy
@py:    lda #0
        sta xx
        sta ccode
@px:    lda yy                  ; value
        asl
        asl
        asl
        ora xx
        tax
        ldy yb,x
        lda yy                   ; threshold T[y&3][x&3]
        and #3
        asl
        asl
        sta tmp
        lda xx
        and #3
        ora tmp
        tax
        lda m3lo,y
        clc
        adc thr,x
        lda m3hi,y
        adc #0                  ; level 0..3
        tax
        lda ccode
        asl
        asl
        ora lcode,x
        sta ccode
        inc xx
        lda xx
        and #3
        bne @px
        lda xx                   ; a byte done: cell 0 at +y, cell 1 at +8+y
        cmp #4
        bne @c1
        ldy yy
        lda ccode
        sta (ptr),y
        lda #0
        sta ccode
        jmp @px
@c1:    lda yy
        clc
        adc #8
        tay
        lda ccode
        sta (ptr),y
        inc yy
        lda yy
        cmp #8
        bne @py
        rts

        .segment "DATA"
        .include "tables.inc"
jpeg:   .incbin "frame.jpg"

        .segment "BSS"
qt:     .res 64
counts: .res 16
valptr: .res 34
minlo:  .res 34
minhi:  .res 34
limlo:  .res 34
limhi:  .res 34
dcvals: .res 256
acvals: .res 256
flo:    .res 64
fhi:    .res 64
rlo:    .res 64
rhi:    .res 64
yb:     .res 64
